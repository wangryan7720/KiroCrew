"""A request's history goes out as context, so a picture it names stays a path.

``POST /v1/chat/completions`` and ``POST /v1/responses`` flatten a request's
messages into one prompt: instructions, earlier messages and earlier replies as a
context block, then the last user message. Only that last message is the caller's
own turn. The prompt builder upgrades a readable picture path into an image block
only inside the person's own text (:mod:`kiro_crew.prompt_segments`), so a picture
an earlier reply names reaches the model as its path, while one the last user
message names still attaches. A request with no history is that message alone, as
before. A retry of a turn that carried history, a regenerate of its answer, and a
Resume of a turn that failed before its prompt was sent, send the whole prompt as
context.

Each route test drives the real route up to the ``_run_chat`` call it makes, then
runs the real ``_run_chat`` with what the route handed over, on a client faked at
``stream``, and the real prompt builder over the text the turn sent.
"""

from __future__ import annotations

import asyncio
import pathlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from chat_runner_coverage_helpers import _complete as _chat_complete
from chat_runner_coverage_helpers import _quiet_sel
from chat_test_helpers import _make_app
from chat_test_helpers import _make_state as _chat_state
from test_crew_api_responses import AS_OWNER, MODEL
from test_crew_api_responses import client as _responses_client
from test_gateway_prompt_pictures import (
    _blocks,
    _chat,
    _drain,
    _picture,
    _sent,
    _sent_as_text,
    _stream_turns,
)
from test_openai_compat import _make_request, _make_slot, _make_state

from kiro_crew.dashboard import chat_handlers, chat_runner, openai_compat
from kiro_crew.dashboard.chat_utils import TEXT_INJECTED_META_KEY
from kiro_crew.memory_stores import UnknownMemoryStore
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS, async_wait_until

client = _responses_client  # the route fixture of the POST /v1/responses tests

#: A credential the drain's redaction rewrites, spelled as ``test_redaction_one_engine`` does.
_CREDENTIAL = "Authorization=Bearer opaque-7a9c2d4e6f8b1a3c5e7d"


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path, _floor_monkeypatch):
    _floor_monkeypatch.setenv("KIROCREW_HOME", str(tmp_path))


def _history(shot: pathlib.Path, *, last_names_picture: bool) -> list[dict[str, str]]:
    """An earlier reply that names *shot*, then the caller's new message."""
    last = f"Now crop {shot.as_posix()} for me." if last_names_picture else "Thanks, what next?"
    return [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Draw the diff."},
        {"role": "assistant", "content": f"The diff is drawn in {shot.as_posix()} now."},
        {"role": "user", "content": last},
    ]


async def _openai_handoff(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any], Any]:
    """The prompt and the arguments ``POST /v1/chat/completions`` hands ``_run_chat``,
    and the slot the route wrote its row on."""
    slot = _make_slot()
    request = _make_request({"model": "vanellope", "messages": messages}, _make_state(slot))
    handed: dict[str, Any] = {}

    async def _capture(_state: Any, _slot: Any, prompt: str, **kwargs: Any) -> None:
        handed.update(prompt=prompt, kwargs=kwargs)
        slot._pending.append({"cls": "done"})
        slot.event.set()

    with patch.object(openai_compat, "_run_chat", side_effect=_capture):
        response = await openai_compat.api_completions(request)
    assert response.status == 200, response.body
    return handed["prompt"], handed["kwargs"], slot


async def _responses_handoff(client: Any, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The prompt and the arguments ``POST /v1/responses`` hands ``_run_chat``."""
    response = await client.post("/v1/responses", json=body, headers=AS_OWNER)
    answer = await response.json()
    assert response.status == 200, answer
    entered = client.turn.entered[-1]
    return entered["message"], entered["kwargs"]


def _turn_chat(tmp_path: pathlib.Path) -> tuple[Any, Any, Any]:
    """:func:`_chat`, with the client's synchronous hook setters pinned as such."""
    state, acp, slot = _chat(tmp_path)
    acp.set_mcp_report_changed_hook = MagicMock()
    acp.set_mcp_consent_hook = MagicMock()
    return state, acp, slot


async def _sent_by_a_real_turn(
    tmp_path: pathlib.Path, prompt: str, kwargs: dict[str, Any]
) -> list[str]:
    """What the real ``_run_chat`` sends for *prompt*, run as the route asked."""
    state, acp, slot = _turn_chat(tmp_path)
    with (
        _quiet_sel(),
        patch.object(chat_runner, "_start_next_queued_turn", new=AsyncMock(return_value=True)),
    ):
        await chat_runner._run_chat(state, slot, prompt, **kwargs)
        if slot.task is not None:
            await asyncio.wait_for(slot.task, FALLBACK_TIMEOUT_SECS)
    return _sent(acp)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize("last_names_picture", [False, True], ids=["history", "persons-picture"])
@pytest.mark.asyncio
async def test_an_openai_request_names_its_historys_picture_as_a_path(tmp_path, last_names_picture):
    shot = _picture(tmp_path)
    prompt, kwargs, _slot = await _openai_handoff(
        _history(shot, last_names_picture=last_names_picture)
    )

    [sent] = await _sent_by_a_real_turn(tmp_path, prompt, kwargs)

    if last_names_picture:
        assert _blocks(sent) == ["text", "image"]
    else:
        _sent_as_text(sent, shot)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.asyncio
async def test_an_openai_request_with_no_history_attaches_its_picture(tmp_path):
    shot = _picture(tmp_path)
    prompt, kwargs, _slot = await _openai_handoff(
        [{"role": "user", "content": f"Crop {shot.as_posix()} for me."}]
    )

    [sent] = await _sent_by_a_real_turn(tmp_path, prompt, kwargs)

    assert _blocks(sent) == ["text", "image"]


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize("last_names_picture", [False, True], ids=["history", "persons-picture"])
@pytest.mark.asyncio
async def test_a_responses_request_names_its_historys_picture_as_a_path(
    client, tmp_path, last_names_picture
):
    shot = _picture(tmp_path)
    items = _history(shot, last_names_picture=last_names_picture)
    body = {"model": MODEL, "instructions": items[0]["content"], "input": items[1:]}
    prompt, kwargs = await _responses_handoff(client, body)

    [sent] = await _sent_by_a_real_turn(tmp_path, prompt, kwargs)

    if last_names_picture:
        assert _blocks(sent) == ["text", "image"]
    else:
        _sent_as_text(sent, shot)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize("last_names_picture", [False, True], ids=["history", "persons-picture"])
@pytest.mark.asyncio
async def test_a_continued_conversation_names_an_earlier_replys_picture_as_a_path(
    client, tmp_path, last_names_picture
):
    """The earlier turn is read back from its record and goes ahead of the input."""
    shot = _picture(tmp_path)
    client.turn.rows = [("chunk", f"The diff is drawn in {shot.as_posix()} now.", None)]
    first = await client.post(
        "/v1/responses", json={"model": MODEL, "input": "Draw the diff."}, headers=AS_OWNER
    )
    earlier = await first.json()
    assert first.status == 200, earlier
    last = f"Now crop {shot.as_posix()} for me." if last_names_picture else "Thanks, what next?"
    prompt, kwargs = await _responses_handoff(
        client, {"model": MODEL, "previous_response_id": earlier["id"], "input": last}
    )
    assert f"[Previous assistant response] The diff is drawn in {shot.as_posix()}" in prompt

    [sent] = await _sent_by_a_real_turn(tmp_path, prompt, kwargs)

    if last_names_picture:
        assert _blocks(sent) == ["text", "image"]
    else:
        _sent_as_text(sent, shot)


@pytest.mark.usefixtures("close_skills_loaders", "close_subagent_managers")
@pytest.mark.asyncio
async def test_the_replay_of_a_turn_that_carried_history_names_its_picture_as_a_path(tmp_path):
    """The backend rejects an image the session kept from an earlier turn. The turn's
    own segment named no picture, so the session restarts without its images and the
    turn is replayed from the queue, as plain text: it goes out as context throughout."""
    from kiro_crew.acp.client import AcpError

    shot = _picture(tmp_path)
    prompt, kwargs, _slot = await _openai_handoff(_history(shot, last_names_picture=False))
    state, acp, slot = _turn_chat(tmp_path)
    rejected = AcpError("The model could not process an image", transient=False)
    rejected.structural_terminal = True
    rejected.image_format_unsupported = True
    _stream_turns(acp, rejected, [_chat_complete()])

    with (
        _quiet_sel(),
        patch.object(chat_runner, "_start_next_queued_turn", new=AsyncMock(return_value=True)),
        patch.object(chat_runner, "_recovery_delay", new=AsyncMock()),
    ):
        await chat_runner._run_chat(state, slot, prompt, **kwargs)
        await _drain(state, slot)

    state.sessions.discard_conversation.assert_awaited_once()
    first, replay = _sent(acp)
    _sent_as_text(first, shot)
    _sent_as_text(replay, shot)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize("history", [True, False], ids=["history", "no-history"])
@pytest.mark.asyncio
async def test_a_regenerate_of_an_openai_answer_sends_its_history_as_context(
    tmp_path, monkeypatch, history
):
    """The route marks the row that holds a request's history, and Regenerate re-runs
    that row's text as context. A row with no history re-runs as the person's words."""
    shot = _picture(tmp_path)
    messages = (
        _history(shot, last_names_picture=False)
        if history
        else [{"role": "user", "content": f"Crop {shot.as_posix()} for me."}]
    )
    prompt, _kwargs, route_slot = await _openai_handoff(messages)
    [row] = [call for call in route_slot.append.call_args_list if call.args[0] == "user"]
    monkeypatch.setattr("kiro_crew.dashboard.state.config_dir", lambda: tmp_path)
    state = _chat_state(tmp_path)
    slot = state.get_or_create_slot("s1")
    slot.append(*row.args, **row.kwargs)
    slot.append("assistant", "Cropped.")
    slot.drain()
    run_chat = AsyncMock()

    with patch("kiro_crew.dashboard.chat_regenerate._run_chat", new=run_chat):
        async with TestClient(TestServer(_make_app(state))) as http:
            response = await http.post("/api/chat/slots/s1/regenerate")
            answer = await response.json()
            await async_wait_until(
                lambda: run_chat.await_count > 0, describe=lambda: f"answer: {answer!r}"
            )

    assert response.status == 200, answer
    assert run_chat.call_args.args[2] == prompt
    regenerated = run_chat.call_args.kwargs
    assert regenerated.get("_text_injected", False) is history
    [sent] = await _sent_by_a_real_turn(
        tmp_path, prompt, {"_text_injected": regenerated.get("_text_injected", False)}
    )
    if history:
        _sent_as_text(sent, shot)
    else:
        assert _blocks(sent) == ["text", "image"]


def _resume_app(state: Any) -> web.Application:
    """The Resume button's route, ``POST /api/chat/slots/{slot}/continue``."""
    app = web.Application()
    app["state"] = state
    app.router.add_post("/api/chat/slots/{slot}/continue", chat_handlers.api_chat_slot_continue)
    return app


async def _press_resume(state: Any, slot: Any) -> None:
    """Press Resume, and wait for the turn it starts from the queue."""
    async with TestClient(TestServer(_resume_app(state))) as http:
        response = await http.post(f"/api/chat/slots/{slot.key}/continue")
        assert response.status == 200, await response.text()
    await asyncio.wait_for(slot.task, FALLBACK_TIMEOUT_SECS)


@pytest.mark.usefixtures("close_skills_loaders", "close_subagent_managers")
@pytest.mark.parametrize(
    "history, failures",
    [(True, 1), (True, 2), (False, 1)],
    ids=["history", "history-resent-and-failed-again", "no-history"],
)
@pytest.mark.asyncio
async def test_a_resume_of_a_turn_that_carried_history_names_its_picture_as_a_path(
    tmp_path, history, failures
):
    """The turn ends ``memory_unavailable`` before its prompt is sent, and Resume sends
    its text again through the queue. The drain redacts a credential an earlier reply
    quoted, which leaves that text a plain string, so the mark each failed attempt
    records is what keeps the resend context, also when the resend fails in turn. A
    request with no history resends the person's own message, and its picture
    attaches."""
    shot = _picture(tmp_path)
    if history:
        messages = _history(shot, last_names_picture=False)
        messages[2]["content"] += f" It sent {_CREDENTIAL}."
    else:
        messages = [{"role": "user", "content": f"Crop {shot.as_posix()} for me."}]
    prompt, kwargs, route_slot = await _openai_handoff(messages)
    state, acp, slot = _turn_chat(tmp_path)
    state._slots[slot.key] = slot
    [row] = [call for call in route_slot.append.call_args_list if call.args[0] == "user"]
    slot.append(*row.args, **row.kwargs)

    with (
        _quiet_sel(),
        patch.object(
            chat_runner,
            "resolve_agent_bindings",
            side_effect=UnknownMemoryStore("the memory pool was busy"),
        ),
        patch.object(chat_runner, "_start_next_queued_turn", new=AsyncMock(return_value=True)),
    ):
        await chat_runner._run_chat(state, slot, prompt, **kwargs)
        for _ in range(failures - 1):
            await _press_resume(state, slot)
    assert _sent(acp) == []
    assert (TEXT_INJECTED_META_KEY in slot._unsent_resends[2]) is history

    with _quiet_sel():
        await _press_resume(state, slot)

    [resent] = _sent(acp)
    if history:
        assert _CREDENTIAL not in resent
        _sent_as_text(resent, shot)
    else:
        assert _blocks(resent) == ["text", "image"]
