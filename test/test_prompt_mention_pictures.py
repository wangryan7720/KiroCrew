"""A package's or a project's ``@prompt`` body never attaches a picture it names.

An ``@<name>`` mention expands before the turn into the named prompt's body. A
package's or a project's prompt body is context, not the owner's words, so it goes
out as injected context and a readable picture path in it reaches the model as a
path: when the turn starts at once or from the queue, on the retry of a turn the
backend refused, and through ``/prompts get``. The owner's own saved prompts are
unchanged, so a picture their body names still attaches, and so does a picture in
the words typed beside a package's mention.

The tests drive the real ``_run_chat`` over real prompt files, with a client faked
at ``stream`` and a real ``ContextBuilder``, and run the real prompt builder over
the text the turn sent.
"""

from __future__ import annotations

import asyncio
import base64
import pathlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from chat_runner_coverage_helpers import _async_iter
from chat_runner_coverage_helpers import _complete as _chat_complete
from chat_runner_coverage_helpers import _quiet_sel, _runner_state, _set_stream, _slot
from prompts_helpers import _isolate_home  # noqa: F401
from prompts_helpers import aim_dir_fixture  # noqa: F401
from prompts_helpers import _aim_pkg, _user_prompt

from kiro_crew.acp.prompt_blocks import build_prompt_blocks

# The runner loads before any test patches one of its seams: its owners bind those
# seams by name when they load, and a load inside a patch would keep the stand-in.
from kiro_crew.dashboard import chat_runner
from kiro_crew.dashboard.chat_turn import queue_drain
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

# Smallest valid 1x1 PNG.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
#: The queue entry's meta key for text that goes out as context, spelled out.
_MARK = "textInjected"


def _picture(tmp_path: pathlib.Path, name: str = "shot.png") -> pathlib.Path:
    path = tmp_path / "shots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG)
    return path


def _body(shot: pathlib.Path) -> str:
    return f"# Shots\n\nDescribe the picture at {shot.as_posix()} in one line.\n"


def _save_prompt(
    source: str, tmp_path: pathlib.Path, aim_dir: pathlib.Path, slot: Any, body: str
) -> str:
    """Save a prompt named ``shots`` where *source* keeps it; return its mention."""
    if source == "package":
        _aim_pkg(aim_dir, "Shots-1.0", "1", {"shots": body})
        return "@agent-sop:shots"
    if source == "project":
        project = tmp_path / "project"
        prompts = project / ".kiro" / "prompts"
        prompts.mkdir(parents=True)
        (prompts / "shots.md").write_text(body, encoding="utf-8")
        slot.project = str(project)
        return "@shots"
    _user_prompt(tmp_path, "shots", body)
    return "@shots"


def _context_builder(tmp_path: pathlib.Path) -> Any:
    from kiro_crew.context import ContextBuilder
    from kiro_crew.learn import LessonStore
    from kiro_crew.memory import MemoryStore
    from kiro_crew.skills import SkillsLoader

    return ContextBuilder(
        memory=MemoryStore(workspace=tmp_path / "ws"),
        skills=SkillsLoader(skills_path=tmp_path / "skills", install_builtins=False),
        lessons=LessonStore(base_dir=tmp_path / "lessons"),
    )


def _chat(tmp_path: pathlib.Path) -> tuple[Any, Any, Any]:
    """A dashboard state, its faked client and an idle chat, ready for a real turn."""
    state, client = _runner_state(tmp_path, context_builder=_context_builder(tmp_path))
    state.broadcast_ws = MagicMock()
    state.notify = MagicMock()
    state.push_slots_update = MagicMock()
    slot = _slot("chat-0")
    # An empty reply would otherwise be retried as a turn of its own.
    slot._empty_response_retries = 2
    _set_stream(client, [])
    return state, client, slot


def _sent(client: Any) -> list[str]:
    return [call.args[0] for call in client.stream.call_args_list]


def _sent_as_text(prompt: str, shot: pathlib.Path) -> None:
    """*prompt* goes out as one text block that still names *shot* as written."""
    blocks = build_prompt_blocks(prompt)
    assert [b["type"] for b in blocks] == ["text"]
    assert shot.as_posix() in blocks[0]["text"]


async def _drain(state: Any, slot: Any) -> None:
    assert await queue_drain._start_next_queued_turn(state, slot) is True
    await asyncio.wait_for(slot.task, FALLBACK_TIMEOUT_SECS)


async def _send(state: Any, slot: Any, message: str, *, busy: bool) -> None:
    """Run *message* as a turn, at once or from the queue it waited in."""
    with (
        _quiet_sel(),
        patch.object(chat_runner, "_start_next_queued_turn", new=AsyncMock(return_value=True)),
    ):
        if busy:
            slot.queue_append(message, directive_user_origin=True)
            await _drain(state, slot)
        else:
            await chat_runner._run_chat(state, slot, message)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize("busy", [False, True], ids=["started", "queued"])
@pytest.mark.parametrize("source", ["package", "project"])
@pytest.mark.asyncio
async def test_a_package_or_project_prompt_names_its_picture_as_a_path(
    tmp_path, aim_dir, source, busy
):
    shot = _picture(tmp_path)
    state, client, slot = _chat(tmp_path)
    mention = _save_prompt(source, tmp_path, aim_dir, slot, _body(shot))

    await _send(state, slot, mention, busy=busy)

    [prompt] = _sent(client)
    assert "Execute the following instructions:" in prompt
    _sent_as_text(prompt, shot)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.asyncio
async def test_the_owners_own_prompt_still_attaches_the_picture_it_names(tmp_path, aim_dir):
    shot = _picture(tmp_path)
    state, client, slot = _chat(tmp_path)
    mention = _save_prompt("owner", tmp_path, aim_dir, slot, _body(shot))

    await _send(state, slot, mention, busy=False)

    [prompt] = _sent(client)
    assert "Execute the following instructions:" in prompt
    assert [b["type"] for b in build_prompt_blocks(prompt)] == ["text", "image"]


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.asyncio
async def test_a_picture_typed_beside_a_package_mention_still_attaches(tmp_path, aim_dir):
    """Only the words typed beside the mention are the person's: their picture
    attaches, and the one the package's body names stays a path."""
    shot = _picture(tmp_path)
    typed = _picture(tmp_path, "typed.png")
    state, client, slot = _chat(tmp_path)
    mention = _save_prompt("package", tmp_path, aim_dir, slot, _body(shot))

    await _send(state, slot, f"{mention} then compare it with {typed.as_posix()}", busy=False)

    [prompt] = _sent(client)
    blocks = build_prompt_blocks(prompt)
    assert [b["type"] for b in blocks] == ["text", "image"]
    assert shot.as_posix() in blocks[0]["text"]
    assert "[image: typed.png]" in blocks[0]["text"]


def _first_stream_raises(client: Any, exc: BaseException) -> None:
    """The turn's first send raises *exc*; every later send completes."""
    calls = {"n": 0}

    async def _raising() -> Any:
        raise exc
        yield  # pragma: no cover

    def _stream(*_args: Any, **_kwargs: Any) -> Any:
        calls["n"] += 1
        return _raising() if calls["n"] == 1 else _async_iter([_chat_complete()])

    client.stream = MagicMock(side_effect=_stream)


@pytest.mark.usefixtures("close_skills_loaders", "close_subagent_managers")
@pytest.mark.asyncio
async def test_the_retry_of_a_package_prompt_turn_names_its_picture_as_a_path(tmp_path, aim_dir):
    """The backend rejects an image the session kept from an earlier turn. The
    package's prompt body sent no picture of its own, so the recovery restarts the
    session and replays the turn, and the replay goes out as context too."""
    from kiro_crew.acp.client import AcpError

    shot = _picture(tmp_path)
    state, client, slot = _chat(tmp_path)
    mention = _save_prompt("package", tmp_path, aim_dir, slot, _body(shot))
    rejected = AcpError("The model could not process an image", transient=False)
    rejected.structural_terminal = True
    rejected.image_format_unsupported = True
    _first_stream_raises(client, rejected)

    with (
        _quiet_sel(),
        patch.object(chat_runner, "_start_next_queued_turn", new=AsyncMock(return_value=True)),
        patch.object(chat_runner, "_recovery_delay", new=AsyncMock()),
    ):
        await chat_runner._run_chat(state, slot, mention)
        assert len(slot._queue) == 1, "no recovery replays the turn"
        assert (slot._queue[0].get("meta") or {}).get(_MARK) is True
        await _drain(state, slot)

    state.sessions.discard_conversation.assert_awaited_once()
    prompts = _sent(client)
    assert len(prompts) == 2
    _sent_as_text(prompts[1], shot)


@pytest.mark.usefixtures("close_skills_loaders")
@pytest.mark.parametrize(
    ("source", "blocks"),
    [("package", ["text"]), ("owner", ["text", "image"])],
)
@pytest.mark.asyncio
async def test_prompts_get_sends_a_package_prompt_body_as_context(
    tmp_path, aim_dir, source, blocks
):
    shot = _picture(tmp_path)
    state, client, slot = _chat(tmp_path)
    mention = _save_prompt(source, tmp_path, aim_dir, slot, _body(shot))

    await _send(state, slot, f"/prompts get {mention[1:]}", busy=False)

    [prompt] = _sent(client)
    assert "Execute the following instructions:" in prompt
    assert [b["type"] for b in build_prompt_blocks(prompt)] == blocks
