"""The grant, the refusals and the surface of the sandboxed child handle (seam level 25).

``permissions.sandboxedChildren`` is read from the app's live manifest with the
owner's enable marker on every start, and every refusal leaves one denial row and
starts nothing; the arguments are checked before the grant; the handle runs in the
chokepoint with the tier, the environment and the rlimit profile the host chooses; the
two spellings name the app the gateway named; the install summary, the trust prompt's
catalog projection and E9 all carry the grant; and app teardown, uninstall and gateway
shutdown stop what an app left running in this process. No child process is started
here: ``test_app_sandboxed_child.py`` drives real ones.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app_bridges_helpers import _stub_venv_probe  # noqa: F401
from app_bridges_helpers import app_env_fixture  # noqa: F401
from app_bridges_helpers import _make_app_source

from kiro_crew import _process_group_supervisor, platform_compat, sandbox
from kiro_crew.apps import backend_sdk as sdk
from kiro_crew.apps import host_exec_grants, official_catalog, sandboxed_child_host, teardown
from kiro_crew.apps.backend_sdk import children
from kiro_crew.apps.builtin_adoption_baseline import GrantBaseline
from kiro_crew.apps.builtin_adoption_checks import widening_refusal
from kiro_crew.apps.context import AppContext
from kiro_crew.apps.manager import install_app
from kiro_crew.apps.manifest import AppManifest, Permissions
from kiro_crew.apps.permissions import format_permissions_summary
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

APP = "test-app"


class _Rebound:
    """A stand-in for a module, bound in the module under test alone (D11)."""

    def __init__(self, real: object, **overrides: object) -> None:
        self._real = real
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


class _Prepared(Exception):
    """Raised by the stand-in chokepoint once it has recorded what it was given."""


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=FALLBACK_TIMEOUT_SECS))


@pytest.fixture
def denials(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The handle's own denial rows, as the Security Event Log receives them."""
    rows: list[dict[str, Any]] = []

    def record(**row: Any) -> None:
        if row.get("resources") == "action='sandboxed_child'":
            rows.append(row)

    monkeypatch.setattr("kiro_crew.sel.sel", lambda: SimpleNamespace(log_api_access=record))
    return rows


@pytest.fixture
def prepared(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every call into the chokepoint; the stand-in raises so no child is started."""
    calls: list[dict[str, Any]] = []

    async def chokepoint(argv, mode=None, **options):
        calls.append({"argv": list(argv), "mode": mode, **options})
        raise _Prepared

    monkeypatch.setattr(
        children, "sandbox", _Rebound(sandbox, sandboxed_spawn_argv_async=chokepoint)
    )
    return calls


@pytest.fixture
def granted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        children,
        "host",
        _Rebound(sandboxed_child_host, denial_cause=lambda _name: None),
    )
    monkeypatch.setattr(
        children,
        "_process_group_supervisor",
        _Rebound(_process_group_supervisor, can_reap=lambda: True),
    )


def _install(tmp_path: Path, *, declared: bool) -> None:
    permissions = {"cron": True, **({"sandboxedChildren": True} if declared else {})}
    install_app(_make_app_source(tmp_path, name=APP, permissions=permissions))
    host_exec_grants.grant_host_exec(APP)


# ── the grant ───────────────────────────────────────────────────────────────


def test_the_grant_is_the_declaration_and_the_owners_enable(tmp_path, app_env) -> None:
    _install(tmp_path, declared=True)
    assert sandboxed_child_host.denial_cause(APP) is None
    host_exec_grants.revoke_host_exec(APP)
    assert sandboxed_child_host.denial_cause(APP) == sandboxed_child_host.NOT_ENABLED


def test_an_app_that_does_not_declare_it_is_refused(tmp_path, app_env) -> None:
    _install(tmp_path, declared=False)
    assert sandboxed_child_host.denial_cause(APP) == sandboxed_child_host.NOT_DECLARED


def test_a_manifest_that_cannot_be_read_is_refused(monkeypatch, app_env) -> None:
    assert sandboxed_child_host.denial_cause("no-such-app") == sandboxed_child_host.GRANT_UNREADABLE

    def unreadable(_name: str) -> None:
        raise OSError("unreadable")

    monkeypatch.setattr("kiro_crew.apps.manager.get_app_manifest", unreadable)
    assert sandboxed_child_host.denial_cause(APP) == sandboxed_child_host.GRANT_UNREADABLE


def test_only_the_literal_true_declares_it() -> None:
    assert Permissions.from_dict({"sandboxedChildren": True}).sandboxedChildren is True
    for loose in ("true", 1, None, "yes"):
        assert Permissions.from_dict({"sandboxedChildren": loose}).sandboxedChildren is False
    assert Permissions.from_dict({"sandboxedChildren": True}).to_dict() == {
        "sandboxedChildren": True
    }
    assert "sandboxedChildren" not in Permissions().to_dict()


@pytest.mark.parametrize(
    ("cause", "reason"),
    [
        (sandboxed_child_host.NOT_DECLARED, "permissions.sandboxedChildren"),
        (sandboxed_child_host.NOT_ENABLED, "not enabled by the owner"),
        (sandboxed_child_host.GRANT_UNREADABLE, "could not be read"),
    ],
)
def test_each_grant_refusal_leaves_one_row_and_starts_nothing(
    monkeypatch, denials, prepared, cause, reason
) -> None:
    monkeypatch.setattr(
        children, "host", _Rebound(sandboxed_child_host, denial_cause=lambda _name: cause)
    )
    with pytest.raises(children.SandboxedChildRefused) as refused:
        _run(children.start_child(APP, ["tool"], source="app_context"))
    assert refused.value.reason == cause
    assert prepared == []
    assert [(r["caller"], r["operation"], r["outcome"], r["source"]) for r in denials] == [
        (APP, "app_execution_admission", "denied", "app_context")
    ]
    assert reason in denials[0]["error"]


@pytest.mark.skipif(not platform_compat.IS_POSIX, reason="the POSIX reap check")
def test_a_host_that_cannot_pin_a_signal_is_refused_with_one_row(
    monkeypatch, denials, prepared
) -> None:
    monkeypatch.setattr(
        children, "host", _Rebound(sandboxed_child_host, denial_cause=lambda _name: None)
    )
    monkeypatch.setattr(
        children,
        "_process_group_supervisor",
        _Rebound(_process_group_supervisor, can_reap=lambda: False),
    )
    with pytest.raises(children.SandboxedChildRefused) as refused:
        _run(children.start_child(APP, ["tool"], source="app_backend"))
    assert refused.value.reason == sandboxed_child_host.UNSUPPORTED_HOST
    assert prepared == []
    assert [(r["outcome"], r["source"]) for r in denials] == [("denied", "app_backend")]


def test_a_refusal_stands_when_the_audit_cannot_be_written(monkeypatch, prepared) -> None:
    def unavailable(**_row: Any) -> None:
        raise OSError("log unavailable")

    monkeypatch.setattr("kiro_crew.sel.sel", lambda: SimpleNamespace(log_api_access=unavailable))
    monkeypatch.setattr(
        children,
        "host",
        _Rebound(
            sandboxed_child_host, denial_cause=lambda _name: sandboxed_child_host.NOT_DECLARED
        ),
    )
    with pytest.raises(children.SandboxedChildRefused):
        _run(children.start_child(APP, ["tool"], source="app_context"))
    assert prepared == []


# ── the arguments, before the grant ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("argv", "options", "error"),
    [
        ("tool --flag", {}, TypeError),
        ([], {}, TypeError),
        (["tool\x00"], {}, ValueError),
        ([""], {}, ValueError),
        (["tool"], {"mode": "off"}, ValueError),
        (["tool"], {"max_line_chars": 0}, ValueError),
        (["tool"], {"max_line_chars": True}, ValueError),
        (["tool"], {"max_line_chars": children.MAX_LINE_CHARS + 1}, ValueError),
        (["tool"], {"max_buffered_lines": children.MAX_BUFFERED_LINES + 1}, ValueError),
        (["tool"], {"max_line_chars": 1024 * 1024, "max_buffered_lines": 4096}, ValueError),
        (["tool"], {"max_output_bytes": children.MAX_OUTPUT_BYTES + 1}, ValueError),
        (["tool"], {"stop_grace": 31}, ValueError),
        (["tool"], {"stop_grace": float("nan")}, ValueError),
        (["tool"], {"timeout": -1}, ValueError),
        (["tool"], {"timeout": float("inf")}, ValueError),
        (["tool"], {"input": "text"}, TypeError),
        (["tool"], {"env": {"A": 1}}, TypeError),
        (["tool"], {"merge_stderr": 1}, TypeError),
    ],
)
def test_a_refused_argument_raises_before_the_grant_is_read(
    monkeypatch, prepared, argv, options, error
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(
        children,
        "host",
        _Rebound(sandboxed_child_host, denial_cause=lambda name: asked.append(name)),
    )
    with pytest.raises(error):
        _run(children.start_child(APP, argv, source="app_context", **options))
    assert asked == [] and prepared == []


@pytest.mark.parametrize(
    "lift", ["extra_visible_dirs", "extra_private_dirs", "extra_writable_dirs", "profile", "pid"]
)
def test_no_option_lifts_a_mask_picks_a_profile_or_names_a_process(lift) -> None:
    with pytest.raises(TypeError):
        _run(children.start_child(APP, ["tool"], source="app_context", **{lift: ()}))
    with pytest.raises(TypeError):
        _run(sdk.start_sandboxed_child(["tool"], **{lift: ()}))


# ── what the host chooses ───────────────────────────────────────────────────


def test_the_chokepoint_gets_the_tier_and_a_minimal_environment(
    monkeypatch, granted, prepared
) -> None:
    monkeypatch.setenv("SOME_TOKEN_THE_BACKEND_HOLDS", "x")
    with pytest.raises(_Prepared):
        _run(children.start_child(APP, ["tool", "-v"], source="app_context", mode="strict"))
    (call,) = prepared
    assert call["argv"] == ["tool", "-v"] and call["mode"] == "strict"
    assert "SOME_TOKEN_THE_BACKEND_HOLDS" not in call["env"]
    assert call["env"] == sdk.minimal_env()
    assert set(call) <= {"argv", "mode", "env", "strip_python_env", "extra_hidden_dirs"}


def test_an_environment_the_app_passes_is_the_base_the_chokepoint_scrubs(granted, prepared) -> None:
    with pytest.raises(_Prepared):
        _run(children.start_child(APP, ["tool"], source="app_context", env={"ONLY": "this"}))
    assert prepared[0]["env"] == {"ONLY": "this"}


def test_the_rlimit_profile_is_the_one_the_apps_own_backend_gets(monkeypatch) -> None:
    from kiro_crew.apps import builtin_host_grants

    monkeypatch.setattr(builtin_host_grants, "build_rlimit_apps", lambda: frozenset({APP}))
    assert children._rlimit_profile(APP) == sandbox.RLIMIT_PROFILE_BUILD
    assert children._rlimit_profile("other-app") == sandbox.RLIMIT_PROFILE_TOOL

    def unreadable() -> frozenset[str]:
        raise ValueError("malformed grant")

    monkeypatch.setattr(builtin_host_grants, "build_rlimit_apps", unreadable)
    assert children._rlimit_profile(APP) == sandbox.RLIMIT_PROFILE_TOOL


# ── the two spellings ───────────────────────────────────────────────────────


def test_the_backend_spelling_names_the_app_the_gateway_named(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    async def start(name, argv, *, source, **_options):
        seen.append((name, source))
        return "child"

    monkeypatch.setattr(children, "start_child", start)
    monkeypatch.delenv("KIROCREW_APP_NAME", raising=False)
    with pytest.raises(LookupError):
        _run(sdk.start_sandboxed_child(["tool"]))
    monkeypatch.setenv("KIROCREW_APP_NAME", "Not An App")
    with pytest.raises(LookupError):
        _run(sdk.start_sandboxed_child(["tool"]))
    monkeypatch.setenv("KIROCREW_APP_NAME", APP)
    assert _run(sdk.start_sandboxed_child(["tool"])) == "child"
    assert seen == [(APP, "app_backend")]


def test_the_context_spelling_names_its_own_app(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    async def start(name, argv, *, source, **_options):
        seen.append((name, source))
        return "child"

    monkeypatch.setattr(children, "start_child", start)
    ctx = AppContext(name=APP, data_dir=Path("unused"))
    assert _run(ctx.start_sandboxed_child(["tool"])) == "child"
    assert seen == [(APP, "app_context")]
    with pytest.raises(TypeError):
        _run(ctx.start_sandboxed_child(["tool"], source="app_backend"))


# ── shown at install ────────────────────────────────────────────────────────


def _manifest(**permissions: Any) -> AppManifest:
    return AppManifest.from_dict(
        {"name": APP, "version": "1.0.0", "displayName": "Test", "permissions": permissions}
    )


def test_the_install_summary_and_the_trust_prompt_name_the_grant() -> None:
    assert "long-lived programs" in format_permissions_summary(_manifest(sandboxedChildren=True))
    assert "long-lived programs" not in format_permissions_summary(_manifest())
    disclosed = official_catalog._disclosed_permissions_manifest(
        {"permissions": {"sandboxedChildren": True}}
    )
    assert disclosed == {"permissions": {"sandboxedChildren": True}}
    assert (
        official_catalog._disclosed_permissions_manifest(
            {"permissions": {"sandboxedChildren": "true"}}
        )
        is None
    )


def test_an_adopted_copy_may_not_gain_the_grant_its_wheel_copy_lacks() -> None:
    def baseline(**permissions: Any) -> GrantBaseline:
        return GrantBaseline(permissions=Permissions.from_dict(permissions), grants={}, approved={})

    adopted = _manifest(sandboxedChildren=True)
    assert widening_refusal(adopted, baseline()) == "permission_widening"
    assert widening_refusal(adopted, baseline(sandboxedChildren=True)) is None


# ── what stops them ─────────────────────────────────────────────────────────


class _FakeChild:
    def __init__(self, confirms: bool) -> None:
        self.confirms = confirms
        self.reasons: list[str] = []

    def _request_stop(self, reason: str) -> None:
        self.reasons.append(reason)

    async def _until_stopped(self) -> bool:
        return self.confirms


def test_stopping_an_apps_children_asks_each_and_counts_the_unconfirmed(monkeypatch) -> None:
    monkeypatch.setattr(sandboxed_child_host, "_REGISTRY", sandboxed_child_host._Registry())
    done, stuck, other = _FakeChild(True), _FakeChild(False), _FakeChild(True)
    assert sandboxed_child_host.register(APP, done, 0)
    assert sandboxed_child_host.register(APP, stuck, 0)
    assert sandboxed_child_host.register("other-app", other, 0)
    assert _run(sandboxed_child_host.stop_app_children(APP)) == 1
    assert done.reasons == stuck.reasons == [sandboxed_child_host.TEARDOWN]
    assert other.reasons == []
    assert _run(sandboxed_child_host.stop_app_children("no-children")) == 0
    assert _run(sandboxed_child_host.stop_all_children()) == 1
    for child in (done, stuck, other):
        sandboxed_child_host.unregister(APP, child)
        sandboxed_child_host.unregister("other-app", child)
    assert sandboxed_child_host._REGISTRY.live == {}


def test_a_teardown_refuses_what_registers_after_it_read_the_app(monkeypatch) -> None:
    monkeypatch.setattr(sandboxed_child_host, "_REGISTRY", sandboxed_child_host._Registry())
    before = sandboxed_child_host.teardown_count(APP)
    assert _run(sandboxed_child_host.stop_app_children(APP)) == 0
    assert sandboxed_child_host.teardown_count(APP) == before + 1
    assert not sandboxed_child_host.register(APP, _FakeChild(True), before)
    assert sandboxed_child_host.live_children(APP) == ()
    assert sandboxed_child_host.register(APP, _FakeChild(True), before + 1)


def test_a_start_whose_grant_read_races_a_teardown_is_refused(
    monkeypatch, denials, prepared
) -> None:
    monkeypatch.setattr(sandboxed_child_host, "_REGISTRY", sandboxed_child_host._Registry())

    def granted_while_torn_down(name: str) -> None:
        sandboxed_child_host._REGISTRY.teardowns[name] = 7
        return None

    monkeypatch.setattr(
        children,
        "host",
        _Rebound(sandboxed_child_host, denial_cause=granted_while_torn_down),
    )
    monkeypatch.setattr(
        children,
        "_process_group_supervisor",
        _Rebound(_process_group_supervisor, can_reap=lambda: True),
    )
    with pytest.raises(children.SandboxedChildRefused) as refused:
        _run(children.start_child(APP, ["tool"], source="app_context"))
    assert refused.value.reason == sandboxed_child_host.NOT_ENABLED
    assert prepared == [] and len(denials) == 1
    assert sandboxed_child_host.live_children(APP) == ()


def test_teardown_and_uninstall_report_a_child_that_did_not_stop(monkeypatch) -> None:
    asked: list[str] = []

    async def left(name: str) -> int:
        asked.append(name)
        return 2

    monkeypatch.setattr(sandboxed_child_host, "stop_app_children", left)
    note = _run(teardown.stop_sandboxed_children(APP))
    assert note is not None and "2 sandboxed child" in note

    async def disabled(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(teardown, "on_app_disable", disabled)
    monkeypatch.setattr(teardown, "notify_app_disabled", nothing)
    monkeypatch.setattr(teardown, "loaded_hook_manifest", lambda _name: None)
    result = _run(teardown.stop_app_hooks_for_uninstall(APP))
    assert asked == [APP, APP]
    assert any("2 sandboxed child" in failure for failure in result.failures)


def test_gateway_shutdown_stops_every_app_child(monkeypatch) -> None:
    from kiro_crew.apps import hooks_integration

    stopped: list[bool] = []

    async def stop_all() -> int:
        stopped.append(True)
        return 0

    async def nothing(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(sandboxed_child_host, "stop_all_children", stop_all)
    monkeypatch.setattr(hooks_integration, "list_apps", lambda: [])
    monkeypatch.setattr(hooks_integration, "_stop_spawned_backends", nothing)
    _run(hooks_integration.on_gateway_shutdown())
    assert stopped == [True]


# ── the level ───────────────────────────────────────────────────────────────


def test_the_sdk_names_and_the_context_seam_are_level_25() -> None:
    for name in ("start_sandboxed_child", "SandboxedChild", "SandboxedChildRefused"):
        assert sdk._EXPORT_LEVELS[name] == 25 <= sdk.SDK_LEVEL, name
        assert getattr(sdk, name) is getattr(children, name)
    assert sdk.SandboxedChildRefused is sandboxed_child_host.SandboxedChildRefused
    assert issubclass(sdk.SandboxedChildRefused, PermissionError)
