"""What the host keeps for an app's long-lived sandboxed children (App Kit seam level 25).

An app starts one through ``ctx.start_sandboxed_child`` in-process or
``backend_sdk.start_sandboxed_child`` in a spawned backend
(``apps/backend_sdk/children.py``). This module holds the host's half of it, and
imports nothing that spawns, so teardown can ask it about an app that never started a
child without loading the spawn stack:

* the grant: ``permissions.sandboxedChildren`` declared as the literal ``true`` in the
  app's live manifest, while the owner's enable stands (the sandbox-sealed marker
  ``host_exec_grants.host_exec_granted``, never the forgeable ``installed.json``). It
  is read on every start, so a manifest edit or a disable applies to the next one;
* :class:`SandboxedChildRefused` and its one Security Event Log denial row per refusal,
  in the form the host's own execution admission writes;
* the per-process registry of live children by app name, which app teardown, uninstall
  and gateway shutdown stop (:func:`stop_app_children`, :func:`stop_all_children`). A
  child is also ended by the operating system when the process that started it exits
  (``apps/backend_sdk/children.py``), so a registry this process never got to stop
  leaves no orphan.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)

#: The manifest permission that grants the handle.
PERMISSION = "sandboxedChildren"

#: :attr:`SandboxedChildRefused.reason`: the live manifest does not declare the grant.
NOT_DECLARED = "not_declared"
#: The owner's enable marker is absent or unreadable.
NOT_ENABLED = "not_enabled"
#: The manifest could not be read, or the check itself failed.
GRANT_UNREADABLE = "grant_unreadable"
#: This host cannot stop the child's tree safely: no pinned signal (``pidfd``) on POSIX,
#: or no Job object could hold it on Windows.
UNSUPPORTED_HOST = "unsupported_host"

_REASON_TEXT = {
    NOT_DECLARED: "the app's manifest does not declare permissions.sandboxedChildren",
    NOT_ENABLED: "app not enabled by the owner",
    GRANT_UNREADABLE: "the app's sandboxed-children grant could not be read",
    UNSUPPORTED_HOST: "this host cannot stop a sandboxed child's process tree safely",
}

#: The admission record's ``resources`` for this action, in the form
#: ``apps.execution.app_execution_denied`` writes (``action=<name>``).
_AUDIT_RESOURCES = f"action={'sandboxed_child'!r}"


class SandboxedChildRefused(PermissionError):
    """No child was started: the grant, the owner's enable or the host refused it.

    ``reason`` is one of :data:`NOT_DECLARED`, :data:`NOT_ENABLED`,
    :data:`GRANT_UNREADABLE` and :data:`UNSUPPORTED_HOST`. The refusal is already in
    the Security Event Log when this is raised.
    """

    def __init__(self, app_name: str, reason: str) -> None:
        super().__init__(f"app {app_name}: sandboxed child refused: {_REASON_TEXT[reason]}")
        self.reason = reason


def denial_cause(app_name: str) -> str | None:
    """Why *app_name* may not start a sandboxed child now, or ``None`` when it may.

    Read live on every call: the app's installed manifest first, then the owner's
    enable marker. Anything that cannot be read refuses. Blocking.
    """
    try:
        from kiro_crew.apps import host_exec_grants, manager

        manifest = manager.get_app_manifest(app_name)
        if manifest is None:
            return GRANT_UNREADABLE
        if manifest.permissions.sandboxedChildren is not True:
            return NOT_DECLARED
        if not host_exec_grants.host_exec_granted(app_name):
            return NOT_ENABLED
        return None
    except Exception:  # noqa: BLE001 - an unreadable grant refuses
        logger.warning("could not read the sandboxed-children grant of %s", app_name, exc_info=True)
        return GRANT_UNREADABLE


def refusal(app_name: str, reason: str, *, source: str) -> SandboxedChildRefused:
    """The refusal to raise for *reason*, after its one denial row is written.

    ``app_execution_admission`` with the app as the caller, as the host's admission
    and ``ctx.refresh_agents`` write theirs; *source* is ``app_context`` for an
    in-process start and ``app_backend`` for a spawned backend's. Best effort, as the
    host's admission audit is: the refusal stands whether or not the row was written.
    """
    try:
        from kiro_crew.sel import sel

        sel().log_api_access(
            caller=app_name,
            operation="app_execution_admission",
            outcome="denied",
            source=source,
            resources=_AUDIT_RESOURCES,
            error=_REASON_TEXT[reason],
        )
    except Exception:  # noqa: BLE001 - the refusal must survive audit unavailability
        logger.debug("sandboxed child denial audit failed", exc_info=True)
    return SandboxedChildRefused(app_name, reason)


class _LiveChild(Protocol):
    """What the registry needs of a live child: a stop request and its completion."""

    def _request_stop(self, reason: str) -> None: ...

    async def _until_stopped(self) -> bool: ...


#: Live children of this process, by the app name they were started for.
_LIVE: dict[str, set[Any]] = {}

#: ``stop_reason`` of a child ended by its app's teardown or the gateway's shutdown.
TEARDOWN = "teardown"


def register(app_name: str, child: _LiveChild) -> None:
    _LIVE.setdefault(app_name, set()).add(child)


def unregister(app_name: str, child: _LiveChild) -> None:
    children = _LIVE.get(app_name)
    if children is not None:
        children.discard(child)
        if not children:
            _LIVE.pop(app_name, None)


async def stop_app_children(app_name: str) -> int:
    """Stop every live child this process started for *app_name*.

    Each one's tree is asked to end at once, and the call waits for all of them
    together, each under its own stop grace plus the reap margin, as its ``stop()``
    waits. Returns how many did not confirm their tree was gone (``0`` when the app
    started none). Never raises for a child.
    """
    children = tuple(_LIVE.get(app_name, ()))
    if not children:
        return 0
    for child in children:
        child._request_stop(TEARDOWN)
    results = await asyncio.gather(
        *(child._until_stopped() for child in children), return_exceptions=True
    )
    left = sum(1 for result in results if result is not True)
    if left:
        logger.warning("app %s: %d sandboxed child tree(s) did not confirm a stop", app_name, left)
    return left


async def stop_all_children() -> int:
    """:func:`stop_app_children` for every app with a live child in this process."""
    names = tuple(_LIVE)
    if not names:
        return 0
    counts = await asyncio.gather(*(stop_app_children(name) for name in names))
    return sum(counts)
