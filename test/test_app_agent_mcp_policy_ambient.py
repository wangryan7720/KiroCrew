"""``neutralizeAmbient`` in an agent's MCP policy entry, and a policy that cannot be read.

What is pinned: without the key an entry is applied exactly as before; with it every
server of the global MCP config that the entry does not grant and the agent does not
declare itself is neutralized, a server reached at a ``url`` included, with the tool
list an explicit ``neutralize`` entry gives it; it only removes reach, so a grant and
the agent's own servers stay; any value but ``false`` turns it on; and a policy file, an
``agents`` map or an entry that cannot be read grants nothing, neutralizes every ambient
server and leaves a denial in the security event log.
"""

from __future__ import annotations

from typing import Any

import pytest

from kiro_crew.apps import agent_mcp_policy_entry, bridges, bridges_agents

_AMBIENT = {
    "granted-srv": {"command": "g", "args": ["--serve"]},
    "other-srv": {"command": "o", "env": {"TOKEN": "x"}},
    "remote-srv": {"url": "https://mcp.example.test/mcp"},
    "own-srv": {"command": "global-own"},
    "placeholder-srv": {"disabledTools": ["t"]},
    "catalog-srv": {"type": "registry"},
}


class _Rows:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log_api_access(self, **kwargs: Any) -> None:
        self.rows.append(kwargs)


@pytest.fixture()
def ambient(monkeypatch):
    monkeypatch.setattr(bridges, "_global_mcp_specs", lambda: dict(_AMBIENT))


@pytest.fixture()
def rows(monkeypatch):
    sink = _Rows()
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: sink)
    return sink.rows


def _agent() -> dict[str, Any]:
    return {
        "name": "a",
        "tools": ["@own-srv", "@other-srv"],
        "allowedTools": ["@other-srv/read"],
        "mcpServers": {"own-srv": {"command": "app-own"}},
    }


def _apply(entry: Any) -> dict[str, Any]:
    return bridges._apply_agent_mcp_policy(_agent(), "a", {"agents": {"a": entry}})


def test_an_entry_without_the_key_is_applied_as_before(ambient) -> None:
    out = _apply({"servers": {"granted-srv": {}}})
    assert set(out["mcpServers"]) == {"own-srv", "granted-srv"}
    assert "@other-srv" in out["tools"]


def test_every_ungranted_ambient_server_is_neutralized(ambient) -> None:
    out = _apply({"servers": {"granted-srv": {}}, "neutralizeAmbient": True})
    servers = out["mcpServers"]
    assert servers["granted-srv"]["command"] == "g"
    assert "disabled" not in servers["granted-srv"]
    for name in ("other-srv", "remote-srv", "catalog-srv"):
        assert servers[name]["disabled"] is True, name
        assert servers[name]["disabledTools"] == [], name
    assert servers["remote-srv"]["url"] == _AMBIENT["remote-srv"]["url"]
    assert servers["catalog-srv"]["type"] == "registry"
    # The agent's own declaration is not ambient, and a placeholder launches nothing.
    assert servers["own-srv"] == {"command": "app-own"}
    assert "placeholder-srv" not in servers
    assert "@granted-srv" in out["tools"] and "@own-srv" in out["tools"]
    assert "@other-srv" not in out["tools"]
    assert "@other-srv/read" not in out["allowedTools"]


def test_an_explicit_neutralize_list_is_kept_for_its_server(ambient) -> None:
    out = _apply({"neutralize": {"other-srv": ["read", "write"]}, "neutralizeAmbient": True})
    assert out["mcpServers"]["other-srv"]["disabledTools"] == ["read", "write"]
    assert out["mcpServers"]["granted-srv"]["disabled"] is True


@pytest.mark.parametrize("value", [True, "true", 1, None, {}])
def test_any_value_but_false_turns_it_on(ambient, value) -> None:
    out = _apply({"neutralizeAmbient": value})
    assert out["mcpServers"]["other-srv"]["disabled"] is True


def test_false_leaves_the_ambient_servers_alone(ambient) -> None:
    out = _apply({"neutralizeAmbient": False})
    assert "other-srv" not in out["mcpServers"]


def test_a_url_server_an_explicit_entry_names_is_neutralized_too(ambient) -> None:
    out = _apply({"neutralize": {"remote-srv": ["search"]}})
    assert out["mcpServers"]["remote-srv"]["disabled"] is True
    assert out["mcpServers"]["remote-srv"]["disabledTools"] == ["search"]


@pytest.mark.parametrize(
    "policy",
    [
        {"agents": ["a"]},
        {"agents": []},
        {"agents": None},
        {"agents": {"a": ["granted-srv"]}},
        {"agents": {"a": None}},
        {"agents": {"a": []}},
        {"agents": {"a": {"servers": ["granted-srv"]}}},
        {"agents": {"a": {"servers": None}}},
        {"agents": {"a": {"servers": {"granted-srv": {}}, "neutralize": "everything"}}},
        {"agents": {"a": {"servers": {"granted-srv": {}}, "neutralize": []}}},
        {"agents": {"a": {"neutralizeAmbient": True, "servers": {"granted-srv": None}}}},
        {"agents": {"a": {"servers": {"granted-srv": {}, "other-srv": "yes"}}}},
    ],
)
def test_a_damaged_policy_grants_nothing_and_neutralizes_everything(ambient, rows, policy) -> None:
    out = bridges._apply_agent_mcp_policy(_agent(), "a", policy)
    servers = out["mcpServers"]
    for name in ("granted-srv", "other-srv", "remote-srv"):
        assert servers[name]["disabled"] is True, name
    assert servers["own-srv"] == {"command": "app-own"}
    assert "@granted-srv" not in out["tools"]
    assert [r["operation"] for r in rows] == ["app_mcp_policy_unreadable"]
    assert rows[0]["outcome"] == "denied"


def test_an_absent_or_empty_entry_declares_nothing(ambient, rows) -> None:
    for policy in ({}, {"agents": {}}, {"agents": {"b": {"neutralizeAmbient": True}}}):
        out = bridges._apply_agent_mcp_policy(_agent(), "a", policy)
        assert "other-srv" not in out["mcpServers"]
    assert rows == []


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b'"text"', b"\xff\xfe{}"])
def test_an_unreadable_policy_file_grants_nothing_and_is_recorded(
    tmp_path, monkeypatch, ambient, rows, content
) -> None:
    monkeypatch.setattr(bridges, "app_dir", lambda name: tmp_path / name)
    policy_file = tmp_path / "doc-store" / "data" / bridges.AGENT_MCP_POLICY_FILE
    policy_file.parent.mkdir(parents=True)
    policy_file.write_bytes(content)
    policy = bridges_agents._agent_mcp_policy("doc-store")
    assert policy == agent_mcp_policy_entry.unreadable_policy()
    assert [r["operation"] for r in rows] == ["app_mcp_policy_unreadable"]
    assert "doc-store" in rows[0]["resources"]
    out = bridges._apply_agent_mcp_policy(_agent(), "a", policy)
    assert out["mcpServers"]["other-srv"]["disabled"] is True
    assert len(rows) == 1


def test_an_absent_policy_file_declares_nothing(tmp_path, monkeypatch, rows) -> None:
    monkeypatch.setattr(bridges, "app_dir", lambda name: tmp_path / name)
    assert bridges_agents._agent_mcp_policy("doc-store") == {}
    assert rows == []


def test_the_ambient_servers_are_read_from_the_kiro_home_a_session_loads(
    tmp_path, monkeypatch
) -> None:
    redirected = tmp_path / "pod-kiro"
    (redirected / "settings").mkdir(parents=True)
    (redirected / "settings" / "mcp.json").write_text(
        '{"mcpServers": {"pod-only-srv": {"command": "p"}}}', encoding="utf-8"
    )
    (tmp_path / "home" / ".kiro" / "settings").mkdir(parents=True)
    (tmp_path / "home" / ".kiro" / "settings" / "mcp.json").write_text(
        '{"mcpServers": {"host-only-srv": {"command": "h"}}}', encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KIRO_HOME", str(redirected))
    assert set(bridges_agents._global_mcp_specs()) == {"pod-only-srv"}
    out = _apply({"neutralizeAmbient": True})
    assert out["mcpServers"]["pod-only-srv"]["disabled"] is True
    assert "host-only-srv" not in out["mcpServers"]


def test_the_key_is_published_at_level_twenty_five() -> None:
    from kiro_crew.apps.app_sdk_level import APP_SDK_LEVEL

    assert agent_mcp_policy_entry.POLICY_KEY_LEVELS == {"neutralizeAmbient": 25}
    assert APP_SDK_LEVEL >= 25


def test_the_pin_tool_holds_a_tree_that_names_the_key_at_its_level(monkeypatch, tmp_path) -> None:
    from builtin_adoption_helpers import NAME, repository_manifest, write_tree
    from test_builtin_adoption_pins import _pin_tool

    tool = _pin_tool(monkeypatch)
    for key, level in sorted(agent_mcp_policy_entry.POLICY_KEY_LEVELS.items()):
        source = f"policy = {{'agents': {{'a': {{'{key}': True}}}}}}\n"
        tree = write_tree(tmp_path / key, repository_manifest(), {"backend/_host.py": source})
        uses = tool._seam_level_uses(tree)
        seam = f"agent_mcp_policy.json {key}"
        assert uses[seam] == level
        refusal = tool._sdk_level_refusal(NAME, level - 1, uses)
        assert refusal is not None and f"--min-sdk-level {level}" in refusal and seam in refusal
        assert tool._sdk_level_refusal(NAME, level, uses) is None
    tests_only = write_tree(
        tmp_path / "tests-only",
        repository_manifest(),
        {"tests/fakehost.py": "policy = {'neutralizeAmbient': True}\n"},
    )
    assert "agent_mcp_policy.json neutralizeAmbient" not in tool._seam_level_uses(tests_only)
