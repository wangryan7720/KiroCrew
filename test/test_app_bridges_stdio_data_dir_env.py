"""An app's own stdio MCP server is told its data directory by env (seam level 25).

A spawned backend finds the data home in ``KIROCREW_HOME``; a stdio MCP server has no
context, so it looked the app's data directory up by private name. Registration now
names it in ``KIROCREW_APP_DATA_DIR``. What is pinned: the value is the folder
``ctx.data_dir`` is, for the registering app; the manifest's own variables stay; a
manifest that names the variable itself is overridden, so it cannot point its server at
another folder; and an http server gets no env.
"""

from __future__ import annotations

import json

from app_bridges_helpers import _stub_venv_probe  # noqa: F401
from app_bridges_helpers import app_env_fixture  # noqa: F401
from app_bridges_helpers import _make_app_source

from kiro_crew.apps.bridges import APP_DATA_DIR_ENV, _register_mcp_servers
from kiro_crew.apps.manager import APP_MANIFEST_FILENAME, app_dir, install_app
from kiro_crew.apps.manifest import AppManifest

APP = "test-app"


def _registered(tmp_path, app_env, monkeypatch, servers: dict) -> dict:
    import kiro_crew.apps.backend as backend_mod
    import kiro_crew.apps.bridges as bmod

    mcp_path = tmp_path / "mcp.json"
    monkeypatch.setattr(bmod, "_mcp_json_path", lambda: mcp_path)
    monkeypatch.setattr(backend_mod, "get_app_backend_port", lambda _n: 9000)
    install_app(_make_app_source(tmp_path, mcpServers=servers))
    manifest = AppManifest.from_json_file(app_env["home"] / "apps" / APP / APP_MANIFEST_FILENAME)
    _register_mcp_servers(APP, manifest)
    return json.loads(mcp_path.read_text(encoding="utf-8"))["mcpServers"]


def test_a_stdio_server_is_told_the_apps_own_data_directory(tmp_path, app_env, monkeypatch):
    written = _registered(
        tmp_path,
        app_env,
        monkeypatch,
        {"store": {"command": "/opt/bin/store-mcp", "env": {"MODE": "x"}}},
    )
    env = written[f"{APP}:store"]["env"]
    # The folder ``ctx.data_dir`` is: ``app_dir(<app>) / "data"`` under the data home.
    assert env[APP_DATA_DIR_ENV] == str(app_dir(APP) / "data")
    assert app_dir(APP).parent.parent.samefile(app_env["home"])
    assert env["MODE"] == "x"


def test_a_manifest_cannot_point_the_variable_elsewhere(tmp_path, app_env, monkeypatch):
    elsewhere = str(app_env["home"] / "apps" / "other-app" / "data")
    written = _registered(
        tmp_path,
        app_env,
        monkeypatch,
        {"store": {"command": "/opt/bin/store-mcp", "env": {APP_DATA_DIR_ENV: elsewhere}}},
    )
    env = written[f"{APP}:store"]["env"]
    assert env[APP_DATA_DIR_ENV] == str(app_dir(APP) / "data") != elsewhere


def test_an_http_server_gets_no_env(tmp_path, app_env, monkeypatch):
    written = _registered(
        tmp_path, app_env, monkeypatch, {"remote": {"url": "http://localhost:9000/mcp"}}
    )
    assert "env" not in written[f"{APP}:remote"]
