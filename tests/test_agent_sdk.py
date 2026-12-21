"""Offline checks of the agent-sdk backend (no API call): tool registration, handler -> EditSession,
budget enforcement through the SDK tool layer, isolation options, env-only credentials."""
import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

pytest.importorskip("claude_agent_sdk")

from agent_sdk.client import AgentSdkClient, MissingCredentials, build_server  # noqa: E402
from tests.test_smoke import make_session  # noqa: E402


def call(tools, name, args):
    """Call one registered SDK tool handler directly (what the SDK's MCP layer does)."""
    return asyncio.run({t.name: t for t in tools}[name].handler(args))


def test_tools_match_harness_and_budget_enforced(monkeypatch):
    s, _ = make_session(budget=1)
    log = []
    server, names, tools = build_server(s, with_forward=True, with_blend=False, log=log)
    assert "forward_pass" in names and "blend_weights" not in names and "run_python" not in names
    out = call(tools, "forward_pass", {"model": "working"})
    assert not out["is_error"] and "accuracy" in json.loads(out["content"][0]["text"])
    out = call(tools, "forward_pass", {})
    assert out["is_error"] and "budget" in out["content"][0]["text"]
    assert s.forward_used == 1 and s.tool_calls == 2 and len(log) == 2
    out = call(tools, "submit", {"reason": "test"})
    assert s.done
    out = call(tools, "describe_model", {})
    assert out["is_error"]                                    # nothing after submit


def test_isolation_options_and_env_only_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = AgentSdkClient()
    with pytest.raises(MissingCredentials):
        c.run_episode("sys", "user", None, False, False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "should-be-blanked")
    s, _ = make_session()
    server, names, _ = build_server(s, True, False, [])
    o = c.options("sys", server, names, str(tmp_path))
    assert o.tools == [] and o.strict_mcp_config and o.setting_sources == []
    assert o.allowed_tools == [f"mcp__wsl__{n}" for n in names]
    assert o.env["ANTHROPIC_API_KEY"] == "test-key-not-real" and o.env["CLAUDE_CODE_OAUTH_TOKEN"] == ""
    assert o.env["CLAUDE_CONFIG_DIR"].startswith(str(tmp_path))


def test_jsonable_tags_nested_blocks():
    from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock
    from agent_sdk.client import _jsonable
    m = AssistantMessage(content=[TextBlock(text="hi"), ToolUseBlock(id="t1", name="mcp__wsl__submit", input={})],
                         model="claude-opus-5-5")
    s = AgentSdkClient._summarise([_jsonable(m)])
    assert s["tool_calls_cli"] == 1 and s["text_blocks"] == 1 and s["non_mcp_tool_calls"] == 0
    assert s["models_seen"] == "claude-opus-5-5"
