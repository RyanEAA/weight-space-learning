"""``agent-sdk`` backend: one editing episode = one Claude Agent SDK session.

Same contract as ``wsl.llm.cli_backend.ClaudeCliClient.run_episode`` (the runner and
``wsl.llm.conditions`` treat both the same way), but the harness runs **in process**: every
tool of ``wsl.llm.tools`` becomes an SDK tool (``@tool`` / ``create_sdk_mcp_server``) whose
handler calls ``EditSession.dispatch``, so the forward-pass budget, the tool-call cap, the
shape checks, the frozen-layer rule and the no-test-set rule are enforced by exactly the code
the Claude Code runs used.

Isolation (same intent as the claude-cli backend):

  * ``tools=[]``: no built-in tool (no Bash, Read, Write, Edit, Glob, Grep, WebFetch, WebSearch,
    Agent, ...); the model's only tools are ``mcp__wsl__*``;
  * ``strict_mcp_config=True`` and ``setting_sources=[]``: no user / project / local settings,
    hooks, MCP servers or memory are loaded;
  * a fresh, empty temporary working directory; no session saved to disk;
  * our system prompt replaces Claude Code's;
  * hard caps: ``max_turns``, ``max_budget_usd`` (SDK-side) and the harness's tool-call cap.

Credentials come from the environment only: ``ANTHROPIC_API_KEY`` must be set, it is passed to
the SDK explicitly, and a run without it is refused before anything starts (so it can never
fall back to a stored claude.ai login). Costs are therefore real API dollars.

Logging: every SDK message (system init with the tool list and model, assistant text /
thinking / tool_use blocks with per-message usage, tool results, the final result with
``total_cost_usd``, ``usage`` and ``model_usage``) goes to the episode transcript as
``sdk_event``; every tool call is also logged by the handler itself as ``server_tool_log``
(name, input, result, error flag, duration).
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional

from wsl.llm.client import BaseClient, BudgetExceeded, Ledger, Usage
from wsl.llm.tools import EditSession, tool_specs

SERVER_NAME = "wsl"
LOG_RESULT_CHARS = 200000


class MissingCredentials(RuntimeError):
    pass


def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # field by field, not dataclasses.asdict: asdict would turn nested blocks into untagged dicts
        return {"_type": type(obj).__name__, **{f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def build_server(session: EditSession, with_forward: bool, with_blend: bool, log: List[Dict[str, Any]]):
    """The harness as an in-process SDK MCP server. Returns (server config, tool names, SDK tool objects)."""
    from claude_agent_sdk import create_sdk_mcp_server, tool

    specs = tool_specs(with_forward=with_forward, with_blend=with_blend, layers=session.layers,
                       with_sandbox=getattr(session, "sandbox_enabled", False))
    if hasattr(session, "extra_tool_specs"):
        specs = specs + session.extra_tool_specs()
    names = [s["name"] for s in specs]

    def make(spec):
        name = spec["name"]

        @tool(name, spec["description"], spec["input_schema"])
        async def handler(args: Dict[str, Any]) -> Dict[str, Any]:
            t0 = time.time()
            if session.done:
                text, err = json.dumps({"error": "episode already ended (submit was called)"}), True
            else:
                text, err = session.dispatch(name, dict(args or {}))
            log.append({"t": t0, "kind": "tool_call", "name": name, "input": args, "error": err,
                        "result": text if len(text) < LOG_RESULT_CHARS else text[:LOG_RESULT_CHARS] + "...[truncated in log]",
                        "result_chars": len(text), "dt": round(time.time() - t0, 4)})
            return {"content": [{"type": "text", "text": text}], "is_error": bool(err)}
        return handler

    sdk_tools = [make(s) for s in specs]
    server = create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=sdk_tools)
    return server, names, sdk_tools


class AgentSdkClient(BaseClient):
    """Runs whole episodes through the Claude Agent SDK; see ``run_episode``."""

    runs_whole_episodes = True

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", ledger: Optional[Ledger] = None,
                 max_turns: int = 80, max_budget_usd: Optional[float] = 15.0, timeout_s: float = 3600.0,
                 keep_tmp: bool = False, base_url: Optional[str] = None):
        self.model = model
        self.base_url = base_url                                  # mock runs only: a local fake API (mock_api.py)
        if base_url and not base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("base_url is only for the local mock API (agent_sdk/mock_api.py)")
        self.effort = effort
        self.ledger = ledger
        self.max_turns = int(max_turns)
        self.max_budget_usd = max_budget_usd
        self.timeout_s = float(timeout_s)
        self.keep_tmp = keep_tmp

    def create(self, system, messages, tools, max_tokens):
        raise RuntimeError("AgentSdkClient runs whole episodes; use run_episode")

    @staticmethod
    def api_key() -> str:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise MissingCredentials("ANTHROPIC_API_KEY is not set; the agent-sdk backend takes credentials "
                                     "from the environment only")
        return key

    def child_env(self, cwd: str) -> Dict[str, str]:
        """Overrides for the Claude Code process the SDK starts: the API key from our environment,
        a fresh empty config directory (no stored login, settings or memory), and every other
        ANTHROPIC_* / CLAUDE* variable inherited from a surrounding session blanked out."""
        env = {k: "" for k in os.environ if k.startswith(("ANTHROPIC_", "CLAUDE"))
               and k not in ("CLAUDE_CODE_ENTRYPOINT", "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK")}
        cfg = os.path.join(cwd, ".claude-config")
        os.makedirs(cfg, exist_ok=True)
        if self.base_url:                                         # mock run: never send the real key anywhere
            env.update({"ANTHROPIC_API_KEY": "mock-key-not-real", "ANTHROPIC_BASE_URL": self.base_url,
                        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CONFIG_DIR": cfg})
            return env
        env.update({"ANTHROPIC_API_KEY": self.api_key(), "CLAUDE_CONFIG_DIR": cfg})
        return env

    def options(self, system: str, server, names: List[str], cwd: str):
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            system_prompt=system,
            model=self.model,
            effort=self.effort,
            tools=[],                                             # no built-in tools at all
            mcp_servers={SERVER_NAME: server} if server is not None else {},
            allowed_tools=[f"mcp__{SERVER_NAME}__{n}" for n in names],
            strict_mcp_config=True,
            setting_sources=[],
            permission_mode="dontAsk",                            # anything not pre-approved is denied
            max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd,
            cwd=cwd,
            env=self.child_env(cwd),
            extra_args={"no-session-persistence": None},
        )

    # ------------------------------------------------------------------
    def run_episode(self, system: str, user: str, session: Optional[EditSession], with_forward: bool,
                    with_blend: bool, transcript=None) -> Dict[str, Any]:
        """Run one episode. Returns {"session", "stats", "events", "result_text"} like ClaudeCliClient."""
        if not self.base_url:
            self.api_key()                                        # refuse before creating anything
        if self.ledger is not None and self.ledger.spent + (self.max_budget_usd or 0) > self.ledger.max_dollars:
            raise BudgetExceeded(f"sweep spend ${self.ledger.spent:.2f} + episode cap ${self.max_budget_usd} would exceed "
                                 f"the global cap ${self.ledger.max_dollars:.2f}")
        tmp = tempfile.mkdtemp(prefix="wsl-sdk-episode-")
        t0 = time.time()
        stats: Dict[str, Any] = {"backend": "agent-sdk", "error": "", "cli_subtype": "", "n_turns": 0}
        events: List[Dict[str, Any]] = []
        tool_log: List[Dict[str, Any]] = []
        try:
            server, names, _ = (build_server(session, with_forward, with_blend, tool_log)
                                if session is not None else (None, [], []))
            opts = self.options(system, server, names, tmp)
            if transcript is not None:
                transcript.write("sdk_options", model=self.model, effort=self.effort, tools=[], cwd=tmp,
                                 allowed_tools=opts.allowed_tools, max_turns=self.max_turns,
                                 max_budget_usd=self.max_budget_usd, sdk_version=_sdk_version())
            try:
                asyncio.run(asyncio.wait_for(self._run(user, opts, events, transcript), timeout=self.timeout_s))
            except asyncio.TimeoutError:
                stats["error"] = f"sdk killed: total time > {self.timeout_s:.0f}s; edits made so far are kept"
            except Exception as e:                                # SDK / process errors: keep the edits
                stats["error"] = f"sdk: {type(e).__name__}: {str(e)[:300]}"
            summary = self._summarise(events)
            err = stats["error"]
            stats.update(summary)
            stats["error"] = err or summary.get("error", "")
            if transcript is not None:
                for entry in tool_log:
                    transcript.write("server_tool_log", entry=entry)
        finally:
            if not self.keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                stats["tmp_dir"] = tmp
        stats["wall_time_s"] = round(time.time() - t0, 2)
        if self.ledger is not None and stats.get("cost_usd"):
            try:
                self.ledger.charge(float(stats["cost_usd"]), replay=False)
            except BudgetExceeded as e:                           # keep this episode's row; the sweep stops
                stats["error"] = (stats["error"] + "; " if stats["error"] else "") + f"budget: {e}"
        return {"session": session, "stats": stats, "events": events, "result_text": stats.pop("_result_text", "")}

    async def _run(self, user: str, opts, events: List[Dict[str, Any]], transcript) -> None:
        from claude_agent_sdk import ClaudeSDKClient

        async with ClaudeSDKClient(options=opts) as client:
            await client.query(user)
            async for msg in client.receive_response():
                ev = _jsonable(msg)
                events.append(ev)
                if transcript is not None:
                    transcript.write("sdk_event", event=ev)

    # ------------------------------------------------------------------
    @staticmethod
    def _summarise(events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Token usage, cost, turns, models and tool-call counts from the SDK messages."""
        out: Dict[str, Any] = {"tool_calls_cli": 0, "non_mcp_tool_calls": 0, "text_blocks": 0, "thinking_blocks": 0,
                               "_result_text": "", "available_tools": "", "models_seen": ""}
        models = set()
        usage = Usage()
        msg_ids = set()
        for ev in events:
            typ = ev.get("_type")
            if typ == "SystemMessage" and ev.get("subtype") == "init":
                data = ev.get("data", {}) or {}
                out["available_tools"] = ",".join(data.get("tools", []) or [])
                out["cli_model"] = data.get("model", "")
            elif typ == "AssistantMessage":
                if ev.get("message_id") not in msg_ids:
                    msg_ids.add(ev.get("message_id"))
                    out["n_turns"] = out.get("n_turns", 0) + 1
                if ev.get("model") and ev.get("model") != "<synthetic>":
                    models.add(ev["model"])
                for blk in ev.get("content", []) or []:
                    bt = blk.get("_type")
                    if bt == "ToolUseBlock":
                        out["tool_calls_cli"] += 1
                        if not str(blk.get("name", "")).startswith("mcp__"):
                            out["non_mcp_tool_calls"] += 1
                    elif bt == "TextBlock":
                        out["text_blocks"] += 1
                    elif bt == "ThinkingBlock":
                        out["thinking_blocks"] += 1
            elif typ == "ResultMessage":
                out["cli_subtype"] = ev.get("subtype", "")
                out["_result_text"] = ev.get("result", "") or ""
                out["duration_ms"] = ev.get("duration_ms")
                out["duration_api_ms"] = ev.get("duration_api_ms")
                out["num_turns_cli"] = ev.get("num_turns")
                out["cost_usd"] = float(ev.get("total_cost_usd") or 0.0)
                usage.add(ev.get("usage") or {})
                mu = ev.get("model_usage") or {}
                models |= set(mu)
                out["model_usage"] = json.dumps(mu, sort_keys=True)
                if ev.get("is_error"):
                    out["error"] = f"sdk: {ev.get('subtype')}: {str(ev.get('result', ''))[:300]}"
                elif ev.get("subtype") != "success":
                    out["error"] = f"sdk: {ev.get('subtype')}"
        out["models_seen"] = ",".join(sorted(models))
        d = usage.as_dict("mock")
        d.pop("cost_usd", None)
        out.update(d)
        return out


def _sdk_version() -> str:
    try:
        from claude_agent_sdk import __version__
        return str(__version__)
    except Exception:
        return "?"
