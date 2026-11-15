"""``claude-cli`` backend: one editing episode = one isolated ``claude -p`` run.

Why: the LLM conditions can be billed to a Claude subscription by running Claude Code in
headless mode instead of the Messages API. The model must see nothing but the weight
harness, so every episode runs

  * in a fresh, empty temporary directory (no project files, no CLAUDE.md, no .mcp.json),
  * with every built-in tool removed (``--tools ""``: no Bash/Read/Write/Edit/Glob/Grep/
    WebFetch/WebSearch/Agent/...),
  * with only our MCP server allowed (``--strict-mcp-config --mcp-config <generated json>``)
    and its tools pre-approved (``--allowedTools "mcp__wsl__*"``, ``--permission-prompts none``),
  * with settings read only from the (empty) project scope (``--setting-sources project``),
    so user-level hooks, MCP servers and memory are not loaded,
  * with our own system prompt replacing Claude Code's (``--system-prompt``),
  * without saving a session (``--no-session-persistence``), with ``ANTHROPIC_API_KEY``
    removed from the environment (so the run cannot silently switch to API billing),
  * with a hard turn cap (``--max-turns``) on top of the harness's own tool-call cap.

Flag semantics are taken from the Claude Code CLI reference
(https://code.claude.com/docs/en/cli-reference and https://code.claude.com/docs/en/headless);
``scripts/isolation_check.py`` verifies them empirically and the output is in the README.

The full event stream (``--output-format stream-json --verbose``: system init with the tool
list, every assistant message, every tool call and result, and the final result with token
usage and nominal cost) is written to the episode transcript. Costs reported by the CLI are
what the same tokens would cost at API prices; they are logged as "nominal $" because the
run itself is billed to the subscription.
"""
from __future__ import annotations

import json
import os
import pickle
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

from .client import BaseClient, Ledger, Usage
from .tools import EditSession

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERVER_NAME = "wsl"


def _strip_env() -> Dict[str, str]:
    """Environment for the child: the user's login env minus API keys and nesting markers."""
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("ANTHROPIC_") or k.startswith("CLAUDE_CODE_") or k in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
            env.pop(k, None)
    return env


class ClaudeCliClient(BaseClient):
    """Runs whole episodes (not single requests): see ``run_episode``."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", ledger: Optional[Ledger] = None,
                 claude_bin: str = "claude", max_turns: int = 80, max_budget_usd: Optional[float] = None,
                 timeout_s: float = 3600.0, python: Optional[str] = None, keep_tmp: bool = False,
                 extra_args: Optional[List[str]] = None, idle_timeout_s: float = 1800.0):
        self.model = model
        self.effort = effort
        self.ledger = ledger
        self.claude_bin = claude_bin
        self.max_turns = int(max_turns)
        self.max_budget_usd = max_budget_usd
        self.timeout_s = float(timeout_s)
        self.python = python or sys.executable
        self.keep_tmp = keep_tmp
        self.extra_args = list(extra_args or [])
        self.idle_timeout_s = float(idle_timeout_s)   # kill the CLI if no event arrives for this long

    def create(self, system, messages, tools, max_tokens):
        raise RuntimeError("ClaudeCliClient runs whole episodes; use run_episode")

    # ------------------------------------------------------------------
    def command(self, mcp_config: Optional[str], system: str) -> List[str]:
        cmd = [self.claude_bin, "-p", "--model", self.model, "--effort", self.effort,
               "--system-prompt", system, "--tools", "",
               "--setting-sources", "project", "--no-session-persistence",
               "--permission-prompts", "none", "--output-format", "stream-json", "--verbose",
               "--max-turns", str(self.max_turns)]
        if mcp_config:
            cmd += ["--strict-mcp-config", "--mcp-config", mcp_config, "--allowedTools", f"mcp__{SERVER_NAME}__*"]
        else:
            cmd += ["--strict-mcp-config"]      # no MCP servers at all (C0 / isolation probes)
        if self.max_budget_usd is not None:
            cmd += ["--max-budget-usd", str(self.max_budget_usd)]
        return cmd + self.extra_args

    def run_episode(self, system: str, user: str, session: Optional[EditSession], with_forward: bool,
                    with_blend: bool, transcript=None) -> Dict[str, Any]:
        """Run one headless episode. Returns {"session": EditSession or None, "stats": {...},
        "events": [...stream-json events...], "result_text": str}."""
        tmp = tempfile.mkdtemp(prefix="wsl-episode-")
        t0 = time.time()
        stats: Dict[str, Any] = {"backend": "claude-cli", "error": "", "cli_subtype": "", "n_turns": 0}
        events: List[Dict[str, Any]] = []
        try:
            mcp_cfg = None
            state = os.path.join(tmp, "session.pkl")
            log = os.path.join(tmp, "tool_log.jsonl")
            if session is not None:
                with open(state, "wb") as f:
                    pickle.dump(session, f)
                args = ["-m", "wsl.llm.mcp_server", "--state", state, "--log", log]
                if not with_forward:
                    args.append("--no-forward")
                if not with_blend:
                    args.append("--no-blend")
                if getattr(session, "sandbox_enabled", False):
                    args.append("--sandbox")
                cfg = {"mcpServers": {SERVER_NAME: {"type": "stdio", "command": self.python, "args": args,
                                                    "env": {"PYTHONPATH": REPO_ROOT}}}}
                mcp_cfg = os.path.join(tmp, "mcp.json")
                with open(mcp_cfg, "w") as f:
                    json.dump(cfg, f)
            cmd = self.command(mcp_cfg, system)
            if transcript is not None:
                transcript.write("cli_command", cwd=tmp, argv=[a if len(a) < 200 else a[:200] + "..." for a in cmd])
            # stream stdout line by line: the transcript is written live and the run is killed
            # after ``idle_timeout_s`` without any event (a hung API stream) or ``timeout_s`` in total
            stderr_path = os.path.join(tmp, "stderr.txt")
            with open(stderr_path, "w") as err_f:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True,
                                        cwd=tmp, env=_strip_env(), bufsize=1)
            proc.stdin.write(user); proc.stdin.close()
            q: "queue.Queue[Optional[str]]" = queue.Queue()

            def reader():
                for line in proc.stdout:
                    q.put(line)
                q.put(None)
            threading.Thread(target=reader, daemon=True).start()
            killed = ""
            while True:
                try:
                    line = q.get(timeout=self.idle_timeout_s)
                except queue.Empty:
                    killed = f"idle for {self.idle_timeout_s:.0f}s (no event from the CLI)"
                    break
                if line is None:
                    break
                if time.time() - t0 > self.timeout_s:
                    killed = f"total time > {self.timeout_s:.0f}s"
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    ev = {"type": "raw", "text": line}
                events.append(ev)
                if transcript is not None:
                    transcript.write("cli_event", event=ev)
            if killed:
                proc.kill()
            proc.wait(timeout=60)
            stats["returncode"] = proc.returncode
            stats["stderr_tail"] = open(stderr_path).read()[-2000:]
            stats.update(self._summarise(events))
            if killed:
                stats["error"] = f"cli killed: {killed}; edits made so far are kept"
            elif proc.returncode != 0 and not stats["error"]:
                stats["error"] = f"cli exit {proc.returncode}: {stats['stderr_tail'].strip()[-300:]}"
            if session is not None and os.path.exists(state):
                with open(state, "rb") as f:
                    session = pickle.load(f)
                if os.path.exists(log) and transcript is not None:
                    with open(log) as f:
                        for line in f:
                            transcript.write("server_tool_log", entry=json.loads(line))
        finally:
            if not self.keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                stats["tmp_dir"] = tmp
        stats["wall_time_s"] = round(time.time() - t0, 2)
        if self.ledger is not None and stats.get("cost_usd"):
            self.ledger.charge(float(stats["cost_usd"]), replay=False)   # nominal $ (subscription-billed)
        return {"session": session, "stats": stats, "events": events, "result_text": stats.pop("_result_text", "")}

    # ------------------------------------------------------------------
    @staticmethod
    def _summarise(events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Token usage, cost, turn count, tool list and the final text from the event stream."""
        out: Dict[str, Any] = {"tool_calls_cli": 0, "non_mcp_tool_calls": 0, "text_blocks": 0, "thinking_blocks": 0,
                               "_result_text": "", "available_tools": "", "mcp_status": ""}
        usage = Usage()
        for ev in events:
            typ = ev.get("type")
            if typ == "system" and ev.get("subtype") == "init":
                out["available_tools"] = ",".join(ev.get("tools", []) or [])
                out["mcp_status"] = json.dumps(ev.get("mcp_servers", []))
                out["cli_model"] = ev.get("model", "")
            elif typ == "assistant":
                out["n_turns"] = out.get("n_turns", 0) + 1
                for blk in (ev.get("message", {}) or {}).get("content", []) or []:
                    bt = blk.get("type")
                    if bt == "tool_use":
                        out["tool_calls_cli"] += 1
                        if not str(blk.get("name", "")).startswith("mcp__"):
                            out["non_mcp_tool_calls"] += 1
                    elif bt == "text":
                        out["text_blocks"] += 1
                    elif bt == "thinking":
                        out["thinking_blocks"] += 1
            elif typ == "result":
                out["cli_subtype"] = ev.get("subtype", "")
                out["_result_text"] = ev.get("result", "") or ""
                out["duration_ms"] = ev.get("duration_ms")
                out["duration_api_ms"] = ev.get("duration_api_ms")
                out["num_turns_cli"] = ev.get("num_turns")
                out["cost_usd"] = float(ev.get("total_cost_usd", 0.0) or 0.0)
                u = ev.get("usage", {}) or {}
                usage.add(u)
                if ev.get("is_error"):
                    out["error"] = f"cli: {ev.get('subtype')}: {str(ev.get('result', ''))[:300]}"
                elif ev.get("subtype") not in ("success",):
                    out["error"] = f"cli: {ev.get('subtype')}"
        d = usage.as_dict("mock")
        d.pop("cost_usd", None)
        out.update(d)
        return out
