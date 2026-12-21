"""Episode runners for the three LLM conditions.

  C0  one-shot : all weights as text in one prompt, no tools, one reply
  C1  agentic  : tool loop with read/write tools only (no forward_pass tool)
  C2  agentic  : tool loop with read/write tools plus forward_pass with budget K

An episode is one task boundary. Every request, reply, tool call and tool result is
appended to a JSONL transcript. The function returns the edited parameters and a
flat dict of statistics (tokens, cost, tool calls, forward passes, wall-clock, ...).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..data import ProbeSet, Scenario
from ..metrics import edit_stats
from ..model import Params, copy_params
from . import prompts
from .cli_backend import ClaudeCliClient
from .client import BaseClient, BudgetExceeded, Caps, MockClient, Usage, estimate_tokens
from .tools import EditSession, tool_specs

CONDITIONS = ("C0", "C1", "C2")


@dataclass
class EpisodeResult:
    params: Params
    stats: Dict[str, Any] = field(default_factory=dict)
    session: Any = None


class Transcript:
    def __init__(self, path: Optional[str]):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.f = open(path, "w")
        else:
            self.f = None

    def write(self, kind: str, **payload):
        if self.f is None:
            return
        self.f.write(json.dumps({"t": time.time(), "kind": kind, **payload}, default=str) + "\n")
        self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def _text_of(content: List[Dict[str, Any]]) -> str:
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")


def _usage_and_check(resp, usage: Usage, caps: Caps, model: str, tool_calls: int):
    usage.add(resp.get("usage", {}), replay=bool(resp.get("_cached")))
    caps.check(usage, model, tool_calls)


def run_episode(condition: str, scenario: Scenario, t: int, working: Params,
                references: Dict[str, Params], probe: ProbeSet, mode: str, client: BaseClient,
                caps: Caps, forward_budget: int = 0, transcript_path: Optional[str] = None,
                max_tokens: int = 32000, allow_blend: bool = True, repeat: int = 0,
                sandbox: bool = False, session: Optional[EditSession] = None,
                sandbox_strict: bool = False, informed: bool = False,
                frozen: Optional[List[str]] = None, wb_only: bool = False) -> EpisodeResult:
    """``repeat`` tags a repeated attempt on identical inputs (it is written into the first
    user message so that the reply cache does not replay the earlier attempt)."""
    assert condition in CONDITIONS, condition
    if wb_only:
        references = {}                      # ablation: the model sees W_B only
        mode = "wb_only"
    t0 = time.time()
    usage = Usage()
    tr = Transcript(transcript_path)
    unit_names = prompts.output_unit_names(scenario, t)
    with_forward = condition == "C2" and forward_budget > 0
    if session is None:
        session = EditSession(scenario, t, working, references, probe,
                              forward_budget=forward_budget if with_forward else 0,
                              max_tool_calls=caps.max_tool_calls, output_unit_names=unit_names,
                              sandbox_enabled=sandbox and condition != "C0")
    session.sandbox_strict = bool(sandbox_strict)
    session.frozen_layers = list(frozen or [])
    extra_specs = session.extra_tool_specs() if hasattr(session, "extra_tool_specs") else []
    extra_text = session.extra_user_text() if hasattr(session, "extra_user_text") else ""
    if frozen:
        extra_text += (f"\n\nPARTIAL FREEZING. In this condition the layers {frozen} were frozen during the fine-tuning on "
                       f"the new task: they are identical in 'old' and 'new', and the harness refuses edits to them. Only "
                       f"{[k for k in session.layers if k not in frozen]} can be edited.")
    if isinstance(client, MockClient):
        client.session_ref = session
    stats: Dict[str, Any] = {"condition": condition, "error": "", "submitted": False, "parse_ok": None,
                             "n_turns": 0, "tool_calls": 0, "tool_errors": 0, "forward_passes": 0}
    tr.write("episode_start", condition=condition, task=t, mode=mode, forward_budget=session.forward_budget,
             model=client.model, backend=type(client).__name__, probe_n=len(probe), repeat=repeat,
             layers=session.layers)
    result_params = copy_params(working)

    if isinstance(client, ClaudeCliClient) or getattr(client, "runs_whole_episodes", False):
        # whole episode inside one headless `claude -p` run (claude-cli) or one Agent SDK session
        # (agent-sdk, agent_sdk/client.py); the harness lives in the MCP server
        if condition == "C0":
            system, messages = prompts.oneshot_messages(scenario, t, working, references, probe, mode, unit_names)
            user = messages[0]["content"] + (f"\n\n(attempt {repeat})" if repeat else "")
            tr.write("request", system=system, messages=[{"role": "user", "content": user}])
            out = client.run_episode(system, user, None, False, False, transcript=tr)
            stats.update(out["stats"]); stats["n_turns"] = max(1, stats.get("n_turns", 0))
            parsed = prompts.parse_oneshot_reply(out["result_text"], working)
            stats["parse_ok"] = parsed is not None
            if parsed is not None:
                result_params = parsed
                stats["submitted"] = True
        else:
            system = prompts.system_prompt(scenario, mode, with_forward, with_sandbox=session.sandbox_enabled)
            user = prompts.initial_user_message_agentic(scenario, t, probe, mode, session.forward_budget,
                                                        caps.max_tool_calls, show_examples=not sandbox_strict,
                                                        informed=informed)
            user += extra_text
            if repeat:
                user += f"\n\n(attempt {repeat})"
            tools = tool_specs(with_forward=with_forward, with_blend=allow_blend, layers=session.layers,
                               with_sandbox=session.sandbox_enabled) + extra_specs
            stats.update(system_tokens_est=estimate_tokens(system), user_tokens_est=estimate_tokens(user),
                         tools_tokens_est=estimate_tokens(tools),
                         weights_tokens_est=estimate_tokens(prompts.weights_to_text(working)))
            tr.write("request", system=system, messages=[{"role": "user", "content": user}],
                     tools=[x["name"] for x in tools])
            out = client.run_episode(system, user, session, with_forward, allow_blend, transcript=tr)
            session = out["session"]
            stats.update(out["stats"])
            stats["sandbox_runs"] = len(session.sandbox_runs)
            stats["sandbox_errors"] = sum(int(not r["ok"]) for r in session.sandbox_runs)
            for r in session.sandbox_runs:
                tr.write("sandbox_run", **r)
            stats["submitted"] = bool(session.done)
            stats["tool_calls"] = session.tool_calls
            stats["tool_errors"] = sum(int(e["error"]) for e in session.log)
            stats["forward_passes"] = session.forward_used
            stats["forward_examples"] = session.forward_examples
            stats["submit_reason"] = session.submit_reason or ""
            result_params = copy_params(session.working)
        stats["wall_time_s"] = round(time.time() - t0, 2)
        stats.update(edit_stats(working, result_params))
        tr.write("episode_end", stats=stats)
        tr.close()
        return EpisodeResult(result_params, stats, session)

    try:
        if condition == "C0":
            system, messages = prompts.oneshot_messages(scenario, t, working, references, probe, mode, unit_names)
            if repeat:
                messages[0]["content"] += f"\n\n(attempt {repeat})"
            stats.update(system_tokens_est=estimate_tokens(system), user_tokens_est=estimate_tokens(messages),
                         tools_tokens_est=0, weights_tokens_est=estimate_tokens(prompts.weights_to_text(working)))
            tr.write("request", system=system, messages=messages)
            resp = client.create(system, messages, None, max_tokens)
            _usage_and_check(resp, usage, caps, client.model, 0)
            stats["n_turns"] = 1
            tr.write("response", content=resp["content"], stop_reason=resp["stop_reason"],
                     usage=resp.get("usage"), cached=resp.get("_cached"))
            if resp["stop_reason"] == "refusal":
                stats["error"] = "refusal"
            else:
                parsed = prompts.parse_oneshot_reply(_text_of(resp["content"]), working)
                stats["parse_ok"] = parsed is not None
                if parsed is not None:
                    result_params = parsed
                    stats["submitted"] = True
        else:
            tools = tool_specs(with_forward=with_forward, with_blend=allow_blend, layers=session.layers,
                               with_sandbox=session.sandbox_enabled) + extra_specs
            system = prompts.system_prompt(scenario, mode, with_forward, with_sandbox=session.sandbox_enabled)
            user = prompts.initial_user_message_agentic(scenario, t, probe, mode, session.forward_budget,
                                                        caps.max_tool_calls, show_examples=not sandbox_strict,
                                                        informed=informed) + extra_text
            if repeat:
                user += f"\n\n(attempt {repeat})"
            messages: List[Dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": user}]}]
            stats.update(system_tokens_est=estimate_tokens(system), user_tokens_est=estimate_tokens(user),
                         tools_tokens_est=estimate_tokens(tools),
                         weights_tokens_est=estimate_tokens(prompts.weights_to_text(working)))
            tr.write("request", system=system, messages=messages, tools=[x["name"] for x in tools])
            nudged = False
            while not session.done:
                resp = client.create(system, messages, tools, max_tokens)
                stats["n_turns"] += 1
                _usage_and_check(resp, usage, caps, client.model, session.tool_calls)
                tr.write("response", content=resp["content"], stop_reason=resp["stop_reason"],
                         usage=resp.get("usage"), cached=resp.get("_cached"))
                # append-only history: the full content (incl. thinking blocks) goes back verbatim
                messages.append({"role": "assistant", "content": resp["content"]})
                stop = resp["stop_reason"]
                if stop == "tool_use":
                    results = []
                    for block in resp["content"]:
                        if block.get("type") != "tool_use":
                            continue
                        text, err = session.dispatch(block["name"], block.get("input") or {})
                        stats["tool_errors"] += int(err)
                        tr.write("tool_call", name=block["name"], input=block.get("input"), error=err,
                                 result=text if len(text) < 200000 else text[:200000] + "...[truncated in log]", result_chars=len(text))
                        results.append({"type": "tool_result", "tool_use_id": block["id"], "content": text,
                                        **({"is_error": True} if err else {})})
                    messages.append({"role": "user", "content": results})
                    caps.check(usage, client.model, session.tool_calls)
                    if session.done:
                        break
                    continue
                if stop in ("end_turn", "pause_turn") and not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": [{"type": "text", "text":
                                     "You have not called submit. Call submit now (with a reason) if you are "
                                     "done, or continue editing with the tools."}]})
                    continue
                if stop == "refusal":
                    stats["error"] = "refusal"
                elif stop == "max_tokens":
                    stats["error"] = "max_tokens"
                break
            stats["submitted"] = bool(session.done)
            stats["tool_calls"] = session.tool_calls
            stats["forward_passes"] = session.forward_used
            stats["forward_examples"] = session.forward_examples
            stats["submit_reason"] = session.submit_reason or ""
            stats["sandbox_runs"] = len(session.sandbox_runs)
            for r in session.sandbox_runs:
                tr.write("sandbox_run", **r)
            result_params = copy_params(session.working)
    except BudgetExceeded as e:
        stats["error"] = f"budget: {e}"
        stats["tool_calls"] = session.tool_calls
        stats["forward_passes"] = session.forward_used
        stats["forward_examples"] = session.forward_examples
        result_params = copy_params(session.working)   # keep whatever was edited so far
    except RuntimeError as e:  # API errors surfaced by the client
        stats["error"] = f"api: {e}"
        stats["tool_calls"] = session.tool_calls
        stats["forward_passes"] = session.forward_used
        stats["forward_examples"] = session.forward_examples
        result_params = copy_params(session.working)

    stats.update(usage.as_dict(client.model))
    stats["wall_time_s"] = round(time.time() - t0, 2)
    stats.update(edit_stats(working, result_params))
    tr.write("episode_end", stats=stats)
    tr.close()
    return EpisodeResult(result_params, stats, session)
