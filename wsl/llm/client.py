"""LLM clients: the real Anthropic client (with on-disk reply cache and hard caps)
and a deterministic mock used by --dry-run and by the tests.

Security / budget rules implemented here
  * the API key is read by the SDK from ANTHROPIC_API_KEY (or an `ant auth login`
    profile); this module never touches, stores or logs it
  * every reply is cached under cache/llm/<sha256 of request>.json, so re-running a
    sweep with identical prompts costs nothing
  * ``Caps`` are per-episode hard limits (input tokens, output tokens, tool calls,
    dollars) and ``Ledger`` is the global dollar cap for a whole sweep; exceeding
    either raises ``BudgetExceeded`` before the next request is sent
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# USD per million tokens: (input, output, cache write, cache read)
PRICING: Dict[str, tuple] = {
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20),
    "claude-haiku-4-5": (1.0, 5.0, 1.25, 0.10),
    "claude-fable-5-1": (10.0, 50.0, 12.5, 0.25),
    "mock": (4.0, 20.0, 5.0, 0.20),   # the mock is priced like Opus 5.5 for estimates
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    cached_replays: int = 0        # requests answered from the on-disk cache

    def add(self, u: Dict[str, Any], replay: bool = False):
        self.input_tokens += int(u.get("input_tokens", 0) or 0)
        self.output_tokens += int(u.get("output_tokens", 0) or 0)
        self.cache_write_tokens += int(u.get("cache_creation_input_tokens", 0) or 0)
        self.cache_read_tokens += int(u.get("cache_read_input_tokens", 0) or 0)
        self.requests += 1
        self.cached_replays += int(replay)

    def cost(self, model: str) -> float:
        pi, po, pw, pr = PRICING.get(model, PRICING["claude-opus-5-5"])
        return (self.input_tokens * pi + self.output_tokens * po +
                self.cache_write_tokens * pw + self.cache_read_tokens * pr) / 1e6

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    def as_dict(self, model: str) -> Dict[str, Any]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_write_tokens": self.cache_write_tokens, "cache_read_tokens": self.cache_read_tokens,
                "total_input_tokens": self.total_input, "requests": self.requests,
                "cached_replays": self.cached_replays, "cost_usd": round(self.cost(model), 4)}


@dataclass
class Caps:
    """Per-episode hard caps."""
    max_input_tokens: int = 2_000_000
    max_output_tokens: int = 100_000
    max_tool_calls: int = 60
    max_dollars: float = 5.0

    def check(self, usage: Usage, model: str, tool_calls: int):
        if usage.total_input > self.max_input_tokens:
            raise BudgetExceeded(f"episode input tokens {usage.total_input} > cap {self.max_input_tokens}")
        if usage.output_tokens > self.max_output_tokens:
            raise BudgetExceeded(f"episode output tokens {usage.output_tokens} > cap {self.max_output_tokens}")
        if usage.cost(model) > self.max_dollars:
            raise BudgetExceeded(f"episode cost ${usage.cost(model):.3f} > cap ${self.max_dollars}")
        if tool_calls > self.max_tool_calls:
            raise BudgetExceeded(f"tool calls {tool_calls} > cap {self.max_tool_calls}")


class Ledger:
    """Global dollar budget for a sweep, persisted to a JSON file so that interrupted
    sweeps resume with the right total. Only *actual* spend (non-cached requests) counts."""

    def __init__(self, path: Optional[str], max_dollars: float):
        self.path = path
        self.max_dollars = float(max_dollars)
        self.lock = threading.Lock()
        self.spent = 0.0
        self.nominal = 0.0   # what the same requests would have cost without the cache
        if path and os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            self.spent = float(d.get("spent_usd", 0.0))
            self.nominal = float(d.get("nominal_usd", 0.0))

    def charge(self, dollars: float, replay: bool):
        with self.lock:
            self.nominal += dollars
            if not replay:
                self.spent += dollars
            if self.path:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "w") as f:
                    json.dump({"spent_usd": round(self.spent, 6), "nominal_usd": round(self.nominal, 6),
                               "max_usd": self.max_dollars, "updated": time.time()}, f)
            if self.spent > self.max_dollars:
                raise BudgetExceeded(f"sweep spend ${self.spent:.2f} exceeds global cap ${self.max_dollars:.2f}")


def _request_key(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class BaseClient:
    model: str = "mock"

    def create(self, system: str, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
               max_tokens: int) -> Dict[str, Any]:
        """Return the API response as a plain dict: {content, stop_reason, usage, model, _cached}."""
        raise NotImplementedError


class AnthropicClient(BaseClient):
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium",
                 cache_dir: str = "cache/llm", ledger: Optional[Ledger] = None,
                 thinking_display: str = "summarized", timeout: float = 900.0):
        import anthropic  # the SDK resolves credentials itself; nothing is read here

        self.client = anthropic.Anthropic(timeout=timeout, max_retries=3)
        self.model = model
        self.effort = effort
        self.cache_dir = cache_dir
        self.ledger = ledger
        self.thinking_display = thinking_display
        os.makedirs(cache_dir, exist_ok=True)

    def _payload(self, system, messages, tools, max_tokens) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "thinking": {"type": "adaptive", "display": self.thinking_display},
            "output_config": {"effort": self.effort},
        }
        if tools:
            payload["tools"] = tools
        return payload

    def create(self, system, messages, tools, max_tokens) -> Dict[str, Any]:
        import anthropic

        payload = self._payload(system, messages, tools, max_tokens)
        key = _request_key(payload)
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            with open(path) as f:
                resp = json.load(f)
            resp["_cached"] = True
        else:
            # Moving cache breakpoint: also cache up to the latest user turn so that the
            # growing tool-call history is read from cache on the next request.
            msgs = json.loads(json.dumps(messages))
            last = msgs[-1]
            if tools and isinstance(last.get("content"), list) and last["content"]:
                last["content"][-1] = dict(last["content"][-1], cache_control={"type": "ephemeral"})
            try:
                with self.client.messages.stream(**dict(payload, messages=msgs)) as stream:
                    message = stream.get_final_message()
            except anthropic.RateLimitError as e:
                raise RuntimeError(f"rate limited: {e}") from e
            except anthropic.APIStatusError as e:
                raise RuntimeError(f"API error {e.status_code}: {e.message}") from e
            except anthropic.APIConnectionError as e:
                raise RuntimeError(f"connection error: {e}") from e
            resp = message.to_dict()
            resp["_cached"] = False
            with open(path, "w") as f:
                json.dump(resp, f)
        if self.ledger is not None:
            u = Usage(); u.add(resp.get("usage", {}))
            self.ledger.charge(u.cost(self.model), replay=resp["_cached"])
        return resp


# ----------------------------------------------------------------------------
# Mock client
# ----------------------------------------------------------------------------

def estimate_tokens(obj: Any) -> int:
    """Crude token estimate for the mock and the dry run: characters / 2.5.

    Deliberately conservative: weight dumps are mostly digits and punctuation, which
    tokenise at roughly 2-3 characters per token. Use
    ``scripts/estimate_cost.py --count-tokens-api`` for exact counts (free endpoint)."""
    text = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return int(len(text) / 2.5) + 1


class MockClient(BaseClient):
    """A deterministic stand-in for the model.

    Agentic policy: describe -> stats -> read W2 -> (forward) -> blend towards 'old'
    with alpha 0.5 -> (forward) -> checkpoint -> submit. One-shot policy: returns the
    0.5 weight average (merge) or the unchanged working model (extend) as json.
    The policy is deliberately simple; its purpose is to exercise every code path and
    to measure prompt sizes for the cost estimate, not to perform well.
    """

    def __init__(self, ledger: Optional[Ledger] = None, model: str = "mock",
                 output_tokens_per_turn: int = 600, session_ref=None):
        self.model = model
        self.ledger = ledger
        self.output_tokens_per_turn = output_tokens_per_turn
        self.session_ref = session_ref     # set by the condition runner for C0
        self._n = 0

    def _resp(self, content, stop, system, messages, tools) -> Dict[str, Any]:
        self._n += 1
        req_tokens = estimate_tokens(system) + estimate_tokens(messages) + (estimate_tokens(tools) if tools else 0)
        out_tokens = estimate_tokens(content) + self.output_tokens_per_turn
        # pretend the prefix up to the previous turn was cached (as the real client arranges)
        prev = getattr(self, "_prev_req_tokens", 0)
        cache_read = min(prev, req_tokens)
        self._prev_req_tokens = req_tokens
        usage = {"input_tokens": 0, "output_tokens": out_tokens,
                 "cache_creation_input_tokens": req_tokens - cache_read, "cache_read_input_tokens": cache_read}
        if self.ledger is not None:
            u = Usage(); u.add(usage)
            self.ledger.charge(u.cost(self.model), replay=False)
        return {"content": content, "stop_reason": stop, "usage": usage, "model": self.model, "_cached": False}

    def create(self, system, messages, tools, max_tokens) -> Dict[str, Any]:
        if not tools:   # C0 one-shot
            text = self._oneshot_text()
            return self._resp([{"type": "text", "text": text}], "end_turn", system, messages, tools)
        n_tool_turns = sum(1 for m in messages if m["role"] == "assistant")
        names = {t["name"] for t in tools}
        Wk, bk = self._head()
        plan = [("describe_model", {}), ("weight_stats", {"model": "working", "layer": Wk}),
                ("get_weights", {"model": "old", "layer": Wk})]
        if "forward_pass" in names:
            plan.append(("forward_pass", {"model": "working", "return": "predictions"}))
        if "blend_weights" in names and "new" in self._models():
            for layer in self._layers():
                plan.append(("blend_weights", {"source": "old", "layer": layer, "alpha": 0.5}))
        else:
            plan.append(("add_low_rank", {"layer": bk, "u": [0.0] * self._n_out(), "scale": 1.0}))
        if "forward_pass" in names:
            plan.append(("forward_pass", {"model": "working", "return": "predictions"}))
        plan += [("checkpoint", {}), ("submit", {"reason": "mock policy: averaged towards the old model"})]
        if n_tool_turns >= len(plan):
            return self._resp([{"type": "text", "text": "Done."}], "end_turn", system, messages, tools)
        name, args = plan[n_tool_turns]
        block = {"type": "tool_use", "id": f"toolu_mock_{self._n:04d}", "name": name, "input": args}
        content = [{"type": "text", "text": f"Calling {name}."}, block]
        return self._resp(content, "tool_use", system, messages, tools)

    def _models(self):
        return self.session_ref.models if self.session_ref is not None else {}

    def _n_out(self):
        return int(self.session_ref.working[self._head()[1]].shape[0]) if self.session_ref is not None else 10

    def _head(self):
        from ..model import head_names
        return head_names(self.session_ref.working) if self.session_ref is not None else ("W2", "b2")

    def _layers(self):
        return self.session_ref.layers if self.session_ref is not None else ["W1", "b1", "W2", "b2"]

    def _oneshot_text(self) -> str:
        import numpy as np

        from ..model import layer_names, view2d

        s = self.session_ref
        if s is None:
            return "No session. ```json\n{\"edits\": []}\n```"
        if "new" in s.models:
            avg = {k: np.round(view2d(0.5 * s.models["old"][k] + 0.5 * s.models["new"][k]).astype(float), 3).tolist() for k in layer_names(s.working)}
        else:
            avg = {k: np.round(view2d(s.working[k]).astype(float), 3).tolist() for k in layer_names(s.working)}
        return ("Mock reasoning: averaging the two reference models.\n```json\n" +
                json.dumps(avg, separators=(",", ":")) + "\n```")
