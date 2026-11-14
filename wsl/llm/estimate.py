"""Analytic token / cost estimate for an LLM episode, used by --dry-run.

The mock client measures the sizes of the actual prompts (system, initial user
message, tool list, weight dumps). On top of those measurements we assume a model of
a *typical* real episode, configurable under ``estimate:`` in the sweep YAML:

  turns_C1 / turns_C2        number of assistant turns (tool calls) per episode
  output_tokens_per_turn     output incl. thinking per turn
  tool_result_tokens_per_turn average size of a tool result
  weights_read_fraction      fraction of all reference/working weights the model reads
  oneshot_reasoning_tokens   visible reasoning + thinking tokens in a C0 reply

Costs use the price table in client.PRICING. Prompt caching is modelled the way the
client arranges it: the prefix up to the previous turn is read from cache and the new
material is written to cache once.
"""
from __future__ import annotations

from typing import Any, Dict

from .client import PRICING

DEFAULT_ASSUMPTIONS: Dict[str, Any] = {
    "turns_C1": 20, "turns_C2": 30, "output_tokens_per_turn": 800,
    "tool_result_tokens_per_turn": 1200, "weights_read_fraction": 1.0,
    "oneshot_reasoning_tokens": 3000,
}


def estimate_episode(condition: str, sizes: Dict[str, int], model: str,
                     assumptions: Dict[str, Any] | None = None) -> Dict[str, float]:
    """sizes: system_tokens, user_tokens, tools_tokens, weights_tokens_per_model, n_models."""
    a = {**DEFAULT_ASSUMPTIONS, **(assumptions or {})}
    pi, po, pw, pr = PRICING.get(model, PRICING["claude-opus-5-5"])
    if condition == "C0":
        inp = sizes["system_tokens"] + sizes["user_tokens"]
        out = sizes["weights_tokens_per_model"] + a["oneshot_reasoning_tokens"]
        return {"input_tokens": inp, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": out,
                "turns": 1, "cost_usd": (inp * pi + out * po) / 1e6}
    turns = int(a["turns_C1"] if condition == "C1" else a["turns_C2"])
    base = sizes["system_tokens"] + sizes["tools_tokens"] + sizes["user_tokens"]
    # tool results: the weight reads are spread over the turns, plus the generic per-turn result size
    weight_reads = a["weights_read_fraction"] * sizes["weights_tokens_per_model"] * sizes["n_models"]
    per_turn_new = a["output_tokens_per_turn"] + a["tool_result_tokens_per_turn"] + weight_reads / max(turns, 1)
    writes = base
    reads = 0.0
    ctx = base
    for i in range(turns):
        if i > 0:
            reads += ctx
            writes += per_turn_new
            ctx += per_turn_new
    out = turns * a["output_tokens_per_turn"]
    cost = (writes * pw + reads * pr + out * po) / 1e6
    return {"input_tokens": 0, "cache_write_tokens": int(writes), "cache_read_tokens": int(reads),
            "output_tokens": int(out), "turns": turns, "cost_usd": cost}
