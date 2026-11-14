#!/usr/bin/env python
"""Cost estimate for a sweep config without running anything.

    .venv/bin/python scripts/estimate_cost.py configs/llm_full.yaml
    .venv/bin/python scripts/estimate_cost.py configs/llm_pilot.yaml --count-tokens-api

By default prompt sizes come from the characters/2.5 heuristic (the same one the
mock client uses). With --count-tokens-api the first prompt of each distinct
condition is measured with the Messages count_tokens endpoint, which is free but
needs ANTHROPIC_API_KEY; the script asks for confirmation first.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from wsl.data import make_probe_set, make_scenario  # noqa: E402
from wsl.llm import prompts  # noqa: E402
from wsl.llm.client import estimate_tokens  # noqa: E402
from wsl.llm.estimate import estimate_episode  # noqa: E402
from wsl.llm.tools import tool_specs  # noqa: E402
from wsl.model import init_params  # noqa: E402
from wsl.runner import merge_cfg, method_family  # noqa: E402
from wsl.sweep import expand  # noqa: E402


def sizes_for(cfg, counter):
    sc = make_scenario(cfg["dataset"], cfg["il_type"], cfg["data_seed"], cfg["n_tasks"], cfg["classes_per_task"],
                       cfg["train_per_task"], cfg["input_perm_control"])
    t = sc.n_tasks - 1
    p = init_params(sc.n_inputs, cfg["width"], sc.n_outputs, cfg["model_seed"], cfg["arch"])
    probe = make_probe_set(sc, t, cfg["k_examples"], cfg["probe_old_per_class"], cfg["data_seed"])
    cond = cfg["llm"]["condition"]
    refs = {"old": p, "new": p} if cfg["ws_mode"] == "merge" else {"old": p}
    unit_names = prompts.output_unit_names(sc, t)
    if cond == "C0":
        system, messages = prompts.oneshot_messages(sc, t, p, refs, probe, cfg["ws_mode"], unit_names)
        tools = None
        user = messages[0]["content"]
    else:
        with_forward = cond == "C2" and cfg["forward_budget"] > 0
        system = prompts.system_prompt(sc, cfg["ws_mode"], with_forward)
        user = prompts.initial_user_message_agentic(sc, t, probe, cfg["ws_mode"], cfg["forward_budget"], 60)
        tools = tool_specs(with_forward, layers=list(p))
    return {"system_tokens": counter(system), "user_tokens": counter(user),
            "tools_tokens": counter(tools) if tools else 0,
            "weights_tokens_per_model": counter(prompts.weights_to_text(p)), "n_models": 1 + len(refs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--count-tokens-api", action="store_true")
    a = ap.parse_args()
    sweep = yaml.safe_load(open(a.config))
    runs = [merge_cfg(c) for c in expand(sweep) if method_family(c.get("method", "naive")) == "llm"]
    counter = estimate_tokens
    if a.count_tokens_api:
        if input("This sends prompts to the free count_tokens endpoint (needs an API key). Continue? [y/N] ").lower() != "y":
            return
        import anthropic
        client = anthropic.Anthropic()
        model = runs[0]["llm"]["model"]

        def counter(obj):  # noqa: F811
            import json
            text = obj if isinstance(obj, str) else json.dumps(obj)
            return client.messages.count_tokens(model=model, messages=[{"role": "user", "content": text}]).input_tokens

    cache, total = {}, 0.0
    print(f"{'condition':<10}{'K':>4}{'k':>4}{'mode':>8}{'in/ep(k)':>10}{'out/ep(k)':>10}{'$/episode':>10}{'$/run':>8}{'runs':>6}")
    groups = {}
    for c in runs:
        key = (c["llm"]["condition"], c["forward_budget"], c["k_examples"], c["ws_mode"], c["input_perm_control"], c["dataset"], c["il_type"], c["width"])
        groups.setdefault(key, []).append(c)
    for key, cs in groups.items():
        c = cs[0]
        if key not in cache:
            cache[key] = sizes_for(c, counter)
        est = estimate_episode(c["llm"]["condition"], cache[key], c["llm"]["model"], sweep.get("estimate", {}))
        n_ep = c["n_tasks"] - 1
        per_run = est["cost_usd"] * n_ep
        total += per_run * len(cs)
        inp = (est["input_tokens"] + est["cache_write_tokens"] + est["cache_read_tokens"]) / 1000
        print(f"{key[0]:<10}{key[1]:>4}{key[2]:>4}{key[3]:>8}{inp:>10.0f}{est['output_tokens']/1000:>10.1f}"
              f"{est['cost_usd']:>10.2f}{per_run:>8.2f}{len(cs):>6}")
    print(f"\nESTIMATED TOTAL: ${total:.2f} for {len(runs)} runs ({runs[0]['llm']['model']}); "
          f"global cap in config: ${sweep.get('budget', {}).get('max_dollars', 'none')}")


if __name__ == "__main__":
    main()
