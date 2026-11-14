"""Run one configuration (method x scenario x seeds) end to end and return a tidy row.

Method families
  gradient : naive joint ewc si lwf er agem                  (wsl.baselines.gradient)
  ws       : naive_ws average interp_probe interp_oracle imprint random_edit
  search   : random_search es_1p1 cma_es                      (budget-matched)
  llm      : method == "llm" with llm.condition in C0 / C1 / C2

For the ws / search / llm families the sequence is:
  task 0        : plain training from the random init
  task t >= 1   : old = params after t-1
                  new = naive fine-tuning of old on task t      (merge mode only)
                  probe = k examples per new class (+ small old-class buffer)
                  optional hidden-unit shuffle of old/new (same permutation)
                  params_t = method(old, new, probe, budget)
After every task the full accuracy matrix row R[t, :] is recorded.
"""
from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .baselines import gradient, search, weightspace
from .baselines.weightspace import EditContext
from .data import make_probe_set, make_scenario
from .metrics import cl_metrics, edit_stats
from .model import eval_all, flatten, init_params, shuffle_hidden

GRADIENT_METHODS = ("naive", "joint", "ewc", "si", "lwf", "er", "agem")
WS_METHODS = tuple(weightspace.METHODS)
SEARCH_METHODS = tuple(search.METHODS)
ALL_METHODS = GRADIENT_METHODS + WS_METHODS + SEARCH_METHODS + ("llm",)

DEFAULTS: Dict[str, Any] = {
    "dataset": "split_mnist", "il_type": "class", "n_tasks": 5, "classes_per_task": 2,
    "train_per_task": None, "width": 32, "data_seed": 0, "model_seed": 0,
    "method": "naive",
    "grad": {},                       # overrides for gradient.GradConfig
    "ws_mode": "merge",               # merge | extend
    "k_examples": 5, "probe_old_per_class": 10,
    "forward_budget": 0,
    "hidden_shuffle": False, "input_perm_control": False,
    "search_sigma_rel": 0.1,
    "llm": {"condition": "C2", "model": "claude-opus-5-5", "effort": "medium", "max_tokens": 32000,
            "allow_blend": True, "caps": {}},
    "reference": {},                  # random_edit: overrides locating the reference llm run
    "out_dir": "results/default",
    "save_deltas": True,
}


def merge_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(DEFAULTS)
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    # the forward-pass budget only exists in condition C2 (and for the search family)
    if out["method"] == "llm" and out["llm"].get("condition") != "C2":
        out["forward_budget"] = 0
    if method_family(out["method"]) == "ws" and out["method"] not in ("random_edit",):
        out["forward_budget"] = 0 if out["method"] != "interp_probe" else out["forward_budget"]
    return out


def method_family(method: str) -> str:
    if method in GRADIENT_METHODS:
        return "gradient"
    if method in WS_METHODS:
        return "ws"
    if method in SEARCH_METHODS:
        return "search"
    if method == "llm":
        return "llm"
    raise ValueError(f"unknown method {method}; choose from {ALL_METHODS}")


def make_run_id(cfg: Dict[str, Any]) -> str:
    cfg = merge_cfg(cfg)
    fam = method_family(cfg["method"])
    parts = [cfg["method"]]
    if fam == "llm":
        parts[0] = f"llm-{cfg['llm']['condition']}-{cfg['llm']['model']}-{cfg['llm']['effort']}"
    if cfg["method"] == "random_edit":
        ref = cfg["reference"]
        parts[0] = f"random_edit-of-{ref.get('method', 'llm')}-{ref.get('llm', {}).get('condition', cfg['llm']['condition'])}"
    parts.append(f"{cfg['dataset']}-{cfg['il_type']}-T{cfg['n_tasks']}-w{cfg['width']}")
    if fam != "gradient":
        parts.append(f"{cfg['ws_mode']}-k{cfg['k_examples']}-o{cfg['probe_old_per_class']}-K{cfg['forward_budget']}")
    if cfg["hidden_shuffle"]:
        parts.append("hs")
    if cfg["input_perm_control"]:
        parts.append("ip")
    parts.append(f"ds{cfg['data_seed']}-ms{cfg['model_seed']}")
    return "_".join(parts)


def _flat_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten the config for the CSV row (nested dicts -> dotted keys)."""
    row = {}
    for k, v in cfg.items():
        if k in ("out_dir", "save_deltas"):
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    row[f"{k}.{kk}"] = json.dumps(vv, sort_keys=True)
                else:
                    row[f"{k}.{kk}"] = vv
        else:
            row[k] = v
    return row


def run_one(cfg_in: Dict[str, Any], client=None, ledger=None, dry_run: bool = False) -> Dict[str, Any]:
    """Run one configuration. ``client`` is required for method == 'llm' (a MockClient
    is substituted when dry_run=True). Returns the CSV row as a dict."""
    cfg = merge_cfg(cfg_in)
    run_id = make_run_id(cfg)
    t_start = time.time()
    sc = make_scenario(cfg["dataset"], cfg["il_type"], cfg["data_seed"], cfg["n_tasks"],
                       cfg["classes_per_task"], cfg["train_per_task"], cfg["input_perm_control"])
    T = sc.n_tasks
    gcfg = gradient.GradConfig(**cfg["grad"])
    p0 = init_params(sc.n_inputs, cfg["width"], sc.n_outputs, cfg["model_seed"])
    b = eval_all(p0, sc)                     # random-init accuracies for FWT
    fam = method_family(cfg["method"])
    row: Dict[str, Any] = {"run_id": run_id, "family": fam, **_flat_cfg(cfg)}
    episode_stats: List[Dict[str, Any]] = []
    deltas: Dict[str, np.ndarray] = {}

    if fam == "gradient":
        out = gradient.train_sequence(cfg["method"], sc, p0, gcfg, cfg["model_seed"])
        R = out["R"]
    else:
        R = np.zeros((T, T))
        params = gradient.finetune(p0, sc.tasks[0], sc, gcfg, cfg["model_seed"])
        R[0] = eval_all(params, sc)
        rng = np.random.default_rng([cfg["data_seed"], cfg["model_seed"], 99])
        if fam == "llm" and client is None:
            if not dry_run:
                raise ValueError("an LLM client is required for method 'llm'")
            from .llm.client import MockClient
            client = MockClient(ledger=ledger)
        ref_deltas = None
        if cfg["method"] == "random_edit":
            ref_cfg = merge_cfg({**cfg_in, "method": "llm", **cfg["reference"]})
            ref_path = os.path.join(cfg["out_dir"], "deltas", make_run_id(ref_cfg) + ".npz")
            if not os.path.exists(ref_path):
                raise FileNotFoundError(f"random_edit needs the reference LLM run's deltas at {ref_path}")
            ref_deltas = dict(np.load(ref_path))
        for t in range(1, T):
            old = params
            new = gradient.finetune(old, sc.tasks[t], sc, gcfg, cfg["model_seed"]) if cfg["ws_mode"] == "merge" else None
            probe = make_probe_set(sc, t, cfg["k_examples"], cfg["probe_old_per_class"], cfg["data_seed"])
            if cfg["hidden_shuffle"]:
                seed = cfg["data_seed"] * 100 + t
                old = shuffle_hidden(old, seed)
                new = shuffle_hidden(new, seed) if new is not None else None
            ctx = EditContext(sc, t, old, new, probe, cfg["forward_budget"], rng,
                              {"search_sigma_rel": cfg["search_sigma_rel"]})
            start = ctx.start
            if fam == "ws":
                if cfg["method"] == "random_edit":
                    ctx.extra["reference_delta"] = ref_deltas[f"task{t}"]
                params = weightspace.METHODS[cfg["method"]](ctx)
                st = {"forward_passes": ctx.extra.get("forward_passes_used", 0),
                      "chosen_alpha": ctx.extra.get("chosen_alpha")}
            elif fam == "search":
                params = search.METHODS[cfg["method"]](ctx)
                st = {"forward_passes": ctx.extra.get("forward_passes_used", 0),
                      "best_probe_fitness": ctx.extra.get("best_probe_fitness")}
            else:
                from .llm.client import Caps
                from .llm.conditions import run_episode
                llm = cfg["llm"]
                caps = Caps(**llm.get("caps", {}))
                refs = {"old": old} if new is None else {"old": old, "new": new}
                tpath = os.path.join(cfg["out_dir"], "episodes", f"{run_id}_task{t}.jsonl")
                ep = run_episode(llm["condition"], sc, t, start, refs, probe, cfg["ws_mode"], client, caps,
                                 forward_budget=cfg["forward_budget"], transcript_path=tpath,
                                 max_tokens=llm["max_tokens"], allow_blend=llm.get("allow_blend", True))
                params = ep.params
                st = dict(ep.stats)
            st.update({k: v for k, v in edit_stats(start, params).items()})
            st["probe_acc_after"] = weightspace.probe_accuracy(params, ctx)
            st["probe_acc_start"] = weightspace.probe_accuracy(start, ctx)
            st["task"] = t
            episode_stats.append(st)
            deltas[f"task{t}"] = flatten(params) - flatten(start)
            R[t] = eval_all(params, sc)
        if fam == "llm" and cfg["save_deltas"]:
            os.makedirs(os.path.join(cfg["out_dir"], "deltas"), exist_ok=True)
            np.savez_compressed(os.path.join(cfg["out_dir"], "deltas", run_id + ".npz"), **deltas)

    row.update(cl_metrics(R, b))
    for i in range(T):
        for j in range(T):
            row[f"R_{i}_{j}"] = round(float(R[i, j]), 4)
    row["b_random"] = json.dumps(np.round(b, 4).tolist())
    if episode_stats:
        num = {}
        for st in episode_stats:
            for k, v in st.items():
                if isinstance(v, (int, float, bool)) and not isinstance(v, bool) and v == v:
                    num.setdefault(k, []).append(float(v))
        sums = ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens",
                "total_input_tokens", "cost_usd", "tool_calls", "tool_errors", "forward_passes",
                "wall_time_s", "requests", "cached_replays", "n_turns")
        for k, vals in num.items():
            row[("sum_" if k in sums else "mean_") + k] = round(sum(vals) if k in sums else float(np.mean(vals)), 5)
        row["n_episodes"] = len(episode_stats)
        row["episodes_submitted"] = sum(int(bool(st.get("submitted", True))) for st in episode_stats)
        row["errors"] = ";".join(str(st.get("error", "")) for st in episode_stats if st.get("error"))
    row["wall_time_total_s"] = round(time.time() - t_start, 2)
    return row
