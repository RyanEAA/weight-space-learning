"""Run one configuration (method x scenario x seeds) end to end and return a tidy row.

Method families
  gradient : naive joint ewc si lwf er agem hnet_ent          (wsl.baselines.gradient / hypernet)
  ws       : naive_ws average interp_probe interp_oracle imprint random_edit weight_align bias_calib
  search   : random_search es_1p1 cma_es                      (budget-matched)
  llm      : method == "llm" with llm.condition in C0 / C1 / C2 and llm.backend api|claude-cli|agent-sdk|mock

For the ws / search / llm families the sequence is:
  task 0        : plain training from the random init                      -> W_A
  task t >= 1   : old = params after t-1
                  new = naive fine-tuning of old on task t (merge mode)     -> W_B
                  probe = k examples per new class (+ small old-class buffer)
                  optional hidden-unit shuffle of old/new (same permutation)
                  params_t = method(old, new, probe, budget)
After every task the full accuracy matrix row R[t, :] is recorded. With the 2-task
Merge setting of the report (0-4 then 5-9) there is exactly one editing episode.

Every row carries, besides the CL metrics, the three budget axes of the report:
  forward_passes / forward_examples  (calls on the probe set / raw examples pushed through)
  examples_seen                      (training examples processed by the method itself)
  wall_time, tokens, tool calls, $   (LLM runs)
plus memory_floats (what the method stores besides the model) and the cost of producing
W_B by fine-tuning (finetune_*), which every weight-space method shares.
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
from .freeze import frozen_layers, trainable_layers
from .metrics import cl_metrics, edit_stats
from .model import eval_all, eval_union, flatten, init_params, n_params, param_counts, shuffle_hidden

GRADIENT_METHODS = ("naive", "joint", "ewc", "si", "lwf", "er", "agem", "hnet_ent", "hnet_hypercl")
WS_METHODS = tuple(weightspace.METHODS)
SEARCH_METHODS = tuple(search.METHODS)
ALL_METHODS = GRADIENT_METHODS + WS_METHODS + SEARCH_METHODS + ("llm",)

DEFAULTS: Dict[str, Any] = {
    "dataset": "split_mnist", "il_type": "class", "n_tasks": 5, "classes_per_task": 2,
    "train_per_task": None, "arch": "mlp", "width": 32, "data_seed": 0, "model_seed": 0,
    "method": "naive",
    "grad": {},                       # overrides for gradient.GradConfig
    "hnet": {},                       # overrides for hypernet.HnetConfig
    "ws_mode": "merge",               # merge | extend
    "k_examples": 5, "probe_old_per_class": 10,
    "forward_budget": 0,
    "hidden_shuffle": False, "input_perm_control": False,
    "search_sigma_rel": 0.1,
    "freeze_regime": "full",          # full | last | head  (wsl.freeze: layers that train on task B)
    "repeat": 0,                      # repeated attempt on identical inputs (LLM variance)
    "llm": {"condition": "C2", "backend": "api", "model": "claude-opus-5-5", "effort": "medium",
            "max_tokens": 32000, "allow_blend": True, "sandbox": False, "sandbox_strict": False, "informed": False, "wb_only": False, "caps": {}, "cli": {}, "sdk": {}},
    "experiment": "merge",            # merge | loop  (loop = wsl.loop, 'LLM in the loop')
    "loop": {"method": "naive", "checkins": [0, 10, 38], "forward_budget": 10, "probe_per_class": 10,
             "probe_old": False, "n_protect": 0},
    "reference": {},                  # random_edit: overrides locating the reference llm run
    "out_dir": "results/default",
    "save_deltas": True,
    "save_curves": True,
    # 2026-12 extension (wsl.ext_cells): a cell name fills the fields below; old configs are unaffected
    "ext_cell": None, "arch_spec": None, "val": False, "mnist_side": 7, "synthetic": None,
}


def merge_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(DEFAULTS)
    if cfg.get("ext_cell"):
        from .ext_cells import cell_cfg
        cell = cell_cfg(cfg["ext_cell"])
        cfg = {**cell, **cfg, "grad": {**cell["grad"], **cfg.get("grad", {})}}
        if str(cfg.get("method", "")).startswith("hnet"):         # hypernetwork trains as long as the cell does
            cfg["hnet"] = {"epochs": cell["grad"]["epochs"], **cfg.get("hnet", {})}
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    # the forward-pass budget only exists in condition C2 (and for the search family)
    if out["method"] == "llm" and out["llm"].get("condition") != "C2":
        out["forward_budget"] = 0
    if method_family(out["method"]) == "ws" and out["method"] not in ("random_edit", "interp_probe", "bias_calib", "probe_head", "interp_harmonic", "splice_calibrate"):
        out["forward_budget"] = 0
    if out["method"] != "llm" and not (out.get("experiment") == "loop" and out["loop"].get("method") == "llm"):
        out["repeat"] = 0
    return out


def scenario_for(cfg: Dict[str, Any]):
    """The scenario of a merged config (extension cells add the validation split, side and generator)."""
    kw = {}
    if cfg.get("val") or cfg.get("ext_cell"):
        kw = {"val": True, "mnist_side": cfg.get("mnist_side", 7), "synthetic": cfg.get("synthetic")}
    return make_scenario(cfg["dataset"], cfg["il_type"], cfg["data_seed"], cfg["n_tasks"],
                         cfg["classes_per_task"], cfg["train_per_task"], cfg["input_perm_control"], **kw)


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
    if cfg.get("experiment") == "loop":
        lp = cfg["loop"]
        m = lp["method"]
        if m == "llm":
            m = f"llm-{cfg['llm']['model']}-{cfg['llm']['effort']}" + ("-sb" if cfg["llm"].get("sandbox") else "")
        if lp.get("n_protect"):
            m += f"-n{lp['n_protect']}"
        if lp.get("protect_frac"):
            m += f"-f{lp['protect_frac']:g}"
        parts = [f"loop-{m}", (f"ext-{cfg['ext_cell'].replace('/', '-')}" if cfg.get("ext_cell") else
                                f"{cfg['dataset']}-{cfg['il_type']}-T{cfg['n_tasks']}-{cfg['arch']}-w{cfg['width']}"),
                 "ck" + "-".join(str(c) for c in lp["checkins"]) + f"-K{lp['forward_budget']}-p{lp['probe_per_class']}"
                 + ("-pold" if lp.get("probe_old") else "")]
        if cfg["input_perm_control"]:
            parts.append("ip")
        parts.append(f"ds{cfg['data_seed']}-ms{cfg['model_seed']}")
        if cfg.get("repeat"):
            parts.append(f"r{cfg['repeat']}")
        return "_".join(parts)
    fam = method_family(cfg["method"])
    parts = [cfg["method"]]
    if fam == "llm":
        parts[0] = f"llm-{cfg['llm']['condition']}-{cfg['llm']['model']}-{cfg['llm']['effort']}"
        if cfg["llm"].get("backend") == "agent-sdk":
            parts[0] += "-sdk"
    if cfg["method"] == "random_edit":
        ref = cfg["reference"]
        parts[0] = f"random_edit-of-{ref.get('method', 'llm')}-{ref.get('llm', {}).get('condition', cfg['llm']['condition'])}"
        if ref.get("repeat"):
            parts[0] += f"-r{ref['repeat']}"
    # method-specific hyper-parameters that differ from the defaults (keeps earlier ids stable)
    hp = {"ewc": ("ewc_lambda", "lam"), "si": ("si_c", "c"), "lwf": ("lwf_alpha", "alpha"),
          "er": ("buffer_per_class", "buf"), "agem": ("buffer_per_class", "buf")}.get(cfg["method"])
    if hp is not None and hp[0] in cfg["grad"] and cfg["grad"][hp[0]] != getattr(gradient.GradConfig(), hp[0]):
        parts[0] += f"-{hp[1]}{cfg['grad'][hp[0]]:g}"
    if cfg["method"] == "hnet_ent":
        from .baselines.hypernet import HnetConfig
        diffs = {k: v for k, v in cfg["hnet"].items() if v != getattr(HnetConfig(), k, None)}
        if diffs:
            parts[0] += "-" + "-".join(f"{k}{v}" if not isinstance(v, list) else f"{k}{'x'.join(map(str, v))}"
                                       for k, v in sorted(diffs.items()) if k not in ("epochs", "lr", "batch_size", "chunk_size"))
    if cfg["method"] == "hnet_hypercl":
        from .baselines.hypernet_hypercl import HypercLConfig
        diffs = {k: v for k, v in cfg["hnet"].items() if v != getattr(HypercLConfig(), k, None)
                 and k not in ("epochs", "lr", "batch_size", "chunk_size")}
        if diffs:
            parts[0] += "-" + "-".join(f"{k}{v}" if not isinstance(v, list) else f"{k}{'x'.join(map(str, v))}"
                                       for k, v in sorted(diffs.items()))
    arch = "" if cfg["arch"] == "mlp" else f"{cfg['arch']}-"
    if cfg.get("ext_cell"):
        parts.append(f"ext-{cfg['ext_cell'].replace('/', '-')}")
    else:
        parts.append(f"{cfg['dataset']}-{cfg['il_type']}-T{cfg['n_tasks']}-{arch}w{cfg['width']}")
    if fam != "gradient":
        parts.append(f"{cfg['ws_mode']}-k{cfg['k_examples']}-o{cfg['probe_old_per_class']}-K{cfg['forward_budget']}")
    if fam == "llm" and cfg["llm"].get("sandbox"):
        parts.append("sbstrict" if cfg["llm"].get("sandbox_strict") else "sb")
    if fam == "llm" and cfg["llm"].get("informed"):
        parts.append("inf")
    if fam == "llm" and cfg["llm"].get("wb_only"):
        parts.append("wbonly")
    if cfg["hidden_shuffle"]:
        parts.append("hs")
    if cfg["input_perm_control"]:
        parts.append("ip")
    if cfg.get("freeze_regime", "full") != "full":
        parts.append(f"fz-{cfg['freeze_regime']}")
    parts.append(f"ds{cfg['data_seed']}-ms{cfg['model_seed']}")
    if cfg["repeat"]:
        parts.append(f"r{cfg['repeat']}")
    return "_".join(parts)


def _flat_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten the config for the CSV row (nested dicts -> dotted keys)."""
    row = {}
    for k, v in cfg.items():
        if k in ("out_dir", "save_deltas", "save_curves"):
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


def make_client(cfg: Dict[str, Any], ledger=None, dry_run: bool = False):
    """The LLM client for a run, from llm.backend: api | claude-cli | agent-sdk | mock."""
    llm = cfg["llm"]
    backend = "mock" if dry_run else llm.get("backend", "api")
    if backend == "mock":
        from .llm.client import MockClient
        return MockClient(ledger=ledger if not dry_run else None)
    if backend == "api":
        from .llm.client import AnthropicClient
        return AnthropicClient(model=llm["model"], effort=llm["effort"], ledger=ledger)
    if backend == "claude-cli":
        from .llm.cli_backend import ClaudeCliClient
        return ClaudeCliClient(model=llm["model"], effort=llm["effort"], ledger=ledger, **llm.get("cli", {}))
    if backend == "agent-sdk":
        from agent_sdk.client import AgentSdkClient
        return AgentSdkClient(model=llm["model"], effort=llm["effort"], ledger=ledger, **llm.get("sdk", {}))
    raise ValueError(f"unknown llm backend {backend}")


def run_one(cfg_in: Dict[str, Any], client=None, ledger=None, dry_run: bool = False) -> Dict[str, Any]:
    """Run one configuration. ``client`` is required for method == 'llm' unless the backend
    can be built from the config. Returns the CSV row as a dict."""
    cfg = merge_cfg(cfg_in)
    if cfg.get("experiment") == "loop":
        from .loop import run_loop
        if cfg["loop"]["method"] == "llm" and client is None:
            client = make_client(cfg, ledger=ledger, dry_run=dry_run)
        return run_loop(cfg, client=client, ledger=ledger)
    run_id = make_run_id(cfg)
    t_start = time.time()
    sc = scenario_for(cfg)
    T = sc.n_tasks
    gcfg = gradient.GradConfig(**cfg["grad"])
    p0 = init_params(sc.n_inputs, cfg["width"], sc.n_outputs, cfg["model_seed"], cfg["arch"], spec=cfg.get("arch_spec"))
    b = eval_all(p0, sc)                     # random-init accuracies for FWT
    fam = method_family(cfg["method"])
    regime = cfg.get("freeze_regime", "full")
    trainable = trainable_layers(regime, list(p0)) if regime != "full" else None
    row: Dict[str, Any] = {"run_id": run_id, "family": fam, **_flat_cfg(cfg),
                           "n_params": n_params(p0), "param_counts": json.dumps(param_counts(p0)),
                           "n_trainable_params": int(sum(p0[k].size for k in (trainable or list(p0))))}
    episode_stats: List[Dict[str, Any]] = []
    deltas: Dict[str, np.ndarray] = {}
    curves: List[Dict[str, Any]] = []        # per-epoch test accuracies of trained methods

    def epoch_cb(t, epoch, params, seen, fwd, accs=None, acc_all=None):
        accs = eval_all(params, sc) if accs is None else np.asarray(accs)
        acc_all = eval_union(params, sc, t) if acc_all is None else acc_all
        curves.append({"task": int(t), "epoch": int(epoch), "examples_seen": int(seen),
                       "forward_examples": int(fwd), "acc_tasks": np.round(accs, 4).tolist(),
                       "acc_all": round(float(acc_all), 4)})

    if fam == "gradient":
        if cfg["method"] == "hnet_ent":
            from .baselines import hypernet
            w_a = gradient.finetune(p0, sc.tasks[0], sc, gcfg, cfg["model_seed"]) if trainable else None
            out = hypernet.train_sequence(sc, p0, hypernet.HnetConfig(**cfg["hnet"]), cfg["model_seed"],
                                          epoch_callback=epoch_cb if cfg["save_curves"] else None,
                                          fixed_from=w_a, trainable=trainable)
        elif cfg["method"] == "hnet_hypercl":
            from .baselines import hypernet_hypercl
            if trainable:
                raise ValueError("hnet_hypercl does not support partial-freezing regimes (use hnet_ent)")
            out = hypernet_hypercl.train_sequence(sc, p0, hypernet_hypercl.HypercLConfig(**cfg["hnet"]), cfg["model_seed"],
                                                  epoch_callback=epoch_cb if cfg["save_curves"] else None)
        else:
            out = gradient.train_sequence(cfg["method"], sc, p0, gcfg, cfg["model_seed"],
                                          epoch_callback=epoch_cb if cfg["save_curves"] else None,
                                          trainable_from_task1=trainable)
        R = out["R"]
        params = out["params_after"][-1]
        row.update(examples_seen=out["examples_seen"], forward_examples=out["forward_examples"],
                   forward_passes=float("nan"), memory_floats=out["memory_floats"])
        extra = dict(out.get("extra", {}))      # hnet_ent: acc_all comes from entropy inference
    else:
        R = np.zeros((T, T))
        params = gradient.finetune(p0, sc.tasks[0], sc, gcfg, cfg["model_seed"])
        R[0] = eval_all(params, sc)
        rng = np.random.default_rng([cfg["data_seed"], cfg["model_seed"], 99, cfg["repeat"]])
        if fam == "llm" and client is None:
            client = make_client(cfg, ledger=ledger, dry_run=dry_run)
        ref_deltas = None
        if cfg["method"] == "random_edit":
            ref_cfg = merge_cfg({**cfg_in, "method": "llm", **cfg["reference"]})
            ref_path = os.path.join(cfg["out_dir"], "deltas", make_run_id(ref_cfg) + ".npz")
            if not os.path.exists(ref_path):
                raise FileNotFoundError(f"random_edit needs the reference LLM run's deltas at {ref_path}")
            ref_deltas = dict(np.load(ref_path))
        ft_cost = {"examples_seen": 0, "forward_examples": 0}
        for t in range(1, T):
            old = params
            if cfg["ws_mode"] == "merge":
                new = gradient.finetune(old, sc.tasks[t], sc, gcfg, cfg["model_seed"], trainable=trainable)
                c = gradient.finetune_cost(sc.tasks[t], gcfg)
                ft_cost = {k: ft_cost[k] + c[k] for k in ft_cost}
            else:
                new = None
            probe = make_probe_set(sc, t, cfg["k_examples"], cfg["probe_old_per_class"], cfg["data_seed"])
            if cfg["hidden_shuffle"]:
                seed = cfg["data_seed"] * 100 + t
                old = shuffle_hidden(old, seed)
                new = shuffle_hidden(new, seed) if new is not None else None
            ctx = EditContext(sc, t, old, new, probe, cfg["forward_budget"], rng,
                              {"search_sigma_rel": cfg["search_sigma_rel"], "trainable": trainable})
            start = ctx.start
            if fam == "ws":
                if cfg["method"] == "random_edit":
                    ctx.extra["reference_delta"] = ref_deltas[f"task{t}"]
                params = weightspace.METHODS[cfg["method"]](ctx)
                st = {"forward_passes": ctx.extra.get("forward_passes_used", 0),
                      "forward_examples": ctx.extra.get("forward_examples_used", 0),
                      "chosen_alpha": ctx.extra.get("chosen_alpha"),
                      "wa_gamma": ctx.extra.get("wa_gamma"),
                      "calib_a": ctx.extra.get("calib_a"), "calib_c": ctx.extra.get("calib_c")}
            elif fam == "search":
                params = search.METHODS[cfg["method"]](ctx)
                st = {"forward_passes": ctx.extra.get("forward_passes_used", 0),
                      "forward_examples": ctx.extra.get("forward_examples_used", 0),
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
                                 max_tokens=llm["max_tokens"], allow_blend=llm.get("allow_blend", True),
                                 repeat=cfg["repeat"], sandbox=bool(llm.get("sandbox", False)),
                                 sandbox_strict=bool(llm.get("sandbox_strict", False)),
                                 informed=bool(llm.get("informed", False)),
                                 frozen=frozen_layers(regime, list(p0)) if trainable else None,
                                 wb_only=bool(llm.get("wb_only", False)))
                params = ep.params
                st = dict(ep.stats)
            st.update({k: v for k, v in edit_stats(start, params).items()})
            st["probe_acc_after"] = weightspace.probe_accuracy(params, ctx)
            st["probe_acc_start"] = weightspace.probe_accuracy(start, ctx)
            st["probe_n"] = len(probe)
            st["task"] = t
            episode_stats.append(st)
            deltas[f"task{t}"] = flatten(params) - flatten(start)
            R[t] = eval_all(params, sc)
        if fam == "llm" and cfg["save_deltas"]:
            os.makedirs(os.path.join(cfg["out_dir"], "deltas"), exist_ok=True)
            np.savez_compressed(os.path.join(cfg["out_dir"], "deltas", run_id + ".npz"), **deltas)
        row["finetune_examples_seen"] = ft_cost["examples_seen"]
        row["finetune_forward_examples"] = ft_cost["forward_examples"]
        row["examples_seen"] = 0           # the editing methods never train
        # memory: the two reference models (old, new) plus the probe set
        row["memory_floats"] = int(2 * n_params(p0) + (len(probe) * sc.n_inputs if T > 1 else 0))
        extra = {}

    row.update(cl_metrics(R, b))
    # old / new / all-digit accuracy of the final model (the Merge table of the report)
    row["acc_old"] = float(np.mean(R[T - 1, : T - 1])) if T > 1 else float("nan")
    row["acc_new"] = float(R[T - 1, T - 1])
    row["acc_all"] = eval_union(params, sc)
    row.update(extra)
    row["forgetting"] = float(np.mean([R[j, j] - R[T - 1, j] for j in range(T - 1)])) if T > 1 else float("nan")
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
                "forward_examples", "wall_time_s", "requests", "cached_replays", "n_turns")
        for k, vals in num.items():
            row[("sum_" if k in sums else "mean_") + k] = round(sum(vals) if k in sums else float(np.mean(vals)), 5)
        row["forward_passes"] = row.get("sum_forward_passes", 0)
        row["forward_examples"] = row.get("sum_forward_examples", 0)
        row["n_episodes"] = len(episode_stats)
        row["episodes_submitted"] = sum(int(bool(st.get("submitted", True))) for st in episode_stats)
        row["errors"] = ";".join(str(st.get("error", "")) for st in episode_stats if st.get("error"))
        if fam == "llm":
            row["submit_reasons"] = " || ".join(str(st.get("submit_reason", "")) for st in episode_stats)
    if curves and cfg["save_curves"]:
        os.makedirs(os.path.join(cfg["out_dir"], "curves"), exist_ok=True)
        with open(os.path.join(cfg["out_dir"], "curves", run_id + ".json"), "w") as f:
            json.dump({"run_id": run_id, "method": cfg["method"], "curve": curves}, f)
    row["wall_time_total_s"] = round(time.time() - t_start, 2)
    return row
