"""'LLM in the loop': training on task B with check-ins at which a controller may edit the
weights and set a protection map for the training that follows.

Protocol (Gate 4 of the plan, 2026-11-14):
  * start from W_A (trained on digits 0-4); train on task B (digits 5-9) exactly as the Merge
    setting does (Adam, lr 2e-3, batch 64, 60 epochs = 2,280 gradient steps);
  * check-ins at gradient steps 0 (before task B starts), 10, and 38 (end of epoch 1); at
    each check-in the controller sees W_A, the current weights, the earlier check-in
    checkpoints, and may (a) edit the current weights and (b) set a protection map: one scale
    s in [0, 1] per weight, applied to every later optimiser update as
        w <- w_prev + s * (w_adam - w_prev)
    (s = 0 freezes the weight, s = 1 trains it normally); the map stays in force until a later
    check-in changes it;
  * the controller's only data are K forward passes per check-in on a probe set of NEW digits
    (variant ``probe_old``: old digits too; then ER gets the same examples).

Controllers
  naive          nothing
  ewc            EWC penalty from step 0 (Fisher on task-A data), no map
  er             replay of the probe examples mixed into every batch (matched examples), no map
  random_mask    freeze n random weights from step 0           (n = the LLM's protected count)
  magnitude_mask freeze the n largest |W_A| weights from step 0
  fisher_mask    freeze the n weights with the largest task-A Fisher (EWC importance)
  headnew_mask   freeze everything except the new-class columns/biases of the output layer
                 (the map a controller would set if it knew that only the new head needs to learn)
  cma_es         at every check-in: CMA-ES edit (per-tensor interpolation W_A <-> current + bias
                 offsets) with the same forward budget, no map
  llm            one harness episode per check-in (tools of the Merge harness + set_protection,
                 forward_pass with budget K, optional sandbox)

Everything is recorded: old/new/all test accuracy every epoch and at steps 0/5/10/20/38 of
epoch 1 (check-ins marked), the map (fraction protected per layer, number frozen), edit
statistics per check-in and the LLM cost per check-in.
"""
from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import gradient, search
from .baselines.weightspace import EditContext
from .data import ProbeSet, Scenario, make_scenario, sample_per_class
from .metrics import edit_stats
from .model import (Params, accuracy, copy_params, eval_union, flatten, from_torch, init_params, layer_names,
                    to_torch, unflatten, view2d)

torch.set_num_threads(1)

CHECKINS_DEFAULT = [0, 10, 38]          # gradient steps (38 = end of epoch 1 with 2,400 examples / batch 64)
EVAL_STEPS_EPOCH1 = [0, 5, 10, 20, 38]
LOOP_METHODS = ("naive", "ewc", "er", "random_mask", "magnitude_mask", "fisher_mask", "headnew_mask", "cma_es", "llm")


# ----------------------------------------------------------------------------------------
# protection map
# ----------------------------------------------------------------------------------------

class ProtectionMap:
    """One scale in [0, 1] per weight, stored per layer as float32 arrays."""

    def __init__(self, like: Params):
        self.scales: Params = {k: np.ones_like(v, dtype=np.float32) for k, v in like.items()}

    def set_slice(self, layer: str, scale: float, rows=None, cols=None):
        v = view2d(self.scales[layer])
        s = float(np.clip(scale, 0.0, 1.0))
        if v.ndim == 1:
            v[slice(*rows) if rows else slice(None)] = s
        else:
            v[slice(*rows) if rows else slice(None), slice(*cols) if cols else slice(None)] = s

    def set_mask_from_flat(self, frozen_idx: np.ndarray, like: Params):
        flat = np.ones(sum(v.size for v in like.values()), dtype=np.float32)
        flat[frozen_idx] = 0.0
        self.scales = unflatten(flat, like)

    def summary(self) -> Dict[str, Any]:
        out = {}
        tot_frozen = tot_protected = tot = 0
        for k, v in self.scales.items():
            n = v.size; nf = int((v == 0).sum()); npr = int((v < 1).sum())
            out[k] = {"frozen": nf, "protected(<1)": npr, "n": n, "mean_scale": round(float(v.mean()), 4)}
            tot_frozen += nf; tot_protected += npr; tot += n
        out["total"] = {"frozen": tot_frozen, "protected(<1)": tot_protected, "n": tot,
                        "frac_protected": round(tot_protected / tot, 4)}
        return out


# ----------------------------------------------------------------------------------------
# the controlled training loop
# ----------------------------------------------------------------------------------------

def resolve_checkins(spec, steps_per_epoch: int) -> List[int]:
    """Check-ins as gradient steps; entries 'eN' mean the end of epoch N (= N * steps_per_epoch)."""
    out = []
    for c in spec:
        if isinstance(c, str) and c.startswith("e"):
            out.append(int(c[1:]) * steps_per_epoch)
        else:
            out.append(int(c))
    return sorted(set(out))


def make_loop_probe(scenario: Scenario, data_seed: int, per_class: int, include_old: bool) -> ProbeSet:
    rng = np.random.default_rng([int(data_seed), 555])
    xs, ys, ts, news = [], [], [], []
    for j, task in enumerate(scenario.tasks):
        if j == 0 and not include_old:
            continue
        idx = sample_per_class(task.x_train, task.y_train, per_class, rng)
        xs.append(task.x_train[idx]); ys.append(task.y_train[idx])
        ts.append(np.full(len(idx), j)); news.append(np.full(len(idx), j == 1))
    x = np.concatenate(xs); y = np.concatenate(ys)
    return ProbeSet(x, y, np.concatenate(ts), np.concatenate(news), np.arange(len(x)))


class LoopState:
    """What a controller sees at a check-in."""

    def __init__(self, scenario, w_a, params, checkpoints, probe, step, epoch, total_steps, pmap, forward_budget):
        self.scenario = scenario
        self.w_a = w_a
        self.params = params
        self.checkpoints = checkpoints
        self.probe = probe
        self.step = step
        self.epoch = epoch
        self.total_steps = total_steps
        self.pmap = pmap
        self.forward_budget = forward_budget


def run_loop(cfg: Dict[str, Any], client=None, ledger=None) -> Dict[str, Any]:
    """Run one in-the-loop configuration. Returns the CSV row (plus 'curve' written to disk)."""
    from .runner import make_run_id
    t_start = time.time()
    run_id = make_run_id(cfg)
    from .runner import scenario_for
    sc = scenario_for(cfg)
    gcfg = gradient.GradConfig(**cfg["grad"])
    loop = cfg["loop"]
    method = loop["method"]
    steps_per_epoch_b = int(np.ceil(len(sc.tasks[1].x_train) / gcfg.batch_size))
    checkins = resolve_checkins(loop.get("checkins", CHECKINS_DEFAULT), steps_per_epoch_b)
    K = int(loop.get("forward_budget", 10))
    # budget_mode 'per_checkin' (Gate 4, default): K forward passes at every check-in;
    # 'total' (2026-12 extension): K forward passes in total, shared across all check-ins
    budget_total = loop.get("budget_mode", "per_checkin") == "total"
    remaining = [K]
    p0 = init_params(sc.n_inputs, cfg["width"], sc.n_outputs, cfg["model_seed"], cfg["arch"], spec=cfg.get("arch_spec"))
    w_a = gradient.finetune(p0, sc.tasks[0], sc, gcfg, cfg["model_seed"])
    probe = make_loop_probe(sc, cfg["data_seed"], int(loop.get("probe_per_class", 10)), bool(loop.get("probe_old", False)))
    task = sc.tasks[1]
    rng = np.random.default_rng([cfg["data_seed"], cfg["model_seed"], 77, cfg.get("repeat", 0)])
    torch.manual_seed(int(cfg["model_seed"]) * 1000 + 1)
    order_rng = np.random.default_rng([int(cfg["model_seed"]), 7, 1])     # same minibatch order as finetune()

    params = copy_params(w_a)
    pmap = ProtectionMap(params)
    checkpoints: List[Params] = []
    curve: List[Dict[str, Any]] = []
    checkin_stats: List[Dict[str, Any]] = []
    n = len(task.x_train)
    steps_per_epoch = int(np.ceil(n / gcfg.batch_size))
    total_steps = steps_per_epoch * gcfg.epochs

    # ---- method-specific state ------------------------------------------------------------
    fisher = None
    if method in ("ewc", "fisher_mask"):
        m_a = to_torch(w_a)
        f = gradient._diag_fisher(m_a, sc.tasks[0], sc, gcfg.ewc_fisher_samples, np.random.default_rng([cfg["model_seed"], 7]))
        fisher = _torch_fisher_to_params(f, w_a)          # dict layout (linear weights transposed back)
    n_protect = int(loop.get("n_protect", 0))
    if loop.get("protect_frac"):                     # extension: mask size as a fraction of all weights
        n_protect = int(round(float(loop["protect_frac"]) * flatten(w_a).size))
    if method in ("random_mask", "magnitude_mask", "fisher_mask") and n_protect > 0:
        flat_a = flatten(w_a)
        if method == "random_mask":
            idx = rng.choice(flat_a.size, n_protect, replace=False)
        elif method == "magnitude_mask":
            idx = np.argsort(-np.abs(flat_a))[:n_protect]
        else:
            idx = np.argsort(-flatten(fisher))[:n_protect]
        pmap.set_mask_from_flat(idx, w_a)
    if method == "headnew_mask":
        from .model import head_names
        Wk, bk = head_names(w_a)
        new_units = list(task.active_outputs)
        for k in pmap.scales:
            pmap.scales[k][...] = 0.0
        pmap.scales[Wk][:, new_units] = 1.0
        pmap.scales[bk][new_units] = 1.0
    replay = probe if method == "er" else None

    def evaluate(step, epoch, label=""):
        curve.append({"step": int(step), "epoch": int(epoch), "checkin": label,
                      "old": accuracy(params, sc.tasks[0].x_test, sc.tasks[0].y_test),
                      "new": accuracy(params, task.x_test, task.y_test), "all": eval_union(params, sc),
                      "frac_protected": pmap.summary()["total"]["frac_protected"]})

    def checkin(step, epoch, idx):
        nonlocal params
        start = copy_params(params)
        st: Dict[str, Any] = {"checkin": idx, "step": int(step), "epoch": int(epoch)}
        if budget_total:
            # the LLM sees (and may spend) everything that is left; CMA-ES spreads what is left evenly
            # over the remaining check-ins
            k_here = remaining[0] if method == "llm" else remaining[0] // (len(checkins) - idx)
        else:
            k_here = K
        state = LoopState(sc, w_a, params, checkpoints, probe, step, epoch, total_steps, pmap, k_here)
        state.checkins = checkins
        t0 = time.time()
        if method == "cma_es" and k_here <= 0:
            st.update(forward_passes=0, forward_examples=0)
        elif method == "cma_es":
            ctx = EditContext(sc, 1, w_a, params, probe, k_here, rng, {"search_sigma_rel": cfg["search_sigma_rel"]})
            params = search.cma_es(ctx)
            st.update(forward_passes=ctx.extra.get("forward_passes_used", 0),
                      forward_examples=ctx.extra.get("forward_examples_used", 0))
        elif method == "llm" and _run_capped(cfg, checkin_stats, t_start):
            # run-level hard stop (extension gate 2026-12-07): once the run has spent its $ or wall-time cap,
            # the remaining check-ins make no edit and training continues unchanged
            st.update(forward_passes=0, forward_examples=0, skipped_cap=True)
        elif method == "llm":
            ep = _llm_checkin(cfg, sc, state, client, run_id, idx)
            params = ep.params
            if getattr(ep, "session", None) is not None and hasattr(ep.session, "pmap"):
                pmap.scales = {k: np.asarray(v, dtype=np.float32) for k, v in ep.session.pmap.scales.items()}
            st.update({k: v for k, v in ep.stats.items() if isinstance(v, (int, float, str, bool))})
        # masks / naive / ewc / er: nothing to do at the check-in (their action is continuous)
        remaining[0] -= int(st.get("forward_passes", 0) or 0)
        st["forward_budget_offered"] = int(k_here)
        st["forward_budget_left"] = int(remaining[0])
        st.update({"edit_" + k: v for k, v in edit_stats(start, params).items()})
        st["map"] = pmap.summary()["total"]
        st["wall_time_s"] = round(time.time() - t0, 2)
        checkpoints.append(copy_params(params))
        checkin_stats.append(st)

    # ---- training ----------------------------------------------------------------------
    model = to_torch(params)
    opt = torch.optim.Adam(model.parameters(), lr=gcfg.lr)
    X = torch.from_numpy(task.x_train); Y = torch.from_numpy(task.y_train)
    anchors = [p.detach().clone() for p in model.parameters()] if method == "ewc" else None
    fisher_t = ([torch.from_numpy(fisher[k] if fisher[k].shape == tuple(p.shape) else fisher[k].T.copy())
                 for k, p in zip(layer_names(w_a), model.parameters())] if method == "ewc" else None)
    step = 0
    examples_seen = 0
    ck_set = set(checkins)
    eval_steps = set(EVAL_STEPS_EPOCH1) | {40, steps_per_epoch_b} if budget_total else set(EVAL_STEPS_EPOCH1)
    for epoch in range(gcfg.epochs):
        order = torch.from_numpy(order_rng.permutation(n))
        for s in range(0, n, gcfg.batch_size):
            if step in ck_set:
                params = from_torch(model)
                evaluate(step, epoch, label=f"before check-in {checkins.index(step)}")
                checkin(step, epoch, checkins.index(step))
                model = to_torch(params)                          # controller may have edited
                opt = _rebuild_opt(opt, model, gcfg.lr)
                evaluate(step, epoch, label=f"after check-in {checkins.index(step)}")
                ck_set.discard(step)
            if epoch == 0 and step in eval_steps and step not in checkins:
                params = from_torch(model); evaluate(step, epoch)
            bi = order[s:s + gcfg.batch_size]
            xb, yb = X[bi], Y[bi]
            if replay is not None and len(replay) > 0:
                ridx = rng.choice(len(replay), min(len(bi), len(replay)), replace=False)
                xb = torch.cat([xb, torch.from_numpy(replay.x[ridx])]); yb = torch.cat([yb, torch.from_numpy(replay.y[ridx])])
            prev = [p.detach().clone() for p in model.parameters()]
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if method == "ewc":
                for f_, a_, p_ in zip(fisher_t, anchors, model.parameters()):
                    loss = loss + (gcfg.ewc_lambda / 2) * (f_ * (p_ - a_) ** 2).sum()
            loss.backward()
            opt.step()
            examples_seen += int(len(xb))
            # protection map: w <- w_prev + s * (w_new - w_prev)   (scales in the parameter's own orientation)
            with torch.no_grad():
                for (name, p_), pv in zip(_named(model, w_a), prev):
                    sc_np = pmap.scales[name]
                    if sc_np.min() < 1:
                        sc_ = torch.from_numpy(sc_np if sc_np.shape == tuple(p_.shape) else sc_np.T.copy())
                        p_.copy_(pv + sc_ * (p_ - pv))
            step += 1
        params = from_torch(model)
        if step not in ck_set:                 # a check-in at the next epoch's first step evaluates itself
            evaluate(step, epoch)
    params = from_torch(model)

    # ---- row -------------------------------------------------------------------------
    from .runner import _flat_cfg
    row: Dict[str, Any] = {"run_id": run_id, "family": "loop", **_flat_cfg(cfg), "method": "loop-" + method,
                           "n_params": int(flatten(p0).size), "examples_seen": examples_seen,
                           "forward_examples": 3 * examples_seen}
    row["acc_old"] = accuracy(params, sc.tasks[0].x_test, sc.tasks[0].y_test)
    row["acc_new"] = accuracy(params, task.x_test, task.y_test)
    row["acc_all"] = eval_union(params, sc)
    row["acc_old_wa"] = accuracy(w_a, sc.tasks[0].x_test, sc.tasks[0].y_test)
    row["forgetting"] = row["acc_old_wa"] - row["acc_old"]
    summ = pmap.summary()["total"]
    row["n_frozen"] = summ["frozen"]; row["n_protected"] = summ["protected(<1)"]; row["frac_protected"] = summ["frac_protected"]
    row["map_per_layer"] = json.dumps({k: v["protected(<1)"] for k, v in pmap.summary().items() if k != "total"})
    row["n_checkins"] = len(checkin_stats)
    for st in checkin_stats:
        i = st["checkin"]
        for k, v in st.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                row[f"ck{i}_{k}"] = v
    sums = ("forward_passes", "forward_examples", "tool_calls", "cost_usd", "wall_time_s", "n_turns", "sandbox_runs")
    for k in sums:
        vals = [st.get(k, 0) or 0 for st in checkin_stats]
        row["sum_" + k] = float(np.sum(vals))
    row["probe_n"] = len(probe)
    row["wall_time_total_s"] = round(time.time() - t_start, 2)
    out_dir = cfg["out_dir"]
    os.makedirs(os.path.join(out_dir, "curves"), exist_ok=True)
    with open(os.path.join(out_dir, "curves", run_id + ".json"), "w") as f:
        json.dump({"run_id": run_id, "method": "loop-" + method, "checkins": checkins, "curve": curve,
                   "checkin_stats": checkin_stats}, f, default=str)
    return row


def _run_capped(cfg, checkin_stats, t_start) -> bool:
    """True once the LLM check-ins of this run have reached ``loop.run_cap_usd`` (nominal) or the run
    has been going for ``loop.run_cap_min`` minutes. Both default to off."""
    lp = cfg.get("loop", {})
    cap_usd, cap_min = lp.get("run_cap_usd"), lp.get("run_cap_min")
    spent = sum(float(st.get("cost_usd", 0) or 0) for st in checkin_stats)
    if cap_usd is not None and spent >= float(cap_usd):
        return True
    return cap_min is not None and (time.time() - t_start) / 60.0 >= float(cap_min)


def _rebuild_opt(opt, model, lr):
    """Fresh Adam on the (possibly edited) model. Edits at a check-in invalidate the moment
    estimates of the edited weights; restarting Adam is the simplest consistent choice."""
    return torch.optim.Adam(model.parameters(), lr=lr)


def _named(model, like: Params):
    """(layer name, torch parameter) pairs in the dict order of ``like``. TorchNet declares its
    layers in dict order with weight then bias, so the orders coincide; linear weights are stored
    transposed by torch and the caller transposes the map accordingly."""
    return list(zip(layer_names(like), model.parameters()))


def _torch_fisher_to_params(fisher_list, like: Params) -> Params:
    """Diagonal Fisher from the torch parameter list to the numpy dict layout (transposing linear weights)."""
    out = {}
    for name, f in zip(layer_names(like), fisher_list):
        f = f.numpy()
        out[name] = f.T.copy() if (f.ndim == 2 and f.shape != like[name].shape) else f.copy()
    return out


# ----------------------------------------------------------------------------------------
# LLM controller
# ----------------------------------------------------------------------------------------

def _llm_checkin(cfg, sc, state: LoopState, client, run_id, idx):
    from .llm import prompts
    from .llm.client import Caps
    from .llm.conditions import run_episode
    from .llm.loop_tools import LoopEditSession
    llm = cfg["llm"]
    caps = Caps(**llm.get("caps", {}))
    unit_names = prompts.output_unit_names(sc, 1)
    session = LoopEditSession(sc, 1, state.params, {"old": state.w_a}, state.probe, forward_budget=state.forward_budget,
                              max_tool_calls=caps.max_tool_calls, output_unit_names=unit_names,
                              sandbox_enabled=bool(llm.get("sandbox", False)), pmap=state.pmap,
                              loop_info={"checkin_index": idx, "gradient_step": state.step, "epoch": state.epoch,
                                         "total_steps": state.total_steps, "checkins": getattr(state, "checkins", None) or cfg["loop"].get("checkins", CHECKINS_DEFAULT),
                                         "n_checkpoints": len(state.checkpoints)},
                              checkpoints_prior=state.checkpoints)
    tpath = os.path.join(cfg["out_dir"], "episodes", f"{run_id}_checkin{idx}.jsonl")
    ep = run_episode("C2", sc, 1, state.params, {"old": state.w_a}, state.probe, "loop", client, caps,
                     forward_budget=state.forward_budget, transcript_path=tpath, max_tokens=llm["max_tokens"],
                     allow_blend=llm.get("allow_blend", False), repeat=cfg.get("repeat", 0),
                     sandbox=bool(llm.get("sandbox", False)), session=session)
    return ep
