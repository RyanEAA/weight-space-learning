#!/usr/bin/env python
"""Stage 1 sanity checks (one seed, Split MNIST task 1 = digits 0/1), device cuda > mps > cpu.

  (a) a single-task class-conditional diffusion model generates recognisable digits:
      evaluation-classifier accuracy on its samples >= 90 %;
  (b) the hypernetwork-conditioned denoiser (design ii) trained on the same task matches (a)
      within 5 points;
  (c) the match classifier reaches >= 95 % pair accuracy on one task (validation pairs: real
      validation input vs. generated candidate; test pairs reported alongside).

Guidance weight and DDIM step count are chosen on the validation split (FID-style distance to the
validation images in the evaluation classifier's feature space); test images are only used for the
reported numbers. Everything is checkpointed under results/diffusion/stage1/seed{s}/ and skipped if
present; results go to seed{s}/sanity.json and the per-seed rows of sanity_checks.csv (rows of other
seeds are kept, so further seeds can be added later).

    .venv/bin/python -m cl_diffusion.stage1_sanity --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .classifiers import EvalNet, MatchNet, accuracy, features, frechet_distance, predict, train_classifier
from .data import ROOT, from_model, split_mnist, to_model
from .device import device_name, get_device, seed_all, sync
from .diffusion import Schedule, ddim_sample, denoising_error
from .hyper import HnetDenoiser
from .train import save_ckpt, train_class_denoiser, train_hnet_denoiser
from .unet import ClassDenoiser

OUT = os.path.join(ROOT, "results", "diffusion", "stage1")
GUIDANCES = (0.0, 1.0, 2.0, 3.0)
STEPS = (10, 25, 50)


def log_to(path):
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); f.write(line + "\n"); f.flush()
    return log


def save_grid(x: np.ndarray, path: str, nrow: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.clip(x[:, 0], 0, 1)
    n = len(x); ncol = int(np.ceil(n / nrow))
    H, W = x.shape[1:]
    canvas = np.ones((nrow * (H + 2), ncol * (W + 2)))
    for i in range(n):
        r, c = divmod(i, ncol)
        canvas[r * (H + 2):r * (H + 2) + H, c * (W + 2):c * (W + 2) + W] = x[i]
    plt.imsave(path, canvas, cmap="gray", vmin=0, vmax=1)


def generate(eps_fn, sched, labels_local: np.ndarray, device, steps, guidance, null, seed, bs=500):
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, len(labels_local), bs):
        y = torch.from_numpy(labels_local[s:s + bs]).long().to(device)
        out.append(from_model(ddim_sample(eps_fn, sched, y, (1, 28, 28), steps, guidance, null, generator=g)).cpu())
    return torch.cat(out).numpy()


def timed_sampling(eps_fn, sched, device, null, n=100):
    """Wall-clock of one sampling run of n samples (with CFG, i.e. 2 network evaluations per step)."""
    res = {}
    for st in STEPS:
        y = torch.zeros(n, dtype=torch.long, device=device)
        ddim_sample(eps_fn, sched, y[:4], (1, 28, 28), 2, 1.0, null)            # warm-up
        sync(device); t0 = time.time()
        ddim_sample(eps_fn, sched, y, (1, 28, 28), st, 1.0, null)
        sync(device); res[st] = round(time.time() - t0, 3)
    return res


def quality(evalnet, x_gen, y_global, f_val, f_test, device):
    fg = features(evalnet, x_gen, device)
    return {"eval_acc": float((predict(evalnet, x_gen, device) == y_global).mean()),
            "fid_val": frechet_distance(fg, f_val), "fid_test": frechet_distance(fg, f_test)}


def choose_and_measure(name, eps_fn, null, classes, sched, evalnet, f_val, f_test, device, seed, log, n_per_class=500):
    """Guidance chosen at 25 steps by validation FID; then the step count: the fewest steps whose
    validation FID is within 5 % of the best step count's. Returns the full quality table."""
    lab_local = np.repeat(np.arange(len(classes)), n_per_class)
    lab_global = np.array(classes)[lab_local]
    table = []
    for w in GUIDANCES:
        xg = generate(eps_fn, sched, lab_local, device, 25, w, null, seed + 1)
        q = quality(evalnet, xg, lab_global, f_val, f_test, device)
        table.append({"model": name, "guidance": w, "steps": 25, **q}); log(f"  {name} w={w} 25 steps: {q}")
    w_best = min((r for r in table), key=lambda r: r["fid_val"])["guidance"]
    by_steps = {}
    for st in STEPS:
        if st == 25:
            r = next(r for r in table if r["guidance"] == w_best)
            xg = generate(eps_fn, sched, lab_local, device, st, w_best, null, seed + 1)
        else:
            xg = generate(eps_fn, sched, lab_local, device, st, w_best, null, seed + 1)
            q = quality(evalnet, xg, lab_global, f_val, f_test, device)
            r = {"model": name, "guidance": w_best, "steps": st, **q}; table.append(r)
            log(f"  {name} w={w_best} {st} steps: {q}")
        by_steps[st] = (r, xg)
    best_fid = min(v[0]["fid_val"] for v in by_steps.values())
    st_best = min(st for st, v in by_steps.items() if v[0]["fid_val"] <= 1.05 * best_fid)
    for st, (_, xg) in by_steps.items():
        idx = np.concatenate([np.arange(c * n_per_class, c * n_per_class + 16) for c in range(len(classes))])
        save_grid(xg[idx], os.path.join(OUT, f"seed{seed}", f"samples_{name}_w{w_best:g}_steps{st}.png"), nrow=2 * len(classes))
    return table, w_best, st_best, by_steps[st_best][1], lab_local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", type=int, default=0, help="task index (0 = digits 0/1)")
    ap.add_argument("--steps", type=int, default=4000, help="denoiser training iterations")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--match-steps", type=int, default=3000)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    sd = os.path.join(OUT, f"seed{a.seed}")
    os.makedirs(sd, exist_ok=True)
    log = log_to(os.path.join(sd, "log.txt"))
    dev = get_device(a.device)
    log(f"device {dev} ({device_name(dev)}), torch {torch.__version__}")
    res = {"seed": a.seed, "device": str(dev), "device_name": device_name(dev), "task": a.task, "timings_s": {}}
    seed_all(a.seed)
    data = split_mnist(a.seed)
    task = data.tasks[a.task]
    classes = task.classes
    res["split_sizes"] = {"train": len(task.x_train), "val": len(task.x_val), "test": len(task.x_test),
                          "evalnet_train_all": len(data.x_train_all), "evalnet_val_all": len(data.x_val_all)}
    log(f"task {a.task} classes {classes}: {res['split_sizes']}")

    # --- frozen evaluation classifier (all classes, real data, chosen on validation) ---------------
    ev_path = os.path.join(ROOT, "results", "diffusion", "evalnet", f"split_mnist_ds{a.seed}.pt")
    evalnet = EvalNet().to(dev)
    if os.path.exists(ev_path):
        ck = torch.load(ev_path, map_location=dev); evalnet.load_state_dict(ck["model"]); res["evalnet"] = ck["meta"]
        log(f"evaluation classifier loaded: {ck['meta']}")
    else:
        seed_all(1000 + a.seed); t0 = time.time()
        evalnet, vacc = train_classifier(evalnet, data.x_train_all, data.y_train_all, data.x_val_all, data.y_val_all,
                                         dev, epochs=5, seed=a.seed, log=log)
        meta = {"val_acc": vacc, "test_acc_all_classes": accuracy(evalnet, np.concatenate([t.x_test for t in data.tasks]),
                                                                  np.concatenate([t.y_test for t in data.tasks]), dev),
                "train_s": round(time.time() - t0, 1), "n_params": sum(p.numel() for p in evalnet.parameters())}
        save_ckpt(ev_path, model=evalnet, meta=meta); res["evalnet"] = meta
        log(f"evaluation classifier: {meta}")
    evalnet.eval()
    for p in evalnet.parameters():
        p.requires_grad_(False)
    f_val, f_test = features(evalnet, task.x_val, dev), features(evalnet, task.x_test, dev)
    res["real_reference"] = {"eval_acc_val_real": accuracy(evalnet, task.x_val, task.y_val, dev),
                             "fid_val_vs_train_real": frechet_distance(features(evalnet, task.x_train[:2000], dev), f_val)}
    log(f"real-data reference: {res['real_reference']}")

    y_local = np.searchsorted(np.array(classes), task.y_train)
    sched = Schedule(device=dev)
    rows = []

    # --- (a) single-task class-conditional diffusion model --------------------------------------
    single = ClassDenoiser(len(classes)).to(dev)
    p_a = os.path.join(sd, "ckpt_single_task.pt")
    if os.path.exists(p_a):
        ck = torch.load(p_a, map_location=dev); single.load_state_dict(ck["model"]); st_a = ck["stats"]
        log("single-task model loaded from checkpoint")
    else:
        seed_all(a.seed + 10)
        log(f"(a) training single-task denoiser: {sum(p.numel() for p in single.parameters())} params")
        st_a = train_class_denoiser(single, task.x_train, y_local, dev, steps=a.steps, lr=a.lr, seed=a.seed, log=log)
        save_ckpt(p_a, model=single, stats=st_a)
    res["timings_s"]["train_single_task"] = st_a["train_s"]
    res["timings_s"]["sampling_100_single"] = timed_sampling(single, sched, dev, single.n_classes)
    tab_a, w_a, s_a, xg_a, lab = choose_and_measure("single", single, single.n_classes, classes, sched, evalnet,
                                                    f_val, f_test, dev, a.seed, log)
    rows += tab_a
    qa = next(r for r in tab_a if r["guidance"] == w_a and r["steps"] == s_a)
    res["a"] = {"guidance": w_a, "steps": s_a, **{k: qa[k] for k in ("eval_acc", "fid_val", "fid_test")},
                "pass": qa["eval_acc"] >= 0.90, "train": st_a, "n_params": sum(p.numel() for p in single.parameters())}
    log(f"(a) {res['a']}")

    # --- (b) hypernetwork-conditioned denoiser on the same task ---------------------------------
    hden = HnetDenoiser(n_tasks=len(data.tasks), classes_per_task=len(classes)).to(dev)
    p_b = os.path.join(sd, "ckpt_hnet_task0.pt")
    if os.path.exists(p_b):
        ck = torch.load(p_b, map_location=dev); hden.load_state_dict(ck["model"]); st_b = ck["stats"]
        log("hnet denoiser loaded from checkpoint")
    else:
        seed_all(a.seed + 10)
        log(f"(b) training hnet-conditioned denoiser: backbone {sum(p.numel() for p in hden.unet.parameters())}, "
            f"hnet {sum(p.numel() for p in hden.hnet.parameters())} params")
        st_b = train_hnet_denoiser(hden, a.task, task.x_train, y_local, dev, steps=a.steps, lr=a.lr, seed=a.seed, log=log)
        save_ckpt(p_b, model=hden, stats=st_b)
    eps_b = lambda x, t, y: hden.eps(x, t, y, a.task)
    res["timings_s"]["train_hnet_task"] = st_b["train_s"]
    res["timings_s"]["sampling_100_hnet"] = timed_sampling(eps_b, sched, dev, hden.null_label)
    tab_b, w_b, s_b, xg_b, _ = choose_and_measure("hnet", eps_b, hden.null_label, classes, sched, evalnet,
                                                  f_val, f_test, dev, a.seed, log)
    rows += tab_b
    qb = next(r for r in tab_b if r["guidance"] == w_b and r["steps"] == s_b)
    # same setting as (a) as well, for an exactly matched comparison
    qb_same = next((r for r in tab_b if r["guidance"] == w_a and r["steps"] == s_a), None)
    res["b"] = {"guidance": w_b, "steps": s_b, **{k: qb[k] for k in ("eval_acc", "fid_val", "fid_test")},
                "diff_vs_a_points": 100 * (qb["eval_acc"] - qa["eval_acc"]),
                "pass": qb["eval_acc"] >= qa["eval_acc"] - 0.05, "train": {k: v for k, v in st_b.items() if k != "reg_curve"},
                "eval_acc_at_a_setting": qb_same["eval_acc"] if qb_same else None}
    log(f"(b) {res['b']}")

    # --- (c) match classifier: (real input, generated candidate) -> same class? ------------------
    # candidates from B's generator (the generator B2 will use); disjoint pools for training and evaluation
    n_pool = 2000
    lab_pool = np.repeat(np.arange(len(classes)), n_pool)
    t0 = time.time()
    pool_tr = generate(eps_b, sched, lab_pool, dev, s_b, w_b, hden.null_label, a.seed + 100)
    pool_ev = generate(eps_b, sched, np.repeat(np.arange(len(classes)), 500), dev, s_b, w_b, hden.null_label, a.seed + 200)
    res["timings_s"]["generate_candidate_pools"] = round(time.time() - t0, 1)
    lab_ev = np.repeat(np.arange(len(classes)), 500)
    match = MatchNet().to(dev)
    p_c = os.path.join(sd, "ckpt_match_task0.pt")
    rng = np.random.default_rng([a.seed, 77])

    def pairs(x_in, y_in_local, pool, pool_lab, n, rng):
        i = rng.integers(0, len(x_in), n)
        same = rng.random(n) < 0.5
        cand_lab = np.where(same, y_in_local[i], (y_in_local[i] + rng.integers(1, len(classes), n)) % len(classes))
        j = np.array([rng.choice(np.flatnonzero(pool_lab == c)) for c in cand_lab])
        return x_in[i], pool[j], same.astype(np.float32)

    if os.path.exists(p_c):
        ck = torch.load(p_c, map_location=dev); match.load_state_dict(ck["model"]); st_c = ck["stats"]
    else:
        seed_all(a.seed + 20)
        opt = torch.optim.Adam(match.parameters(), lr=1e-3)
        sync(dev); t0 = time.time()
        for it in range(a.match_steps):
            xa, xb, yl = pairs(task.x_train, y_local, pool_tr, lab_pool, 128, rng)
            loss = F.binary_cross_entropy_with_logits(match(torch.from_numpy(xa).to(dev), torch.from_numpy(xb).to(dev)),
                                                      torch.from_numpy(yl).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            if (it + 1) % 500 == 0:
                log(f"  match step {it + 1}: loss {loss.item():.4f}")
        sync(dev); st_c = {"train_s": time.time() - t0, "steps": a.match_steps, "batch": 128}
        save_ckpt(p_c, model=match, stats=st_c)
    match.eval()

    @torch.no_grad()
    def pair_acc(x_in, y_in, n=4000, seed=5):
        r = np.random.default_rng([a.seed, seed])
        xa, xb, yl = pairs(x_in, np.searchsorted(np.array(classes), y_in), pool_ev, lab_ev, n, r)
        pr = []
        for s in range(0, n, 1000):
            pr.append(torch.sigmoid(match(torch.from_numpy(xa[s:s + 1000]).to(dev), torch.from_numpy(xb[s:s + 1000]).to(dev))).cpu())
        return float(((torch.cat(pr).numpy() > 0.5) == (yl > 0.5)).mean())

    res["timings_s"]["train_match"] = st_c["train_s"]
    res["c"] = {"pair_acc_val": pair_acc(task.x_val, task.y_val), "pair_acc_test": pair_acc(task.x_test, task.y_test),
                "n_params": sum(p.numel() for p in match.parameters()), "train": st_c,
                "candidates": f"hnet generator, w={w_b:g}, {s_b} DDIM steps; train pool {n_pool}/class, eval pool 500/class (disjoint seeds)"}
    res["c"]["pass"] = res["c"]["pair_acc_val"] >= 0.95
    log(f"(c) {res['c']}")

    # --- exploratory: within-task classification on validation (generate-and-compare, diffusion classifier)
    with torch.no_grad():
        xv = task.x_val[:500]; yv_local = np.searchsorted(np.array(classes), task.y_val[:500])
        expl = {}
        for N in (1, 4, 16):
            scores = np.zeros((len(xv), len(classes)))
            for c in range(len(classes)):
                cand_idx = np.flatnonzero(lab_ev == c)[:N]
                for j in cand_idx:
                    xb = torch.from_numpy(np.repeat(pool_ev[j:j + 1], len(xv), 0)).to(dev)
                    scores[:, c] = np.maximum(scores[:, c], torch.sigmoid(match(torch.from_numpy(xv).to(dev), xb)).cpu().numpy())
            expl[f"match_max_N{N}"] = float((scores.argmax(1) == yv_local).mean())
        g = torch.Generator().manual_seed(a.seed + 300)
        errs = []
        x0 = to_model(torch.from_numpy(xv).to(dev))
        state = g.get_state()
        for c in range(len(classes)):
            g.set_state(state)                      # same (t, noise) draws for every candidate class
            y = torch.full((len(xv),), c, dtype=torch.long, device=dev)
            errs.append(denoising_error(eps_b, sched, x0, y, n_t=32, generator=g).cpu().numpy())
        expl["diffusion_classifier_nt32"] = float((np.stack(errs, 1).argmin(1) == yv_local).mean())
        res["exploratory_within_task_val"] = expl
        log(f"exploratory within-task val accuracy: {expl}")

    # --- grids, files -----------------------------------------------------------------------------
    save_grid(task.x_val[:32], os.path.join(sd, "real_val_task0.png"), nrow=2)
    with open(os.path.join(sd, "sanity.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    pd.DataFrame(rows).assign(seed=a.seed).to_csv(os.path.join(sd, "quality_table.csv"), index=False)
    csv = os.path.join(OUT, "sanity_checks.csv")
    new = pd.DataFrame([
        {"seed": a.seed, "check": "a_single_task_eval_acc", "value": res["a"]["eval_acc"], "threshold": ">= 0.90", "pass": res["a"]["pass"]},
        {"seed": a.seed, "check": "b_hnet_minus_single_points", "value": res["b"]["diff_vs_a_points"], "threshold": ">= -5", "pass": res["b"]["pass"]},
        {"seed": a.seed, "check": "c_match_pair_acc_val", "value": res["c"]["pair_acc_val"], "threshold": ">= 0.95", "pass": res["c"]["pass"]},
    ])
    if os.path.exists(csv):
        old = pd.read_csv(csv); new = pd.concat([old[old["seed"] != a.seed], new])
    new.sort_values(["seed", "check"]).to_csv(csv, index=False)
    log("done")


if __name__ == "__main__":
    main()
