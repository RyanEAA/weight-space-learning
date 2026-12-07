#!/usr/bin/env python
"""Continual training of one generator (A-diff, A-VAE, A-per-task, B-reg, B-embed-only, design (i))
on one dataset and seed, task after task, with a checkpoint after every task (runs resume from the
last finished task) and the B1 quality table after every task: for every task j <= t, the frozen
evaluation classifier's accuracy on 500 generated samples per class and the FID-style distance to
task j's validation images (selection) and test images (reporting only).

Layout: results/diffusion/runs/{dataset}/seed{s}/{method}{tag}/
    gen_task{t}.pt      generator after task t (+ training stats)       (gitignored)
    quality.csv         rows (after_task, task, eval_acc, fid_val, fid_test, ...)
    stats.json          per-task training stats, timings
    grid_task0_after{t}.png, grid_task{t}_after{t}.png

    .venv/bin/python -m cl_diffusion.run_gen --dataset split_mnist --seed 0 --method b_reg [--n-tasks 2]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .classifiers import EvalNet, accuracy, features, train_classifier
from .data import ROOT, mnist1d, split_mnist
from .device import device_name, get_device, seed_all, sync
from .gen import from_unit, make_generator, quality, save_grid, to_unit
from .train import save_ckpt

RUNS = os.path.join(ROOT, "results", "diffusion", "runs")
Q_PER_CLASS = 500
SAMPLE_STEPS, SAMPLE_W = 25, 0.0          # chosen on validation in Stage 1 (FID): 25 DDIM steps, no guidance

DEFAULTS = {
    "split_mnist": {"steps": 4000, "lr": 3e-4, "bs": 128, "ratio": 1.0, "beta": 0.01, "te_dim": 32, "vae_steps": 4000},
    "mnist1d": {"steps": 4000, "lr": 3e-4, "bs": 128, "ratio": 1.0, "beta": 0.01, "te_dim": 32, "vae_steps": 4000},
}


def load_data(dataset, seed):
    return split_mnist(seed) if dataset == "split_mnist" else mnist1d(seed)


def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); f.write(line + "\n"); f.flush()
    return log


def get_evalnet(dataset, data, seed, dev, log=print):
    """Frozen evaluation classifier per (dataset, data seed): real training data of all classes,
    epoch chosen on validation; never used to train anything else."""
    path = os.path.join(ROOT, "results", "diffusion", "evalnet", f"{dataset}_ds{seed}.pt")
    dims = 2 if dataset == "split_mnist" else 1
    net = EvalNet(dims=dims, side=data.shape[-1]).to(dev)
    if os.path.exists(path):
        ck = torch.load(path, map_location=dev); net.load_state_dict(ck["model"])
    else:
        seed_all(1000 + seed); t0 = time.time()
        net, vacc = train_classifier(net, data.x_train_all, data.y_train_all, data.x_val_all, data.y_val_all, dev,
                                     epochs=5 if dims == 2 else 40, seed=seed, log=log)
        xt = np.concatenate([t.x_test for t in data.tasks]); yt = np.concatenate([t.y_test for t in data.tasks])
        meta = {"val_acc": vacc, "test_acc_all_classes": accuracy(net, xt, yt, dev), "train_s": round(time.time() - t0, 1),
                "n_params": sum(p.numel() for p in net.parameters())}
        save_ckpt(path, model=net, meta=meta); log(f"evaluation classifier {dataset} seed {seed}: {meta}")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def run_dir(dataset, seed, method, tag=""):
    return os.path.join(RUNS, dataset, f"seed{seed}", method + tag)


def load_gen(dataset, seed, folder, t, dev):
    """Generator of a finished run (folder = method + tag) as it was after task t; method and
    config are read from the run's stats.json."""
    data = load_data(dataset, seed)
    d = os.path.join(RUNS, dataset, f"seed{seed}", folder)
    st = json.load(open(os.path.join(d, "stats.json")))
    g = make_generator(st["method"], len(data.tasks), len(data.tasks[0].classes), data.shape, dev, seed, st["cfg"])
    ck = torch.load(os.path.join(d, f"gen_task{t}.pt"), map_location=dev, weights_only=False)
    g.load_state_dict(ck["gen"])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="split_mnist")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", required=True)
    ap.add_argument("--n-tasks", type=int, default=None, help="stop after this many tasks (pilot)")
    ap.add_argument("--tag", default="", help="suffix of the run folder (sweeps)")
    ap.add_argument("--cfg", default="{}", help="JSON overrides of DEFAULTS (ratio, beta, te_dim, steps, lr)")
    ap.add_argument("--init0-from", default=None,
                    help="run folder name (method+tag, same dataset/seed) whose task-0 checkpoint is reused, when "
                         "task 0 is trained identically (B-embed-only, sweeps that only change later tasks)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.method == "b_embed_only" and a.init0_from is None:
        a.init0_from = "b_reg" + a.tag
    dev = get_device(a.device)
    cfg = {**DEFAULTS[a.dataset], **json.loads(a.cfg)}
    out = run_dir(a.dataset, a.seed, a.method, a.tag)
    os.makedirs(out, exist_ok=True)
    log = log_to(os.path.join(out, "log.txt"))
    data = load_data(a.dataset, a.seed)
    T = len(data.tasks); cpt = len(data.tasks[0].classes)
    n_run = a.n_tasks or T
    log(f"{a.method}{a.tag} {a.dataset} seed {a.seed} tasks 0..{n_run - 1} on {dev} ({device_name(dev)}); cfg {cfg}")
    evalnet = get_evalnet(a.dataset, data, a.seed, dev, log)
    fref = [{"val": features(evalnet, tk.x_val, dev), "test": features(evalnet, tk.x_test, dev)} for tk in data.tasks]

    seed_all(a.seed * 100 + 5)                       # deterministic construction (initial weights, task embeddings)
    gen = make_generator(a.method, T, cpt, data.shape, dev, a.seed, cfg)
    stats_path = os.path.join(out, "stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {"method": a.method, "tag": a.tag, "seed": a.seed,
                                                                             "dataset": a.dataset, "cfg": cfg, "tasks": {}}
    qpath = os.path.join(out, "quality.csv")
    qrows = pd.read_csv(qpath).to_dict("records") if os.path.exists(qpath) else []
    for t in range(n_run):
        ck = os.path.join(out, f"gen_task{t}.pt")
        tk = data.tasks[t]
        if os.path.exists(ck):
            gen.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["gen"])
            log(f"task {t}: loaded checkpoint")
            continue
        if a.init0_from and t == 0:
            # task 0 is trained identically in the source run (same seed, code path, task-0 settings): reuse it
            src = os.path.join(RUNS, a.dataset, f"seed{a.seed}", a.init0_from, "gen_task0.pt")
            assert os.path.exists(src), f"run {a.init0_from} task 0 first ({src})"
            sd = torch.load(src, map_location=dev, weights_only=False)
            gen.load_state_dict(sd["gen"]); st = {**sd["stats"], "copied_from": a.init0_from + " task 0"}
            log(f"task 0: copied from {a.init0_from} (identical training)")
        else:
            y_local = np.searchsorted(np.array(tk.classes), tk.y_train)
            log(f"task {t} classes {tk.classes}: {len(tk.x_train)} training examples")
            st = gen.train_task(t, to_unit(tk.x_train, a.dataset), y_local, log=log)
        # B1 quality of every task so far
        sync(dev); t0 = time.time()
        for j in range(t + 1):
            yl = np.repeat(np.arange(cpt), Q_PER_CLASS)
            xg = gen.sample(j, yl, SAMPLE_STEPS, SAMPLE_W, seed=a.seed * 10000 + 100 * t + j)
            q = quality(evalnet, from_unit(xg, a.dataset), np.array(data.tasks[j].classes)[yl], fref[j], dev)
            qrows = [r for r in qrows if not (r["after_task"] == t and r["task"] == j)]
            qrows.append({"dataset": a.dataset, "seed": a.seed, "method": a.method + a.tag, "after_task": t, "task": j, **q})
            log(f"  quality after task {t}, task {j}: " + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))
            if j in (0, t):
                idx = np.concatenate([np.arange(c * Q_PER_CLASS, c * Q_PER_CLASS + 16) for c in range(cpt)])
                save_grid(xg[idx] if a.dataset == "split_mnist" else from_unit(xg[idx], a.dataset),
                          os.path.join(out, f"grid_task{j}_after{t}.png"), nrow=cpt, dataset=a.dataset)
        sync(dev); st["quality_eval_s"] = time.time() - t0
        st = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in st.items()}
        stats["tasks"][str(t)] = st
        save_ckpt(ck, gen=gen.state_dict(), stats=st)
        pd.DataFrame(qrows).to_csv(qpath, index=False)
        json.dump(stats, open(stats_path, "w"), indent=1, default=float)
        log(f"task {t} done: train {st.get('train_s', 0) / 60:.1f} min, quality eval {st['quality_eval_s']:.0f}s")
    log("finished")


if __name__ == "__main__":
    main()
