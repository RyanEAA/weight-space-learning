#!/usr/bin/env python
"""Validate the compact HNET+ENT re-implementation against the paper's Table 1 on Split MNIST
(28x28, 5 tasks x 2 classes, task-averaged final accuracy; CL1 = task-IL, CL2 = domain-IL,
CL3 = class-IL). Writes report_assets/hnet_validation.csv and prints mean +- SEM next to
HNET+ENT in von Oswald et al. (2020): 99.79 +- 0.01 / 87.01 +- 0.47 / 69.48 +- 0.80 (n = 20).

    .venv/bin/python scripts/validate_hnet_split_mnist.py --seeds 3 --epochs 4 --width 400
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wsl.baselines.hypernet import HnetConfig, train_sequence  # noqa: E402
from wsl.data import make_scenario  # noqa: E402
from wsl.model import init_params  # noqa: E402

PAPER = {"task": (99.79, 0.01), "domain": (87.01, 0.47), "class": (69.48, 0.80)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--hidden", default="100,50")
    ap.add_argument("--scenarios", default="task,domain,class")
    ap.add_argument("--out", default="report_assets/hnet_validation.csv")
    ap.add_argument("--train-per-task", type=int, default=None)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--arch", default="mlp2", help="mlp2 = hypercl's 400-400 classifier")
    ap.add_argument("--emb", type=int, default=96)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    rows = []
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
    for il in a.scenarios.split(","):
        for seed in range(a.seeds):
            if any(r["il_type"] == il and r["seed"] == seed for r in rows):
                continue
            sc = make_scenario("split_mnist", il, seed, n_tasks=5, classes_per_task=2, mnist_side=28,
                               train_per_task=a.train_per_task)
            p0 = init_params(sc.n_inputs, a.width, sc.n_outputs, seed, a.arch)
            cfg = HnetConfig(epochs=a.epochs, beta=a.beta, lr=a.lr, chunk_size=a.chunk, emb_size=a.emb,
                             chunk_emb_size=a.emb, batch_size=a.batch,
                             hidden=[int(h) for h in a.hidden.split(",")], grad_clip=a.grad_clip)
            t0 = time.time()
            out = train_sequence(sc, p0, cfg, seed)
            acc = float(np.mean(out["R"][-1])) * 100
            rows.append({"il_type": il, "seed": seed, "task_avg_acc": acc, "acc_all": out["extra"]["acc_all"] * 100,
                         "hnet_params": out["memory_floats"], "epochs": a.epochs, "beta": a.beta, "arch": a.arch,
                         "width": a.width, "hidden": a.hidden, "chunk": a.chunk, "emb": a.emb, "lr": a.lr,
                         "wall_s": round(time.time() - t0, 1)})
            print(f"{il:7s} seed {seed}: task-avg acc {acc:.2f}  (paper {PAPER[il][0]})  {rows[-1]['wall_s']}s")
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    print("\nscenario   ours (mean +- SEM, n)        paper (HNET+ENT, n=20)")
    for il in ("task", "domain", "class"):
        g = df[df.il_type == il]["task_avg_acc"]
        if len(g):
            sem = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float("nan")
            print(f"{il:8s}   {g.mean():6.2f} +- {sem:5.2f} (n={len(g)})      {PAPER[il][0]:.2f} +- {PAPER[il][1]:.2f}")


if __name__ == "__main__":
    main()
