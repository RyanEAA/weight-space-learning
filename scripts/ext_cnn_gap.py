#!/usr/bin/env python
"""Why does the extension's MNIST-1D CNN reach 0.927 joint test accuracy when the 3k reference CNN
reaches 0.835 on the same split? (Stage 1 follow-up, 2026-12-04; an explanation, not a selection step.)

Both rows use the identical architecture (cnn1d, channels 16/16/16, kernels 5/5/3, stride 2, 2,986
weights), the same initialisation (model seed = data seed + 10), Adam, batch 64 and no augmentation.
They differ only in learning rate and epochs (reference: lr 0.002, 60 epochs, the main experiment's
settings; extension: lr 0.01, 100 epochs, chosen on validation). This script crosses the two factors
and also runs both on the old split (no validation hold-out, the split of the main results), seeds 0-4.

    .venv/bin/python scripts/ext_cnn_gap.py
Writes results/ext_arch_datasets/stage1/cnn_gap_per_seed.csv and cnn_gap.md.
"""
from __future__ import annotations

import itertools
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

OUT = "results/ext_arch_datasets/stage1"
SPEC = {"channels": [16, 16, 16], "kernels": [5, 5, 3]}
SEEDS = [0, 1, 2, 3, 4]


def job(args):
    import torch
    torch.set_num_threads(1)
    from ext_arch_search import joint_task
    from wsl.baselines import gradient
    from wsl.data import make_scenario
    from wsl.model import accuracy, init_params
    split, lr, epochs, seed = args
    sc = make_scenario("mnist1d", "class", seed, n_tasks=2, classes_per_task=5, val=(split == "new (val held out)"))
    jt = joint_task(sc) if split != "old (no val)" else None
    if jt is None:
        from wsl.data import Task
        a, b = sc.tasks
        cat = lambda u, v: np.concatenate([u, v])
        jt = Task(0, "all", a.classes + b.classes, cat(a.x_train, b.x_train), cat(a.y_train, b.y_train),
                  cat(a.x_test, b.x_test), cat(a.y_test, b.y_test), list(range(10)))
    p0 = init_params(sc.n_inputs, 16, 10, seed + 10, "cnn1d", spec=SPEC)
    p = gradient.finetune(p0, jt, sc, gradient.GradConfig(epochs=epochs, lr=lr, batch_size=64), seed + 10)
    return {"split": split, "lr": lr, "epochs": epochs, "seed": seed, "n_train": len(jt.y_train),
            "n_test": len(jt.y_test), "joint_test": accuracy(p, jt.x_test, jt.y_test)}


def main():
    import pandas as pd
    from wsl.metrics import mean_ci
    jobs = list(itertools.product(["new (val held out)", "old (no val)"], [0.002, 0.01], [60, 100], SEEDS))
    with Pool(9) as pool:
        rows = pool.map(job, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cnn_gap_per_seed.csv"), index=False)
    md = ["# MNIST-1D CNN: 0.927 (extension) vs. 0.835 (3k reference) on the new split", "",
          "Same architecture (cnn1d 16/16/16, kernels 5/5/3, stride 2, 2,986 weights), same init, Adam, batch 64, "
          "no augmentation; joint training on all 10 classes; test accuracy, seeds 0-4, mean ± 95 % CI. "
          "Diagnostic only (the extension's settings were chosen on validation before this was run).", "",
          "| split | train examples | lr | epochs | joint test |", "|---|---|---|---|---|"]
    for (split, lr, ep), g in df.groupby(["split", "lr", "epochs"], sort=False):
        m, h = mean_ci(g["joint_test"])
        md.append(f"| {split} | {int(g['n_train'].iloc[0])} | {lr:g} | {ep} | {m:.3f} ± {h:.3f} |")
    open(os.path.join(OUT, "cnn_gap.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
