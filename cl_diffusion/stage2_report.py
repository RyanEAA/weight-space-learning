#!/usr/bin/env python
"""Stage 2 (two-task pilot, seed 0, Split MNIST tasks 0/1 then 2/3) report: quality of task 1
before / after task 2, the validation choices for Stage 3 (A-diff replay ratio, B beta x task-
embedding size, design (i) vs (ii)), the regulariser curves and the sample-grid figure.

    .venv/bin/python -m cl_diffusion.stage2_report
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .run_gen import RUNS

OUT = os.path.join(ROOT, "results", "diffusion", "stage2")
D = os.path.join(RUNS, "split_mnist", "seed0")
A_RUNS = ["a_diff", "a_diff_r2"]
# design (ii) FiLM only (Stage 0 default), its pre-declared fallback (generated LoRA adapters), design (i)
B_RUNS = ["b_reg", "b_reg_lora", "b_reg_lora_lr1e-3", "b_reg_lora_lr1e-3_beta0.003", "b_reg_lora_lr1e-3_beta0.001",
          "b_reg_lora_lr1e-3_beta0", "b_reg_lora_lr3e-3", "b_reg_design_i"]
EMBED_RUNS = ["b_embed_only_lora", "b_embed_only_lora_lr3e-3"]
MAIN = ["a_diff_r2", "b_reg", "b_reg_lora_lr3e-3", "b_embed_only_lora_lr3e-3"]


def q(run):
    p = os.path.join(D, run, "quality.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def stats(run):
    p = os.path.join(D, run, "stats.json")
    return json.load(open(p)) if os.path.exists(p) else None


def row(run):
    df = q(run)
    if df is None:
        return None
    g = lambda at, t, k: (df[(df.after_task == at) & (df.task == t)][k].iloc[0] if len(df[(df.after_task == at) & (df.task == t)]) else np.nan)
    st = stats(run)
    tr = {t: v.get("train_s", np.nan) / 60 for t, v in st["tasks"].items()} if st else {}
    return {"run": run, "cfg": json.dumps({k: v for k, v in (st or {}).get("cfg", {}).items() if k in ("ratio", "beta", "design", "lr_later")}),
            "t1_acc_before": g(0, 0, "eval_acc"), "t1_acc_after": g(1, 0, "eval_acc"),
            "t1_fid_val_before": g(0, 0, "fid_val"), "t1_fid_val_after": g(1, 0, "fid_val"),
            "t1_fid_test_before": g(0, 0, "fid_test"), "t1_fid_test_after": g(1, 0, "fid_test"),
            "t2_acc": g(1, 1, "eval_acc"), "t2_fid_val": g(1, 1, "fid_val"), "t2_fid_test": g(1, 1, "fid_test"),
            "sel_fid_val_mean": np.nanmean([g(1, 0, "fid_val"), g(1, 1, "fid_val")]),
            "train_min_t0": tr.get("0", np.nan), "train_min_t1": tr.get("1", np.nan)}


def grids_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [r for r in MAIN if os.path.exists(os.path.join(D, r, "grid_task0_after1.png"))]
    fig, axes = plt.subplots(len(runs), 3, figsize=(15, 2.2 * len(runs)), squeeze=False)
    for i, r in enumerate(runs):
        for k, (f, ttl) in enumerate((("grid_task0_after0.png", "task 1 (0/1) after task 1"),
                                      ("grid_task0_after1.png", "task 1 (0/1) after task 2"),
                                      ("grid_task1_after1.png", "task 2 (2/3) after task 2"))):
            ax = axes[i, k]; ax.axis("off")
            p = os.path.join(D, r, f)
            if os.path.exists(p):
                ax.imshow(plt.imread(p), cmap="gray")
            ax.set_title(f"{r}: {ttl}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def reg_figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for r in B_RUNS:
        p = os.path.join(D, r, "gen_task1.pt")
        if not os.path.exists(p):
            continue
        curve = torch.load(p, map_location="cpu", weights_only=False)["gen"]["reg_curves"].get(1, [])
        if len(curve):
            ax.plot(np.arange(len(curve)) * 10, curve, label=r, lw=1)
    ax.set_yscale("log"); ax.set_xlabel("training step on task 2"); ax.set_ylabel("output regulariser (unscaled by beta)")
    ax.set_title("HNET output regulariser during task 2 (Split MNIST seed 0)", fontsize=10)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [r for r in (row(x) for x in A_RUNS + B_RUNS + EMBED_RUNS) if r]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "stage2_quality.csv"), index=False)
    grids_figure(os.path.join(OUT, "fig_task1_grids_before_after.png"))
    reg_figure(os.path.join(OUT, "fig_regulariser_task2.png"))
    sel = {}
    a = df[df.run.isin(A_RUNS)].dropna(subset=["sel_fid_val_mean"])
    if len(a):
        sel["a_diff"] = a.loc[a.sel_fid_val_mean.idxmin(), "run"]
    b = df[df.run.isin(B_RUNS) & (df.t1_acc_after > 0.5)].dropna(subset=["sel_fid_val_mean"])
    if len(b):
        sel["b"] = b.loc[b.sel_fid_val_mean.idxmin(), "run"]
    json.dump(sel, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
    fmt = lambda v: "" if pd.isna(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
    cols = ["run", "cfg", "t1_acc_before", "t1_acc_after", "t1_fid_val_before", "t1_fid_val_after", "t1_fid_test_before",
            "t1_fid_test_after", "t2_acc", "t2_fid_val", "t2_fid_test", "sel_fid_val_mean", "train_min_t0", "train_min_t1"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples():
        md.append("| " + " | ".join(str(getattr(r, c)) if c in ("run", "cfg") else fmt(getattr(r, c)) for c in cols) + " |")
    open(os.path.join(OUT, "stage2_table.md"), "w").write("\n".join(md) + "\n\nselection (validation): " + json.dumps(sel) + "\n")
    print("\n".join(md)); print(sel)


if __name__ == "__main__":
    main()
