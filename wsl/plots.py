"""Figures from results/<sweep>/runs.csv.

    python -m wsl.plots results/baselines_split_mnist/runs.csv figures/baselines

Produces
  heatmaps_<scenario>.png      accuracy-matrix heatmaps per method (mean over seeds)
  bars_<scenario>.png          ACC and BWT per method with 95% t-intervals
  budget_<scenario>.png        accuracy vs forward-pass budget: LLM C2 vs ES / random search
Colour follows the dataviz guidance: one sequential hue for magnitudes, a fixed
categorical order for method families, text in neutral ink, thin marks.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .metrics import mean_ci

# categorical slots (validated default palette): blue, orange, aqua, yellow, magenta, green
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
FAMILY_COLOR = {"gradient": CAT[0], "ws": CAT[2], "search": CAT[3], "llm": CAT[1], "oracle": CAT[4]}
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, INK2, GRID = "#1a1a19", "#5f5e58", "#e6e5df"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150})


def method_label(row: pd.Series) -> str:
    m = row["method"]
    if m == "llm":
        lab = f"LLM {row['llm.condition']}"
        if row["llm.condition"] == "C2":
            lab += f" K={int(row['forward_budget'])}"
        return lab
    if m in ("random_search", "es_1p1", "cma_es"):
        return f"{m} K={int(row['forward_budget'])}"
    if m == "random_edit":
        return "random edit (ctrl)"
    return {"interp_oracle": "interp (oracle)"}.get(m, m)


def _family(row: pd.Series) -> str:
    if row["method"] == "interp_oracle":
        return "oracle"
    return row["family"]


def _scenario_key(df: pd.DataFrame) -> pd.Series:
    return df["dataset"] + "/" + df["il_type"]


def heatmaps(df: pd.DataFrame, out: str, scenario: str):
    T = int(df["n_tasks"].iloc[0])
    labels = sorted(df["label"].unique(), key=lambda l: -df[df.label == l]["ACC"].mean())
    n = len(labels)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols + 1, 2.3 * rows + 0.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, lab in enumerate(labels):
        sub = df[df.label == lab]
        R = np.array([[sub[f"R_{i}_{j}"].mean() for j in range(T)] for i in range(T)])
        ax = axes[k // cols, k % cols]
        ax.axis("on"); ax.grid(False)
        ax.imshow(R, cmap=SEQ, vmin=0, vmax=1)
        for i in range(T):
            for j in range(T):
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if R[i, j] > 0.6 else INK)
        ax.set_title(f"{lab}\nACC {sub['ACC'].mean():.2f} (n={len(sub)})", fontsize=8, color=INK)
        ax.set_xticks(range(T)); ax.set_yticks(range(T))
        ax.set_xlabel("evaluated on task"); ax.set_ylabel("after task")
        ax.tick_params(length=0)
    fig.suptitle(f"Accuracy matrices R[i, j], {scenario} (mean over seeds)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def bars(df: pd.DataFrame, out: str, scenario: str):
    labels = sorted(df["label"].unique(), key=lambda l: -df[df.label == l]["ACC"].mean())
    fig, axes = plt.subplots(1, 2, figsize=(max(6, 0.55 * len(labels) + 2), 3.4))
    for ax, metric in zip(axes, ("ACC", "BWT")):
        means, his, colors = [], [], []
        for lab in labels:
            sub = df[df.label == lab]
            m, h = mean_ci(sub[metric].values)
            means.append(m); his.append(0 if h != h else h)
            colors.append(FAMILY_COLOR[_family(sub.iloc[0])])
        x = np.arange(len(labels))
        ax.bar(x, means, yerr=his, color=colors, width=0.62, capsize=2, error_kw={"elinewidth": 0.8, "ecolor": INK2})
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
        ax.set_ylabel(metric)
        ax.axhline(0, color=INK2, linewidth=0.6)
        if metric == "ACC":
            ax.set_ylim(0, 1)
        for xi, m, h in zip(x, means, his):
            ax.text(xi, m + h + 0.01 if m >= 0 else m - h - 0.01, f"{m:.2f}", ha="center",
                    va="bottom" if m >= 0 else "top", fontsize=6.5, color=INK)
    present = [f for f in FAMILY_COLOR if f in set(df.apply(_family, axis=1))]
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in present]
    axes[0].legend(handles, present, fontsize=7, loc="upper right")
    fig.suptitle(f"{scenario}: average accuracy and backward transfer after the last task (mean, 95% CI)",
                 color=INK, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def budget_curves(df: pd.DataFrame, out: str, scenario: str):
    sub = df[df["method"].isin(["llm", "random_search", "es_1p1", "cma_es", "average", "interp_probe"])]
    sub = sub[(sub["method"] != "llm") | (sub["llm.condition"] == "C2")]
    if sub.empty or sub["forward_budget"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    series = [("llm", "LLM C2", CAT[1], "o"), ("cma_es", "CMA-ES", CAT[3], "s"), ("es_1p1", "(1+1)-ES", CAT[2], "^"),
              ("random_search", "random search", CAT[0], "v")]
    for m, name, color, marker in series:
        s = sub[sub["method"] == m]
        if s.empty:
            continue
        Ks = sorted(s["forward_budget"].unique())
        mu, hi = zip(*[mean_ci(s[s.forward_budget == K]["ACC"].values) for K in Ks])
        hi = [0 if h != h else h for h in hi]
        ax.errorbar(Ks, mu, yerr=hi, label=name, color=color, marker=marker, markersize=5, linewidth=1.6, capsize=2)
    for m, name, ls in (("average", "weight average", ":"), ("interp_probe", "best interp. (probe)", "--")):
        s = sub[sub["method"] == m]
        if not s.empty:
            ax.axhline(s["ACC"].mean(), color=INK2, linestyle=ls, linewidth=1, label=name)
    ax.set_xlabel("forward-pass budget K"); ax.set_ylabel("ACC after last task"); ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title(f"{scenario}: accuracy vs forward-pass budget", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sc, lab), sub in df.groupby([_scenario_key(df), "label"]):
        r = {"scenario": sc, "method": lab, "n": len(sub)}
        for metric in ("ACC", "BWT", "FWT", "FM"):
            m, h = mean_ci(sub[metric].values)
            r[metric] = f"{m:.3f} ± {h:.3f}" if h == h else f"{m:.3f}"
        for extra in ("sum_cost_usd", "sum_forward_passes", "mean_frac_changed", "sum_tool_calls"):
            if extra in sub and sub[extra].notna().any():
                r[extra] = round(float(sub[extra].mean()), 4)
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["scenario", "ACC"], ascending=[True, False])


def make_all(csv_paths: List[str], out_dir: str):
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    df = df[df["ACC"].notna()] if "ACC" in df else df
    if "llm.condition" not in df:
        df["llm.condition"] = ""
    df["label"] = df.apply(method_label, axis=1)
    os.makedirs(out_dir, exist_ok=True)
    for sc, sub in df.groupby(_scenario_key(df)):
        tag = sc.replace("/", "_")
        heatmaps(sub, os.path.join(out_dir, f"heatmaps_{tag}.png"), sc)
        bars(sub, os.path.join(out_dir, f"bars_{tag}.png"), sc)
        budget_curves(sub, os.path.join(out_dir, f"budget_{tag}.png"), sc)
    table = summary_table(df)
    table.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(table.to_markdown(index=False))
    print(table.to_string(index=False))
    print(f"\nfigures written to {out_dir}/")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="one or more runs.csv files")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    make_all(a.csv, a.out_dir)


if __name__ == "__main__":
    main()
