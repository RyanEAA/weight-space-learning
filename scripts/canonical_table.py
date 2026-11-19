#!/usr/bin/env python
"""Canonical Merge comparison on the Opus seeds (B3/B4 of the 2026-11-18 plan).

Writes report_assets/canonical_merge_table.md (+ .csv), canonical_per_seed.md, and
fig_old_vs_new.png:
  * one table, same seeds for every method (the Opus seeds ds0/ds1/ds2 by default), repeats of an
    LLM condition averaged within a seed first, mean ± 95 % t-interval over seeds; harmonic mean
    and min(old, new) computed per seed, then averaged (post-hoc secondary metrics);
  * per-seed old / new / all table for every method;
  * paired differences per seed: Opus K=25 minus CMA-ES K=25 and minus naive W_B (mean ± CI);
  * scatter of old vs new test accuracy for every method and seed, with the W_A -> W_B
    interpolation path (test accuracies along alpha in [0, 1]) drawn per seed.

    .venv/bin/python scripts/canonical_table.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wsl.metrics import mean_ci  # noqa: E402
from wsl.plots import CAT, INK, INK2  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from make_report_assets import label, load  # noqa: E402

INPUTS = sorted(set(glob.glob("results/mnist1d_cnn_*/runs.csv") + glob.glob("results/pilot_opus/runs.csv")
                    + glob.glob("results/main_llm/runs.csv") + glob.glob("results/sandbox_*/runs.csv")
                    + glob.glob("results/informed_opus/runs.csv")))
EXCLUDE = ("mnist1d_cnn_ewc_lambda", "mnist1d_cnn_hnet_beta", "mnist1d_cnn_freeze")      # appendix / regime sweeps


def harmonic(a, b):
    return 2 * a * b / (a + b + 1e-12)


def per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (label, seed): repeats averaged within the seed."""
    g = df.groupby(["label", "data_seed"], as_index=False).agg(acc_old=("acc_old", "mean"), acc_new=("acc_new", "mean"),
                                                               acc_all=("acc_all", "mean"), n_ep=("acc_all", "size"),
                                                               family=("family", "first"), method=("method", "first"))
    g["harmonic"] = harmonic(g["acc_old"], g["acc_new"])
    g["min_old_new"] = np.minimum(g["acc_old"], g["acc_new"])
    return g


def fmt(v):
    m, h = mean_ci(v)
    if m != m:
        return "--"
    return f"{m:.3f}" if h != h else f"{m:.3f} ± {h:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", default="report_assets")
    a = ap.parse_args()
    df = load([p for p in INPUTS if not any(x in p for x in EXCLUDE)])
    df = df[(df["dataset"] == "mnist1d") & (~df["perm"]) & (df["hidden_shuffle"].fillna(False) != True)
            & (df["data_seed"].isin(a.seeds))]
    ps = per_seed(df)
    complete = ps.groupby("label")["data_seed"].nunique()
    ps = ps[ps["label"].isin(complete[complete == len(a.seeds)].index)]      # only methods with every seed
    rows = []
    for lab, g in ps.groupby("label"):
        rows.append({"method": lab, "episodes": int(g["n_ep"].sum()), "old (0-4)": fmt(g["acc_old"]), "new (5-9)": fmt(g["acc_new"]),
                     "all digits": fmt(g["acc_all"]), "harmonic(old,new) [post-hoc]": fmt(g["harmonic"]),
                     "min(old,new) [post-hoc]": fmt(g["min_old_new"]), "_all": g["acc_all"].mean()})
    t = pd.DataFrame(rows).sort_values("_all", ascending=False).drop(columns="_all")
    t.to_csv(os.path.join(a.out, "canonical_merge_table.csv"), index=False)
    seeds_txt = ", ".join(f"ds{s}" for s in a.seeds)
    md = [f"# Canonical Merge table (seeds {seeds_txt}; every method on the same seeds)", "",
          "Repeats of an LLM condition are averaged within a seed; mean ± 95 % t-interval over seeds (n = "
          f"{len(a.seeds)}); harmonic mean and min(old, new) are computed per seed and then averaged (post-hoc "
          "secondary metrics; all-digit accuracy is the pre-registered headline). Sandbox and informed-prompt "
          "conditions are separate rows and are never pooled with the harness-only LLM rows.", "",
          "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in t.itertuples(index=False)]
    # paired differences
    md += ["", "## Paired differences per seed (all-digit accuracy)", ""]
    def series(lab):
        g = ps[ps["label"] == lab].set_index("data_seed")["acc_all"]
        return g.reindex(a.seeds)
    opus = series("LLM C2 claude-opus-5-5 K=25")
    for other in ("cma_es K=25", "naive W_B", "bias_calib K=25", "interp_harmonic K=25"):
        o = series(other)
        if o.isna().any() or opus.isna().any():
            continue
        d = opus - o
        md.append(f"- Opus K=25 minus {other}: " + ", ".join(f"ds{s}: {v:+.3f}" for s, v in d.items())
                  + f"; mean {fmt(d)}")
    open(os.path.join(a.out, "canonical_merge_table.md"), "w").write("\n".join(md) + "\n")
    # per-seed table
    md2 = [f"# Per-seed old / new / all-digit accuracy (seeds {seeds_txt})", "",
           "| method | " + " | ".join(f"ds{s} old / new / all" for s in a.seeds) + " |", "|---|" + "---|" * len(a.seeds)]
    for lab in t["method"]:
        g = ps[ps["label"] == lab].set_index("data_seed")
        md2.append(f"| {lab} | " + " | ".join(f"{g.loc[s, 'acc_old']:.3f} / {g.loc[s, 'acc_new']:.3f} / {g.loc[s, 'acc_all']:.3f}".replace("nan", "--") for s in a.seeds) + " |")
    open(os.path.join(a.out, "canonical_per_seed.md"), "w").write("\n".join(md2) + "\n")
    # scatter old vs new with interpolation paths
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    from wsl.baselines import gradient
    from wsl.baselines.weightspace import _lerp
    from wsl.data import make_scenario
    from wsl.model import accuracy, init_params
    for s in a.seeds:
        sc = make_scenario("mnist1d", "class", s, n_tasks=2, classes_per_task=5)
        gcfg = gradient.GradConfig(epochs=60, lr=2e-3, batch_size=64)
        p0 = init_params(40, 16, 10, s + 10, "cnn1d")
        wa = gradient.finetune(p0, sc.tasks[0], sc, gcfg, s + 10); wb = gradient.finetune(wa, sc.tasks[1], sc, gcfg, s + 10)
        path = [(accuracy(_lerp(wa, wb, al), sc.tasks[0].x_test, sc.tasks[0].y_test), accuracy(_lerp(wa, wb, al), sc.tasks[1].x_test, sc.tasks[1].y_test))
                for al in np.linspace(0, 1, 41)]
        ax.plot([p[0] for p in path], [p[1] for p in path], color=INK2, linewidth=0.8, alpha=0.6,
                label="W_A -> W_B interpolation path (per seed)" if s == a.seeds[0] else None)
    fam_style = {"gradient": ("o", CAT[0]), "ws": ("s", CAT[2]), "search": ("^", CAT[3]), "llm": ("*", CAT[1]), "oracle": ("D", CAT[4])}
    done = set()
    for _, r in ps.iterrows():
        if r["acc_old"] != r["acc_old"]:
            continue
        fam = "oracle" if "ORACLE" in r["label"] else r["family"]
        mk, col = fam_style.get(fam, ("o", INK))
        if r["family"] == "llm" and "sandbox" in r["label"]:
            col = CAT[5]
        ax.scatter(r["acc_old"], r["acc_new"], marker=mk, color=col, s=70 if fam == "llm" else 28, alpha=0.85,
                   edgecolor="white" if fam != "llm" else INK, linewidth=0.5,
                   label=None)
        if r["label"] not in done and r["data_seed"] == a.seeds[0]:
            short = r["label"].replace("claude-opus-5-5 ", "").replace(" (fitting possible)", "").replace("LLM C2 ", "Opus ").replace("LLM C1 ", "Opus ")
            ax.annotate(short, (r["acc_old"], r["acc_new"]), xytext=(4, 3), textcoords="offset points", fontsize=5.5, color=col)
            done.add(r["label"])
    # C7: the partial-freezing Opus episodes (regime in the marker; same seeds), overlaid for comparison
    reg_marker = {"last": ("P", "Opus K=25, last conv + head trainable"), "head": ("X", "Opus K=25, head only trainable")}
    fr = load([q for q in ("results/freeze_opus/runs.csv", "results/freeze_opus_wbonly/runs.csv") if os.path.exists(q) and os.path.getsize(q) > 0])
    if not fr.empty and "freeze_regime" in fr:
        fr = fr[(fr["method"] == "llm") & (fr["data_seed"].isin(a.seeds))]
        for _, r in fr.iterrows():
            reg = r.get("freeze_regime", "full"); wb = str(r.get("llm.wb_only", "")).lower() == "true"
            mk, name = reg_marker.get(reg, ("*", f"Opus {reg}"))
            col = CAT[4] if wb else CAT[1]
            ax.scatter(r["acc_old"], r["acc_new"], marker=mk, color=col, s=60, alpha=0.9, edgecolor=INK, linewidth=0.5)
            key = name + (", W_B only" if wb else "")
            if key not in done:
                ax.scatter([], [], marker=mk, color=col, edgecolor=INK, linewidth=0.5, label=key); done.add(key)
    for lv in (0.4, 0.6, 0.8):
        xs = np.linspace(0.01, 1, 200); ys = lv * xs / (2 * xs - lv + 1e-9); m = (ys > 0) & (ys <= 1)
        ax.plot(xs[m], ys[m], color="#dddddd", linewidth=0.6, zorder=0)
        ax.text(0.98, lv * 0.98 / (2 * 0.98 - lv), f"H={lv}", fontsize=6, color=INK2, ha="right")
    for fam, (mk, col) in fam_style.items():
        ax.scatter([], [], marker=mk, color=col, label={"gradient": "trained methods", "ws": "weight-space baselines", "search": "search", "llm": "Opus (harness)", "oracle": "oracle"}[fam])
    ax.scatter([], [], marker="*", color=CAT[5], label="Opus + sandbox")
    ax.set_xlabel("old digits 0-4 test accuracy"); ax.set_ylabel("new digits 5-9 test accuracy")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.legend(fontsize=6.5, loc="upper right")
    ax.set_title(f"Old vs. new accuracy, every method and seed ({seeds_txt}); grey curves: harmonic-mean levels", fontsize=8.5, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_old_vs_new.png")); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
