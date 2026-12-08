#!/usr/bin/env python
"""Collect every per-seed result of Stages 3-4 into results/diffusion/summary.md (+ CSVs, figures):
generator quality (B1), classification by scenario (baselines, A replay, B3, B2 variants),
accuracy matrices, the paired-difference table and the verdicts against the pre-registered
criteria (README, 3 seeds).

The run folders of the chosen configurations are read from results/diffusion/run_config.json
({"split_mnist": {"a_diff": folder, "b_reg": folder, "b_embed_only": folder, ...}, ...}).

    .venv/bin/python -m cl_diffusion.summarize
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from wsl.metrics import mean_ci

from .data import ROOT
from .run_gen import RUNS

OUT = os.path.join(ROOT, "results", "diffusion")
FIG = os.path.join(OUT, "figures")
GEN_METHODS = ["a_diff", "a_vae", "a_per_task", "b_reg", "b_embed_only"]
LABEL = {"a_diff": "A-diff", "a_vae": "A-VAE", "a_per_task": "A-per-task", "b_reg": "B-reg", "b_embed_only": "B-embed-only"}
BASE_LABEL = {"joint": "joint (upper ref.)", "naive": "naive", "ewc": "EWC", "si": "SI", "lwf": "LwF", "er_bmatch": "ER (B-matched buffer)",
              "er_amatch": "ER (A-matched buffer)", "agem": "A-GEM", "hnet_hypercl": "HNET+ENT (authors' hypercl)",
              "hnet_hypercl_stable_ent": "HNET+ENT (hypercl, NaN-free entropy)", "hnet_ours": "HNET+ENT (our reimpl., NaN-free entropy)",
              "hnet_hypercl_cnn": "HNET+ENT (hypercl on the CNN)", "hnet_hypercl_cnn_stable_ent": "HNET+ENT (hypercl on the CNN, NaN-free entropy)"}
FAMILY = {"baseline": "o", "hnet": "s", "A": "^", "B3": "v", "B2": "D"}


def ci(v, pct=True):
    m, h = mean_ci(v)
    f = 100 if pct else 1
    return "n/a" if m != m else (f"{f * m:.1f} ± {f * h:.1f}" if h == h else f"{f * m:.1f}")


def folders(dataset):
    cfgp = os.path.join(OUT, "run_config.json")
    c = json.load(open(cfgp)).get(dataset, {}) if os.path.exists(cfgp) else {}
    return {m: c.get(m, m) for m in GEN_METHODS}


def seeds_of(dataset):
    return sorted(int(p.split("seed")[-1]) for p in glob.glob(os.path.join(RUNS, dataset, "seed*")) if not p.endswith("seed99"))


def load_quality(dataset):
    rows = []
    for s in seeds_of(dataset):
        for m, f in folders(dataset).items():
            p = os.path.join(RUNS, dataset, f"seed{s}", f, "quality.csv")
            if os.path.exists(p):
                rows.append(pd.read_csv(p).assign(gen=m, seed=s))
    return pd.concat(rows) if rows else pd.DataFrame()


def load_classification(dataset):
    """Rows: dataset, scenario, method, family, seed, ACC, BWT, task_inference, R (list)."""
    rows = []
    bd = os.path.join(OUT, "baselines", dataset)
    for p in glob.glob(os.path.join(bd, "*.json")):
        if os.path.basename(p) == "chosen_hp.json":
            continue
        r = json.load(open(p))
        if r.get("split") not in (None, "test") and not str(r.get("split", "")).startswith("hypercl"):
            continue
        m = r["method"]
        fam = "hnet" if m.startswith("hnet") else "baseline"
        acc = r["acc_all_entropy"] if "acc_all_entropy" in r else r["ACC"]     # wsl HNET rows: pooled accuracy with entropy inference
        rows.append({"scenario": r["cl"], "method": m, "label": BASE_LABEL.get(m, m), "family": fam, "seed": r["seed"],
                     "ACC": acc, "BWT": r.get("BWT"), "R": r.get("R"),
                     "task_inference": np.mean(r["task_inference_list"]) if "task_inference_list" in r else r.get("task_inference")})
        if m == "hnet_hypercl_cnn":            # the same runs scored with the NaN-free entropy
            rows.append({"scenario": r["cl"], "method": m + "_stable_ent", "label": BASE_LABEL[m + "_stable_ent"], "family": "hnet",
                         "seed": r["seed"], "ACC": r["acc_all_stable_ent"], "task_inference": r.get("task_inference_stable_ent")})
    for s in seeds_of(dataset):
        for m, f in folders(dataset).items():
            p = os.path.join(RUNS, dataset, f"seed{s}", f, "replay.json")
            if os.path.exists(p):
                rj = json.load(open(p))
                for cl, r in rj["scenarios"].items():
                    fam = "B3" if m.startswith("b_") else "A"
                    rows.append({"scenario": cl, "method": "replay_" + m, "label": f"{LABEL[m]} replay" + (" (B3)" if fam == "B3" else ""),
                                 "family": fam, "seed": s, "ACC": r["ACC"], "BWT": r["BWT"], "R": r["R"]})
            p = os.path.join(RUNS, dataset, f"seed{s}", f, "b2.json")
            if os.path.exists(p) and "test" in json.load(open(p)):
                bj = json.load(open(p))
                for var, r in bj["test"].items():
                    name = {"b2": "B2", "sampling": "B2 sampling", "sdedit": "B2 SDEdit", "diffusion_classifier": "diffusion classifier"}[var]
                    for cl, key in (("CL1", "CL1_oracle_task"), ("CL2", "CL2"), ("CL3", "CL3")):
                        if dataset == "mnist1d" and cl != "CL3":
                            continue
                        rows.append({"scenario": cl, "method": f"{var}_{m}", "label": f"{name} ({LABEL[m]})", "family": "B2", "seed": s,
                                     "ACC": r[key], "task_inference": r["task_inference"] if cl != "CL1" else None,
                                     "per_task_CL3": r.get("per_task_CL3"), "variant": r.get("variant")})
    return pd.DataFrame(rows)


def paired(a: pd.Series, b: pd.Series):
    """a, b indexed by seed -> (mean diff, half-width, n, per-seed diffs)."""
    s = sorted(set(a.dropna().index) & set(b.dropna().index))
    d = np.array([a[i] - b[i] for i in s])
    m, h = mean_ci(d) if len(d) else (np.nan, np.nan)
    return m, h, len(d), d


def verdict(m, h, need=0.0):
    if m != m or h != h:
        return "not evaluable (n < 2)"
    lo, hi = m - h, m + h
    return "MET" if lo > need else ("NOT MET" if True else "")


def figures(dataset, cls, qual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    # final accuracy dot plot per scenario
    for cl in sorted(cls.scenario.unique()):
        g = cls[cls.scenario == cl]
        order = g.groupby("label")["ACC"].mean().sort_values().index.tolist()
        fig, ax = plt.subplots(figsize=(7.5, 0.33 * len(order) + 1.2))
        for i, lab in enumerate(order):
            r = g[g.label == lab]
            fam = r.family.iloc[0]
            ax.scatter(100 * r.ACC, [i] * len(r), marker=FAMILY[fam], s=22, alpha=0.6, color=f"C{list(FAMILY).index(fam)}")
            ax.scatter([100 * r.ACC.mean()], [i], marker="|", s=250, color="k")
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
        ax.set_xlabel(f"final average accuracy, {cl} (%) — per-seed points, bar = mean")
        ax.set_title(f"{dataset} {cl}", fontsize=10); ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{dataset}_{cl}_final_acc.png"), dpi=130); plt.close(fig)
    # generator forgetting: task-1 quality after each task
    if len(qual):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for k, (metric, ttl) in enumerate((("eval_acc", "evaluation-classifier accuracy"), ("fid_test", "FID-style distance (test)"))):
            ax = axes[k]
            for i, m in enumerate(GEN_METHODS):
                q = qual[(qual.gen == m) & (qual.task == 0)]
                if not len(q):
                    continue
                mm = q.groupby("after_task")[metric].agg(["mean", "std"])
                ax.errorbar(mm.index + 1, mm["mean"], yerr=mm["std"], label=LABEL[m], marker="o", ms=3, capsize=2)
            ax.set_xlabel("after task"); ax.set_title(f"task-1 samples: {ttl}", fontsize=9)
            if metric == "fid_test":
                ax.set_yscale("log")
        axes[0].legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"{dataset}_task1_quality_over_tasks.png"), dpi=130); plt.close(fig)
    # B2 accuracy vs NFE
    pts = []
    for s in seeds_of(dataset):
        for m in ("b_reg", "b_embed_only"):
            p = os.path.join(RUNS, dataset, f"seed{s}", folders(dataset)[m], "b2.json")
            if os.path.exists(p) and "cost" in json.load(open(p)):
                bj = json.load(open(p))
                for var in ("sampling", "sdedit", "diffusion_classifier"):
                    c = bj["cost"][var]
                    pts.append({"gen": m, "var": var, "nfe": c.get("nfe_per_input", c.get("nfe_per_input_nominal")),
                                "acc": bj["test"][var]["CL3"]})
    if pts:
        P = pd.DataFrame(pts)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for i, ((m, var), g) in enumerate(P.groupby(["gen", "var"])):
            ax.scatter(g.nfe, 100 * g.acc, label=f"{LABEL[m]} {var}", marker="os"[m == "b_embed_only"], color=f"C{['sampling', 'sdedit', 'diffusion_classifier'].index(var)}",
                       alpha=0.7)
        ax.set_xscale("log"); ax.set_xlabel("denoiser evaluations (NFE) per test input (sampling: nominal, candidates shared)")
        ax.set_ylabel(f"CL3 accuracy (%)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{dataset}_b2_acc_vs_nfe.png"), dpi=130); plt.close(fig)


def section(dataset):
    qual = load_quality(dataset)
    cls = load_classification(dataset)
    if len(qual):
        qual.to_csv(os.path.join(OUT, f"{dataset}_generator_quality.csv"), index=False)
    if len(cls):
        cls.drop(columns=[c for c in ("R", "per_task_CL3") if c in cls]).to_csv(os.path.join(OUT, f"{dataset}_classification.csv"), index=False)
    figures(dataset, cls, qual)
    md = [f"## {dataset}", "", f"Seeds: {seeds_of(dataset)}. Mean ± 95 % t-interval over seeds (n = 3 → t = 4.30).", ""]
    T = int(qual.task.max()) + 1 if len(qual) else 0
    if len(qual):
        md += ["### Generator quality (B1)", "",
               "Frozen evaluation classifier's accuracy (%) on 1,000 generated samples per task, and FID-style distance to the task's "
               "test images (evaluation-classifier features). Task 1 after the final task is the B1 measure.", "",
               "| generator | task-1 acc after task 1 | task-1 acc after final | task-1 FID after final | mean acc over tasks after final | mean FID after final |",
               "|---|---|---|---|---|---|"]
        for m in GEN_METHODS:
            q = qual[qual.gen == m]
            if not len(q):
                continue
            a0 = q[(q.after_task == 0) & (q.task == 0)].set_index("seed")
            af = q[(q.after_task == T - 1) & (q.task == 0)].set_index("seed")
            allf = q[q.after_task == T - 1].groupby("seed")[["eval_acc", "fid_test"]].mean()
            md.append(f"| {LABEL[m]} | {ci(a0.eval_acc)} | {ci(af.eval_acc)} | {ci(af.fid_test, False)} | {ci(allf.eval_acc)} | {ci(allf.fid_test, False)} |")
        md += ["", f"Figure: `figures/{dataset}_task1_quality_over_tasks.png`.", ""]
    if len(cls):
        md += ["### Classification: final average accuracy (%)", ""]
        scns = sorted(cls.scenario.unique())
        piv = {}
        for (lab, fam), g in cls.groupby(["label", "family"]):
            piv[(fam, lab)] = {cl: ci(g[g.scenario == cl].ACC) if len(g[g.scenario == cl]) else "" for cl in scns}
            ti = g[(g.scenario == "CL3") & g.task_inference.notna()].task_inference if "task_inference" in g else []
            piv[(fam, lab)]["ti"] = ci(ti) if len(ti) else ""
        md += ["| family | method | " + " | ".join(scns) + " | CL3 task inference |", "|---|---|" + "---|" * len(scns) + "---|"]
        for (fam, lab) in sorted(piv, key=lambda k: (list(FAMILY).index(k[0]), k[1])):
            md.append(f"| {fam} | {lab} | " + " | ".join(piv[(fam, lab)][c] for c in scns) + f" | {piv[(fam, lab)]['ti']} |")
        md += ["", "For B2 rows, CL1 = B2 with the oracle task label, CL2 = within-task class of the best (task, class), CL3 = the best (task, class).",
               f"Figures: `figures/{dataset}_CL*_final_acc.png`, `figures/{dataset}_b2_acc_vs_nfe.png`.", ""]
        # accuracy matrices (CL3, mean over seeds)
        md += ["### Accuracy matrices (CL3, test, mean over seeds; row = after task, column = task)", ""]
        for (m, lab), g in cls[(cls.scenario == "CL3") & cls.R.notna()].groupby(["method", "label"]):
            Rs = [np.array(r) for r in g.R if r is not None]
            if not Rs:
                continue
            R = 100 * np.mean(Rs, 0)
            md += [f"**{lab}**", "", "| after \\ task | " + " | ".join(str(j + 1) for j in range(R.shape[1])) + " |", "|---|" + "---|" * R.shape[1]]
            md += [f"| {i + 1} | " + " | ".join(f"{R[i, j]:.1f}" for j in range(R.shape[1])) + " |" for i in range(R.shape[0])]
            md.append("")
    return md, qual, cls


def criteria(dataset, qual, cls):
    T = int(qual.task.max()) + 1 if len(qual) else 0
    md = [f"### Paired differences and pre-registered verdicts ({dataset})", "",
          "Paired over the same seeds; 95 % t-interval. With n = 3 an interval excludes zero only for |mean| > 2.48 sd of the per-seed differences.", "",
          "| comparison | metric | mean diff (points unless FID) | 95 % CI | n | per-seed | verdict |", "|---|---|---|---|---|---|---|"]
    rows = []

    def add(name, metric, a, b, crit=None, scale=100):
        m, h, n, d = paired(a, b)
        v = ""
        if crit == "ci>0":
            v = "MET" if n >= 2 and m - h > 0 else "NOT MET"
        elif crit == "ci>2":
            v = "MET" if n >= 2 and m >= 0.02 and m - h > 0 else "NOT MET"
        elif crit == "within3":
            v = "MET" if abs(m) <= 0.03 else "NOT MET"
        unit = "points" if scale == 100 else "FID"
        md.append(f"| {name} | {metric} | {scale * m:+.1f} | ± {scale * h:.1f} | {n} | {', '.join(f'{scale * x:+.1f}' for x in d)} | {v or 'exploratory'} |")
        rows.append({"dataset": dataset, "comparison": name, "metric": metric, "mean": m, "ci": h, "n": n, "verdict": v or "exploratory"})

    def q1(m):
        q = qual[(qual.gen == m) & (qual.after_task == T - 1) & (qual.task == 0)]
        return q.set_index("seed")
    def acc(method, cl, key="ACC"):
        g = cls[(cls.method == method) & (cls.scenario == cl)]
        return g.set_index("seed")[key]

    pre = dataset == "split_mnist"           # the criteria are pre-registered on Split MNIST
    if len(qual):
        add("B1: B-reg − A-diff", "task-1 sample eval-acc after final task", q1("b_reg").eval_acc, q1("a_diff").eval_acc, "ci>0" if pre else None)
        add("B1 (secondary): A-diff − B-reg", "task-1 FID (test) after final task, FID units (positive = B-reg better)",
            q1("a_diff").fid_test, q1("b_reg").fid_test, scale=1)
        add("B-reg − B-embed-only", "task-1 sample eval-acc after final task", q1("b_reg").eval_acc, q1("b_embed_only").eval_acc)
        add("B-reg − A-per-task", "task-1 sample eval-acc after final task", q1("b_reg").eval_acc, q1("a_per_task").eval_acc)
    if len(cls):
        hn = "hnet_hypercl" if dataset == "split_mnist" else "hnet_ours"
        add(f"B2: B2(B-reg) − {BASE_LABEL[hn]}", "CL3 accuracy", acc("b2_b_reg", "CL3"), acc(hn, "CL3"), "ci>2" if pre else None)
        alt = "hnet_hypercl_stable_ent" if dataset == "split_mnist" else "hnet_hypercl_cnn"
        add(f"B2(B-reg) − {BASE_LABEL[alt]}", "CL3 accuracy", acc("b2_b_reg", "CL3"), acc(alt, "CL3"))
        add(f"B2(B-reg) − {BASE_LABEL[hn]}", "CL3 task-inference accuracy", acc("b2_b_reg", "CL3", "task_inference"),
            acc(hn, "CL3", "task_inference"))
        add(f"diffusion classifier(B-reg) − {BASE_LABEL[hn]}", "CL3 accuracy", acc("diffusion_classifier_b_reg", "CL3"), acc(hn, "CL3"))
        for cl in sorted(cls.scenario.unique()):
            add(f"B3: B-reg replay − A-diff replay ({cl})", f"{cl} final average accuracy", acc("replay_b_reg", cl), acc("replay_a_diff", cl),
                "ci>0" if pre else None)
        add("Embedding-only: B2(B-embed-only) − B2(B-reg)", "CL3 accuracy", acc("b2_b_embed_only", "CL3"), acc("b2_b_reg", "CL3"),
            "within3" if pre else None)
        add("B-embed-only replay − B-reg replay", "CL3 final average accuracy", acc("replay_b_embed_only", "CL3"), acc("replay_b_reg", "CL3"))
        add("A-diff replay − A-VAE replay", "CL3 final average accuracy", acc("replay_a_diff", "CL3"), acc("replay_a_vae", "CL3"))
        add("A-diff replay − ER (A-matched buffer)", "CL3 final average accuracy", acc("replay_a_diff", "CL3"), acc("er_amatch", "CL3"))
    md.append("")
    return md, rows


def main():
    md = ["# Diffusion experiments (A and B): summary", "",
          "Generated by `python -m cl_diffusion.summarize` from the per-seed files under `results/diffusion/runs/` and "
          "`results/diffusion/baselines/`. Methods, choices made on validation and every deviation from the instructions: "
          "`methods_note.md`. Stage reports: `stage2/stage2_report.md`, `stage3/stage3_report.md`, `stage4/stage4_report.md`.", "",
          "**Statistics.** 3 seeds (0, 1, 2) per method and cell (pre-registration amendment of 2026-12-04). A 95 % CI over 3 paired "
          "differences excludes zero only for large, consistent effects; a criterion that is NOT MET is not evidence of no effect.", ""]
    allrows = []
    for ds in ("split_mnist", "mnist1d"):
        if not seeds_of(ds):
            continue
        sec, qual, cls = section(ds)
        crit, rows = criteria(ds, qual, cls)
        md += sec + crit
        allrows += rows
    pd.DataFrame(allrows).to_csv(os.path.join(OUT, "paired_differences.csv"), index=False)
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
