#!/usr/bin/env python
"""Every table and figure of the report from the tidy CSVs, into report_assets/.

    .venv/bin/python scripts/make_report_assets.py                # default inputs (see INPUTS)
    .venv/bin/python scripts/make_report_assets.py --results results/a/runs.csv results/b/runs.csv

Outputs (missing inputs are skipped with a note, so the script always runs):
  1. blockA_table.md        Block A (HNET+ENT, Split MNIST) vs. paper Table 1, with seed counts
  2. merge_table.md / .csv  Merge on MNIST-1D: old / new / all-digit accuracy and forgetting,
                            mean +- 95 % CI per method, n seeds, forward passes
  3. fig_budget.png         all-digit accuracy vs. forward passes on the classifier (log x)
  4. cost_table.md          cost and memory per method (wall-clock, tokens, tool calls, $, memory)
  5. fig_controls.png       controls: normal vs. input-permuted, LLM and nearest baselines
  6. llm_examples.md        representative LLM episodes, auto-extracted from the transcripts
  7. methods_notes.md       exact settings (architectures, hyper-parameters, budgets, seeds, models,
                            harness rules) for the Methods section
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from wsl.metrics import mean_ci  # noqa: E402
from wsl.plots import CAT, INK, INK2  # noqa: E402

OUT = "report_assets"
INPUTS = ["results/mnist1d_cnn_baselines/runs.csv", "results/mnist1d_cnn_ewc_lambda/runs.csv",
          "results/mnist1d_cnn_hnet/runs.csv", "results/mnist1d_cnn_hnet_hypercl/runs.csv", "results/pilot_opus/runs.csv", "results/main_llm/runs.csv",
          "results/controls_perm/runs.csv", "results/random_edit/runs.csv", "results/sandbox_opus/runs.csv",
          "results/mnist1d_cnn_recipe/runs.csv", "results/sandbox_strict_opus/runs.csv", "results/informed_opus/runs.csv"]
LOOP_INPUTS = ["results/loop_baselines/runs.csv", "results/loop_baselines_probeold/runs.csv", "results/loop_opus/runs.csv",
               "results/loop_masks_matched/runs.csv"]
PAPER_T1 = {"task": ("CL1", 99.79, 0.01), "domain": ("CL2", 87.01, 0.47), "class": ("CL3", 69.48, 0.80)}
# the 1-D CNN sizing table (scratch run of 2026-11-13, one data seed, Adam, joint training on 0-9)
SIZING = [("conv5x8, conv5x8, maxpool, linear", 1186, 0.79, 30), ("conv5x8, conv5x8, maxpool, fc32", 3298, 0.81, 30),
          ("3 strided convs c=16, linear head  (chosen)", 2986, 0.86, 60), ("conv5x12, conv5x12, maxpool, fc32", 5006, 0.87, 30),
          ("conv5x16, conv5x16, maxpool, fc32", 6874, 0.90, 30), ("conv5x16, conv5x16, maxpool, fc64", 12346, 0.91, 30),
          ("49-32-10 MLP (previous setting)", 1930, 0.33, 5)]


def fmt(m, h, d=3):
    if m != m:
        return "--"
    return f"{m:.{d}f}" if h != h else f"{m:.{d}f} ± {h:.{d}f}"


def label(row: pd.Series) -> str:
    m = row["method"]
    if m == "llm":
        lab = f"LLM {row['llm.condition']} {row['llm.model']}"
        lab += f" K={int(row['forward_budget'])}" if row["llm.condition"] == "C2" else " one-shot"
        if str(row.get("llm.sandbox", "")).lower() == "true":
            lab += " + sandbox, weights-only" if str(row.get("llm.sandbox_strict", "")).lower() == "true" else " + sandbox (fitting possible)"
        if str(row.get("llm.informed", "")).lower() == "true":
            lab += " + informed prompt"
        if str(row.get("llm.wb_only", "")).lower() == "true":
            lab += ", W_B only"
        return lab
    if m in ("random_search", "es_1p1", "cma_es", "cma_es_harmonic", "bias_calib", "interp_harmonic"):
        return f"{m} K={int(row['forward_budget'])}"
    if m == "ewc" and "grad.ewc_lambda" in row and row["grad.ewc_lambda"] == row["grad.ewc_lambda"]:
        return f"ewc λ={row['grad.ewc_lambda']:g}"
    if m == "random_edit":
        return "random edit (control)"
    return {"interp_oracle": "interp (ORACLE, test set)", "interp_harmonic_oracle": "interp, harmonic-chosen (ORACLE, test set)", "naive_ws": "naive W_B", "probe_head": "probe-fitted head (ridge fit on the probe set)", "probe_head_oracle": "linear-probe head (ORACLE: fit on the full training split)", "recipe_distill": "scripted LLM recipe: distill+augment on probes from 0.5 avg (fits)", "recipe_distill_from_new": "scripted LLM recipe from W_B (fits)", "hnet_ent": "HNET+ENT (approx. reimpl., secondary)", "hnet_hypercl": "HNET+ENT (authors' hypercl code)", "hnet_hypercl_stable": STABLE_LABEL}.get(m, m)


STABLE_LABEL = "HNET+ENT (authors' code, NaN-free entropy; all-digit only)"


def add_stable_hnet_rows(df):
    """Second, labelled row for the authors' HNET+ENT evaluated with a NaN-free entropy on the same
    trained models (column acc_all_stable_ent of results/mnist1d_cnn_hnet_hypercl; old/new not stored)."""
    if "acc_all_stable_ent" not in df or "method" not in df:
        return df
    src = df[(df["method"] == "hnet_hypercl") & df["acc_all_stable_ent"].notna()]
    if src.empty:
        return df
    dup = src.copy()
    dup["method"] = "hnet_hypercl_stable"
    dup["run_id"] = dup["run_id"].astype(str) + "_stable-ent"
    dup["acc_all"] = dup["acc_all_stable_ent"]
    for c in ("acc_old", "acc_new", "forgetting"):
        if c in dup:
            dup[c] = np.nan
    return pd.concat([df, dup], ignore_index=True, sort=False)


def load(paths):
    dfs = []
    for p in paths:
        if os.path.exists(p) and os.path.getsize(p) > 0:        # a running sweep may have created an empty file
            d = pd.read_csv(p)
            d["source"] = p
            dfs.append(d)
        else:
            print(f"  (no {p})")
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True, sort=False)
    df = df[df.get("errors", pd.Series([""] * len(df))).fillna("") == ""] if "errors" in df else df
    df = add_stable_hnet_rows(df)
    df["label"] = df.apply(label, axis=1)
    df["perm"] = df["input_perm_control"].fillna(False).astype(bool) if "input_perm_control" in df else False
    return df


# ---------------------------------------------------------------------------
def _read_block_a(path):
    """Block A CSV in either format: scripts/run_blockA_local.py (scenario 'CL1', acc) or the Colab
    notebook (scenario 1/2/3, acc_after_mean). Returns a frame with columns scenario ('CLn'), acc."""
    if not os.path.exists(path):
        return None
    try:
        d = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if "scenario" not in d:
        return None
    d["scenario"] = d["scenario"].astype(str).str.replace(r"^(\d)$", r"CL\1", regex=True)
    if "acc" not in d and "acc_after_mean" in d:
        d["acc"] = d["acc_after_mean"].astype(float)
    return d


def block_a_table(out_dir):
    lines = ["# Block A: HNET+ENT on Split MNIST vs. von Oswald et al. (2020), Table 1", "",
             "Task-averaged final test accuracy (%), mean ± SEM over seeds. Paper: n = 20 seeds. "
             "hypercl = the authors' code (third_party/hypercl, commit e325678) with the paper's default flags; "
             "'local' = ported to Python 3.13 / torch 2.15 on CPU (scripts/run_blockA_local.py); "
             "'Colab' = original environment, Python 3.7 / torch 1.4.0 (notebooks/blockA_colab.ipynb). "
             "'compact' = our approximate re-implementation (wsl/baselines/hypernet.py) with hypercl's hyper-parameters.", "",
             "| scenario | paper (n=20) | hypercl, local (torch 2.15, CPU) | hypercl, local, NaN-free entropy | hypercl, paper environment (torch 1.4, Colab) | approximate re-implementation (ours) |",
             "|---|---|---|---|---|---|"]
    local = _read_block_a("report_assets/blockA_results.csv")
    stable = _read_block_a("report_assets/blockA_results_stable_entropy.csv")
    colab = _read_block_a("report_assets/blockA_results_colab.csv")
    ours = pd.read_csv("report_assets/hnet_validation.csv") if os.path.exists("report_assets/hnet_validation.csv") else None

    def cell(df, col, key, val):
        if df is None or key not in df:
            return "not run"
        g = df[df[key] == val][col].astype(float)
        if len(g) == 0:
            return "not run"
        sem = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float("nan")
        return f"{g.mean():.2f} ± {sem:.2f} (n={len(g)})"
    for il, (name, m, s) in PAPER_T1.items():
        lines.append(f"| {name} ({il}-IL) | {m:.2f} ± {s:.2f} | {cell(local, 'acc', 'scenario', name)} | "
                     f"{cell(stable, 'acc', 'scenario', name) if name != 'CL1' else 'n/a (no task inference)'} | "
                     f"{cell(colab, 'acc', 'scenario', name)} | {cell(ours, 'task_avg_acc', 'il_type', il)} |")
    zero = ""
    if stable is not None and "zero_prob_softmax_calls" in stable:
        zero = " In those runs the authors' formula would have produced a NaN entropy in " + ", ".join(
            f"{int(stable[stable['scenario'] == k]['zero_prob_softmax_calls'].sum())} (CL{k[-1]})" for k in ("CL2", "CL3")) + \
            " of the per-sample test softmaxes (count of softmax vectors with an exact 0 over all test evaluations of the 10 seeds)."
    lines += ["", "The CL3 gap of the local run (62.3 vs 69.5, about 5 standard errors) is systematic, not seed noise; "
              "the Colab column tests whether the torch version explains it. 'NaN-free entropy' = the same code with `torch.log` "
              "clamped at the float32 minimum (scripts/blockA_stable_entropy.py; the only `torch.log` in the authors' MNIST code is "
              "the entropy line), so that an underflowed probability contributes 0 instead of NaN to `-sum(p log p)`." + zero + " "
              "A single NaN entry is selected by torch's NaN-propagating argmin and is also the most confident head, so the prediction "
              "is unchanged; only an example with NaN entropy for two or more heads can change (argmin then returns the first head). "
              "On MNIST-1D (5-way heads, tiny data, 60 epochs) that happens for 1-11 % of test examples, on Split MNIST essentially never. "
              "Sources: `report_assets/blockA_results.csv`, `report_assets/blockA_results_stable_entropy.csv`, "
              "`report_assets/blockA_results_colab.csv`, `report_assets/hnet_validation.csv`."]
    open(os.path.join(out_dir, "blockA_table.md"), "w").write("\n".join(lines) + "\n")


def merge_table(df, out_dir):
    d = df[(df.get("dataset") == "mnist1d") & (~df["perm"]) & (df.get("hidden_shuffle", False) != True)]
    if d.empty:
        print("  merge_table: no MNIST-1D rows"); return
    rows = []
    for lab, g in d.groupby("label"):
        n_ep = len(g)
        if g["method"].iloc[0] == "llm":
            # repeats on the same seed are averaged first; the CI is over seeds (n = seeds)
            g = g.groupby("data_seed", as_index=False)[["acc_old", "acc_new", "acc_all", "forgetting", "forward_passes",
                                                         "forward_examples"]].mean().assign(family="llm")
        r = {"method": lab, "n": f"{len(g)} seeds, {n_ep} episodes" if n_ep != len(g) else len(g)}
        for col, name in (("acc_old", "old (0-4)"), ("acc_new", "new (5-9)"), ("acc_all", "all digits"), ("forgetting", "forgetting")):
            r[name] = fmt(*mean_ci(g[col]))
            r[name + "_mean"] = float(np.nanmean(g[col]))
        hm = 2 * g["acc_old"] * g["acc_new"] / (g["acc_old"] + g["acc_new"] + 1e-12)
        r["harmonic(old,new) [post-hoc]"] = fmt(*mean_ci(hm))
        r["min(old,new) [post-hoc]"] = fmt(*mean_ci(np.minimum(g["acc_old"], g["acc_new"])))
        r["fwd passes"] = "training" if g["family"].iloc[0] == "gradient" else f"{np.nanmean(g['forward_passes']):.0f}"
        r["fwd examples"] = f"{np.nanmean(g['forward_examples']):.0f}"
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("all digits_mean", ascending=False)
    t.to_csv(os.path.join(out_dir, "merge_table.csv"), index=False)
    cols = ["method", "n", "old (0-4)", "new (5-9)", "all digits", "harmonic(old,new) [post-hoc]", "min(old,new) [post-hoc]",
            "forgetting", "fwd passes", "fwd examples"]
    md = ["# Merge on MNIST-1D (3k 1-D CNN, digits 0-4 then 5-9, class-incremental)", "",
          "Test accuracy of the final model, mean ± 95 % t-interval over seeds. All-digit accuracy is the pre-registered "
          "headline; the harmonic mean and min of old/new accuracy are post-hoc secondary metrics (added 2026-11-16 after "
          "the pilot) that penalise models which sacrifice one task. 'LLM + sandbox (fitting possible)' rows are the Gate 3 "
          "condition in which the model wrote its own training code in the numpy sandbox; they are not weight-editing "
          "results and are never pooled with the other LLM rows. 'fwd passes' = calls on the probe set "
          "(one call = one evaluation of the whole probe set, the unit shared by the LLM and the search baselines); "
          "'fwd examples' = raw examples pushed through the classifier (training: 3 per example per gradient step).", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    open(os.path.join(out_dir, "merge_table.md"), "w").write("\n".join(md) + "\n")


def fig_budget(df, out_dir):
    """All-digit accuracy vs. classifier compute spent AT THE TASK BOUNDARY (after W_A is given):
    trained methods = their task-1 training passes (curve over epochs); editing methods = probe-set
    passes only (W_B's fine-tuning cost, shared by all of them and equal to naive's, is the dashed line)."""
    d = df[(df.get("dataset") == "mnist1d") & (~df["perm"])]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    curve_files = {}
    for src in d["source"].unique():
        for f in glob.glob(os.path.join(os.path.dirname(src), "curves", "*.json")):
            curve_files[os.path.basename(f)[:-5]] = f
    trained = d[d["family"] == "gradient"]
    palette = plt.cm.viridis(np.linspace(0.05, 0.9, max(1, trained["label"].nunique())))
    wb_cost = None
    for i, (lab, g) in enumerate(trained.groupby("label")):
        curves = [json.load(open(curve_files[rid])) for rid in g["run_id"] if rid in curve_files]
        if not curves:
            continue
        segs = []
        for c in curves:
            pts = [pt for pt in c["curve"] if pt["task"] == 1]
            base = max([pt["forward_examples"] for pt in c["curve"] if pt["task"] == 0] or [0])
            segs.append(([pt["forward_examples"] - base for pt in pts], [pt["acc_all"] for pt in pts]))
        n = min(len(x) for x, _ in segs)
        xs = np.array([x[:n] for x, _ in segs]).mean(0); ys = np.array([y[:n] for _, y in segs]).mean(0)
        ax.plot(xs, ys, color=palette[i], linewidth=1.4, label=lab)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5, color=palette[i], va="center")
        if lab == "naive":
            wb_cost = xs[-1]
    if wb_cost:
        ax.axvline(wb_cost, color=INK2, linestyle="--", linewidth=0.8)
        ax.text(wb_cost, 0.02, " cost of producing W_B\n (shared by all editing methods)", fontsize=6.5, color=INK2, va="bottom")
    markers = {"ws": "s", "search": "^", "llm": "o"}
    colors = {"ws": CAT[2], "search": CAT[3], "llm": CAT[1]}
    seen = set()
    placed = []                      # (log10 x, y) of annotations already drawn, to stagger overlaps

    def annotate(lab, x, y, col):
        dy = 0.0
        while any(abs(np.log10(x) - px) < 0.35 and abs(y + dy - py) < 0.03 for px, py in placed):
            dy -= 0.032
        placed.append((np.log10(x), y + dy))
        ax.annotate(lab, (x, y), xytext=(5, dy * 300), textcoords="offset points", fontsize=6.5, color=col, va="center")
    for fam, g in d[d["family"] != "gradient"].groupby("family"):
        for m, gg in g.groupby(["method", "llm.condition"] if "llm.condition" in g else ["method"]):
            pts = gg.groupby("forward_budget").agg(x=("forward_examples", "mean"), y=("acc_all", "mean")).reset_index()
            x = np.maximum(pts["x"].values, 1.0)
            lab = label(gg.iloc[0]).split(" K=")[0]
            col = CAT[4] if gg.iloc[0]["method"] in ("interp_oracle", "probe_head_oracle") else colors.get(fam, INK)
            ax.plot(x, pts["y"].values, marker=markers.get(fam, "o"), linestyle="-" if len(pts) > 1 else "none",
                    color=col, markersize=7 if fam == "llm" else 5, linewidth=1,
                    markerfacecolor=col if fam == "llm" else "white",
                    label={"ws": "weight-space baselines", "search": "budget-matched search", "llm": "LLM"}.get(fam, fam)
                    if fam not in seen else None)
            seen.add(fam)
            annotate(lab, x[-1], pts["y"].values[-1], col)
    ax.set_xscale("log")
    ax.set_xlabel("forward passes on the classifier at the task boundary (examples, log scale; 1 = none)")
    ax.set_ylabel("all-digit test accuracy (0-9)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Merge on MNIST-1D: accuracy vs. classifier compute", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_budget.png"))
    plt.close(fig)


def cost_table(df, out_dir):
    d = df[(df.get("dataset") == "mnist1d") & (~df["perm"])]
    if d.empty:
        return
    cols = ["method", "n", "wall-clock s", "train examples", "fwd examples", "memory (floats)",
            "tokens in (k)", "tokens out (k)", "tool calls", "nominal $"]
    md = ["# Cost and memory per method (MNIST-1D Merge)", "",
          "Means over seeds. Wall-clock is the whole run (for editing methods it includes producing W_A and W_B by "
          "fine-tuning, about 6 s). 'memory' = numbers stored besides the model: replay buffers, Fisher + anchors, "
          "the hypernetwork, or the two reference models plus the probe set for editing methods. LLM dollar figures are "
          "nominal (API list price for the tokens used; runs were billed to a subscription).", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows = []
    for lab, g in d.groupby("label"):
        def mean(c, scale=1.0, nd=0):
            return f"{np.nanmean(g[c]) / scale:.{nd}f}" if c in g and g[c].notna().any() else "--"
        rows.append((np.nanmean(g["acc_all"]), f"| {lab} | {len(g)} | {mean('wall_time_total_s', 1, 1)} | {mean('examples_seen')} | "
                     f"{mean('forward_examples')} | {mean('memory_floats')} | {mean('sum_total_input_tokens', 1000, 1)} | "
                     f"{mean('sum_output_tokens', 1000, 1)} | {mean('sum_tool_calls', 1, 1)} | {mean('sum_cost_usd', 1, 3)} |"))
    md += [r for _, r in sorted(rows, key=lambda x: -x[0])]
    open(os.path.join(out_dir, "cost_table.md"), "w").write("\n".join(md) + "\n")


def fig_controls(df, out_dir):
    d = df[df.get("dataset") == "mnist1d"]
    if d.empty or not d["perm"].any():
        print("  fig_controls: no permuted runs yet"); return
    both = d.groupby("label").filter(lambda g: g["perm"].nunique() == 2)
    if both.empty:
        print("  fig_controls: no method has both normal and permuted runs"); return
    labs = sorted(both["label"].unique())
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(labs) + 2), 3.8))
    w = 0.38
    for i, (perm, col, name) in enumerate(((False, CAT[0], "normal inputs"), (True, CAT[1], "secret input permutation"))):
        means, his = [], []
        for lab in labs:
            m, h = mean_ci(both[(both["label"] == lab) & (both["perm"] == perm)]["acc_all"])
            means.append(m); his.append(0 if h != h else h)
        ax.bar(np.arange(len(labs)) + (i - 0.5) * w, means, w, yerr=his, color=col, label=name, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": INK2})
    ax.set_xticks(np.arange(len(labs))); ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("all-digit test accuracy"); ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5)
    ax.set_title("Input-permutation control (prior knowledge of the signals removed)", color=INK, fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_controls.png")); plt.close(fig)


def llm_examples(df, out_dir, max_examples=5):
    d = df[df.get("method") == "llm"] if "method" in df else pd.DataFrame()
    md = ["# Representative LLM episodes (auto-extracted from the transcripts)", ""]
    if d.empty:
        md.append("No LLM runs yet."); open(os.path.join(out_dir, "llm_examples.md"), "w").write("\n".join(md) + "\n"); return
    d = d.sort_values("acc_all", ascending=False)
    pick = pd.concat([d.head(2), d.tail(2), d.iloc[[len(d) // 2]]]).drop_duplicates("run_id").head(max_examples)
    for _, r in pick.iterrows():
        src_dir = os.path.dirname(r["source"])
        files = sorted(glob.glob(os.path.join(src_dir, "episodes", r["run_id"] + "_task*.jsonl")))
        wb = df[(df["method"] == "naive_ws") & (df["data_seed"] == r["data_seed"]) & (df["model_seed"] == r["model_seed"])
                & (df["perm"] == r["perm"])]
        wb_txt = (f"W_B before editing: old {wb.iloc[0]['acc_old']:.3f} / new {wb.iloc[0]['acc_new']:.3f} / all {wb.iloc[0]['acc_all']:.3f}; "
                  if len(wb) else "")
        md += [f"## {r['label']}  (seed ds{r['data_seed']}, repeat {int(r.get('repeat', 0) or 0)})", "",
               f"Result: old {r['acc_old']:.3f}, new {r['acc_new']:.3f}, all {r['acc_all']:.3f} "
               f"({wb_txt}W_A old {r['R_0_0']:.3f}). "
               f"Tool calls {r.get('sum_tool_calls', 0):.0f}, forward passes {r.get('sum_forward_passes', 0):.0f}, "
               f"changed {100 * r.get('mean_frac_changed', 0):.1f} % of the weights (relative change "
               f"{r.get('mean_rel_change', 0):.3f}), nominal ${r.get('sum_cost_usd', 0):.2f}, {r.get('sum_wall_time_s', 0):.0f} s.", ""]
        for f in files:
            calls, texts, reason = [], [], ""
            for line in open(f):
                e = json.loads(line)
                if e["kind"] == "server_tool_log":
                    en = e["entry"]; calls.append(f"{en['name']}({json.dumps(en['input'])[:80]}){' ERROR' if en['error'] else ''}")
                elif e["kind"] == "tool_call":
                    calls.append(f"{e['name']}({json.dumps(e.get('input'))[:80]}){' ERROR' if e.get('error') else ''}")
                elif e["kind"] == "cli_event" and e["event"].get("type") == "assistant":
                    for b in e["event"]["message"]["content"]:
                        if b.get("type") == "text" and b["text"].strip():
                            texts.append(b["text"].strip())
                elif e["kind"] == "response":
                    for b in e.get("content", []):
                        if b.get("type") == "text" and b["text"].strip():
                            texts.append(b["text"].strip())
                elif e["kind"] == "episode_end":
                    reason = e["stats"].get("submit_reason", "")
            md.append("Tool calls: " + "; ".join(calls[:40]) + (" ..." if len(calls) > 40 else ""))
            md.append("")
            quotes = [t for t in texts if len(t) > 60][:3]
            for q in quotes:
                md.append("> " + textwrap.shorten(q.replace("\n", " "), 600))
                md.append("")
            if reason:
                md.append(f"Submit reason: {textwrap.shorten(reason, 700)}")
                md.append("")
    open(os.path.join(out_dir, "llm_examples.md"), "w").write("\n".join(md) + "\n")


def methods_notes(df, out_dir):
    cfgs = {}
    for f in sorted(glob.glob("configs/mnist1d_*.yaml") + glob.glob("configs/pilot*.yaml") + glob.glob("configs/main*.yaml")
                    + glob.glob("configs/controls*.yaml")):
        cfgs[f] = yaml.safe_load(open(f))
    md = ["# Methods notes (exact settings)", "",
          "## Data", "",
          "MNIST-1D (Greydanus & Kobak 2020), procedurally generated with `data_seed` (`mnist1d` package, 6000 samples, "
          "80/20 train/test split, 40 inputs). Inputs standardised with the global training mean and std (one scalar each). "
          "Tasks: digits 0-4 then 5-9; class-incremental (single 10-way head, no task id at test time). "
          "Probe set: 10 training examples per class of both tasks (100 examples), drawn per data seed; the test set is "
          "never reachable by any editing method. The input-permutation control applies a fixed secret permutation of the "
          "40 positions (seeded by `data_seed`) to all data before training.", "",
          "## Classifier (3k strided 1-D CNN)", "",
          "conv1 1→16, k5 s2 p2 (40→20); conv2 16→16, k5 s2 p2 (20→10); conv3 16→16, k3 s2 p1 (10→5); ReLU after each conv; "
          "head: linear 80→10. Parameters per layer: conv1.W 80, conv1.b 16, conv2.W 1280, conv2.b 16, conv3.W 768, conv3.b 16, "
          "head.W 800, head.b 10; total 2,986. Init: uniform ±1/sqrt(fan_in) (torch default scheme), seeded by `model_seed`.", "",
          "Sizing table (one data seed, Adam lr 2e-3, batch 64, joint training on all ten digits):", "",
          "| architecture | params | joint test acc | epochs |", "|---|---|---|---|"]
    md += [f"| {a} | {p} | {acc:.2f} | {ep} |" for a, p, acc, ep in SIZING]
    md += ["", "## Training of W_A and W_B", "",
           "W_A: random init trained on digits 0-4 (Adam, lr 2e-3, batch 64, 60 epochs, 2,400 examples). "
           "W_B: W_A further trained on digits 5-9 only with the same settings (no replay, no regularisation). "
           "Every editing method and the LLM receive W_A ('old'), W_B ('new', the working model's starting point) and the probe set.", "",
           "## Baselines", "",
           "- Gradient methods (same optimiser/epochs): naive, joint (union of all data so far), EWC (diagonal Fisher from 1000 "
           "samples; λ=100; a sweep over λ ∈ {1e2, 1e3, 1e4, 1e5} on 5 seeds changed all-digit accuracy by < 1.5 points, "
           "`results/mnist1d_cnn_ewc_lambda`), SI (c=1, ξ=0.1), LwF (α=1, T=2), ER and A-GEM (class-balanced buffer, 10 per class).",
           "- HNET+ENT, main row (wsl/baselines/hypernet_hypercl.py): the AUTHORS' hypercl components (ChunkedHyperNetworkHandler, "
           "their regulariser with look-ahead, their entropy task inference, their init and two Adams at lr 1e-3, beta 0.01, "
           "temb/cemb 96, hnet 10-10; one chunk of 2,986 since their chunk size exceeds our network; 60 epochs/task) generating our "
           "1-D CNN; 35,174 hypernetwork parameters; adaptations in third_party/hypercl/CHANGES.md. Caveat: their entropy formula "
           "yields NaN for underflowed probabilities under torch 2.x (argmin then picks the NaN entry); a NaN-free entropy gives "
           "0.744 vs 0.708 (column acc_all_stable_ent; second row in every table). Mechanism: with ONE NaN entry torch's "
           "NaN-propagating argmin selects that head, which is also the most confident one, so the prediction equals the NaN-free "
           "one; only examples whose entropies are NaN for BOTH heads differ (argmin returns head 0). On MNIST-1D these are 138 / 66 / "
           "11 of 1,200 test examples for seeds 0-2 (5-way heads saturate on 2,400 examples x 60 epochs); on Split MNIST with the "
           "authors' 2-way heads an underflow is rare and never affects two heads of the same example, so the NaN-free rerun of "
           "Block A reproduces the original numbers (blockA_table.md).",
           "- HNET+ENT (approximate re-implementation, secondary, wsl/baselines/hypernet.py): chunked task-conditioned hypernetwork generating all 2,986 CNN weights "
           "(task emb 8, chunk emb 8, chunk 500, MLP 50-50, plus a learnable per-chunk offset initialised to a standard CNN "
           "init so that the generated network is trainable on every seed), output regulariser on stored targets (β chosen on "
           "5 seeds from {0.3, 1, 3, 10}, see `results/mnist1d_cnn_hnet_beta`), Adam lr 1e-3, 60 epochs per task, gradient "
           "clipping 1.0, earlier task embeddings frozen; entropy-based task inference at test time (softmax over each task's "
           "5 output units, lowest entropy wins; 2 classifier passes per test example). Implements hypercl's look-ahead "
           "regulariser (Adam-step emulation). Remaining deviations: per-chunk offset init, epochs instead of iterations, "
           "no separate chunk-embedding handling. On Split MNIST with hypercl's hyper-parameters it stays about 4-6 points "
           "below the authors' code in CL2/CL3 (blockA_table.md), so **HNET+ENT on MNIST-1D is likely a slight "
           "underestimate** of what the original implementation would reach.",
           "- Weight-space: plain average, probe-chosen interpolation (11 alphas), ORACLE interpolation (21 alphas on the test "
           "set), weight imprinting, Weight Aligning (Zhao et al. 2020), probe-calibrated bias correction (K candidates).",
           "- Search: random search, (1+1)-ES (σ = 0.1 × RMS of W_B − W_A), CMA-ES over 8 per-tensor interpolation "
           "coefficients + 10 bias offsets; exactly K fitness evaluations, fitness = task-balanced probe accuracy + 0.01 × mean log p.",
           "- Scripted 'splice + calibrate' (splice_calibrate): old-class output columns and biases from W_A, the rest from W_B, then "
           "one scale and one offset for the old-class logits chosen on the probe set with a 5 x 5 grid (25 passes). Its own ceiling "
           "(scale/offset fit on the test set) is 0.48-0.54 all-digit under head-only freezing because W_A's old-class logits are as "
           "confident on new digits as on old ones (report_assets/splice_check.md); the grid was left as pre-registered.",
           "- Random-edit control: same support size and value multiset as the LLM's saved edit, random positions and signs; under a "
           "freezing regime the positions are drawn within the editable layers only.", "",
           "## LLM conditions", "",
           "One-shot (K=0) and with feedback (K=10, 25). Harness tools: describe_model, get_weights (≤2500 numbers per call), "
           "weight_stats, set_weights, add_low_rank, forward_pass (probe set only, 1 budget unit per call), checkpoint, revert, "
           "submit; blend_weights disabled in main runs. Caps per episode: 60 tool calls, 80 CLI turns. Backend `claude-cli`: "
           "fresh empty temp dir, `--tools \"\"`, `--strict-mcp-config --mcp-config`, `--allowedTools mcp__wsl__*`, "
           "`--setting-sources project`, `--no-session-persistence`, our own `--system-prompt`, ANTHROPIC_API_KEY removed "
           "(see README, isolation check). Cost logged as nominal $ (API list price of the tokens used).", "",
           "## Seeds", "",
           "Paired (data_seed, model_seed): (0,10) … (4,14). 5 seeds for cheap baselines, 3 for LLM conditions (cost), "
           "repeats r=0..2 on identical inputs in the pilot for attempt-to-attempt variance; Block A: see blockA_table.md "
           "(paper: 20 seeds).", "",
           "## Budget accounting", "",
           "Axis 1 (forward passes on the classifier): training = 3 forward-equivalents per example per gradient step "
           "(forward + backward), plus teacher passes (LwF), reference batches (A-GEM) and Fisher samples (EWC); editing "
           "methods = probe-set evaluations × probe size (also logged as calls). Axis 2: training examples seen. Axis 3: "
           "wall-clock, tokens in/out, tool calls, nominal $.", "",
           "## Configs used", ""]
    for f, c in cfgs.items():
        md.append(f"### `{f}`\n\n```yaml\n{yaml.safe_dump(c, sort_keys=False).strip()}\n```\n")
    open(os.path.join(out_dir, "methods_notes.md"), "w").write("\n".join(md) + "\n")


def loop_assets(out_dir, paths=LOOP_INPUTS):
    """Gate 4: loop_table.md (final accuracies, protected weights, cost per check-in) and
    fig_loop_curve.png (old/new/all accuracy during task-B training with check-ins marked)."""
    dfs = [pd.read_csv(p).assign(source=p) for p in paths if os.path.exists(p) and os.path.getsize(p) > 0]
    if not dfs:
        print("  loop_assets: no loop runs yet"); return
    df = pd.concat(dfs, ignore_index=True, sort=False)
    if "errors" in df:
        df = df[df["errors"].fillna("") == ""]
    def lab(r):
        m = r["method"].replace("loop-", "")
        n = r.get("loop.n_protect", 0)
        if n == n and n and n > 0:
            m += f" (n={int(n)} frozen)"
        if m.startswith("llm"):
            m = f"LLM {r['llm.model']}" + (" + sandbox" if str(r.get("llm.sandbox", "")).lower() == "true" else "")
        if r.get("loop.probe_old", False):
            m += " [probe incl. old]"
        return m
    df["label"] = df.apply(lab, axis=1)
    rows = []
    for l, g in df.groupby("label"):
        r = {"controller": l, "n": len(g)}
        for col, name in (("acc_old", "old (0-4)"), ("acc_new", "new (5-9)"), ("acc_all", "all digits"), ("forgetting", "forgetting")):
            r[name] = fmt(*mean_ci(g[col])); r[name + "_mean"] = float(np.nanmean(g[col]))
        hm = 2 * g["acc_old"] * g["acc_new"] / (g["acc_old"] + g["acc_new"] + 1e-12)
        r["harmonic(old,new) [post-hoc]"] = fmt(*mean_ci(hm))
        r["protected / frozen"] = f"{np.nanmean(g['n_protected']):.0f} / {np.nanmean(g['n_frozen']):.0f}"
        r["fwd passes"] = f"{np.nanmean(g['sum_forward_passes']):.0f}"
        r["tool calls"] = f"{np.nanmean(g['sum_tool_calls']):.0f}" if g["sum_tool_calls"].notna().any() else "--"
        r["nominal $"] = f"{np.nanmean(g['sum_cost_usd']):.2f}" if g["sum_cost_usd"].notna().any() else "--"
        r["wall s"] = f"{np.nanmean(g['wall_time_total_s']):.0f}"
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("all digits_mean", ascending=False)
    t.to_csv(os.path.join(out_dir, "loop_table.csv"), index=False)
    cols = ["controller", "n", "old (0-4)", "new (5-9)", "all digits", "harmonic(old,new) [post-hoc]", "forgetting", "protected / frozen", "fwd passes", "tool calls", "nominal $", "wall s"]
    md = ["# LLM in the loop: final accuracy per controller (MNIST-1D, task B = digits 5-9, check-ins at steps 0/10/38)", "",
          "Mean ± 95 % t-interval over seeds / repeats. 'protected' = weights with update scale < 1, 'frozen' = scale 0 "
          "(from the final map). Forward passes are the controller's own probe-set evaluations, summed over check-ins.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    # per-check-in cost / edits for the LLM rows
    llm = df[df["method"].str.contains("llm")]
    if len(llm):
        md += ["", "## LLM check-ins (per run)", "", "| run | check-in | step | tool calls | fwd | edited % | protected after | nominal $ | wall s |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in llm.iterrows():
            for i in range(int(r["n_checkins"])):
                md.append(f"| {r['run_id'][-14:]} | {i} | {int(r.get(f'ck{i}_step', 0))} | {r.get(f'ck{i}_tool_calls', float('nan')):.0f} | "
                          f"{r.get(f'ck{i}_forward_passes', float('nan')):.0f} | {100 * r.get(f'ck{i}_edit_frac_changed', 0):.1f} | "
                          f"-- | {r.get(f'ck{i}_cost_usd', float('nan')):.2f} | {r.get(f'ck{i}_wall_time_s', float('nan')):.0f} |")
    open(os.path.join(out_dir, "loop_table.md"), "w").write("\n".join(md) + "\n")
    # curves: the controllers of the in-the-loop result (naive, EWC, masks at 900 frozen, the head-only map,
    # ER with the probe_old variant); LLM rows are added only if present
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    keep = ["naive", "ewc", "random_mask (n=900 frozen)", "magnitude_mask (n=900 frozen)", "fisher_mask (n=900 frozen)",
            "headnew_mask", "er [probe incl. old]"]
    want = [l for l in t["controller"] if l in keep or l.startswith("LLM")]
    palette = plt.cm.viridis(np.linspace(0.05, 0.9, max(1, len(want))))
    for ax, key, title in zip(axes, ("old", "new", "all"), ("old digits 0-4", "new digits 5-9", "all digits")):
        for i, l in enumerate(want):
            g = df[df["label"] == l]
            curves = []
            for _, r in g.iterrows():
                f = os.path.join(os.path.dirname(r["source"]), "curves", r["run_id"] + ".json")
                if os.path.exists(f):
                    curves.append(json.load(open(f)))
            if not curves:
                continue
            pts = {}
            for c in curves:
                for pt in c["curve"]:
                    if pt["checkin"].startswith("before"):
                        continue
                    pts.setdefault(pt["step"], []).append(pt[key])
            xs = sorted(pts); ys = [np.mean(pts[x]) for x in xs]
            ax.plot(np.array(xs) + 1, ys, color=palette[i], linewidth=1.3, label=l if key == "all" else None)
            for ck in curves[0]["checkins"]:
                ax.axvline(ck + 1, color=INK2, linestyle=":", linewidth=0.7)
        ax.set_xscale("log"); ax.set_xlabel("gradient step on task B (+1, log)"); ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("In-the-loop training on task B (digits 5-9): accuracy vs. gradient step (dotted = check-ins at steps 0, 10, 38)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(out_dir, "fig_loop_curve.png")); plt.close(fig)


REGIME_INPUTS = ["results/mnist1d_cnn_baselines/runs.csv", "results/mnist1d_cnn_hnet/runs.csv", "results/mnist1d_cnn_hnet_hypercl/runs.csv", "results/mnist1d_cnn_balance/runs.csv",
                 "results/main_llm/runs.csv", "results/mnist1d_cnn_freeze/runs.csv", "results/freeze_opus/runs.csv",
                 "results/freeze_opus_wbonly/runs.csv", "results/freeze_random_edit/runs.csv"]
C7_COMPARATOR = {"last": "cma_es K=25", "head": "bias_calib K=25"}      # fixed in the README before the episodes
OPUS25 = "LLM C2 claude-opus-5-5 K=25"
OPUS25_WB = "LLM C2 claude-opus-5-5 K=25, W_B only"


def regime_assets(out_dir, seeds=(0, 1, 2)):
    """C8: regime_table.md and fig_regimes.png: all-digit and harmonic accuracy vs. regime
    (full / last conv + head / head only), one line per method, Opus with per-seed points."""
    dfs = [pd.read_csv(p).assign(source=p) for p in REGIME_INPUTS if os.path.exists(p) and os.path.getsize(p) > 0]
    if not dfs:
        return
    df = pd.concat(dfs, ignore_index=True, sort=False)
    df = df[df.get("errors", pd.Series([""] * len(df))).fillna("") == ""] if "errors" in df else df
    df = add_stable_hnet_rows(df)
    df["freeze_regime"] = df["freeze_regime"].fillna("full") if "freeze_regime" in df else "full"
    df["perm"] = df["input_perm_control"].fillna(False).astype(bool) if "input_perm_control" in df else False
    df = df[(df["dataset"] == "mnist1d") & (~df["perm"]) & (df["data_seed"].isin(seeds))]
    df["label"] = df.apply(label, axis=1)
    df["harm"] = 2 * df["acc_old"] * df["acc_new"] / (df["acc_old"] + df["acc_new"] + 1e-12)
    want = ["joint", "er", "agem", "ewc λ=100", "HNET+ENT (authors' hypercl code)", STABLE_LABEL, "HNET+ENT (approx. reimpl., secondary)", "naive W_B", "weight_align", "bias_calib K=25",
            "splice_calibrate K=25", "interp_probe", "interp_harmonic K=25", "average", "cma_es K=25",
            "LLM C2 claude-opus-5-5 K=25", "LLM C2 claude-opus-5-5 K=25, W_B only", "probe-fitted head (ridge fit on the probe set)",
            "random edit (control)"]
    df = df[df["label"].isin(want)]
    ps = df.groupby(["label", "freeze_regime", "data_seed"], as_index=False)[["acc_old", "acc_new", "acc_all", "harm"]].mean()
    regs = ["full", "last", "head"]
    ceiling = {r: ps[(ps["label"] == "joint") & (ps["freeze_regime"] == r)]["acc_all"].mean() for r in regs}
    md = ["# Partial-freezing regimes (task B trains: full = all layers; last = conv3 + head; head = output layer only)", "",
          f"Seeds {', '.join('ds' + str(s) for s in seeds)}; frozen layers are taken from W_A for every method. "
          "Cells: all-digit accuracy (harmonic mean of old/new, post-hoc) [fraction of the regime's joint ceiling = all-digit / "
          "all-digit of joint training with the same layers frozen], mean over seeds.", "",
          "| method | " + " | ".join(f"{r} (ceiling {ceiling[r]:.3f})" for r in regs) + " |", "|---|" + "---|" * len(regs)]
    for l in want:
        cells = []
        for r in regs:
            g = ps[(ps["label"] == l) & (ps["freeze_regime"] == r)]
            cells.append((f"{g['acc_all'].mean():.3f} ({g['harm'].mean():.3f}) [{g['acc_all'].mean() / ceiling[r]:.2f}] n={len(g)}").replace("(nan)", "(--)") if len(g) else "--")
        if any(c != "--" for c in cells):
            md.append(f"| {l} | " + " | ".join(cells) + " |")
    # C7 outcome: pre-registered paired comparison per regime (README, "Partial-freezing regimes (C7)")
    md += ["", "## C7 outcome (pre-registered paired comparison, all-digit accuracy)", "",
           "Criterion: in each regime Opus K=25 succeeds if its mean paired difference against the regime's best no-training "
           "method (fixed before the episodes: last = CMA-ES K=25, head = bias calibration K=25) is positive. "
           "Differences per seed, mean ± 95 % t-interval over seeds.", ""]

    def series(lab, r):
        g = ps[(ps["label"] == lab) & (ps["freeze_regime"] == r)].set_index("data_seed")["acc_all"]
        return g.reindex(list(seeds))
    for r in ("last", "head"):
        o = series(OPUS25, r)
        if o.isna().all():
            md.append(f"- {r}: no Opus episodes yet"); continue
        for comp in (C7_COMPARATOR[r], "naive W_B", "joint"):
            c = series(comp, r)
            d = (o - c).dropna()
            if len(d) == 0:
                continue
            m, h = mean_ci(d)
            tag = ""
            if comp == C7_COMPARATOR[r]:
                tag = " -> **criterion met**" if (len(d) == len(seeds) and m > 0) else (" -> **criterion not met**" if len(d) == len(seeds) else " (incomplete)")
            md.append(f"- {r}: Opus K=25 minus {comp}: " + ", ".join(f"ds{s}: {v:+.3f}" for s, v in d.items()) + f"; mean {fmt(m, h)}{tag}")
        md.append(f"- {r}: Opus K=25 all-digit {o.mean():.3f} = {o.mean() / ceiling[r]:.2f} of the regime's joint ceiling ({ceiling[r]:.3f})")
    wb = series(OPUS25_WB, "head")
    if not wb.isna().all():
        md += ["", "### W_B-only ablation (head regime; the model sees only W_B and may edit only the output layer)", ""]
        for comp in (OPUS25, "weight_align", "bias_calib K=25", "probe-fitted head (ridge fit on the probe set)", "naive W_B"):
            c = series(comp, "head"); d = (wb - c).dropna()
            if len(d):
                m, h = mean_ci(d)
                md.append(f"- W_B-only Opus K=25 minus {comp}: " + ", ".join(f"ds{s}: {v:+.3f}" for s, v in d.items()) + f"; mean {fmt(m, h)}")
    md += ["", "## Per seed (old / new / all)", ""]
    for r in regs:
        md += [f"### regime {r}", "", "| method | " + " | ".join(f"ds{s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
        for l in want:
            g = ps[(ps["label"] == l) & (ps["freeze_regime"] == r)].set_index("data_seed")
            if len(g):
                md.append(f"| {l} | " + " | ".join(f"{g.loc[s, 'acc_old']:.3f} / {g.loc[s, 'acc_new']:.3f} / {g.loc[s, 'acc_all']:.3f}" if s in g.index else "--" for s in seeds) + " |")
        md.append("")
    open(os.path.join(out_dir, "regime_table.md"), "w").write("\n".join(md) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    palette = plt.cm.tab20(np.linspace(0, 1, len(want)))
    for ax, key, title in zip(axes, ("acc_all", "harm"), ("all-digit accuracy", "harmonic mean of old/new accuracy (post-hoc)")):
        for i, l in enumerate(want):
            ys, xs = [], []
            for j, r in enumerate(regs):
                g = ps[(ps["label"] == l) & (ps["freeze_regime"] == r)]
                if len(g):
                    xs.append(j); ys.append(g[key].mean())
                    if l.startswith("LLM"):
                        ax.scatter([j + 0.04 * (k - 1) for k in range(len(g))], g[key].values, color=CAT[1], s=22, zorder=5)
            if xs:
                ax.plot(xs, ys, marker="o" if not l.startswith("LLM") else "*", markersize=4 if not l.startswith("LLM") else 10,
                        color=CAT[1] if l.startswith("LLM") else palette[i], linewidth=1.8 if l.startswith("LLM") else 1.0,
                        label=l if key == "acc_all" else None)
        ax.set_xticks(range(len(regs))); ax.set_xticklabels(["full fine-tune", "last conv + head", "head only"])
        ax.set_title(title, fontsize=9, color=INK); ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6.5, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Merge under partial freezing of task-B training (seeds 0-2; Opus per-seed points)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1)); fig.savefig(os.path.join(out_dir, "fig_regimes.png")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=INPUTS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.results)
    print(f"{len(df)} rows loaded")
    block_a_table(a.out)
    if not df.empty:
        merge_table(df, a.out)
        fig_budget(df, a.out)
        cost_table(df, a.out)
        fig_controls(df, a.out)
        llm_examples(df, a.out)
    methods_notes(df, a.out)
    loop_assets(a.out)
    regime_assets(a.out)
    print("written to", a.out, ":", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
