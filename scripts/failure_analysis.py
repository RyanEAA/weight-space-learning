#!/usr/bin/env python
"""Failure analysis of LLM episodes from their transcripts (what it changed, what it assumed,
where its reasoning went wrong), written to report_assets/failure_analysis.md.

    .venv/bin/python scripts/failure_analysis.py results/pilot_opus [results/main_llm ...]

Per episode: outcome (old/new/all accuracy vs. W_B and vs. the best baseline), the sequence
of tool calls collapsed into phases (inspect / edit / evaluate / revert), which layers were
read and written and how much changed, the forward-pass accounting, the model's stated plan
and submit reason, and automatic checks of common wrong assumptions:
  * "head-only" assumption: edits confined to the output layer although the forgetting lives in
    the conv features (measured: W_B's old-class accuracy with the old head alone)
  * "interpolation" assumption: a 50/50 average of W_A and W_B (which the baselines show is
    below both endpoints in this setting)
  * probe over-fitting: probe accuracy after editing vs. test accuracy after editing
  * budget use: forward passes used vs. available; revert-to-start at the end
"""
from __future__ import annotations

import glob
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PHASE = {"describe_model": "inspect", "get_weights": "inspect", "weight_stats": "inspect",
         "set_weights": "edit", "add_low_rank": "edit", "blend_weights": "edit",
         "forward_pass": "evaluate", "checkpoint": "checkpoint", "revert": "revert", "submit": "submit"}


def wb_accuracy(row, baseline_csvs=("results/mnist1d_cnn_baselines/runs.csv", "results/controls_perm/runs.csv")):
    """(old, new, all) test accuracy of W_B for this run's seeds and control setting, from the
    naive_ws run of the baseline sweep (the LLM's R row 1 is AFTER editing)."""
    for p in baseline_csvs:
        if not os.path.exists(p):
            continue
        b = pd.read_csv(p)
        m = b[(b["method"] == "naive_ws") & (b["data_seed"] == row["data_seed"]) & (b["model_seed"] == row["model_seed"])
              & (b["input_perm_control"].fillna(False).astype(bool) == bool(row.get("input_perm_control", False)))]
        if len(m):
            r = m.iloc[0]
            return float(r["acc_old"]), float(r["acc_new"]), float(r["acc_all"])
    return float("nan"), float("nan"), float("nan")


def collapse(calls):
    """['inspect','inspect','edit',...] -> 'inspect x3 -> edit x1 -> evaluate x1 -> ...'"""
    out = []
    for c in calls:
        ph = PHASE.get(c, c)
        if out and out[-1][0] == ph:
            out[-1][1] += 1
        else:
            out.append([ph, 1])
    return " -> ".join(f"{p} x{n}" for p, n in out)


def analyse_episode(path, row):
    calls, layers_read, layers_written, texts, errors = [], {}, {}, [], 0
    fwd_calls = 0
    submit_reason = ""
    sandbox_codes = []
    conv_compared = False          # read conv weights of BOTH old and new (or sandbox code touching both)
    old_head_realigned = False     # wrote the old-class columns/biases of the head (cols 0-4)
    sb_forward = sb_fitting = sb_data_literals = sb_ckpt_storage = sb_synth = False   # sandbox-usage flags
    sb_literal_numbers = 0
    for line in open(path):
        e = json.loads(line)
        if e["kind"] == "server_tool_log" or e["kind"] == "tool_call":
            en = e["entry"] if e["kind"] == "server_tool_log" else e
            name, inp = en["name"], en.get("input") or {}
            calls.append(name)
            errors += int(bool(en.get("error")))
            if name in ("get_weights", "weight_stats") and inp.get("layer"):
                key = f"{inp.get('model', 'working')}.{inp['layer']}"
                layers_read[key] = layers_read.get(key, 0) + 1
            if name in ("set_weights", "add_low_rank", "blend_weights") and inp.get("layer"):
                layers_written[inp["layer"]] = layers_written.get(inp["layer"], 0) + 1
            if name == "forward_pass":
                fwd_calls += 1
            if name == "run_python":
                sandbox_codes.append(str(inp.get("code", "")))
                c = str(inp.get("code", ""))
                import re as _re
                if _re.search(r"def (conv1d|fwd|feat|forward|lg|logits)\(", c) or "einsum" in c and "stride" in c:
                    sb_forward = True                       # re-implemented the network's forward pass
                if _re.search(r"\b(grad|lr|adam|backprop|momentum|step)\b", c, _re.I) and _re.search(r"for .* in range\(", c):
                    sb_fitting = True                       # iterative optimisation written by hand
                nums = len(_re.findall(r"-?\d+\.\d+", c))
                sb_literal_numbers = max(sb_literal_numbers, nums)
                if nums > 200:
                    sb_data_literals = True                 # probe inputs / activations typed in as literals
                if "checkpoints[" in c and _re.search(r"reshape\(\s*\d+\s*,\s*40\s*\)", c):
                    sb_ckpt_storage = True                  # data parked in checkpoint weight slots
                if _re.search(r"(template|shear|mnist.?1d|synthetic|generator|make_dataset)", c, _re.I):
                    sb_synth = True                         # synthesised inputs from prior knowledge of the dataset
                if "old[" in c and ("conv" in c) and ("new[" in c or "working[" in c):
                    conv_compared = True
                if "head" in c and ("working[" in c) and any(x in c for x in (":5]", ":, :5", "0:5", "[:, c]", "for c in")):
                    old_head_realigned = True
            if name in ("set_weights", "add_low_rank", "blend_weights") and inp.get("layer") in ("head.W", "head.b", "W2", "b2"):
                cs, ce = inp.get("col_start"), inp.get("col_end")
                rs, re_ = inp.get("row_start"), inp.get("row_end")
                if inp["layer"] in ("head.W", "W2"):
                    if cs is None or int(cs) < 5:
                        old_head_realigned = True
                else:
                    if rs is None or int(rs) < 5:
                        old_head_realigned = True
        elif e["kind"] == "cli_event" and e["event"].get("type") == "assistant":
            for b in e["event"]["message"]["content"]:
                if b.get("type") == "text" and len(b["text"].strip()) > 40:
                    texts.append(b["text"].strip())
        elif e["kind"] == "response":
            for b in e.get("content", []):
                if b.get("type") == "text" and len(b["text"].strip()) > 40:
                    texts.append(b["text"].strip())
        elif e["kind"] == "episode_end":
            submit_reason = e["stats"].get("submit_reason", "")
    conv_read = {k.split(".", 1)[1] for k in layers_read if "conv" in k}
    if any(k.startswith("old.conv") for k in layers_read) and any(k.startswith(("new.conv", "working.conv")) for k in layers_read):
        conv_compared = True
    head_only = bool(layers_written) and all(k.startswith("head") or k in ("W2", "b2") for k in layers_written)
    reverted_to_start = calls and calls[-2:-1] == ["revert"] and row.get("mean_frac_changed", 1) < 1e-6
    checks = {
        "edited only the output layer": head_only,
        "touched conv/feature layers": any(not (k.startswith("head") or k in ("W2", "b2")) for k in layers_written),
        "ended with revert to W_B (no change submitted)": bool(reverted_to_start) or row.get("mean_frac_changed", 1) < 1e-6,
        "used all forward passes": (row.get("forward_budget", 0) > 0 and row.get("sum_forward_passes", 0) >= row.get("forward_budget", 0)),
        "probe acc after > test acc after (over-fit to probe)": (row.get("mean_probe_acc_after", 0) - row.get("acc_all", 0)) > 0.1,
        "improved over W_B on all digits": row.get("acc_all", 0) > wb_accuracy(row)[2],
        "compared W_A/W_B conv weights": conv_compared,
        "re-aligned the old-class head (cols 0-4)": old_head_realigned,
        "used the sandbox": bool(sandbox_codes),
        "sandbox: re-implemented the forward pass": sb_forward,
        "sandbox: hand-written gradient/optimiser loop (fitting)": sb_fitting,
        "sandbox: typed data/activations in as literals (>200 numbers in one call)": sb_data_literals,
        "sandbox: used checkpoint slots to store data": sb_ckpt_storage,
        "sandbox: synthesised data from prior knowledge of the MNIST-1D generator": sb_synth,
    }
    return {"calls": calls, "phases": collapse(calls), "layers_read": layers_read, "layers_written": layers_written,
            "errors": errors, "texts": texts, "submit_reason": submit_reason, "checks": checks, "fwd_calls": fwd_calls,
            "sandbox_codes": sandbox_codes}


def main():
    dirs = sys.argv[1:] or ["results/pilot_opus"]
    md = ["# LLM failure analysis (auto-extracted from transcripts)", "",
          "Ground truth for this setting (5 seeds): W_B scores 0.00 on digits 0-4; even with the old-class head restored "
          "or an oracle head calibration the old digits stay below 0.03, because fine-tuning rewrote the conv features. "
          "Plain averaging reaches 0.40, naive W_B 0.47, CMA-ES (K=25) 0.43, ER 0.58, HNET+ENT 0.66, joint 0.88.", ""]
    rows = []
    for d in dirs:
        csv = os.path.join(d, "runs.csv")
        if not os.path.exists(csv):
            continue
        df = pd.read_csv(csv)
        df = df[df["method"] == "llm"]
        for _, r in df.iterrows():
            files = sorted(glob.glob(os.path.join(d, "episodes", r["run_id"] + "_task*.jsonl")))
            if not files:
                continue
            a = analyse_episode(files[0], r)
            cond = "one-shot (K=0)" if r["llm.condition"] == "C1" else f"with feedback (K={int(r['forward_budget'])})"
            if str(r.get("llm.sandbox", "")).lower() == "true":
                cond += " + sandbox, weights-only" if str(r.get("llm.sandbox_strict", "")).lower() == "true" else " + sandbox (fitting possible)"
            if str(r.get("llm.informed", "")).lower() == "true":
                cond += " + informed prompt"
            if str(r.get("llm.wb_only", "")).lower() == "true":
                cond += ", W_B only"
            reg = r.get("freeze_regime", "full")
            if isinstance(reg, str) and reg != "full":
                cond += f", freezing regime '{reg}' (task B trained {'conv3 + head' if reg == 'last' else 'head'} only; edits restricted to it)"
            wb_old, wb_new, wb_all = wb_accuracy(r)
            rows.append({"episode": r["run_id"], "condition": cond, "repeat": int(r.get("repeat", 0) or 0),
                         "acc_old": r["acc_old"], "acc_new": r["acc_new"], "acc_all": r["acc_all"], "wb_all": wb_all,
                         "tool_calls": int(r.get("sum_tool_calls", 0)), "fwd": int(r.get("sum_forward_passes", 0)),
                         "frac_changed": r.get("mean_frac_changed", float("nan")), "rel_change": r.get("mean_rel_change", float("nan")),
                         "nominal_usd": r.get("sum_cost_usd", float("nan")), "wall_s": r.get("sum_wall_time_s", float("nan")),
                         **{f"check:{k}": v for k, v in a["checks"].items()}})
            md += [f"## {cond}, repeat {int(r.get('repeat', 0) or 0)} ({r['llm.model']}, effort {r['llm.effort']})", "",
                   f"Outcome: old {r['acc_old']:.3f} / new {r['acc_new']:.3f} / all {r['acc_all']:.3f} "
                   f"(W_B before editing: {wb_old:.3f} / {wb_new:.3f} / {wb_all:.3f}; W_A old: {r['R_0_0']:.3f}). "
                   f"{int(r.get('sum_tool_calls', 0))} tool calls, {a['errors']} tool errors, "
                   f"{int(r.get('sum_forward_passes', 0))}/{int(r['forward_budget'])} forward passes, "
                   f"{100 * r.get('mean_frac_changed', 0):.1f} % of weights changed (relative change {r.get('mean_rel_change', 0):.3f}), "
                   f"probe accuracy {r.get('mean_probe_acc_start', float('nan')):.2f} -> {r.get('mean_probe_acc_after', float('nan')):.2f}, "
                   f"nominal ${r.get('sum_cost_usd', 0):.2f}, {r.get('sum_wall_time_s', 0):.0f} s.", "",
                   f"Phases: {a['phases']}", "",
                   f"Layers read: {a['layers_read']}", "", f"Layers written: {a['layers_written']}", "",
                   "Checks: " + "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in a["checks"].items()), ""]
            for q in a["texts"][:4]:
                md.append("> " + textwrap.shorten(q.replace("\n", " "), 700))
                md.append("")
            for i, c in enumerate(a["sandbox_codes"][:6]):
                md += [f"Sandbox call {i + 1}:", "", "```python", c.strip()[:1200], "```", ""]
            if a["submit_reason"]:
                md += [f"Submit reason: {textwrap.shorten(a['submit_reason'], 900)}", ""]
    os.makedirs("report_assets", exist_ok=True)
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv("report_assets/failure_analysis.csv", index=False)
        md.insert(4, "## Summary\n\n" + t.drop(columns=["episode"]).round(3).to_markdown(index=False) + "\n")
    open("report_assets/failure_analysis.md", "w").write("\n".join(md) + "\n")
    print(open("report_assets/failure_analysis.md").read()[:6000])


if __name__ == "__main__":
    main()
