#!/usr/bin/env python
"""Extension stage 2: cost estimate for every later stage (3 seeds, Amendment 1).

Inputs
  * the mock dry-runs (no API calls) of configs/ext_merge_opus.yaml, ext_merge_opus_budget.yaml and
    ext_loop_opus.yaml: they push every cell through the real harness (prompt, tool list, weight dumps,
    tool calls, loop check-ins) and record the measured prompt sizes and the training wall-clock;
  * the measured cost and wall-clock of the 27 real Opus 5.5 episodes on the 2,986-weight MNIST-1D CNN
    (pilot, main, informed, C7), the only real calibration available.

Model (stated in the output): nominal $ per merge episode = the measured mean for the same condition /
regime on the 3k CNN, plus, in the 'high' column, the extra cost of reading every editable layer of the
three models (old, new, working) once at the cell's size (cache write once, then cache reads on half of
~75 turns). Loop runs: one harness session per check-in, each priced like a K=0 merge episode ('high')
or half of one ('low'). Stage 3 (no LLM): CPU minutes from the dry-run's training wall-clock per cell
times per-method multipliers.

    .venv/bin/python scripts/ext_stage2_estimate.py
Writes results/ext_arch_datasets/stage2/stage2_estimate.md and .csv.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wsl.ext_cells import CELLS, SEEDS, label  # noqa: E402
from wsl.freeze import trainable_layers  # noqa: E402
from wsl.llm.client import PRICING, estimate_tokens  # noqa: E402
from wsl.llm.prompts import weights_to_text  # noqa: E402
from wsl.model import init_params  # noqa: E402

OUT = "results/ext_arch_datasets/stage2"
DR = "results/ext_arch_datasets"
REF_WEIGHT_TOKENS = None
_, _, PW, PR = PRICING["claude-opus-5-5"]
LATER_TURNS = 35                      # half of the ~75 turns of a measured K=25 episode
N_IN = {"mnist1d": 40, "sklearn_digits": 64, "synthetic": 40, "fashion_mnist": 196}


def measured():
    """Real Opus episodes on the 3k CNN: mean / max nominal $ and minutes per condition."""
    rows = []
    for f in ("pilot_opus", "main_llm", "informed_opus", "freeze_opus"):
        d = pd.read_csv(f"results/{f}/runs.csv")
        d = d[d["method"] == "llm"]
        reg = d["freeze_regime"] if "freeze_regime" in d else "full"
        rows.append(pd.DataFrame({"K": d["forward_budget"], "regime": reg, "usd": d["sum_cost_usd"],
                                  "min": d["sum_wall_time_s"] / 60, "turns": d["sum_n_turns"], "src": f}))
    m = pd.concat(rows).fillna({"regime": "full"})
    return m.groupby(["regime", "K"]).agg(n=("usd", "size"), usd=("usd", "mean"), usd_max=("usd", "max"),
                                          min=("min", "mean"), min_max=("min", "max"), turns=("turns", "mean"))


def weight_tokens(cell, regime):
    c = CELLS[cell]
    p = init_params(N_IN[c["dataset"]] if c["dataset"] != "fashion_mnist" else 196, c["width"], 10, 10, c["arch"],
                    spec=c["arch_spec"])
    keep = trainable_layers(regime, list(p))
    return estimate_tokens(weights_to_text(p)), estimate_tokens(weights_to_text({k: p[k] for k in keep})), \
        sum(p[k].size for k in keep)


def main():
    os.makedirs(OUT, exist_ok=True)
    meas = measured()
    p_ref = init_params(40, 16, 10, 10, "cnn1d")
    ref_tok = estimate_tokens(weights_to_text(p_ref))
    dm = pd.read_csv(f"{DR}/merge_opus_dryrun/runs.csv")
    db = pd.read_csv(f"{DR}/merge_opus_dryrun/runs.csv") if False else None
    dl = pd.read_csv(f"{DR}/loop_opus_dryrun/runs.csv")
    errs = int(dm["errors"].notna().sum() + dl.get("errors", pd.Series(dtype=str)).notna().sum())

    def ep_cost(cell, regime, K):
        key = (regime, K)
        base = meas.loc[key]
        tok_all, tok_edit, n_edit = weight_tokens(cell, regime)
        ref_edit = weight_tokens("mnist1d/cnn", regime)[1]
        extra_tok = max(0, tok_edit - ref_edit) * 3                    # old, new, working
        extra_usd = extra_tok * (PW + LATER_TURNS * PR) / 1e6
        extra_calls = int(np.ceil(max(0, n_edit - 2986) * 3 / 2500))   # get_weights returns <= 2,500 numbers
        return {"usd_low": base["usd"], "usd_high": base["usd"] + extra_usd, "usd_worst": base["usd_max"] + extra_usd,
                "min_low": base["min"], "min_high": base["min"] + extra_calls * 0.25, "min_worst": base["min_max"] + extra_calls * 0.25,
                "weights_tokens_per_model": tok_all, "editable_weights": n_edit, "extra_read_calls": extra_calls}

    rows = []
    for cell in CELLS:
        for regime in ("full", "last", "head"):
            rows.append({"stage": "6" if cell != "mnist1d/mlp" else "5", "kind": "merge K=25", "cell": label(cell),
                         "regime": regime, "episodes": len(SEEDS), **ep_cost(cell, regime, 25)})
    for K in (0, 10):
        rows.append({"stage": "5", "kind": f"merge K={K}", "cell": label("mnist1d/mlp"), "regime": "full",
                     "episodes": len(SEEDS), **ep_cost("mnist1d/mlp", "full", K)})
    k0 = meas.loc[("full", 0)]
    n_ck = 7
    for cell in ("mnist1d/mlp", "sklearn_digits/mlp", "synthetic/mlp", "fashion14/mlp"):
        e = ep_cost(cell, "full", 0)
        rows.append({"stage": "6" if cell != "mnist1d/mlp" else "5", "kind": "loop (7 check-ins, K=25 total)",
                     "cell": label(cell), "regime": "full", "episodes": len(SEEDS),
                     "usd_low": n_ck * k0["usd"] / 2, "usd_high": n_ck * k0["usd"] + (e["usd_high"] - k0["usd"]),
                     "usd_worst": n_ck * k0["usd_max"] + (e["usd_high"] - k0["usd"]),
                     "min_low": n_ck * k0["min"] / 2, "min_high": n_ck * k0["min"] + e["extra_read_calls"] * 0.25,
                     "min_worst": n_ck * k0["min_max"], "weights_tokens_per_model": e["weights_tokens_per_model"],
                     "editable_weights": e["editable_weights"], "extra_read_calls": e["extra_read_calls"]})
    est = pd.DataFrame(rows)
    for c in ("usd_low", "usd_high", "usd_worst", "min_low", "min_high"):
        est[c + "_total"] = est[c] * est["episodes"]
    est.to_csv(os.path.join(OUT, "stage2_estimate.csv"), index=False)

    # stage 3: CPU time from the dry-run's training wall-clock (W_A + W_B per run, 8 parallel workers)
    dm["cell"] = dm["ext_cell"]
    unit = dm.groupby("cell")["wall_time_total_s"].median()
    mult = {"naive": 1, "joint": 1.6, "ewc": 1.3, "si": 1.3, "lwf": 1.3, "er": 1.5, "agem": 1.8, "naive_ws": 1,
            "interp_probe": 1, "weight_align": 1, "probe_head": 1, "bias_calib": 1, "splice_calibrate": 1,
            "cma_es": 1.1, "random_search": 1.1, "hnet_ent": 3, "hnet_hypercl": 3}
    per_cell = {c: unit.get(c, np.nan) * (3 * sum(v for k, v in mult.items() if k not in ("hnet_ent", "hnet_hypercl"))
                                          + 2 * mult["hnet_ent"] + mult["hnet_hypercl"]) for c in CELLS}
    merge_cpu_h = sum(per_cell.values()) * len(SEEDS) / 3600
    loop_unit = {c: unit.get(c, np.nan) / 2 for c in CELLS if c.endswith("mlp")}      # one training (task B)
    loop_cpu_h = sum(v * (5 + 12) for v in loop_unit.values()) * len(SEEDS) / 3600 * 1.3

    md = ["# Extension, stage 2: cost estimate (3 seeds: 0, 1, 2)", "",
          "No API call was made. The dry-runs (mock backend) pushed every cell through the real harness: "
          f"{len(dm)} merge episodes and {len(dl)} loop runs (7 check-ins each) completed with {errs} errors "
          "(prompt, tool list, weight dumps, tool calls, check-in schedule, total budget). The mock's own token counts "
          "describe its fixed 8-call policy, not Opus, so the dollar figures below are calibrated on the 27 real Opus "
          "episodes on the 2,986-weight MNIST-1D CNN instead.", "",
          "## Calibration: measured Opus 5.5 episodes on the 3k CNN (claude-cli, effort high, nominal $)", "",
          "| regime | K | episodes | mean $ | max $ | mean min | max min | mean turns |", "|---|---|---|---|---|---|---|---|"]
    for (reg, K), r in meas.iterrows():
        md.append(f"| {reg} | {int(K)} | {int(r.n)} | {r.usd:.2f} | {r.usd_max:.2f} | {r["min"]:.1f} | {r.min_max:.1f} | {r.turns:.0f} |")
    md += ["", "## Per-episode estimate by cell", "",
           "low = measured mean for the condition; high = low + reading every editable layer of old, new and working once "
           f"at this cell's size (cache write ${PW}/M, then cache reads ${PR}/M on ~{LATER_TURNS} later turns; +15 s per extra "
           "get_weights call, which returns at most 2,500 numbers); worst = measured maximum + the same reading cost.", "",
           "| stage | kind | cell | regime | seeds | weights in dump (tokens/model) | editable weights | $ low / high / worst | min low / high / worst |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in est.itertuples():
        md.append(f"| {r.stage} | {r.kind} | {r.cell} | {r.regime} | {r.episodes} | {r.weights_tokens_per_model:,} | {r.editable_weights:,} | "
                  f"{r.usd_low:.2f} / {r.usd_high:.2f} / {r.usd_worst:.2f} | {r.min_low:.0f} / {r.min_high:.0f} / {r.min_worst:.0f} |")
    md += ["", "## Totals per stage", "", "| stage | what | Opus episodes (loop runs) | nominal $ low - high | hours low - high |", "|---|---|---|---|---|"]
    def tot(mask):
        g = est[mask]
        return int(g["episodes"].sum()), g["usd_low_total"].sum(), g["usd_high_total"].sum(), g["min_low_total"].sum() / 60, g["min_high_total"].sum() / 60
    st3 = f"CPU only: merge baselines ~{merge_cpu_h:.1f} CPU-h (~{merge_cpu_h / 8:.1f} h on 8 workers), loop controllers ~{loop_cpu_h:.1f} CPU-h, linear probes < 0.1 h"
    md.append(f"| 3 | all non-LLM merge baselines (1,152 runs), loop controllers (204 runs), linear probes | 0 | $0 | {st3} |")
    pm = est[(est["kind"] == "merge K=25") & (est["cell"] == label("mnist1d/mlp")) & (est["regime"] == "full")].iloc[0]
    pl = est[(est["kind"].str.startswith("loop")) & (est["cell"] == label("mnist1d/mlp"))].iloc[0]
    md.append(f"| 4 | pilots: 1 merge (MNIST-1D MLP, full, seed 0) + 1 loop (MNIST-1D MLP, seed 0) | 1 (1) | "
              f"{pm.usd_low + pl.usd_low:.0f} - {pm.usd_high + pl.usd_high:.0f} | {(pm.min_low + pl.min_low) / 60:.1f} - {(pm.min_high + pl.min_high) / 60:.1f} |")
    n, a, b, c, d = tot(est["stage"] == "5")
    md.append(f"| 5 | MNIST-1D MLP: merge 3 regimes x K=25 + K=0/10 full, loop | {n - 3} ({3}) | {a:.0f} - {b:.0f} | {c:.1f} - {d:.1f} |")
    for ds, name in (("sklearn_digits", "sklearn Digits"), ("synthetic", "Synthetic"), ("fashion14", "Fashion-MNIST 14x14"), ("mnist1d/cnn", "MNIST-1D CNN (new 0.927 CNN)")):
        mask = (est["stage"] == "6") & est["cell"].str.startswith(ds)
        n, a, b, c, d = tot(mask)
        nl = int(est[mask & est["kind"].str.startswith("loop")]["episodes"].sum())
        md.append(f"| 6 | {name} | {n - nl} ({nl}) | {a:.0f} - {b:.0f} | {c:.1f} - {d:.1f} |")
    n, a, b, c, d = tot(est["stage"].isin(["5", "6"]))
    md.append(f"| **4-6** | **everything** (pilot episodes reused as seed 0 of stage 5 if the harness is unchanged) | "
              f"**{int(est[~est['kind'].str.startswith('loop')]['episodes'].sum())} ({int(est[est['kind'].str.startswith('loop')]['episodes'].sum())})** | "
              f"**{a:.0f} - {b:.0f}** | **{c:.1f} - {d:.1f}** |")
    open(os.path.join(OUT, "stage2_estimate.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
