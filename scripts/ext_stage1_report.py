#!/usr/bin/env python
"""Extension stage 1 gate report -> results/ext_arch_datasets/stage1/stage1_summary.md
(datasets and splits, size-search summary, chosen architectures with exact layer shapes and counts,
joint test accuracy over 5 seeds, W_A and naive W_B old / new / all accuracy)."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ext_arch_search import BAR, CAP, CONFIRM_SEEDS, DATASETS, EXT_SYNTHETIC, LRS, SEARCH_SEEDS, scenario  # noqa: E402
from wsl.data import SYNTHETIC_DEFAULTS  # noqa: E402
from wsl.metrics import mean_ci  # noqa: E402
from wsl.model import init_params, param_counts  # noqa: E402

OUT = "results/ext_arch_datasets/stage1"
NAMES = {"mnist1d": "MNIST-1D", "synthetic": "Synthetic", "sklearn_digits": "sklearn Digits",
         "fashion7": "Fashion-MNIST 7x7", "fashion14": "Fashion-MNIST 14x14"}


def ci(v):
    m, h = mean_ci(np.asarray(v, float))
    return f"{m:.3f} ± {h:.3f}"


# Stage 1 gate decisions (user, 2026-12-04). 0.92 is a reporting threshold from now on: every cell of the
# grid is run and the ones below it are labelled in every table and figure.
DECISIONS = [
    "**MNIST-1D MLP**: kept as a labelled below-bar cell (0.687). Run in every experiment, including the loop, "
    "but excluded from the architecture criterion. No extra data, no dataset change.",
    "**Synthetic CNN**: the pre-chosen 2,986-weight CNN is kept, labelled below bar (0.897). No switch to a larger "
    "CNN, because that choice would be informed by the test set.",
    "**Fashion-MNIST**: 14x14 is kept with both families labelled below bar (CNN 0.892, MLP 0.881). The cap is not "
    "raised and 28x28 is not used; the 7x7 rows below are search history only and are not used later.",
    "**Bar**: 0.92 becomes a reporting threshold; every cell is run and cells below it carry the label "
    "'below 0.92' in every table and figure.",
]
GRID_DATASETS = ("mnist1d", "sklearn_digits", "synthetic", "fashion14")     # fashion7: not used after stage 1


def status(dkey, passes):
    if dkey not in GRID_DATASETS:
        return "not used (14x14 kept)"
    return "**>= 0.92**" if passes else "**below 0.92** (kept, labelled)"


def main():
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    conf = pd.read_csv(os.path.join(OUT, "confirm_per_seed.csv"))
    summ = pd.read_csv(os.path.join(OUT, "search_summary.csv"))
    md = ["# Extension, stage 1: architectures (no LLM)", "",
          f"Selection on **validation** accuracy only (mean over search seeds {SEARCH_SEEDS}); the test set was evaluated "
          f"only in the confirmation run of the chosen configurations (seeds {CONFIRM_SEEDS}, data seed k with model seed k+10). "
          f"Bar: mean joint accuracy >= {BAR:.2f} (all 10 classes, trained jointly from scratch); cap {CAP:,} trainable weights. "
          f"Training: Adam, batch 64, learning rate in {LRS}, epochs from a per-dataset candidate list; one setting per "
          "dataset x family, frozen for every later method.", ""]
    md += ["## Stage 1 gate decisions (2026-12-04)", ""] + [f"- {d}" for d in DECISIONS] + [""]
    # datasets
    md += ["## Datasets and splits", "", "| dataset | input to the model | train | val | test | split |", "|---|---|---|---|---|---|"]
    for dkey in DATASETS:
        if dkey not in sel:
            continue
        sc = scenario(dkey, 0)
        n = lambda a: sum(len(getattr(t, a)) for t in sc.tasks)
        md.append(f"| {NAMES[dkey]} | {sc.n_inputs} values | {n('x_train'):,} | {n('x_val'):,} | {n('x_test'):,} | {sc.notes.split('; ', 1)[1]} |")
    md += ["", "Synthetic generator (sklearn `make_classification`): "
           + ", ".join(f"`{k}={v}`" for k, v in {**SYNTHETIC_DEFAULTS, **EXT_SYNTHETIC}.items())
           + ". `class_sep` and `n_informative` were chosen on validation accuracy from the grid {2.0, 2.5, 3.0} x {10, 20} "
           "as the hardest setting at which the largest MLP and CNN under the cap both clear 0.92 with margin "
           "(`synthetic_feasibility.csv`); the first setting tried (class_sep 1.5, n_informative 20) capped at 0.86 (MLP) / 0.81 (CNN). "
           "Inputs are standardised with one global mean / std of the training split (as in the main experiment).", ""]
    # chosen
    md += ["## Chosen architectures", "",
           "| dataset | family | architecture | layer shapes | weights | lr | epochs | val (search) | **joint test, 5 seeds** | status |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for dkey, v in sel.items():
        for fam, c in sorted(v["chosen"].items()):
            spec = json.loads(c["spec"]) if isinstance(c["spec"], str) and c["spec"] != "null" else None
            p = init_params(DATASETS[dkey][2], int(c["width"]), 10, 0, c["arch"], spec=spec)
            shapes = ", ".join(f"{k} {tuple(a.shape)}" for k, a in p.items() if not (k.startswith("b") or k.endswith(".b")))
            g = conf[(conf["dataset"] == dkey) & (conf["label"] == c["label"])]
            jt = g["joint_test"].mean()
            md.append(f"| {NAMES[dkey]} | {fam.upper()} | {c['label']} | {shapes} + biases | {sum(param_counts(p).values()):,} | {c['lr']:g} | "
                      f"{int(c['epochs'])} | {c['val']:.3f} | {ci(g['joint_test'])} | {status(dkey, jt >= BAR and c['passes_val'])} |")
        if v["matching_note"]:
            md.append(f"| | | *{v['matching_note']}* | | | | | | | |")
    ref = conf[conf["row"].str.startswith("reference")]
    if len(ref):
        md.append(f"| MNIST-1D | reference | existing 3k CNN, lr 0.002, 60 epochs (labelled reference only) | conv 16/16/16, k 5/5/3 | 2,986 | 0.002 | 60 | -- | {ci(ref['joint_test'])} | -- |")
    # validation -> test drop
    md += ["", "## Validation-to-test drop", "",
           "Mean joint accuracy on the search validation split (seeds 0-2) vs. on test (seeds 0-4) of the chosen configurations. "
           "Both Synthetic families drop by about 3 points, which suggests the fixed Synthetic test split is harder than "
           "its validation split; the Synthetic CNN crosses the bar on validation (0.924) but not on test (0.897).", "",
           "| dataset | family | val (search) | joint val (confirm, 5 seeds) | joint test (5 seeds) | test - val (search) |",
           "|---|---|---|---|---|---|"]
    for dkey, v in sel.items():
        if dkey not in GRID_DATASETS:
            continue
        for fam, c in sorted(v["chosen"].items()):
            g = conf[(conf["dataset"] == dkey) & (conf["label"] == c["label"])]
            md.append(f"| {NAMES[dkey]} | {fam.upper()} | {c['val']:.3f} | {g['joint_val'].mean():.3f} | {g['joint_test'].mean():.3f} | "
                      f"{g['joint_test'].mean() - c['val']:+.3f} |")
    gap = os.path.join(OUT, "cnn_gap.md")
    if os.path.exists(gap):
        md += ["", "## Why the new MNIST-1D CNN reaches 0.927 and the 3k reference 0.835 (same split)", "",
               "The two rows are the **same architecture** (cnn1d 16/16/16, kernels 5/5/3, stride 2, 2,986 weights), the same "
               "initialisation, optimiser (Adam, batch 64) and data; neither uses augmentation. They differ only in the training "
               "settings: the reference keeps the main experiment's lr 0.002 / 60 epochs, the extension chose lr 0.01 / 100 epochs "
               "on validation. Crossing the factors (`scripts/ext_cnn_gap.py`, diagnostic run after selection):", ""]
        md += [l for l in open(gap).read().splitlines() if l.startswith("|")]
        md += ["", "- **Learning rate** explains most of the gap: lr 0.01 instead of 0.002 adds about 7 points at 60 epochs (0.835 -> 0.907).",
               "- **Epochs** add about 2 points at either learning rate (60 -> 100).",
               "- **Split** (15 % of train held out for validation) costs about 2 points at the old settings (0.856 -> 0.835) and nothing "
               "at the new ones (0.921 vs. 0.927).",
               "- **Architecture and augmentation** play no part (identical architecture, no augmentation in either).",
               "- Implication, noted but not acted on: the main experiment's CNN (lr 0.002, 60 epochs) was under-trained relative to "
               "what this architecture can reach. Old results are unchanged and stay as they are."]
    # W_A / W_B
    md += ["", "## W_A and naive W_B (test accuracy, mean ± 95 % CI over 5 seeds)", "",
           "W_A = trained on task A (classes 0-4) from the same initialisation; W_B = W_A fine-tuned on task B (5-9), "
           "all layers, same settings. 'old' = classes 0-4, 'new' = 5-9, 'all' = all ten (class-incremental: arg-max over 10 outputs).", "",
           "| dataset | row | architecture | W_A old | W_A all | W_B old | W_B new | W_B all |", "|---|---|---|---|---|---|---|---|"]
    for (dkey, row, lab), g in conf.groupby(["dataset", "row", "label"], sort=False):
        md.append(f"| {NAMES[dkey]} | {row} | {lab} | {ci(g['wa_old'])} | {ci(g['wa_all'])} | {ci(g['wb_old'])} | {ci(g['wb_new'])} | {ci(g['wb_all'])} |")
    # search overview
    md += ["", "## Size search (validation; best learning rate and epochs per size)", "",
           "Full per-run curves: `search_runs.csv`; per-size summary: `search_summary.csv`.", ""]
    for dkey in sel:
        g = summ[summ["dataset"] == dkey].sort_values(["family", "n_params"])
        md.append(f"**{NAMES[dkey]}**: " + "; ".join(f"{r.label} ({r.n_params:,} w) {r.val:.3f}" for r in g.itertuples()))
        md.append("")
    open(os.path.join(OUT, "stage1_summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
