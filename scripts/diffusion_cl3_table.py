#!/usr/bin/env python
"""Split MNIST CL3 comparison table with stored memory -> results/diffusion/stage3/cl3_memory_table.md (+ .csv).

Rows from ../split_mnist_classification.csv (made by cl_diffusion.summarize) plus the diffusion-classifier rule on
A-diff and A-per-task (runs/split_mnist/seed*/{a_diff_r2,a_per_task}/dc.json, `run_b2 --dc-only`, 2026-12-20).
Stored floats are counted from the saved checkpoints (generators, match network) and from the baselines'
memory_floats; they are what a method keeps after task 5 to classify and to continue learning, without
temporaries (frozen copies during training, regulariser targets; see the notes under the table)."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wsl.metrics import mean_ci  # noqa: E402

D = "results/diffusion"
SEEDS = [0, 1, 2]
# stored floats (checkpoint counts, 2026-12-20)
SOLVER = 478_410                      # MLP 784-400-400-10
B_GEN = 875_361                       # frozen UNet backbone 756,385 + hypernetwork incl. 5 task embeddings 118,976
MATCH = 420_769
A_DIFF = 757_793
A_PER_TASK = 3_783_845                # 5 x 756,769
A_VAE = 996_048
HNET_ENT = 465_672                    # hypercl hypernetwork 465,192 + 5 task embeddings of 96


def baseline_mem(name):
    j = json.load(open(f"{D}/baselines/split_mnist/{name}_CL3_seed0.json"))
    return int(j["memory_floats"])


ROWS = [
    # label, source (method in classification csv, or ("dc", gen folder)), stored floats, breakdown
    ("HNET+ENT (authors' hypercl)", "hnet_hypercl", HNET_ENT, "hypernetwork 465,192 + task embeddings 480"),
    ("B-reg + diffusion-classifier rule", "diffusion_classifier_b_reg", B_GEN,
     "UNet backbone 756,385 + hypernetwork and embeddings 118,976"),
    ("B-reg + B2 (generate-and-compare)", "b2_b_reg", B_GEN + MATCH, "B generator 875,361 + match network 420,769"),
    ("A-diff + diffusion-classifier rule", ("dc", "a_diff_r2"), A_DIFF, "one class-conditional denoiser"),
    ("A-per-task + diffusion-classifier rule", ("dc", "a_per_task"), A_PER_TASK, "5 denoisers × 756,769"),
    ("B-reg replay → classifier", "replay_b_reg", B_GEN + SOLVER, "B generator 875,361 + solver 478,410"),
    ("A-diff replay → classifier", "replay_a_diff", A_DIFF + SOLVER, "denoiser 757,793 + solver 478,410"),
    ("A-VAE replay → classifier", "replay_a_vae", A_VAE + SOLVER, "VAE 996,048 + solver 478,410"),
    ("ER, buffer matched to B's hypernetwork (15 images/class)", "er_bmatch", None, "buffer {mem:,} + solver 478,410"),
    ("ER, buffer matched to one denoiser (96 images/class)", "er_amatch", None, "buffer {mem:,} + solver 478,410"),
    ("Joint (upper reference)", "joint", None, "all training data {mem:,} + solver 478,410"),
    ("Naive", "naive", SOLVER, "solver only"),
]
BASE_NAME = {"er_bmatch": "er_bmatch", "er_amatch": "er_amatch", "joint": "joint"}


def cl3(src, cls):
    if isinstance(src, tuple):
        vals = []
        for s in SEEDS:
            p = f"{D}/runs/split_mnist/seed{s}/{src[1]}/dc.json"
            vals.append(100 * json.load(open(p))["test"]["diffusion_classifier"]["CL3"] if os.path.exists(p) else np.nan)
        return vals
    g = cls[(cls["scenario"] == "CL3") & (cls["method"] == src)].set_index("seed")["ACC"]
    return [100 * g.get(s, np.nan) for s in SEEDS]


def main():
    cls = pd.read_csv(f"{D}/split_mnist_classification.csv")
    out, L = [], []
    L.append("# Split MNIST, CL3 final average accuracy (%) and stored memory, seeds 0–2")
    L.append("")
    L.append("Made by `python scripts/diffusion_cl3_table.py`. Mean ± 95 % t-interval over seeds (t = 4.30), then per-seed "
             "values. Stored floats = what the method keeps after task 5 to classify and to keep learning (see the notes).")
    L.append("")
    L.append("| method | CL3 mean ± CI | seed 0 | seed 1 | seed 2 | stored floats | of which |")
    L.append("|---|---|---|---|---|---|---|")
    for label, src, mem, parts in ROWS:
        v = cl3(src, cls)
        if mem is None:
            b = baseline_mem(BASE_NAME[src])
            mem, parts = b + SOLVER, parts.format(mem=b)
        ok = [x for x in v if not np.isnan(x)]
        if len(ok) == 3:
            m, h = mean_ci(np.asarray(ok))
            agg = f"{m:.1f} ± {h:.1f}"
        else:
            agg = "not run" if not ok else f"{np.mean(ok):.1f} (n={len(ok)})"
        L.append(f"| {label} | {agg} | " + " | ".join("—" if np.isnan(x) else f"{x:.1f}" for x in v)
                 + f" | {mem:,} | {parts} |")
        out.append({"method": label, **{f"seed{s}": x for s, x in zip(SEEDS, v)}, "stored_floats": mem})
    L.append("")
    L.append("Notes:")
    L.append("")
    L.append("* **Not counted (temporaries):** A-diff and A-VAE keep a frozen copy of the generator while training a task "
             "(757,793 / 996,048). B and HNET+ENT store regulariser targets for every earlier task while training the next one "
             "(B: 37,632 outputs per earlier task, 150,528 while training task 5; HNET+ENT: the generated solver weights per "
             "earlier task).")
    L.append("* **The 'B-matched' ER buffer was matched to the hypernetwork only (117,824 floats, design (ii) before the LoRA "
             "fallback), not to everything B stores.** B keeps 875,361 floats, which is closer to the denoiser-matched buffer "
             "(752,640).")
    L.append("* The diffusion-classifier rule stores nothing besides the generator. B2 adds the match network. The replay rows "
             "add the solver. Generator counts come from the saved `gen_task4.pt` checkpoints (identical across seeds); the ER "
             "and joint counts come from the baselines' `memory_floats`.")
    L.append("* The new A-side rows (`run_b2 --dc-only`, 2026-12-20) use B-reg's validation procedure: n_t ∈ {8, 16, 32}, chosen "
             "by CL3 on the same 2,000 validation inputs with the same seeds; 320 denoiser passes per test input at n_t = 32.")
    os.makedirs(f"{D}/stage3", exist_ok=True)
    open(f"{D}/stage3/cl3_memory_table.md", "w").write("\n".join(L) + "\n")
    pd.DataFrame(out).to_csv(f"{D}/stage3/cl3_memory_table.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
