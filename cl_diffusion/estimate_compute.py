#!/usr/bin/env python
"""Compute estimate for Stages 2-4 (3 seeds) from the measured Stage 1 timings.

Inputs: results/diffusion/stage1/seed0/sanity.json and benchmark.json (measured on this machine).
Every workload count below is a planning assumption, listed in the output; items without a
measured unit cost are marked "assumed". T4 / A100 hours = MPS hours / an ASSUMED speed ratio
(no NVIDIA hardware was available to measure).

    .venv/bin/python -m cl_diffusion.estimate_compute
"""
from __future__ import annotations

import json
import os

from .data import ROOT

S1 = os.path.join(ROOT, "results", "diffusion", "stage1")
RATIOS = {"T4 (Colab)": (1.5, 1.0, 2.5), "A100": (6.0, 4.0, 10.0)}   # assumed speed-up vs. this M4 (central, low, high)
SEEDS = 3
STEPS = 4000                  # denoiser iterations per task (Stage 1 setting; may change on validation)
N_TASK_SM = 10800             # Split MNIST training images per task (54,001 / 5)
N_TEST_SM = 10000
N_VAL_SM = 6000
N_TASK_1D = 2040              # MNIST-1D training signals per task (6000 x 0.8 x 0.85 / 2)
N_TEST_1D = 1200
MATCH_STEPS = 3000


def main():
    b = json.load(open(os.path.join(S1, "seed0", "benchmark.json")))
    s = json.load(open(os.path.join(S1, "seed0", "sanity.json")))
    g2 = lambda n: n / 1000 * b["s_per_1000_samples_2d_cfg_steps25"]
    g1 = lambda n: n / 1000 * b["s_per_1000_samples_1d_cfg_steps25"]
    nfe2, nfe1 = b["nfe_per_s_2d"], b["nfe_per_s_1d"]
    st128, st256, st384 = b["s_per_step_2d_bs128"], b["s_per_step_2d_bs256"], b["s_per_step_2d_bs384"]
    h0, hreg, hemb = b["s_per_step_hnet_task0_bs128"], b["s_per_step_hnet_task3_reg_bs128"], b["s_per_step_hnet_embed_only_bs128"]
    d128, d256 = b["s_per_step_1d_bs128"], b["s_per_step_1d_bs256"]
    m = b["s_per_step_match_bs128"]
    r0, rr, re = h0 / st128, hreg / st128, hemb / st128          # hnet cost relative to the plain step

    def b2_cost(n_test, n_cls, nfe, gen, n_tasks, nval):
        match_train = n_tasks * (MATCH_STEPS * m * 2 + gen(4000))       # current + replayed pairs, candidate pools
        match_inf = (n_test + 3 * nval) * n_cls * 16 / 128 * m / 3       # N = 16 (+ N sweep on val), forward only
        sdedit = n_test * n_cls * 10 * 2 / nfe                            # 10 partial DDIM steps, CFG
        diffcls = n_test * n_cls * 32 / nfe                               # Li et al., n_t = 32
        return match_train + match_inf + sdedit + diffcls

    # ---- Stage 2: two-task pilot, seed 0 -------------------------------------------------------------
    st2 = {
        "A-diff (2 tasks, 1:1 replay)": STEPS * st128 + STEPS * st256 + g2(N_TASK_SM),
        "B-reg (2 tasks)": STEPS * h0 + STEPS * hreg,
        "B-embed-only (task 2)": STEPS * hemb,
        "quality evals + grids (assumed 30 x 1000 samples)": 30 * g2(1000),
    }
    # ---- Stage 3: Split MNIST, per seed ---------------------------------------------------------------
    per_seed3 = {
        "A-diff (5 tasks, 1:1)": STEPS * st128 + 4 * (STEPS * st256 + g2(N_TASK_SM)),
        "A-VAE (assumed 10 min)": 600,
        "A-per-task (5 models)": 5 * STEPS * st128,
        "B-reg (5 tasks)": STEPS * h0 + 4 * STEPS * hreg,
        "B-embed-only (tasks 2-5)": 4 * STEPS * hemb,
        "B1 quality (15 task evals x 4 generators x 1000 samples)": 60 * g2(1000),
        "B2 for B-reg and B-embed-only (match training, N=16, SDEdit, diffusion classifier)":
            2 * b2_cost(N_TEST_SM, 10, nfe2, g2, 5, N_VAL_SM),
        "B3 + A replay classifiers (4 generators x 3 scenarios; replay sets; assumed 1 min/task MLP)":
            3 * 4 * 5 * 60 + 2 * 4 * g2(N_TASK_SM),
        "training baselines (9 methods x 3 scenarios, assumed 2 min each)": 9 * 3 * 120,
        "HNET+ENT hypercl (3 scenarios, assumed 15 min each)": 3 * 900,
    }
    sweeps3 = {   # seed 0 only, on validation
        "A-diff 2:1 replay ratio": 4 * (STEPS * st384 + g2(2 * N_TASK_SM)),
        "B beta x temb sweep (6 configs, task 2 + one extra task 1)": 6 * STEPS * hreg + STEPS * h0,
        "design (i) full-weight hnet, 2 tasks (assumed 2x plain step)": 2 * STEPS * 2 * st128,
        "guidance / DDIM steps / N sweeps (assumed 40 x 1000 samples)": 40 * g2(1000),
    }
    # ---- Stage 4: MNIST-1D, per seed (2 tasks) -------------------------------------------------------
    per_seed4 = {
        "A-diff (2 tasks)": STEPS * d128 + STEPS * d256 + g1(N_TASK_1D),
        "A-VAE (assumed 3 min)": 180,
        "A-per-task (2 models)": 2 * STEPS * d128,
        "B-reg (2 tasks; hnet overhead ratio from 2-D)": STEPS * d128 * r0 + STEPS * d128 * rr,
        "B-embed-only (task 2)": STEPS * d128 * re,
        "B1 quality": 3 * 4 * g1(1000),
        "B2 (both B variants)": 2 * b2_cost(N_TEST_1D, 10, nfe1, g1, 2, 1000),
        "B3 + A replay classifiers (assumed 0.5 min/task CNN)": 4 * 2 * 30 + 2 * g1(N_TASK_1D),
        "training baselines + HNET+ENT (assumed 20 min)": 1200,
    }
    sweeps4 = {"sweeps on validation (assumed 50 % of one seed)": 0.5 * sum(per_seed4.values())}

    stages = {
        "Stage 2 (pilot, seed 0)": sum(st2.values()),
        "Stage 3 (Split MNIST, 3 seeds + seed-0 sweeps)": SEEDS * sum(per_seed3.values()) + sum(sweeps3.values()),
        "Stage 4 (MNIST-1D, 3 seeds + sweeps)": SEEDS * sum(per_seed4.values()) + sum(sweeps4.values()),
    }
    single_runs = {"A-diff, one seed, Split MNIST (largest single training run)": per_seed3["A-diff (5 tasks, 1:1)"],
                   "A-diff 2:1 sweep run": sweeps3["A-diff 2:1 replay ratio"],
                   "B-reg, one seed, Split MNIST": per_seed3["B-reg (5 tasks)"],
                   "A-per-task, one seed (5 models, each separate)": per_seed3["A-per-task (5 models)"]}

    L = ["# Compute estimate (3 seeds), from measured Stage 1 timings", "",
         f"Measured on {b['device_name']} (torch {b['torch']}). Unit costs (seconds): plain 2-D denoiser step "
         f"bs128 {st128:.3f}, bs256 {st256:.3f}, bs384 {st384:.3f}; hnet step task 1 {h0:.3f}, task t>1 with regulariser "
         f"{hreg:.3f}, embedding-only {hemb:.3f}; 1-D step bs128 {d128:.4f}; match step {m:.4f}; 1000 samples (25 DDIM "
         f"steps, CFG) 2-D {b['s_per_1000_samples_2d_cfg_steps25']:.1f}, 1-D {b['s_per_1000_samples_1d_cfg_steps25']:.1f}; "
         f"throughput {nfe2:.0f} / {nfe1:.0f} denoiser evaluations per second (2-D / 1-D).", "",
         f"Stage 1 end-to-end training (4000 steps): single-task model {s['timings_s']['train_single_task'] / 60:.1f} min, "
         f"hnet-conditioned {s['timings_s']['train_hnet_task'] / 60:.1f} min.", "",
         f"Assumptions: {STEPS} denoiser steps per task; replay set = one task's size per new task (1:1); B2 on the full "
         "test set with N = 16, 10-step SDEdit and n_t = 32 diffusion-classifier draws; items marked 'assumed' have no "
         "measured unit cost. NVIDIA columns divide MPS hours by an assumed speed-up (T4 1.5x, range 1-2.5x; A100 6x, "
         "range 4-10x); small models with batch 128 are launch-bound, so the A100 gain is uncertain.", "",
         "| stage | Apple M4 (MPS) h | T4 h (range) | A100 h (range) |", "|---|---|---|---|"]
    for k, v in stages.items():
        h = v / 3600
        cells = [f"{h / c:.1f} ({h / hi:.1f}-{h / lo:.1f})" for c, lo, hi in RATIOS.values()]
        L.append(f"| {k} | {h:.1f} | " + " | ".join(cells) + " |")
    tot = sum(stages.values()) / 3600
    L.append(f"| **total** | **{tot:.1f}** | " + " | ".join(f"**{tot / c:.1f}**" for c, _, _ in RATIOS.values()) + " |")
    for title, d in (("Stage 2 items (MPS minutes)", st2), ("Stage 3 items per seed (MPS minutes)", per_seed3),
                     ("Stage 3 seed-0 validation sweeps (MPS minutes)", sweeps3), ("Stage 4 items per seed (MPS minutes)", per_seed4)):
        L += ["", f"**{title}**", ""] + [f"- {k}: {v / 60:.0f}" for k, v in d.items()]
    L += ["", "**Largest single training runs (2 GPU-hour cap)**", ""]
    for k, v in single_runs.items():
        L.append(f"- {k}: {v / 3600:.2f} h on MPS" + ("  **> 2 h: needs approval**" if v > 7200 else ""))
    out = os.path.join(S1, "compute_estimate.md")
    open(out, "w").write("\n".join(L) + "\n")
    json.dump({k: v / 3600 for k, v in stages.items()}, open(os.path.join(S1, "compute_estimate.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
