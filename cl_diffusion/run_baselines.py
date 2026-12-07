#!/usr/bin/env python
"""Classifier baselines of the diffusion experiments, on exactly the cl_diffusion splits and solver
(``cl_diffusion.solver``), using the existing implementations unchanged:

  * training-based (wsl/baselines/gradient.py): joint, naive, EWC, SI, LwF, ER (two buffer sizes:
    one matched to B's stored memory, one to A's generator), A-GEM (B-matched buffer);
    EWC lambda / SI c / LwF alpha chosen per dataset and scenario on the VALIDATION split
    (seed 0, final average accuracy), then run on test for seeds 0-2;
  * HNET+ENT: Split MNIST = the authors' hypercl ``train_splitMNIST.py`` (their own data pipeline and
    default hyper-parameters, as in Block A), CL1/CL2/CL3, original entropy formula and the labelled
    NaN-free entropy row (scripts/blockA_stable_entropy.py); MNIST-1D = our re-implementation
    (wsl/baselines/hypernet.py, log-softmax entropy = NaN-free; main-experiment settings beta 0.3)
    and the authors' code adapted to the CNN (wsl/baselines/hypernet_hypercl.py, both entropy rows).

Output: results/diffusion/baselines/{dataset}/{job}.json (resumable), collected by summarize.py.

    .venv/bin/python -m cl_diffusion.run_baselines --dataset split_mnist --phase val|test|hnet --workers 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .data import ROOT

OUT = os.path.join(ROOT, "results", "diffusion", "baselines")
SCN = {"split_mnist": ["CL1", "CL2", "CL3"], "mnist1d": ["CL3"]}
SEEDS = [0, 1, 2]
GRID = {"ewc": ("ewc_lambda", [1e2, 1e3, 1e4, 1e5]), "si": ("si_c", [0.1, 1.0, 10.0]), "lwf": ("lwf_alpha", [0.5, 1.0, 2.0])}


def er_buffers(dataset):
    """Buffer sizes (examples per class, 10 classes at the end) matched to stored floats:
    B = hypernetwork (theta + task embeddings), A = one class-conditional denoiser."""
    n_in = 784 if dataset == "split_mnist" else 40
    b_mem = 117_824 if dataset == "split_mnist" else 117_728
    a_mem = 757_793 if dataset == "split_mnist" else 358_049
    return {"er_bmatch": int(b_mem // n_in // 10), "er_amatch": int(a_mem // n_in // 10)}


def _job(job):
    from .run_gen import load_data
    from .solver import run_baseline
    path = os.path.join(OUT, job["dataset"], job["key"] + ".json")
    if os.path.exists(path):
        return path
    data = load_data(job["dataset"], job["seed"])
    if job["method"] in ("hnet_ours", "hnet_hypercl_cnn"):
        r = _hnet_wsl(job, data)
    else:
        m = job["method"]
        m = "er" if m.startswith("er_") else m
        r = run_baseline(m, job["dataset"], data, job["cl"], job["seed"], split=job["split"], **job.get("hp", {}))
    r = {**job, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path, "w"), indent=1)
    print(f"{job['key']}: ACC {r['ACC']:.4f}", flush=True)
    return path


def _hnet_wsl(job, data):
    """MNIST-1D HNET+ENT (CL3) with the wsl implementations on the cl_diffusion split."""
    import time
    from wsl.metrics import cl_metrics
    from .solver import init_solver, make_scenario
    scn = make_scenario(data, job["cl"], job["split"])
    p0 = init_solver(job["dataset"], scn, 10 + job["seed"])
    t0 = time.time()
    if job["method"] == "hnet_ours":
        from wsl.baselines import hypernet
        cfg = hypernet.HnetConfig(emb_size=8, chunk_emb_size=8, chunk_size=500, hidden=[50, 50], beta=0.3, epochs=60,
                                  lr=0.001, batch_size=64, grad_clip=1.0)
        out = hypernet.train_sequence(scn, p0, cfg, 10 + job["seed"])
        ex = {"acc_all_entropy": out["extra"]["acc_all"]}
    else:
        from wsl.baselines import hypernet_hypercl
        cfg = hypernet_hypercl.HypercLConfig(epochs=60, lr=0.001, beta=0.01, batch_size=64)
        out = hypernet_hypercl.train_sequence(scn, p0, cfg, 10 + job["seed"])
        e = out["extra"]
        ex = {"acc_all_entropy": e["acc_all"], "task_inference": e["task_infer_acc"], "acc_all_stable_ent": e["acc_all_stable_ent"],
              "task_inference_stable_ent": e["task_infer_acc_stable_ent"], "nan_entropies": e["nan_entropies"]}
    R = out["R"]
    return {"R": R, "train_s": time.time() - t0, "memory_floats": out["memory_floats"], **cl_metrics(R), **ex}


def _hypercl_split_mnist(cl, seed, stable):
    """The authors' train_splitMNIST.py (their data pipeline / defaults), seed = --random_seed."""
    tag = f"hypercl{'_stable' if stable else ''}_{cl}_seed{seed}"
    out = os.path.join(OUT, "split_mnist", "hypercl_runs", tag)
    perf = os.path.join(out, "performance_overview.txt")
    flags = {"CL1": ["--infer_task_id", "--cl_scenario", "1"],
             "CL2": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "2"],
             "CL3": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "3"]}[cl]
    if not os.path.exists(perf):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": "2"}
        with open(out + ".log", "w") as log:
            if stable:
                subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "blockA_stable_entropy.py"), "--one", cl, str(seed),
                                "--out-dir", out], stdout=log, stderr=subprocess.STDOUT, env=env)
            else:
                subprocess.run([sys.executable, "train_splitMNIST.py", *flags, "--random_seed", str(seed), "--no_cuda",
                                "--out_dir", out], cwd=os.path.join(ROOT, "third_party", "hypercl", "mnist"),
                               stdout=log, stderr=subprocess.STDOUT, env=env)
    txt = open(perf).read()
    num = lambda k: [float(v) / 100 for v in re.findall(r"tensor\(([0-9.]+)\)", re.search(k + r"\s+(.*)", txt).group(1))]
    after = num("acc_after_list"); during = num("acc_during_list")
    r = {"dataset": "split_mnist", "method": "hnet_hypercl" + ("_stable_ent" if stable else ""), "cl": cl, "seed": seed,
         "split": "hypercl's own (no validation split)", "ACC": float(np.mean(after)), "acc_after_list": after,
         "acc_during_list": during, "BWT": float(np.mean([after[j] - during[j] for j in range(len(after) - 1)]))}
    m = re.search(r"overall_task_infer_accuracy_list\s+(.*)", txt)
    if m and cl != "CL1":
        r["task_inference_list"] = [float(v) / 100 for v in re.findall(r"tensor\(([0-9.]+)\)", m.group(1))]
    json.dump(r, open(os.path.join(OUT, "split_mnist", tag + ".json"), "w"), indent=1)
    print(f"{tag}: ACC {r['ACC']:.4f}", flush=True)


def jobs_for(dataset, phase, chosen=None):
    jobs = []
    if phase == "val":
        for cl in SCN[dataset]:
            for m, (hp, vals) in GRID.items():
                for v in vals:
                    jobs.append({"dataset": dataset, "method": m, "cl": cl, "seed": 0, "split": "val", "hp": {hp: v},
                                 "key": f"val/{m}_{hp}{v:g}_{cl}_seed0"})
        return jobs
    bufs = er_buffers(dataset)
    for cl in SCN[dataset]:
        for s in SEEDS:
            for m in ("joint", "naive", "ewc", "si", "lwf", "er_bmatch", "er_amatch", "agem"):
                hp = {}
                if m in GRID:
                    hp = {GRID[m][0]: chosen[f"{m}_{cl}"]}
                elif m.startswith("er_"):
                    hp = {"buffer_per_class": bufs[m]}
                elif m == "agem":
                    hp = {"buffer_per_class": bufs["er_bmatch"]}
                jobs.append({"dataset": dataset, "method": m, "cl": cl, "seed": s, "split": "test", "hp": hp,
                             "key": f"{m}_{cl}_seed{s}"})
            if dataset == "mnist1d":
                for m in ("hnet_ours", "hnet_hypercl_cnn"):
                    jobs.append({"dataset": dataset, "method": m, "cl": cl, "seed": s, "split": "test", "key": f"{m}_{cl}_seed{s}"})
    return jobs


def choose(dataset):
    """Best value per (method, scenario) on validation (final average accuracy, seed 0)."""
    chosen = {}
    for cl in SCN[dataset]:
        for m, (hp, vals) in GRID.items():
            accs = {v: json.load(open(os.path.join(OUT, dataset, f"val/{m}_{hp}{v:g}_{cl}_seed0.json")))["ACC"] for v in vals}
            chosen[f"{m}_{cl}"] = max(accs, key=accs.get)
            chosen[f"{m}_{cl}_val"] = accs
    json.dump(chosen, open(os.path.join(OUT, dataset, "chosen_hp.json"), "w"), indent=1)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="split_mnist")
    ap.add_argument("--phase", choices=["val", "test", "hnet"], required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, a.dataset, "val"), exist_ok=True)
    if a.phase == "hnet":
        jobs = [(cl, s, st) for s in SEEDS for cl in SCN["split_mnist"] for st in ((False, True) if cl != "CL1" else (False,))]
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(_hypercl_star, jobs))
        return
    chosen = choose(a.dataset) if a.phase == "test" else None
    jobs = jobs_for(a.dataset, a.phase, chosen)
    with ProcessPoolExecutor(a.workers) as ex:
        for _ in ex.map(_job, jobs):
            pass


def _hypercl_star(j):
    return _hypercl_split_mnist(*j)


if __name__ == "__main__":
    main()
