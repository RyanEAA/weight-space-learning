#!/usr/bin/env python
"""Block A locally: HNET+ENT (authors' code, third_party/hypercl, ported to current PyTorch) on
Split MNIST, CL1/CL2/CL3, seeds 1..N, with the paper's default hyper-parameters. Collects
`acc_after_mean` from every run's performance_overview.txt into report_assets/blockA_results.csv.
Resumable (finished runs are skipped). ~1.8 h sequential on an M4 for 10 seeds; --workers 3 ≈ 50 min.

    .venv/bin/python scripts/run_blockA_local.py --seeds 10 --workers 3
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MNIST_DIR = os.path.join(ROOT, "third_party", "hypercl", "mnist")
PY = sys.executable
FLAGS = {"CL1": ["--infer_task_id", "--cl_scenario", "1"],
         "CL2": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "2"],
         "CL3": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "3"]}
PAPER = {"CL1": (99.79, 0.01), "CL2": (87.01, 0.47), "CL3": (69.48, 0.80)}


def run(scn, seed):
    out = os.path.join(ROOT, "third_party", "hypercl", "out", f"blockA_{scn}_seed{seed}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    perf = os.path.join(out, "performance_overview.txt")
    if not os.path.exists(perf):
        cmd = [PY, "train_splitMNIST.py", *FLAGS[scn], "--random_seed", str(seed), "--no_cuda", "--out_dir", out]
        with open(out + ".log", "w") as log:
            subprocess.run(cmd, cwd=MNIST_DIR, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "2"})
    if not os.path.exists(perf):
        return None
    m = re.search(r"acc_after_mean\s*[:=]\s*([0-9.]+)", open(perf).read())
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scenarios", default="CL1,CL2,CL3")
    ap.add_argument("--out", default=os.path.join(ROOT, "report_assets", "blockA_results.csv"))
    a = ap.parse_args()
    jobs = [(s, k) for k in range(1, a.seeds + 1) for s in a.scenarios.split(",")]
    with ThreadPoolExecutor(a.workers) as ex:
        accs = list(ex.map(lambda j: run(*j), jobs))
    rows = [{"scenario": s, "seed": k, "acc": acc, "code": "hypercl@e325678 torch2.15 CPU"} for (s, k), acc in zip(jobs, accs) if acc is not None]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby("scenario")["acc"].agg(["mean", "sem", "count"]).round(2))
    for s, (m, se) in PAPER.items():
        print(f"paper {s}: {m} ± {se} (n=20)")


if __name__ == "__main__":
    main()
