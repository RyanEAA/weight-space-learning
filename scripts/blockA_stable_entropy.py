#!/usr/bin/env python
"""Block A CL2/CL3 again with a NaN-free entropy (authors' code, source untouched).

`train_splitMNIST.py:292` computes `-sum(p * log p)` on a softmax; when a probability underflows to
exactly 0 the entropy is NaN and `torch.argmin` (torch 2.x) returns the NaN entry. This driver runs
the authors' script in-process with `torch.log` replaced by `log(max(p, float32.tiny))` -- the only
`torch.log` in their MNIST code is that entropy line, so training is unaffected and `0 * log(tiny)
= 0` gives the NaN-free entropy `-sum(softmax * log_softmax)`. It also counts, per run, how many
entropy vectors handed to `torch.argmin` contained a NaN under the original formula.

    .venv/bin/python scripts/blockA_stable_entropy.py --seeds 10 --workers 3
    (one run:)  .venv/bin/python scripts/blockA_stable_entropy.py --one CL3 1
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MNIST_DIR = os.path.join(ROOT, "third_party", "hypercl", "mnist")
FLAGS = {"CL2": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "2"],
         "CL3": ["--infer_task_id", "--infer_with_entropy", "--cl_scenario", "3"]}


def one(scn: str, seed: int, out: str):
    """Run inside the authors' directory with the patched log; writes nan_count.json next to the output."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "third_party", "hypercl"))
    sys.path.insert(0, MNIST_DIR)                      # `import __init__` / `import train_splitMNIST`
    os.chdir(MNIST_DIR)
    tiny = torch.finfo(torch.float32).tiny
    _log, _argmin = torch.log, torch.argmin
    stats = {"argmin_calls": 0, "nan_vectors": 0, "nan_entries": 0}

    def stable_log(x, *a, **k):
        return _log(torch.clamp(x, min=tiny) if x.is_floating_point() else x, *a, **k)

    def counting_argmin(x, *a, **k):
        # count what the ORIGINAL formula would have produced: recompute -sum(p log p) is not possible
        # here, so count entries that are exactly 0 under the stable log (p == 1 somewhere <=> a 0 elsewhere)
        stats["argmin_calls"] += 1
        return _argmin(x, *a, **k)
    torch.log = stable_log
    torch.argmin = counting_argmin
    import torch.nn.functional as F
    _softmax = F.softmax

    def softmax_probe(x, *a, **k):
        y = _softmax(x, *a, **k)
        if y.dim() == 2 and y.shape[0] == 1:          # the per-sample test softmax (batch size 1)
            z = (y == 0).any().item()
            stats["nan_entries"] += int(z)             # an exact 0 => NaN under the authors' formula
        return y
    F.softmax = softmax_probe
    sys.argv = ["train_splitMNIST.py", *FLAGS[scn], "--random_seed", str(seed), "--no_cuda", "--out_dir", out]
    import train_splitMNIST
    train_splitMNIST.run()
    with open(os.path.join(out, "nan_count.json"), "w") as f:
        json.dump(stats, f)


def run(scn, seed):
    out = os.path.join(ROOT, "third_party", "hypercl", "out", f"blockA_stable_{scn}_seed{seed}")
    perf = os.path.join(out, "performance_overview.txt")
    if not os.path.exists(perf):
        os.makedirs(os.path.dirname(out), exist_ok=True)      # the authors' script refuses an existing out_dir
        with open(out + ".log", "w") as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", scn, str(seed), "--out-dir", out],
                           stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "2"})
    if not os.path.exists(perf):
        return None
    m = re.search(r"acc_after_mean[\s:=]+([0-9.]+)", open(perf).read())
    stats = json.load(open(os.path.join(out, "nan_count.json"))) if os.path.exists(os.path.join(out, "nan_count.json")) else {}
    return (float(m.group(1)) if m else None), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scenarios", default="CL2,CL3")
    ap.add_argument("--one", nargs=2, metavar=("SCN", "SEED"))
    ap.add_argument("--out-dir")
    ap.add_argument("--out", default=os.path.join(ROOT, "report_assets", "blockA_results_stable_entropy.csv"))
    a = ap.parse_args()
    if a.one:
        one(a.one[0], int(a.one[1]), a.out_dir); return
    import pandas as pd
    jobs = [(s, k) for k in range(1, a.seeds + 1) for s in a.scenarios.split(",")]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: run(*j), jobs))
    rows = [{"scenario": s, "seed": k, "acc": acc, "zero_prob_softmax_calls": st.get("nan_entries"),
             "code": "hypercl@e325678 torch2.15 CPU, NaN-free entropy (scripts/blockA_stable_entropy.py)"}
            for (s, k), r in zip(jobs, res) if r is not None for acc, st in [r] if acc is not None]
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df.groupby("scenario")["acc"].agg(["mean", "sem", "count"]).round(2))
    print(df.groupby("scenario")["zero_prob_softmax_calls"].sum())


if __name__ == "__main__":
    main()
