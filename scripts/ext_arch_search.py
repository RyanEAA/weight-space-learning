#!/usr/bin/env python
"""Extension stage 1 (2026-12): architecture size search on VALIDATION accuracy, then test confirmation.

Phases
  search   For every dataset x family x size x learning rate x search seed: train jointly on all 10
           classes from scratch (Adam, batch 64, the Merge code path ``gradient.finetune``) and record
           validation accuracy after every epoch. The test set is never evaluated in this phase.
  select   Per dataset and family: mean validation accuracy over the search seeds at each candidate
           epoch; per size the best (lr, epochs); the SMALLEST network with mean val >= 0.92 is chosen
           (ties -> higher val); the CNN / MLP counts are then matched within +-25 % where possible by
           moving the smaller-count family to its passing size closest in weight count to the other.
           A family with no passing size is reported with its best validation configuration.
  confirm  Chosen configurations, 5 seeds: joint test accuracy (all 10 classes, trained from scratch),
           W_A (task A, digits 0-4) and naive W_B (W_A fine-tuned on task B) old / new / all test
           accuracy, and the existing 3k MNIST-1D CNN as a labelled reference row.

Outputs under results/ext_arch_datasets/stage1/. Everything is written fresh there; no existing
result file is touched.

    .venv/bin/python scripts/ext_arch_search.py search  --datasets mnist1d sklearn_digits synthetic fashion7 --families mlp2 cnn
    .venv/bin/python scripts/ext_arch_search.py select
    .venv/bin/python scripts/ext_arch_search.py confirm
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

OUT = "results/ext_arch_datasets/stage1"
BAR = 0.92
CAP = 25_000
SEARCH_SEEDS = [0, 1, 2]
CONFIRM_SEEDS = [0, 1, 2, 3, 4]
LRS = [1e-3, 3e-3, 1e-2]
BATCH = 64

# dataset key -> (make_scenario dataset, side, n_in, cnn dims, candidate epochs)
DATASETS = {
    "mnist1d": ("mnist1d", 7, 40, 1, [20, 40, 60, 100, 150]),
    "synthetic": ("synthetic", 7, 40, 1, [20, 40, 60, 100, 150]),
    "sklearn_digits": ("sklearn_digits", 7, 64, 2, [50, 100, 200, 300]),
    "fashion7": ("fashion_mnist", 7, 49, 2, [5, 10, 20, 30]),
    "fashion14": ("fashion_mnist", 14, 196, 2, [5, 10, 20, 30, 50]),   # 50 added: 7x7 runs peaked at epoch 30
}
# Synthetic generator settings chosen 2026-12-03 on VALIDATION accuracy (synthetic_feasibility.csv):
# the hardest setting of the grid {class_sep 2.0, 2.5, 3.0} x {n_informative 10, 20} at which the largest
# MLP and CNN under the cap both clear 0.92 with margin (0.969 / 0.952; at class_sep 2.0 the CNN reached
# 0.923 only at the cap). All other make_classification settings: wsl.data.SYNTHETIC_DEFAULTS.
EXT_SYNTHETIC = {"class_sep": 2.5, "n_informative": 10}
MLP_WIDTHS = [16, 24, 32, 48, 64, 80, 96, 112, 128]
CNN_CHANNELS = [8, 12, 16, 24, 32, 48]
CNN_KERNELS = {1: [[5, 5, 3], [9, 5, 3]], 2: [[3, 3, 3], [5, 3, 3]]}


def size_grid(dkey: str, family: str):
    from wsl.model import init_params, n_params
    _, _, n_in, dims, _ = DATASETS[dkey]
    out = []
    if family in ("mlp2", "mlp3"):
        for h in MLP_WIDTHS:
            n = n_params(init_params(n_in, h, 10, 0, family))
            if n <= CAP:
                out.append({"arch": family, "width": h, "spec": None, "n_params": n, "label": f"{family} H={h}"})
    else:
        arch = "cnn1d" if dims == 1 else "cnn2d"
        for c in CNN_CHANNELS:
            for ks in CNN_KERNELS[dims]:
                spec = {"channels": [c, c, c], "kernels": ks}
                n = n_params(init_params(n_in, c, 10, 0, arch, spec=spec))
                if n <= CAP:
                    out.append({"arch": arch, "width": c, "spec": spec, "n_params": n,
                                "label": f"{arch} c={c} k={'/'.join(map(str, ks))}"})
    return out


def scenario(dkey: str, seed: int, synthetic=None):
    from wsl.data import make_scenario
    ds, side, *_ = DATASETS[dkey]
    if dkey == "synthetic" and synthetic is None:
        synthetic = EXT_SYNTHETIC
    return make_scenario(ds, "class", seed, n_tasks=2, classes_per_task=5, mnist_side=side, val=True, synthetic=synthetic)


def joint_task(sc):
    from wsl.data import Task
    a, b = sc.tasks
    cat = lambda u, v: np.concatenate([u, v])
    return Task(0, "all", a.classes + b.classes, cat(a.x_train, b.x_train), cat(a.y_train, b.y_train),
                cat(a.x_test, b.x_test), cat(a.y_test, b.y_test), list(range(10)),
                x_val=cat(a.x_val, b.x_val), y_val=cat(a.y_val, b.y_val))


def _search_job(job):
    import torch
    torch.set_num_threads(1)
    from wsl.baselines import gradient
    from wsl.model import init_params
    dkey, cfg, lr, seed, emax, synthetic = job
    sc = scenario(dkey, seed, synthetic)
    jt = joint_task(sc)
    xv = torch.from_numpy(jt.x_val); yv = torch.from_numpy(jt.y_val)
    p0 = init_params(sc.n_inputs, cfg["width"], 10, seed + 10, cfg["arch"], spec=cfg["spec"])
    curve = []
    gradient.finetune(p0, jt, sc, gradient.GradConfig(epochs=emax, lr=lr, batch_size=BATCH), seed + 10,
                      epoch_callback=lambda e, m: curve.append(float((m(xv).argmax(1) == yv).float().mean())))
    return {"dataset": dkey, "label": cfg["label"], "arch": cfg["arch"], "width": cfg["width"],
            "spec": json.dumps(cfg["spec"]), "n_params": cfg["n_params"], "lr": lr, "seed": seed,
            "synthetic": json.dumps(synthetic), "val_curve": json.dumps([round(v, 5) for v in curve])}


def cmd_search(a):
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, a.out or "search_runs.csv")
    done = set()
    if os.path.exists(path):
        d = pd.read_csv(path)
        done = set(zip(d["dataset"], d["label"], d["lr"], d["seed"], d["synthetic"]))
    syn_arg = json.loads(a.synthetic) if a.synthetic else EXT_SYNTHETIC
    jobs = []
    for dkey in a.datasets:
        synthetic = syn_arg if dkey == "synthetic" else None
        emax = max(DATASETS[dkey][4])
        for fam in a.families:
            for cfg in size_grid(dkey, fam):
                for lr in LRS:
                    for seed in SEARCH_SEEDS:
                        if (dkey, cfg["label"], lr, seed, json.dumps(synthetic)) not in done:
                            jobs.append((dkey, cfg, lr, seed, emax, synthetic))
    # biggest jobs first (Fashion) so the pool ends evenly
    jobs.sort(key=lambda j: -(DATASETS[j[0]][2] * j[1]["n_params"] * (50 if j[0].startswith("fashion") else 1)))
    print(f"{len(jobs)} search jobs", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_search_job, jobs), 1):
            pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)


def summarise(d, cand_epochs):
    """Per (dataset, label): best (lr, epochs) by mean val over seeds."""
    rows = []
    for (dkey, lab), g in d.groupby(["dataset", "label"]):
        best = None
        for lr, gl in g.groupby("lr"):
            curves = np.array([json.loads(c) for c in gl["val_curve"]])
            if len(curves) < len(SEARCH_SEEDS):
                continue
            for e in cand_epochs[dkey]:
                m = float(curves[:, e - 1].mean())
                if best is None or m > best["val"] + 1e-12:
                    best = {"val": m, "val_sd": float(curves[:, e - 1].std(ddof=1)), "lr": lr, "epochs": e}
        if best is None:
            continue
        r0 = g.iloc[0]
        rows.append({"dataset": dkey, "label": lab, "arch": r0["arch"], "width": int(r0["width"]),
                     "spec": r0["spec"], "n_params": int(r0["n_params"]), **best})
    import pandas as pd
    return pd.DataFrame(rows)


def family_of(arch):
    return "mlp" if arch.startswith("mlp") else "cnn"


def cmd_select(a):
    import pandas as pd
    d = pd.read_csv(os.path.join(OUT, "search_runs.csv"))
    want = json.dumps(json.loads(a.synthetic) if a.synthetic else EXT_SYNTHETIC)
    syn = d["synthetic"].fillna("null").astype(str).replace("nan", "null")
    d = d[((d["dataset"] == "synthetic") & (syn == want)) | ((d["dataset"] != "synthetic") & (syn == "null"))]
    s = summarise(d, {k: v[4] for k, v in DATASETS.items()})
    s["family"] = s["arch"].map(family_of)
    s.sort_values(["dataset", "family", "n_params"]).to_csv(os.path.join(OUT, "search_summary.csv"), index=False)
    sel = {}
    for dkey, gd in s.groupby("dataset"):
        chosen = {}
        for fam, g in gd.groupby("family"):
            # MLP: two hidden layers first; three only if no two-layer size passes
            if fam == "mlp":
                g2, g3 = g[g["arch"] == "mlp2"], g[g["arch"] == "mlp3"]
                if (g2["val"] >= BAR).any():
                    g = g2
                elif (g3["val"] >= BAR).any():
                    g = g3                      # otherwise: no size passes -> best of both is reported
            ok = g[g["val"] >= BAR].sort_values(["n_params", "val"], ascending=[True, False])
            if len(ok):
                chosen[fam] = {**ok.iloc[0].to_dict(), "passes_val": True, "passing": ok.to_dict("records")}
            else:
                b = g.sort_values("val", ascending=False).iloc[0]
                chosen[fam] = {**b.to_dict(), "passes_val": False, "passing": []}
        # +-25 % matching of weight counts (only between passing configurations)
        note = ""
        if len(chosen) == 2 and all(c["passes_val"] for c in chosen.values()):
            fams = sorted(chosen, key=lambda f: chosen[f]["n_params"])
            small, big = fams
            target = chosen[big]["n_params"]
            if target / chosen[small]["n_params"] > 1.25:
                cands = sorted(chosen[small]["passing"], key=lambda r: abs(np.log(r["n_params"] / target)))
                before = chosen[small]["label"]
                chosen[small] = {**cands[0], "passes_val": True, "passing": chosen[small]["passing"]}
                note = (f"{small} moved from the smallest passing size ({before}) to {chosen[small]['label']} "
                        f"to match {big} ({target} weights) within +-25 %")
            ratio = chosen[big]["n_params"] / chosen[small]["n_params"]
            note += ("; " if note else "") + f"count ratio {ratio:.2f} ({'within' if ratio <= 1.25 else 'NOT within'} +-25 %)"
        for c in chosen.values():
            c.pop("passing", None)
        sel[dkey] = {"chosen": chosen, "matching_note": note}
    json.dump(sel, open(os.path.join(OUT, "selection.json"), "w"), indent=1, default=float)
    for dkey, v in sel.items():
        for fam, c in v["chosen"].items():
            print(f"{dkey:15s} {fam}: {c['label']:28s} {c['n_params']:6d} w  val {c['val']:.4f}  lr {c['lr']:g}  ep {c['epochs']}  pass={c['passes_val']}")
        if v["matching_note"]:
            print("   ", v["matching_note"])


def _confirm_job(job):
    import torch
    torch.set_num_threads(1)
    from wsl.baselines import gradient
    from wsl.model import accuracy, init_params, n_params
    dkey, c, seed, synthetic, tag = job
    sc = scenario(dkey, seed, synthetic)
    spec = json.loads(c["spec"]) if isinstance(c["spec"], str) else c["spec"]
    g = gradient.GradConfig(epochs=int(c["epochs"]), lr=float(c["lr"]), batch_size=BATCH)
    p0 = init_params(sc.n_inputs, int(c["width"]), 10, seed + 10, c["arch"], spec=spec)
    jt = joint_task(sc)
    pj = gradient.finetune(p0, jt, sc, g, seed + 10)
    A, B = sc.tasks
    wa = gradient.finetune(p0, A, sc, g, seed + 10)
    wb = gradient.finetune(wa, B, sc, g, seed + 10)
    def oan(p):
        return {"old": accuracy(p, A.x_test, A.y_test), "new": accuracy(p, B.x_test, B.y_test),
                "all": accuracy(p, jt.x_test, jt.y_test)}
    r = {"dataset": dkey, "row": tag, "label": c["label"], "arch": c["arch"], "n_params": n_params(p0), "seed": seed,
         "lr": c["lr"], "epochs": int(c["epochs"]), "joint_test": accuracy(pj, jt.x_test, jt.y_test),
         "joint_val": accuracy(pj, jt.x_val, jt.y_val)}
    for name, p in (("wa", wa), ("wb", wb)):
        for k, v in oan(p).items():
            r[f"{name}_{k}"] = v
    r["wa_val_old"] = accuracy(wa, A.x_val, A.y_val)
    return r


def cmd_confirm(a):
    import pandas as pd
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    synthetic = json.loads(a.synthetic) if a.synthetic else EXT_SYNTHETIC
    jobs = []
    only = set(a.datasets) if a.only else set(sel)
    for dkey, v in sel.items():
        if dkey not in only:
            continue
        for fam, c in v["chosen"].items():
            for s in CONFIRM_SEEDS:
                jobs.append((dkey, c, s, synthetic if dkey == "synthetic" else None, fam + ("" if c["passes_val"] else " (best, below bar)")))
    ref = {"label": "cnn1d c=16 k=5/5/3 (3k reference)", "arch": "cnn1d", "width": 16,
           "spec": {"channels": [16, 16, 16], "kernels": [5, 5, 3]}, "lr": 2e-3, "epochs": 60}
    if "mnist1d" in sel and "mnist1d" in only:
        jobs += [("mnist1d", ref, s, None, "reference: existing 3k CNN (labelled, not main)") for s in CONFIRM_SEEDS]
    with Pool(a.workers) as pool:
        rows = pool.map(_confirm_job, jobs)
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, "confirm_per_seed.csv")
    if os.path.exists(path):                       # replace only the datasets recomputed now
        old = pd.read_csv(path)
        df = pd.concat([old[~old["dataset"].isin(only)], df], ignore_index=True)
    df.to_csv(path, index=False)
    json.dump(df.to_dict("records"), open(os.path.join(OUT, "confirm_per_seed.json"), "w"), indent=1, default=float)
    print(df.groupby(["dataset", "row", "label"])[["joint_test", "joint_val", "wa_old", "wb_old", "wb_new", "wb_all"]].mean().round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["search", "select", "confirm"])
    ap.add_argument("--datasets", nargs="*", default=["mnist1d", "synthetic", "sklearn_digits", "fashion7"])
    ap.add_argument("--families", nargs="*", default=["mlp2", "cnn"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--synthetic", default=None, help="JSON overrides of the make_classification settings")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", action="store_true", help="confirm: only the datasets given by --datasets")
    a = ap.parse_args()
    {"search": cmd_search, "select": cmd_select, "confirm": cmd_confirm}[a.phase](a)
