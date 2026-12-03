"""Synthetic generator-settings feasibility (validation only): the largest MLP and CNN under the
cap, lr in {3e-3, 1e-2}, 3 seeds, for a grid of make_classification settings."""
import json, os, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")  # run from the repo root: .venv/bin/python scripts/ext_synthetic_feasibility.py 4
from multiprocessing import Pool
import numpy as np, pandas as pd
from ext_arch_search import _search_job, size_grid
GRID = [{"class_sep": cs, "n_informative": ni} for ni in (10, 20) for cs in (2.0, 2.5, 3.0)]
if __name__ == "__main__":
    big = [size_grid("synthetic", "mlp2")[-1], size_grid("synthetic", "cnn")[-1], size_grid("synthetic", "cnn")[-2]]
    jobs = [("synthetic", c, lr, s, 150, g) for g in GRID for c in big for lr in (3e-3, 1e-2) for s in (0, 1, 2)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        rows = p.map(_search_job, jobs)
    d = pd.DataFrame(rows)
    d.to_csv("results/ext_arch_datasets/stage1/synthetic_feasibility.csv", index=False)
    out = []
    for (syn, lab, lr), g in d.groupby(["synthetic", "label", "lr"]):
        c = np.array([json.loads(v) for v in g["val_curve"]]).mean(0)
        out.append({"settings": syn, "label": lab, "lr": lr, "best_val": c.max(), "best_epoch": int(c.argmax()) + 1})
    o = pd.DataFrame(out).sort_values("best_val", ascending=False).groupby(["settings", "label"]).head(1)
    print(o.sort_values(["settings", "label"]).to_string(index=False))
