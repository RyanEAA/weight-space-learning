#!/usr/bin/env python
"""Extension stages 4-6: run the Opus episodes one at a time through wsl.sweep, with the caps.

Each episode (merge) or loop run is its own sweep invocation built from the stage's base config
(configs/ext_merge_opus.yaml, ext_merge_opus_budget.yaml, ext_loop_opus.yaml) with the grid narrowed to one
cell / regime / seed, so results land in the same runs.csv and the sweep's resume logic skips finished runs
(the stage-4 pilots are therefore seed 0 of stage 5). After every run the driver checks the caps and stops:
  - merge episode > 60 min or > $15 nominal; loop run > 60 min or > $15 (run cap, wsl/loop.py)
  - stage total > 1.5x the high stage-2 estimate ($ or hours)
Usage: python scripts/ext_run_opus.py 4|5|6
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/ext_arch_datasets")
TMP = os.path.join(OUT, "stage_runs_tmp")
SEEDS = [(0, 10), (1, 11), (2, 12)]
REGIMES = ["full", "last", "head"]
# high end of results/ext_arch_datasets/stage2/stage2_estimate.md
EST_HIGH = {4: (25, 1.5), 5: (139, 8.2), 6: (453, 26.0)}
CAP_USD, CAP_MIN, STAGE_FACTOR = 15.0, 60.0, 1.5


def plan(stage):
    """List of (base config, ext_cell, regime or None, (data seed, model seed), extra grid)."""
    runs = []
    if stage == 4:
        runs += [("ext_merge_opus.yaml", "mnist1d/mlp", "full", SEEDS[0])]
        runs += [("ext_loop_opus.yaml", "mnist1d/mlp", None, SEEDS[0])]
    elif stage == 5:
        for s in SEEDS:
            for r in REGIMES:
                runs.append(("ext_merge_opus.yaml", "mnist1d/mlp", r, s))
        for s in SEEDS:
            runs.append(("ext_merge_opus_budget.yaml", "mnist1d/mlp", None, s))
        for s in SEEDS:
            runs.append(("ext_loop_opus.yaml", "mnist1d/mlp", None, s))
    elif stage == 6:
        for cell in ["sklearn_digits", "synthetic", "fashion14"]:
            for fam in ["mlp", "cnn"]:
                for s in SEEDS:
                    for r in REGIMES:
                        runs.append(("ext_merge_opus.yaml", f"{cell}/{fam}", r, s))
            for s in SEEDS:
                runs.append(("ext_loop_opus.yaml", f"{cell}/mlp", None, s))
        for s in SEEDS:
            for r in REGIMES:
                runs.append(("ext_merge_opus.yaml", "mnist1d/cnn", r, s))
    return runs


def runs_csv(base):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", base)))
    return cfg, os.path.join(ROOT, cfg["out_dir"], "runs.csv")


def n_rows(path):
    return len(pd.read_csv(path)) if os.path.exists(path) else 0


def main(stage):
    log = open(os.path.join(OUT, f"stage{stage}", "driver.log"), "a")
    def say(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}"
        print(line, flush=True); log.write(line + "\n"); log.flush()
    os.makedirs(TMP, exist_ok=True)
    spent, hours = 0.0, 0.0
    max_usd, max_h = EST_HIGH[stage][0] * STAGE_FACTOR, EST_HIGH[stage][1] * STAGE_FACTOR
    for i, (base, cell, regime, (ds, ms)) in enumerate(plan(stage)):
        cfg, path = runs_csv(base)
        cfg["grid"] = dict(cfg.get("grid", {}))
        cfg["grid"]["ext_cell"] = [cell]
        if regime is not None:
            cfg["grid"]["freeze_regime"] = [regime]
        cfg["seeds"] = {"data": [ds], "model": [ms]}
        cfg.pop("dry_run_parallel", None)
        tmp = os.path.join(TMP, f"s{stage}_{i:03d}.yaml")
        yaml.safe_dump(cfg, open(tmp, "w"), sort_keys=False)
        before = n_rows(path)
        t0 = time.time()
        say(f"[{i+1}/{len(plan(stage))}] {base} {cell} {regime or ''} seed {ds}")
        rc = subprocess.call([sys.executable, "-m", "wsl.sweep", tmp], cwd=ROOT,
                             stdout=open(os.path.join(OUT, f"stage{stage}", "sweep.log"), "a"), stderr=subprocess.STDOUT)
        dt_h = (time.time() - t0) / 3600
        new = pd.read_csv(path).iloc[before:] if os.path.exists(path) else pd.DataFrame()
        if rc != 0:
            say(f"  sweep exit code {rc}; STOP"); return 2
        if len(new) == 0:
            say("  already done (skipped)"); continue
        hours += dt_h
        for _, r in new.iterrows():
            err = r.get("errors")
            cost = float(r.get("sum_cost_usd", 0) or 0)
            mins = float(r.get("wall_time_total_s", dt_h * 3600) or 0) / 60
            spent += cost
            say(f"  {r['run_id']}: all={r.get('acc_all', float('nan')):.3f} ${cost:.2f} {mins:.1f} min"
                + (f" ERROR {err}" if isinstance(err, str) and err else ""))
            if isinstance(err, str) and err:
                say("  run error; STOP"); return 2
            if base != "ext_loop_opus.yaml" and (cost > CAP_USD or mins > CAP_MIN):
                say(f"  episode cap exceeded (${CAP_USD:.0f} / {CAP_MIN:.0f} min); STOP"); return 3
        say(f"  stage {stage} so far: ${spent:.2f} / {hours:.2f} h  (stop at ${max_usd:.0f} / {max_h:.1f} h)")
        if spent > max_usd or hours > max_h:
            say("  stage exceeds 1.5x its estimate; STOP"); return 4
    say(f"stage {stage} DONE: ${spent:.2f} nominal, {hours:.2f} h")
    return 0


if __name__ == "__main__":
    stage = int(sys.argv[1])
    os.makedirs(os.path.join(OUT, f"stage{stage}"), exist_ok=True)
    sys.exit(main(stage))
