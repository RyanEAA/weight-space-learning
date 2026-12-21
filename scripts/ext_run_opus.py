#!/usr/bin/env python
"""Extension stages 4-6: run the Opus episodes one at a time through wsl.sweep, with the caps.

Each episode (merge) or loop run is its own sweep invocation built from the stage's base config
(configs/ext_merge_opus.yaml, ext_merge_opus_budget.yaml, ext_loop_opus.yaml) with the grid narrowed to one
cell / regime / seed, so results land in the same runs.csv and the sweep's resume logic skips finished runs
(the stage-4 pilots are therefore seed 0 of stage 5). After every run the driver checks the caps and stops:
  - merge episode > 60 min or > $15 nominal; loop run > 60 min or > $15 (run cap, wsl/loop.py)
  - stage total > 1.5x the high stage-2 estimate ($ or hours)
Amendment 2 (README, 2026-12-20): the remaining fashion14 runs (merge and loop) use $25 / 75 min instead; stage 6
was reordered so the 23 runs left after the 2026-12-08 stop go mnist1d/cnn -> fashion14/mlp -> fashion14/cnn ->
fashion14 loop, and the stage total includes the stage-6 rows already in runs.csv (the stage limit stays $680).
2026-12-20 restart: a run stopped by the plan's session/usage limit is moved out of runs.csv into
runs_errored_<date>.csv (its transcript renamed *_errored_<time>.jsonl), the driver sleeps until the reset time in
the CLI message (+5 min; 60 min if none) and retries it, at most 4 times; its cost still counts toward the stage.
Model-ID check: every model ID in a run's CLI events (init, assistant messages, result modelUsage) must equal
llm.model, otherwise STOP. --only base:cell[,...] restricts the plan (e.g. ext_merge_opus.yaml:mnist1d/cnn).
Usage: python scripts/ext_run_opus.py 4|5|6 [--only base:cell,...]
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time

import pandas as pd
import yaml
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/ext_arch_datasets")
TMP = os.path.join(OUT, "stage_runs_tmp")
SEEDS = [(0, 10), (1, 11), (2, 12)]
REGIMES = ["full", "last", "head"]
# high end of results/ext_arch_datasets/stage2/stage2_estimate.md
EST_HIGH = {4: (25, 1.5), 5: (139, 8.2), 6: (453, 26.0)}
CAP_USD, CAP_MIN, STAGE_FACTOR = 15.0, 60.0, 1.5
# Amendment 2: larger networks (20-23k weights), higher reading cost
CELL_CAPS = {"fashion14/mlp": (25.0, 75.0), "fashion14/cnn": (25.0, 75.0)}
LIMIT_RE = re.compile(r"(session|usage|weekly) limit|rate.limit", re.I)
RESET_RE = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*([ap]m)\s*\(([^)]+)\)", re.I)
MAX_PAUSES = 4


def caps(cell):
    return CELL_CAPS.get(cell, (CAP_USD, CAP_MIN))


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
        # order of Amendment 2; runs already in runs.csv are skipped
        for cell in ["sklearn_digits", "synthetic"]:
            for fam in ["mlp", "cnn"]:
                for s in SEEDS:
                    for r in REGIMES:
                        runs.append(("ext_merge_opus.yaml", f"{cell}/{fam}", r, s))
            for s in SEEDS:
                runs.append(("ext_loop_opus.yaml", f"{cell}/mlp", None, s))
        for s in SEEDS:
            for r in REGIMES:
                runs.append(("ext_merge_opus.yaml", "mnist1d/cnn", r, s))
        for fam in ["mlp", "cnn"]:
            for s in SEEDS:
                for r in REGIMES:
                    runs.append(("ext_merge_opus.yaml", f"fashion14/{fam}", r, s))
        for s in SEEDS:
            runs.append(("ext_loop_opus.yaml", "fashion14/mlp", None, s))
    return runs


def runs_csv(base):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", base)))
    return cfg, os.path.join(ROOT, cfg["out_dir"], "runs.csv")


def n_rows(path):
    return len(pd.read_csv(path)) if os.path.exists(path) else 0


def prior_spend(stage):
    """$ and hours of this stage's runs already in the runs.csv files (so a restart keeps the stage total)."""
    usd, h = 0.0, 0.0
    for base in sorted({b for b, *_ in plan(stage)}):
        _, path = runs_csv(base)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        want = {(c, r, ds) for b, c, r, (ds, _) in plan(stage) if b == base}
        for _, r in df.iterrows():
            reg = r.get("freeze_regime") if base != "ext_loop_opus.yaml" else None
            reg = None if not isinstance(reg, str) else reg
            if (r["ext_cell"], reg, int(r["data_seed"])) in want:
                usd += float(r.get("sum_cost_usd", 0) or 0)
                h += float(r.get("wall_time_total_s", 0) or 0) / 3600
    return usd, h


def errored_paths(base):
    _, path = runs_csv(base)
    return sorted(glob.glob(os.path.join(os.path.dirname(path), "runs_errored_*.csv")))


def seconds_until_reset(msg):
    """Seconds until the reset time in a CLI limit message, +5 min; 60 min if it cannot be parsed."""
    m = RESET_RE.search(msg or "")
    if not m:
        return 3600
    h, mi, ap, tz = int(m.group(1)) % 12, int(m.group(2) or 0), m.group(3).lower(), m.group(4)
    h += 12 if ap == "pm" else 0
    try:
        now = dt.datetime.now(ZoneInfo(tz))
    except Exception:
        return 3600
    reset = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    if reset <= now:
        reset += dt.timedelta(days=1)
    return (reset - now).total_seconds() + 300


def move_errored(path, run_id):
    """Move the row of run_id from runs.csv to runs_errored_<date>.csv and rename its transcripts."""
    df = pd.read_csv(path)
    bad = df[df["run_id"] == run_id]
    dest = os.path.join(os.path.dirname(path), f"runs_errored_{time.strftime('%Y-%m-%d')}.csv")
    bad.to_csv(dest, mode="a", header=not os.path.exists(dest), index=False)
    df[df["run_id"] != run_id].to_csv(path, index=False)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for f in glob.glob(os.path.join(os.path.dirname(path), "episodes", f"{run_id}*.jsonl")):
        if "_errored_" not in f:
            os.rename(f, f[:-len(".jsonl")] + f"_errored_{stamp}.jsonl")
    return dest


def model_ids(out_dir, run_id):
    """Every model ID the CLI reported for a run (init event, assistant messages, result modelUsage)."""
    ids = set()
    for f in glob.glob(os.path.join(out_dir, "episodes", f"{run_id}*.jsonl")):
        if "_errored_" in f:
            continue
        for line in open(f):
            ev = json.loads(line).get("event")
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "system" and ev.get("subtype") == "init" and ev.get("model"):
                ids.add(ev["model"])
            elif ev.get("type") == "assistant":
                mid = (ev.get("message") or {}).get("model")
                if mid and mid != "<synthetic>":
                    ids.add(mid)
            elif ev.get("type") == "result":
                ids.update((ev.get("modelUsage") or {}).keys())
    return ids


def main(stage, only=None):
    log = open(os.path.join(OUT, f"stage{stage}", "driver.log"), "a")
    def say(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}"
        print(line, flush=True); log.write(line + "\n"); log.flush()
    os.makedirs(TMP, exist_ok=True)
    spent, hours = prior_spend(stage)
    for base in sorted({b for b, *_ in plan(stage)}):
        for f in errored_paths(base):
            e = pd.read_csv(f)
            spent += float(e["sum_cost_usd"].fillna(0).sum())
            hours += float(e["wall_time_total_s"].fillna(0).sum()) / 3600
    say(f"start: {spent:.2f} $ / {hours:.2f} h of stage {stage} already spent (runs.csv + runs_errored_*.csv)"
        + (f"; only {sorted(only)}" if only else ""))
    max_usd, max_h = EST_HIGH[stage][0] * STAGE_FACTOR, EST_HIGH[stage][1] * STAGE_FACTOR
    for i, (base, cell, regime, (ds, ms)) in enumerate(plan(stage)):
        if only and f"{base}:{cell}" not in only:
            continue
        pauses = 0
        while True:
            rc = run_one(stage, i, base, cell, regime, ds, ms, say)
            if rc[0] == "pause" and pauses < MAX_PAUSES:
                pauses += 1
                spent += rc[1]; hours += rc[2]
                wait = seconds_until_reset(rc[3])
                say(f"  plan limit hit; row moved to {os.path.basename(rc[4])}; pause {pauses}/{MAX_PAUSES}: "
                    f"sleeping {wait / 60:.0f} min, then retrying this run")
                time.sleep(wait)
                continue
            break
        if rc[0] == "pause":
            say("  plan limit hit too often; STOP"); return 5
        if rc[0] == "stop":
            return rc[1]
        if rc[0] == "skip":
            continue
        spent += rc[1]; hours += rc[2]
        if rc[3] is not None:
            return rc[3]
        say(f"  stage {stage} so far: ${spent:.2f} / {hours:.2f} h  (stop at ${max_usd:.0f} / {max_h:.1f} h)")
        if spent > max_usd or hours > max_h:
            say("  stage exceeds 1.5x its estimate; STOP"); return 4
    say(f"stage {stage} {'selection ' if only else ''}DONE: ${spent:.2f} nominal, {hours:.2f} h")
    return 0


def run_one(stage, i, base, cell, regime, ds, ms, say):
    """One sweep invocation. Returns ('skip',) | ('stop', code) | ('pause', $, h, msg, dest) |
    ('ok', $, h, stop code or None)."""
    cfg, path = runs_csv(base)
    cfg["grid"] = dict(cfg.get("grid", {}))
    cfg["grid"]["ext_cell"] = [cell]
    if regime is not None:
        cfg["grid"]["freeze_regime"] = [regime]
    cfg["seeds"] = {"data": [ds], "model": [ms]}
    cfg.pop("dry_run_parallel", None)
    cap_usd, cap_min = caps(cell)
    if base == "ext_loop_opus.yaml":
        cfg["base"]["loop"]["run_cap_usd"], cfg["base"]["loop"]["run_cap_min"] = cap_usd, cap_min
    elif cell in CELL_CAPS:
        cfg["base"]["llm"]["cli"]["timeout_s"] = int(cap_min * 60)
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
        say(f"  sweep exit code {rc}; STOP"); return ("stop", 2)
    if len(new) == 0:
        say("  already done (skipped)"); return ("skip",)
    usd = 0.0
    for _, r in new.iterrows():
        err = r.get("errors")
        cost = float(r.get("sum_cost_usd", 0) or 0)
        mins = float(r.get("wall_time_total_s", dt_h * 3600) or 0) / 60
        usd += cost
        say(f"  {r['run_id']}: all={r.get('acc_all', float('nan')):.3f} ${cost:.2f} {mins:.1f} min"
            + (f" ERROR {err}" if isinstance(err, str) and err else ""))
        if isinstance(err, str) and err:
            if LIMIT_RE.search(err):
                return ("pause", usd, dt_h, err, move_errored(path, r["run_id"]))
            say("  run error; STOP"); return ("stop", 2)
        ids = model_ids(os.path.join(ROOT, cfg["out_dir"]), r["run_id"])
        want = cfg["base"]["llm"]["model"]
        if ids != {want}:
            say(f"  model-ID check FAILED: CLI reported {sorted(ids)}, expected {want}; STOP"); return ("ok", usd, dt_h, 6)
        say(f"  model-ID check ok ({want})")
        if base != "ext_loop_opus.yaml" and (cost > cap_usd or mins > cap_min):
            say(f"  episode cap exceeded (${cap_usd:.0f} / {cap_min:.0f} min); STOP"); return ("ok", usd, dt_h, 3)
    return ("ok", usd, dt_h, None)


if __name__ == "__main__":
    stage = int(sys.argv[1])
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    os.makedirs(os.path.join(OUT, f"stage{stage}"), exist_ok=True)
    sys.exit(main(stage, only))
