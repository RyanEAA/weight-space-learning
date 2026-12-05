"""Run a sweep from a YAML config.

    python -m wsl.sweep configs/baselines_split_mnist.yaml            # run
    python -m wsl.sweep configs/llm_pilot.yaml --dry-run              # mock LLM + cost estimate
    python -m wsl.sweep configs/llm_pilot.yaml --max-runs 2           # first 2 runs only

YAML layout
-----------
name: my_sweep                 # results go to results/<name>/
base: {...}                    # defaults for every run (keys of runner.DEFAULTS)
grid:                          # cartesian product; values are lists
  method: [naive, er]          # (or 'grids: [{...}, {...}]' for a union of grids)
  il_type: [class, domain]
seeds: {data: [0, 1], model: [0, 1]}   # paired by index unless seed_mode: cross
seed_mode: paired              # paired | cross
budget: {max_dollars: 20}      # global cap for real LLM spend in this sweep
estimate: {...}                # assumptions for the dry-run cost model
workers: 4                     # processes for non-LLM runs (LLM runs are sequential)

Runs whose run_id already exists in results/<name>/runs.csv are skipped (resume).
Every LLM run writes its transcripts to results/<name>/episodes/.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List

import pandas as pd
import yaml

from .runner import make_run_id, merge_cfg, method_family, run_one


def expand(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    base = cfg.get("base", {})
    grids = cfg.get("grids") or [cfg.get("grid", {}) or {}]   # 'grids': union of several grids
    combos = []
    for grid in grids:
        keys = list(grid)
        combos += [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])] or [{}]
    seeds = cfg.get("seeds", {"data": [0], "model": [0]})
    if cfg.get("seed_mode", "paired") == "cross":
        pairs = list(itertools.product(seeds["data"], seeds["model"]))
    else:
        pairs = list(zip(seeds["data"], seeds["model"]))
    out = []
    for combo in combos:
        for ds, ms in pairs:
            c = copy.deepcopy(base)
            for k, v in combo.items():
                if "." in k:                       # nested override, e.g. llm.condition
                    a, b = k.split(".", 1)
                    c.setdefault(a, {})
                    c[a] = {**c[a], b: v}
                else:
                    c[k] = v
            c["data_seed"], c["model_seed"] = int(ds), int(ms)
            c["out_dir"] = os.path.join("results", cfg["name"])
            out.append(c)
    # de-duplicate (e.g. gradient methods ignore k / K)
    seen, uniq = set(), []
    for c in out:
        rid = make_run_id(c)
        if rid not in seen:
            seen.add(rid)
            uniq.append(c)
    return uniq


def _worker(cfg):
    try:
        return run_one(cfg)
    except Exception as e:  # report, don't kill the sweep
        return {"run_id": make_run_id(cfg), "errors": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def _worker_dry(cfg):
    try:
        return run_one(cfg, dry_run=True)
    except Exception as e:
        return {"run_id": make_run_id(cfg), "errors": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def append_row(path: str, row: Dict[str, Any]):
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = pd.concat([df, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)


def dry_run_report(sweep: Dict[str, Any], runs: List[Dict[str, Any]], rows: List[Dict[str, Any]]):
    from .llm.estimate import estimate_episode
    from .llm.prompts import weights_to_text
    from .llm.client import estimate_tokens

    assumptions = sweep.get("estimate", {})
    print("\n=== DRY-RUN COST ESTIMATE (mock LLM; no API calls were made) ===")
    total = 0.0
    lines = []
    for cfg, row in zip(runs, rows):
        c = merge_cfg(cfg)
        if method_family(c["method"]) != "llm" or "errors" in row and row["errors"]:
            continue
        sizes = {"system_tokens": int(row.get("mean_system_tokens_est", 0)),
                 "user_tokens": int(row.get("mean_user_tokens_est", 0)),
                 "tools_tokens": int(row.get("mean_tools_tokens_est", 0)),
                 "weights_tokens_per_model": int(row.get("mean_weights_tokens_est", 0)),
                 "n_models": 3 if c["ws_mode"] == "merge" else 2}
        est = estimate_episode(c["llm"]["condition"], sizes, c["llm"]["model"], assumptions)
        n_ep = int(row.get("n_episodes", c["n_tasks"] - 1))
        cost = est["cost_usd"] * n_ep
        total += cost
        lines.append((row["run_id"], c["llm"]["condition"], c["forward_budget"], n_ep, est, cost))
    if not lines:
        print("no LLM runs in this sweep")
        return
    print(f"{'run_id':<70} cond  K   eps  in/ep(k)  out/ep(k)  $/run")
    for rid, cond, K, n_ep, est, cost in lines:
        inp = (est["input_tokens"] + est["cache_write_tokens"] + est["cache_read_tokens"]) / 1000
        print(f"{rid[:70]:<70} {cond:4s} {K:<3d} {n_ep:<4d} {inp:8.0f}  {est['output_tokens']/1000:8.1f}  {cost:6.2f}")
    print(f"\nESTIMATED TOTAL for {len(lines)} LLM runs: ${total:.2f}  "
          f"(assumptions: {dict(assumptions) or 'defaults'}; see wsl/llm/estimate.py)")
    cap = sweep.get("budget", {}).get("max_dollars")
    if cap is not None:
        print(f"global cap in config: ${cap:.2f}  ->  {'OK' if total <= cap else 'ESTIMATE EXCEEDS CAP'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true", help="use the mock LLM and print a cost estimate")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--list", action="store_true", help="only list the runs")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        sweep = yaml.safe_load(f)
    runs = expand(sweep)
    if args.max_runs:
        runs = runs[: args.max_runs]
    out_dir = sweep.get("out_dir", os.path.join("results", sweep["name"])) + ("_dryrun" if args.dry_run else "")
    os.makedirs(out_dir, exist_ok=True)
    for c in runs:
        c["out_dir"] = out_dir
    csv_path = os.path.join(out_dir, "runs.csv")
    done = set(pd.read_csv(csv_path)["run_id"]) if os.path.exists(csv_path) and not args.dry_run else set()
    todo = [c for c in runs if make_run_id(c) not in done]
    print(f"{len(runs)} runs in sweep '{sweep['name']}', {len(done)} already done, {len(todo)} to run -> {csv_path}")
    if args.list:
        for c in runs:
            print("  ", make_run_id(c))
        return

    def _is_llm(c):
        m = merge_cfg(c)
        return (m.get("experiment") == "loop" and m["loop"]["method"] == "llm") or \
               (m.get("experiment") != "loop" and method_family(m["method"]) == "llm")
    llm_runs = [c for c in todo if _is_llm(c)]
    other = [c for c in todo if not _is_llm(c)]
    rows: Dict[str, Dict[str, Any]] = {}
    t0 = time.time()

    workers = args.workers or sweep.get("workers", max(1, (os.cpu_count() or 2) - 1))
    if other:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker, c): c for c in other}
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                rows[row["run_id"]] = row
                append_row(csv_path, row)
                print(f"[{i}/{len(other)}] {row['run_id']}  ACC={row.get('ACC', float('nan')):.3f} "
                      f"BWT={row.get('BWT', float('nan')):+.3f}  all={row.get('acc_all', float('nan')):.3f}  "
                      f"{row.get('errors', '') or ''}")

    if llm_runs and args.dry_run and sweep.get("dry_run_parallel"):
        # mock client only: no spend, so the episodes may run in parallel (one mock client per run)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker_dry, c): c for c in llm_runs}
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                rows[row["run_id"]] = row
                append_row(csv_path, row)
                print(f"[mock LLM {i}/{len(llm_runs)}] {row['run_id']}  all={row.get('acc_all', float('nan')):.3f}  "
                      f"{row.get('errors', '') or ''}", flush=True)
        llm_runs_done = llm_runs
        llm_runs = []
    else:
        llm_runs_done = None
    if llm_runs:
        from .llm.client import Ledger
        from .runner import make_client
        budget = sweep.get("budget", {})
        ledger = Ledger(os.path.join(out_dir, "ledger.json"), budget.get("max_dollars", 10.0))
        clients: Dict[str, Any] = {}          # one client per (backend, model, effort)
        for i, c in enumerate(llm_runs, 1):
            lc = merge_cfg(c)["llm"]
            key = "mock" if args.dry_run else f"{lc.get('backend', 'api')}|{lc['model']}|{lc['effort']}"
            if key not in clients:
                clients[key] = make_client(merge_cfg(c), ledger=ledger, dry_run=args.dry_run)
            client = clients[key]
            try:
                row = run_one(c, client=client, ledger=ledger, dry_run=args.dry_run)
            except Exception as e:
                row = {"run_id": make_run_id(c), "errors": f"{type(e).__name__}: {e}"}
                print(traceback.format_exc())
            rows[row["run_id"]] = row
            append_row(csv_path, row)
            print(f"[LLM {i}/{len(llm_runs)}] {row['run_id']}  ACC={row.get('ACC', float('nan')):.3f} "
                  f"BWT={row.get('BWT', float('nan')):+.3f}  all={row.get('acc_all', float('nan')):.3f} "
                  f"cost=${row.get('sum_cost_usd', 0):.3f} (sweep spent ${ledger.spent:.2f})  {row.get('errors', '') or ''}")
            if "budget:" in str(row.get("errors", "")) and "sweep spend" in str(row.get("errors", "")):
                print("global budget exhausted; stopping the sweep")
                break

    print(f"\ndone in {time.time() - t0:.1f}s; results in {csv_path}")
    if args.dry_run:
        llm_runs = llm_runs_done or llm_runs
        dry_run_report(sweep, llm_runs, [rows[make_run_id(c)] for c in llm_runs if make_run_id(c) in rows])


if __name__ == "__main__":
    main()
