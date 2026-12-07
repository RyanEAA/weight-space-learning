# Extension, stage 3: non-LLM baselines (2026-12-07)

- `configs/ext_merge_baselines.yaml` (1,128 runs), `ext_merge_hnet_hypercl.yaml` (24), `ext_loop_baselines.yaml` (204); seeds 0-2.
  Results: `../merge_baselines/runs.csv` (1,152 rows, 0 errors) and `../loop_baselines/runs.csv` (204 rows).
- Wall-clock: 79 min merge + 1 min hypercl + 3 min loop on 7 CPU workers (estimate: about 1 h, ±2x).
- **Bug fix before the results were used.** The first pass had 33 failed HNET runs and 6 wrong ones:
  - both HNET implementations' functional forward only knew the 1-D CNN and 1-2 hidden-layer MLPs;
  - 2-D CNNs (Digits, Fashion) and hypercl on every MLP crashed;
  - the reimplementation ran the 4-layer MNIST-1D MLP as a 3-layer one (wrong output layer, `hnet_ent` mnist1d-mlp last/head: 0.397 / failed).
  - Fixed in `wsl/baselines/hypernet.py` (`_FunctionalMain.__call__`) and `hypernet_hypercl.py` (`Cnn1dMainNet`). Both now match `wsl.model.forward` on all 8 cells to < 1e-7. The 1-D CNN and the 1- and 2-hidden-layer MLP paths are unchanged, so no earlier result changes.
  - Those 36 rows were removed and re-run; the first-pass file is kept as `runs_before_hnet_fix.csv`.
