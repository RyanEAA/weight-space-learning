# Extension, stage 2: dry-run and cost estimate (gate)

Seeds 0, 1, 2 throughout (Amendment 1, README). No API call was made.

**Numbers:** `stage2_estimate.md` (and `.csv`), made by `scripts/ext_stage2_estimate.py`.
**Dry-run logs:** `dryrun_*.log`.

## What the dry-run exercised

- **Merge: `configs/ext_merge_opus.yaml` + `ext_merge_opus_budget.yaml`.** 78 episodes through the real harness with the mock backend, no errors.
  - 8 cells × 3 regimes × 3 seeds at K=25, plus K=0 and K=10 on MNIST-1D MLP full.
  - Exercised: W_A/W_B training per cell (validation split, frozen stage 1 settings), prompts, tool list, weight dumps, tool calls and freezing refusals.
- **Loop: `configs/ext_loop_opus.yaml`.** 12 runs (4 MLP cells × 3 seeds), no errors.
  - 7 check-ins per run, K=25 shared across the check-ins (`loop.budget_mode: total`); the budget left is passed from one check-in to the next.
  - Probe set: 10 new + 10 old examples per class. Old-class inputs are hidden (ids and labels only, as in the merge harness). No sandbox.
- **Stage 3 configs, listed only (not run):**
  - `ext_merge_baselines.yaml`: 1,128 runs.
  - `ext_merge_hnet_hypercl.yaml`: 24 runs.
  - `ext_loop_baselines.yaml`: 204 runs, including random, magnitude and Fisher masks at 10/25/50/90 % of the weights.

## Totals (nominal $, plan-billed claude-cli)

| stage | Opus episodes (loop runs) | $ low - high | hours low - high |
|---|---|---|---|
| 3 non-LLM | 0 | 0 | about 1 h on 8 CPU workers (CPU estimate, ±2×) |
| 4 pilots | 1 (1) | 14 - 25 | 0.8 - 1.5 |
| 5 MNIST-1D MLP | 15 (3) | 91 - 139 | 5.5 - 8.2 |
| 6 Digits / Synthetic / Fashion / MNIST-1D CNN | 63 (9) | 363 - 453 | 20 - 26 |
| **4-6 total** | **78 (12)** | **455 - 592** | **26 - 34** |

The spec expected about 150 episodes at 5 seeds. At 3 seeds the count is 78 merge episodes plus 12 loop runs (84 check-in sessions).

## Points for the gate

1. **Loop runs vs. the per-episode caps ($15 / 60 min).**
   - A loop run is 7 harness sessions. If each check-in costs about as much as a measured K=0 merge episode ($2.16, 8 min), one run costs $15-17 and takes about 56-62 min. That is at or above both caps.
   - The low estimate (half that per check-in) is $7.6 and 28 min.
   - Options:
     - (a) apply the caps per check-in session;
     - (b) cap each check-in at 20 tool calls, which keeps a run near $10 / 40 min;
     - (c) keep the caps per run and stop a run that hits them.
   - Recommendation: (b), with (c) as the hard stop.
2. **Check-in schedule vs. epoch length.** Task B steps per epoch at batch 64:

   | dataset | steps per epoch | end of epoch 1 | end of epoch 3 | check-ins in order |
   |---|---|---|---|---|
   | MNIST-1D | 33 | step 33 | step 99 | 0, 5, 10, 20, 33, 40, 99 |
   | Digits | 9 | step 9 | step 27 | 0, 5, 9, 10, 20, 27, 40 |
   | Synthetic | 33 | step 33 | step 99 | as MNIST-1D |
   | Fashion | 391 | step 391 | step 1,173 | 0, 5, 10, 20, 40, 391, 1,173 |

   Step 40 therefore falls after epoch 1 on three of the four datasets. All seven check-ins are kept, sorted by step. Nothing else changes.
3. **Large networks in the harness.** The MNIST-1D MLP (23,530 weights) and both Fashion networks (20-23k) have weight dumps of 52-61k tokens per model.
   - `get_weights` returns at most 2,500 numbers per call and refuses larger slices; it never truncates silently. Reading every layer of old, new and working once takes about 28 calls of the 60-call cap. `weight_stats` and `describe_model` give whole-layer summaries in one call.
   - Transcript logs now keep tool results up to 200,000 characters (was 20,000) and record each result's length. No result was cut in the dry-run (largest 10.7k characters). What the model receives was never cut.
4. **Prompt template.** The template is the main experiment's, unchanged. Only the dataset name, architecture description and example layout change: Digits and Fashion examples are shown as 8×8 / 14×14 grids, like Split MNIST.
   - The template's opening sentence says "A small MLP" for both families, as it did for the 3k CNN in every earlier run. It is left unchanged so the harness stays identical; describe_model gives the exact architecture.
5. **HNET+ENT settings in the new cells.** The hypernetwork trains for the cell's epochs. Other settings are as in the main experiment (hypercl: β 0.01; reimplementation: β 0.3). They are not tuned per cell, to keep stage 3 cheap; this is flagged in the tables.
6. **The new MNIST-1D CNN (0.927)** has no stage of its own in the spec's staging. Its 9 merge episodes are listed under stage 6 (about $42).

## Gate decision (2026-12-07)

The user approved running the experiments ("run the experiments"). Applied as recommended:

- **Loop caps:** option (b) + (c). Each check-in session is capped at 20 tool calls (`caps.max_tool_calls: 20`, 40 CLI turns, 30-min timeout). A run stops editing once it reaches $15 nominal or 60 min (`loop.run_cap_usd`, `loop.run_cap_min` in `wsl/loop.py`); its remaining check-ins are skipped and logged with `skipped_cap`, and training continues unchanged.
- **Check-in order:** all seven check-ins kept, sorted by step.
- **MNIST-1D CNN:** 9 merge episodes in stage 6.
- **Execution:** `scripts/ext_run_opus.py 4|5|6` runs one episode at a time. It stops on an episode over $15 or 60 min, on a run error, or when a stage passes 1.5x its high estimate.
