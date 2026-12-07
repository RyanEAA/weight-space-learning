# Stage 2: two-task pilot (Split MNIST seed 0, task 1 = digits 0/1, task 2 = digits 2/3)

Run 2026-12-07, 13:10–16:18 on the Apple M4 (MPS), with `python -m cl_diffusion.run_gen --n-tasks 2 ...`, report by `python -m cl_diffusion.stage2_report`. Every number below is from the frozen evaluation classifier (`eval_acc` = its accuracy on 1,000 generated samples per task; FID-style distance in its feature space, against the task's **validation** images for selection and **test** images for reporting). Samples: 25 DDIM steps, no guidance (the Stage 1 validation choice). Selection criterion: the mean validation FID over both tasks after task 2.

Full table: `stage2_table.md` / `stage2_quality.csv`. Figures: `fig_task1_grids_before_after.png` (task-1 samples before and after task 2, and task-2 samples), `fig_regulariser_task2.png` (output regulariser during task 2). Per-run logs, grids and checkpoints: `../runs/split_mnist/seed0/<run>/`.

## Main result

| run | task 1 acc before → after task 2 | task 1 FID (test) before → after | task 2 acc | task 2 FID (test) | val-FID mean |
|---|---|---|---|---|---|
| A-diff, 1:1 replay | 0.959 → 0.940 | 10.7 → 23.6 | 0.963 | 18.6 | 22.1 |
| **A-diff, 2:1 replay (chosen)** | 0.959 → 0.939 | 10.7 → 22.0 | 0.955 | 16.1 | **17.9** |
| B-reg, design (ii) FiLM only (Stage 0 default) | 0.961 → 0.956 | 16.0 → 17.0 | **0.498** | 191.2 | 101.7 |
| B-reg, design (ii) + generated LoRA, lr 3e-4 | 0.938 → 0.941 | 21.2 → 20.2 | 0.538 | 152.2 | 82.4 |
| B-reg, + LoRA, lr 1e-3 (β 0.01 / 0.003 / 0.001) | 0.938 → 0.940–0.941 | 21.2 → 20.3–20.7 | 0.830 / 0.817 / 0.838 | 57.5 / 59.0 / 47.4 | 36.6 / 37.4 / 31.9 |
| B-reg, + LoRA, lr 1e-3, **β = 0** (no regulariser; diagnostic) | 0.938 → **0.014** | 21.2 → 980.8 | 0.916 | 22.2 | 495.1 |
| **B-reg, + LoRA, lr 3e-3, β 0.01 (chosen)** | 0.938 → **0.941** | 21.2 → 20.6 | **0.882** | 31.8 | **24.7** |
| B-reg, design (i) full chunked hypernetwork, lr 3e-4 | 0.925 → 0.904 | 38.1 → 51.6 | 0.759 | 223.5 | 137.6 |
| B-embed-only, + LoRA, lr 3e-4 | 0.938 → 0.942 | 21.2 → 20.1 | **0.022** | 1067.4 | 547.4 |

B-embed-only with the chosen lr 3e-3 is part of the Stage 3 run of seed 0 (its after-task-2 row is in `../runs/split_mnist/seed0/b_embed_only_lora_lr3e-3/quality.csv`).

**Reading.**

* **Retention.** Every B-reg variant keeps task 1 intact: its samples after task 2 are visually identical to those before (figure), and accuracy and FID do not move (0.938 → 0.941). Without the regulariser (β = 0) task 1 is destroyed (0.014), so the protection comes from the output regulariser, not from the frozen backbone alone. A-diff loses 2 points and its task-1 FID doubles (10.7 → 22–24) after one task of self-replay.
* **Fitting a new task is B's problem.** The Stage 0 default (FiLM only on a backbone frozen after task 1) cannot fit digits 2/3: samples are malformed (0.498, FID 191). This met the pre-declared fallback condition (task-2 accuracy < 0.85), so the fallback from the Stage 0 design was applied: the hypernetwork also generates rank-4 adapters (ΔW = 0.005·A·B) for both 3×3 convolutions of every residual block, still under the regulariser, backbone still frozen after task 1. With the task-1 learning rate (3e-4) the adapters still underfit (0.538); a larger learning rate for tasks ≥ 2 fixes most of it (1e-3: 0.83; 3e-3: 0.882). With β = 0 the same adapters reach 0.916, so the remaining gap is the regulariser's pull, not capacity. β ∈ {0.001, 0.003, 0.01} changed little at lr 1e-3; 0.01 (hypercl's default) is kept with lr 3e-3, the best validation FID of all B runs.
* **Design (i)** (the hypernetwork generates all 757k denoiser weights) is worse already on task 1 (FID 38 vs. 21) and on task 2 (0.759), and each step costs about twice as much. It was run at the default learning rate only; it lost on validation and was not pursued further.
* **B-embed-only fails outright** at lr 3e-4 (0.022: a new embedding alone, through a frozen hypernetwork, does not produce digits 2/3). Stage 3 runs it with the chosen lr 3e-3 as pre-registered.
* **Regulariser curve** (`fig_regulariser_task2.png`): with FiLM only the regulariser stays at 1e-3 (nothing moves); with adapters it settles around 0.1–10 depending on the learning rate, i.e. θ moves substantially and the regulariser keeps pulling the old task's outputs back.

## Choices carried into Stages 3 and 4 (all made on validation)

| choice | value | basis |
|---|---|---|
| A-diff replay ratio (generated : real per batch) | **2:1** | mean val FID 17.9 vs 22.1 at 1:1 |
| B design | **(ii) + generated LoRA adapters (rank 4) on all block convolutions**, backbone frozen after task 1 | the Stage 0 fallback; FiLM-only failed the fit threshold, design (i) had val FID 137.6 |
| B learning rate | 3e-4 on task 1 (backbone + θ + e₁), **3e-3 on tasks ≥ 2** (θ and e_t) | val FID 24.7 vs 36.6 (1e-3) and 82.4 (3e-4) |
| β (output regulariser) | **0.01** | β ∈ {0.001, 0.003, 0.01} within 6 FID points at lr 1e-3; hypercl default kept |
| task-embedding size | 32 (not swept) | the planned {32, 64} sweep was dropped after the FiLM-only design failed; see methods note |
| samples / guidance | 25 DDIM steps, w = 0 | Stage 1 validation choice |

MNIST-1D (Stage 4) uses the same choices; nothing was re-tuned on its validation split except what B2 selects per run.

## Time

* Wall-clock 3.1 h (13:10–16:18), against the 0.8 h estimate for the three pilot runs. It includes the work the estimate put into Stage 3's seed-0 validation sweeps (A-diff 2:1, B β/embedding sweep, design (i): 2.8 h budgeted) and the fallback runs; against the combined 3.6 h it is within budget.
* Throughput was reduced throughout by contention: the architecture project's CPU baselines (7 workers, load average 9–12) ran until about 14:40, and 2–5 MPS processes shared the GPU. Single steps took 0.22–0.46 s instead of the 0.10 s measured alone; the MPS GPU is the bottleneck, so parallel processes did not raise total throughput by much (+28 % for two processes alone, measured).
* No single run came near the 2 GPU-hour cap (longest: A-diff 2:1 task 2, 43 min wall).

## Not done / caveats

* One seed: these are selection runs, not evidence.
* The B-reg FiLM-only and B-embed-only FiLM runs of the original plan: B-reg FiLM-only ran (row 3); B-embed-only FiLM-only was stopped at step ~1,000 of task 2 once B-reg FiLM-only had failed (an embedding-only variant of a design whose full variant cannot fit task 2 adds nothing).
