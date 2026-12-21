# Stage 3: Split MNIST (5 tasks of 2 digits), seeds 0–2

Run in two parts on the Apple M4 (MPS): 2026-12-07/08 (seed 0, most of seed 1, all baselines on CPU; `lane*.log`, `baselines_chain.log`), then resumed from the per-task checkpoints on 2026-12-20, 02:27–07:09, with `resume_stage3.sh` (`resume2_laneA.log`, `resume2_laneB.log`). The resume ran in parallel with the extension's Opus episodes, and no run reported an error. Configuration is the Stage 2 selection, unchanged: A-diff with 2:1 replay; B = design (ii) plus generated rank-4 LoRA adapters, lr 3e-3 for tasks ≥ 2, β 0.01; 25 DDIM steps. The replay solver is the MLP 784-400-400-10 (20 epochs per task). Every choice inside B2 was made on the validation split (methods note, item 14).

**This is where the pre-registered criteria are judged** (`README_section.md`, written 2026-12-04). Statistics: 3 paired seeds, mean ± 95 % t-interval (t = 4.30). A criterion that is NOT MET is not evidence of no effect.

Tables and figures come from `../summary.md`, `../split_mnist_classification.csv`, `../split_mnist_generator_quality.csv` and `../paired_differences.csv`, all made by `python -m cl_diffusion.summarize` (`summarize.log`). Accuracies are in %; differences are in points.

## Pre-registered criteria

| criterion | comparison | mean ± CI | per seed (0, 1, 2) | verdict |
|---|---|---|---|---|
| **B1** generator forgetting | B-reg − A-diff, task-1 sample accuracy after task 5 | +8.0 ± 9.4 | +4.0, +11.5, +8.5 | **NOT MET** (CI includes 0) |
| B1, secondary | A-diff − B-reg, task-1 test FID (positive = B-reg better) | +84 ± 121 | +35, +133, +86 | reported only |
| **B2** generate-and-compare | B2(B-reg) − HNET+ENT (authors' hypercl), CL3; needs ≥ +2 with CI excluding 0 | +13.5 ± 57.2 | +7.2, +39.0, −5.6 | **NOT MET** |
| **B3** replay | B-reg replay − A-diff replay, CL3 | +5.5 ± 51.5 | −1.8, +28.8, −10.7 | **NOT MET** |
| B3 (CL1 / CL2) | same, CL1 / CL2 | −0.2 ± 1.6 / +5.4 ± 14.4 | — | NOT MET / NOT MET |
| **Embedding-only claim** | B-embed-only − B-reg, CL3 (B2); claim holds if within 3 points | −56.3 ± 36.7 | −54.9, −71.7, −42.3 | **NOT MET** |

**Reading.**

* **B1.** The direction is consistent: B-reg keeps task-1 samples better than A-diff in all three seeds. B-reg's task-1 accuracy stays at 94.7 % from task 1 to task 5, while A-diff drops from 95.4 % to 86.7 %. The seed-to-seed spread of the difference (4 to 11.5 points) is too large for a 3-seed interval to exclude zero. FID points the same way in every seed.
* **B2 and B3** are driven by one weak B-reg seed. In **seed 2**, B-reg's match network ends at pair accuracies of 0.50–0.81 after task 5 (`resume2_laneB.log`), and B2 falls to 59.5 % (seed 0 76.1 %, seed 1 95.6 %). B-reg replay shows the same pattern: 57.1 % on seed 2 against 80.0 % and 88.5 %. A-diff is weakest on seed 1 instead (59.7 % CL3; task-1 FID 154). The paired intervals therefore span roughly ±50 points.
* **The embedding-only claim fails clearly.** B-embed-only keeps task 1, which is identical to B-reg because task 1 is shared. With the backbone frozen and only a new embedding per task, though, it cannot generate tasks 2–5: mean sample accuracy over tasks after task 5 is 20.0 % against 61.2 % for B-reg. Its CL3 is near chance (B2 20.8 %, replay 26.2 %). This repeats the Stage 2 finding that FiLM/embedding alone cannot fit new tasks.

### Note added 2026-12-20: B1 favours B-reg partly because B-reg fails to learn later tasks

The B1 criterion measures only task-1 sample quality after the final task. Per-task quality (below) shows that the two generators fail in opposite ways:

* **A-diff** forgets the oldest task and keeps the recent ones (task 1: 86.7 %, tasks 4–5: 92.7–95.8 %).
* **B-reg** keeps task 1 (94.7 %) but learns each new task worse: 85.6 % on task 2, 74.5 % on task 3, 35.2 % on task 4 (seeds 0 and 2 have already collapsed there: 17.3 % and 9.0 %), and 16.1 % on task 5. Its FID rises from 27 to 344.
* **B-embed-only** never learns tasks 2–5 at all (0.5–2.1 %).

B-reg's advantage on B1 is therefore partly a stability–plasticity trade-off: the regulariser and the frozen backbone protect task 1, and the same constraints stop later tasks from being learned well. B1 as pre-registered does not capture this. **The pre-registered verdicts above are unchanged.** The per-task tables are added for interpretation only. B-reg's classifiers still reach 77–83 % CL3 despite the poor late-task samples. One plausible reason is that the diffusion-classifier rule compares denoising errors and does not need good samples. That explanation has not been tested.

**Sample accuracy per task after the final task** (frozen evaluation classifier's accuracy on 1,000 generated samples per task, %; mean ± 95 % CI, then seeds 0 / 1 / 2):

| generator | task 1 (0/1) | task 2 (2/3) | task 3 (4/5) | task 4 (6/7) | task 5 (8/9) |
|---|---|---|---|---|---|
| B-reg | 94.7 ± 2.8 (95.0 / 95.6 / 93.4) | 85.6 ± 8.8 (88.5 / 86.7 / 81.7) | 74.5 ± 17.2 (70.8 / 82.5 / 70.3) | 35.2 ± 95.3 (17.3 / 79.2 / 9.0) | 16.1 ± 7.5 (12.6 / 17.9 / 17.8) |
| B-embed-only | 94.5 ± 3.6 (95.1 / 95.6 / 92.9) | 1.9 ± 3.8 (0.7 / 1.3 / 3.6) | 0.5 ± 0.3 (0.4 / 0.6 / 0.6) | 2.1 ± 1.7 (1.3 / 2.4 / 2.5) | 1.0 ± 1.5 (0.4 / 1.0 / 1.6) |
| A-diff | 86.7 ± 9.4 (91.0 / 84.1 / 84.9) | 89.4 ± 4.1 (91.3 / 88.3 / 88.6) | 91.0 ± 2.9 (91.6 / 91.8 / 89.7) | 95.8 ± 4.0 (94.9 / 97.7 / 94.9) | 92.7 ± 9.9 (94.8 / 88.1 / 95.2) |
| A-per-task | 97.7 ± 2.7 (98.5 / 96.5 / 98.2) | 93.4 ± 3.2 (94.8 / 93.0 / 92.3) | 95.8 ± 4.3 (93.9 / 97.3 / 96.2) | 97.0 ± 2.9 (97.8 / 97.6 / 95.7) | 92.8 ± 7.1 (90.4 / 92.1 / 96.0) |

**FID per task after the final task** (evaluation-classifier features vs. the task's test images; lower is better):

| generator | task 1 | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|
| B-reg | 26.6 ± 24.9 (20.1 / 21.6 / 38.2) | 41.7 ± 29.5 (28.1 / 50.2 / 46.7) | 140.7 ± 24.4 (143.0 / 130.0 / 149.3) | 313.9 ± 446.5 (425.9 / 106.6 / 409.3) | 344.1 ± 119.0 (394.5 / 338.7 / 299.1) |
| B-embed-only | 27.2 ± 29.2 (19.3 / 21.6 / 40.7) | 1149 ± 259 (1081 / 1269 / 1097) | 1097 ± 448 (1038 / 1299 / 953) | 852 ± 366 (797 / 1018 / 739) | 911 ± 355 (867 / 1070 / 795) |
| A-diff | 111.0 ± 126.2 (55.0 / 154.1 / 123.7) | 71.5 ± 37.0 (54.6 / 77.2 / 82.7) | 50.2 ± 48.2 (30.1 / 68.9 / 51.4) | 21.6 ± 10.5 (21.3 / 25.9 / 17.5) | 18.8 ± 29.2 (14.2 / 32.1 / 10.0) |
| A-per-task | 13.9 ± 8.6 (14.8 / 16.7 / 10.0) | 35.6 ± 60.1 (15.7 / 28.7 / 62.5) | 35.8 ± 52.8 (50.3 / 45.8 / 11.4) | 23.4 ± 18.8 (15.5 / 24.0 / 30.6) | 24.2 ± 27.2 (22.0 / 36.1 / 14.5) |

Source: `../split_mnist_generator_quality.csv` (rows with after_task = 4).

## Exploratory results

| comparison (CL3) | mean ± CI | per seed |
|---|---|---|
| diffusion classifier (B-reg) − HNET+ENT (authors' hypercl) | +19.7 ± 28.7 | +14.5, +32.9, +11.7 |
| A-diff replay − A-VAE replay | −23.3 ± 27.4 | −11.4, −33.1, −25.4 |
| A-diff replay − ER (A-matched buffer) | −18.2 ± 28.4 | −5.7, −28.0, −20.7 |
| B-reg − A-per-task, task-1 sample accuracy | −3.1 ± 4.9 | — |

* **The diffusion-classifier rule on B-reg** (lowest denoising error; no match network) is the most stable B-side classifier. It reaches 83.2 ± 15.8 % CL3, task inference 86.7 %, and its weakest seed is 76.8 %. It beats HNET+ENT in every seed, but the interval still includes zero. This was also the best B-side rule on MNIST-1D (Stage 4).
* **A-VAE replay is the best generative replay on Split MNIST** (93.1 ± 0.5 % CL3), ahead of ER with the A-matched buffer (87.9 %). A-diff replay ranks last of the A methods (69.8 ± 27.8 %). A-per-task replay reaches 84.6 %. On MNIST-1D the order was reversed: A-VAE was weakest there, with a Gaussian decoder.
* **Memory-matched ER.** ER with the B-matched buffer (117,824 floats, 15 images per class) reaches 65.1 %. On mean CL3, B2(B-reg) at 77.0 % and the diffusion classifier at 83.2 % beat it with the same memory, but only the diffusion classifier does so in every seed.

## Tables (from `../summary.md`)

### Generator quality (B1)

| generator | task-1 acc after task 1 | task-1 acc after final | task-1 FID after final | mean acc over tasks after final | mean FID after final |
|---|---|---|---|---|---|
| A-diff | 95.4 ± 1.1 | 86.7 ± 9.4 | 111.0 ± 126.2 | 91.1 ± 3.5 | 54.6 ± 45.8 |
| A-VAE | 99.8 ± 0.3 | 99.4 ± 1.5 | 66.0 ± 27.3 | 96.0 ± 2.1 | 112.7 ± 28.3 |
| A-per-task | 97.6 ± 0.9 | 97.7 ± 2.7 | 13.9 ± 8.6 | 95.4 ± 0.8 | 26.6 ± 8.4 |
| B-reg | 94.7 ± 2.0 | 94.7 ± 2.8 | 26.6 ± 24.9 | 61.2 ± 24.2 | 173.4 ± 96.2 |
| B-embed-only | 94.7 ± 2.0 | 94.5 ± 3.6 | 27.2 ± 29.2 | 20.0 ± 0.9 | 807.0 ± 280.2 |

### Final average accuracy, CL1 / CL2 / CL3 (n = 3 for every row)

| family | method | CL1 | CL2 | CL3 | CL3 task inference |
|---|---|---|---|---|---|
| baseline | joint (upper ref.) | 99.8 ± 0.1 | 98.8 ± 0.5 | 98.0 ± 0.3 |  |
| baseline | ER (A-matched buffer) | 99.4 ± 0.3 | 93.5 ± 1.0 | 87.9 ± 1.3 |  |
| baseline | ER (B-matched buffer) | 99.1 ± 0.3 | 82.1 ± 2.0 | 65.1 ± 2.7 |  |
| baseline | A-GEM | 98.9 ± 0.5 | 78.7 ± 3.6 | 69.4 ± 8.0 |  |
| baseline | EWC | 95.8 ± 3.5 | 59.9 ± 1.5 | 19.9 ± 0.0 |  |
| baseline | SI | 99.4 ± 0.3 | 62.1 ± 4.3 | 19.9 ± 0.0 |  |
| baseline | LwF | 99.8 ± 0.1 | 77.2 ± 2.4 | 19.9 ± 0.1 |  |
| baseline | naive | 93.9 ± 11.3 | 57.6 ± 1.2 | 19.9 ± 0.1 |  |
| hnet | HNET+ENT (authors' hypercl) | 99.7 ± 0.1 | 85.6 ± 3.7 | 63.5 ± 15.7 | 63.5 ± 15.7 |
| A | A-VAE replay | 99.4 ± 0.2 | 96.4 ± 0.9 | 93.1 ± 0.5 |  |
| A | A-per-task replay | 99.6 ± 0.1 | 93.7 ± 5.0 | 84.6 ± 5.4 |  |
| A | A-diff replay | 98.7 ± 0.8 | 86.4 ± 10.4 | 69.8 ± 27.8 |  |
| B3 | B-reg replay | 98.5 ± 2.3 | 91.8 ± 8.0 | 75.2 ± 40.3 |  |
| B3 | B-embed-only replay | 76.9 ± 3.5 | 75.4 ± 2.3 | 26.2 ± 9.4 |  |
| B2 | B2 (B-reg; = sampling variant in all seeds) | 97.7 ± 6.0 | 94.2 ± 14.3 | 77.0 ± 44.9 | 77.5 ± 44.4 |
| B2 | B2 SDEdit (B-reg) | 84.1 ± 19.2 | 79.1 ± 24.4 | 58.0 ± 40.7 | 62.6 ± 37.8 |
| B2 | diffusion classifier (B-reg) | 94.6 ± 4.4 | 90.6 ± 8.7 | 83.2 ± 15.8 | 86.7 ± 14.1 |
| B2 | B2 (B-embed-only) | 60.2 ± 7.4 | 57.2 ± 2.5 | 20.8 ± 8.3 | 28.4 ± 5.0 |
| B2 | diffusion classifier (B-embed-only) | 63.2 ± 4.1 | 62.6 ± 3.9 | 30.6 ± 6.1 | 42.5 ± 4.4 |

The HNET+ENT NaN-free-entropy row is identical to the authors' row on Split MNIST; see `../summary.md`. For B2 rows, CL1 = oracle task label, CL2 = within-task class of the best (task, class), CL3 = the best (task, class).

### CL3 per seed

| method | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| B2 (B-reg) | 76.1 | 95.6 | 59.5 |
| diffusion classifier (B-reg) | 83.4 | 89.5 | 76.8 |
| B-reg replay | 80.0 | 88.5 | 57.1 |
| A-diff replay | 81.8 | 59.7 | 67.8 |
| A-per-task replay | 86.4 | 85.1 | 82.2 |
| A-VAE replay | 93.2 | 92.8 | 93.2 |
| HNET+ENT (authors' hypercl) | 68.9 | 56.6 | 65.1 |
| ER (A-matched) | 87.5 | 87.7 | 88.5 |
| ER (B-matched) | 66.3 | 64.2 | 64.7 |

### CL3 with stored memory, including the diffusion-classifier rule on A-diff and A-per-task (added 2026-12-20, exploratory)

From `cl3_memory_table.md` (`python scripts/diffusion_cl3_table.py`). The two A-side rows come from `run_b2 --dc-only`, run after the gate with the same n_t validation as B-reg; they are not part of any pre-registered criterion.

| method | CL3 mean ± CI | seed 0 | seed 1 | seed 2 | stored floats | of which |
|---|---|---|---|---|---|---|
| HNET+ENT (authors' hypercl) | 63.5 ± 15.7 | 68.9 | 56.6 | 65.1 | 465,672 | hypernetwork 465,192 + task embeddings 480 |
| B-reg + diffusion-classifier rule | 83.2 ± 15.8 | 83.4 | 89.5 | 76.8 | 875,361 | UNet backbone 756,385 + hypernetwork and embeddings 118,976 |
| B-reg + B2 (generate-and-compare) | 77.0 ± 44.9 | 76.1 | 95.6 | 59.5 | 1,296,130 | B generator 875,361 + match network 420,769 |
| A-diff + diffusion-classifier rule | 60.5 ± 12.9 | 66.4 | 56.8 | 58.2 | 757,793 | one class-conditional denoiser |
| A-per-task + diffusion-classifier rule | 97.0 ± 0.2 | 97.0 | 97.1 | 96.9 | 3,783,845 | 5 denoisers × 756,769 |
| B-reg replay → classifier | 75.2 ± 40.3 | 80.0 | 88.5 | 57.1 | 1,353,771 | B generator 875,361 + solver 478,410 |
| A-diff replay → classifier | 69.8 ± 27.8 | 81.8 | 59.7 | 67.8 | 1,236,203 | denoiser 757,793 + solver 478,410 |
| A-VAE replay → classifier | 93.1 ± 0.5 | 93.2 | 92.8 | 93.2 | 1,474,458 | VAE 996,048 + solver 478,410 |
| ER, buffer matched to B's hypernetwork (15 images/class) | 65.1 ± 2.7 | 66.3 | 64.2 | 64.7 | 596,010 | buffer 117,600 + solver 478,410 |
| ER, buffer matched to one denoiser (96 images/class) | 87.9 ± 1.3 | 87.5 | 87.7 | 88.5 | 1,231,050 | buffer 752,640 + solver 478,410 |
| Joint (upper reference) | 98.0 ± 0.3 | 97.9 | 98.1 | 97.9 | 34,489,114 | all training data 34,010,704 + solver 478,410 |
| Naive | 19.9 ± 0.1 | 19.9 | 19.9 | 19.9 | 478,410 | solver only |


* **Not counted (temporaries):** A-diff and A-VAE keep a frozen copy of the generator while training a task (757,793 / 996,048). B and HNET+ENT store regulariser targets for every earlier task while training the next one (B: 37,632 outputs per earlier task, 150,528 while training task 5; HNET+ENT: the generated solver weights per earlier task).
* **The 'B-matched' ER buffer was matched to the hypernetwork only (117,824 floats, design (ii) before the LoRA fallback), not to everything B stores.** B keeps 875,361 floats, which is closer to the denoiser-matched buffer (752,640).
* The diffusion-classifier rule stores nothing besides the generator. B2 adds the match network. The replay rows add the solver. Generator counts come from the saved `gen_task4.pt` checkpoints (identical across seeds); the ER and joint counts come from the baselines' `memory_floats`.
* The new A-side rows (`run_b2 --dc-only`, 2026-12-20) use B-reg's validation procedure: n_t ∈ {8, 16, 32}, chosen by CL3 on the same 2,000 validation inputs with the same seeds; 320 denoiser passes per test input at n_t = 32.

Figures: `../figures/split_mnist_task1_quality_over_tasks.png`, `../figures/split_mnist_CL{1,2,3}_final_acc.png`, `../figures/split_mnist_b2_acc_vs_nfe.png`.

## Notes and caveats

* HNET+ENT on Split MNIST is the authors' script with their own data pipeline, so it is paired with our runs by seed number only (methods note, item 12).
* The ER A-matched buffer stores 96 images per class (one denoiser's worth of floats). That is why it beats every generative replay except A-VAE.
* The seed-2 B-reg weakness was not investigated further. Nothing was re-run or re-tuned after the test results were seen.

## Stage 3 gate

All pre-registered Split MNIST runs are complete (3 seeds × every method and baseline). **Stopping here for review.** Candidate next steps, none started: investigate the seed-2 B-reg match network (validation only); add seeds 3–4, since the files are per seed; write up the diffusion project for the report.
