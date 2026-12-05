# Compute estimate (3 seeds), from measured Stage 1 timings

Measured on Apple MPS (arm64, macOS-15.3.1-arm64-arm-64bit-Mach-O) (torch 2.15.0). Unit costs (seconds): plain 2-D denoiser step bs128 0.103, bs256 0.206, bs384 0.311; hnet step task 1 0.119, task t>1 with regulariser 0.079, embedding-only 0.077; 1-D step bs128 0.0165; match step 0.0056; 1000 samples (25 DDIM steps, CFG) 2-D 11.3, 1-D 3.9; throughput 4435 / 12838 denoiser evaluations per second (2-D / 1-D).

Stage 1 end-to-end training (4000 steps): single-task model 7.0 min, hnet-conditioned 8.0 min.

Assumptions: 4000 denoiser steps per task; replay set = one task's size per new task (1:1); B2 on the full test set with N = 16, 10-step SDEdit and n_t = 32 diffusion-classifier draws; items marked 'assumed' have no measured unit cost. NVIDIA columns divide MPS hours by an assumed speed-up (T4 1.5x, range 1-2.5x; A100 6x, range 4-10x); small models with batch 128 are launch-bound, so the A100 gain is uncertain.

| stage | Apple M4 (MPS) h | T4 h (range) | A100 h (range) |
|---|---|---|---|
| Stage 2 (pilot, seed 0) | 0.8 | 0.5 (0.3-0.8) | 0.1 (0.1-0.2) |
| Stage 3 (Split MNIST, 3 seeds + seed-0 sweeps) | 23.1 | 15.4 (9.2-23.1) | 3.9 (2.3-5.8) |
| Stage 4 (MNIST-1D, 3 seeds + sweeps) | 2.4 | 1.6 (1.0-2.4) | 0.4 (0.2-0.6) |
| **total** | **26.3** | **17.6** | **4.4** |

**Stage 2 items (MPS minutes)**

- A-diff (2 tasks, 1:1 replay): 23
- B-reg (2 tasks): 13
- B-embed-only (task 2): 5
- quality evals + grids (assumed 30 x 1000 samples): 6

**Stage 3 items per seed (MPS minutes)**

- A-diff (5 tasks, 1:1): 70
- A-VAE (assumed 10 min): 10
- A-per-task (5 models): 34
- B-reg (5 tasks): 29
- B-embed-only (tasks 2-5): 20
- B1 quality (15 task evals x 4 generators x 1000 samples): 11
- B2 for B-reg and B-embed-only (match training, N=16, SDEdit, diffusion classifier): 54
- B3 + A replay classifiers (4 generators x 3 scenarios; replay sets; assumed 1 min/task MLP): 76
- training baselines (9 methods x 3 scenarios, assumed 2 min each): 54
- HNET+ENT hypercl (3 scenarios, assumed 15 min each): 45

**Stage 3 seed-0 validation sweeps (MPS minutes)**

- A-diff 2:1 replay ratio: 99
- B beta x temb sweep (6 configs, task 2 + one extra task 1): 40
- design (i) full-weight hnet, 2 tasks (assumed 2x plain step): 28
- guidance / DDIM steps / N sweeps (assumed 40 x 1000 samples): 8

**Stage 4 items per seed (MPS minutes)**

- A-diff (2 tasks): 3
- A-VAE (assumed 3 min): 3
- A-per-task (2 models): 2
- B-reg (2 tasks; hnet overhead ratio from 2-D): 2
- B-embed-only (task 2): 1
- B1 quality: 1
- B2 (both B variants): 5
- B3 + A replay classifiers (assumed 0.5 min/task CNN): 4
- training baselines + HNET+ENT (assumed 20 min): 20

**Largest single training runs (2 GPU-hour cap)**

- A-diff, one seed, Split MNIST (largest single training run): 1.16 h on MPS
- A-diff 2:1 sweep run: 1.65 h on MPS
- B-reg, one seed, Split MNIST: 0.48 h on MPS
- A-per-task, one seed (5 models, each separate): 0.57 h on MPS
