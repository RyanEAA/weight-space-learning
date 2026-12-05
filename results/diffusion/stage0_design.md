# Stage 0: design of the diffusion experiments (A and B)

Written 2026-12-05. The main runs use 3 seeds (0, 1, 2) instead of the 5 in the original spec, by user decision on 2026-12-04. Per-seed files are keyed by seed, so seeds 3 and 4 can be added later without rerunning anything.

**Hardware.** The Stage 0 gate in the spec says to stop if `nvidia-smi` finds no NVIDIA GPU. This machine is an Apple M4 (10-core GPU, 16 GB) with no NVIDIA GPU. I reported that, and the user approved running on Apple MPS.

All code is device-agnostic: CUDA, then MPS, then CPU, via `cl_diffusion/device.py`, with `$CL_DIFFUSION_DEVICE` as an override. Noise for sampling is drawn from CPU generators, so sampling is reproducible across devices.

## What is reused

* **hypercl (`third_party/hypercl`).**
  * `ChunkedHyperNetworkHandler` serves as the hypernetwork of B.
  * `hnet_regularizer.calc_fix_target_reg` and `get_current_targets` provide the output regulariser and its stored targets.
  * `optim_step.calc_delta_theta` provides the Adam look-ahead.
  * The initialisation follows `train_utils._generate_classifier`: Xavier weights, zero biases, N(0, 1) task and chunk embeddings.
  * These are called as in `wsl/baselines/hypernet_hypercl.py`.
* **MNIST-1D splits.** These come from `wsl.data.make_scenario(..., val=True)`, so they are identical to the extension project's splits.
* **Classical baselines.** The HNET+ENT and training-based baselines (EWC, SI, ER, A-GEM, LwF, joint, naive) will be run from the existing `wsl` runners and the Block A hypercl scripts. They are not reimplemented.

## Section 2 design decisions

**1. What the hypernetwork generates: option (ii), a shared backbone plus generated conditioning.**

* **Generated part.** The hypernetwork maps the task embedding e_t (32-d) to:
  * the within-task class table, (classes per task + 1) × 128 vectors, where the extra row is the null class;
  * one FiLM vector (γ, β) per residual block of the shared UNet, 7 blocks with 1,152 outputs in total for 2-D.
* **Measured cost.** On Split MNIST task 1 this matches a plain class-conditional model: 0.975 vs 0.977 evaluation-classifier accuracy, and validation FID 7.5 vs 11.7. It costs 117,824 hypernetwork parameters and 32 floats per new task.
* **Option (i).** hypercl's chunked hypernetwork generating all 756,385 UNet weights needs about 427k hypernetwork parameters at chunk size 4,000. Each training step must also generate the whole denoiser. It is kept as the second option, compared on validation in the Stage 2 pilot on 2 tasks.
* **Protecting the backbone.** The regulariser only covers generated outputs. The shared backbone is therefore **trained on task 1 and frozen afterwards**: zero drift by construction, and no replay of old data, which no B variant may store.
* **Fallback.** If the Stage 2 pilot shows that FiLM alone cannot fit later tasks on a frozen backbone, which is the main risk of this choice, the fallback is generated low-rank adapters on the up-path convolutions. That fallback is still covered by the regulariser and still freezes the backbone. Option (i) is the alternative. The choice will be made on validation sample quality and reported.

**2. Classes within a task.**

* The denoiser is conditioned on the task (through the generated FiLM) **and** a within-task class label (through the generated class table).
* It is trained with classifier-free guidance: the label is dropped to the null row with probability 0.1. B2 can therefore generate one candidate per (task, class).
* The guidance weight w is chosen on validation. In Stage 1, validation FID chose w = 0. At w = 1–3 the evaluation accuracy rises to 0.996–0.999 but FID gets worse (16.8–33.1), meaning less diversity. So w will be re-chosen per use: FID for replay, and match accuracy for B2.

**3. "New task = new embedding only".**

* **B-reg (default)** learns e_t and updates θ under the output regulariser with look-ahead. β and the embedding size are chosen on validation, and the regulariser value is logged every step.
* **B-embed-only (ablation)** freezes θ (and the backbone) after task 1 and learns only e_t. This tests the strong claim directly.
* Measured step cost on MPS: 0.119 s for task 1 (backbone trains), 0.079 s for a later task with the regulariser, and 0.077 s embedding-only.

**4. Protecting the match classifier: option (a), class-agnostic with generative replay of pairs.**

* The match classifier answers "is the candidate the same class as the input?" It is trained on pairs of a current-task real input with a generated candidate.
* For old tasks it uses pairs built entirely from B's generator: a generated "input" against a generated candidate. Negatives across tasks (a current input against an old-task candidate) teach CL3 discrimination.
* Its pair accuracy on each old task is measured after every task, so its own forgetting is visible.
* Why (a) rather than (b): the match decision is class-agnostic, so one shared network suffices and replay costs no stored data. Option (b), a second hypernetwork, would double the hypernetwork machinery and need task identity at test time, which is exactly what B2 is meant to infer.

**5. One candidate vs many.** N ∈ {1, 4, 16} candidates per (task, class), scored by the maximum or the mean match probability, chosen on validation. In Stage 1, within task 1, validation accuracy was 0.998 at N = 1, 1.000 at N = 4 and 0.998 at N = 16. This is exploratory: one task has only two classes.

**6. Input-conditioned variant and the diffusion-classifier baseline.**

* **SDEdit-style variant.** The test input is noised to an intermediate step t₀, chosen on validation from {200, 400, 600} of 1,000. It is then denoised with DDIM under each (task, class) condition, and the reconstruction is compared with the input by the match classifier and by pixel MSE.
* **Diffusion classifier (Li et al., 2023).** The prediction is the condition with the lowest ε-prediction error, averaged over n_t shared (t, noise) draws. It needs no extra network. In Stage 1 it scored 0.996 within task 1 at n_t = 32 (validation, exploratory).

## Components and parameter counts

Counts are measured from the instantiated modules.

| component | parameters |
|---|---|
| UNet 2-D backbone (channels 32/64/64, 28 → 14 → 7, 7 residual blocks, time + class embedding 128) | 756,385 |
| class-conditional denoiser 2-D, 10 classes (A-diff) | 757,793 |
| class-conditional denoiser 2-D, 2 classes (A-per-task, each; single-task sanity model) | 756,769 |
| B 2-D hypernetwork, design (ii) (hypercl chunked; layers 100-100, chunk 1,000, chunk-embedding 32, 5 task embeddings of 32) | 117,824 (θ 117,664) |
| B 2-D generated outputs per task (class table 3 × 128 + FiLM 768) | 1,152 |
| design (i) full-weight chunked hypernetwork 2-D (chunk 4,000) | 426,840 |
| UNet 1-D backbone (MNIST-1D, 40 → 20 → 10) | 356,641 |
| class-conditional denoiser 1-D, 10 classes | 358,049 |
| B 1-D hypernetwork (2 tasks, 5 classes per task; 1,536 outputs) | 117,728 |
| conditional VAE 2-D (A-VAE; MLP 400-400, z = 32) | 996,048 |
| evaluation classifier 2-D (frozen judge; 2 conv + FC 128) / 1-D | 421,642 / 89,674 |
| match classifier 2-D (concatenated pair) / 1-D | 420,769 / 88,609 |
| solver for A / B3, Split MNIST: MLP 784-400-400-10 (as in hypercl's Split MNIST HNET) | 478,410 |
| solver for A / B3, MNIST-1D: the main-results 2,986-weight 1-D CNN | 2,986 |

## Memory added per new task

| method | added per task |
|---|---|
| B-reg / B-embed-only | one 32-float task embedding, plus 1,152 stored regulariser target floats (hypercl stores the target outputs of every earlier embedding) |
| A-diff | nothing persistent; a temporary frozen copy of the denoiser (757k floats) during the task, plus the regenerated replay set |
| A-VAE | nothing persistent (temporary frozen copy, 996k) |
| A-per-task | one full denoiser per task (757k floats) |
| ER (baseline) | the real-example buffer; one size matched to B's memory and one to A's generator (see the spec, Section 7) |

## Compute estimate (3 seeds)

These numbers are from measured Stage 1 timings on the M4. The full table, with every assumption, is in `stage1/compute_estimate.md` (`python -m cl_diffusion.estimate_compute`).

| stage | Apple M4 (MPS) h | T4 h (assumed 1.5× MPS; range 1–2.5×) | A100 h (assumed 6× MPS; range 4–10×) |
|---|---|---|---|
| 2: two-task pilot, seed 0 | 0.8 | 0.5 | 0.1 |
| 3: Split MNIST, 3 seeds + seed-0 validation sweeps | 23.1 | 15.4 (9.2–23.1) | 3.9 (2.3–5.8) |
| 4: MNIST-1D, 3 seeds + sweeps | 2.4 | 1.6 | 0.4 |
| total | 26.3 | 17.6 | 4.4 |

* **NVIDIA columns.** These are assumptions, because no NVIDIA hardware was available to measure. Small models at batch 128 tend to be launch-bound, so the A100 speed-up is the most uncertain number here.
* **Single runs.** The longest single training run is A-diff over 5 tasks for one seed: 1.16 h on MPS, or 1.65 h for the 2:1 replay-ratio run. Both are under the 2 GPU-hour cap.
