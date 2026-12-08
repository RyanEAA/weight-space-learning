# Methods note: diffusion experiments (draft, updated at every gate)

## What the hypernetwork generates (B)

hypercl's `ChunkedHyperNetworkHandler` maps the learned task embedding e_t (32 floats) and its shared chunk embeddings to 1,152 numbers for 2-D:

* **The class table** of task t: 3 × 128. Rows 0 and 1 are the task's two classes. Row 2 is the null class used for classifier-free guidance.
* **One FiLM vector (γ, β) per residual block** of the shared UNet: 7 blocks, 768 numbers. Each block applies `h ← h · (1 + 0.1·γ) + 0.1·β` after its time and class modulation. The factor 0.1 keeps the initial FiLM close to identity.

The UNet backbone (756k weights) is shared, trained on task 1 and frozen afterwards. For t > 1, B-reg updates θ under `calc_fix_target_reg` with the Adam look-ahead ΔΘ, as in `train_splitMNIST.py`. B-embed-only freezes θ and learns only e_t.

## How the match classifier is protected

Option (a): it is class-agnostic, deciding "same class?" on the channel-concatenated pair (input, candidate). It is trained task after task on two kinds of pairs:

* current-task real inputs against generated candidates;
* generated-only pairs for earlier tasks, which is generative replay of pairs.

No real old-task data is stored. Its pair accuracy on every earlier task is logged after each task.

## Evaluation of generators

* **Frozen evaluation classifier.** It is trained once per (dataset, data seed) on the real training split of all classes and selected by validation accuracy. It is never used to train anything else. On Split MNIST seed 0 its validation accuracy is 0.988 and its test accuracy 0.988.
* **Sample quality.** Measured as the evaluation classifier's accuracy on generated samples of each class, plus an FID-style Fréchet distance in its 128-d feature space against the validation images (selection) and the test images (reporting only).

## Deviations from the instructions (so far)

1. **Seeds.** 3 seeds (0, 1, 2) instead of 5, by user decision on 2026-12-04. Per-seed outputs allow seeds 3 and 4 to be added later.
2. **Hardware.** Apple M4 MPS instead of an NVIDIA GPU, approved by the user. The NVIDIA compute numbers are scaled estimates, not measurements.
3. **DDIM bug fixed during Stage 1.**
   * The first evaluation clipped the predicted x̂₀ to [-1, 1] but kept the unclipped ε for the DDIM update. With classifier-free guidance (w ≥ 1) this produced broken samples: evaluation accuracy fell to 0.10 at w = 2.
   * ε is now recomputed from the clipped x̂₀. Afterwards evaluation accuracy at w = 1–3 is 0.996–0.999.
   * The trained checkpoints were not affected and were reused. Only sampling and the match classifier, whose candidates come from the sampler, were redone.
   * The pre-fix outputs are kept in `stage1/seed0/*_before_ddim_fix*` and `stage1/run_seed0_before_ddim_fix.out`.
   * At the chosen w = 0 the fix changes little: (a) 0.976 → 0.977, (b) 0.967 → 0.975.
4. **Diffusion classifier.** The Li et al. baseline uses uniform random t with n_t shared draws, not their adaptive candidate pruning.
5. **FID-style distance.** Computed in the evaluation classifier's feature space, as the spec asks, not in Inception space. The values are not comparable to published MNIST FIDs.
6. **Koch et al.** The match network concatenates the pair as two input channels rather than using twin towers. This is "Siamese-style" in the spec's sense: one network compares the pair.

## What the hypernetwork generates after Stage 2 (the configuration of Stages 3 and 4)

The Stage 0 default (FiLM only) could not fit task 2 on a backbone frozen after task 1 (Stage 2: task-2 sample accuracy 0.498, below the pre-declared 0.85 fallback threshold). The pre-declared fallback was applied and chosen on validation (`stage2/stage2_report.md`). Per task, the hypernetwork (hypercl `ChunkedHyperNetworkHandler`, 100-100, chunk 1,000, task embedding 32; 118,976 parameters for 2-D) now generates 37,632 numbers:

* the class table, (classes per task + 1) × 128;
* one FiLM vector per residual block (as before);
* rank-4 adapters for both 3×3 convolutions of every residual block: ΔW = 0.005 · A·B with A (c_out × 4) and B (4 × c_in·k^d), added to the frozen backbone weight (`cl_diffusion/gen.py:LoraHnetDenoiser`).

The backbone is trained on task 1 together with θ and e₁ (lr 3e-4) and frozen afterwards. Tasks ≥ 2 train θ and e_t with lr 3e-3 under hypercl's output regulariser with look-ahead (β = 0.01); B-embed-only trains only e_t (θ and backbone frozen after task 1), same learning rate. All earlier tasks' generated outputs (now including the adapters) are protected by the regulariser.

## Deviations added in Stages 2–4

7. **B design: generated LoRA adapters added (pre-declared fallback).** See above. Design (i) (full chunked hypernetwork) was compared on validation in Stage 2 and lost (val FID 137.6 vs 24.7); it was run only at the task-1 learning rate.
8. **Learning rate of later tasks.** B uses lr 3e-3 for tasks ≥ 2 (chosen on validation from {3e-4, 1e-3, 3e-3}); task 1 and all A models use 3e-4.
9. **Sweeps reduced.** β was swept over {0.001, 0.003, 0.01} at lr 1e-3 (little effect) and the task-embedding size was not swept (32 kept): the planned 6-config β × embedding sweep was designed for the FiLM-only model and was dropped when that model failed. The A-diff replay ratio {1:1, 2:1} and the B design were chosen on the two-task pilot (seed 0), not on all 5 tasks, to save about 3 GPU-hours. "Samples per old class" was not swept: the replay set always has as many examples as the new task (classes balanced), and the ratio sweep sets how often they are seen.
10. **Stage 4 uses the Split MNIST choices** (A-diff 2:1; B with adapters, lr 3e-3, β 0.01) without re-tuning on MNIST-1D. MNIST-1D signals are mapped to the denoisers' [-1, 1] range as x / 4 (±4 standard deviations; > 99.9 % of values).
11. **Baselines.** Training-based baselines are the existing `wsl/baselines/gradient.py` implementations, run on exactly the cl_diffusion splits with the solver of each dataset (`cl_diffusion/solver.py`); EWC λ, SI c and LwF α were chosen on the validation split of seed 0 per scenario. ER buffers are matched in stored floats: B-matched = the hypernetwork's 117,824 floats (15 images per class on Split MNIST; 294 signals per class on MNIST-1D), A-matched = one class-conditional denoiser (96 images per class; on MNIST-1D 895 per class, which exceeds the training set, so that buffer stores every training signal). A-GEM uses the B-matched buffer.
12. **HNET+ENT on Split MNIST** is the authors' `train_splitMNIST.py` with their own data pipeline and default hyper-parameters (no validation split, as in Block A), seeds 0–2, so its pairing with our runs is by seed number only; the NaN-free-entropy row uses `scripts/blockA_stable_entropy.py`. On MNIST-1D, HNET+ENT is our re-implementation (`wsl/baselines/hypernet.py`, log-softmax entropy, NaN-free; main-experiment settings β 0.3) with the authors' code adapted to the CNN as a second, labelled row.
13. **Replay solver.** Both A and B3 train the same solver as the baselines (Split MNIST: MLP 784-400-400-10, 20 epochs per task; MNIST-1D: the 2,986-weight CNN, 60 epochs) with one replayed example per real example in every batch, from a replay set generated once per task by the generator as it was after the previous task (hard labels from the conditioning class).
14. **B2 details.** Candidates for the sampling variant are generated once per run and shared by all test inputs (N ≤ 16 per class); the SDEdit and diffusion-classifier settings are selected on a fixed random subset of 2,000 validation inputs (all of them on MNIST-1D); "B2" in the pre-registered criterion is whichever of the sampling / SDEdit variants has the higher validation CL3 accuracy for that run.
15. **A-VAE on MNIST-1D uses a Gaussian decoder.** The Bernoulli decoder of `cvae.py` on the rescaled signal collapsed to the class mean in the first Stage 4 run (evaluation accuracy on its samples 0.20, kept as `runs/mnist1d/seed0/a_vae_bernoulli_failed/`); all MNIST-1D A-VAE runs use a unit-variance Gaussian likelihood on the standardised signal instead. Split MNIST keeps the Bernoulli decoder.
