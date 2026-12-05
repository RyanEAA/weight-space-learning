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
