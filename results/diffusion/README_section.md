<!-- Draft README section for the diffusion experiments (written by the diffusion work stream; the
     parent session merges it into README.md). Pre-registration text below is dated 2026-12-04. -->

## Diffusion-based replay (A) and a hypernetwork-conditioned diffusion model (B)

New code is in `cl_diffusion/` and new results are in `results/diffusion/`. Everything that already existed stays frozen. These experiments involve no LLM. They train standard diffusion models on whatever device is available: CUDA if present, then Apple MPS, then CPU (`cl_diffusion/device.py`). `$CL_DIFFUSION_DEVICE` overrides the choice.

* **A, diffusion generative replay.**
  * A-diff: one class-conditional DDPM that replays samples from a frozen copy of itself, as in DDGR.
  * A-VAE: the same loop with a conditional VAE.
  * A-per-task: one frozen diffusion model per task, as a memory-heavy reference.
* **B, hypernetwork-conditioned diffusion.**
  * A shared UNet whose task-specific part comes from hypercl's chunked hypernetwork, driven by a learned task embedding. The task-specific part is the within-task class table and one FiLM vector per residual block.
  * The hypernetwork is protected by the HNET output regulariser with look-ahead.
  * B-reg updates θ under the regulariser. B-embed-only freezes θ after task 1 and learns only the new embedding.
  * B1 measures generator forgetting, B2 classifies by generate-and-compare, and B3 uses B as a replay source.

The Stage 0 design is in `results/diffusion/stage0_design.md` and the methods note with every deviation is in `results/diffusion/methods_note.md`.

```bash
.venv/bin/python -m cl_diffusion.stage1_sanity --seed 0      # Stage 1 sanity checks (Split MNIST task 1)
```

### Seeds (amended 2026-12-04, before any main run)

The plan originally used 5 seeds (0–4). It now uses 3 seeds (0, 1, 2) for every method and every cell, so all comparisons stay paired over the same seeds. Reason: reduced from 5 to 3 seeds for cost and time, decided before any results of the main runs were seen.

Results are stored per seed: per-seed JSON plus CSV rows keyed by seed. Seeds 3 and 4 can therefore be added later without rerunning anything.

**Statistical power with 3 seeds.** A 95 % t-interval over n = 3 paired differences uses the critical value t(0.975, 2) = 4.30. The interval excludes zero only when |mean difference| > 4.30 · sd / √3 ≈ 2.48 · sd of the per-seed differences.

For example, with a seed-to-seed sd of 1 point, the mean difference must exceed about 2.5 points. With an sd of 3 points it must exceed about 7.5 points. A "CI excluding zero" verdict over 3 seeds therefore only detects large, consistent effects. A criterion that is not met is not evidence of no effect.

### Pre-registered criteria (3 seeds, 0–2; written 2026-12-04, before the main runs)

Every criterion is judged on the paired differences over the same 3 seeds (0, 1, 2), with 95 % t-intervals (df = 2).

* **B1 (generator forgetting).** On Split MNIST, B-reg's task-1 sample quality after the final task is higher than A-diff's. The 95 % CI of the paired difference must exclude zero.
  * Quality is the frozen evaluation classifier's accuracy on generated task-1 samples.
  * The FID-style distance is reported alongside as a secondary measure.
* **B2 (generate-and-compare classification).** On Split MNIST, B2's CL3 accuracy beats HNET+ENT's by at least 2 points, with the 95 % CI of the paired difference excluding zero.
* **B3 (replay).** A classifier trained with B-reg replay beats one trained with A-diff replay on final average accuracy, with the paired CI excluding zero.
* **Embedding-only claim.** B-embed-only's final CL3 accuracy is within 3 points of B-reg's, judged on the mean paired difference.
* Everything else is exploratory and is labelled as such.

### Glossary

* **DDPM** (denoising diffusion probabilistic model). Training corrupts data with Gaussian noise over T steps and trains a network to predict the added noise. Sampling reverses the chain step by step from pure noise. Here T = 1000, a linear β schedule and an ε-prediction loss.
* **DDIM** (denoising diffusion implicit model). A deterministic sampler for a DDPM-trained network that skips most of the T steps, for example 10, 25 or 50 steps instead of 1000. Quality is traded against speed. The step count here is fixed on validation.
* **Classifier-free guidance.** One network is trained both with and without the condition, because the label is dropped to a "null" class with probability 0.1. At sampling time the two noise predictions are combined as (1 + w)·ε(x, c) − w·ε(x, ∅). A larger w gives samples that match the condition more closely but are less diverse.
* **Generative replay.** Instead of storing old data, a generator trained on earlier tasks produces synthetic examples of old classes. These are mixed into training on the new task.
* **Diffusion classifier.** The class whose condition gives the lowest denoising error on the input is the prediction (Li et al., 2023). The error is averaged over shared random (t, noise) draws. It needs no extra network.
* **NFE** (number of function evaluations). The number of denoiser forward passes. For B2 the NFE per test input is tasks × classes × N candidates × sampling steps, ×2 with classifier-free guidance. This is the test-time cost measure.

### Related work

* H. Shin, J. K. Lee, J. Kim, J. Kim. *Continual Learning with Deep Generative Replay.* Advances in Neural Information Processing Systems 30 (NIPS 2017). Verified at papers.nips.cc. (DGR)
* R. Gao, W. Liu. *DDGR: Continual Learning with Deep Diffusion-based Generative Replay.* Proceedings of the 40th International Conference on Machine Learning (ICML 2023), PMLR 202:10744–10763. Verified at proceedings.mlr.press.
* J. von Oswald, C. Henning, B. F. Grewe, J. Sacramento. *Continual learning with hypernetworks.* International Conference on Learning Representations (ICLR 2020). Verified against arXiv:1906.00695, which states "Published at ICLR 2020"; the OpenReview page could not be opened from here because of a browser check.
  * This is our closest prior work. It also introduces the replay variants HNET+R, a hypernetwork-protected replay generator, and HNET+TIR, which uses a replay model for task inference.
* J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems 33 (NeurIPS 2020). Verified at proceedings.neurips.cc.
* J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* International Conference on Learning Representations (ICLR 2021). Verified against arXiv:2010.02502, which states "ICLR 2021".
* J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications; extended version arXiv:2207.12598 (2022). Verified at arXiv.
* A. C. Li, M. Prabhudesai, S. Duggal, E. Brown, D. Pathak. *Your Diffusion Model is Secretly a Zero-Shot Classifier.* IEEE/CVF International Conference on Computer Vision (ICCV 2023). Verified against arXiv:2303.16203 ("In ICCV 2023"); the CVF open-access page returned HTTP 403 here.
* G. Koch, R. Zemel, R. Salakhutdinov. *Siamese Neural Networks for One-shot Image Recognition.* ICML 2015 Deep Learning Workshop, Lille. Checked against the authors' PDF (cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf).
  * The PDF carries the ICML 2015 proceedings template footer, but the paper was presented at the ICML 2015 Deep Learning Workshop. The workshop venue is from secondary sources and is unverified on an official proceedings page.
