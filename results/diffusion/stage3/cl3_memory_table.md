# Split MNIST, CL3 final average accuracy (%) and stored memory, seeds 0–2

Made by `python scripts/diffusion_cl3_table.py`. Mean ± 95 % t-interval over seeds (t = 4.30), then per-seed values. Stored floats = what the method keeps after task 5 to classify and to keep learning (see the notes).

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

Notes:

* **Not counted (temporaries):** A-diff and A-VAE keep a frozen copy of the generator while training a task (757,793 / 996,048). B and HNET+ENT store regulariser targets for every earlier task while training the next one (B: 37,632 outputs per earlier task, 150,528 while training task 5; HNET+ENT: the generated solver weights per earlier task).
* **The 'B-matched' ER buffer was matched to the hypernetwork only (117,824 floats, design (ii) before the LoRA fallback), not to everything B stores.** B keeps 875,361 floats, which is closer to the denoiser-matched buffer (752,640).
* The diffusion-classifier rule stores nothing besides the generator. B2 adds the match network. The replay rows add the solver. Generator counts come from the saved `gen_task4.pt` checkpoints (identical across seeds); the ER and joint counts come from the baselines' `memory_floats`.
* The new A-side rows (`run_b2 --dc-only`, 2026-12-20) use B-reg's validation procedure: n_t ∈ {8, 16, 32}, chosen by CL3 on the same 2,000 validation inputs with the same seeds; 320 denoiser passes per test input at n_t = 32.
