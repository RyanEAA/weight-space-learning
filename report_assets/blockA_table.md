# Block A: HNET+ENT on Split MNIST vs. von Oswald et al. (2020), Table 1

Task-averaged final test accuracy (%), mean ± SEM over seeds. Paper: n = 20 seeds. hypercl = the authors' code (third_party/hypercl, commit e325678) with the paper's default flags; 'local' = ported to Python 3.13 / torch 2.15 on CPU (scripts/run_blockA_local.py); 'Colab' = original environment, Python 3.7 / torch 1.4.0 (notebooks/blockA_colab.ipynb). 'compact' = our approximate re-implementation (wsl/baselines/hypernet.py) with hypercl's hyper-parameters.

| scenario | paper (n=20) | hypercl, local (torch 2.15, CPU) | hypercl, local, NaN-free entropy | hypercl, paper environment (torch 1.4, Colab) | approximate re-implementation (ours) |
|---|---|---|---|---|---|
| CL1 (task-IL) | 99.79 ± 0.01 | 99.72 ± 0.03 (n=10) | n/a (no task inference) | not run | 99.65 ± 0.03 (n=3) |
| CL2 (domain-IL) | 87.01 ± 0.47 | 85.53 ± 0.62 (n=10) | not run | not run | 79.24 ± 0.62 (n=3) |
| CL3 (class-IL) | 69.48 ± 0.80 | 62.33 ± 1.22 (n=10) | not run | not run | 57.56 ± 0.79 (n=3) |

The CL3 gap of the local run (62.3 vs 69.5, about 5 standard errors) is systematic, not seed noise; the Colab column tests whether the torch version explains it. 'NaN-free entropy' = the same code with `torch.log` clamped at the float32 minimum (scripts/blockA_stable_entropy.py; the only `torch.log` in the authors' MNIST code is the entropy line), so that an underflowed probability contributes 0 instead of NaN to `-sum(p log p)`. Sources: `report_assets/blockA_results.csv`, `report_assets/blockA_results_stable_entropy.csv`, `report_assets/blockA_results_colab.csv`, `report_assets/hnet_validation.csv`.
