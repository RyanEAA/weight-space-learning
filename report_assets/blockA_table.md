# Block A: HNET+ENT on Split MNIST vs. von Oswald et al. (2020), Table 1

Task-averaged final test accuracy (%), mean ± SEM. Paper: n = 20 seeds.

| scenario | paper (n=20) | hypercl code, our run | compact re-implementation (ours) |
|---|---|---|---|
| CL1 (task-IL) | 99.79 ± 0.01 | 99.72 ± 0.03 (n=10) | 99.70 ± 0.02 (n=3) |
| CL2 (domain-IL) | 87.01 ± 0.47 | 85.53 ± 0.62 (n=10) | 81.49 ± 1.90 (n=3) |
| CL3 (class-IL) | 69.48 ± 0.80 | 62.33 ± 1.22 (n=10) | 56.07 ± 2.31 (n=3) |

Sources: `report_assets/blockA_results.csv` (hypercl via `notebooks/blockA_colab.ipynb` or the local port, see `third_party/hypercl/CHANGES.md`), `report_assets/hnet_validation.csv` (`scripts/validate_hnet_split_mnist.py`). Gaps are discussed in the report.
