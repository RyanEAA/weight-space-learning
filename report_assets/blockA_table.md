# Block A: HNET+ENT on Split MNIST vs. von Oswald et al. (2020), Table 1

Task-averaged final test accuracy (%), mean ± SEM. Paper: n = 20 seeds.

| scenario | paper (n=20) | hypercl code, our run | compact re-implementation (ours) |
|---|---|---|---|
| CL1 (task-IL) | 99.79 ± 0.01 | not run | not run |
| CL2 (domain-IL) | 87.01 ± 0.47 | not run | not run |
| CL3 (class-IL) | 69.48 ± 0.80 | not run | not run |

Sources: `report_assets/blockA_results.csv` (hypercl via `notebooks/blockA_colab.ipynb` or the local port, see `third_party/hypercl/CHANGES.md`), `report_assets/hnet_validation.csv` (`scripts/validate_hnet_split_mnist.py`). Gaps are discussed in the report.
