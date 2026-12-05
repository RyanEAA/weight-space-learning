# MNIST-1D CNN: 0.927 (extension) vs. 0.835 (3k reference) on the new split

Same architecture (cnn1d 16/16/16, kernels 5/5/3, stride 2, 2,986 weights), same init, Adam, batch 64, no augmentation; joint training on all 10 classes; test accuracy, seeds 0-4, mean ± 95 % CI. Diagnostic only (the extension's settings were chosen on validation before this was run).

| split | train examples | lr | epochs | joint test |
|---|---|---|---|---|
| new (val held out) | 4079 | 0.002 | 60 | 0.835 ± 0.022 |
| new (val held out) | 4079 | 0.002 | 100 | 0.851 ± 0.016 |
| new (val held out) | 4079 | 0.01 | 60 | 0.907 ± 0.014 |
| new (val held out) | 4079 | 0.01 | 100 | 0.927 ± 0.008 |
| old (no val) | 4800 | 0.002 | 60 | 0.856 ± 0.029 |
| old (no val) | 4800 | 0.002 | 100 | 0.874 ± 0.023 |
| old (no val) | 4800 | 0.01 | 60 | 0.909 ± 0.016 |
| old (no val) | 4800 | 0.01 | 100 | 0.921 ± 0.008 |
