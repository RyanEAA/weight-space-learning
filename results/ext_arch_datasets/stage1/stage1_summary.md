# Extension, stage 1: architectures (no LLM)

Selection on **validation** accuracy only (mean over search seeds [0, 1, 2]); the test set was evaluated only in the confirmation run of the chosen configurations (seeds [0, 1, 2, 3, 4], data seed k with model seed k+10). Bar: mean joint accuracy >= 0.92 (all 10 classes, trained jointly from scratch); cap 25,000 trainable weights. Training: Adam, batch 64, learning rate in [0.001, 0.003, 0.01], epochs from a per-dataset candidate list; one setting per dataset x family, frozen for every later method.

## Stage 1 gate decisions (2026-12-04)

- **MNIST-1D MLP**: kept as a labelled below-bar cell (0.687). Run in every experiment, including the loop, but excluded from the architecture criterion. No extra data, no dataset change.
- **Synthetic CNN**: the pre-chosen 2,986-weight CNN is kept, labelled below bar (0.897). No switch to a larger CNN, because that choice would be informed by the test set.
- **Fashion-MNIST**: 14x14 is kept with both families labelled below bar (CNN 0.892, MLP 0.881). The cap is not raised and 28x28 is not used; the 7x7 rows below are search history only and are not used later.
- **Bar**: 0.92 becomes a reporting threshold; every cell is run and cells below it carry the label 'below 0.92' in every table and figure.

## Datasets and splits

| dataset | input to the model | train | val | test | split |
|---|---|---|---|---|---|
| MNIST-1D | 40 values | 4,079 | 721 | 1,200 | MNIST-1D, loader split of the data seed; 15 % of train held out as validation |
| Synthetic | 40 values | 4,080 | 720 | 1,200 | make_classification n_samples=6000, n_features=40, n_informative=10, n_redundant=0, n_repeated=0, n_classes=10, n_clusters_per_class=2, weights=None, flip_y=0.0, class_sep=2.5, hypercube=True, shift=0.0, scale=1.0, shuffle=True, random_state=2026; fixed stratified split |
| sklearn Digits | 64 values | 1,079 | 359 | 359 | sklearn digits 8x8, fixed stratified split |
| Fashion-MNIST 7x7 | 49 values | 50,000 | 10,000 | 10,000 | Fashion-MNIST average-pooled to 7x7; official test split; fixed 1/6 of train as validation |
| Fashion-MNIST 14x14 | 196 values | 50,000 | 10,000 | 10,000 | Fashion-MNIST average-pooled to 14x14; official test split; fixed 1/6 of train as validation |

Synthetic generator (sklearn `make_classification`): `n_samples=6000`, `n_features=40`, `n_informative=10`, `n_redundant=0`, `n_repeated=0`, `n_classes=10`, `n_clusters_per_class=2`, `weights=None`, `flip_y=0.0`, `class_sep=2.5`, `hypercube=True`, `shift=0.0`, `scale=1.0`, `shuffle=True`, `random_state=2026`. `class_sep` and `n_informative` were chosen on validation accuracy from the grid {2.0, 2.5, 3.0} x {10, 20} as the hardest setting at which the largest MLP and CNN under the cap both clear 0.92 with margin (`synthetic_feasibility.csv`); the first setting tried (class_sep 1.5, n_informative 20) capped at 0.86 (MLP) / 0.81 (CNN). Inputs are standardised with one global mean / std of the training split (as in the main experiment).

## Chosen architectures

| dataset | family | architecture | layer shapes | weights | lr | epochs | val (search) | **joint test, 5 seeds** | status |
|---|---|---|---|---|---|---|---|---|---|
| Fashion-MNIST 14x14 | CNN | cnn2d c=32 k=3/3/3 | conv1.W (32, 1, 3, 3), conv2.W (32, 32, 3, 3), conv3.W (32, 32, 3, 3), head.W (128, 10) + biases | 20,106 | 0.001 | 20 | 0.897 | 0.892 ± 0.003 | **below 0.92** (kept, labelled) |
| Fashion-MNIST 14x14 | MLP | mlp2 H=80 | W1 (196, 80), W2 (80, 80), W3 (80, 10) + biases | 23,050 | 0.001 | 30 | 0.891 | 0.881 ± 0.004 | **below 0.92** (kept, labelled) |
| Fashion-MNIST 7x7 | CNN | cnn2d c=32 k=3/3/3 | conv1.W (32, 1, 3, 3), conv2.W (32, 32, 3, 3), conv3.W (32, 32, 3, 3), head.W (32, 10) + biases | 19,146 | 0.001 | 30 | 0.879 | 0.868 ± 0.003 | not used (14x14 kept) |
| Fashion-MNIST 7x7 | MLP | mlp2 H=112 | W1 (49, 112), W2 (112, 112), W3 (112, 10) + biases | 19,386 | 0.001 | 30 | 0.879 | 0.868 ± 0.003 | not used (14x14 kept) |
| MNIST-1D | CNN | cnn1d c=16 k=5/5/3 | conv1.W (16, 1, 5), conv2.W (16, 16, 5), conv3.W (16, 16, 3), head.W (80, 10) + biases | 2,986 | 0.01 | 100 | 0.927 | 0.927 ± 0.008 | **>= 0.92** |
| MNIST-1D | MLP | mlp3 H=96 | W1 (40, 96), W2 (96, 96), W3 (96, 96), W4 (96, 10) + biases | 23,530 | 0.003 | 60 | 0.676 | 0.687 ± 0.013 | **below 0.92** (kept, labelled) |
| sklearn Digits | CNN | cnn2d c=8 k=3/3/3 | conv1.W (8, 1, 3, 3), conv2.W (8, 8, 3, 3), conv3.W (8, 8, 3, 3), head.W (8, 10) + biases | 1,338 | 0.003 | 100 | 0.953 | 0.965 ± 0.012 | **>= 0.92** |
| sklearn Digits | MLP | mlp2 H=16 | W1 (64, 16), W2 (16, 16), W3 (16, 10) + biases | 1,482 | 0.01 | 50 | 0.966 | 0.974 ± 0.005 | **>= 0.92** |
| | | *count ratio 1.11 (within +-25 %)* | | | | | | | |
| Synthetic | CNN | cnn1d c=16 k=5/5/3 | conv1.W (16, 1, 5), conv2.W (16, 16, 5), conv3.W (16, 16, 3), head.W (80, 10) + biases | 2,986 | 0.003 | 150 | 0.924 | 0.897 ± 0.007 | **below 0.92** (kept, labelled) |
| Synthetic | MLP | mlp2 H=32 | W1 (40, 32), W2 (32, 32), W3 (32, 10) + biases | 2,698 | 0.003 | 60 | 0.955 | 0.920 ± 0.003 | **>= 0.92** |
| | | *mlp moved from the smallest passing size (mlp2 H=16) to mlp2 H=32 to match cnn (2986 weights) within +-25 %; count ratio 1.11 (within +-25 %)* | | | | | | | |
| MNIST-1D | reference | existing 3k CNN, lr 0.002, 60 epochs (labelled reference only) | conv 16/16/16, k 5/5/3 | 2,986 | 0.002 | 60 | -- | 0.835 ± 0.022 | -- |

## Validation-to-test drop

Mean joint accuracy on the search validation split (seeds 0-2) vs. on test (seeds 0-4) of the chosen configurations. Both Synthetic families drop by about 3 points, which suggests the fixed Synthetic test split is harder than its validation split; the Synthetic CNN crosses the bar on validation (0.924) but not on test (0.897).

| dataset | family | val (search) | joint val (confirm, 5 seeds) | joint test (5 seeds) | test - val (search) |
|---|---|---|---|---|---|
| Fashion-MNIST 14x14 | CNN | 0.897 | 0.896 | 0.892 | -0.005 |
| Fashion-MNIST 14x14 | MLP | 0.891 | 0.891 | 0.881 | -0.010 |
| MNIST-1D | CNN | 0.927 | 0.926 | 0.927 | -0.000 |
| MNIST-1D | MLP | 0.676 | 0.682 | 0.687 | +0.011 |
| sklearn Digits | CNN | 0.953 | 0.945 | 0.965 | +0.013 |
| sklearn Digits | MLP | 0.966 | 0.964 | 0.974 | +0.008 |
| Synthetic | CNN | 0.924 | 0.924 | 0.897 | -0.027 |
| Synthetic | MLP | 0.955 | 0.953 | 0.920 | -0.035 |

## Why the new MNIST-1D CNN reaches 0.927 and the 3k reference 0.835 (same split)

The two rows are the **same architecture** (cnn1d 16/16/16, kernels 5/5/3, stride 2, 2,986 weights), the same initialisation, optimiser (Adam, batch 64) and data; neither uses augmentation. They differ only in the training settings: the reference keeps the main experiment's lr 0.002 / 60 epochs, the extension chose lr 0.01 / 100 epochs on validation. Crossing the factors (`scripts/ext_cnn_gap.py`, diagnostic run after selection):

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

- **Learning rate** explains most of the gap: lr 0.01 instead of 0.002 adds about 7 points at 60 epochs (0.835 -> 0.907).
- **Epochs** add about 2 points at either learning rate (60 -> 100).
- **Split** (15 % of train held out for validation) costs about 2 points at the old settings (0.856 -> 0.835) and nothing at the new ones (0.921 vs. 0.927).
- **Architecture and augmentation** play no part (identical architecture, no augmentation in either).
- Implication, noted but not acted on: the main experiment's CNN (lr 0.002, 60 epochs) was under-trained relative to what this architecture can reach. Old results are unchanged and stay as they are.

## W_A and naive W_B (test accuracy, mean ± 95 % CI over 5 seeds)

W_A = trained on task A (classes 0-4) from the same initialisation; W_B = W_A fine-tuned on task B (5-9), all layers, same settings. 'old' = classes 0-4, 'new' = 5-9, 'all' = all ten (class-incremental: arg-max over 10 outputs).

| dataset | row | architecture | W_A old | W_A all | W_B old | W_B new | W_B all |
|---|---|---|---|---|---|---|---|
| Synthetic | cnn | cnn1d c=16 k=5/5/3 | 0.955 ± 0.009 | 0.478 ± 0.004 | 0.000 ± 0.001 | 0.954 ± 0.007 | 0.477 ± 0.004 |
| Synthetic | mlp | mlp2 H=32 | 0.968 ± 0.006 | 0.484 ± 0.003 | 0.001 ± 0.002 | 0.965 ± 0.006 | 0.483 ± 0.003 |
| sklearn Digits | cnn | cnn2d c=8 k=3/3/3 | 0.991 ± 0.008 | 0.497 ± 0.004 | 0.001 ± 0.003 | 0.956 ± 0.010 | 0.477 ± 0.006 |
| sklearn Digits | mlp | mlp2 H=16 | 0.999 ± 0.003 | 0.501 ± 0.002 | 0.000 ± 0.000 | 0.972 ± 0.011 | 0.485 ± 0.005 |
| Fashion-MNIST 14x14 | cnn (best, below bar) | cnn2d c=32 k=3/3/3 | 0.915 ± 0.006 | 0.458 ± 0.003 | 0.000 ± 0.000 | 0.972 ± 0.002 | 0.486 ± 0.001 |
| Fashion-MNIST 14x14 | mlp (best, below bar) | mlp2 H=80 | 0.904 ± 0.002 | 0.452 ± 0.001 | 0.000 ± 0.000 | 0.968 ± 0.004 | 0.484 ± 0.002 |
| Fashion-MNIST 7x7 | cnn (best, below bar) | cnn2d c=32 k=3/3/3 | 0.890 ± 0.003 | 0.445 ± 0.001 | 0.000 ± 0.000 | 0.965 ± 0.002 | 0.482 ± 0.001 |
| Fashion-MNIST 7x7 | mlp (best, below bar) | mlp2 H=112 | 0.889 ± 0.004 | 0.444 ± 0.002 | 0.000 ± 0.000 | 0.963 ± 0.002 | 0.482 ± 0.001 |
| MNIST-1D | cnn | cnn1d c=16 k=5/5/3 | 0.963 ± 0.014 | 0.485 ± 0.009 | 0.000 ± 0.000 | 0.961 ± 0.007 | 0.477 ± 0.014 |
| MNIST-1D | mlp (best, below bar) | mlp3 H=96 | 0.743 ± 0.015 | 0.374 ± 0.011 | 0.000 ± 0.000 | 0.802 ± 0.027 | 0.398 ± 0.009 |
| MNIST-1D | reference: existing 3k CNN (labelled, not main) | cnn1d c=16 k=5/5/3 (3k reference) | 0.852 ± 0.088 | 0.429 ± 0.040 | 0.000 ± 0.000 | 0.930 ± 0.025 | 0.462 ± 0.020 |

## Size search (validation; best learning rate and epochs per size)

Full per-run curves: `search_runs.csv`; per-size summary: `search_summary.csv`.

**Fashion-MNIST 14x14**: cnn2d c=8 k=3/3/3 (1,578 w) 0.870; cnn2d c=8 k=5/3/3 (1,706 w) 0.872; cnn2d c=12 k=3/3/3 (3,226 w) 0.880; cnn2d c=12 k=5/3/3 (3,418 w) 0.882; cnn2d c=16 k=3/3/3 (5,450 w) 0.888; cnn2d c=16 k=5/3/3 (5,706 w) 0.886; cnn2d c=24 k=3/3/3 (11,626 w) 0.894; cnn2d c=24 k=5/3/3 (12,010 w) 0.896; cnn2d c=32 k=3/3/3 (20,106 w) 0.897; cnn2d c=32 k=5/3/3 (20,618 w) 0.896; mlp2 H=16 (3,594 w) 0.869; mlp3 H=16 (3,866 w) 0.869; mlp2 H=24 (5,578 w) 0.877; mlp3 H=24 (6,178 w) 0.877; mlp2 H=32 (7,690 w) 0.882; mlp3 H=32 (8,746 w) 0.880; mlp2 H=48 (12,298 w) 0.887; mlp3 H=48 (14,650 w) 0.886; mlp2 H=64 (17,418 w) 0.889; mlp3 H=64 (21,578 w) 0.890; mlp2 H=80 (23,050 w) 0.891

**Fashion-MNIST 7x7**: cnn2d c=8 k=3/3/3 (1,338 w) 0.849; cnn2d c=8 k=5/3/3 (1,466 w) 0.847; cnn2d c=12 k=3/3/3 (2,866 w) 0.864; cnn2d c=12 k=5/3/3 (3,058 w) 0.860; cnn2d c=16 k=3/3/3 (4,970 w) 0.867; cnn2d c=16 k=5/3/3 (5,226 w) 0.864; cnn2d c=24 k=3/3/3 (10,906 w) 0.875; cnn2d c=24 k=5/3/3 (11,290 w) 0.874; cnn2d c=32 k=3/3/3 (19,146 w) 0.879; cnn2d c=32 k=5/3/3 (19,658 w) 0.879; mlp2 H=16 (1,242 w) 0.853; mlp3 H=16 (1,514 w) 0.848; mlp2 H=24 (2,050 w) 0.863; mlp3 H=24 (2,650 w) 0.856; mlp2 H=32 (2,986 w) 0.863; mlp3 H=32 (4,042 w) 0.864; mlp2 H=48 (5,242 w) 0.871; mlp3 H=48 (7,594 w) 0.869; mlp2 H=64 (8,010 w) 0.874; mlp2 H=80 (11,290 w) 0.874; mlp3 H=64 (12,170 w) 0.874; mlp2 H=96 (15,082 w) 0.877; mlp3 H=80 (17,770 w) 0.874; mlp2 H=112 (19,386 w) 0.879; mlp2 H=128 (24,202 w) 0.878; mlp3 H=96 (24,394 w) 0.878

**MNIST-1D**: cnn1d c=8 k=5/5/3 (986 w) 0.858; cnn1d c=8 k=9/5/3 (1,018 w) 0.864; cnn1d c=12 k=5/5/3 (1,858 w) 0.882; cnn1d c=12 k=9/5/3 (1,906 w) 0.889; cnn1d c=16 k=5/5/3 (2,986 w) 0.927; cnn1d c=16 k=9/5/3 (3,050 w) 0.926; cnn1d c=24 k=5/5/3 (6,010 w) 0.953; cnn1d c=24 k=9/5/3 (6,106 w) 0.945; cnn1d c=32 k=5/5/3 (10,058 w) 0.951; cnn1d c=32 k=9/5/3 (10,186 w) 0.956; cnn1d c=48 k=5/5/3 (21,226 w) 0.965; cnn1d c=48 k=9/5/3 (21,418 w) 0.957; mlp2 H=16 (1,098 w) 0.543; mlp3 H=16 (1,370 w) 0.500; mlp2 H=24 (1,834 w) 0.548; mlp3 H=24 (2,434 w) 0.561; mlp2 H=32 (2,698 w) 0.594; mlp3 H=32 (3,754 w) 0.609; mlp2 H=48 (4,810 w) 0.611; mlp3 H=48 (7,162 w) 0.622; mlp2 H=64 (7,434 w) 0.634; mlp2 H=80 (10,570 w) 0.651; mlp3 H=64 (11,594 w) 0.654; mlp2 H=96 (14,218 w) 0.661; mlp3 H=80 (17,050 w) 0.667; mlp2 H=112 (18,378 w) 0.655; mlp2 H=128 (23,050 w) 0.667; mlp3 H=96 (23,530 w) 0.676

**sklearn Digits**: cnn2d c=8 k=3/3/3 (1,338 w) 0.953; cnn2d c=8 k=5/3/3 (1,466 w) 0.956; cnn2d c=12 k=3/3/3 (2,866 w) 0.976; cnn2d c=12 k=5/3/3 (3,058 w) 0.976; cnn2d c=16 k=3/3/3 (4,970 w) 0.978; cnn2d c=16 k=5/3/3 (5,226 w) 0.977; cnn2d c=24 k=3/3/3 (10,906 w) 0.978; cnn2d c=24 k=5/3/3 (11,290 w) 0.984; cnn2d c=32 k=3/3/3 (19,146 w) 0.977; cnn2d c=32 k=5/3/3 (19,658 w) 0.981; mlp2 H=16 (1,482 w) 0.966; mlp2 H=24 (2,410 w) 0.972; mlp2 H=32 (3,466 w) 0.974; mlp2 H=48 (5,962 w) 0.979; mlp2 H=64 (8,970 w) 0.981; mlp2 H=80 (12,490 w) 0.981; mlp2 H=96 (16,522 w) 0.981; mlp2 H=112 (21,066 w) 0.987

**Synthetic**: cnn1d c=8 k=5/5/3 (986 w) 0.895; cnn1d c=8 k=9/5/3 (1,018 w) 0.899; cnn1d c=12 k=5/5/3 (1,858 w) 0.915; cnn1d c=12 k=9/5/3 (1,906 w) 0.919; cnn1d c=16 k=5/5/3 (2,986 w) 0.924; cnn1d c=16 k=9/5/3 (3,050 w) 0.930; cnn1d c=24 k=5/5/3 (6,010 w) 0.937; cnn1d c=24 k=9/5/3 (6,106 w) 0.942; cnn1d c=32 k=5/5/3 (10,058 w) 0.937; cnn1d c=32 k=9/5/3 (10,186 w) 0.940; cnn1d c=48 k=5/5/3 (21,226 w) 0.942; cnn1d c=48 k=9/5/3 (21,418 w) 0.952; mlp2 H=16 (1,098 w) 0.938; mlp2 H=24 (1,834 w) 0.954; mlp2 H=32 (2,698 w) 0.955; mlp2 H=48 (4,810 w) 0.964; mlp2 H=64 (7,434 w) 0.962; mlp2 H=80 (10,570 w) 0.963; mlp2 H=96 (14,218 w) 0.969; mlp2 H=112 (18,378 w) 0.967; mlp2 H=128 (23,050 w) 0.969

