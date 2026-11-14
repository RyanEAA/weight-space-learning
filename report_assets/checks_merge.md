# Merge setting checks (no LLM)

## (a) Weight Aligning equals naive: why

| seed | old-col norm W_B | new-col norm W_B | gamma | new-col norm after | predictions changed | old acc before/after | new acc before/after | all before/after |
|---|---|---|---|---|---|---|---|---|
| ds0 | 1.904 | 1.919 | 0.992 | 1.904 | 0.0 % | 0.000 / 0.000 | 0.956 / 0.956 | 0.468 / 0.468 |
| ds1 | 2.217 | 2.231 | 0.994 | 2.217 | 0.0 % | 0.000 / 0.000 | 0.942 / 0.942 | 0.483 / 0.483 |
| ds2 | 1.994 | 3.512 | 0.568 | 1.994 | 0.3 % | 0.000 / 0.000 | 0.943 / 0.943 | 0.465 / 0.465 |
| ds3 | 1.902 | 1.918 | 0.992 | 1.902 | 0.0 % | 0.000 / 0.000 | 0.950 / 0.950 | 0.463 / 0.463 |
| ds4 | 2.370 | 2.720 | 0.871 | 2.370 | 0.0 % | 0.000 / 0.000 | 0.945 / 0.945 | 0.470 / 0.470 |

Fine-tuning with Adam did not inflate the new-class columns (gamma ≈ 1), so rescaling them changes almost nothing. WA's premise (new-class weight vectors grow large) does not hold for this optimiser/architecture: the old classes are suppressed through the shared features and the old-class columns, not through the norm of the new-class columns.

## (b) Linear probe on the 80-d penultimate features (ridge-regression classifier, fit on the full training split, test accuracy)

| seed | features | old digits 0-4 (5-way) | new digits 5-9 (5-way) | all digits (10-way) |
|---|---|---|---|---|
| ds0 | W_A | 0.804 | 0.730 | 0.558 |
| ds0 | W_B | 0.752 | 0.917 | 0.639 |
| ds0 | random init | 0.538 | 0.595 | 0.393 |
| ds1 | W_A | 0.935 | 0.768 | 0.648 |
| ds1 | W_B | 0.865 | 0.935 | 0.695 |
| ds1 | random init | 0.548 | 0.554 | 0.411 |
| ds2 | W_A | 0.924 | 0.762 | 0.659 |
| ds2 | W_B | 0.824 | 0.917 | 0.652 |
| ds2 | random init | 0.567 | 0.544 | 0.388 |
| ds3 | W_A | 0.865 | 0.745 | 0.597 |
| ds3 | W_B | 0.779 | 0.896 | 0.642 |
| ds3 | random init | 0.558 | 0.577 | 0.362 |
| ds4 | W_A | 0.917 | 0.765 | 0.618 |
| ds4 | W_B | 0.814 | 0.911 | 0.655 |
| ds4 | random init | 0.521 | 0.571 | 0.398 |

Means over seeds: W_A: old 0.889, new 0.754, all 0.616; W_B: old 0.807, new 0.915, all 0.657; random init: old 0.546, new 0.568, all 0.390

Head refit on the **probe set only** (100 examples, ridge l2 = 1, one forward pass; method `probe_head`):

| seed | old | new | all |
|---|---|---|---|
| ds0 | 0.258 | 0.362 | 0.309 |
| ds1 | 0.298 | 0.490 | 0.397 |
| ds2 | 0.332 | 0.468 | 0.399 |
| ds3 | 0.333 | 0.341 | 0.337 |
| ds4 | 0.325 | 0.385 | 0.355 |
| mean | 0.309 | 0.409 | 0.359 |

Reading: W_B's features are NOT destroyed. With a linear head refitted on the full training split they classify the old digits at 0.81 (W_A's features: 0.89; random features: 0.55) and all ten digits at 0.66, about the level of ER and HNET+ENT. What fine-tuning broke is the *old-class head columns* (and biases), which no longer match the drifted features; rescaling them (Weight Aligning) or shifting the new-class logits (bias calibration, oracle calibration) cannot fix that. A refit needs data, though: from the 100-example probe set alone the refitted head reaches only 0.36 all-digit accuracy (over-fit; below naive's 0.47), so at the LLM's information level a head-only repair does not beat W_B either. The earlier statement that 'the forgetting lives in the features' was too strong; the accurate statement is: the features drifted enough that the stored old-class head is useless, and recovering them needs a head fitted on far more labelled data than the probe set provides.

## (c) Forgetting curves during task-B fine-tuning (seed ds0/ms10)

| method | step/epoch | old | new | all |
|---|---|---|---|---|
| naive | epoch 1, step 0 | 0.814 | 0.000 | 0.415 |
| naive | epoch 1, step 5 | 0.688 | 0.000 | 0.351 |
| naive | epoch 1, step 10 | 0.549 | 0.000 | 0.280 |
| naive | epoch 1, step 20 | 0.554 | 0.041 | 0.302 |
| naive | epoch 1, step 38 | 0.181 | 0.233 | 0.207 |
| naive | end of epoch 2 | 0.051 | 0.471 | 0.257 |
| naive | end of epoch 3 | 0.029 | 0.563 | 0.291 |
| naive | end of epoch 4 | 0.015 | 0.665 | 0.333 |
| naive | end of epoch 6 | 0.008 | 0.701 | 0.347 |
| naive | end of epoch 11 | 0.000 | 0.828 | 0.406 |
| naive | end of epoch 21 | 0.000 | 0.893 | 0.438 |
| naive | end of epoch 60 | 0.000 | 0.954 | 0.468 |
| ewc | epoch 1, step 0 | 0.812 | 0.000 | 0.414 |
| ewc | epoch 1, step 5 | 0.688 | 0.000 | 0.351 |
| ewc | epoch 1, step 10 | 0.605 | 0.000 | 0.308 |
| ewc | epoch 1, step 20 | 0.629 | 0.010 | 0.326 |
| ewc | epoch 1, step 38 | 0.458 | 0.167 | 0.315 |
| ewc | end of epoch 2 | 0.214 | 0.423 | 0.317 |
| ewc | end of epoch 3 | 0.109 | 0.594 | 0.347 |
| ewc | end of epoch 4 | 0.065 | 0.636 | 0.345 |
| ewc | end of epoch 6 | 0.047 | 0.682 | 0.358 |
| ewc | end of epoch 11 | 0.021 | 0.694 | 0.351 |
| ewc | end of epoch 21 | 0.005 | 0.709 | 0.350 |
| ewc | end of epoch 60 | 0.002 | 0.757 | 0.372 |
| er | epoch 1, step 0 | 0.820 | 0.000 | 0.418 |
| er | epoch 1, step 5 | 0.711 | 0.000 | 0.362 |
| er | epoch 1, step 10 | 0.645 | 0.000 | 0.329 |
| er | epoch 1, step 20 | 0.631 | 0.036 | 0.339 |
| er | epoch 1, step 38 | 0.441 | 0.223 | 0.334 |
| er | end of epoch 2 | 0.469 | 0.406 | 0.438 |
| er | end of epoch 3 | 0.386 | 0.500 | 0.442 |
| er | end of epoch 4 | 0.343 | 0.592 | 0.465 |
| er | end of epoch 6 | 0.297 | 0.660 | 0.475 |
| er | end of epoch 11 | 0.263 | 0.755 | 0.504 |
| er | end of epoch 21 | 0.232 | 0.869 | 0.544 |
| er | end of epoch 60 | 0.190 | 0.937 | 0.556 |

![forgetting curve](fig_forgetting_curve.png)

Full curves: `forgetting_curve.csv`.
