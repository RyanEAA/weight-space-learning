# Partial-freezing regimes (task B trains: full = all layers; last = conv3 + head; head = output layer only)

Seeds ds0, ds1, ds2; frozen layers are taken from W_A for every method. Cells: all-digit accuracy (harmonic mean of old/new, post-hoc) [fraction of the regime's joint ceiling = all-digit / all-digit of joint training with the same layers frozen], mean over seeds.

| method | full (ceiling 0.879) | last (ceiling 0.752) | head (ceiling 0.673) |
|---|---|---|---|
| joint | 0.879 (0.879) [1.00] n=3 | 0.752 (0.751) [1.00] n=3 | 0.673 (0.666) [1.00] n=3 |
| er | 0.589 (0.387) [0.67] n=3 | 0.563 (0.439) [0.75] n=3 | 0.543 (0.485) [0.81] n=3 |
| agem | 0.562 (0.294) [0.64] n=3 | 0.426 (0.002) [0.57] n=3 | 0.377 (0.001) [0.56] n=3 |
| ewc λ=100 | 0.402 (0.021) [0.46] n=3 | 0.391 (0.004) [0.52] n=3 | 0.383 (0.007) [0.57] n=3 |
| HNET+ENT (authors' hypercl code) | 0.718 (0.676) [0.82] n=3 | -- | -- |
| HNET+ENT (authors' code, NaN-free entropy; all-digit only) | 0.738 (--) [0.84] n=3 | -- | -- |
| HNET+ENT (approx. reimpl., secondary) | 0.645 (0.642) [0.73] n=3 | 0.534 (0.502) [0.71] n=3 | 0.489 (0.355) [0.73] n=3 |
| naive W_B | 0.472 (0.000) [0.54] n=3 | 0.428 (0.002) [0.57] n=3 | 0.385 (0.001) [0.57] n=3 |
| weight_align | 0.472 (0.000) [0.54] n=3 | 0.430 (0.001) [0.57] n=3 | 0.379 (0.001) [0.56] n=3 |
| bias_calib K=25 | 0.489 (0.099) [0.56] n=3 | 0.481 (0.431) [0.64] n=3 | 0.518 (0.472) [0.77] n=3 |
| interp_probe | 0.467 (0.171) [0.53] n=3 | 0.487 (0.445) [0.65] n=3 | 0.494 (0.439) [0.73] n=3 |
| interp_harmonic K=25 | 0.432 (0.392) [0.49] n=3 | 0.485 (0.480) [0.65] n=3 | 0.487 (0.462) [0.72] n=3 |
| average | 0.402 (0.124) [0.46] n=3 | 0.426 (0.049) [0.57] n=3 | 0.452 (0.052) [0.67] n=3 |
| cma_es K=25 | 0.408 (0.106) [0.46] n=3 | 0.502 (0.466) [0.67] n=3 | 0.493 (0.392) [0.73] n=3 |
| LLM C2 claude-opus-5-5 K=25 | 0.455 (0.447) [0.52] n=3 | 0.542 (0.506) [0.72] n=3 | 0.504 (0.422) [0.75] n=3 |
| LLM C2 claude-opus-5-5 K=25, W_B only | -- | -- | 0.514 (0.508) [0.76] n=3 |
| probe-fitted head (ridge fit on the probe set) | 0.368 (0.354) [0.42] n=3 | -- | -- |
| random edit (control) | -- | 0.176 (0.041) [0.23] n=3 | 0.170 (0.090) [0.25] n=3 |

## C7 outcome (pre-registered paired comparison, all-digit accuracy)

Criterion: in each regime Opus K=25 succeeds if its mean paired difference against the regime's best no-training method (fixed before the episodes: last = CMA-ES K=25, head = bias calibration K=25) is positive. Differences per seed, mean ± 95 % t-interval over seeds.

- last: Opus K=25 minus cma_es K=25: ds0: +0.016, ds1: -0.008, ds2: +0.113; mean 0.040 ± 0.160 -> **criterion met**
- last: Opus K=25 minus naive W_B: ds0: +0.059, ds1: +0.118, ds2: +0.164; mean 0.114 ± 0.131
- last: Opus K=25 minus joint: ds0: -0.222, ds1: -0.236, ds2: -0.171; mean -0.209 ± 0.085
- last: Opus K=25 all-digit 0.542 = 0.72 of the regime's joint ceiling (0.752)
- head: Opus K=25 minus bias_calib K=25: ds0: +0.025, ds1: +0.028, ds2: -0.095; mean -0.014 ± 0.174 -> **criterion not met**
- head: Opus K=25 minus naive W_B: ds0: +0.134, ds1: +0.171, ds2: +0.053; mean 0.119 ± 0.149
- head: Opus K=25 minus joint: ds0: -0.104, ds1: -0.147, ds2: -0.257; mean -0.169 ± 0.196
- head: Opus K=25 all-digit 0.504 = 0.75 of the regime's joint ceiling (0.673)

### W_B-only ablation (head regime; the model sees only W_B and may edit only the output layer)

- W_B-only Opus K=25 minus LLM C2 claude-opus-5-5 K=25: ds0: +0.038, ds1: +0.022, ds2: -0.030; mean 0.010 ± 0.088
- W_B-only Opus K=25 minus weight_align: ds0: +0.173, ds1: +0.191, ds2: +0.041; mean 0.135 ± 0.204
- W_B-only Opus K=25 minus bias_calib K=25: ds0: +0.062, ds1: +0.049, ds2: -0.125; mean -0.004 ± 0.260
- W_B-only Opus K=25 minus naive W_B: ds0: +0.172, ds1: +0.192, ds2: +0.023; mean 0.129 ± 0.229

## Per seed (old / new / all)

### regime full

| method | ds0 | ds1 | ds2 |
|---|---|---|---|
| joint | 0.855 / 0.838 / 0.847 | 0.932 / 0.886 / 0.908 | 0.875 / 0.889 / 0.882 |
| er | 0.190 / 0.937 / 0.556 | 0.274 / 0.938 / 0.615 | 0.273 / 0.929 / 0.597 |
| agem | 0.147 / 0.957 / 0.544 | 0.233 / 0.955 / 0.603 | 0.146 / 0.939 / 0.537 |
| ewc λ=100 | 0.002 / 0.757 / 0.372 | 0.029 / 0.826 / 0.438 | 0.002 / 0.799 / 0.395 |
| HNET+ENT (authors' hypercl code) | 0.801 / 0.670 / 0.737 | 0.920 / 0.502 / 0.705 | 0.500 / 0.931 / 0.713 |
| HNET+ENT (authors' code, NaN-free entropy; all-digit only) | nan / nan / 0.724 | nan / nan / 0.782 | nan / nan / 0.708 |
| HNET+ENT (approx. reimpl., secondary) | 0.680 / 0.690 / 0.685 | 0.610 / 0.680 / 0.646 | 0.535 / 0.676 / 0.604 |
| naive W_B | 0.000 / 0.956 / 0.468 | 0.000 / 0.942 / 0.483 | 0.000 / 0.943 / 0.465 |
| weight_align | 0.000 / 0.956 / 0.468 | 0.000 / 0.942 / 0.483 | 0.000 / 0.943 / 0.465 |
| bias_calib K=25 | 0.005 / 0.952 / 0.469 | 0.031 / 0.916 / 0.485 | 0.130 / 0.904 / 0.512 |
| interp_probe | 0.002 / 0.939 / 0.461 | 0.272 / 0.644 / 0.463 | 0.067 / 0.899 / 0.477 |
| interp_harmonic K=25 | 0.464 / 0.378 / 0.422 | 0.253 / 0.675 / 0.470 | 0.326 / 0.486 / 0.405 |
| average | 0.654 / 0.105 / 0.385 | 0.798 / 0.011 / 0.394 | 0.750 / 0.095 / 0.427 |
| cma_es K=25 | 0.734 / 0.027 / 0.388 | 0.854 / 0.002 / 0.417 | 0.668 / 0.162 / 0.418 |
| LLM C2 claude-opus-5-5 K=25 | 0.462 / 0.434 / 0.448 | 0.500 / 0.334 / 0.415 | 0.434 / 0.569 / 0.501 |
| probe-fitted head (ridge fit on the probe set) | 0.258 / 0.362 / 0.309 | 0.298 / 0.490 / 0.397 | 0.332 / 0.468 / 0.399 |

### regime last

| method | ds0 | ds1 | ds2 |
|---|---|---|---|
| joint | 0.694 / 0.713 / 0.703 | 0.848 / 0.755 / 0.800 | 0.785 / 0.718 / 0.752 |
| er | 0.253 / 0.798 / 0.520 | 0.327 / 0.862 / 0.602 | 0.317 / 0.823 / 0.567 |
| agem | 0.002 / 0.862 / 0.423 | 0.002 / 0.875 / 0.450 | 0.000 / 0.823 / 0.406 |
| ewc λ=100 | 0.003 / 0.738 / 0.363 | 0.000 / 0.810 / 0.416 | 0.003 / 0.796 / 0.394 |
| HNET+ENT (approx. reimpl., secondary) | 0.322 / 0.702 / 0.508 | 0.702 / 0.481 / 0.588 | 0.576 / 0.431 / 0.504 |
| naive W_B | 0.000 / 0.862 / 0.422 | 0.002 / 0.867 / 0.446 | 0.002 / 0.843 / 0.417 |
| weight_align | 0.000 / 0.862 / 0.422 | 0.002 / 0.867 / 0.446 | 0.000 / 0.855 / 0.422 |
| bias_calib K=25 | 0.399 / 0.449 / 0.423 | 0.255 / 0.795 / 0.532 | 0.528 / 0.446 / 0.487 |
| interp_probe | 0.569 / 0.298 / 0.436 | 0.524 / 0.537 / 0.531 | 0.686 / 0.296 / 0.493 |
| interp_harmonic K=25 | 0.495 / 0.395 / 0.446 | 0.491 / 0.580 / 0.537 | 0.423 / 0.524 / 0.472 |
| average | 0.699 / 0.032 / 0.372 | 0.930 / 0.011 / 0.458 | 0.854 / 0.032 / 0.448 |
| cma_es K=25 | 0.384 / 0.551 / 0.466 | 0.471 / 0.669 / 0.573 | 0.650 / 0.280 / 0.468 |
| LLM C2 claude-opus-5-5 K=25 | 0.281 / 0.690 / 0.482 | 0.529 / 0.597 / 0.564 | 0.692 / 0.466 / 0.581 |
| random edit (control) | 0.003 / 0.194 / 0.097 | 0.000 / 0.612 / 0.314 | 0.107 / 0.128 / 0.117 |

### regime head

| method | ds0 | ds1 | ds2 |
|---|---|---|---|
| joint | 0.658 / 0.541 / 0.601 | 0.820 / 0.625 / 0.720 | 0.752 / 0.645 / 0.699 |
| er | 0.291 / 0.687 / 0.485 | 0.413 / 0.732 / 0.577 | 0.398 / 0.742 / 0.568 |
| agem | 0.002 / 0.731 / 0.359 | 0.000 / 0.782 / 0.402 | 0.000 / 0.748 / 0.369 |
| ewc λ=100 | 0.007 / 0.728 / 0.360 | 0.000 / 0.763 / 0.392 | 0.003 / 0.799 / 0.396 |
| HNET+ENT (approx. reimpl., secondary) | 0.608 / 0.289 / 0.452 | 0.914 / 0.130 / 0.512 | 0.664 / 0.336 / 0.502 |
| naive W_B | 0.002 / 0.738 / 0.362 | 0.000 / 0.784 / 0.403 | 0.000 / 0.789 / 0.389 |
| weight_align | 0.002 / 0.735 / 0.361 | 0.000 / 0.787 / 0.404 | 0.000 / 0.753 / 0.372 |
| bias_calib K=25 | 0.673 / 0.262 / 0.472 | 0.394 / 0.690 / 0.546 | 0.562 / 0.512 / 0.537 |
| interp_probe | 0.408 / 0.517 / 0.462 | 0.430 / 0.631 / 0.533 | 0.738 / 0.228 / 0.487 |
| interp_harmonic K=25 | 0.366 / 0.543 / 0.453 | 0.584 / 0.505 / 0.543 | 0.622 / 0.302 / 0.464 |
| average | 0.810 / 0.020 / 0.423 | 0.940 / 0.042 / 0.479 | 0.877 / 0.019 / 0.453 |
| cma_es K=25 | 0.649 / 0.238 / 0.448 | 0.574 / 0.508 / 0.540 | 0.798 / 0.177 / 0.492 |
| LLM C2 claude-opus-5-5 K=25 | 0.461 / 0.534 / 0.497 | 0.592 / 0.555 / 0.573 | 0.763 / 0.113 / 0.443 |
| LLM C2 claude-opus-5-5 K=25, W_B only | 0.511 / 0.558 / 0.534 | 0.512 / 0.674 / 0.595 | 0.447 / 0.377 / 0.412 |
| random edit (control) | 0.091 / 0.150 / 0.120 | 0.226 / 0.306 / 0.267 | 0.095 / 0.151 / 0.123 |

