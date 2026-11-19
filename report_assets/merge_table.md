# Merge on MNIST-1D (3k 1-D CNN, digits 0-4 then 5-9, class-incremental)

Test accuracy of the final model, mean ± 95 % t-interval over seeds. All-digit accuracy is the pre-registered headline; the harmonic mean and min of old/new accuracy are post-hoc secondary metrics (added 2026-11-16 after the pilot) that penalise models which sacrifice one task. 'LLM + sandbox (fitting possible)' rows are the Gate 3 condition in which the model wrote its own training code in the numpy sandbox; they are not weight-editing results and are never pooled with the other LLM rows. 'fwd passes' = calls on the probe set (one call = one evaluation of the whole probe set, the unit shared by the LLM and the search baselines); 'fwd examples' = raw examples pushed through the classifier (training: 3 per example per gradient step).

| method | n | old (0-4) | new (5-9) | all digits | harmonic(old,new) [post-hoc] | min(old,new) [post-hoc] | forgetting | fwd passes | fwd examples |
|---|---|---|---|---|---|---|---|---|---|
| joint | 5 | 0.896 ± 0.039 | 0.869 ± 0.027 | 0.882 ± 0.028 | 0.882 ± 0.028 | 0.866 ± 0.024 | 0.011 ± 0.051 | training | 1295172 |
| HNET+ENT (authors' code, NaN-free entropy; all-digit only) | 10 | -- | -- | 0.744 ± 0.019 | -- | -- | -- | training | 864000 |
| HNET+ENT (authors' hypercl code) | 10 | 0.780 ± 0.084 | 0.637 ± 0.091 | 0.708 ± 0.016 | 0.683 ± 0.024 | 0.586 ± 0.047 | 0.199 ± 0.084 | training | 864000 |
| LLM C2 claude-opus-5-5 K=10 + sandbox (fitting possible) | 1 seeds, 3 episodes | 0.590 | 0.753 | 0.670 | 0.662 | 0.590 | 0.227 | 5 | 351 |
| HNET+ENT (approx. reimpl., secondary) | 5 | 0.665 ± 0.120 | 0.662 ± 0.078 | 0.664 ± 0.068 | 0.659 ± 0.072 | 0.617 ± 0.096 | 0.293 ± 0.126 | training | 864000 |
| scripted LLM recipe from W_B (fits) | 5 | 0.619 ± 0.091 | 0.697 ± 0.079 | 0.657 ± 0.064 | 0.653 ± 0.066 | 0.606 ± 0.079 | 0.288 ± 0.069 | 0 | 150000 |
| linear-probe head (ORACLE: fit on the full training split) | 5 | 0.559 ± 0.024 | 0.755 ± 0.038 | 0.657 ± 0.028 | 0.642 ± 0.024 | 0.559 ± 0.024 | 0.348 ± 0.075 | 0 | 4800 |
| scripted LLM recipe: distill+augment on probes from 0.5 avg (fits) | 5 | 0.671 ± 0.114 | 0.629 ± 0.078 | 0.650 ± 0.072 | 0.646 ± 0.069 | 0.613 ± 0.059 | 0.236 ± 0.061 | 0 | 150000 |
| er | 5 | 0.236 ± 0.049 | 0.930 ± 0.012 | 0.580 ± 0.032 | 0.375 ± 0.063 | 0.236 ± 0.049 | 0.671 ± 0.044 | training | 1203588 |
| LLM C2 claude-opus-5-5 K=10 + sandbox, weights-only | 1 seeds, 3 episodes | 0.517 | 0.587 | 0.551 | 0.550 | 0.517 | 0.300 | 9 | 933 |
| agem | 5 | 0.157 ± 0.055 | 0.950 ± 0.010 | 0.550 ± 0.040 | 0.268 ± 0.079 | 0.157 ± 0.055 | 0.750 ± 0.069 | training | 1206000 |
| bias_calib K=25 | 5 | 0.069 ± 0.093 | 0.898 ± 0.076 | 0.481 ± 0.023 | 0.120 ± 0.154 | 0.069 ± 0.093 | 0.838 ± 0.129 | 25 | 2500 |
| bias_calib K=10 | 5 | 0.040 ± 0.043 | 0.918 ± 0.042 | 0.475 ± 0.014 | 0.076 ± 0.079 | 0.040 ± 0.043 | 0.866 ± 0.040 | 10 | 1000 |
| interp (ORACLE, test set) | 5 | 0.391 ± 0.649 | 0.570 ± 0.646 | 0.473 ± 0.012 | 0.011 ± 0.032 | 0.006 ± 0.016 | 0.515 ± 0.587 | 0 | 0 |
| naive W_B | 5 | 0.000 ± 0.000 | 0.947 ± 0.007 | 0.470 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.907 ± 0.078 | 0 | 0 |
| weight_align | 5 | 0.000 ± 0.000 | 0.947 ± 0.007 | 0.470 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.907 ± 0.078 | 0 | 0 |
| naive | 5 | 0.000 ± 0.000 | 0.945 ± 0.013 | 0.469 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.907 ± 0.078 | training | 864000 |
| interp_probe | 5 | 0.203 ± 0.355 | 0.710 ± 0.406 | 0.452 ± 0.028 | 0.155 ± 0.208 | 0.101 ± 0.145 | 0.704 ± 0.301 | 11 | 1100 |
| lwf | 5 | 0.000 ± 0.001 | 0.910 ± 0.015 | 0.452 ± 0.015 | 0.001 ± 0.002 | 0.000 ± 0.001 | 0.906 ± 0.079 | training | 1008276 |
| LLM C2 claude-opus-5-5 K=25 | 3 seeds, 6 episodes | 0.411 ± 0.255 | 0.491 ± 0.336 | 0.449 ± 0.114 | 0.428 ± 0.139 | 0.356 ± 0.175 | 0.490 ± 0.072 | 11 | 927 |
| LLM C2 claude-opus-5-5 K=10 | 3 seeds, 6 episodes | 0.597 ± 0.710 | 0.300 ± 0.301 | 0.446 ± 0.207 | 0.356 ± 0.090 | 0.274 ± 0.199 | 0.304 ± 0.650 | 8 | 739 |
| si | 5 | 0.004 ± 0.004 | 0.877 ± 0.019 | 0.437 ± 0.018 | 0.009 ± 0.008 | 0.004 ± 0.004 | 0.902 ± 0.078 | training | 864000 |
| cma_es K=25 | 5 | 0.793 ± 0.109 | 0.062 ± 0.090 | 0.430 ± 0.049 | 0.106 ± 0.148 | 0.062 ± 0.090 | 0.114 ± 0.105 | 25 | 2500 |
| LLM C2 claude-opus-5-5 K=25 + informed prompt | 3 | 0.330 ± 0.110 | 0.508 ± 0.479 | 0.421 ± 0.243 | 0.390 ± 0.135 | 0.330 ± 0.110 | 0.570 ± 0.160 | 9 | 733 |
| random_search K=25 | 5 | 0.782 ± 0.106 | 0.041 ± 0.060 | 0.414 ± 0.036 | 0.073 ± 0.103 | 0.041 ± 0.060 | 0.125 ± 0.039 | 25 | 2500 |
| cma_es K=10 | 5 | 0.596 ± 0.418 | 0.228 ± 0.448 | 0.414 ± 0.034 | 0.099 ± 0.132 | 0.058 ± 0.083 | 0.311 ± 0.457 | 10 | 1000 |
| random_search K=10 | 5 | 0.783 ± 0.121 | 0.037 ± 0.057 | 0.412 ± 0.044 | 0.065 ± 0.101 | 0.037 ± 0.057 | 0.124 ± 0.054 | 10 | 1000 |
| ewc λ=100 | 10 | 0.014 ± 0.012 | 0.803 ± 0.021 | 0.406 ± 0.017 | 0.027 ± 0.024 | 0.014 ± 0.012 | 0.893 ± 0.044 | training | 870000 |
| average | 5 | 0.754 ± 0.090 | 0.045 ± 0.063 | 0.402 ± 0.030 | 0.079 ± 0.109 | 0.045 ± 0.063 | 0.153 ± 0.027 | 0 | 0 |
| es_1p1 K=25 | 5 | 0.749 ± 0.121 | 0.048 ± 0.061 | 0.401 ± 0.040 | 0.086 ± 0.104 | 0.048 ± 0.061 | 0.158 ± 0.055 | 25 | 2500 |
| ewc λ=10000 | 5 | 0.005 ± 0.008 | 0.795 ± 0.060 | 0.397 ± 0.030 | 0.009 ± 0.016 | 0.005 ± 0.008 | 0.902 ± 0.083 | training | 870000 |
| ewc λ=1000 | 5 | 0.003 ± 0.006 | 0.792 ± 0.059 | 0.395 ± 0.031 | 0.005 ± 0.012 | 0.003 ± 0.006 | 0.904 ± 0.081 | training | 870000 |
| ewc λ=100000 | 5 | 0.004 ± 0.007 | 0.789 ± 0.052 | 0.394 ± 0.026 | 0.008 ± 0.015 | 0.004 ± 0.007 | 0.903 ± 0.083 | training | 870000 |
| es_1p1 K=10 | 5 | 0.730 ± 0.130 | 0.052 ± 0.062 | 0.393 ± 0.046 | 0.092 ± 0.105 | 0.052 ± 0.062 | 0.177 ± 0.060 | 10 | 1000 |
| LLM C1 claude-opus-5-5 one-shot | 3 seeds, 6 episodes | 0.600 ± 0.536 | 0.179 ± 0.363 | 0.388 ± 0.091 | 0.228 ± 0.263 | 0.179 ± 0.363 | 0.300 ± 0.367 | 0 | 0 |
| probe-fitted head (ridge fit on the probe set) | 5 | 0.309 ± 0.040 | 0.409 ± 0.082 | 0.359 ± 0.048 | 0.350 ± 0.041 | 0.309 ± 0.040 | 0.598 ± 0.066 | 1 | 100 |
| random edit (control) | 9 | 0.050 ± 0.061 | 0.512 ± 0.277 | 0.276 ± 0.111 | 0.019 ± 0.026 | 0.011 ± 0.014 | 0.767 ± 0.061 | 0 | 0 |
| imprint | 5 | 0.000 ± 0.000 | 0.420 ± 0.031 | 0.208 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.907 ± 0.078 | 0 | 0 |
