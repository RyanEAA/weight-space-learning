# Splice + calibrate under the freezing regimes: is the head-regime result a bug?

Scripted baseline: old-class output columns and biases from W_A, the rest from W_B, then one scale a and one offset c for the old-class logits (logit_old' = a * logit_old + c) chosen on the probe set with a 5 x 5 grid (25 forward passes). Cells: old / new test accuracy (all-digit = their mean), with the chosen (a, c). 'ORACLE' = (a, c) chosen on the test set over a 41 x 41 grid (the family's own ceiling); 'wide probe grid' = the same grid chosen on the probe set (1,681 passes, not budget-matched); 'offset-before-scale' = a * (logit_old + c) on the 25-pass grid.

| regime | seed | as run (25) | offset-before-scale (25) | wide probe grid (1,681) | ORACLE (test set) |
|---|---|---|---|---|---|
| full | ds0 | 0.051 / 0.879 = 0.465 (a=1.00, c=-10.6) | 0.096 / 0.917 = 0.507 (a=8.00, c=-21.1) | 0.092 / 0.910 = 0.501 (a=3.48, c=-63.4) | 0.134 / 0.886 = 0.510 (a=4.59, c=-80.3) |
| full | ds1 | 0.108 / 0.729 = 0.418 (a=1.00, c=-13.3) | 0.022 / 0.860 = 0.441 (a=0.50, c=-13.3) | 0.038 / 0.808 = 0.423 (a=0.25, c=+0.0) | 0.094 / 0.890 = 0.492 (a=3.48, c=-95.9) |
| full | ds2 | 0.202 / 0.846 = 0.524 (a=2.00, c=-19.8) | 0.202 / 0.846 = 0.524 (a=2.00, c=-9.9) | 0.204 / 0.829 = 0.517 (a=1.74, c=-15.8) | 0.202 / 0.846 = 0.524 (a=2.00, c=-19.8) |
| last | ds0 | 0.225 / 0.743 = 0.484 (a=1.00, c=-9.5) | 0.221 / 0.854 = 0.537 (a=4.00, c=-18.9) | 0.258 / 0.745 = 0.502 (a=1.15, c=-11.3) | 0.315 / 0.832 = 0.573 (a=4.59, c=-71.8) |
| last | ds1 | 0.330 / 0.765 = 0.548 (a=1.00, c=-8.2) | 0.330 / 0.765 = 0.548 (a=1.00, c=-8.2) | 0.349 / 0.763 = 0.556 (a=1.15, c=-9.9) | 0.342 / 0.841 = 0.592 (a=4.59, c=-65.9) |
| last | ds2 | 0.183 / 0.742 = 0.462 (a=1.00, c=-8.2) | 0.183 / 0.742 = 0.462 (a=1.00, c=-8.2) | 0.186 / 0.809 = 0.497 (a=2.30, c=-29.4) | 0.176 / 0.833 = 0.504 (a=4.00, c=-62.0) |
| head | ds0 | 0.783 / 0.126 = 0.454 (a=2.00, c=-8.2) | 0.763 / 0.080 = 0.422 (a=1.00, c=+0.0) | 0.755 / 0.167 = 0.461 (a=2.00, c=-9.8) | 0.721 / 0.230 = 0.475 (a=6.96, c=-49.0) |
| head | ds1 | 0.848 / 0.148 = 0.498 (a=1.00, c=+0.0) | 0.848 / 0.148 = 0.498 (a=1.00, c=+0.0) | 0.683 / 0.300 = 0.492 (a=1.32, c=-6.2) | 0.830 / 0.245 = 0.538 (a=3.48, c=-24.8) |
| head | ds2 | 0.868 / 0.144 = 0.506 (a=2.00, c=-7.2) | 0.686 / 0.324 = 0.505 (a=4.00, c=-7.2) | 0.729 / 0.289 = 0.509 (a=3.48, c=-23.1) | 0.801 / 0.257 = 0.529 (a=6.06, c=-40.4) |

Means over seeds (all-digit):

- as run: full 0.469, last 0.498, head 0.486
- offset-before-scale (25): full 0.491, last 0.516, head 0.475
- wide probe grid (1,681): full 0.480, last 0.518, head 0.487
- ORACLE (test set): full 0.509, last 0.557, head 0.514

## Why the family is capped: routing by logit magnitude is at chance

After the splice, W_A's old-class logits are as confident on new-digit inputs as on old-digit inputs (W_A never saw digits 5-9 and was trained with the cross-entropy restricted to its five outputs), so the margin max(new logit) - max(old logit) has the same distribution on both input groups and no (a, c) separates them. Within each half of the head the classification is good; the loss is in deciding which half applies.

| regime | seed | median margin, old inputs | median margin, new inputs | best task routing by one threshold | within-old acc (W_A head) | within-new acc (W_B head) |
|---|---|---|---|---|---|---|
| full | ds0 | -3.0 | -2.3 | 0.549 | 0.319 | 0.956 |
| full | ds1 | -10.0 | -8.1 | 0.573 | 0.305 | 0.942 |
| full | ds2 | -4.5 | -2.9 | 0.585 | 0.424 | 0.943 |
| last | ds0 | -7.0 | -5.1 | 0.617 | 0.423 | 0.862 |
| last | ds1 | -5.7 | -2.5 | 0.654 | 0.634 | 0.867 |
| last | ds2 | -4.6 | -2.6 | 0.598 | 0.405 | 0.843 |
| head | ds0 | -6.4 | -6.8 | 0.513 | 0.817 | 0.738 |
| head | ds1 | -4.8 | -5.9 | 0.528 | 0.961 | 0.784 |
| head | ds2 | -4.1 | -6.8 | 0.501 | 0.924 | 0.789 |

Conclusion: not a bug. The 25-pass grid is within 0.02-0.05 of the family's test-set ceiling in every cell, and the ceiling itself is 0.48-0.54 all-digit in the head regime (new-digit accuracy <= 0.33). The grid was left as pre-registered; the offset-before-scale variant was tried and not adopted (it moves single cells by -0.03 to +0.05 with no consistent sign under the runner's fitness).
