# LLM in the loop: final accuracy per controller (MNIST-1D, task B = digits 5-9, check-ins at steps 0/10/38)

Mean ± 95 % t-interval over seeds / repeats. 'protected' = weights with update scale < 1, 'frozen' = scale 0 (from the final map). Forward passes are the controller's own probe-set evaluations, summed over check-ins.

| controller | n | old (0-4) | new (5-9) | all digits | forgetting | protected / frozen | fwd passes | tool calls | nominal $ | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| fisher_mask (n=300 frozen) | 5 | 0.000 ± 0.000 | 0.953 ± 0.012 | 0.473 ± 0.014 | 0.907 ± 0.078 | 300 / 300 | 0 | 0 | 0.00 | 7 |
| cma_es | 5 | 0.000 ± 0.000 | 0.949 ± 0.006 | 0.471 ± 0.010 | 0.907 ± 0.078 | 0 / 0 | 30 | 0 | 0.00 | 7 |
| naive | 5 | 0.000 ± 0.001 | 0.947 ± 0.009 | 0.470 ± 0.013 | 0.906 ± 0.078 | 0 / 0 | 0 | 0 | 0.00 | 7 |
| magnitude_mask (n=300 frozen) | 5 | 0.000 ± 0.000 | 0.946 ± 0.009 | 0.469 ± 0.014 | 0.907 ± 0.078 | 300 / 300 | 0 | 0 | 0.00 | 7 |
| random_mask (n=300 frozen) | 5 | 0.000 ± 0.000 | 0.944 ± 0.009 | 0.469 ± 0.015 | 0.907 ± 0.078 | 300 / 300 | 0 | 0 | 0.00 | 7 |
| er | 5 | 0.000 ± 0.000 | 0.943 ± 0.010 | 0.468 ± 0.009 | 0.907 ± 0.078 | 0 / 0 | 0 | 0 | 0.00 | 9 |
| random_mask (n=900 frozen) | 5 | 0.000 ± 0.000 | 0.942 ± 0.006 | 0.467 ± 0.011 | 0.907 ± 0.078 | 900 / 900 | 0 | 0 | 0.00 | 7 |
| fisher_mask (n=900 frozen) | 5 | 0.000 ± 0.000 | 0.931 ± 0.014 | 0.462 ± 0.013 | 0.907 ± 0.078 | 900 / 900 | 0 | 0 | 0.00 | 7 |
| magnitude_mask (n=900 frozen) | 5 | 0.000 ± 0.000 | 0.923 ± 0.006 | 0.458 ± 0.012 | 0.907 ± 0.078 | 900 / 900 | 0 | 0 | 0.00 | 7 |
| random_mask (n=1500 frozen) | 5 | 0.000 ± 0.000 | 0.922 ± 0.009 | 0.457 ± 0.016 | 0.907 ± 0.078 | 1500 / 1500 | 0 | 0 | 0.00 | 7 |
| magnitude_mask (n=1500 frozen) | 5 | 0.000 ± 0.000 | 0.910 ± 0.014 | 0.451 ± 0.010 | 0.907 ± 0.078 | 1500 / 1500 | 0 | 0 | 0.00 | 7 |
| fisher_mask (n=1500 frozen) | 5 | 0.000 ± 0.001 | 0.895 ± 0.019 | 0.444 ± 0.011 | 0.906 ± 0.078 | 1500 / 1500 | 0 | 0 | 0.00 | 7 |
| ewc | 5 | 0.002 ± 0.005 | 0.785 ± 0.053 | 0.391 ± 0.038 | 0.905 ± 0.077 | 0 / 0 | 0 | 0 | 0.00 | 7 |
