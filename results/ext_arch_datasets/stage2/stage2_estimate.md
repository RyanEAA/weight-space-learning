# Extension, stage 2: cost estimate (3 seeds: 0, 1, 2)

No API call was made. The dry-runs (mock backend) pushed every cell through the real harness: 78 merge episodes and 12 loop runs (7 check-ins each) completed with 0 errors (prompt, tool list, weight dumps, tool calls, check-in schedule, total budget). The mock's own token counts describe its fixed 8-call policy, not Opus, so the dollar figures below are calibrated on the 27 real Opus episodes on the 2,986-weight MNIST-1D CNN instead.

## Calibration: measured Opus 5.5 episodes on the 3k CNN (claude-cli, effort high, nominal $)

| regime | K | episodes | mean $ | max $ | mean min | max min | mean turns |
|---|---|---|---|---|---|---|---|
| full | 0 | 6 | 2.16 | 2.59 | 8.0 | 9.9 | 64 |
| full | 10 | 6 | 6.43 | 8.52 | 27.1 | 56.6 | 73 |
| full | 25 | 9 | 6.49 | 10.06 | 21.6 | 32.4 | 75 |
| head | 25 | 3 | 3.49 | 3.95 | 11.4 | 13.9 | 57 |
| last | 25 | 3 | 4.13 | 4.74 | 13.0 | 16.0 | 69 |

## Per-episode estimate by cell

low = measured mean for the condition; high = low + reading every editable layer of old, new and working once at this cell's size (cache write $5.0/M, then cache reads $0.2/M on ~35 later turns; +15 s per extra get_weights call, which returns at most 2,500 numbers); worst = measured maximum + the same reading cost.

| stage | kind | cell | regime | seeds | weights in dump (tokens/model) | editable weights | $ low / high / worst | min low / high / worst |
|---|---|---|---|---|---|---|---|---|
| 6 | merge K=25 | mnist1d/cnn | full | 3 | 7,847 | 2,986 | 6.49 / 6.49 / 10.06 | 22 / 22 / 32 |
| 6 | merge K=25 | mnist1d/cnn | last | 3 | 7,847 | 1,594 | 4.13 / 4.13 / 4.74 | 13 / 13 / 16 |
| 6 | merge K=25 | mnist1d/cnn | head | 3 | 7,847 | 810 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 5 | merge K=25 | mnist1d/mlp (below 0.92: 0.687) | full | 3 | 61,211 | 23,530 | 6.49 / 8.41 / 11.98 | 22 / 28 / 39 |
| 5 | merge K=25 | mnist1d/mlp (below 0.92: 0.687) | last | 3 | 61,211 | 10,282 | 4.13 / 4.94 / 5.55 | 13 / 15 / 18 |
| 5 | merge K=25 | mnist1d/mlp (below 0.92: 0.687) | head | 3 | 61,211 | 970 | 3.49 / 3.50 / 3.97 | 11 / 11 / 14 |
| 6 | merge K=25 | sklearn_digits/cnn | full | 3 | 3,578 | 1,338 | 6.49 / 6.49 / 10.06 | 22 / 22 / 32 |
| 6 | merge K=25 | sklearn_digits/cnn | last | 3 | 3,578 | 674 | 4.13 / 4.13 / 4.74 | 13 / 13 / 16 |
| 6 | merge K=25 | sklearn_digits/cnn | head | 3 | 3,578 | 90 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 6 | merge K=25 | sklearn_digits/mlp | full | 3 | 3,915 | 1,482 | 6.49 / 6.49 / 10.06 | 22 / 22 / 32 |
| 6 | merge K=25 | sklearn_digits/mlp | last | 3 | 3,915 | 442 | 4.13 / 4.13 / 4.74 | 13 / 13 / 16 |
| 6 | merge K=25 | sklearn_digits/mlp | head | 3 | 3,915 | 170 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 6 | merge K=25 | synthetic/cnn (below 0.92: 0.897) | full | 3 | 7,847 | 2,986 | 6.49 / 6.49 / 10.06 | 22 / 22 / 32 |
| 6 | merge K=25 | synthetic/cnn (below 0.92: 0.897) | last | 3 | 7,847 | 1,594 | 4.13 / 4.13 / 4.74 | 13 / 13 / 16 |
| 6 | merge K=25 | synthetic/cnn (below 0.92: 0.897) | head | 3 | 7,847 | 810 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 6 | merge K=25 | synthetic/mlp | full | 3 | 7,064 | 2,698 | 6.49 / 6.49 / 10.06 | 22 / 22 / 32 |
| 6 | merge K=25 | synthetic/mlp | last | 3 | 7,064 | 1,386 | 4.13 / 4.13 / 4.74 | 13 / 13 / 16 |
| 6 | merge K=25 | synthetic/mlp | head | 3 | 7,064 | 330 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 6 | merge K=25 | fashion14/cnn (below 0.92: 0.892) | full | 3 | 52,331 | 20,106 | 6.49 / 8.09 / 11.67 | 22 / 27 / 38 |
| 6 | merge K=25 | fashion14/cnn (below 0.92: 0.892) | last | 3 | 52,331 | 10,538 | 4.13 / 4.96 / 5.57 | 13 / 15 / 19 |
| 6 | merge K=25 | fashion14/cnn (below 0.92: 0.892) | head | 3 | 52,331 | 1,290 | 3.49 / 3.53 / 4.00 | 11 / 11 / 14 |
| 6 | merge K=25 | fashion14/mlp (below 0.92: 0.881) | full | 3 | 59,946 | 23,050 | 6.49 / 8.37 / 11.94 | 22 / 28 / 39 |
| 6 | merge K=25 | fashion14/mlp (below 0.92: 0.881) | last | 3 | 59,946 | 7,290 | 4.13 / 4.66 / 5.27 | 13 / 14 / 18 |
| 6 | merge K=25 | fashion14/mlp (below 0.92: 0.881) | head | 3 | 59,946 | 810 | 3.49 / 3.49 / 3.95 | 11 / 11 / 14 |
| 5 | merge K=0 | mnist1d/mlp (below 0.92: 0.687) | full | 3 | 61,211 | 23,530 | 2.16 / 4.08 / 4.51 | 8 / 14 / 16 |
| 5 | merge K=10 | mnist1d/mlp (below 0.92: 0.687) | full | 3 | 61,211 | 23,530 | 6.43 / 8.35 / 10.44 | 27 / 33 / 63 |
| 5 | loop (7 check-ins, K=25 total) | mnist1d/mlp (below 0.92: 0.687) | full | 3 | 61,211 | 23,530 | 7.57 / 17.05 / 20.05 | 28 / 62 / 69 |
| 6 | loop (7 check-ins, K=25 total) | sklearn_digits/mlp | full | 3 | 3,915 | 1,482 | 7.57 / 15.13 / 18.13 | 28 / 56 / 69 |
| 6 | loop (7 check-ins, K=25 total) | synthetic/mlp | full | 3 | 7,064 | 2,698 | 7.57 / 15.13 / 18.13 | 28 / 56 / 69 |
| 6 | loop (7 check-ins, K=25 total) | fashion14/mlp (below 0.92: 0.881) | full | 3 | 59,946 | 23,050 | 7.57 / 17.01 / 20.00 | 28 / 62 / 69 |

## Totals per stage

| stage | what | Opus episodes (loop runs) | nominal $ low - high | hours low - high |
|---|---|---|---|---|
| 3 | all non-LLM merge baselines (1,152 runs), loop controllers (204 runs), linear probes | 0 | $0 | CPU only: merge baselines ~6.0 CPU-h (~0.8 h on 8 workers), loop controllers ~0.1 CPU-h, linear probes < 0.1 h |
| 4 | pilots: 1 merge (MNIST-1D MLP, full, seed 0) + 1 loop (MNIST-1D MLP, seed 0) | 1 (1) | 14 - 25 | 0.8 - 1.5 |
| 5 | MNIST-1D MLP: merge 3 regimes x K=25 + K=0/10 full, loop | 15 (3) | 91 - 139 | 5.5 - 8.2 |
| 6 | sklearn Digits | 18 (3) | 107 - 130 | 6.0 - 7.4 |
| 6 | Synthetic | 18 (3) | 107 - 130 | 6.0 - 7.4 |
| 6 | Fashion-MNIST 14x14 | 18 (3) | 107 - 150 | 6.0 - 8.5 |
| 6 | MNIST-1D CNN (new 0.927 CNN) | 9 (0) | 42 - 42 | 2.3 - 2.3 |
| **4-6** | **everything** (pilot episodes reused as seed 0 of stage 5 if the harness is unchanged) | **78 (12)** | **455 - 592** | **25.8 - 33.8** |
