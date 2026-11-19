# Cost and memory per method (MNIST-1D Merge)

Means over seeds. Wall-clock is the whole run (for editing methods it includes producing W_A and W_B by fine-tuning, about 6 s). 'memory' = numbers stored besides the model: replay buffers, Fisher + anchors, the hypernetwork, or the two reference models plus the probe set for editing methods. LLM dollar figures are nominal (API list price for the tokens used; runs were billed to a subscription).

| method | n | wall-clock s | train examples | fwd examples | memory (floats) | tokens in (k) | tokens out (k) | tool calls | nominal $ |
|---|---|---|---|---|---|---|---|---|---|
| joint | 5 | 9.8 | 431724 | 1295172 | 95816 | -- | -- | -- | -- |
| HNET+ENT (authors' code, NaN-free entropy; all-digit only) | 10 | 12.1 | 288000 | 864000 | 35174 | -- | -- | -- | -- |
| HNET+ENT (authors' hypercl code) | 10 | 12.1 | 288000 | 864000 | 35174 | -- | -- | -- | -- |
| LLM C2 claude-opus-5-5 K=10 + sandbox (fitting possible) | 3 | 871.4 | 0 | 351 | 9972 | 3815.9 | 106.9 | 38.7 | 3.830 |
| HNET+ENT (approx. reimpl., secondary) | 5 | 10.1 | 288000 | 864000 | 31964 | -- | -- | -- | -- |
| scripted LLM recipe from W_B (fits) | 5 | 7.0 | 0 | 150000 | 9972 | -- | -- | -- | -- |
| linear-probe head (ORACLE: fit on the full training split) | 5 | 6.0 | 0 | 4800 | 9972 | -- | -- | -- | -- |
| scripted LLM recipe: distill+augment on probes from 0.5 avg (fits) | 5 | 8.2 | 0 | 150000 | 9972 | -- | -- | -- | -- |
| er | 5 | 9.0 | 401196 | 1203588 | 4000 | -- | -- | -- | -- |
| LLM C2 claude-opus-5-5 K=10 + sandbox, weights-only | 3 | 346.4 | 0 | 933 | 9972 | 1171.8 | 35.5 | 35.0 | 1.418 |
| agem | 5 | 9.4 | 402000 | 1206000 | 4000 | -- | -- | -- | -- |
| bias_calib K=25 | 5 | 6.2 | 0 | 2500 | 9972 | -- | -- | -- | -- |
| bias_calib K=10 | 5 | 6.2 | 0 | 1000 | 9972 | -- | -- | -- | -- |
| interp (ORACLE, test set) | 5 | 6.4 | 0 | 0 | 9972 | -- | -- | -- | -- |
| naive W_B | 5 | 6.3 | 0 | 0 | 9972 | -- | -- | -- | -- |
| weight_align | 5 | 6.2 | 0 | 0 | 9972 | -- | -- | -- | -- |
| naive | 5 | 7.7 | 288000 | 864000 | 0 | -- | -- | -- | -- |
| interp_probe | 5 | 6.3 | 0 | 1100 | 9972 | -- | -- | -- | -- |
| lwf | 5 | 8.0 | 288000 | 1008276 | 2986 | -- | -- | -- | -- |
| LLM C2 claude-opus-5-5 K=25 | 6 | 1253.5 | 0 | 885 | 9972 | 3310.9 | 159.6 | 52.3 | 6.284 |
| si | 5 | 11.5 | 288000 | 864000 | 5972 | -- | -- | -- | -- |
| cma_es K=25 | 5 | 6.4 | 0 | 2500 | 9972 | -- | -- | -- | -- |
| LLM C2 claude-opus-5-5 K=10 | 6 | 1631.2 | 0 | 757 | 9972 | 2569.2 | 153.7 | 50.2 | 6.427 |
| LLM C2 claude-opus-5-5 K=25 + informed prompt | 3 | 1396.8 | 0 | 733 | 9972 | 2914.7 | 181.8 | 42.7 | 6.901 |
| random_search K=25 | 5 | 6.4 | 0 | 2500 | 9972 | -- | -- | -- | -- |
| cma_es K=10 | 5 | 6.4 | 0 | 1000 | 9972 | -- | -- | -- | -- |
| random_search K=10 | 5 | 6.2 | 0 | 1000 | 9972 | -- | -- | -- | -- |
| ewc λ=100 | 10 | 9.4 | 290000 | 870000 | 5972 | -- | -- | -- | -- |
| average | 5 | 6.3 | 0 | 0 | 9972 | -- | -- | -- | -- |
| es_1p1 K=25 | 5 | 6.3 | 0 | 2500 | 9972 | -- | -- | -- | -- |
| ewc λ=10000 | 5 | 8.5 | 290000 | 870000 | 5972 | -- | -- | -- | -- |
| ewc λ=1000 | 5 | 9.4 | 290000 | 870000 | 5972 | -- | -- | -- | -- |
| ewc λ=100000 | 5 | 8.3 | 290000 | 870000 | 5972 | -- | -- | -- | -- |
| es_1p1 K=10 | 5 | 6.2 | 0 | 1000 | 9972 | -- | -- | -- | -- |
| LLM C1 claude-opus-5-5 one-shot | 6 | 486.1 | 0 | 0 | 9972 | 1170.3 | 63.4 | 44.7 | 2.162 |
| probe-fitted head (ridge fit on the probe set) | 5 | 6.8 | 0 | 100 | 9972 | -- | -- | -- | -- |
| random edit (control) | 9 | 10.0 | 0 | 0 | 9972 | -- | -- | -- | -- |
| imprint | 5 | 6.4 | 0 | 0 | 9972 | -- | -- | -- | -- |
