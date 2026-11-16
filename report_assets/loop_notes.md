# In-the-loop result: baselines only (recorded 2026-11-14, before any LLM run; the LLM pilot was not run, decision of 2026-11-16)

Protocol: W_A -> task B (digits 5-9), Adam lr 2e-3, 60 epochs (2,280 steps); check-ins at
gradient steps 0, 10, 38; protection map = per-weight update scale in [0, 1]; probe = 10 new
digits per class (variant `probe_old`: + 10 old digits per class). 5 seeds, `configs/loop_baselines*.yaml`.

| controller (probe: new digits only) | old | new | all |
|---|---|---|---|
| naive | 0.000 | 0.947 | 0.470 ± 0.013 |
| EWC from step 0 (λ=100) | 0.002 | 0.785 | 0.391 ± 0.038 |
| ER (matched examples = new digits) | 0.000 | 0.943 | 0.468 ± 0.009 |
| CMA-ES edit at each check-in (K=10) | 0.000 | 0.949 | 0.471 ± 0.010 |
| random / magnitude / Fisher mask, 300 frozen | 0.000 | 0.944-0.953 | 0.469-0.473 |
| random / magnitude / Fisher mask, 900 frozen | 0.000 | 0.923-0.942 | 0.458-0.467 |
| random / magnitude / Fisher mask, 1500 frozen (50 %) | 0.000 | 0.895-0.922 | 0.444-0.457 |
| freeze everything but the new-class head columns | 0.001 | 0.754 | 0.375 ± 0.022 |
| same, new-column update scale 0.1 (1 seed) | 0.034 | 0.633 | 0.328 |
| same, new-column update scale 0.02 (1 seed) | 0.804 | 0.012 | 0.416 |
| **probe incl. old digits:** ER (replays the 50 old probes) | 0.231 | 0.934 | **0.580 ± 0.036** |

Reading. With new-digit data only, nothing in the loss constrains the new-class logits on
old-digit inputs, so they grow until they dominate every input; freezing weights (any choice,
up to half the network, even the ideal "only the new head learns" map) only slows the growth
and trades new-digit accuracy for nothing. The last check-in at step 38 leaves 2,242
unconstrained steps. Within this protocol the only levers that move old-digit accuracy are
(i) old-digit data in training (ER with the `probe_old` variant: 0.58), or (ii) a change to the
logit balance *after* training has finished, which no check-in can do. The pre-registered
rule's bar for the LLM (EWC 0.39 and the Fisher mask ~0.46, + 5 points) is therefore reachable
only if the LLM finds a lever the baselines do not have; the forward-pass feedback on new digits
cannot even detect old-digit loss. This is recorded before the pilot.

![accuracy during task-B training](fig_loop_curve.png)

Figure: old / new / all-digit test accuracy during task-B training (seed means, 5 seeds), check-ins at steps 0, 10 and 38 marked. Only ER with old examples in its buffer (`probe_old` variant) keeps old-digit accuracy; every protection map, including the head-only map, delays the collapse by at most a few hundred steps. Full tables: `loop_table.md`. The LLM variant with `probe_old` and six check-ins spread across training, compared with ER on the same examples, is left as optional work.
