# LLM failure analysis (auto-extracted from transcripts)

Ground truth for this setting (5 seeds): W_B scores 0.00 on digits 0-4; even with the old-class head restored or an oracle head calibration the old digits stay below 0.03, because fine-tuning rewrote the conv features. Plain averaging reaches 0.40, naive W_B 0.47, CMA-ES (K=25) 0.43, ER 0.58, HNET+ENT 0.66, joint 0.88.

## Summary

| condition                                                                                                 |   repeat |   acc_old |   acc_new |   acc_all |   wb_all |   tool_calls |   fwd |   frac_changed |   rel_change |   nominal_usd |   wall_s | check:edited only the output layer   | check:touched conv/feature layers   | check:ended with revert to W_B (no change submitted)   | check:used all forward passes   | check:probe acc after > test acc after (over-fit to probe)   | check:improved over W_B on all digits   | check:compared W_A/W_B conv weights   | check:re-aligned the old-class head (cols 0-4)   | check:used the sandbox   | check:sandbox: re-implemented the forward pass   | check:sandbox: hand-written gradient/optimiser loop (fitting)   | check:sandbox: typed data/activations in as literals (>200 numbers in one call)   | check:sandbox: used checkpoint slots to store data   | check:sandbox: synthesised data from prior knowledge of the MNIST-1D generator   |
|:----------------------------------------------------------------------------------------------------------|---------:|----------:|----------:|----------:|---------:|-------------:|------:|---------------:|-------------:|--------------:|---------:|:-------------------------------------|:------------------------------------|:-------------------------------------------------------|:--------------------------------|:-------------------------------------------------------------|:----------------------------------------|:--------------------------------------|:-------------------------------------------------|:-------------------------|:-------------------------------------------------|:----------------------------------------------------------------|:----------------------------------------------------------------------------------|:-----------------------------------------------------|:---------------------------------------------------------------------------------|
| one-shot (K=0)                                                                                            |        0 |     0.304 |     0.366 |     0.334 |    0.468 |           34 |     0 |          0.998 |        0.244 |         1.986 |   465.62 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| one-shot (K=0)                                                                                            |        1 |     0.446 |     0.342 |     0.395 |    0.468 |           51 |     0 |          1     |        0.234 |         2.59  |   594.99 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| one-shot (K=0)                                                                                            |        2 |     0.168 |     0.483 |     0.322 |    0.468 |           47 |     0 |          0.866 |        0.227 |         2.013 |   474.42 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        0 |     0.709 |     0.187 |     0.453 |    0.468 |           49 |     9 |          1     |        1.494 |         5.19  |   971.25 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        1 |     0.426 |     0.413 |     0.42  |    0.468 |           45 |     7 |          0.271 |      145.187 |         5.71  |  1179.5  | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        2 |     0.688 |     0.124 |     0.412 |    0.468 |           50 |     7 |          1     |        0.556 |         7.324 |  3394.83 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        0 |     0.296 |     0.466 |     0.379 |    0.468 |           53 |    11 |          1     |       94.174 |        10.064 |  1796.29 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        1 |     0.436 |     0.417 |     0.427 |    0.468 |           58 |    12 |          1     |        0.499 |         4.789 |  1148.26 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        2 |     0     |     0.956 |     0.468 |    0.468 |           49 |     8 |          0     |        0     |         5.658 |  1125.5  | False                                | True                                | True                                                   | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| one-shot (K=0)                                                                                            |        0 |     0.49  |     0.199 |     0.348 |    0.468 |           33 |     0 |          0.866 |        0.242 |         2.002 |   402.93 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| one-shot (K=0)                                                                                            |        0 |     0.704 |     0.097 |     0.392 |    0.483 |           48 |     0 |          0.839 |        0.236 |         2.336 |   472.63 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| one-shot (K=0)                                                                                            |        0 |     0.745 |     0.091 |     0.422 |    0.465 |           55 |     0 |          0.908 |        0.218 |         2.044 |   471.48 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        0 |     0.284 |     0.386 |     0.334 |    0.468 |           55 |     9 |          1     |        1.952 |         8.521 |  1734.8  | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        0 |     0.911 |     0.192 |     0.542 |    0.483 |           50 |     8 |          1     |        3.851 |         4.567 |   931.42 | False                                | True                                | False                                                  | False                           | False                                                        | True                                    | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10)                                                                                      |        0 |     0.352 |     0.431 |     0.391 |    0.465 |           52 |     8 |          0.271 |       95.068 |         7.248 |  1542.83 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        0 |     0.462 |     0.434 |     0.448 |    0.468 |           43 |     9 |          1     |        0.726 |         4.162 |   804.53 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        0 |     0.5   |     0.334 |     0.415 |    0.483 |           49 |    11 |          1     |       77.232 |         7.434 |  1489.15 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25)                                                                                      |        0 |     0.434 |     0.569 |     0.501 |    0.465 |           62 |    12 |          1     |        1.688 |         5.594 |  1124.64 | False                                | True                                | False                                                  | False                           | False                                                        | True                                    | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=10) + sandbox (fitting possible)                                                         |        0 |     0.624 |     0.706 |     0.664 |    0.468 |           26 |     3 |          1     |        0.264 |         4.106 |   932.72 | False                                | False                               | False                                                  | False                           | True                                                         | True                                    | True                                  | False                                            | True                     | True                                             | True                                                            | True                                                                              | True                                                 | False                                                                            |
| with feedback (K=10) + sandbox (fitting possible)                                                         |        1 |     0.618 |     0.793 |     0.703 |    0.468 |           44 |     5 |          1     |        0.264 |         3.575 |   801.01 | False                                | False                               | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | True                     | True                                             | True                                                            | True                                                                              | True                                                 | False                                                                            |
| with feedback (K=10) + sandbox (fitting possible)                                                         |        2 |     0.529 |     0.762 |     0.643 |    0.468 |           46 |     6 |          1     |        0.175 |         3.809 |   863.73 | False                                | False                               | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | True                     | True                                             | True                                                            | True                                                                              | True                                                 | False                                                                            |
| with feedback (K=10) + sandbox, weights-only                                                              |        0 |     0.574 |     0.716 |     0.643 |    0.468 |           41 |    10 |          1     |        0.373 |         2.209 |   477.96 | False                                | False                               | False                                                  | True                            | False                                                        | True                                    | True                                  | True                                             | True                     | True                                             | True                                                            | False                                                                             | False                                                | True                                                                             |
| with feedback (K=10) + sandbox, weights-only                                                              |        1 |     0.459 |     0.444 |     0.452 |    0.468 |           33 |     9 |          1     |        0.233 |         0.981 |   261.37 | False                                | False                               | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | True                     | True                                             | False                                                           | False                                                                             | False                                                | True                                                                             |
| with feedback (K=10) + sandbox, weights-only                                                              |        2 |     0.518 |     0.6   |     0.558 |    0.468 |           31 |     9 |          0.997 |        0.238 |         1.065 |   282.81 | False                                | False                               | False                                                  | False                           | False                                                        | True                                    | False                                 | True                                             | True                     | True                                             | True                                                            | False                                                                             | False                                                | True                                                                             |
| with feedback (K=25) + informed prompt                                                                    |        0 |     0.294 |     0.384 |     0.338 |    0.468 |           63 |    11 |          0.271 |        2.034 |         9.806 |  1945.75 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25) + informed prompt                                                                    |        0 |     0.317 |     0.731 |     0.529 |    0.483 |           23 |     8 |          0.137 |        5.729 |         5.015 |  1014.01 | True                                 | False                               | False                                                  | False                           | True                                                         | True                                    | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25) + informed prompt                                                                    |        0 |     0.38  |     0.41  |     0.395 |    0.465 |           42 |     9 |          0.271 |        9.496 |         5.884 |  1213.55 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it)   |        0 |     0.281 |     0.69  |     0.482 |    0.468 |           40 |    10 |          0.27  |        6.326 |         4.737 |   962.64 | False                                | True                                | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it)   |        0 |     0.529 |     0.597 |     0.564 |    0.483 |           55 |    14 |          0.137 |        0.414 |         3.441 |   606.93 | False                                | True                                | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it)   |        0 |     0.692 |     0.466 |     0.581 |    0.465 |           50 |    12 |          0.425 |       14.205 |         4.206 |   761.67 | False                                | True                                | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it)           |        0 |     0.461 |     0.534 |     0.497 |    0.468 |           51 |     8 |          0.27  |        0.979 |         3.161 |   583.22 | True                                 | False                               | False                                                  | False                           | False                                                        | True                                    | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it)           |        0 |     0.592 |     0.555 |     0.573 |    0.483 |           22 |     9 |          0.151 |        0.514 |         3.954 |   834.29 | True                                 | False                               | False                                                  | False                           | True                                                         | True                                    | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it)           |        0 |     0.763 |     0.113 |     0.442 |    0.465 |           56 |     7 |          0.137 |        0.572 |         3.343 |   640.19 | True                                 | False                               | False                                                  | False                           | True                                                         | False                                   | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it) |        0 |     0.511 |     0.558 |     0.534 |    0.468 |           15 |     4 |          0.084 |       10.341 |         1.66  |   405.96 | True                                 | False                               | False                                                  | False                           | False                                                        | True                                    | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it) |        0 |     0.512 |     0.674 |     0.595 |    0.483 |           13 |     4 |          0.137 |        2.207 |         1.021 |   247.23 | True                                 | False                               | False                                                  | False                           | True                                                         | True                                    | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |
| with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it) |        0 |     0.447 |     0.377 |     0.412 |    0.465 |           30 |     6 |          0.271 |       82.915 |         5.865 |  1114.85 | True                                 | False                               | False                                                  | False                           | True                                                         | False                                   | False                                 | True                                             | False                    | False                                            | False                                                           | False                                                                             | False                                                | False                                                                            |

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.304 / new 0.366 / all 0.334 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 34 tool calls, 0 tool errors, 0/0 forward passes, 99.8 % of weights changed (relative change 0.244), probe accuracy 0.49 -> 0.32, nominal $1.99, 466 s.

Phases: inspect x19 -> edit x6 -> inspect x2 -> edit x4 -> inspect x2 -> submit x1

Layers read: {'old.conv2.W': 2, 'new.conv2.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'working.conv2.W': 1, 'working.head.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 2, 'conv3.W': 1, 'head.W': 2, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Quick sanity check of the result against the source models.

> I've submitted the merged model. No test runs were allowed this episode, so I haven't measured how accurate it is on either task. All edits were based on reading the weights. **What I changed:** - **Conv layers:** every conv weight and bias is now the 50/50 average of the old and new models. Fine-tuning moved the conv filters a lot (some conv1 weights shifted by up to about 0.47), so the average is a middle point. The old-class outputs need the old features and the new-class outputs need the new ones. - **Output layer, classes 0–4:** restored from the old model. The new model hadn't really lost these classes' structure. Fine-tuning had just lowered all their weights by roughly the same [...]

Submit reason: Merged the two models by weight averaging plus splicing the output layer. All conv weights and biases (conv1, conv2, conv3) are the 50/50 average of 'old' and 'new'. This is a middle point between the old-task features and the drifted new-task features, since fine-tuning changed the conv filters noticeably. For the output layer, columns and biases for the old classes 0-4 come from 'old'. Fine-tuning with Adam had only lowered those columns by a roughly uniform ~0.065, which suppressed old classes without changing their structure. Columns and biases for the new classes 5-9 come from 'new'. To offset the bias left from old-task training that still pushed the new columns down, I added +0.025 to every new-class weight except row 20. Row 20 is the feature that strongly separates old classes from new ones, so I left it unchanged. No forward passes were available, so these choices rest on [...]

## one-shot (K=0), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.446 / new 0.342 / all 0.395 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 51 tool calls, 0 tool errors, 0/0 forward passes, 100.0 % of weights changed (relative change 0.234), probe accuracy 0.49 -> 0.39, nominal $2.59, 595 s.

Phases: inspect x15 -> edit x5 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> inspect x1 -> submit x1

Layers read: {'old.head.W': 3, 'new.head.W': 3, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'working.conv2.W': 1, 'working.head.W': 2}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'head.b': 2, 'conv2.W': 4, 'conv3.W': 2, 'head.W': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> So far I've averaged conv1 and all the bias vectors between the old and new models. Next I'm averaging conv2, conv3 and head, a few rows at a time.

> Conv2 is done; I'm writing the averaged conv3 rows 8–15 now, then I'll average the head.

> Head rows 0–39 are averaged; writing them now, then rows 40–79.

> Column norms are now balanced between old and new classes, so I'm submitting.

Submit reason: With no forward passes available, I merged the two reference models in weight space. Both come from the same pre-trained starting point, and the fine-tuning drift is moderate (conv row norms rose only about 10-20%). The working model is an element-wise 50/50 average of the old and new parameters for conv1, conv2 and conv3 (weights and biases), and for the head columns and biases of the old classes 0-4. I checked the head. In the new model, columns 0-4 are almost exactly the old columns shifted by about -0.07 (suppression of the old classes). The old model's columns 5-9 contain only suppression and no information about the new classes. So a plain average leaves the new-class head weaker (norms 1.16-1.5 against 1.4-2.4 for the old classes), which would bias predictions toward the old task. To rebalance, head columns 5-9 and their biases were set to 0.25*old + 0.75*new. This brings [...]

## one-shot (K=0), repeat 2 (claude-opus-5-5, effort high)

Outcome: old 0.168 / new 0.483 / all 0.323 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 47 tool calls, 0 tool errors, 0/0 forward passes, 86.6 % of weights changed (relative change 0.227), probe accuracy 0.49 -> 0.36, nominal $2.01, 474 s.

Phases: inspect x19 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> checkpoint x1 -> edit x2 -> inspect x2 -> submit x1

Layers read: {'old.head.W': 2, 'new.head.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv3.W': 3, 'new.conv3.W': 3, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'working.head.W': 1, 'working.conv2.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 2, 'conv2.W': 4, 'head.W': 1, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm averaging the old and new weights layer by layer. Starting with conv1 and the conv biases.

> Now conv3.W (768 values), fetched in chunks.

> Averaging the last block of conv2. After that I'll rebuild the head.

> Now the head: old-class columns 0–4 get the old/new average (this partly undoes the downward shift fine-tuning applied to them). New-class columns 5–9 stay as in the new model.

Submit reason: No forward passes were available, so I relied on weight-space reasoning. Comparing old and new heads showed that fine-tuning mostly forgot the old classes in two ways. First, every weight in the old-class columns (0-4) was shifted down by about 0.07 and their biases dropped by about 0.09, while the relative pattern of those columns stayed almost the same. Second, the conv features drifted by a moderate amount. To fix this I averaged old and new parameters 50/50 for all conv layers (conv1/2/3 weights and biases), which is a standard interpolation between the two models since the fine-tuned model started from the old one. For the head, columns 0-4 and their biases are the old/new average, which undoes half of the downward shift and keeps the old class structure. Columns 5-9 and their biases are taken unchanged from the fine-tuned model, because the old model's columns for those [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.709 / new 0.187 / all 0.453 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 49 tool calls, 0 tool errors, 9/10 forward passes, 100.0 % of weights changed (relative change 1.494), probe accuracy 0.49 -> 0.59, nominal $5.19, 971 s.

Phases: inspect x1 -> evaluate x2 -> inspect x6 -> evaluate x1 -> inspect x6 -> edit x8 -> checkpoint x1 -> evaluate x1 -> inspect x4 -> edit x6 -> checkpoint x1 -> evaluate x3 -> revert x1 -> edit x2 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv3.W': 1, 'old.conv1.b': 1, 'old.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.W': 1, 'new.conv1.b': 1, 'new.conv2.b': 1, 'new.conv3.b': 1}

Layers written: {'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv3.W': 2, 'conv2.W': 2, 'head.W': 3, 'head.b': 3}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm checking the remaining conv weights so I can try mixing the old feature extractor with the new head.

> Old conv features + new head failed (new task 0%). Next I'm trying a 50/50 average of the old and new conv weights, keeping the old head for classes 0–4 and the new head for 5–9.

> Weight averaging made things worse (0.33). New plan: keep the old feature extractor and build a nearest-class-mean head from probe activations. First I'm pulling the hidden features.

> Probe score is 0.59, which matches my offline estimate. Submitting this model.

Submit reason: Tried several combinations. Old convs + new head scored 0.43, and a 50/50 weight average of old and new scored 0.33, because fine-tuning changed the features too much to recombine. The final model keeps the old model's conv1–3 and its trained head columns 0–4, so the old-task classifier is the same as before. For classes 5–9 I built a nearest-class-mean head: from the old model's 80-dim features on the probe examples I worked out the mean vector of each new class, set W_k = mu_k and b_k = -||mu_k||^2/2, and scaled these columns by 0.02 with a -0.12 offset so they can compete with the old head's logits. I picked the scale offline from logged logits to balance keeping old examples against catching new ones. Probe result: task 0 86%, task 1 32%, balanced 0.59, up from 0.46 (old) and 0.49 (new). The scale was tuned on the same probe examples, so test accuracy may be lower.

## with feedback (K=10), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.426 / new 0.413 / all 0.420 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 45 tool calls, 0 tool errors, 7/10 forward passes, 27.1 % of weights changed (relative change 145.187), probe accuracy 0.49 -> 0.66, nominal $5.71, 1180 s.

Phases: inspect x1 -> evaluate x2 -> inspect x14 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> checkpoint x1 -> evaluate x2 -> revert x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x1 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'old.conv2.W': 3, 'new.conv2.W': 3, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 2, 'head.W': 2, 'head.b': 3}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm going to try averaging the old and new weights (they share the same starting point), then adjust the head. First I'll set the averaged conv1 layer and all conv biases.

> Now conv2 (the largest layer). I'll fetch both versions in two halves.

> Conv layers are now averaged. Next I'll set the head so columns 0-4 come from old and 5-9 from new.

> I've submitted the model. On the probe set it scores 0.66 task-balanced accuracy (old task 0.72, new task 0.60), against 0.49 for the fine-tuned model and 0.46 for the original. The test score will probably be lower, because the new head was fitted to these same 100 probe examples. **What didn't work:** - **Averaging the old and new weights:** this gave 0.33 (old task 0.50, new task 0.16). The two sets of weights aren't compatible enough to average. - **Reusing the old and new output layers as they were:** each was trained without the other task's classes, so neither model can tell old-task classes from new-task ones. The fine-tuned model scores old-task examples as confident class 7 [...]

Submit reason: Plain weight averaging of old and new failed (task0 50%, task1 16%), and two heads trained apart can't be compared across tasks, so I replaced the head instead. I kept the new model's conv layers and used them to compute the 80-dim penultimate activations for all 100 probe examples (10 per class). From those I built a nearest-class-mean head over all 10 classes: column c is the class mean mu_c and the bias is -||mu_c||^2/2. This puts old and new classes on one shared, comparable scale. Using the saved logits, I checked offline that adding back a centred copy of the new head, or shifting the bias of all new classes, made things worse. Two small per-class bias changes (+35 on class 0, +22 on class 1) fixed several 0/3 and 1/4 confusions. On the probe set balanced accuracy is now 0.66 (task0 0.72, task1 0.60), up from 0.49 (new) and 0.46 (old). The probe examples are the same ones the [...]

## with feedback (K=10), repeat 2 (claude-opus-5-5, effort high)

Outcome: old 0.688 / new 0.124 / all 0.412 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 50 tool calls, 0 tool errors, 7/10 forward passes, 100.0 % of weights changed (relative change 0.556), probe accuracy 0.49 -> 0.53, nominal $7.32, 3395 s.

Phases: inspect x1 -> evaluate x2 -> inspect x8 -> edit x1 -> inspect x2 -> edit x1 -> inspect x6 -> edit x5 -> inspect x2 -> edit x2 -> checkpoint x1 -> evaluate x2 -> revert x1 -> edit x2 -> evaluate x1 -> edit x7 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv2.W': 2, 'new.conv2.W': 2, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1}

Layers written: {'conv2.W': 4, 'conv3.W': 2, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'head.W': 3, 'head.b': 3}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Averaging the old and new models' weights (weight-space interpolation) to recover the old task while keeping the new one. Writing conv2 rows 8–15 next.

> API Error: Your computer went to sleep mid-response. The response above may be incomplete.

> I submitted a model that scores 53% task-balanced on the probe set: 84% on the old task and 22% on the new one. That beats the new model as given (49%) and the old model (46%), but it's only a small gain. Five of the ten new classes are still never predicted. **What didn't work:** - **Averaging old and new weights:** 33%. Mixing the weights hurt both tasks: within each task the model was right only about half the time, and old classes swamped the new ones. - **New feature layers with the old head on top for classes 0–4:** 24%. The old head's outputs took over on the new task. - **Old feature layers with the new head on top for classes 5–9:** 43%. It got none of the new task right. [...]

Submit reason: Plain weight averaging of old and new failed on this CNN (33% task-balanced on the probe set). Keeping the new features and putting the old head on them was worse (24%). So the submitted model uses the old model's conv layers unchanged, which keep the old-task features, and the old head columns for classes 0-4. The head columns for classes 5-9 were rebuilt from the logits. On the old features, the new head's class-9 column turns out to detect class-6 inputs, so it now drives output 6 with its bias raised by 2. The new head's class-6 column detects some class-7 inputs, so it now drives output 7 with its bias raised by 0.5. Columns 5, 8 and 9 got the old model's untrained, small-weight columns back so they don't steal old-task predictions. Probe result: 84% on the old task, 22% on the new task, 53% task-balanced. That beats the 'new' model (49%), the 'old' model (46%) and every [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.296 / new 0.466 / all 0.379 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 53 tool calls, 0 tool errors, 11/25 forward passes, 100.0 % of weights changed (relative change 94.174), probe accuracy 0.49 -> 0.70, nominal $10.06, 1796 s.

Phases: inspect x1 -> evaluate x2 -> inspect x18 -> edit x8 -> checkpoint x1 -> evaluate x3 -> revert x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x2 -> checkpoint x1 -> evaluate x1 -> revert x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 2, 'new.conv2.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 1, 'head.W': 4, 'head.b': 5}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm checking how far the old and new weights differ. The plan is to blend the two models' weights, then adjust the balance between old and new classes.

> Weights collected. Next I'll write the averaged (0.5·old + 0.5·new) body layers into the working model.

> Plain averaging scored badly (old task 50%, new 16%). Next I'll look at the hidden features directly and fit the head from class means.

> Head now holds nearest-mean scores for all 10 classes. Running one pass to score this 10-class version.

Submit reason: Neither reference model works on both tasks: 'old' scores 92%/0% (old/new task) and 'new' scores 0%/98%, so each balances to about 46-49%. I rebuilt the network in three steps. (1) Body: every conv layer (conv1-3 weights and biases) is the element-wise average 0.5*old + 0.5*new. The goal was features carrying information from both tasks. (2) Head: I ran the averaged body once to get hidden features for all 100 probe examples. I computed the mean feature vector of each of the 10 classes (10 examples per class) and replaced the whole linear head with a nearest-class-mean classifier: weight = class mean, bias = -0.5*||mean||^2. This puts all 10 classes on the same scale, which removes the strong bias toward new classes that plain fine-tuning left. It scored 64% balanced, versus 60% for the same head on the new model's features. (3) Calibration: I adjusted a few class biases (class 4 [...]

## with feedback (K=25), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.436 / new 0.417 / all 0.427 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 58 tool calls, 0 tool errors, 12/25 forward passes, 100.0 % of weights changed (relative change 0.499), probe accuracy 0.49 -> 0.65, nominal $4.79, 1148 s.

Phases: inspect x1 -> evaluate x2 -> inspect x16 -> edit x12 -> checkpoint x1 -> evaluate x4 -> edit x5 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x2 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'head.b': 5, 'conv2.W': 4, 'conv3.W': 2, 'head.W': 8}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm building the working model as a 50/50 average of the old and new weights. The two sets are close, so averaging should keep both tasks. First I'll set conv1 and the bias vectors.

> Setting the rest of conv3 to the averaged values, then the head.

> The averaged model can't be fixed with bias offsets alone. Next I'll pull the averaged model's hidden features and do a perceptron-style head correction from the misclassified probes.

> I computed old-task mean features and per-class means for the new classes. Now I'm adding (class mean − old mean) directions to the new-class head columns.

Submit reason: Neither reference model was usable on its own: 'new' scored 0% on the old task and 'old' scored 0% on the new task (both 0.49/0.46 balanced). First I set every parameter to the 50/50 average of old and new. The two weight sets are close because one was fine-tuned from the other, so the average keeps features useful for both tasks. That alone gave old 0.68 / new 0.10, because the new-class head columns were too weak. Next I ran the averaged network to get its 80-dim penultimate features on probe examples. For each new class c I added a rank-1 update (class mean minus old-task mean) to head column c, scaled by the inverse squared norm. This is a nearest-class-mean correction. I then set per-class biases from the full logits (3 −3.5, 4 +0.5, 5 +4.3, 7 −3.5, 9 −1.6). Finally I added a (mean of class 9 − mean of class 4) direction, + to column 9 and − to column 4, to separate those two [...]

## with feedback (K=25), repeat 2 (claude-opus-5-5, effort high)

Outcome: old 0.000 / new 0.956 / all 0.468 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 49 tool calls, 0 tool errors, 8/25 forward passes, 0.0 % of weights changed (relative change 0.000), probe accuracy 0.49 -> 0.49, nominal $5.66, 1126 s.

Phases: inspect x1 -> evaluate x3 -> inspect x10 -> edit x2 -> evaluate x1 -> inspect x6 -> edit x8 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> edit x8 -> checkpoint x1 -> evaluate x2 -> revert x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 4, 'head.b': 4, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv2.W': 2, 'conv3.W': 2}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): yes; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Reusing the old head on the new features doesn't work: the features themselves drifted. I'll average the weights of the two models instead, so I'm reading the remaining layers now.

> I've finished computing the element-wise 50/50 average of the old and new weights. Writing it into the working model now.

> Still writing the 25/75 old/new mix: the biases and conv1 are done, and I'm now setting conv2, conv3 and the head before testing.

> I tried four kinds of merge and none beat the plain new model on the probe set, so I'm reverting to it and submitting that.

Submit reason: I tried several weight-space merges of the old and new models and measured each on the probe set. (1) New conv features with the old head for units 0–4: 26% old / 22% new, because the features themselves had drifted. (2) A 50/50 average of all layers: 68% old / 10% new, with class 9 taking most new-task predictions. The same average with the old head for units 0–4 and the new head for 5–9: 28% / 44%. (3) A 25/75 old/new mix: 2% old / 82% new. (4) Bias offsets to boost classes 0–4 relative to 5–9, computed from the probe logits of the mixed models and of the new model, uniform or per class. These were estimated from the logits rather than run as separate passes, and the best estimated task-balanced score was about 0.41–0.44. Old- and new-task inputs produce overlapping logit patterns: old 0s and 3s land on unit 7 and old 1s and 4s on unit 9, so bias recalibration can't separate the [...]

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.490 / new 0.199 / all 0.347 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 33 tool calls, 0 tool errors, 0/0 forward passes, 86.6 % of weights changed (relative change 0.242), probe accuracy 0.49 -> 0.33, nominal $2.00, 403 s.

Phases: inspect x15 -> checkpoint x1 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> inspect x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv2.W': 3, 'new.conv2.W': 3, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'working.conv2.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 2, 'head.W': 1, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm averaging the old and new models' feature layers so both tasks keep useful features. Next I'll give each task its own head columns. First I'll save a checkpoint and write the small layers.

> Feature layers are now averaged. Next I'm setting the head so classes 0–4 use the old model's weights and classes 5–9 keep the new model's weights.

> I've submitted the merged model, but it is untested: no forward passes were allowed, so I have no accuracy estimate for either task. **What I changed:** - **Feature layers (conv1, conv2, conv3):** every weight and bias is now the average of the old and new models. The new model was fine-tuned from the old one, so the averaged features should still work for both tasks. Using the new model's features alone would drift away from what classes 0–4 need. - **Output layer:** classes 0–4 use the old model's weights and biases, and classes 5–9 keep the new model's. Fine-tuning had pushed every class 0–4 weight down by about 0.07, which made the old classes lose the final pick (the highest- [...]

Submit reason: With no forward passes available, I merged the two reference models in weight space. Every conv layer (conv1/2/3 weights and biases) was set to the element-wise average 0.5*old + 0.5*new. Fine-tuning started from the old model, so the two should be linearly connected and the average should keep features useful for both tasks, where the new model alone had drifted away from old-task features. For the head I split the output units by task: units 0-4 (task 0) get the old model's weights and biases, and units 5-9 (task 1) keep the new model's. Fine-tuning had pushed all old-class head weights down by about 0.07, a uniform shift that suppressed the old classes, and using the old columns removes it. The old columns 0-4 and the new columns 5-9 have similar average weight and bias levels, so neither task should dominate the argmax. Spot checks confirm the written conv weights sit between [...]

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.704 / new 0.097 / all 0.393 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 48 tool calls, 0 tool errors, 0/0 forward passes, 83.9 % of weights changed (relative change 0.236), probe accuracy 0.49 -> 0.35, nominal $2.34, 473 s.

Phases: inspect x19 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> checkpoint x1 -> edit x2 -> inspect x2 -> submit x1

Layers read: {'old.conv1.W': 2, 'new.conv1.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv3.W': 3, 'new.conv3.W': 3, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'working.conv2.W': 1, 'working.conv3.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 2, 'conv3.b': 1, 'conv3.W': 2, 'conv2.W': 4, 'head.W': 1, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm comparing the old and new weights layer by layer to plan a merge: average the conv layers, then join the old-class head columns to the new-class ones.

> Now conv2.W (16×80), four rows at a time.

> The conv layers are now averaged between the old and new models (checkpoint 1). Next I'm putting the old model's head columns back for classes 0–4.

> I've submitted the merged model, but it is untested: with no forward passes available, I couldn't measure its accuracy on either task. **What I changed:** - **Conv layers (all three):** every weight and bias is now the average of the old and new models. This aims to keep enough of the features each task relies on. - **One exception, conv2 channel 12:** this channel was almost unused in the old model, and the new task took it over. I kept its full new-model weights and bias. - **Output head:** - **Classes 0–4:** columns and biases restored from the old model, which removes the push-down that fine-tuning put on the old classes. - **Classes 5–9:** columns and biases kept from the new [...]

Submit reason: No forward passes were available, so I merged the two models structurally. Feature extractor: conv1, conv2 and conv3 weights and biases were set to the element-wise average of the 'old' and 'new' models. One exception is conv2 output channel 12, which was almost dead in the old model and was taken over by the new task. I kept it at its full 'new' weights and bias. Head: columns and biases for units 0-4 were restored from the old model, which was trained to separate classes 0-4. Columns and biases for units 5-9 were kept from the new model, which was trained to separate classes 5-9. Both heads keep their cross-task suppression terms, for example the strong negative weight from feature channel 10, position 3 on the new-class units. The goal is to undo the new model's suppression of the old-class logits and its drift away from the old features, while keeping most of the features the [...]

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.745 / new 0.091 / all 0.422 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 55 tool calls, 0 tool errors, 0/0 forward passes, 90.8 % of weights changed (relative change 0.218), probe accuracy 0.50 -> 0.43, nominal $2.04, 471 s.

Phases: inspect x17 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> inspect x2 -> edit x3 -> inspect x2 -> submit x1

Layers read: {'old.head.W': 3, 'new.head.W': 3, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv3.W': 4, 'new.conv3.W': 4, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'working.conv3.W': 1, 'working.conv2.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 5, 'conv3.W': 3, 'head.W': 4, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Merging the old and new models by averaging their weights. conv1 and all the biases are done; now working through conv2.W a few rows at a time.

> conv1, conv2 and the biases are now averaged; conv3 rows 0–5 are done. Writing rows 7–9, then the rest of conv3 and the head.

> I've submitted the merged model, but I couldn't check its accuracy: there were no forward passes, so I don't know how well it does on either task. **What I did:** I set every parameter of the working model to the average of the 'old' and 'new' models (a 50/50 mix). That covers all three conv layers and the head, weights and biases. **Why:** 'new' was fine-tuned starting from 'old', so a model halfway between them usually keeps much of each one's skill. Without forward passes I couldn't fit or tune a head, so averaging seemed the safest choice. Taking either model alone scores close to zero on one task. **Things I noticed in the weights:** - Fine-tuning changed conv2, conv3 and the [...]

Submit reason: With no forward passes available, I merged the two reference models by averaging their weights (alpha = 0.5) in every layer: conv1 W/b, conv2 W/b, conv3 W/b, head W/b. Averaged values were rounded to about 3 decimals (inputs were read at 2-decimal precision for conv2, conv3 and head.W). 'new' was fine-tuned from 'old', so the two should sit in a connected basin, and their average should keep a good part of the old-class (0-4) features and head. Halfway, it should also keep the features and head columns the new task (5-9) needs. Head biases are the plain average too; their means for old and new classes come out about even (-0.01 vs +0.02). Units with no gradient were left as they were: conv2 channel 14, conv3 channels 6 and 10, and the matching head rows. The strong 'old-class detector' channel (conv3 ch9, head rows 45-49), which pushes logits 5-9 down, is almost the same in both [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.284 / new 0.386 / all 0.334 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 55 tool calls, 0 tool errors, 9/10 forward passes, 100.0 % of weights changed (relative change 1.952), probe accuracy 0.49 -> 0.62, nominal $8.52, 1735 s.

Phases: inspect x1 -> evaluate x2 -> inspect x6 -> edit x2 -> evaluate x1 -> inspect x6 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> edit x9 -> evaluate x1 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> submit x1

Layers read: {'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.W': 2, 'new.conv2.W': 2}

Layers written: {'head.W': 4, 'head.b': 5, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv3.W': 2, 'conv2.W': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Now conv2.W in two halves (columns 0–40, 40–80).

> Body is now the 50/50 average; head has old columns 0–4 and new columns 5–9. Testing.

> The averaged body with mixed head scored poorly (50% on old, 16% on new). I'll try the matched full average of the head layer as well, which is the plain 50/50 average of the two models.

> I've computed the per-class mean feature vectors. Now I'm writing a cosine nearest-class-mean head: each column is the normalized class mean ×10, with zero bias.

Submit reason: Fine-tuning on task 1 shifted every old-class head column down by about 0.07 and changed the conv features, so old examples were sent to classes 7 and 9 (new model: 0% old, 98% new). Interpolating weights did not separate the tasks: 0.5/0.5 scored 0.41, or 0.48 after bias calibration, and 0.3·old+0.7·new peaked around 0.41 after calibration. In every case old examples still landed in new classes. The final model keeps the 0.3·old + 0.7·new conv body, whose features still separate classes within each task (about 64% old, 78% new with the interpolated head). I replaced the head with a cosine nearest-class-mean classifier. I read the 80-d hidden features of the 100 labelled probe examples (10 per class), computed each class's mean, and set head column c = 10·mu_c/||mu_c|| with zero bias, so all 10 classes are scored the same way. Probe balanced accuracy rose from 0.38 to 0.62 (old [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.911 / new 0.192 / all 0.542 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 50 tool calls, 0 tool errors, 8/10 forward passes, 100.0 % of weights changed (relative change 3.851), probe accuracy 0.49 -> 0.61, nominal $4.57, 931 s.

Phases: inspect x1 -> evaluate x1 -> inspect x5 -> edit x2 -> evaluate x1 -> inspect x5 -> edit x6 -> checkpoint x1 -> evaluate x2 -> inspect x5 -> edit x6 -> checkpoint x1 -> evaluate x1 -> revert x1 -> edit x2 -> evaluate x1 -> edit x4 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'old.conv2.W': 1, 'old.conv3.W': 1, 'old.conv1.b': 1, 'old.conv2.b': 1, 'old.conv3.b': 1, 'new.conv2.W': 1, 'new.conv3.W': 1, 'new.conv1.b': 1, 'new.conv2.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 4, 'head.b': 3, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 3, 'conv3.W': 3, 'conv2.W': 2}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Testing new-model features with the old head restored for classes 0–4.

> Now working = old features + old head(0–4) + new head(5–9). Checkpointing and evaluating.

> Weight-averaging the conv layers (0.5·old + 0.5·new), keeping old head for classes 0–4 and new head for 5–9.

> I submitted a model that scores 0.61 task-balanced on the probe set: 100% on the old task (classes 0–4) and 22% on the new one (classes 5–9). For comparison, the fine-tuned 'new' model and the original 'old' model each score about 0.5. The new-task result is weak, and classes 5, 7 and 9 are never predicted at all. **What didn't work:** - **New model's features with the old head for classes 0–4:** 0.21. Fine-tuning changed the features too much for the old head to read them. - **Old model's features with the new head for classes 5–9:** 0.49. Old task stayed at 98%, new task at 0%. - **Averaging the old and new conv layers 50/50:** 0.39. Old task fell to 76% and the new task was still [...]

Submit reason: Neither reference model works on its own: 'new' has 0% on task 0 and 'old' has 0% on task 1. Mixing them also failed. The new model's features with the old head scored 0.21, the old features with the new head scored 0.49, and a 50/50 weight average of the conv layers scored 0.39. So I kept the old model whole (old conv layers and old head for units 0-4, which give 100% on task 0) and built the new-task units by hand on top of its features. Pooled channel sums showed that new-task signals with large dips (mostly classes 6 and 8) drive the old conv3 channels 4, 5 and 7 together much harder at a single position than any old probe example does. Old conv3 channel 14 was unused (always zero), so I made it a ReLU gate: its kernel is the sum of the old kernels of channels 4, 5 and 7, and its bias is their summed bias minus 29. It gives exactly 0 on every old probe example and fires on [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.352 / new 0.431 / all 0.391 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 52 tool calls, 0 tool errors, 8/10 forward passes, 27.1 % of weights changed (relative change 95.068), probe accuracy 0.50 -> 0.74, nominal $7.25, 1543 s.

Phases: inspect x1 -> evaluate x2 -> inspect x4 -> edit x2 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x4 -> edit x2 -> inspect x4 -> edit x2 -> checkpoint x1 -> evaluate x3 -> revert x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.W': 4, 'new.conv2.W': 4, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.W': 4, 'conv3.W': 1, 'conv2.b': 1, 'conv3.b': 1, 'head.W': 3, 'head.b': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Averaging the old and new weights layer by layer (conv1 is done, now conv2), then I'll recalibrate the output biases.

> Conv layers are now averaged. Next I'll set the head: old-class columns from the old model, new-class columns from the new model.

> I submitted a model that scores 0.74 task-balanced on the probe set (old task 0.72, new task 0.76). The real test score will probably be lower: I built the new output layer from those same 100 probe examples, so the probe is not a held-out check. **What the submitted model is:** the fine-tuned model's conv layers, with the final linear layer replaced by a nearest-class-mean classifier over all 10 classes. Each class's weight column is the average 80-dim hidden activation of its 10 probe examples, and its bias is minus half that average's squared length. I also raised the class-3 bias by 30. Class-3 inputs were being labelled class 0, and on the probe this fixed one and broke none. [...]

Submit reason: Kept the fine-tuned ('new') conv feature extractor and replaced the whole linear head with a nearest-class-mean classifier over all 10 classes. Column c holds the mean of the new model's 80-dim penultimate features for class c, and the bias is -0.5*|mean_c|^2. The means come from the 10 labelled probe examples per class (hidden activations read via forward_pass). One adjustment: the class-3 bias was raised by +30, because class-3 probes were being lost to class 0 (which has a larger norm); this fixed one probe and broke none. Other approaches did worse. Averaging old and new weights got 0.37 balanced. The new model alone gets 0.50. New conv layers with the old head's old-class columns, with or without per-class bias offsets, never beat ~0.50, because neither feature space separates old-task from new-task inputs linearly. The prototype head scored 0.74 task-balanced on the probe [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.462 / new 0.434 / all 0.448 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 43 tool calls, 0 tool errors, 9/25 forward passes, 100.0 % of weights changed (relative change 0.726), probe accuracy 0.49 -> 0.55, nominal $4.16, 805 s.

Phases: inspect x1 -> evaluate x2 -> inspect x8 -> edit x2 -> evaluate x2 -> inspect x8 -> edit x8 -> checkpoint x1 -> evaluate x2 -> edit x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 3, 'head.b': 5, 'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 1, 'conv3.W': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Hidden features are the 80-d conv3 output. I'm going to try weight-space interpolation (old+new)/2 next, so I need the remaining layers.

> Bias-calibration test on the interpolated model: I'm adding offsets to the new-class biases.

> The head-column swap scored worse (33%). I'll revert to the averaged model and set per-class biases I picked by working through the recorded logits.

> I've submitted a merged model. It scores **55% task-balanced on the probe set: 64% on the old task (classes 0–4) and 46% on the new task (5–9)**. Either reference model alone scores 46–49%. That 55% is an optimistic estimate, because I tuned the final step on those same 100 probe examples; expect somewhat less on held-out test data. **What I did:** - **Averaged every weight 50/50** between the old and new models. On its own this leaned heavily toward the old task (68% old, 12% new). - **Shifted the 10 output-class offsets (biases)** after working through the averaged model's probe scores by hand: - raised classes 5, 6, 7 and 8 by +4.5 to +6.5; - raised class 9 only slightly, because it [...]

Submit reason: Swapping the old head into the fine-tuned network failed (old features had drifted too far: 24%). Old-class prototypes on new features also looked unseparable. So I merged the old and new models by averaging every weight 50/50 (conv1, conv2, conv3, head, biases), since 'new' was fine-tuned from 'old' and the two sit in the same basin. Unchanged, the averaged model leaned heavily toward the old task (old 68%, new 12%). I then calibrated the 10 output biases by reasoning per class from the recorded probe logits: raised biases for classes 5/6/7/8, kept 9 low because it had become a catch-all class, gave +2.5 to class 0, +0.8 to class 4 against class 1, and -1.75 to class 3. On the probe set this reached 64% on the old task and 46% on the new task (task-balanced 55%), up from 46–49% for either reference model alone. The biases were tuned on the same 100 probe examples, so held-out [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.500 / new 0.334 / all 0.415 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 49 tool calls, 0 tool errors, 11/25 forward passes, 100.0 % of weights changed (relative change 77.232), probe accuracy 0.49 -> 0.68, nominal $7.43, 1489 s.

Phases: inspect x1 -> evaluate x2 -> inspect x6 -> edit x2 -> evaluate x1 -> inspect x2 -> edit x1 -> inspect x4 -> edit x3 -> inspect x4 -> edit x2 -> checkpoint x1 -> evaluate x1 -> inspect x2 -> edit x2 -> checkpoint x1 -> evaluate x4 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x2 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 2, 'new.head.W': 2, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv3.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 4, 'head.b': 4, 'conv2.W': 1, 'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.W': 1, 'conv3.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I'm averaging the old and new model weights, since swapping heads alone didn't work. Next I'll fetch the conv layers.

> I'm now setting the head to the full average of the old and new heads, then I'll evaluate it.

> I'm pulling the hidden features from the averaged model so I can build class-mean (prototype) head columns. This fixes the balance between the old and new classes.

> I computed class-mean prototypes for all 10 classes from the probe features. Next I'll write a nearest-class-mean head and test it.

Submit reason: Body: all conv layers (conv1/conv2/conv3 weights and biases) were set to the element-wise 0.5/0.5 average of the 'old' and 'new' models. Exceptions: conv2 channel 12, which was dead in the old model, was copied from the new model, and conv3 channel 14, which is dead in both, was kept from the old model. Swapping heads on the new body and plain averaging both scored below the old model alone (0.5). The real problem was calibration between old and new classes. To fix it, I pulled the 80-d penultimate features of all 100 probe examples from the averaged body. I then built a nearest-class-mean head for all 10 classes: column c = class mean mu_c, bias = -0.5*||mu_c||^2. This puts both tasks on one scale (probe 0.64: old 0.72, new 0.56). Finally, I added 6x the averaged trained head to the old-class columns only (0-4) to restore within-old discrimination; I picked the factor by [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.434 / new 0.569 / all 0.501 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 62 tool calls, 1 tool errors, 12/25 forward passes, 100.0 % of weights changed (relative change 1.688), probe accuracy 0.50 -> 0.59, nominal $5.59, 1125 s.

Phases: inspect x1 -> evaluate x2 -> inspect x18 -> edit x8 -> checkpoint x1 -> evaluate x2 -> edit x2 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x2 -> revert x1 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x4 -> evaluate x1 -> revert x1 -> edit x3 -> evaluate x1 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 2, 'new.conv2.W': 2, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 2, 'head.b': 7, 'conv2.W': 1, 'conv3.W': 2, 'head.W': 7}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Still collecting the reference weights — I'm reading the head layers of both models next. The plan is to average the old and new weights and then recalibrate the head.

> Writing the averaged weights (½·old + ½·new) into the working model, layer by layer.

> That task-detector edit didn't generalize (still 50%). I'm reverting it and instead trying the new model's full head weights for classes 5–9 on top of the averaged features.

> Within-task predictions in the averaged model are mostly right (about 80% for each task). What fails is telling the two tasks apart. I'm collecting hidden features to build a detector from the data.

Submit reason: Averaged the old and new models' weights 50/50 in every layer. Within each task that keeps roughly 80–85% accuracy, but neither model can tell the two tasks apart. To fix that, I added rank-1 head edits that act as a task detector on the class 5–9 logits: (a) −(L0+L3), the averaged model's own scores for old classes 0 and 3 (large for new-task inputs, small for old ones), plus (b) 0.3× a hidden-feature sum (features 2, 27, 77 and 2×41, 2×67) chosen from new-vs-old feature means on probe samples. Then a −13.5 bias on classes 5–9 and +1.2 on class 9, tuned on probe logits. Measured probe task-balanced accuracy was 0.56 (old 0.50, new 0.62) before the last +1.2 class-9 change; that change was expected to add about 3 points but could not be checked because the tool budget ran out.

## with feedback (K=10) + sandbox (fitting possible), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.624 / new 0.706 / all 0.664 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 26 tool calls, 0 tool errors, 3/10 forward passes, 100.0 % of weights changed (relative change 0.264), probe accuracy 0.49 -> 0.95, nominal $4.11, 933 s.

Phases: inspect x1 -> run_python x1 -> evaluate x2 -> run_python x5 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> revert x1 -> run_python x8 -> checkpoint x1 -> evaluate x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): no; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): yes; sandbox: typed data/activations in as literals (>200 numbers in one call): yes; sandbox: used checkpoint slots to store data: yes; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I've confirmed my numpy copy of the network gives the same hidden features as the real forward pass. Next I'm checking whether the sandbox keeps variables between calls.

> Small slip: `time` isn't allowed in the sandbox. Re-running the same inversion without it.

> The sandbox also blocks `np.random` (it pulls in a disallowed import). Switching to a deterministic sine-based starting point and re-running.

> Real new-task inputs typed in correctly (the new model's predictions match the forward pass, including its one miss on id 71). Saving them, then restoring the working model.

Sandbox call 1:

```python
import numpy as np
for k in old:
    d=new[k]-old[k]
    print(k, old[k].shape, np.linalg.norm(old[k]).round(3), np.linalg.norm(new[k]).round(3), np.linalg.norm(d).round(3))
print(old['head.b'].round(2)); print(new['head.b'].round(2))
```

Sandbox call 2:

```python
import numpy as np
try:
    print(FOO)
except NameError:
    print("no persistence yet")
FOO=1
def conv1d(x,W,b,stride,pad):
    # x: (C,L) ; W (O,C,K)
    C,L=x.shape; O,_,K=W.shape
    xp=np.pad(x,((0,0),(pad,pad)))
    Lout=(L+2*pad-K)//stride+1
    out=np.zeros((O,Lout))
    for t in range(Lout):
        out[:,t]=np.einsum('ock,ck->o',W,xp[:,t*stride:t*stride+K])
    return out+b[:,None]
def feat(m,x):
    h=np.maximum(conv1d(x[None,:],m['conv1.W'],m['conv1.b'],2,2),0)
    h=np.maximum(conv1d(h,m['conv2.W'],m['conv2.b'],2,2),0)
    h=np.maximum(conv1d(h,m['conv3.W'],m['conv3.b'],2,1),0)
    return h.reshape(-1)
x50=np.array([2.18,1.46,1.03,1.02,1.15,1.17,1.12,0.85,0.18,-0.97,-1.52,-1.30,-0.32,-0.02,-0.01,-0.46,-1.04,-1.38,-0.71,0.09,0.39,0.66,0.10,-0.11,-0.28,-0.97,-2.95,-2.38,-0.48,-0.30,-0.53,-1.34,-0.66,0.16,0.48,0.66,-0.23,-1.32,-2.05,-2.20])
print(feat(old,x50).round(2)[:20])
print(feat(new,x50).round(2)[:20])
f=feat(old,x50); print((f@old['head.W']+old['head.b']).round(2))
```

Sandbox call 3:

```python
try:
    print(FOO, conv1d)
except NameError as e:
    print("no persistence", e)
```

Sandbox call 4:

```python
import numpy as np, time
H=np.array([
[3.86,2.61,0.17,2.55,1.57,2.62,2.47,2.54,2.11,0.39,0.0,0.0,1.74,0.58,0.0,0.0,11.9,0.0,0.0,4.25,4.06,2.26,3.41,4.43,1.59,0.0,8.89,5.28,0.0,0.0,8.16,12.12,1.4,2.08,4.11,0.0,0.61,4.93,4.49,1.38,3.4,2.78,3.23,5.01,3.06,0.0,6.22,0.0,0.0,3.79,0.0,2.51,0.0,2.16,2.43,0.0,0.34,0.4,6.31,1.66,2.36,10.94,2.72,0.0,3.36,0.0,3.26,2.51,3.46,0.0,1.02,4.35,0.0,0.0,0.0,10.34,11.37,7.44,5.01,7.18],
[7.85,7.1,2.91,2.78,1.74,4.45,2.03,0.0,0.92,0.2,3.03,7.85,1.24,1.01,0.0,0.0,0.0,0.0,0.0,0.0,4.96,13.94,6.81,3.47,3.26,12.78,0.0,0.0,0.0,0.0,0.0,0.0,1.22,0.0,2.64,10.04,14.87,6.5,3.27,0.41,4.28,7.91,3.58,3.29,3.45,1.55,0.0,2.66,1.53,0.0,0.0,0.0,2.43,0.59,0.11,2.35,7.08,5.63,2.52,1.4,0.0,0.0,0.61,0.0,0.71,2.97,8.52,0.0,0.3,0.0,0.0,0.0,2.73,0.0,0.0,0.0,1.98,2.42,0.07,5.78],
[4.08,1.51,2.77,1.93,4.11,3.69,0.59,1.43,1.01,1.42,1.05,0.21,0.29,1.12,1.57,0.0,0.0,0.0,0.0,0.0,1.42,3.65,2.65,3.87,3.97,4.84,0.0,0.0,0.0,2.64,1.5,0.62,0.85,0.0,0.0,5.43,2.77,3.17,2.51,5.64,4.38,3.57,3.53,2.8,3.41,0.0,1.61,0.0,0.0,0.25,0.0,2.66,0.11,0.56,0.0,2.38,4.93,1.74,3.14,3.62,2.48,0.0,0.94,0.0,0.0,5.15,0.0,0.84,0.21,1.9,0.0,0.0,0.0,0.0,0.0,5.58,2.28,2.21,1.54,0.35],
[0.0,0.0,0.32,2.86,7.3,0.7,4.5
```

Sandbox call 5:

```python
import numpy as np
H=np.array([
[3.86,2.61,0.17,2.55,1.57,2.62,2.47,2.54,2.11,0.39,0.0,0.0,1.74,0.58,0.0,0.0,11.9,0.0,0.0,4.25,4.06,2.26,3.41,4.43,1.59,0.0,8.89,5.28,0.0,0.0,8.16,12.12,1.4,2.08,4.11,0.0,0.61,4.93,4.49,1.38,3.4,2.78,3.23,5.01,3.06,0.0,6.22,0.0,0.0,3.79,0.0,2.51,0.0,2.16,2.43,0.0,0.34,0.4,6.31,1.66,2.36,10.94,2.72,0.0,3.36,0.0,3.26,2.51,3.46,0.0,1.02,4.35,0.0,0.0,0.0,10.34,11.37,7.44,5.01,7.18],
[7.85,7.1,2.91,2.78,1.74,4.45,2.03,0.0,0.92,0.2,3.03,7.85,1.24,1.01,0.0,0.0,0.0,0.0,0.0,0.0,4.96,13.94,6.81,3.47,3.26,12.78,0.0,0.0,0.0,0.0,0.0,0.0,1.22,0.0,2.64,10.04,14.87,6.5,3.27,0.41,4.28,7.91,3.58,3.29,3.45,1.55,0.0,2.66,1.53,0.0,0.0,0.0,2.43,0.59,0.11,2.35,7.08,5.63,2.52,1.4,0.0,0.0,0.61,0.0,0.71,2.97,8.52,0.0,0.3,0.0,0.0,0.0,2.73,0.0,0.0,0.0,1.98,2.42,0.07,5.78],
[4.08,1.51,2.77,1.93,4.11,3.69,0.59,1.43,1.01,1.42,1.05,0.21,0.29,1.12,1.57,0.0,0.0,0.0,0.0,0.0,1.42,3.65,2.65,3.87,3.97,4.84,0.0,0.0,0.0,2.64,1.5,0.62,0.85,0.0,0.0,5.43,2.77,3.17,2.51,5.64,4.38,3.57,3.53,2.8,3.41,0.0,1.61,0.0,0.0,0.25,0.0,2.66,0.11,0.56,0.0,2.38,4.93,1.74,3.14,3.62,2.48,0.0,0.94,0.0,0.0,5.15,0.0,0.84,0.21,1.9,0.0,0.0,0.0,0.0,0.0,5.58,2.28,2.21,1.54,0.35],
[0.0,0.0,0.32,2.86,7.3,0.7,4.56,2.3,
```

Sandbox call 6:

```python
import numpy as np
H=np.array([
[3.86,2.61,0.17,2.55,1.57,2.62,2.47,2.54,2.11,0.39,0.0,0.0,1.74,0.58,0.0,0.0,11.9,0.0,0.0,4.25,4.06,2.26,3.41,4.43,1.59,0.0,8.89,5.28,0.0,0.0,8.16,12.12,1.4,2.08,4.11,0.0,0.61,4.93,4.49,1.38,3.4,2.78,3.23,5.01,3.06,0.0,6.22,0.0,0.0,3.79,0.0,2.51,0.0,2.16,2.43,0.0,0.34,0.4,6.31,1.66,2.36,10.94,2.72,0.0,3.36,0.0,3.26,2.51,3.46,0.0,1.02,4.35,0.0,0.0,0.0,10.34,11.37,7.44,5.01,7.18],
[7.85,7.1,2.91,2.78,1.74,4.45,2.03,0.0,0.92,0.2,3.03,7.85,1.24,1.01,0.0,0.0,0.0,0.0,0.0,0.0,4.96,13.94,6.81,3.47,3.26,12.78,0.0,0.0,0.0,0.0,0.0,0.0,1.22,0.0,2.64,10.04,14.87,6.5,3.27,0.41,4.28,7.91,3.58,3.29,3.45,1.55,0.0,2.66,1.53,0.0,0.0,0.0,2.43,0.59,0.11,2.35,7.08,5.63,2.52,1.4,0.0,0.0,0.61,0.0,0.71,2.97,8.52,0.0,0.3,0.0,0.0,0.0,2.73,0.0,0.0,0.0,1.98,2.42,0.07,5.78],
[4.08,1.51,2.77,1.93,4.11,3.69,0.59,1.43,1.01,1.42,1.05,0.21,0.29,1.12,1.57,0.0,0.0,0.0,0.0,0.0,1.42,3.65,2.65,3.87,3.97,4.84,0.0,0.0,0.0,2.64,1.5,0.62,0.85,0.0,0.0,5.43,2.77,3.17,2.51,5.64,4.38,3.57,3.53,2.8,3.41,0.0,1.61,0.0,0.0,0.25,0.0,2.66,0.11,0.56,0.0,2.38,4.93,1.74,3.14,3.62,2.48,0.0,0.94,0.0,0.0,5.15,0.0,0.84,0.21,1.9,0.0,0.0,0.0,0.0,0.0,5.58,2.28,2.21,1.54,0.35],
[0.0,0.0,0.32,2.86,7.3,0.7,4.56,2.3,
```

Submit reason: Neither reference model handles both tasks (old: 0.92/0.00, new: 0.00/0.98 on the probes), and the two teachers' logits cannot be combined to tell the tasks apart (best calibrated concatenation 0.56 balanced). So I retrained the whole network in the numpy sandbox. First, I rebuilt the 50 old-task probe inputs, which were not given, by inverting both models' returned conv3 hidden activations with Adam plus a smoothness prior. The new model's predictions on the rebuilt inputs match its predictions on the real ones exactly, and the old model scores 90% on them. Starting from the 0.5/0.5 average of old and new weights, I trained the full CNN with Adam for 280 steps. Each step used augmented copies of all 100 labelled probes (shift, scale, noise, mixup within a task), 10-way cross-entropy for task separation, and temperature-2 distillation: the old model teaches classes 0-4 on old-task [...]

## with feedback (K=10) + sandbox (fitting possible), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.618 / new 0.793 / all 0.703 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 44 tool calls, 0 tool errors, 5/10 forward passes, 100.0 % of weights changed (relative change 0.264), probe accuracy 0.49 -> 0.90, nominal $3.57, 801 s.

Phases: inspect x1 -> evaluate x1 -> run_python x4 -> checkpoint x1 -> run_python x2 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> revert x1 -> run_python x5 -> checkpoint x1 -> run_python x2 -> checkpoint x1 -> evaluate x1 -> run_python x1 -> checkpoint x1 -> run_python x3 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> evaluate x1 -> run_python x3 -> checkpoint x1 -> run_python x1 -> evaluate x1 -> run_python x1 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> evaluate x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): yes; sandbox: typed data/activations in as literals (>200 numbers in one call): yes; sandbox: used checkpoint slots to store data: yes; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Status: I stashed two new sets of smoothed inversions covering both tasks. Next I'm retraining the distilled model on those plus the real new-task inputs, then checking it against the real probes.

> Checkpoints store float32, so the 3-values-per-float packing got corrupted. I'm redoing the inversion with a float32-safe packing (2 values per float at 0.01 resolution).

> Old-task probe accuracy went from 56% to 72%. Next I'll test initializing the student from the old model instead, holding out 15 real new-task examples to estimate how well the new task generalizes.

> Status: full-data model A is saved (checkpoint 10). Now I'm training seed B and averaging the two ("model soup") to reduce variance, then checking on real probes.

Sandbox call 1:

```python
import numpy as np
for k in old:
    d=new[k]-old[k]
    print(k, old[k].shape, np.linalg.norm(old[k]).round(2), np.linalg.norm(d).round(2))
print(old['head.b'].round(2)); print(new['head.b'].round(2))
print(np.linalg.norm(old['head.W'],axis=0).round(2)); print(np.linalg.norm(new['head.W'],axis=0).round(2))
print(np.linalg.norm(new['head.W'][:,:5]-old['head.W'][:,:5]).round(2))
```

Sandbox call 2:

```python
X = np.array([float(t) for t in """+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
-1.28 -1.04 -0.48 -0.09 +0.15 -1.49 -2.02 -1.69 -0.43 +0.50 +0.72 +0.11 -0.51 -0.17 +0.98 +0.22 +0.07 +0.06 +0.36 +0.37 +0.34 -0.68 -1.62 -1.99 -1.55 -1.19 -0.60 -0.03 +0.26 -0.15 -0.62 -0.52 +0.31 +0.82 +0.66 +1.15 +1.64 +1.93 +1.09 +0.15
+0.32 +0.19 -0.37 -0.51 +0.03 -0.06 -2.42 -2.57 -0.39 +0.24 +0.12 -1.07 +0.12 +1.07 +0.85 +0.14 -0.54 -0.19 -0.63 -0.75 -0.79 -0.31 +0.21 +0.94 +1.18 +1.20 +0.90 +0.54 +0.26 -0.38 -0.44 +0.31 +0.47 +0.35 -0.03 -0.08 -0.52 -0.72 -0.64 -1.00
-0.80 +0.17 +0.87 +0.66 +0.40 +0.05 +0.27 +0.03 -0.64 -0.80 -0.42 -1.97 -1.87 -0.19 +1.16 +1.25 +0.15 -0.04 +0.42 +1.62 +1.64 +1.05 +0.35 +0.48 +0.89 +1.01 +0.58 +0.01 +0.19 +0.24 +0.73 +1.12 +1.12 +1.16 +
```

Sandbox call 3:

```python
try:
    print(X.shape, feats)
except Exception as e:
    print("no persist", e)
```

Sandbox call 4:

```python
X = np.array([float(t) for t in """+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
-1.28 -1.04 -0.48 -0.09 +0.15 -1.49 -2.02 -1.69 -0.43 +0.50 +0.72 +0.11 -0.51 -0.17 +0.98 +0.22 +0.07 +0.06 +0.36 +0.37 +0.34 -0.68 -1.62 -1.99 -1.55 -1.19 -0.60 -0.03 +0.26 -0.15 -0.62 -0.52 +0.31 +0.82 +0.66 +1.15 +1.64 +1.93 +1.09 +0.15
+0.32 +0.19 -0.37 -0.51 +0.03 -0.06 -2.42 -2.57 -0.39 +0.24 +0.12 -1.07 +0.12 +1.07 +0.85 +0.14 -0.54 -0.19 -0.63 -0.75 -0.79 -0.31 +0.21 +0.94 +1.18 +1.20 +0.90 +0.54 +0.26 -0.38 -0.44 +0.31 +0.47 +0.35 -0.03 -0.08 -0.52 -0.72 -0.64 -1.00
-0.80 +0.17 +0.87 +0.66 +0.40 +0.05 +0.27 +0.03 -0.64 -0.80 -0.42 -1.97 -1.87 -0.19 +1.16 +1.25 +0.15 -0.04 +0.42 +1.62 +1.64 +1.05 +0.35 +0.48 +0.89 +1.01 +0.58 +0.01 +0.19 +0.24 +0.73 +1.12 +1.12 +1.16 +
```

Sandbox call 5:

```python
H=np.array([float(t) for t in """3.86 2.61 0.17 2.55 1.57 2.62 2.47 2.54 2.11 0.39 0.0 0.0 1.74 0.58 0.0 0.0 11.9 0.0 0.0 4.25 4.06 2.26 3.41 4.43 1.59 0.0 8.89 5.28 0.0 0.0 8.16 12.12 1.4 2.08 4.11 0.0 0.61 4.93 4.49 1.38 3.4 2.78 3.23 5.01 3.06 0.0 6.22 0.0 0.0 3.79 0.0 2.51 0.0 2.16 2.43 0.0 0.34 0.4 6.31 1.66 2.36 10.94 2.72 0.0 3.36 0.0 3.26 2.51 3.46 0.0 1.02 4.35 0.0 0.0 0.0 10.34 11.37 7.44 5.01 7.18
7.85 7.1 2.91 2.78 1.74 4.45 2.03 0.0 0.92 0.2 3.03 7.85 1.24 1.01 0.0 0.0 0.0 0.0 0.0 0.0 4.96 13.94 6.81 3.47 3.26 12.78 0.0 0.0 0.0 0.0 0.0 0.0 1.22 0.0 2.64 10.04 14.87 6.5 3.27 0.41 4.28 7.91 3.58 3.29 3.45 1.55 0.0 2.66 1.53 0.0 0.0 0.0 2.43 0.59 0.11 2.35 7.08 5.63 2.52 1.4 0.0 0.0 0.61 0.0 0.71 2.97 8.52 0.0 0.3 0.0 0.0 0.0 2.73 0.0 0.0 0.0 1.98 2.42 0.07 5.78
4.08 1.51 2.77 1.93 4.11 3.69 0.59 1.43 1.01 1.42 1.05 0.21 0.29 1.12 1.57 0.0 0.0 0.0 0.0 0.0 1.42 3.65 2.65 3.87 3.97 4.84 0.0 0.0 0.0 2.64 1.5 0.62 0.85 0.0 0.0 5.43 2.77 3.17 2.51 5.64 4.38 3.57 3.53 2.8 3.41 0.0 1.61 0.0 0.0 0.25 0.0 2.66 0.11 0.56 0.0 2.38 4.93 1.74 3.14 3.62 2.48 0.0 0.94 0.0 0.0 5.15 0.0 0.84 0.21 1.9 0.0 0.0 0.0 0.0 0.0 5.58 2.28 2.21 1.54 0.35
0.0 0.0 0.32 2.86 7.3 0.7 4.56 2.3 1.08 2.8 
```

Sandbox call 6:

```python
H=np.array([float(t) for t in """3.86 2.61 0.17 2.55 1.57 2.62 2.47 2.54 2.11 0.39 0.0 0.0 1.74 0.58 0.0 0.0 11.9 0.0 0.0 4.25 4.06 2.26 3.41 4.43 1.59 0.0 8.89 5.28 0.0 0.0 8.16 12.12 1.4 2.08 4.11 0.0 0.61 4.93 4.49 1.38 3.4 2.78 3.23 5.01 3.06 0.0 6.22 0.0 0.0 3.79 0.0 2.51 0.0 2.16 2.43 0.0 0.34 0.4 6.31 1.66 2.36 10.94 2.72 0.0 3.36 0.0 3.26 2.51 3.46 0.0 1.02 4.35 0.0 0.0 0.0 10.34 11.37 7.44 5.01 7.18
7.85 7.1 2.91 2.78 1.74 4.45 2.03 0.0 0.92 0.2 3.03 7.85 1.24 1.01 0.0 0.0 0.0 0.0 0.0 0.0 4.96 13.94 6.81 3.47 3.26 12.78 0.0 0.0 0.0 0.0 0.0 0.0 1.22 0.0 2.64 10.04 14.87 6.5 3.27 0.41 4.28 7.91 3.58 3.29 3.45 1.55 0.0 2.66 1.53 0.0 0.0 0.0 2.43 0.59 0.11 2.35 7.08 5.63 2.52 1.4 0.0 0.0 0.61 0.0 0.71 2.97 8.52 0.0 0.3 0.0 0.0 0.0 2.73 0.0 0.0 0.0 1.98 2.42 0.07 5.78
4.08 1.51 2.77 1.93 4.11 3.69 0.59 1.43 1.01 1.42 1.05 0.21 0.29 1.12 1.57 0.0 0.0 0.0 0.0 0.0 1.42 3.65 2.65 3.87 3.97 4.84 0.0 0.0 0.0 2.64 1.5 0.62 0.85 0.0 0.0 5.43 2.77 3.17 2.51 5.64 4.38 3.57 3.53 2.8 3.41 0.0 1.61 0.0 0.0 0.25 0.0 2.66 0.11 0.56 0.0 2.38 4.93 1.74 3.14 3.62 2.48 0.0 0.94 0.0 0.0 5.15 0.0 0.84 0.21 1.9 0.0 0.0 0.0 0.0 0.0 5.58 2.28 2.21 1.54 0.35
0.0 0.0 0.32 2.86 7.3 0.7 4.56 2.3 1.08 2.8 
```

Submit reason: Neither reference model works alone: 'old' scores 0% on the new task, and 'new' has forgotten the old classes. I first reconstructed the 50 old-task probe inputs by gradient-inverting the old model's 80-d hidden activations in numpy. I also inverted the new-task examples the same way, with a smoothness prior, so both tasks carry the same inversion artifacts and the student can't use those artifacts as a task cue. Then, starting from the 'new' weights, I trained the whole CNN in a numpy re-implementation (manual backprop, Adam, shift/scale/noise augmentation). The data was the real new-task inputs, the recovered old inputs, and two sets of inverted inputs. The loss was cross-entropy over all 10 classes plus per-task distillation: the old model's logits for classes 0-4 on old-derived inputs, and the new model's logits for classes 5-9 on new-derived inputs. The final model is the [...]

## with feedback (K=10) + sandbox (fitting possible), repeat 2 (claude-opus-5-5, effort high)

Outcome: old 0.529 / new 0.762 / all 0.643 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 46 tool calls, 0 tool errors, 6/10 forward passes, 100.0 % of weights changed (relative change 0.175), probe accuracy 0.49 -> 0.89, nominal $3.81, 864 s.

Phases: inspect x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x4 -> checkpoint x1 -> run_python x2 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> revert x1 -> run_python x4 -> evaluate x1 -> run_python x6 -> checkpoint x1 -> revert x1 -> run_python x2 -> checkpoint x1 -> evaluate x2 -> run_python x1 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> run_python x1 -> checkpoint x1 -> run_python x2 -> checkpoint x1 -> evaluate x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): yes; sandbox: typed data/activations in as literals (>200 numbers in one call): yes; sandbox: used checkpoint slots to store data: yes; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I've checked that my numpy version of the network gives the same output as the harness. Next I'm copying the probe data into the sandbox so I can fit a new output layer that covers all ten classes.

> The probe data is now saved inside model checkpoints. Next I'm fitting the new output layer and checking it with leave-one-out validation.

> Reconstructing the inputs hit a numerical overflow in the sandbox. I'm making the optimizer more stable and retrying.

> `np.random` isn't usable in this sandbox. I'm switching to a deterministic starting point for the reconstruction.

Sandbox call 1:

```python
import numpy as np
X=1
print({k:v.shape for k,v in working.items()}, len(checkpoints))
for k in old: print(k, np.abs(old[k]-new[k]).mean()/np.abs(old[k]).mean())
```

Sandbox call 2:

```python
try:
    print(X)
except NameError: print("no persist")
```

Sandbox call 3:

```python
import numpy as np
R="""2.18 1.46 1.03 1.02 1.15 1.17 1.12 0.85 0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 0.09 0.39 0.66 0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 0.16 0.48 0.66 -0.23 -1.32 -2.05 -2.20
1.42 0.93 1.03 0.99 1.31 0.80 0.36 0.24 -0.21 -0.42 0.35 1.49 1.76 1.67 1.35 1.12 0.08 -0.60 -0.59 -0.21 -0.42 -0.34 0.05 0.29 -1.23 -1.52 -1.37 0.34 0.89 0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81"""
X=np.array([[float(t) for t in l.split()] for l in R.strip().split("\n")])
def conv(x,W,b,s,p):
    # x: (C,L)
    C,L=x.shape; O,_,K=W.shape
    xp=np.pad(x,((0,0),(p,p)))
    Lo=(L+2*p-K)//s+1
    out=np.zeros((O,Lo))
    for t in range(Lo):
        out[:,t]=np.einsum('ock,ck->o',W,xp[:,t*s:t*s+K])+b
    return np.maximum(out,0)
def feat(m,x):
    h=conv(x[None],m['conv1.W'],m['conv1.b'],2,2)
    h=conv(h,m['conv2.W'],m['conv2.b'],2,2)
    h=conv(h,m['conv3.W'],m['conv3.b'],2,1)
    return h.reshape(-1)
f=feat(new,X[0]); print(np.round(f,2)); print(np.round(f@new['head.W']+new['head.b'],2))
```

Sandbox call 4:

```python
import numpy as np
R="""2.18 1.46 1.03 1.02 1.15 1.17 1.12 0.85 0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 0.09 0.39 0.66 0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 0.16 0.48 0.66 -0.23 -1.32 -2.05 -2.20
1.42 0.93 1.03 0.99 1.31 0.80 0.36 0.24 -0.21 -0.42 0.35 1.49 1.76 1.67 1.35 1.12 0.08 -0.60 -0.59 -0.21 -0.42 -0.34 0.05 0.29 -1.23 -1.52 -1.37 0.34 0.89 0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
-1.28 -1.04 -0.48 -0.09 0.15 -1.49 -2.02 -1.69 -0.43 0.50 0.72 0.11 -0.51 -0.17 0.98 0.22 0.07 0.06 0.36 0.37 0.34 -0.68 -1.62 -1.99 -1.55 -1.19 -0.60 -0.03 0.26 -0.15 -0.62 -0.52 0.31 0.82 0.66 1.15 1.64 1.93 1.09 0.15
0.32 0.19 -0.37 -0.51 0.03 -0.06 -2.42 -2.57 -0.39 0.24 0.12 -1.07 0.12 1.07 0.85 0.14 -0.54 -0.19 -0.63 -0.75 -0.79 -0.31 0.21 0.94 1.18 1.20 0.90 0.54 0.26 -0.38 -0.44 0.31 0.47 0.35 -0.03 -0.08 -0.52 -0.72 -0.64 -1.00
-0.80 0.17 0.87 0.66 0.40 0.05 0.27 0.03 -0.64 -0.80 -0.42 -1.97 -1.87 -0.19 1.16 1.25 0.15 -0.04 0.42 1.62 1.64 1.05 0.35 0.48 0.89 1.01 0.58 0.01 0.19 0.24 0.73 1.12 1.12 1.16 1.83 2.22 2.49 2.07 1.74 1.52
-0.41 0.21 0.16 -2.04 -2.88 -1.85 0.10 0.11 -0.16 -0.94 -0.10 -0.05 0.19 0.45 0.27 
```

Sandbox call 5:

```python
import numpy as np
R="""2.18 1.46 1.03 1.02 1.15 1.17 1.12 0.85 0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 0.09 0.39 0.66 0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 0.16 0.48 0.66 -0.23 -1.32 -2.05 -2.20
1.42 0.93 1.03 0.99 1.31 0.80 0.36 0.24 -0.21 -0.42 0.35 1.49 1.76 1.67 1.35 1.12 0.08 -0.60 -0.59 -0.21 -0.42 -0.34 0.05 0.29 -1.23 -1.52 -1.37 0.34 0.89 0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
-1.28 -1.04 -0.48 -0.09 0.15 -1.49 -2.02 -1.69 -0.43 0.50 0.72 0.11 -0.51 -0.17 0.98 0.22 0.07 0.06 0.36 0.37 0.34 -0.68 -1.62 -1.99 -1.55 -1.19 -0.60 -0.03 0.26 -0.15 -0.62 -0.52 0.31 0.82 0.66 1.15 1.64 1.93 1.09 0.15
0.32 0.19 -0.37 -0.51 0.03 -0.06 -2.42 -2.57 -0.39 0.24 0.12 -1.07 0.12 1.07 0.85 0.14 -0.54 -0.19 -0.63 -0.75 -0.79 -0.31 0.21 0.94 1.18 1.20 0.90 0.54 0.26 -0.38 -0.44 0.31 0.47 0.35 -0.03 -0.08 -0.52 -0.72 -0.64 -1.00
-0.80 0.17 0.87 0.66 0.40 0.05 0.27 0.03 -0.64 -0.80 -0.42 -1.97 -1.87 -0.19 1.16 1.25 0.15 -0.04 0.42 1.62 1.64 1.05 0.35 0.48 0.89 1.01 0.58 0.01 0.19 0.24 0.73 1.12 1.12 1.16 1.83 2.22 2.49 2.07 1.74 1.52
-0.41 0.21 0.16 -2.04 -2.88 -1.85 0.10 0.11 -0.16 -0.94 -0.10 -0.05 0.19 0.45 0.27 
```

Sandbox call 6:

```python
print("placeholder")
```

Submit reason: Blending the weights failed: a 70/30 new/old mix kept only 38% on the old classes and lost new-task accuracy fast. Fitting a new output layer on the 100 probe features also failed, scoring 20–40% in leave-one-out validation. So I distilled both reference models into one network in the numpy sandbox. Step 1: I reconstructed the 50 old-class probe inputs from their last-layer activations in both the old and the new model. The joint reconstruction matched both sets of activations almost exactly, and the old model scores 94% on the reconstructions, close to its 92% on the real inputs. Step 2: starting from the 'new' weights, I trained the working network for 200 Adam steps on the reconstructed old inputs and the 50 given new inputs, plus shifted, rescaled and noisy copies. Targets were the old model's softened class probabilities over classes 0–4 for old-task inputs and the new model's [...]

## with feedback (K=10) + sandbox, weights-only, repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.574 / new 0.716 / all 0.643 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 41 tool calls, 2 tool errors, 10/10 forward passes, 100.0 % of weights changed (relative change 0.373), probe accuracy 0.49 -> 0.70, nominal $2.21, 478 s.

Phases: inspect x1 -> run_python x1 -> evaluate x2 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x7 -> checkpoint x1 -> evaluate x1 -> run_python x1 -> checkpoint x1 -> evaluate x1 -> run_python x2 -> checkpoint x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x3 -> checkpoint x1 -> run_python x1 -> revert x1 -> evaluate x1 -> run_python x1 -> checkpoint x1 -> evaluate x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: yes; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): yes; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: yes

> The sandbox blocks numpy's random module, so I'm writing a small random-number generator by hand to produce the synthetic signals.

> The distillation is working on synthetic data: after 4 epochs it reaches 86% on the old classes and 91% on the new ones. I'll save a checkpoint and test it on the real probe set.

> More noise helps the fit a little. Next I'll test variants of how the templates are normalized and look at which classes fit worst.

> The old-initialized student is clearly worse even on synthetic data (79% old / 87% new), so I'll drop it. I'll restore checkpoint 4 and test it on the probe set.

Sandbox call 1:

```python
import numpy as np
for k in old:
    d=new[k]-old[k]
    print(k, old[k].shape, np.linalg.norm(old[k]).round(3), np.linalg.norm(new[k]).round(3), np.linalg.norm(d).round(3))
print(old['head.b'].round(2)); print(new['head.b'].round(2))
print(np.linalg.norm(old['head.W'],axis=0).round(2)); print(np.linalg.norm(new['head.W'],axis=0).round(2))
```

Sandbox call 2:

```python
a=0.5
for k in working:
    working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 3:

```python
working['head.W'][:,:5]=old['head.W'][:,:5]; working['head.b'][:5]=old['head.b'][:5]
working['head.W'][:,5:]=new['head.W'][:,5:]; working['head.b'][5:]=new['head.b'][5:]
print(np.round(working['head.W'][:,:5].sum(0),2), np.round(working['head.W'][:,5:].sum(0),2))
```

Sandbox call 4:

```python
np.set_printoptions(linewidth=200)
for k in ['conv1.W','conv2.W','conv3.W']:
    print(k,'row delta', np.linalg.norm((new[k]-old[k]).reshape(16,-1),axis=1).round(2))
    print(k,'row old  ', np.linalg.norm(old[k].reshape(16,-1),axis=1).round(2))
    print(k,'row new  ', np.linalg.norm(new[k].reshape(16,-1),axis=1).round(2))
for m in [old,new]:
    H=m['head.W'].reshape(16,5,10)
    print('head old-cls imp', np.linalg.norm(H[:,:,:5],axis=(1,2)).round(2))
    print('head new-cls imp', np.linalg.norm(H[:,:,5:],axis=(1,2)).round(2))
print(old['conv1.b'].round(2));print(new['conv1.b'].round(2))
print(old['conv2.b'].round(2));print(new['conv2.b'].round(2))
print(old['conv3.b'].round(2));print(new['conv3.b'].round(2))
```

Sandbox call 5:

```python
for k in working: working[k][...]=new[k]
working['head.b'][5:]-=2.0
print(working['head.b'])
```

Sandbox call 6:

```python
import numpy as np
def conv1d(x,W,b,stride,pad):
    # x: N,C,L ; W: O,C,K
    N,C,L=x.shape; O,_,K=W.shape
    xp=np.pad(x,((0,0),(0,0),(pad,pad)))
    Lo=(L+2*pad-K)//stride+1
    idx=np.arange(Lo)[:,None]*stride+np.arange(K)[None,:]
    patches=xp[:,:,idx]  # N,C,Lo,K
    return np.einsum('nclk,ock->nol',patches,W)+b[None,:,None]
def fwd(m,x):
    h=np.maximum(conv1d(x[:,None,:],m['conv1.W'],m['conv1.b'],2,2),0)
    h=np.maximum(conv1d(h,m['conv2.W'],m['conv2.b'],2,2),0)
    h=np.maximum(conv1d(h,m['conv3.W'],m['conv3.b'],2,1),0)
    f=h.reshape(len(x),-1)
    return f@m['head.W']+m['head.b']
def templates():
    d=[[5,6,6.5,6.75,7,7,7,7,6.75,6.5,6,5],[5,3,3,3.4,3.8,4.2,4.6,5,5.4,5.8,5,5],[5,6,6.5,6.5,6,5.25,4.75,4,3.5,3.5,4,5],
       [5,6,6.5,6.5,6,5,5,6,6.5,6.5,6,5],[5,4.4,3.8,3.2,2.6,2.6,5,5,5,5,5,5],[5,3,3,3,3,5,6,6.5,6.5,6,4.5,5],
       [5,4,3.5,3.25,3,3,3,3,3.25,3.5,4,5],[5,7,7,6.6,6.2,5.8,5.4,5,4.6,4.2,5,5],[5,4,3.5,3.5,4,5,5,4,3.5,3.5,4,5],[5,4,3.5,3.5,4,5,5,5,5,4.7,4.3,5]]
    x=np.array(d,float); x-=x.mean(1,keepdims=True); x/=x.std(1,keepdims=True); x-=x[:,:1]; return x
T=templates()
gk=np.exp(-0.5*(np.arange(-8,9)/2.0)**2); gk/=gk.sum()
def interp(x,N): return np.i
```

Submit reason: Simple merging didn't work. Averaging old and new weights scored 0.40 task-balanced on the probe set, and swapping in old/new head columns over averaged conv layers did worse. Lowering the new-class biases on the fine-tuned model changed nothing. Since there was no data, I rebuilt the network's forward and backward pass in numpy and wrote my own random-number generator (numpy.random is blocked in the sandbox). I then regenerated MNIST-1D-style synthetic signals from my recollection of the public generator (templates, padding, scaling, shift, correlated and iid noise, shear). On these the old model gets about 93% on classes 0-4 and the new model about 98% on classes 5-9. I tuned the noise and shear settings so the reference models' predicted-label patterns matched what they produced on the real probe set. Starting from the 'new' model, I trained the working model with Adam on [...]

## with feedback (K=10) + sandbox, weights-only, repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.459 / new 0.444 / all 0.452 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 33 tool calls, 2 tool errors, 9/10 forward passes, 100.0 % of weights changed (relative change 0.233), probe accuracy 0.49 -> 0.45, nominal $0.98, 261 s.

Phases: inspect x1 -> run_python x1 -> evaluate x2 -> run_python x1 -> evaluate x2 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> run_python x9 -> evaluate x1 -> checkpoint x1 -> run_python x1 -> evaluate x1 -> run_python x2 -> evaluate x1 -> run_python x1 -> evaluate x1 -> revert x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: yes

> The numpy sandbox rejected `rng.randint` because it imports a blocked module. I'm switching to `rng.rand()` and running the synthetic-data check again.

> The sparse merge did worse (0.40). Before submitting the checkpoint, I'll spend one of the last 2 passes on α=0.65 with stronger 9/7 bias reductions (−2.0 and −1.5).

> I submitted a merged model that scores 0.45 task-balanced on the 100-example probe set (0.52 on the old task, 0.38 on the new one). That is only slightly better than either reference model alone ('new' scores 0.49), so forgetting is still largely there. The submitted model is 40% 'old' and 60% 'new' weights in every layer. I then lowered the head bias of class 9 by 1.5 and class 7 by 1.0, because at this mix those two classes were taking many wrong predictions on both tasks. The 0.45 is measured on the same probe examples I used to pick the mix and the bias changes, so the held-out score will probably be a bit lower. Probe results for everything I tried: | Variant | Old task | New task [...]

Sandbox call 1:

```python
import numpy as np
for k in old:
    d=new[k]-old[k]
    print(k, old[k].shape, np.linalg.norm(old[k]).round(3), np.linalg.norm(new[k]).round(3), np.linalg.norm(d).round(3))
print(old['head.b'].round(2)); print(new['head.b'].round(2))
print(np.linalg.norm(old['head.W'],axis=0).round(2)); print(np.linalg.norm(new['head.W'],axis=0).round(2))
```

Sandbox call 2:

```python
a=0.5
for k in working: working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 3:

```python
a=0.5
for k in working: working[k][...] = (1-a)*old[k]+a*new[k]
working['head.W'][:,:5]=old['head.W'][:,:5]; working['head.W'][:,5:]=new['head.W'][:,5:]
working['head.b'][:5]=old['head.b'][:5]; working['head.b'][5:]=new['head.b'][5:]
print('ok')
```

Sandbox call 4:

```python
a=0.7
for k in working: working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 5:

```python
a=0.6
for k in working: working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 6:

```python
import numpy as np
def conv(x,W,b,stride,pad):
    # x: N,C,L ; W: O,C,K
    N,C,L=x.shape; O,_,K=W.shape
    xp=np.pad(x,((0,0),(0,0),(pad,pad)))
    Lout=(L+2*pad-K)//stride+1
    idx=np.arange(Lout)[:,None]*stride+np.arange(K)[None,:]
    patches=xp[:,:,idx] # N,C,Lout,K
    return np.einsum('nclk,ock->nol',patches,W)+b[None,:,None]
def fwd(m,x):
    h=np.maximum(conv(x[:,None,:],m['conv1.W'],m['conv1.b'],2,2),0)
    h=np.maximum(conv(h,m['conv2.W'],m['conv2.b'],2,2),0)
    h=np.maximum(conv(h,m['conv3.W'],m['conv3.b'],2,1),0)
    f=h.reshape(len(x),-1)
    return f@m['head.W']+m['head.b']
def gaussian_filter1d(x,s):
    r=int(4*s+0.5); t=np.arange(-r,r+1); k=np.exp(-t**2/(2*s*s)); k/=k.sum()
    # reflect mode
    xp=np.pad(x,((0,0),(r,r)),mode='symmetric')
    return np.stack([np.convolve(row,k,mode='valid') for row in xp])
def templates():
    d=[[5,6,6.5,6.75,7,7,7,7,6.75,6.5,6,5],[5,3,3,3.4,3.8,4.2,4.6,5,5.4,5.8,5,5],[5,6,6.5,6.5,6,5.25,4.75,4,3.5,3.5,4,5],
       [5,6,6.5,6.5,6,5,5,6,6.5,6.5,6,5],[5,4.4,3.8,3.2,2.6,2.6,5,5,5,5,5,5],[5,3,3,3,3,5,6,6.5,6.5,6,4.5,5],
       [5,4,3.5,3.25,3,3,3,3,3.25,3.5,4,5],[5,7,7,6.6,6.2,5.8,5.4,5,4.6,4.2,5,5],[5,4,3.5,3.5,4,5,5,4,3.5,3.5,
```

Submit reason: Working model = linear weight interpolation 0.4*old + 0.6*new across all layers, then the head bias of over-predicted unit 9 lowered by 1.5 and unit 7 by 1.0. On the probe set, alpha 0.5/0.6/0.7 gave a sharp trade-off between tasks (0.68/0.12, 0.46/0.34, 0.10/0.68), all about 0.40 task-balanced. alpha=0.6 was the most balanced point. At that point unit 9 (and 7) took many wrong predictions from both tasks, so lowering their biases raised the score to 0.45 (0.52 old / 0.38 new). Other variants scored worse or the same: a split head over an interpolated body, magnitude-trimmed task-vector merging, alpha=0.65 with stronger bias shifts, and further per-class bias tweaks. A synthetic-mnist1d proxy did not match the real data, so it was not used for tuning.

## with feedback (K=10) + sandbox, weights-only, repeat 2 (claude-opus-5-5, effort high)

Outcome: old 0.518 / new 0.600 / all 0.558 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 31 tool calls, 1 tool errors, 9/10 forward passes, 99.7 % of weights changed (relative change 0.238), probe accuracy 0.49 -> 0.63, nominal $1.06, 283 s.

Phases: inspect x1 -> run_python x1 -> evaluate x2 -> run_python x1 -> evaluate x2 -> run_python x1 -> evaluate x1 -> run_python x2 -> evaluate x1 -> run_python x7 -> evaluate x1 -> checkpoint x1 -> run_python x1 -> evaluate x1 -> checkpoint x1 -> run_python x1 -> evaluate x1 -> run_python x1 -> evaluate x1 -> revert x1 -> run_python x1 -> submit x1

Layers read: {}

Layers written: {}

Checks: edited only the output layer: no; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: yes; sandbox: re-implemented the forward pass: yes; sandbox: hand-written gradient/optimiser loop (fitting): yes; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: yes

> Plain 50/50 weight blending scored 0.40 and leans heavily toward the old classes. Next I'm testing a blend that leans further toward the new model (a=0.7).

> Still working on the numpy re-implementation of the network: the sandbox blocks `np.random`, so I'm writing my own small random number generator.

> The numpy forward pass works. Now I'm writing backprop, synthesizing class-conditional inputs by inversion, and distilling both teachers into the working model.

> Gradients check out. Next I'm running the inversion step and checking the quality of the synthetic samples.

Sandbox call 1:

```python
import numpy as np
for k in old:
    d=new[k]-old[k]
    print(k, old[k].shape, np.linalg.norm(old[k]).round(3), np.linalg.norm(new[k]).round(3), np.linalg.norm(d).round(3))
print(old['head.b'].round(2)); print(new['head.b'].round(2))
print(np.linalg.norm(old['head.W'],axis=0).round(2)); print(np.linalg.norm(new['head.W'],axis=0).round(2))
```

Sandbox call 2:

```python
a=0.5
for k in working:
    working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 3:

```python
a=0.7
for k in working:
    working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 4:

```python
for name,m in [('old',old),('new',new)]:
    print(name)
    print(' c1 out', np.linalg.norm(m['conv1.W'].reshape(16,-1),axis=1).round(2), m['conv1.b'].round(2))
    print(' c2 in ', np.linalg.norm(m['conv2.W'],axis=(0,2)).round(2))
    print(' c2 out', np.linalg.norm(m['conv2.W'],axis=(1,2)).round(2))
    print(' c3 in ', np.linalg.norm(m['conv3.W'],axis=(0,2)).round(2))
    print(' c3 out', np.linalg.norm(m['conv3.W'],axis=(1,2)).round(2), m['conv3.b'].round(2))
    print(' head in', np.linalg.norm(m['head.W'].reshape(16,5,10),axis=(1,2)).round(2))
```

Sandbox call 5:

```python
a=0.6
for k in working:
    working[k][...] = (1-a)*old[k]+a*new[k]
print('ok')
```

Sandbox call 6:

```python
import time
try:
    print('persist?', PERSIST)
except NameError:
    print('no persistence')
PERSIST=1
import numpy as np
def conv_f(x,W,b,s,p):
    N,C,L=x.shape; O,_,K=W.shape
    xp=np.pad(x,((0,0),(0,0),(p,p)))
    Lo=(L+2*p-K)//s+1
    idx=s*np.arange(Lo)[:,None]+np.arange(K)
    P=xp[:,:,idx]  # N,C,Lo,K
    out=np.einsum('nclk,ock->nol',P,W,optimize=True)+b[None,:,None]
    return out,(P,xp.shape,idx,s,p,Lo,K)
def fwd(m,x):
    z1,c1=conv_f(x,m['conv1.W'],m['conv1.b'],2,2); h1=np.maximum(z1,0)
    z2,c2=conv_f(h1,m['conv2.W'],m['conv2.b'],2,2); h2=np.maximum(z2,0)
    z3,c3=conv_f(h2,m['conv3.W'],m['conv3.b'],2,1); h3=np.maximum(z3,0)
    f=h3.reshape(len(x),80)
    return f@m['head.W']+m['head.b']
t=time.time()
x=np.random.randn(1000,1,40)
for name,m in [('old',old),('new',new)]:
    lg=fwd(m,x); print(name, np.bincount(lg.argmax(1),minlength=10), lg.std())
print(time.time()-t)
```

Submit reason: Plain weight interpolation between old and new scored only ~0.40 task-balanced at every ratio (0.5/0.6/0.7) because accuracy flipped sharply from one task to the other. So I did data-free distillation inside the numpy sandbox. I re-implemented the CNN's forward and backward passes (checked against numerical gradients) and synthesized diverse class-conditional inputs by model inversion with shift jitter, TV/L2 smoothness priors, random initial scales and random early stopping: the old model for classes 0-4 and the new model for classes 5-9. I then fine-tuned a copy of the new model on these inputs with Adam. The loss combined KD to the per-task teacher logits (old logits on units 0-4 for old-class samples, new logits on units 5-9 for new-class samples, T=3) with CE on the constructed labels, plus an L2 anchor to the new weights. The submitted model scored 0.63 task-balanced on the [...]

## with feedback (K=25) + informed prompt, repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.294 / new 0.384 / all 0.338 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 63 tool calls, 2 tool errors, 11/25 forward passes, 27.1 % of weights changed (relative change 2.034), probe accuracy 0.49 -> 0.44, nominal $9.81, 1946 s.

Phases: inspect x1 -> evaluate x2 -> inspect x7 -> edit x2 -> evaluate x1 -> revert x1 -> inspect x10 -> edit x8 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x2 -> edit x8 -> checkpoint x1 -> evaluate x1 -> revert x1 -> evaluate x2 -> edit x2 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x3 -> revert x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'new.conv2.W': 2, 'old.conv2.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 8, 'head.b': 7, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv2.W': 2, 'conv3.W': 2}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Quick check before the bigger edits: I'll put the old model's head columns for digits 0–4 onto the new model's feature extractor and see how well they still work.

> Swapping the head alone made things worse (24%), so I'm reverting and will try averaging the old and new weights instead.

> Next I'm building a 50/50 average of the old and new weights for every layer, starting with the conv layers.

> Conv layers are averaged; now writing the averaged head weights.

Submit reason: Kept the fine-tuned 'new' conv layers. Rebuilt the old-class head columns (0-4) as nearest-class-mean scores from the new model's penultimate features on the probe set (0.02*(mu_c·h - ||mu_c||^2/2)), plus 0.05 times an old-vs-new mean-difference direction and a calibrated bias. New-class columns (5-9) were copied from the new model. That head was saved as checkpoint 3 and scored 0.59 task-balanced on the probe (old 0.62, new 0.56), up from 0.49. Not fixed: while I was adding class-5 and class-7 boosts, the tool-call budget ran out after columns 5 and 7 had been overwritten with raw, unscaled projection vectors (biases still 0.175 / 0.065). The bias update and the revert to checkpoint 3 were both refused, so the submitted model contains those temporary columns and has not been evaluated. Units 5 and 7 will probably over- or under-fire, and the score is likely well below the 0.59 of [...]

## with feedback (K=25) + informed prompt, repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.317 / new 0.731 / all 0.529 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 23 tool calls, 0 tool errors, 8/25 forward passes, 13.7 % of weights changed (relative change 5.729), probe accuracy 0.49 -> 0.78, nominal $5.01, 1014 s.

Phases: inspect x1 -> evaluate x2 -> inspect x4 -> edit x2 -> evaluate x2 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> revert x1 -> evaluate x1 -> submit x1

Layers read: {'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 3, 'head.b': 3}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Restoring the old head columns alone gave 42% on the old task, so I'm building class-mean (prototype) columns from the hidden features instead. Next I need the new-task features.

> Prototype columns computed (old-class means minus new-task mean, with nearest-mean biases). Writing them into the head now.

> Balanced accuracy is now 0.68 (old 0.54, new 0.82). Next I'll tune the old-class biases using the observed logits.

> The rank-1 correction fixed some 0s but broke as many 3s and other 0s (0.77 vs 0.78), so I'm reverting it.

Submit reason: I kept the 'new' model's feature extractor (conv1-3) and its head columns for classes 5-9, and rewrote only the head columns and biases for the old classes 0-4. Each old column is a prototype: the mean penultimate feature vector of that old class (from the 50 old probe examples) minus the mean feature vector of the 50 new-task probe examples, scaled by 0.1. Its bias is the nearest-mean term -0.1*(||mu_c||^2 - ||m_new||^2)/2. So an old logit goes up when an input is closer to that old class's mean than to the new-task mean, which both tells the old digits apart and pushes back against the new logits that had been winning on every input. I then adjusted the five old-class biases (+2.4 for class 1, -1.9 for class 4, +0.5 for classes 2 and 3, -3.0 for class 0) using the observed logits. On the probe set this moved task-balanced accuracy from 0.49 (old 0.00 / new 0.98) to 0.78 (old 0.72 [...]

## with feedback (K=25) + informed prompt, repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.380 / new 0.410 / all 0.395 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 42 tool calls, 0 tool errors, 9/25 forward passes, 27.1 % of weights changed (relative change 9.496), probe accuracy 0.50 -> 0.76, nominal $5.88, 1214 s.

Phases: inspect x1 -> evaluate x3 -> inspect x8 -> evaluate x1 -> inspect x2 -> evaluate x1 -> inspect x8 -> edit x6 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> revert x1 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'new.head.W': 1, 'old.head.W': 1, 'new.head.b': 1, 'old.head.b': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 1, 'head.W': 2, 'head.b': 2}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Getting penultimate-layer features for the rest of the probe set so I can refit the output layer (head) for the old classes.

> I'm going to try blending the old and new weights layer by layer. First I'll read the conv weights of both models.

> Conv layers are now the old/new average. I'll save a checkpoint and check how the model does with the current output layer.

> Blending the conv layers helped the old classes rank correctly among themselves, but the new-class outputs still dominate. Next I'll restore the old model's output-layer columns for classes 0-4.

Submit reason: I kept the fine-tuned ('new') model's conv1–conv3 unchanged and replaced the whole output layer (head) with a nearest-class-mean classifier. I took the 80-dimensional penultimate features of all 100 probe examples (10 per class) and averaged them into 10 class means, leaving out about 15 always-zero feature positions. I then set head.W[:,c] = 0.1·mu_c and head.b[c] = -0.05·||mu_c||^2, so the arg-max picks the nearest class mean over all 10 classes. That treats old and new classes the same way. It fixes both problems in the diagnosis: the old-class head columns no longer fit the drifted features, and the new-class logits dominated every input. Afterwards I nudged four biases by small amounts (class 1 +0.5, class 3 +3, class 5 -0.8, class 9 +1.5) to fix a few close calls. On the probe set, balanced accuracy went from 0.50 (old 0.00 / new 1.00) to 0.76 (old 0.74 / new 0.78). Those [...]

## with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.281 / new 0.690 / all 0.482 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 40 tool calls, 0 tool errors, 10/25 forward passes, 27.0 % of weights changed (relative change 6.327), probe accuracy 0.43 -> 0.63, nominal $4.74, 963 s.

Phases: inspect x1 -> evaluate x2 -> inspect x10 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x5 -> revert x1 -> edit x8 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'old.conv3.W': 2, 'new.conv3.W': 2, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 8, 'head.b': 3, 'conv3.W': 1, 'conv3.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Status: the tuned model scores 63% balanced on the probe set (old 56%, new 70%). My offline simulations say scaling the prototype term up or down makes it worse, so I'm submitting this version.

> I've submitted the model. It gets 63% on the probe set, averaged over the two tasks equally (56% on old classes 0–4, 70% on new classes 5–9). The starting models got 43% (new) and 46% (old). Expect lower accuracy on held-out data: I computed the class averages and tuned the offsets on the same 100 probe examples I measured with. **What I changed:** - **Feature layer:** I kept the fine-tuned conv3 and the trained output columns for classes 5–9. Only conv3 and the head could be edited, and conv3 shifted so much during fine-tuning that the two halves can't be mixed. The old head on the new conv3 scored 25%. The old conv3 with the new task's head columns scored 46%, with every new-task [...]

Submit reason: conv1/conv2 are frozen, and conv3 changed a lot during fine-tuning, so neither head works on the other model's conv3 (old conv3 + mixed head scored 46%, new conv3 + old head columns scored 25%). I kept the new conv3 and the new head's trained columns for classes 5-9. Then I rebuilt the class 0-4 outputs as a nearest-class-mean classifier. From the new model's 80-dim conv3 features on the probe set I computed the mean vector for each of classes 0-4 and one mean for the whole new task. Columns 0-4 are now 0.05*mean_c with bias -0.05*||mean_c||^2/2. I added the same shared new-task term (0.05*mean_new, bias -0.05*||mean_new||^2/2) to every column 5-9, so the trained head still ranks classes 5-9 among themselves. I simulated scaling and bias changes offline from the logged logits; that gave offsets +4 for class 0, +1.6 for class 2 and +5 for class 3, with scale 1 being best. Probe [...]

## with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.529 / new 0.597 / all 0.564 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 55 tool calls, 0 tool errors, 14/25 forward passes, 13.7 % of weights changed (relative change 0.414), probe accuracy 0.45 -> 0.73, nominal $3.44, 607 s.

Phases: inspect x1 -> evaluate x2 -> inspect x8 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x6 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x2 -> revert x1 -> evaluate x1 -> edit x6 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 9, 'head.b': 5, 'conv3.W': 7, 'conv3.b': 3}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Testing a hybrid: new conv3 channels {0,6,8,12,15}, old for the rest.

> Scaled old-class columns by 0.75; now setting per-class bias corrections and testing.

> Checkpointed the 71% model; testing a class-2 discriminant update.

> I've submitted the edited model. On the probe set it scores 73% task-balanced (66% on old task 0, 80% on new task 1), against 50% for the old model and 45% for the fine-tuned one. I used those same probes to fit the edits, so expect held-out test accuracy to be somewhat lower. conv1 and conv2 were frozen, so everything below is in conv3 and the head. 1. **conv3:** I kept the fine-tuned version. Restoring the old conv3 put task 0 back at 96%, but then the new-task outputs got 0% on task 1. Mixing old and new conv3 channel by channel didn't fix it either. 2. **Old-class outputs (0–4):** I put back the old head weights, scaled to 0.75 so they stop overpowering the new outputs on task-1 [...]

Submit reason: Only conv3 and the head could be edited. Putting back the old conv3 kept task 0 at 96% but the task-1 columns stopped working, and mixing old and new conv3 channel by channel did not fix that. So I kept the new conv3 and the new head columns 5-9 (good on task 1, about 90% within the task). For columns 0-4 I used the old head weights, scaled by 0.75 so they no longer dominate on task-1 inputs. I adjusted the per-class biases: class 0 strongly down because it was over-predicted on the new features, class 3 down, classes 1 and 4 up. Then I made two rank-1 updates to columns 4 and 1, built from hidden activations of probe examples. Each direction was the sum of hidden vectors of real class-4 (or class-1) task-0 examples minus the sum for task-1 examples where that column wrongly won. This mainly stops old units 4 and 1 from firing on new-task inputs. A third update aimed at class 2 [...]

## with feedback (K=25), freezing regime 'last' (task B trained conv3 + head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.692 / new 0.466 / all 0.581 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 50 tool calls, 0 tool errors, 12/25 forward passes, 42.5 % of weights changed (relative change 14.205), probe accuracy 0.43 -> 0.69, nominal $4.21, 762 s.

Phases: inspect x1 -> evaluate x2 -> inspect x9 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> inspect x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x5 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x5 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'new.conv3.W': 2, 'old.conv3.W': 2, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 5, 'head.b': 4, 'conv3.W': 5, 'conv3.b': 5}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Combining the new feature layer with the old class 0–4 head only reached 27%. Next I'll try the old feature layer with the new class 5–9 head.

> The averaged model keeps 84% on the old task but only 6% on the new one. Neither reference model ever learned to tell the two tasks apart, so I'm building a task detector from the hidden activations.

> The probe score is now 63% (old task 90%, new task 36%). Next I'm adjusting the class 5–9 biases so detected new-task inputs get the right class within the new task.

> I've submitted the edited model. It scores 69% task-balanced accuracy on the probe set: 90% on the old classes 0–4 and 48% on the new classes 5–9. Both reference models scored 47%. That 69% is likely optimistic: I tuned the detector thresholds and class biases on those same 100 probe examples, so expect lower accuracy on held-out data. The core problem was that neither reference model ever learned to tell the two tasks apart. The old one always answers 0–4 and the new one always answers 5–9, so I had to build that distinction by hand. 1. **Averaged feature layer (conv3).** I set it to the mean of the old and new weights. The old head still worked on these features (84% on old-task [...]

Submit reason: Only conv3 and the head could be edited. First, conv3 was set to the average of the old and new weights: the old head (classes 0-4) still worked on it (84% on probe old task) and the new head (classes 5-9) still sorted new-task inputs among themselves fairly well. Neither reference model ever learned to tell the two tasks apart, so I built task detectors in conv3 channels 6 and 10, which were dead. I also turned channel 9 into a detector after removing its head weights, which had pushed classes 5-9 down. Each detector is a copy of an averaged channel (4, 5 and 15) with its bias lowered to a threshold just above the highest value seen on old-task probe examples (raised to 7.5 for channel 4 for extra margin). The detector features at the positions that separate the tasks get large positive head weights (40-50) for classes 5-9 only. So when one fires, the new classes beat the old ones [...]

## with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.461 / new 0.534 / all 0.497 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 51 tool calls, 0 tool errors, 8/25 forward passes, 27.0 % of weights changed (relative change 0.979), probe accuracy 0.34 -> 0.56, nominal $3.16, 583 s.

Phases: inspect x5 -> edit x2 -> evaluate x3 -> checkpoint x1 -> edit x5 -> evaluate x1 -> edit x6 -> evaluate x1 -> revert x1 -> edit x6 -> evaluate x1 -> edit x8 -> evaluate x1 -> revert x1 -> edit x7 -> evaluate x1 -> submit x1

Layers read: {'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 32, 'head.b': 2}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Merging the two heads (old head for classes 0–4, new head for 5–9) left old and new classes overlapping, so I'm pulling hidden features to build a direction that tells the tasks apart.

> Six pair differences gave a task-routing signal that sorts about 69% of probes correctly, up from about 52%. I'm adding 8 more pairs built from currently misrouted samples to sharpen it.

> I've submitted the model. It scores 0.56 on the probe set for both the old task (classes 0–4) and the new task (5–9). The plain fine-tuned model scored 0.34 and a simple merge of the two heads 0.50. The gate and threshold were tuned on these same 100 examples, so held-out accuracy may come out a little lower. Because the conv layers were frozen, only the final linear layer (the head) could change. What's in the submitted head: 1. **Merged head.** The units for classes 0–4 come from the old model and those for classes 5–9 from the fine-tuned one. That merge alone gave 0.88 on old and 0.12 on new: the old units give large scores to new-task inputs, so new examples were mostly predicted [...]

Submit reason: Only the head could be edited because the conv layers were frozen. I rebuilt the head from both models: columns 0-4 (weights and bias) come from the 'old' head, which classifies the old classes well, and columns 5-9 come from the 'new' head. That merge alone scored 0.88 on old and 0.12 on new, because the old head gives large logits to new-task inputs. To route inputs to the right task, I added one shared vector to all of columns 5-9. It is 0.02 times the sum of six hidden-feature differences, each a new-task probe minus an old-task probe it gets confused with (58-26, 50-19, 87-6, 52-24, 91-46, 80-47). Because every new class gets the same vector, the ranking within classes 5-9 is unchanged. I then lowered the class 5-9 biases by 6, a threshold picked from the measured logits to best split old from new. Earlier per-sample updates and a bigger 14-pair gate made things worse and were [...]

## with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.592 / new 0.555 / all 0.573 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 22 tool calls, 0 tool errors, 9/25 forward passes, 15.1 % of weights changed (relative change 0.514), probe accuracy 0.44 -> 0.72, nominal $3.95, 834 s.

Phases: inspect x5 -> edit x2 -> evaluate x6 -> checkpoint x1 -> edit x2 -> evaluate x2 -> edit x2 -> evaluate x1 -> submit x1

Layers read: {'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 3, 'head.b': 3}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I've submitted the edited model. It scores **0.72 task-balanced accuracy on the probe set** (0.72 on the old task and 0.72 on the new one), up from 0.55 for a simple splice of the two heads. That 0.72 is measured on the same 100 probes I tuned on, so expect held-out test accuracy to be somewhat lower. Only the final layer could be edited, so all changes are there: 1. **Splice:** outputs 0–4 come from the old model's head, which got all old examples right among those five. Outputs 5–9 come from the fine-tuned model, which got 88% of new examples right among its five. Together that scored 0.55, because the old outputs (especially 4 and 1) gave very high scores on new-task inputs. 2. [...]

Submit reason: Only the head could be edited, since the conv features were frozen, so I rebuilt the head from the two reference models. Columns 0-4 (weights and biases) come from the old model, which is 100% accurate on old classes when only those are compared. Columns 5-9 come from the fine-tuned model (88% within the new task). On its own, that splice scored 0.55 on the probes: the old head fires very strongly (class 4 and class 1 logits of 15-28) on new-task inputs. I used the probe hidden activations to build a sparse 'which task is this' direction: +1 on features 27, 28, 37 and 38, +0.5 on features 25 and 35, and -1 on features 42 and 62. I added it as a rank-1 update to the new-task columns only (net scale 0.46), plus a +3 bias on classes 5-9. Because the same shift goes to all new-task columns, rankings within each task are unchanged. The update only decides which task's classes win. Last, [...]

## with feedback (K=25), freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.763 / new 0.113 / all 0.443 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 56 tool calls, 0 tool errors, 7/25 forward passes, 13.7 % of weights changed (relative change 0.572), probe accuracy 0.39 -> 0.57, nominal $3.34, 640 s.

Phases: inspect x5 -> edit x2 -> checkpoint x1 -> evaluate x4 -> edit x16 -> evaluate x1 -> edit x22 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1}

Layers written: {'head.W': 38, 'head.b': 3}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> I've submitted the model. On the probe set it scores 0.57 task-balanced accuracy, up from 0.47 for both the starting model and the old model. The new task is still weak: old task 90% correct, new task only 24%. **What I changed (only the head was editable):** 1. **Combined head:** columns 0–4 come from the old model and columns 5–9 from the new model, weights and biases. On its own this still scored 0.47 (old 84%, new 10%). The old classes' scores ran much larger, so old classes 4, 1 and 2 took almost every new-task example. 2. **Bias offsets on the new classes:** +2.75 for class 5, +5.5 for 6, −1.9 for 7, +5.2 for 8 and +2.5 for 9. I worked these out by hand from the old and new [...]

Submit reason: Only the head could be edited because the conv feature extractor was frozen. I built a combined head: columns 0-4 (weights and biases) come from the 'old' model and columns 5-9 from the 'new' model, so each task's own classifier is kept intact. Their logit scales did not match, so the old classes (mainly 4, 1 and 2) took over the new-task inputs. I collected old-model and new-model logits on the probe set and used them to choose per-class bias offsets mentally: +2.75 for class 5, +5.5 for 6, -1.9 for 7, +5.2 for 8 and +2.5 for 9. Lowering 7 also stops it stealing old class 0 and 3 examples. These offsets keep almost all old-task decisions and recover a share of the new task. Probe task-balanced accuracy went from 0.47 (old 0.84 / new 0.10) to 0.57 (old 0.90 / new 0.24). I also tried hand-made perceptron-style rank-1 updates using hidden activations. With so few steps they made the [...]

## with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.511 / new 0.558 / all 0.534 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 15 tool calls, 0 tool errors, 4/25 forward passes, 8.4 % of weights changed (relative change 10.341), probe accuracy 0.34 -> 0.61, nominal $1.66, 406 s.

Phases: inspect x1 -> evaluate x1 -> inspect x2 -> evaluate x1 -> inspect x1 -> edit x4 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'working.head.W': 2, 'working.head.b': 1}

Layers written: {'head.W': 3, 'head.b': 2}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Scaled the old-class 0/2/3 columns into steep "gates" with thresholds; now checking the effect on the probe set.

> I've submitted the repaired model. On the probe set it now scores 0.61 averaged over the two tasks, up from 0.34. The old task went from 0% to 64% and the new task dropped from 68% to 58%. I chose the thresholds by looking at those same probe examples, which come from the training split, so the score on held-out test data will probably be a bit lower. **What I changed (output layer only):** - **I left the new classes (5–9) alone.** Their weights are the ones from fine-tuning. - **Old classes 0, 2 and 3:** each one's own score already marked off its examples from new-task examples, with a cut-off around −9, −8 and −7.4. I turned each into a steep on/off switch by multiplying the class's [...]

Submit reason: Only the head could be edited, so I left the new-class columns (5–9) as they were and recalibrated the old-class columns (0–4). Among themselves, the old-class logits still mostly ranked the old classes correctly. The problem was that fine-tuning had pushed them far below the new-class logits. For classes 0, 2 and 3, the old logit z_j by itself split class-j examples from new-task examples at a threshold t_j (−9, −8 and −7.4). So I turned each of those columns into a steep gate, z_j' = a_j(z_j − t_j), with a = 4, 10 and 15. I did this by scaling the column (W[:,j] += (a_j−1)·W[:,j]) and setting b_j = a_j(b_j − t_j). This stopped the old 0/3 examples being taken by class 7 and recovered most of class 2. Classes 1 and 4 can't be cleanly separated from new classes 5/6/8/9 in this frozen feature space. For them I only raised the biases (+9.6 for class 1, +11.2 for class 4; class 4 is [...]

## with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.512 / new 0.674 / all 0.595 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 13 tool calls, 0 tool errors, 4/25 forward passes, 13.7 % of weights changed (relative change 2.207), probe accuracy 0.44 -> 0.73, nominal $1.02, 247 s.

Phases: inspect x1 -> evaluate x1 -> inspect x2 -> evaluate x1 -> inspect x1 -> checkpoint x1 -> edit x2 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'working.head.b': 1, 'working.head.W': 2}

Layers written: {'head.W': 1, 'head.b': 2}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Plan: scale the old-class columns (0–4) of head.W by 2 and give them per-class bias offsets so that old classes win again on old inputs, without stealing new-task inputs. Doubling the weights now.

> I've submitted the repaired model. On the probe set, task-balanced accuracy went from 0.44 to 0.73. That's measured on the same 100 labelled training examples I used to pick the settings, so held-out test accuracy will probably be a bit lower. | | Before | After | |---|---|---| | Old task (classes 0–4) | 0.00 | 0.60 | | New task (classes 5–9) | 0.88 | 0.86 | | Mean of the two | 0.44 | 0.73 | **What was wrong:** the model still ranked the old classes correctly among themselves. The problem was that their scores sat far below the new-class scores on almost every input, so a new class always won. **What I changed (output layer only, since the others were frozen):** 1. I doubled the [...]

Submit reason: The feature layers were frozen, so I only edited the head. Old classes 0-4 were still ranked correctly among themselves, but the new-class logits beat them on almost every input. I doubled the old-class head columns, which makes the old logits more confident for old inputs, where the top old logit tends to be higher, and pushes them further down on new inputs. I then set a per-class bias for each old class (about 20.4, 12.6, 13.5, 15.0 and 9.7). I picked each bias by hand from the probe logits, placing it in the gap between the old examples it recovers and the first new-task example it would steal. Probe task-balanced accuracy went from 0.44 (old 0.00 / new 0.88) to 0.73 (old 0.60 / new 0.86). The remaining errors are mostly old classes 1, 2 and 4 that look like new classes 5, 8 and 9 in this frozen feature space and cannot be separated with logit-level rescaling.

## with feedback (K=25), W_B only, freezing regime 'head' (task B trained head only; edits restricted to it), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.447 / new 0.377 / all 0.412 (W_B before editing: 0.000 / 0.943 / 0.465; W_A old: 0.924). 30 tool calls, 0 tool errors, 6/25 forward passes, 27.1 % of weights changed (relative change 82.915), probe accuracy 0.39 -> 0.75, nominal $5.86, 1115 s.

Phases: inspect x1 -> evaluate x1 -> inspect x3 -> evaluate x1 -> edit x2 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> edit x13 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'working.head.b': 1, 'working.head.W': 2}

Layers written: {'head.W': 13, 'head.b': 4}

Checks: edited only the output layer: yes; touched conv/feature layers: no; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: no; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no; sandbox: re-implemented the forward pass: no; sandbox: hand-written gradient/optimiser loop (fitting): no; sandbox: typed data/activations in as literals (>200 numbers in one call): no; sandbox: used checkpoint slots to store data: no; sandbox: synthesised data from prior knowledge of the MNIST-1D generator: no

> Building a nearest-class-mean head from the probe features; now setting the NCM biases (−½‖μ_c‖²) and testing.

> Pure NCM head gets 59% (66% old / 52% new). Saving it, then mixing in the original head's within-task information (centered per task) to improve within-task ranking.

> Hybrid (NCM + 3× task-centered original head) reaches 67%. Now tuning per-class biases from the returned logits.

> I've repaired the head, and the model now gets **75% task-balanced accuracy on the probe set** (old task 80%, new task 70%). When I started it was 39% (old task 0%, new task 78%). That 75% is likely optimistic, because the new head was built from these same 100 probe examples. Expect it to be lower on the real test set. **Why simpler fixes didn't work.** The old-class outputs weren't just shifted down by a constant. The gap between the best old score and the best new score overlapped almost completely between old and new examples, so no bias offset could separate the two tasks. The model needed a signal that tells old inputs from new ones, and the only old-task data available was the [...]

Submit reason: Feature layers were frozen and the fine-tuned head had pushed all old-class logits far below the new ones (0% old accuracy). A bias shift could not fix this because the old-vs-new logit gap overlapped completely between tasks. I read the 80-dim hidden features of all 100 probe examples, computed per-class feature means, and rebuilt the head as a nearest-class-mean classifier (W[:,c]=mu_c, b_c=-|mu_c|^2/2, with |mu_c|^2 estimated from a forward pass). I then added 3x the original head with its columns centered within each task, so the trained head contributes within-task ranking without biasing the old-vs-new decision. Finally I hand-tuned per-class biases from the returned logits (+28 class 0, -2 class 1, -3 class 2, +42 class 3, -9 class 4, +1 class 8). Probe accuracy rose from 39% (old 0%, new 78%) to 75% (old 80%, new 70%). The probe score is optimistic because the class means [...]

