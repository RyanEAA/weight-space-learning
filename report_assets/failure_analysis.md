# LLM failure analysis (auto-extracted from transcripts)

Ground truth for this setting (5 seeds): W_B scores 0.00 on digits 0-4; even with the old-class head restored or an oracle head calibration the old digits stay below 0.03, because fine-tuning rewrote the conv features. Plain averaging reaches 0.40, naive W_B 0.47, CMA-ES (K=25) 0.43, ER 0.58, HNET+ENT 0.66, joint 0.88.

## Summary

| condition            |   repeat |   acc_old |   acc_new |   acc_all |   wb_all |   tool_calls |   fwd |   frac_changed |   rel_change |   nominal_usd |   wall_s | check:edited only the output layer   | check:touched conv/feature layers   | check:ended with revert to W_B (no change submitted)   | check:used all forward passes   | check:probe acc after > test acc after (over-fit to probe)   | check:improved over W_B on all digits   | check:compared W_A/W_B conv weights   | check:re-aligned the old-class head (cols 0-4)   | check:used the sandbox   |
|:---------------------|---------:|----------:|----------:|----------:|---------:|-------------:|------:|---------------:|-------------:|--------------:|---------:|:-------------------------------------|:------------------------------------|:-------------------------------------------------------|:--------------------------------|:-------------------------------------------------------------|:----------------------------------------|:--------------------------------------|:-------------------------------------------------|:-------------------------|
| one-shot (K=0)       |        0 |     0.49  |     0.199 |     0.348 |    0.468 |           33 |     0 |          0.866 |        0.242 |         2.002 |   402.93 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| one-shot (K=0)       |        0 |     0.704 |     0.097 |     0.392 |    0.483 |           48 |     0 |          0.839 |        0.236 |         2.336 |   472.63 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| one-shot (K=0)       |        0 |     0.745 |     0.091 |     0.422 |    0.465 |           55 |     0 |          0.908 |        0.218 |         2.044 |   471.48 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.284 |     0.386 |     0.334 |    0.468 |           55 |     9 |          1     |        1.952 |         8.521 |  1734.8  | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.911 |     0.192 |     0.542 |    0.483 |           50 |     8 |          1     |        3.851 |         4.567 |   931.42 | False                                | True                                | False                                                  | False                           | False                                                        | True                                    | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.352 |     0.431 |     0.391 |    0.465 |           52 |     8 |          0.271 |       95.068 |         7.248 |  1542.83 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        0 |     0.462 |     0.434 |     0.448 |    0.468 |           43 |     9 |          1     |        0.726 |         4.162 |   804.53 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        0 |     0.5   |     0.334 |     0.415 |    0.483 |           49 |    11 |          1     |       77.232 |         7.434 |  1489.15 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        0 |     0.434 |     0.569 |     0.501 |    0.465 |           62 |    12 |          1     |        1.688 |         5.594 |  1124.64 | False                                | True                                | False                                                  | False                           | False                                                        | True                                    | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.34  |     0.509 |     0.422 |    0.374 |           45 |     8 |          0.017 |        2.156 |         4.538 |  1114.15 | False                                | True                                | False                                                  | False                           | True                                                         | True                                    | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.322 |     0.367 |     0.345 |    0.377 |           43 |     7 |          1     |       44.359 |         5.974 |  1156.13 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.554 |     0.16  |     0.36  |    0.369 |           63 |     8 |          1     |        9.459 |         7.667 |  1638.46 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.490 / new 0.199 / all 0.347 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 33 tool calls, 0 tool errors, 0/0 forward passes, 86.6 % of weights changed (relative change 0.242), probe accuracy 0.49 -> 0.33, nominal $2.00, 403 s.

Phases: inspect x15 -> checkpoint x1 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> inspect x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv2.W': 3, 'new.conv2.W': 3, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'working.conv2.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 2, 'head.W': 1, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> I'm averaging the old and new models' feature layers so both tasks keep useful features. Next I'll give each task its own head columns. First I'll save a checkpoint and write the small layers.

> Feature layers are now averaged. Next I'm setting the head so classes 0–4 use the old model's weights and classes 5–9 keep the new model's weights.

> I've submitted the merged model, but it is untested: no forward passes were allowed, so I have no accuracy estimate for either task. **What I changed:** - **Feature layers (conv1, conv2, conv3):** every weight and bias is now the average of the old and new models. The new model was fine-tuned from the old one, so the averaged features should still work for both tasks. Using the new model's features alone would drift away from what classes 0–4 need. - **Output layer:** classes 0–4 use the old model's weights and biases, and classes 5–9 keep the new model's. Fine-tuning had pushed every class 0–4 weight down by about 0.07, which made the old classes lose the final pick (the highest- [...]

Submit reason: With no forward passes available, I merged the two reference models in weight space. Every conv layer (conv1/2/3 weights and biases) was set to the element-wise average 0.5*old + 0.5*new. Fine-tuning started from the old model, so the two should be linearly connected and the average should keep features useful for both tasks, where the new model alone had drifted away from old-task features. For the head I split the output units by task: units 0-4 (task 0) get the old model's weights and biases, and units 5-9 (task 1) keep the new model's. Fine-tuning had pushed all old-class head weights down by about 0.07, a uniform shift that suppressed the old classes, and using the old columns removes it. The old columns 0-4 and the new columns 5-9 have similar average weight and bias levels, so neither task should dominate the argmax. Spot checks confirm the written conv weights sit between [...]

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.704 / new 0.097 / all 0.393 (W_B before editing: 0.000 / 0.942 / 0.483; W_A old: 0.961). 48 tool calls, 0 tool errors, 0/0 forward passes, 83.9 % of weights changed (relative change 0.236), probe accuracy 0.49 -> 0.35, nominal $2.34, 473 s.

Phases: inspect x19 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> checkpoint x1 -> edit x2 -> inspect x2 -> submit x1

Layers read: {'old.conv1.W': 2, 'new.conv1.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv3.W': 3, 'new.conv3.W': 3, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'working.conv2.W': 1, 'working.conv3.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 2, 'conv3.b': 1, 'conv3.W': 2, 'conv2.W': 4, 'head.W': 1, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Merging the old and new models by averaging their weights. conv1 and all the biases are done; now working through conv2.W a few rows at a time.

> conv1, conv2 and the biases are now averaged; conv3 rows 0–5 are done. Writing rows 7–9, then the rest of conv3 and the head.

> I've submitted the merged model, but I couldn't check its accuracy: there were no forward passes, so I don't know how well it does on either task. **What I did:** I set every parameter of the working model to the average of the 'old' and 'new' models (a 50/50 mix). That covers all three conv layers and the head, weights and biases. **Why:** 'new' was fine-tuned starting from 'old', so a model halfway between them usually keeps much of each one's skill. Without forward passes I couldn't fit or tune a head, so averaging seemed the safest choice. Taking either model alone scores close to zero on one task. **Things I noticed in the weights:** - Fine-tuning changed conv2, conv3 and the [...]

Submit reason: With no forward passes available, I merged the two reference models by averaging their weights (alpha = 0.5) in every layer: conv1 W/b, conv2 W/b, conv3 W/b, head W/b. Averaged values were rounded to about 3 decimals (inputs were read at 2-decimal precision for conv2, conv3 and head.W). 'new' was fine-tuned from 'old', so the two should sit in a connected basin, and their average should keep a good part of the old-class (0-4) features and head. Halfway, it should also keep the features and head columns the new task (5-9) needs. Head biases are the plain average too; their means for old and new classes come out about even (-0.01 vs +0.02). Units with no gradient were left as they were: conv2 channel 14, conv3 channels 6 and 10, and the matching head rows. The strong 'old-class detector' channel (conv3 ch9, head rows 45-49), which pushes logits 5-9 down, is almost the same in both [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.284 / new 0.386 / all 0.334 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 55 tool calls, 0 tool errors, 9/10 forward passes, 100.0 % of weights changed (relative change 1.952), probe accuracy 0.49 -> 0.62, nominal $8.52, 1735 s.

Phases: inspect x1 -> evaluate x2 -> inspect x6 -> edit x2 -> evaluate x1 -> inspect x6 -> edit x4 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> checkpoint x1 -> edit x1 -> evaluate x1 -> edit x9 -> evaluate x1 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> submit x1

Layers read: {'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.W': 2, 'new.conv2.W': 2}

Layers written: {'head.W': 4, 'head.b': 5, 'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv3.W': 2, 'conv2.W': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Averaging the old and new weights layer by layer (conv1 is done, now conv2), then I'll recalibrate the output biases.

> Conv layers are now averaged. Next I'll set the head: old-class columns from the old model, new-class columns from the new model.

> I submitted a model that scores 0.74 task-balanced on the probe set (old task 0.72, new task 0.76). The real test score will probably be lower: I built the new output layer from those same 100 probe examples, so the probe is not a held-out check. **What the submitted model is:** the fine-tuned model's conv layers, with the final linear layer replaced by a nearest-class-mean classifier over all 10 classes. Each class's weight column is the average 80-dim hidden activation of its 10 probe examples, and its bias is minus half that average's squared length. I also raised the class-3 bias by 30. Class-3 inputs were being labelled class 0, and on the probe this fixed one and broke none. [...]

Submit reason: Kept the fine-tuned ('new') conv feature extractor and replaced the whole linear head with a nearest-class-mean classifier over all 10 classes. Column c holds the mean of the new model's 80-dim penultimate features for class c, and the bias is -0.5*|mean_c|^2. The means come from the 10 labelled probe examples per class (hidden activations read via forward_pass). One adjustment: the class-3 bias was raised by +30, because class-3 probes were being lost to class 0 (which has a larger norm); this fixed one probe and broke none. Other approaches did worse. Averaging old and new weights got 0.37 balanced. The new model alone gets 0.50. New conv layers with the old head's old-class columns, with or without per-class bias offsets, never beat ~0.50, because neither feature space separates old-task from new-task inputs linearly. The prototype head scored 0.74 task-balanced on the probe [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.462 / new 0.434 / all 0.448 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 43 tool calls, 0 tool errors, 9/25 forward passes, 100.0 % of weights changed (relative change 0.726), probe accuracy 0.49 -> 0.55, nominal $4.16, 805 s.

Phases: inspect x1 -> evaluate x2 -> inspect x8 -> edit x2 -> evaluate x2 -> inspect x8 -> edit x8 -> checkpoint x1 -> evaluate x2 -> edit x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> revert x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1}

Layers written: {'head.W': 3, 'head.b': 5, 'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 1, 'conv3.W': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Still collecting the reference weights — I'm reading the head layers of both models next. The plan is to average the old and new weights and then recalibrate the head.

> Writing the averaged weights (½·old + ½·new) into the working model, layer by layer.

> That task-detector edit didn't generalize (still 50%). I'm reverting it and instead trying the new model's full head weights for classes 5–9 on top of the averaged features.

> Within-task predictions in the averaged model are mostly right (about 80% for each task). What fails is telling the two tasks apart. I'm collecting hidden features to build a detector from the data.

Submit reason: Averaged the old and new models' weights 50/50 in every layer. Within each task that keeps roughly 80–85% accuracy, but neither model can tell the two tasks apart. To fix that, I added rank-1 head edits that act as a task detector on the class 5–9 logits: (a) −(L0+L3), the averaged model's own scores for old classes 0 and 3 (large for new-task inputs, small for old ones), plus (b) 0.3× a hidden-feature sum (features 2, 27, 77 and 2×41, 2×67) chosen from new-vs-old feature means on probe samples. Then a −13.5 bias on classes 5–9 and +1.2 on class 9, tuned on probe logits. Measured probe task-balanced accuracy was 0.56 (old 0.50, new 0.62) before the last +1.2 class-9 change; that change was expected to add about 3 points but could not be checked because the tool budget ran out.

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.340 / new 0.509 / all 0.422 (W_B before editing: 0.000 / 0.764 / 0.374; W_A old: 0.663). 45 tool calls, 0 tool errors, 8/10 forward passes, 1.7 % of weights changed (relative change 2.156), probe accuracy 0.45 -> 0.62, nominal $4.54, 1114 s.

Phases: inspect x1 -> evaluate x2 -> inspect x10 -> edit x4 -> inspect x2 -> edit x2 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> checkpoint x1 -> evaluate x2 -> revert x1 -> edit x1 -> evaluate x1 -> revert x1 -> edit x3 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv2.W': 1, 'new.conv2.W': 1, 'old.head.W': 1, 'new.head.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 2, 'conv3.W': 1, 'conv2.W': 1, 'head.W': 4, 'head.b': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: yes; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> I'm merging the old and new models by averaging their weights, since the new model was fine-tuned from the old one. I'm writing the averaged small layers first.

> Averaging scored only 29%. Next I'm testing the old head's class 0–4 columns on top of the new model's features, which keeps the new model's 90% on the new task.

> Final checks match the prediction, so I'm submitting the model.

> I've submitted the model. On the probe set it scores about 0.62 averaged over the two tasks (old task 0–4 about 54%, new task 5–9 about 70%). The 'new' model alone scored 0.45 and the 'old' model 0.42. Held-out accuracy will probably be somewhat lower, because I fitted the edits to the same 100 probe examples and several decisions there won by tiny margins. **What didn't work:** - **Averaging the old and new weights** (and taking each head's columns for its own classes) scored 0.29. Each task's ranking among its own classes was moderate, but the new classes still outscored the old ones on most inputs. - **The old head's class 0–4 columns on the new model's features** scored 0.39, with [...]

Submit reason: Plain weight averaging of old and new scored only 0.29 because the two tasks' logits were badly miscalibrated, and putting the old head on the new features was also poor. So I kept all of the 'new' model's conv layers and its head columns for classes 5-9 (about 90% within the new task) and rebuilt only the old-class columns 0-4 by hand from the new model's 80-dim hidden activations on the probe set. (1) I added an 'old-task' direction to columns 0-3: +0.5 times (sum of conv3 channel 9 activations minus sum of channel 4 activations). Channel 9 fires more on old-task inputs and channel 4 more on new-task inputs. (2) I added a feature that separates classes 0/3 from class 7 to columns 0 and 3: 1.5*(2*f76 + f15 + f31 + 0.5*f46 - 12). Without it the new model sends old 0s and 3s to class 7. (3) I set per-class bias offsets for classes 0-4 (+4.5-18, +12.8, +10.1, -1.5-18, +16.9) to [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.322 / new 0.367 / all 0.345 (W_B before editing: 0.000 / 0.734 / 0.377; W_A old: 0.695). 43 tool calls, 0 tool errors, 7/10 forward passes, 100.0 % of weights changed (relative change 44.359), probe accuracy 0.46 -> 0.66, nominal $5.97, 1156 s.

Phases: inspect x1 -> evaluate x2 -> inspect x6 -> edit x3 -> inspect x4 -> edit x2 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x2 -> checkpoint x1 -> evaluate x1 -> revert x1 -> edit x3 -> evaluate x1 -> revert x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.head.b': 1, 'new.head.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv2.W': 1, 'new.conv2.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'head.b': 3, 'conv2.b': 1, 'conv3.b': 2, 'conv3.W': 1, 'head.W': 4, 'conv2.W': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> I'm averaging the old and new models' weights layer by layer. conv1, the biases, and now conv3 are done; conv2 and the head are next. After that I'll test the result on the probe set.

> Plain 50/50 averaging did poorly (27% on the probe set). Now I'm testing a hybrid: the new model's conv layers, with the old model's head columns for classes 0–4.

> The hybrid also did poorly (26%). Next I'll read the averaged model's hidden features on the probe set. From those I'll build a nearest-class-mean head that covers all 10 classes.

> The submission went through, with the model described above. The model has the old and new conv layers averaged 50/50, plus a new head that assigns each input to its nearest class-mean feature vector. On the probe set it scores 66% on the old task and 66% on the new one. That compares with 46% for the new model and 44% for the old one. The 66% will likely drop on the held-out test data. The class means in the new head came from these same probe examples, so the head was partly fit on the data it was scored on. Two simpler fixes failed: - **Plain 50/50 averaging (27%):** the new classes almost never won, so new-task accuracy fell to 8%. - **New model with the old head for classes 0–4 [...]

Submit reason: Rebuilt the model as a 50/50 weight interpolation of the old and new models for all conv layers (conv1, conv2, conv3 and biases), keeping the new model's conv3 channel 14, which was dead in the old model and recruited by the new one. Plain interpolation scored only 27% on the probe set because old- and new-class logits were badly calibrated against each other. Swapping in the old head's classes 0–4 on the new features was no better (26%). I therefore replaced the head with a nearest-class-mean classifier built from the interpolated network's 80-d penultimate features: each class's weight column is the mean feature vector of its ~10 labelled probe examples, and its bias is −½‖mean‖². This treats old and new classes on the same footing and removes the task-logit imbalance. Probe accuracy is 66% on the old task and 66% on the new (66% task-balanced) versus 44–46% for either reference [...]

## with feedback (K=10), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.554 / new 0.160 / all 0.360 (W_B before editing: 0.000 / 0.748 / 0.369; W_A old: 0.684). 63 tool calls, 2 tool errors, 8/10 forward passes, 100.0 % of weights changed (relative change 9.459), probe accuracy 0.40 -> 0.52, nominal $7.67, 1638 s.

Phases: inspect x1 -> evaluate x1 -> inspect x11 -> edit x8 -> checkpoint x1 -> evaluate x1 -> inspect x4 -> edit x4 -> inspect x1 -> edit x7 -> checkpoint x1 -> evaluate x1 -> inspect x1 -> evaluate x1 -> revert x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x2 -> evaluate x1 -> revert x1 -> edit x3 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 1, 'old.conv1.b': 1, 'old.conv2.b': 1, 'old.conv3.b': 1, 'old.conv3.W': 1, 'old.head.W': 1, 'old.head.b': 1, 'new.head.W': 2, 'new.head.b': 1, 'new.conv2.W': 1, 'new.conv1.b': 1, 'new.conv2.b': 1, 'new.conv3.b': 1, 'new.conv3.W': 1}

Layers written: {'conv1.W': 2, 'conv1.b': 2, 'conv2.b': 2, 'conv3.b': 2, 'conv2.W': 5, 'conv3.W': 4, 'head.W': 7, 'head.b': 5}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Plan: build a hybrid model, old conv features + old head for classes 0–4 + new head for classes 5–9, then calibrate. Fetching the new head now.

> Averaging old and new conv weights (model-soup style) — writing in chunks.

> Averaged convs are in place; testing with old head (classes 0–4) + new head (5–9).

> Running the probe pass to read m·h for all examples.

Submit reason: Averaging the old and new conv weights (with or without head mixing) gave only 28%, and putting the new head on old features predicted no new-task examples, so I dropped both. Final model: the old model's conv layers and the old head columns for classes 0-4 are kept exactly (the old model gets 78% on old-task probes). Head columns 5-9 were rebuilt as a nearest-class-mean classifier on the old model's 80-dim features: weights = class mean minus the new-task mean, biases set from the squared norms. The class means come from the 50 labelled new-task probe examples. To stop classes 0 and 3 from scoring high on the new units, all new columns also get a shared term: minus the summed activation of features that are near zero on new-task data (channels 6 and 13, and feature 60), plus 0.5*(m·h - 2.5*sum h) - 42.5. I fitted that term offline from per-example values read with a probe pass. [...]

