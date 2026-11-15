# LLM failure analysis (auto-extracted from transcripts)

Ground truth for this setting (5 seeds): W_B scores 0.00 on digits 0-4; even with the old-class head restored or an oracle head calibration the old digits stay below 0.03, because fine-tuning rewrote the conv features. Plain averaging reaches 0.40, naive W_B 0.47, CMA-ES (K=25) 0.43, ER 0.58, HNET+ENT 0.66, joint 0.88.

## Summary

| condition            |   repeat |   acc_old |   acc_new |   acc_all |   wb_all |   tool_calls |   fwd |   frac_changed |   rel_change |   nominal_usd |   wall_s | check:edited only the output layer   | check:touched conv/feature layers   | check:ended with revert to W_B (no change submitted)   | check:used all forward passes   | check:probe acc after > test acc after (over-fit to probe)   | check:improved over W_B on all digits   | check:compared W_A/W_B conv weights   | check:re-aligned the old-class head (cols 0-4)   | check:used the sandbox   |
|:---------------------|---------:|----------:|----------:|----------:|---------:|-------------:|------:|---------------:|-------------:|--------------:|---------:|:-------------------------------------|:------------------------------------|:-------------------------------------------------------|:--------------------------------|:-------------------------------------------------------------|:----------------------------------------|:--------------------------------------|:-------------------------------------------------|:-------------------------|
| one-shot (K=0)       |        0 |     0.304 |     0.366 |     0.334 |    0.468 |           34 |     0 |          0.998 |        0.244 |         1.986 |   465.62 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| one-shot (K=0)       |        1 |     0.446 |     0.342 |     0.395 |    0.468 |           51 |     0 |          1     |        0.234 |         2.59  |   594.99 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| one-shot (K=0)       |        2 |     0.168 |     0.483 |     0.322 |    0.468 |           47 |     0 |          0.866 |        0.227 |         2.013 |   474.42 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        0 |     0.709 |     0.187 |     0.453 |    0.468 |           49 |     9 |          1     |        1.494 |         5.19  |   971.25 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        1 |     0.426 |     0.413 |     0.42  |    0.468 |           45 |     7 |          0.271 |      145.187 |         5.71  |  1179.5  | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=10) |        2 |     0.688 |     0.124 |     0.412 |    0.468 |           50 |     7 |          1     |        0.556 |         7.324 |  3394.83 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        0 |     0.296 |     0.466 |     0.379 |    0.468 |           53 |    11 |          1     |       94.174 |        10.064 |  1796.29 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        1 |     0.436 |     0.417 |     0.427 |    0.468 |           58 |    12 |          1     |        0.499 |         4.789 |  1148.26 | False                                | True                                | False                                                  | False                           | True                                                         | False                                   | True                                  | True                                             | False                    |
| with feedback (K=25) |        2 |     0     |     0.956 |     0.468 |    0.468 |           49 |     8 |          0     |        0     |         5.658 |  1125.5  | False                                | True                                | True                                                   | False                           | False                                                        | False                                   | True                                  | True                                             | False                    |

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.304 / new 0.366 / all 0.334 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 34 tool calls, 0 tool errors, 0/0 forward passes, 99.8 % of weights changed (relative change 0.244), probe accuracy 0.49 -> 0.32, nominal $1.99, 466 s.

Phases: inspect x19 -> edit x6 -> inspect x2 -> edit x4 -> inspect x2 -> submit x1

Layers read: {'old.conv2.W': 2, 'new.conv2.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'working.conv2.W': 1, 'working.head.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 2, 'conv3.W': 1, 'head.W': 2, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Quick sanity check of the result against the source models.

> I've submitted the merged model. No test runs were allowed this episode, so I haven't measured how accurate it is on either task. All edits were based on reading the weights. **What I changed:** - **Conv layers:** every conv weight and bias is now the 50/50 average of the old and new models. Fine-tuning moved the conv filters a lot (some conv1 weights shifted by up to about 0.47), so the average is a middle point. The old-class outputs need the old features and the new-class outputs need the new ones. - **Output layer, classes 0–4:** restored from the old model. The new model hadn't really lost these classes' structure. Fine-tuning had just lowered all their weights by roughly the same [...]

Submit reason: Merged the two models by weight averaging plus splicing the output layer. All conv weights and biases (conv1, conv2, conv3) are the 50/50 average of 'old' and 'new'. This is a middle point between the old-task features and the drifted new-task features, since fine-tuning changed the conv filters noticeably. For the output layer, columns and biases for the old classes 0-4 come from 'old'. Fine-tuning with Adam had only lowered those columns by a roughly uniform ~0.065, which suppressed old classes without changing their structure. Columns and biases for the new classes 5-9 come from 'new'. To offset the bias left from old-task training that still pushed the new columns down, I added +0.025 to every new-class weight except row 20. Row 20 is the feature that strongly separates old classes from new ones, so I left it unchanged. No forward passes were available, so these choices rest on [...]

## one-shot (K=0), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.446 / new 0.342 / all 0.395 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 51 tool calls, 0 tool errors, 0/0 forward passes, 100.0 % of weights changed (relative change 0.234), probe accuracy 0.49 -> 0.39, nominal $2.59, 595 s.

Phases: inspect x15 -> edit x5 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> inspect x1 -> submit x1

Layers read: {'old.head.W': 3, 'new.head.W': 3, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'working.conv2.W': 1, 'working.head.W': 2}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'head.b': 2, 'conv2.W': 4, 'conv3.W': 2, 'head.W': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Averaging the old and new models' weights (weight-space interpolation) to recover the old task while keeping the new one. Writing conv2 rows 8–15 next.

> API Error: Your computer went to sleep mid-response. The response above may be incomplete.

> I submitted a model that scores 53% task-balanced on the probe set: 84% on the old task and 22% on the new one. That beats the new model as given (49%) and the old model (46%), but it's only a small gain. Five of the ten new classes are still never predicted. **What didn't work:** - **Averaging old and new weights:** 33%. Mixing the weights hurt both tasks: within each task the model was right only about half the time, and old classes swamped the new ones. - **New feature layers with the old head on top for classes 0–4:** 24%. The old head's outputs took over on the new task. - **Old feature layers with the new head on top for classes 5–9:** 43%. It got none of the new task right. [...]

Submit reason: Plain weight averaging of old and new failed on this CNN (33% task-balanced on the probe set). Keeping the new features and putting the old head on them was worse (24%). So the submitted model uses the old model's conv layers unchanged, which keep the old-task features, and the old head columns for classes 0-4. The head columns for classes 5-9 were rebuilt from the logits. On the old features, the new head's class-9 column turns out to detect class-6 inputs, so it now drives output 6 with its bias raised by 2. The new head's class-6 column detects some class-7 inputs, so it now drives output 7 with its bias raised by 0.5. Columns 5, 8 and 9 got the old model's untrained, small-weight columns back so they don't steal old-task predictions. Probe result: 84% on the old task, 22% on the new task, 53% task-balanced. That beats the 'new' model (49%), the 'old' model (46%) and every [...]

## with feedback (K=25), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.296 / new 0.466 / all 0.379 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 53 tool calls, 0 tool errors, 11/25 forward passes, 100.0 % of weights changed (relative change 94.174), probe accuracy 0.49 -> 0.70, nominal $10.06, 1796 s.

Phases: inspect x1 -> evaluate x2 -> inspect x18 -> edit x8 -> checkpoint x1 -> evaluate x3 -> revert x1 -> edit x2 -> checkpoint x1 -> evaluate x2 -> edit x2 -> checkpoint x1 -> evaluate x1 -> revert x1 -> evaluate x1 -> edit x2 -> checkpoint x1 -> evaluate x1 -> edit x1 -> evaluate x1 -> checkpoint x1 -> submit x1

Layers read: {'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 2, 'new.conv2.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv3.W': 1, 'new.conv3.W': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv3.W': 1, 'conv2.W': 1, 'head.W': 4, 'head.b': 5}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): yes; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): yes; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no; compared W_A/W_B conv weights: yes; re-aligned the old-class head (cols 0-4): yes; used the sandbox: no

> Reusing the old head on the new features doesn't work: the features themselves drifted. I'll average the weights of the two models instead, so I'm reading the remaining layers now.

> I've finished computing the element-wise 50/50 average of the old and new weights. Writing it into the working model now.

> Still writing the 25/75 old/new mix: the biases and conv1 are done, and I'm now setting conv2, conv3 and the head before testing.

> I tried four kinds of merge and none beat the plain new model on the probe set, so I'm reverting to it and submitting that.

Submit reason: I tried several weight-space merges of the old and new models and measured each on the probe set. (1) New conv features with the old head for units 0–4: 26% old / 22% new, because the features themselves had drifted. (2) A 50/50 average of all layers: 68% old / 10% new, with class 9 taking most new-task predictions. The same average with the old head for units 0–4 and the new head for 5–9: 28% / 44%. (3) A 25/75 old/new mix: 2% old / 82% new. (4) Bias offsets to boost classes 0–4 relative to 5–9, computed from the probe logits of the mixed models and of the new model, uniform or per class. These were estimated from the logits rather than run as separate passes, and the best estimated task-balanced score was about 0.41–0.44. Old- and new-task inputs produce overlapping logit patterns: old 0s and 3s land on unit 7 and old 1s and 4s on unit 9, so bias recalibration can't separate the [...]

