# LLM failure analysis (auto-extracted from transcripts)

Ground truth for this setting (5 seeds): W_B scores 0.00 on digits 0-4; even with the old-class head restored or an oracle head calibration the old digits stay below 0.03, because fine-tuning rewrote the conv features. Plain averaging reaches 0.40, naive W_B 0.47, CMA-ES (K=25) 0.43, ER 0.58, HNET+ENT 0.66, joint 0.88.

## Summary

| condition      |   repeat |   acc_old |   acc_new |   acc_all |   wb_all |   tool_calls |   fwd |   frac_changed |   rel_change |   nominal_usd |   wall_s | check:edited only the output layer   | check:touched conv/feature layers   | check:ended with revert to W_B (no change submitted)   | check:used all forward passes   | check:probe acc after > test acc after (over-fit to probe)   | check:improved over W_B on all digits   |
|:---------------|---------:|----------:|----------:|----------:|---------:|-------------:|------:|---------------:|-------------:|--------------:|---------:|:-------------------------------------|:------------------------------------|:-------------------------------------------------------|:--------------------------------|:-------------------------------------------------------------|:----------------------------------------|
| one-shot (K=0) |        0 |     0.304 |     0.366 |     0.334 |    0.468 |           34 |     0 |          0.998 |        0.244 |         1.986 |   465.62 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   |
| one-shot (K=0) |        1 |     0.446 |     0.342 |     0.395 |    0.468 |           51 |     0 |          1     |        0.234 |         2.59  |   594.99 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   |
| one-shot (K=0) |        2 |     0.168 |     0.483 |     0.322 |    0.468 |           47 |     0 |          0.866 |        0.227 |         2.013 |   474.42 | False                                | True                                | False                                                  | False                           | False                                                        | False                                   |

## one-shot (K=0), repeat 0 (claude-opus-5-5, effort high)

Outcome: old 0.304 / new 0.366 / all 0.334 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 34 tool calls, 0 tool errors, 0/0 forward passes, 99.8 % of weights changed (relative change 0.244), probe accuracy 0.49 -> 0.32, nominal $1.99, 466 s.

Phases: inspect x19 -> edit x6 -> inspect x2 -> edit x4 -> inspect x2 -> submit x1

Layers read: {'old.conv2.W': 2, 'new.conv2.W': 2, 'old.head.b': 1, 'new.head.b': 1, 'old.head.W': 1, 'new.head.W': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'working.conv2.W': 1, 'working.head.W': 1}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'conv2.W': 2, 'conv3.W': 1, 'head.W': 2, 'head.b': 1}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no

> Quick sanity check of the result against the source models.

> I've submitted the merged model. No test runs were allowed this episode, so I haven't measured how accurate it is on either task. All edits were based on reading the weights. **What I changed:** - **Conv layers:** every conv weight and bias is now the 50/50 average of the old and new models. Fine-tuning moved the conv filters a lot (some conv1 weights shifted by up to about 0.47), so the average is a middle point. The old-class outputs need the old features and the new-class outputs need the new ones. - **Output layer, classes 0–4:** restored from the old model. The new model hadn't really lost these classes' structure. Fine-tuning had just lowered all their weights by roughly the same [...]

Submit reason: Merged the two models by weight averaging plus splicing the output layer. All conv weights and biases (conv1, conv2, conv3) are the 50/50 average of 'old' and 'new'. This is a middle point between the old-task features and the drifted new-task features, since fine-tuning changed the conv filters noticeably. For the output layer, columns and biases for the old classes 0-4 come from 'old'. Fine-tuning with Adam had only lowered those columns by a roughly uniform ~0.065, which suppressed old classes without changing their structure. Columns and biases for the new classes 5-9 come from 'new'. To offset the bias left from old-task training that still pushed the new columns down, I added +0.025 to every new-class weight except row 20. Row 20 is the feature that strongly separates old classes from new ones, so I left it unchanged. No forward passes were available, so these choices rest on [...]

## one-shot (K=0), repeat 1 (claude-opus-5-5, effort high)

Outcome: old 0.446 / new 0.342 / all 0.395 (W_B before editing: 0.000 / 0.956 / 0.468; W_A old: 0.817). 51 tool calls, 0 tool errors, 0/0 forward passes, 100.0 % of weights changed (relative change 0.234), probe accuracy 0.49 -> 0.39, nominal $2.59, 595 s.

Phases: inspect x15 -> edit x5 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x1 -> inspect x2 -> edit x3 -> inspect x1 -> submit x1

Layers read: {'old.head.W': 3, 'new.head.W': 3, 'old.head.b': 1, 'new.head.b': 1, 'old.conv1.W': 1, 'new.conv1.W': 1, 'old.conv2.W': 5, 'new.conv2.W': 5, 'old.conv1.b': 1, 'new.conv1.b': 1, 'old.conv2.b': 1, 'new.conv2.b': 1, 'old.conv3.b': 1, 'new.conv3.b': 1, 'old.conv3.W': 2, 'new.conv3.W': 2, 'working.conv2.W': 1, 'working.head.W': 2}

Layers written: {'conv1.W': 1, 'conv1.b': 1, 'conv2.b': 1, 'conv3.b': 1, 'head.b': 2, 'conv2.W': 4, 'conv3.W': 2, 'head.W': 4}

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no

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

Checks: edited only the output layer: no; touched conv/feature layers: yes; ended with revert to W_B (no change submitted): no; used all forward passes: no; probe acc after > test acc after (over-fit to probe): no; improved over W_B on all digits: no

> I'm averaging the old and new weights layer by layer. Starting with conv1 and the conv biases.

> Now conv3.W (768 values), fetched in chunks.

> Averaging the last block of conv2. After that I'll rebuild the head.

> Now the head: old-class columns 0–4 get the old/new average (this partly undoes the downward shift fine-tuning applied to them). New-class columns 5–9 stay as in the new model.

Submit reason: No forward passes were available, so I relied on weight-space reasoning. Comparing old and new heads showed that fine-tuning mostly forgot the old classes in two ways. First, every weight in the old-class columns (0-4) was shifted down by about 0.07 and their biases dropped by about 0.09, while the relative pattern of those columns stayed almost the same. Second, the conv features drifted by a moderate amount. To fix this I averaged old and new parameters 50/50 for all conv layers (conv1/2/3 weights and biases), which is a standard interpolation between the two models since the fine-tuned model started from the old one. For the head, columns 0-4 and their biases are the old/new average, which undoes half of the downward shift and keeps the old class structure. Columns 5-9 and their biases are taken unchanged from the fine-tuned model, because the old model's columns for those [...]

