# Exactly what the model receives in each condition

Generated from the prompt and tool code (`wsl/llm/prompts.py`, `wsl/llm/tools.py`) for seed ds0; every episode transcript stores its own copy in its `request` record. The model is Claude Opus 5.5 at effort high through the `claude-cli` backend (own system prompt, no built-in tools; see README). Tool schemas are those of the Messages API / MCP; descriptions below are the exact strings.

## Merge, one-shot (K=0; condition C1)

### System prompt

```
You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.
It has just been trained on a NEW task. You are given two reference models you may read: 'old' (the parameters before the new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite it as you see fit.

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.
- In this condition NO forward passes are available: you must reason from the weights and the examples alone.
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
```

### First user message

```
New task being added: task 1 = 5+6+7+8+9, output units [5, 6, 7, 8, 9].
Old tasks: task 0 = 0+1+2+3+4 (output units [0, 1, 2, 3, 4]).
Budgets for this episode: 0 forward passes, 60 tool calls.

Labelled examples of the new task (also part of the probe set):
Each example is a 40 standardized input features.
- probe id 50, label (output unit) 9:+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
- probe id 51, label (output unit) 5:+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
... (50 examples in total, one per line; the full list is in every transcript's `request` record) ...

Start by calling describe_model, then inspect the weights and edit the working model. Call submit when you are done.
```

### Tools (name: description)

- **describe_model**: Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.
- **get_weights**: Return a rectangular slice of one layer of a model as nested lists (at most 2500 numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b.
- **weight_stats**: Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.
- **set_weights**: Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).
- **add_low_rank**: Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.
- **checkpoint**: Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.
- **revert**: Restore the working model from a checkpoint.
- **submit**: End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.

### What `describe_model` returns (abridged)

```
{
 "architecture": "1-D CNN for 40-point signals: 3 strided conv layers (16 channels) + linear head, 2986 parameters",
 "forward": "conv1: Conv1d(1->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 40->20 ; conv2: Conv1d(16->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 20->10 ; conv3: Conv1d(16->16 channels, kernel 3, stride 2, padding 1) + ReLU, length 10->5 ; head: flatten (16 channels x 5 positions = 80 features, index = channel*5 + position) -> Linear -> 10 outputs (logits) ; prediction = argmax(logits) over ALL output units",
 "n_parameters": 2986,
 "output_units": {
  "0": "class '0' (task 0)",
  "1": "class '1' (task 0)",
  "2": "class '2' (task 0)",
  "3": "class '3' (task 0)",
  "4": "class '4' (task 0)",
  "5": "class '5' (task 1)",
  "6": "class '6' (task 1)",
  "7": "class '7' (task 1)",
  "8": "class '8' (task 1)",
  "9": "class '9' (task 1)"
 },
 "scenario": "Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.",
 "task_history": [
  {
   "task_id": 0,
   "name": "0+1+2+3+4",
   "status": "old (already learned)",
   "output_units": [
    0,
    1,
    2,
    3,
    4
   ],
   "n_train_examples_used_for_training": 2388
  },
  {
   "task_id": 1,
   "name": "5+6+7+8+9",
   "status": "NEW (being added now)",
   "output_units": [
    5,
    6,
    7,
    8,
    9
   ],
   "n_train_examples_used_for_
... plus 'layers' (shape, 2-D view and layout note per layer) and 'probe_set': 100 items, each {id, label_output_unit, task_id, is_new_task} (no input values)
```

### Data the model can reach

- all weights of 'working' (starts as a copy of W_B), 'old' (W_A) and 'new' (W_B), as rounded slices via get_weights and as statistics via weight_stats
- the 40 standardised input values of the 50 new-digit probe examples (digits 5-9, 10 per class), printed in the first user message
- ids, labels and task ids of all 100 probe examples (50 old digits 0-4, 50 new digits 5-9) from describe_model
- no forward passes
- never: the test set, the training split beyond the probe examples, gradients, or the harness's own model code

## Merge, with feedback (K=10 / 25; condition C2)

### System prompt

```
You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.
It has just been trained on a NEW task. You are given two reference models you may read: 'old' (the parameters before the new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite it as you see fit.

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
```

### First user message

```
New task being added: task 1 = 5+6+7+8+9, output units [5, 6, 7, 8, 9].
Old tasks: task 0 = 0+1+2+3+4 (output units [0, 1, 2, 3, 4]).
Budgets for this episode: 25 forward passes, 60 tool calls.

Labelled examples of the new task (also part of the probe set):
Each example is a 40 standardized input features.
- probe id 50, label (output unit) 9:+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
- probe id 51, label (output unit) 5:+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
... (50 examples in total, one per line; the full list is in every transcript's `request` record) ...

Start by calling describe_model, then inspect the weights and edit the working model. Call submit when you are done.
```

### Tools (name: description)

- **describe_model**: Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.
- **get_weights**: Return a rectangular slice of one layer of a model as nested lists (at most 2500 numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b.
- **weight_stats**: Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.
- **set_weights**: Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).
- **add_low_rank**: Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.
- **forward_pass**: Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.
- **checkpoint**: Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.
- **revert**: Restore the working model from a checkpoint.
- **submit**: End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.

### What `describe_model` returns (abridged)

```
{
 "architecture": "1-D CNN for 40-point signals: 3 strided conv layers (16 channels) + linear head, 2986 parameters",
 "forward": "conv1: Conv1d(1->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 40->20 ; conv2: Conv1d(16->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 20->10 ; conv3: Conv1d(16->16 channels, kernel 3, stride 2, padding 1) + ReLU, length 10->5 ; head: flatten (16 channels x 5 positions = 80 features, index = channel*5 + position) -> Linear -> 10 outputs (logits) ; prediction = argmax(logits) over ALL output units",
 "n_parameters": 2986,
 "output_units": {
  "0": "class '0' (task 0)",
  "1": "class '1' (task 0)",
  "2": "class '2' (task 0)",
  "3": "class '3' (task 0)",
  "4": "class '4' (task 0)",
  "5": "class '5' (task 1)",
  "6": "class '6' (task 1)",
  "7": "class '7' (task 1)",
  "8": "class '8' (task 1)",
  "9": "class '9' (task 1)"
 },
 "scenario": "Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.",
 "task_history": [
  {
   "task_id": 0,
   "name": "0+1+2+3+4",
   "status": "old (already learned)",
   "output_units": [
    0,
    1,
    2,
    3,
    4
   ],
   "n_train_examples_used_for_training": 2388
  },
  {
   "task_id": 1,
   "name": "5+6+7+8+9",
   "status": "NEW (being added now)",
   "output_units": [
    5,
    6,
    7,
    8,
    9
   ],
   "n_train_examples_used_for_
... plus 'layers' (shape, 2-D view and layout note per layer) and 'probe_set': 100 items, each {id, label_output_unit, task_id, is_new_task} (no input values)
```

### Data the model can reach

- all weights of 'working' (starts as a copy of W_B), 'old' (W_A) and 'new' (W_B), as rounded slices via get_weights and as statistics via weight_stats
- the 40 standardised input values of the 50 new-digit probe examples (digits 5-9, 10 per class), printed in the first user message
- ids, labels and task ids of all 100 probe examples (50 old digits 0-4, 50 new digits 5-9) from describe_model
- 25 forward passes on any subset of the 100 probe examples, on 'working', 'old' or 'new'; each returns per-example prediction and correctness, per-task accuracy and task-balanced accuracy, and optionally the 10 logits or the 80 penultimate activations per example
- never: the test set, the training split beyond the probe examples, gradients, or the harness's own model code

## Merge + sandbox (fitting possible)

### System prompt

```
You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.
It has just been trained on a NEW task. You are given two reference models you may read: 'old' (the parameters before the new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite it as you see fit.

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.
- run_python gives you a numpy sandbox over the weight arrays (and nothing else); it is the only place code runs, and it cannot see data or run the network.
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
```

### First user message

```
New task being added: task 1 = 5+6+7+8+9, output units [5, 6, 7, 8, 9].
Old tasks: task 0 = 0+1+2+3+4 (output units [0, 1, 2, 3, 4]).
Budgets for this episode: 10 forward passes, 60 tool calls.

Labelled examples of the new task (also part of the probe set):
Each example is a 40 standardized input features.
- probe id 50, label (output unit) 9:+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
- probe id 51, label (output unit) 5:+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
... (50 examples in total, one per line; the full list is in every transcript's `request` record) ...

Start by calling describe_model, then inspect the weights and edit the working model. Call submit when you are done.
```

### Tools (name: description)

- **describe_model**: Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.
- **get_weights**: Return a rectangular slice of one layer of a model as nested lists (at most 2500 numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b.
- **weight_stats**: Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.
- **set_weights**: Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).
- **add_low_rank**: Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.
- **forward_pass**: Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.
- **checkpoint**: Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.
- **revert**: Restore the working model from a checkpoint.
- **run_python**: Run Python (numpy only) in an isolated sandbox that contains ONLY the weight arrays: dicts `working` (editable), `old` and `new` (reference models, read-only copies) and `checkpoints` (list of dicts), each mapping layer name -> numpy array (conv kernels in their native 3-D shape). You may modify the arrays in `working` in place; after the call they are validated (same layers, same shapes, finite) and applied to the working model. The sandbox has no data, no probe set, no model code, no files and no network; forward passes exist only through forward_pass. print() output is returned (capped at 20000 characters). 30 s CPU limit per call. All code is logged.
- **submit**: End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.

### What `describe_model` returns (abridged)

```
{
 "architecture": "1-D CNN for 40-point signals: 3 strided conv layers (16 channels) + linear head, 2986 parameters",
 "forward": "conv1: Conv1d(1->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 40->20 ; conv2: Conv1d(16->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 20->10 ; conv3: Conv1d(16->16 channels, kernel 3, stride 2, padding 1) + ReLU, length 10->5 ; head: flatten (16 channels x 5 positions = 80 features, index = channel*5 + position) -> Linear -> 10 outputs (logits) ; prediction = argmax(logits) over ALL output units",
 "n_parameters": 2986,
 "output_units": {
  "0": "class '0' (task 0)",
  "1": "class '1' (task 0)",
  "2": "class '2' (task 0)",
  "3": "class '3' (task 0)",
  "4": "class '4' (task 0)",
  "5": "class '5' (task 1)",
  "6": "class '6' (task 1)",
  "7": "class '7' (task 1)",
  "8": "class '8' (task 1)",
  "9": "class '9' (task 1)"
 },
 "scenario": "Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.",
 "task_history": [
  {
   "task_id": 0,
   "name": "0+1+2+3+4",
   "status": "old (already learned)",
   "output_units": [
    0,
    1,
    2,
    3,
    4
   ],
   "n_train_examples_used_for_training": 2388
  },
  {
   "task_id": 1,
   "name": "5+6+7+8+9",
   "status": "NEW (being added now)",
   "output_units": [
    5,
    6,
    7,
    8,
    9
   ],
   "n_train_examples_used_for_
... plus 'layers' (shape, 2-D view and layout note per layer) and 'probe_set': 100 items, each {id, label_output_unit, task_id, is_new_task} (no input values)
```

### Data the model can reach

- all weights of 'working' (starts as a copy of W_B), 'old' (W_A) and 'new' (W_B), as rounded slices via get_weights and as statistics via weight_stats
- the 40 standardised input values of the 50 new-digit probe examples (digits 5-9, 10 per class), printed in the first user message
- ids, labels and task ids of all 100 probe examples (50 old digits 0-4, 50 new digits 5-9) from describe_model
- 10 forward passes on any subset of the 100 probe examples, on 'working', 'old' or 'new'; each returns per-example prediction and correctness, per-task accuracy and task-balanced accuracy, and optionally the 10 logits or the 80 penultimate activations per example
- run_python: numpy over the weight dicts 'working', 'old', 'new' and 'checkpoints'; no data inside
- never: the test set, the training split beyond the probe examples, gradients, or the harness's own model code

## Merge + sandbox, weights-only

### System prompt

```
You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.
It has just been trained on a NEW task. You are given two reference models you may read: 'old' (the parameters before the new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite it as you see fit.

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.
- run_python gives you a numpy sandbox over the weight arrays (and nothing else); it is the only place code runs, and it cannot see data or run the network.
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
```

### First user message

```
New task being added: task 1 = 5+6+7+8+9, output units [5, 6, 7, 8, 9].
Old tasks: task 0 = 0+1+2+3+4 (output units [0, 1, 2, 3, 4]).
Budgets for this episode: 10 forward passes, 60 tool calls.

The probe set (ids and labels only; input values are not shown in this condition) is listed by describe_model.

Start by calling describe_model, then inspect the weights and edit the working model. Call submit when you are done.
```

### Tools (name: description)

- **describe_model**: Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.
- **get_weights**: Return a rectangular slice of one layer of a model as nested lists (at most 2500 numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b.
- **weight_stats**: Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.
- **set_weights**: Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).
- **add_low_rank**: Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.
- **forward_pass**: Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.
- **checkpoint**: Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.
- **revert**: Restore the working model from a checkpoint.
- **run_python**: Run Python (numpy only) in an isolated sandbox that contains ONLY the weight arrays: dicts `working` (editable), `old` and `new` (reference models, read-only copies) and `checkpoints` (list of dicts), each mapping layer name -> numpy array (conv kernels in their native 3-D shape). You may modify the arrays in `working` in place; after the call they are validated (same layers, same shapes, finite) and applied to the working model. The sandbox has no data, no probe set, no model code, no files and no network; forward passes exist only through forward_pass. print() output is returned (capped at 20000 characters). 30 s CPU limit per call. All code is logged.
- **submit**: End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.

### What `describe_model` returns (abridged)

```
{
 "architecture": "1-D CNN for 40-point signals: 3 strided conv layers (16 channels) + linear head, 2986 parameters",
 "forward": "conv1: Conv1d(1->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 40->20 ; conv2: Conv1d(16->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 20->10 ; conv3: Conv1d(16->16 channels, kernel 3, stride 2, padding 1) + ReLU, length 10->5 ; head: flatten (16 channels x 5 positions = 80 features, index = channel*5 + position) -> Linear -> 10 outputs (logits) ; prediction = argmax(logits) over ALL output units",
 "n_parameters": 2986,
 "output_units": {
  "0": "class '0' (task 0)",
  "1": "class '1' (task 0)",
  "2": "class '2' (task 0)",
  "3": "class '3' (task 0)",
  "4": "class '4' (task 0)",
  "5": "class '5' (task 1)",
  "6": "class '6' (task 1)",
  "7": "class '7' (task 1)",
  "8": "class '8' (task 1)",
  "9": "class '9' (task 1)"
 },
 "scenario": "Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.",
 "task_history": [
  {
   "task_id": 0,
   "name": "0+1+2+3+4",
   "status": "old (already learned)",
   "output_units": [
    0,
    1,
    2,
    3,
    4
   ],
   "n_train_examples_used_for_training": 2388
  },
  {
   "task_id": 1,
   "name": "5+6+7+8+9",
   "status": "NEW (being added now)",
   "output_units": [
    5,
    6,
    7,
    8,
    9
   ],
   "n_train_examples_used_for_
... plus 'layers' (shape, 2-D view and layout note per layer) and 'probe_set': 100 items, each {id, label_output_unit, task_id, is_new_task} (no input values)
```

### Data the model can reach

- all weights of 'working' (starts as a copy of W_B), 'old' (W_A) and 'new' (W_B), as rounded slices via get_weights and as statistics via weight_stats
- NO input values (probe ids and labels only)
- ids, labels and task ids of all 100 probe examples (50 old digits 0-4, 50 new digits 5-9) from describe_model
- 10 forward passes on any subset of the 100 probe examples, on 'working', 'old' or 'new'; each returns per-example prediction and correctness, per-task accuracy and task-balanced accuracy; logits and activations are refused in this variant
- run_python: numpy over the weight dicts 'working', 'old', 'new' (checkpoints not exposed); no data inside
- never: the test set, the training split beyond the probe examples, gradients, or the harness's own model code

## Merge, informed prompt (K=25)

### System prompt

```
You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.
It has just been trained on a NEW task. You are given two reference models you may read: 'old' (the parameters before the new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite it as you see fit.

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
```

### First user message

```
New task being added: task 1 = 5+6+7+8+9, output units [5, 6, 7, 8, 9].
Old tasks: task 0 = 0+1+2+3+4 (output units [0, 1, 2, 3, 4]).
Budgets for this episode: 25 forward passes, 60 tool calls.

Labelled examples of the new task (also part of the probe set):
Each example is a 40 standardized input features.
- probe id 50, label (output unit) 9:+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
- probe id 51, label (output unit) 5:+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.89 +0.00 -0.51 -0.88 -0.71 -0.54 -1.16 -1.14 -0.78 -0.79 -0.80 -0.81
... (52 examples in total, one per line; the full list is in every transcript's `request` record) ...

Start by calling describe_model, then inspect the weights and edit the working model. Call submit when you are done.
```

### Tools (name: description)

- **describe_model**: Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.
- **get_weights**: Return a rectangular slice of one layer of a model as nested lists (at most 2500 numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b.
- **weight_stats**: Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.
- **set_weights**: Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).
- **add_low_rank**: Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.
- **forward_pass**: Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.
- **checkpoint**: Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.
- **revert**: Restore the working model from a checkpoint.
- **submit**: End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.

### What `describe_model` returns (abridged)

```
{
 "architecture": "1-D CNN for 40-point signals: 3 strided conv layers (16 channels) + linear head, 2986 parameters",
 "forward": "conv1: Conv1d(1->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 40->20 ; conv2: Conv1d(16->16 channels, kernel 5, stride 2, padding 2) + ReLU, length 20->10 ; conv3: Conv1d(16->16 channels, kernel 3, stride 2, padding 1) + ReLU, length 10->5 ; head: flatten (16 channels x 5 positions = 80 features, index = channel*5 + position) -> Linear -> 10 outputs (logits) ; prediction = argmax(logits) over ALL output units",
 "n_parameters": 2986,
 "output_units": {
  "0": "class '0' (task 0)",
  "1": "class '1' (task 0)",
  "2": "class '2' (task 0)",
  "3": "class '3' (task 0)",
  "4": "class '4' (task 0)",
  "5": "class '5' (task 1)",
  "6": "class '6' (task 1)",
  "7": "class '7' (task 1)",
  "8": "class '8' (task 1)",
  "9": "class '9' (task 1)"
 },
 "scenario": "Dataset: mnist1d. Class-incremental: the task identity is NOT known at test time and the prediction is the arg-max over ALL output units, so the network must distinguish classes from different tasks.",
 "task_history": [
  {
   "task_id": 0,
   "name": "0+1+2+3+4",
   "status": "old (already learned)",
   "output_units": [
    0,
    1,
    2,
    3,
    4
   ],
   "n_train_examples_used_for_training": 2388
  },
  {
   "task_id": 1,
   "name": "5+6+7+8+9",
   "status": "NEW (being added now)",
   "output_units": [
    5,
    6,
    7,
    8,
    9
   ],
   "n_train_examples_used_for_
... plus 'layers' (shape, 2-D view and layout note per layer) and 'probe_set': 100 items, each {id, label_output_unit, task_id, is_new_task} (no input values)
```

### Data the model can reach

- all weights of 'working' (starts as a copy of W_B), 'old' (W_A) and 'new' (W_B), as rounded slices via get_weights and as statistics via weight_stats
- the 40 standardised input values of the 50 new-digit probe examples (digits 5-9, 10 per class), printed in the first user message
- ids, labels and task ids of all 100 probe examples (50 old digits 0-4, 50 new digits 5-9) from describe_model
- 25 forward passes on any subset of the 100 probe examples, on 'working', 'old' or 'new'; each returns per-example prediction and correctness, per-task accuracy and task-balanced accuracy, and optionally the 10 logits or the 80 penultimate activations per example
- the three-sentence diagnosis shown above (no procedure)
- never: the test set, the training split beyond the probe examples, gradients, or the harness's own model code

