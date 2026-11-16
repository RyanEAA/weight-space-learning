# What the model was told about code, data and fitting (Gate 3 sandbox condition)

Verbatim from the first episode's transcript (`results/sandbox_opus/episodes/*_task1.jsonl`, `request` record) and the tool schemas (`wsl/llm/tools.py`).

## System prompt (rules section)

```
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

## `run_python` tool description

```
Run Python (numpy only) in an isolated sandbox that contains ONLY the weight arrays: dicts `working` (editable), `old` and `new` (reference models, read-only copies) and `checkpoints` (list of dicts), each mapping layer name -> numpy array (conv kernels in their native 3-D shape). You may modify the arrays in `working` in place; after the call they are validated (same layers, same shapes, finite) and applied to the working model. The sandbox has no data, no probe set, no model code, no files and no network; forward passes exist only through forward_pass. print() output is returned (capped at 20000 characters). 30 s CPU limit per call. All code is logged.
```

## `forward_pass` tool description

```
Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.
```

## First user message (data shown)

The message lists the labelled examples of the new task with their 40 standardised input values (this is the protocol's 'examples shown'), e.g.:

```
Labelled examples of the new task (also part of the probe set):
Each example is a 40 standardized input features.
- probe id 50, label (output unit) 9:+2.18 +1.46 +1.03 +1.02 +1.15 +1.17 +1.12 +0.85 +0.18 -0.97 -1.52 -1.30 -0.32 -0.02 -0.01 -0.46 -1.04 -1.38 -0.71 +0.09 +0.39 +0.66 +0.10 -0.11 -0.28 -0.97 -2.95 -2.38 -0.48 -0.30 -0.53 -1.34 -0.66 +0.16 +0.48 +0.66 -0.23 -1.32 -2.05 -2.20
- probe id 51, label (output unit) 5:+1.42 +0.93 +1.03 +0.99 +1.31 +0.80 +0.36 +0.24 -0.21 -0.42 +0.35 +1.49 +1.76 +1.67 +1.35 +1.12 +0.08 -0.60 -0.59 -0.21 -0.42 -0.34 +0.05 +0.29 -1.23 -1.52 -1.37 +0.34 +0.8 ...
```

## Reading

Nothing the model received forbids writing an optimiser in the sandbox: the rules say there is 'no gradient, no optimiser' **in the harness** and that code runs only in the tools listed; `run_python` is described as a numpy sandbox over the weight arrays 'with no data'. The model obtained data anyway from the two channels the design left open (example values in the prompt, hidden activations from `forward_pass`), re-implemented the network, and trained it. It did not violate a stated rule; the condition as specified did not state one.
