# Methods notes (exact settings)

## Data

MNIST-1D (Greydanus & Kobak 2020), procedurally generated with `data_seed` (`mnist1d` package, 6000 samples, 80/20 train/test split, 40 inputs). Inputs standardised with the global training mean and std (one scalar each). Tasks: digits 0-4 then 5-9; class-incremental (single 10-way head, no task id at test time). Probe set: 10 training examples per class of both tasks (100 examples), drawn per data seed; the test set is never reachable by any editing method. The input-permutation control applies a fixed secret permutation of the 40 positions (seeded by `data_seed`) to all data before training.

## Classifier (3k strided 1-D CNN)

conv1 1→16, k5 s2 p2 (40→20); conv2 16→16, k5 s2 p2 (20→10); conv3 16→16, k3 s2 p1 (10→5); ReLU after each conv; head: linear 80→10. Parameters per layer: conv1.W 80, conv1.b 16, conv2.W 1280, conv2.b 16, conv3.W 768, conv3.b 16, head.W 800, head.b 10; total 2,986. Init: uniform ±1/sqrt(fan_in) (torch default scheme), seeded by `model_seed`.

Sizing table (one data seed, Adam lr 2e-3, batch 64, joint training on all ten digits):

| architecture | params | joint test acc | epochs |
|---|---|---|---|
| conv5x8, conv5x8, maxpool, linear | 1186 | 0.79 | 30 |
| conv5x8, conv5x8, maxpool, fc32 | 3298 | 0.81 | 30 |
| 3 strided convs c=16, linear head  (chosen) | 2986 | 0.86 | 60 |
| conv5x12, conv5x12, maxpool, fc32 | 5006 | 0.87 | 30 |
| conv5x16, conv5x16, maxpool, fc32 | 6874 | 0.90 | 30 |
| conv5x16, conv5x16, maxpool, fc64 | 12346 | 0.91 | 30 |
| 49-32-10 MLP (previous setting) | 1930 | 0.33 | 5 |

## Training of W_A and W_B

W_A: random init trained on digits 0-4 (Adam, lr 2e-3, batch 64, 60 epochs, 2,400 examples). W_B: W_A further trained on digits 5-9 only with the same settings (no replay, no regularisation). Every editing method and the LLM receive W_A ('old'), W_B ('new', the working model's starting point) and the probe set.

## Baselines

- Gradient methods (same optimiser/epochs): naive, joint (union of all data so far), EWC (diagonal Fisher from 1000 samples; λ=100; a sweep over λ ∈ {1e2, 1e3, 1e4, 1e5} on 5 seeds changed all-digit accuracy by < 1.5 points, `results/mnist1d_cnn_ewc_lambda`), SI (c=1, ξ=0.1), LwF (α=1, T=2), ER and A-GEM (class-balanced buffer, 10 per class).
- HNET+ENT, main row (wsl/baselines/hypernet_hypercl.py): the AUTHORS' hypercl components (ChunkedHyperNetworkHandler, their regulariser with look-ahead, their entropy task inference, their init and two Adams at lr 1e-3, beta 0.01, temb/cemb 96, hnet 10-10; one chunk of 2,986 since their chunk size exceeds our network; 60 epochs/task) generating our 1-D CNN; 35,174 hypernetwork parameters; adaptations in third_party/hypercl/CHANGES.md. Caveat: their entropy formula yields NaN for underflowed probabilities under torch 2.x (argmin then picks the NaN entry); a NaN-free entropy gives 0.744 vs 0.708 (column acc_all_stable_ent; second row in every table). Mechanism: with ONE NaN entry torch's NaN-propagating argmin selects that head, which is also the most confident one, so the prediction equals the NaN-free one; only examples whose entropies are NaN for BOTH heads differ (argmin returns head 0). On MNIST-1D these are 138 / 66 / 11 of 1,200 test examples for seeds 0-2 (5-way heads saturate on 2,400 examples x 60 epochs); on Split MNIST with the authors' 2-way heads an underflow is rare and never affects two heads of the same example, so the NaN-free rerun of Block A reproduces the original numbers (blockA_table.md).
- HNET+ENT (approximate re-implementation, secondary, wsl/baselines/hypernet.py): chunked task-conditioned hypernetwork generating all 2,986 CNN weights (task emb 8, chunk emb 8, chunk 500, MLP 50-50, plus a learnable per-chunk offset initialised to a standard CNN init so that the generated network is trainable on every seed), output regulariser on stored targets (β chosen on 5 seeds from {0.3, 1, 3, 10}, see `results/mnist1d_cnn_hnet_beta`), Adam lr 1e-3, 60 epochs per task, gradient clipping 1.0, earlier task embeddings frozen; entropy-based task inference at test time (softmax over each task's 5 output units, lowest entropy wins; 2 classifier passes per test example). Implements hypercl's look-ahead regulariser (Adam-step emulation). Remaining deviations: per-chunk offset init, epochs instead of iterations, no separate chunk-embedding handling. On Split MNIST with hypercl's hyper-parameters it stays about 4-6 points below the authors' code in CL2/CL3 (blockA_table.md), so **HNET+ENT on MNIST-1D is likely a slight underestimate** of what the original implementation would reach.
- Weight-space: plain average, probe-chosen interpolation (11 alphas), ORACLE interpolation (21 alphas on the test set), weight imprinting, Weight Aligning (Zhao et al. 2020), probe-calibrated bias correction (K candidates).
- Search: random search, (1+1)-ES (σ = 0.1 × RMS of W_B − W_A), CMA-ES over 8 per-tensor interpolation coefficients + 10 bias offsets; exactly K fitness evaluations, fitness = task-balanced probe accuracy + 0.01 × mean log p.
- Scripted 'splice + calibrate' (splice_calibrate): old-class output columns and biases from W_A, the rest from W_B, then one scale and one offset for the old-class logits chosen on the probe set with a 5 x 5 grid (25 passes). Its own ceiling (scale/offset fit on the test set) is 0.48-0.54 all-digit under head-only freezing because W_A's old-class logits are as confident on new digits as on old ones (report_assets/splice_check.md); the grid was left as pre-registered.
- Random-edit control: same support size and value multiset as the LLM's saved edit, random positions and signs; under a freezing regime the positions are drawn within the editable layers only.

## LLM conditions

One-shot (K=0) and with feedback (K=10, 25). Harness tools: describe_model, get_weights (≤2500 numbers per call), weight_stats, set_weights, add_low_rank, forward_pass (probe set only, 1 budget unit per call), checkpoint, revert, submit; blend_weights disabled in main runs. Caps per episode: 60 tool calls, 80 CLI turns. Backend `claude-cli`: fresh empty temp dir, `--tools ""`, `--strict-mcp-config --mcp-config`, `--allowedTools mcp__wsl__*`, `--setting-sources project`, `--no-session-persistence`, our own `--system-prompt`, ANTHROPIC_API_KEY removed (see README, isolation check). Cost logged as nominal $ (API list price of the tokens used).

## Seeds

Paired (data_seed, model_seed): (0,10) … (4,14). 5 seeds for cheap baselines, 3 for LLM conditions (cost), repeats r=0..2 on identical inputs in the pilot for attempt-to-attempt variance; Block A: see blockA_table.md (paper: 20 seeds).

## Budget accounting

Axis 1 (forward passes on the classifier): training = 3 forward-equivalents per example per gradient step (forward + backward), plus teacher passes (LwF), reference batches (A-GEM) and Fisher samples (EWC); editing methods = probe-set evaluations × probe size (also logged as calls). Axis 2: training examples seen. Axis 3: wall-clock, tokens in/out, tool calls, nominal $.

## Configs used

### `configs/controls_perm.yaml`

```yaml
name: controls_perm
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
  input_perm_control: true
  llm:
    backend: claude-cli
    model: claude-opus-5-5
    effort: high
    allow_blend: false
    caps:
      max_tool_calls: 60
    cli:
      max_turns: 80
      timeout_s: 3600
grids:
- method:
  - naive_ws
  - average
  - interp_probe
  - weight_align
  - joint
- method:
  - bias_calib
  - cma_es
  forward_budget:
  - 10
  - 25
- method:
  - llm
  llm.condition:
  - C2
  forward_budget:
  - 10
seeds:
  data:
  - 0
  - 1
  - 2
  model:
  - 10
  - 11
  - 12
budget:
  max_dollars: 80
workers: 2
```

### `configs/main_llm.yaml`

```yaml
name: main_llm
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
  method: llm
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
  llm:
    backend: claude-cli
    model: claude-opus-5-5
    effort: high
    allow_blend: false
    caps:
      max_tool_calls: 60
    cli:
      max_turns: 80
      timeout_s: 3600
grids:
- llm.condition:
  - C1
  forward_budget:
  - 0
- llm.condition:
  - C2
  forward_budget:
  - 10
  - 25
seeds:
  data:
  - 0
  - 1
  - 2
  model:
  - 10
  - 11
  - 12
budget:
  max_dollars: 80
```

### `configs/mnist1d_cnn_balance.yaml`

```yaml
name: mnist1d_cnn_balance
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
grids:
- method:
  - interp_harmonic
  - cma_es_harmonic
  forward_budget:
  - 25
- method:
  - interp_harmonic_oracle
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
workers: 3
```

### `configs/mnist1d_cnn_baselines.yaml`

```yaml
name: mnist1d_cnn_baselines
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
    ewc_lambda: 100.0
    si_c: 1.0
    lwf_alpha: 1.0
    buffer_per_class: 10
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
grids:
- method:
  - naive
  - joint
  - ewc
  - si
  - lwf
  - er
  - agem
  - naive_ws
  - average
  - interp_probe
  - interp_oracle
  - imprint
  - weight_align
  - probe_head
  - probe_head_oracle
- method:
  - bias_calib
  - random_search
  - es_1p1
  - cma_es
  forward_budget:
  - 10
  - 25
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
seed_mode: paired
workers: 4
```

### `configs/mnist1d_cnn_ewc_lambda.yaml`

```yaml
name: mnist1d_cnn_ewc_lambda
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  method: ewc
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
grid:
  grad.ewc_lambda:
  - 100.0
  - 1000.0
  - 10000.0
  - 100000.0
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
workers: 2
```

### `configs/mnist1d_cnn_freeze.yaml`

```yaml
name: mnist1d_cnn_freeze
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
    ewc_lambda: 100.0
    buffer_per_class: 10
  hnet:
    emb_size: 8
    chunk_emb_size: 8
    chunk_size: 500
    hidden:
    - 50
    - 50
    beta: 0.3
    epochs: 60
    lr: 0.001
    batch_size: 64
    grad_clip: 1.0
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
grids:
- freeze_regime:
  - last
  - head
  method:
  - naive
  - ewc
  - er
  - agem
  - hnet_ent
  - joint
  - naive_ws
  - weight_align
  - average
  - interp_probe
- freeze_regime:
  - last
  - head
  method:
  - bias_calib
  - splice_calibrate
  - interp_harmonic
  - cma_es
  forward_budget:
  - 25
- freeze_regime:
  - full
  method:
  - splice_calibrate
  forward_budget:
  - 25
seeds:
  data:
  - 0
  - 1
  - 2
  model:
  - 10
  - 11
  - 12
workers: 3
```

### `configs/mnist1d_cnn_hnet.yaml`

```yaml
name: mnist1d_cnn_hnet
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  method: hnet_ent
  hnet:
    emb_size: 8
    chunk_emb_size: 8
    chunk_size: 500
    hidden:
    - 50
    - 50
    beta: 0.3
    epochs: 60
    lr: 0.001
    batch_size: 64
    grad_clip: 1.0
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
workers: 2
```

### `configs/mnist1d_cnn_hnet_beta.yaml`

```yaml
name: mnist1d_cnn_hnet_beta
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  method: hnet_ent
  hnet:
    emb_size: 8
    chunk_emb_size: 8
    chunk_size: 500
    hidden:
    - 50
    - 50
    epochs: 60
    lr: 0.001
    batch_size: 64
    grad_clip: 1.0
grid:
  hnet.beta:
  - 0.3
  - 1.0
  - 3.0
  - 10.0
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
workers: 3
```

### `configs/mnist1d_cnn_hnet_hypercl.yaml`

```yaml
name: mnist1d_cnn_hnet_hypercl
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  method: hnet_hypercl
  hnet:
    epochs: 60
    lr: 0.001
    beta: 0.01
    batch_size: 64
    chunk_size: 42000
    temb_size: 96
    cemb_size: 96
    hnet_arch:
    - 10
    - 10
    lookahead: true
    grad_clip: 0.0
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  - 5
  - 6
  - 7
  - 8
  - 9
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
  - 15
  - 16
  - 17
  - 18
  - 19
workers: 2
```

### `configs/mnist1d_cnn_recipe.yaml`

```yaml
name: mnist1d_cnn_recipe
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
grid:
  method:
  - recipe_distill
  - recipe_distill_from_new
seeds:
  data:
  - 0
  - 1
  - 2
  - 3
  - 4
  model:
  - 10
  - 11
  - 12
  - 13
  - 14
workers: 4
```

### `configs/pilot_opus.yaml`

```yaml
name: pilot_opus
base:
  dataset: mnist1d
  il_type: class
  n_tasks: 2
  classes_per_task: 5
  arch: cnn1d
  width: 16
  grad:
    epochs: 60
    lr: 0.002
    batch_size: 64
  method: llm
  ws_mode: merge
  k_examples: 10
  probe_old_per_class: 10
  llm:
    backend: claude-cli
    model: claude-opus-5-5
    effort: high
    allow_blend: false
    caps:
      max_tool_calls: 60
    cli:
      max_turns: 80
      timeout_s: 3600
grids:
- llm.condition:
  - C1
  forward_budget:
  - 0
  repeat:
  - 0
  - 1
  - 2
- llm.condition:
  - C2
  forward_budget:
  - 10
  - 25
  repeat:
  - 0
  - 1
  - 2
seeds:
  data:
  - 0
  model:
  - 10
budget:
  max_dollars: 60
```

