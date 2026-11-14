# Local changes to the vendored `hypercl` code

Upstream: https://github.com/chrhenning/hypercl, commit `e32567889f772f8de783a437ff0beb2d426bc7b6`
(2022-04-11). Vendored 2026-11-13 (see `../README.md`). Upstream targets Python 3.7 / torch 1.4.0 /
numpy 1.18 / matplotlib 3.1.3 (`environment.yml`). Our environment: Python 3.13.7, torch 2.15.0,
numpy 2.5.4, matplotlib 3.11.2, CPU only (Apple M4).

All line numbers below refer to the files as they are in this directory (after the edits; the
edits do not shift line numbers except in `utils/misc.py`, where one `import shutil` line was
added at line 27 and two comment lines at 132-133).

---

## Flags confirmed from code

Entry point for Split MNIST: `mnist/train_splitMNIST.py` (`run()` at line 851, `main` at 989-990).
The scripts must be started **from inside `mnist/`** (`python train_splitMNIST.py ...`): line 36
`import __init__` loads `mnist/__init__.py`, which inserts `..` into `sys.path` only if the
current directory's basename is `mnist`; and the paper defaults set `data_dir = '../datasets'`
relative to the cwd (`mnist/train_args_default.py:77`).

### Argument definitions

| Flag | Defined at | Default | Notes |
|---|---|---|---|
| `--cl_scenario {1,2,3}` | `utils/cli_args.py:717-724` (via `cl_args`, `dcl_scenario=1`, line 668) | 1 | 1 = task-incremental, 2 = domain-incremental, 3 = class-incremental |
| `--infer_task_id` | `mnist/replay/train_args_replay.py:314-317` | False | help text: "This is HNET+TIR else HNET+R" |
| `--infer_with_entropy` | `mnist/train_args.py:152-156` | False | "Infer the task id by choosing the model with lowest entropy" |
| `--dont_set_default` | `mnist/train_args.py:113-115` | False | see below |
| `--random_seed N` | `utils/cli_args.py:522-523` | 42 | |
| `--n_iter N` | `utils/cli_args.py:617-619` (`dn_iter=2000` from `mnist/replay/train_args_replay.py:58-59`) | 2000 | iterations **per task**; overridden by the paper defaults (see below) |
| `--epochs N` | `utils/cli_args.py:621-623` | -1 | if > 0 it takes precedence over `n_iter` (`train_splitMNIST.py:611-616`) and is *not* overridden by the paper defaults |
| `--num_tasks N` | `utils/cli_args.py:739-741` | 5 | max 5 for Split MNIST (`train_args.py:98-100`) |
| `--out_dir DIR` | `utils/cli_args.py:492-493` (`dout_dir` from `train_args_replay.py:52-53`) | `./out_split/run_<timestamp>` | if the folder exists the script asks interactively whether to delete it (`mnist/train_utils.py:81-86`) |
| `--no_cuda` | `utils/cli_args.py:498-499` | False | CUDA is auto-detected otherwise (`mnist/train_utils.py:101-104`) |
| `--data_dir DIR` | `mnist/replay/train_args_replay.py:163-164` | `../data/` | overridden to `../datasets` by the paper defaults |
| `--replay_method` | `train_args_replay.py:311-313` | `vae` | GAN variant "not tested" (README) |

### What `--dont_set_default` does

`train_splitMNIST.py:872-873`: `if not config.dont_set_default: config = _set_default(config)`.
`_set_default` (`mnist/train_args_default.py:32-58`, Split-MNIST part `60-108`) **unconditionally
overwrites** the parsed arguments with the paper values:

- `latent_dim=100`, `conditional_replay=True`, `fake_data_full_range=True`, `show_plots=True`,
  `train_class_embeddings=True` (lines 40-44);
- `enc/dec/class_fc_arch='400,400'`, all learning rates `0.001`, **`n_iter=2000`**, `batch_size=128`,
  **`data_dir='../datasets'`**, `num_tasks=5`, `padding=0`, `no_lookahead=False` (lines 70-80);
- replay hypernet: `rp_temb_size=96`, `rp_emb_size=96`, `rp_hnet_act='elu'`, `rp_hyper_chunks=50000`,
  `rp_hnet_arch='10,10'`, `rp_beta=0.01` (83-88);
- classifier hypernet: `class_temb_size=96`, `class_emb_size=96`, `class_hnet_act='relu'`,
  `class_hyper_chunks=42000`, `class_hnet_arch='10,10'`, `class_beta=0.01` (91-96);
- `infer_output_head = (cl_scenario == 3 and infer_task_id)` (51-53);
- if `infer_task_id` (HNET+TIR/ENT): `hard_targets=True`, `dec_fc_arch='50,150'` (99-101);
  else (HNET+R): `hard_targets=False`, `dec_fc_arch='250,350'` (104-106).

Consequence: **without `--dont_set_default`, `--n_iter`, `--data_dir`, `--batch_size`, the
learning rates, `--num_tasks`, `--show_plots`, the hypernet sizes etc. given on the command line
are silently ignored.** Only `--cl_scenario`, `--infer_task_id`, `--infer_with_entropy`,
`--random_seed`, `--out_dir`, `--no_cuda`, `--epochs`, `--test_batch_size`, `--soft_temp` (and a
few others not touched by `_set_default`) take effect. With `--dont_set_default` the plain argparse
defaults apply, which differ from the paper in several places (e.g. `train_class_embeddings`
defaults to False (`train_args.py:136-137`), so the task embeddings would *not* be trained;
`show_plots` False; `infer_output_head` False; `data_dir='../data/'`). We verified that
`--dont_set_default --n_iter 20` really runs 20 iterations per task (7.5 s wall, see below).

### Which flags give which row of Table 1 (Split MNIST)

Method selection happens in `run()`:

- `train_splitMNIST.py:916-919`: `train_rp = not (upper_bound or (infer_task_id and cl_scenario == 1))`
  — a replay model (VAE whose decoder is produced by a regularised hypernetwork) is built and
  trained **unless** we are in CL1 with `--infer_task_id`.
- `train_splitMNIST.py:933-951`: a separate **task-inference network** is built and trained
  (`training_task_infer=True`, plain MLP with `num_tasks` outputs, `mnist/train_utils.py:199-210`)
  only if `infer_task_id and cl_scenario != 1 and not infer_with_entropy`.
- `train_splitMNIST.py:952-959`: otherwise no inference net; with `--infer_with_entropy`
  `trained_replay_model=True`, which also **skips training the VAE** (`train_splitMNIST.py:838-847`,
  guard at 841) and the embedding-plot setup (812-816).
- `train_splitMNIST.py:961-964`: **`training_with_hnet = infer_task_id`** — the final classifier
  gets its weights from a task-conditioned hypernetwork iff `--infer_task_id` is set
  (`mnist/train_utils.py:215-218, 231-248`; otherwise a plain MLP with its own weights, 249-253).

Therefore:

| Table-1 row | Command (inside `mnist/`) | Evidence |
|---|---|---|
| **HNET+R** (default when no flags are given) CL*i* | `python train_splitMNIST.py --cl_scenario i` | `infer_task_id=False` → `training_with_hnet=False` (961-964): classifier is a plain MLP; `train_rp=True` (916-919): VAE trained after every task with the hnet-protected decoder (`train_vae_one_t`, 846; `mnist/replay/train_replay.py`); classifier loss = real-data loss + replayed-data loss (`train_splitMNIST.py:709-712`, `get_fake_data_loss` 382-540, soft targets since `hard_targets=False`, `train_args_default.py:105`). README calls this "chosen by default". |
| **HNET+TIR** CL2/CL3 | `python train_splitMNIST.py --infer_task_id --cl_scenario {2,3}` | 933-951: inference MLP trained on replayed data of previous tasks + real data of the current task (class/task-incremental, 655-659); at test time it predicts the task id (264-272), which selects the hypernet embedding (307-309) and, in CL3, the output head (297-298, `infer_output_head`, `train_args_default.py:51-53`). `hard_targets=True`, `dec_fc_arch='50,150'` (`train_args_default.py:99-101`). |
| **HNET+ENT** CL2/CL3 | `python train_splitMNIST.py --infer_task_id --infer_with_entropy --cl_scenario {2,3}` | `--infer_with_entropy` **requires** `--infer_task_id`: `assert(config.infer_task_id == True)` at 882-883 (and `infer_output_head` requires it too, 875-876). No inference net (933-934 false → 952-959); the replay networks are still *constructed* (`train_rp=True` → `replay_model(config, True)`, `train_replay.py:497-511`) but never trained or used. Test (`test()` 119-380): batch size forced to 1 (183-185); for every sample the hypernet is evaluated for every task embedding `e` (283-293), the softmax entropy of the corresponding head is computed (CL2: single head `[0, od]`, CL3: head `e`; 286-291, temperature `--soft_temp`, default 1) and `inf_task_id = argmin(entropies)` (294). CL2: prediction from the inferred embedding on the shared head (307-319). CL3: `infer_output_head=True` → prediction from the inferred embedding on the inferred head, offset by `inf_task_id*od` (297-298, 320-334), accuracy against the argmax of the full 10-way one-hot target (346-350) — i.e. a sample is correct only if the task is inferred correctly *and* the within-head prediction is right. |
| **HNET+ENT / HNET+TIR CL1** | `python train_splitMNIST.py --infer_task_id --cl_scenario 1` | 916-917: `train_rp=False` → `replay_model(config, False)` returns `None` networks (`train_replay.py:497-504`), no VAE training (838-847), no inference net (933-934). This is just the task-conditioned hypernetwork + regulariser (`train_class_one_t` 542-783: hnet forward with the true task id, 684-690; regulariser `hreg.calc_fix_target_reg` with the look-ahead `dTheta`, 719-730) tested **with the given task id**: `test()` 263 and 299-302 (`inf_task_id = t`, head `[t*od, t*od+od]`, 236-239). Adding `--infer_with_entropy` in CL1 is allowed but does not change the model or the accuracy; it only sets the test batch size to 1 (183-185) and `trained_replay_model` (956-957), both without effect in CL1. The paper's Table 1 accordingly reports the same CL1 number for HNET+TIR and HNET+ENT, and the README says "For cl scenario 1 we do not need to infer the task id." |

The authors' own sweep for the table, `mnist/hp_search_splitMNIST.py:43-51`, is exactly this grid:
`experiment=splitMNIST`, `cl_scenario∈{1,2,3}`, `infer_task_id∈{True,False}`,
`infer_with_entropy∈{False,True}`, `dont_set_default=False`, `random_seed∈{1..20}` (n = 20 as in
the paper), with the condition at 80-82 that `infer_with_entropy=True` in CL2/3 forces
`infer_task_id=True`.

### How the test accuracy is reported

- `test()` (`train_splitMNIST.py:119-380`) is called once per task right after that task was
  learned (`train_tasks`, 833-836 → `during_accs`) and once over all tasks at the very end (982).
  For each task `t` it runs over the task's full test set (`dhandler.num_test_samples`, ~2000
  images per Split-MNIST task), prints `Accuracy of task: t % ...` (355) and sets
  `config.acc_mean = overall_acc / config.num_tasks` (373-374), the **unweighted mean over the 5
  tasks** of the per-task test accuracy (in %).
- `_save_performance_summary` (66-117) then writes **`<out_dir>/performance_overview.txt`**
  (file name `_SUMMARY_FILENAME` in `mnist/hp_search_splitMNIST.py:117`, keys from
  `_SUMMARY_KEYWORDS` 121-138), one `key value` pair per line:
  - **`acc_after_mean`** (line 88) — the final task-averaged test accuracy after training on all
    tasks. **This is the number in Table 1.**
  - `acc_after_list` — the per-task accuracies (written as `tensor(99.95) tensor(...) ...`
    because of the `'%s'` fallback at 116-117);
  - `acc_during_mean` / `acc_during_list` — each task's accuracy measured immediately after it was
    learned (89, 87);
  - `acc_task_infer_mean` / `overall_task_infer_accuracy_list` — task-inference accuracy. Only
    meaningful for TIR/ENT in CL2/3; in CL1 the code adds 1 **per batch** (301) and divides by the
    number of samples (360), so the ~0.8 printed there is meaningless;
  - `num_train_iter`, parameter counts and compression ratios (90-95, 108-110).
- There is no CSV/JSON: the full `argparse` config is pickled to `<out_dir>/config.pickle`
  (`mnist/train_utils.py:97-98`) and TensorBoard scalars/figures go to `<out_dir>/summary/`
  (110-113). Stdout has the same numbers (`Overall mean acc:` at 369).

### Random seed

`--random_seed` (default 42) is applied in `mnist/train_utils.py:72-78`: `torch.manual_seed`,
`torch.cuda.manual_seed_all`, `np.random.seed`, `random.seed`, plus
`cudnn.deterministic=True`, `cudnn.benchmark=False`. There is no separate data seed for Split
MNIST (`--data_random_seed` exists only for permuted MNIST, `utils/cli_args.py:516-521`); the
task split is fixed `[0,1],[2,3],[4,5],[6,7],[8,9]` (`data/special/split_mnist.py:33-39`).
Repeating a seed on the same machine reproduces the result exactly (checked: two CL3 seed-1 runs
gave identical `acc_after_mean`).

### Iterations and run time

Defaults (paper): 5 tasks × 2000 iterations × batch 128 (`train_args_default.py:75-78`), Adam
lr 1e-3 for hypernet weights and task embeddings (`train_splitMNIST.py:570-574`). The classifier
hypernet has 465,672 trainable parameters for a 478,410-parameter target MLP (compression ratio
0.97, printed at start-up). Measured wall-clock on an Apple M4 (CPU, torch 2.15, `--no_cuda`):
see "Runs performed" below (≈2.3 min for CL1, ≈4.1 min for CL2/CL3, where the extra time is the
per-sample, per-embedding entropy evaluation of 10k test images). A `--dont_set_default
--n_iter 20` run takes 7.5 s.

### Differences between README and code worth knowing

- `mnist/README.rst` says HNET+ENT is used with `--infer_task_id --infer_with_entropy --cl_scenario i`,
  `i ∈ {2,3}`; the code additionally accepts (and ignores, for the numbers) the entropy flag in CL1.
- The README's "`python train_splitMNIST.py --cl_scenario 2`" example (CL2 section) is an HNET+R run,
  not HNET+ENT.
- The README says "By default, all hyperparameters to reproduce the results in the paper are set";
  it does not mention that this also overrides `--n_iter`, `--data_dir`, etc.
- The hp-search grid includes `infer_with_entropy=True` together with `infer_task_id=False` for
  CL1; such a run fails the assertion at 882-883 — those grid points simply crash and are ignored
  by the authors' post-processing.

---

## Edits (port to Python 3.13 / torch 2.15 / numpy 2)

Each entry: file, line(s), what, why, and whether it can change behaviour.

1. **`data/dataset.py:348, 371, 399`** — `np.fromiter(..., np.int, ...)` → `np.fromiter(..., int, ...)`.
   Why: `np.int` alias was removed in NumPy 1.24 (`AttributeError`). `np.int` *was* the builtin
   `int`, so this is semantically identical. No behaviour change.
2. **`data/special/split_mnist.py:187`** — `dtype=np.bool` → `dtype=bool`. Why: same (alias
   removed in NumPy 1.24; `np.bool` was the builtin `bool`). No behaviour change.
3. **`data/mnist_data.py:66`** — `_DOWNLOAD_PATH = 'http://yann.lecun.com/exdb/mnist/'` →
   `'https://ossci-datasets.s3.amazonaws.com/mnist/'`. Why: the original URL returns HTTP 404
   (checked 2026-11-13), so the first run cannot download MNIST. The replacement is the mirror
   `torchvision.datasets.MNIST` uses; it serves the identical four IDX `.gz` files, which the
   unchanged parser reads. No behaviour change.
4. **`utils/misc.py:27`** (new line `import shutil`) and **`utils/misc.py:132-136`** in
   `configure_matplotlib_params`:
   - `'text.latex.preamble'`: list of two strings → the same two strings joined with `'\n'`.
     Why: matplotlib ≥ 3.3 requires a `str` here and raises `ValueError` on import (the function is
     called from `__init__.py` of every sub-package).
   - `'text.usetex': True` → `shutil.which('latex') is not None`. Why: with the paper defaults
     `show_plots=True`, the training loop renders a figure of the real training batch to
     TensorBoard every 100 iterations (`train_splitMNIST.py:644-647`, `mnist/plotting.py`), and with
     `usetex=True` matplotlib shells out to `latex`, which is not installed here (nor on Colab) and
     would abort the run. (The authors hit the same problem: `hp_search_splitMNIST.py:49` "FIXME this
     is due to latex error on leonhard cluster".)
   Both changes affect only the typesetting of diagnostic figures. **No effect on training, data,
   or evaluation.**

Nothing else in the source was modified. In particular we did **not** touch
`utils/optim_step.py:291,296` (`Tensor.add_(scalar, tensor)` / `addcmul_(scalar, t, t)` legacy
overloads used by the Adam look-ahead `calc_delta_theta`): on torch 2.15 they still work and only
emit a `UserWarning`; the arithmetic is unchanged.

### Dependencies added to `.venv` (no global installs)

- `tensorboardX` 2.6.5 (+ `protobuf` 7.36.2): imported by `mnist/train_utils.py:34-35` for the
  summary writer. The code's version guard (`train_utils.py:110-113`) handles the `logdir` kwarg.
- `scikit-learn` 1.9.1: `data/dataset.py:60` imports `OneHotEncoder` (used with
  `categories=[range(n)]`, 725-731, a signature that still exists).
- `nbformat` (only to validate the Colab notebook).

Everything else (torch 2.15.0, torchvision 0.29.2, numpy 2.5.4, matplotlib 3.11.2, scipy, pandas)
was already present.

### Possible torch-version-dependent behaviour (not caused by our edits)

- `train_splitMNIST.py:290-294` computes `-sum(p * log p)` for the softmax of a 2-way head. When a
  probability underflows to exactly 0 (logit gap ≳ 104 in float32) the entropy is `NaN`.
  `torch.argmin` propagates NaN in torch 2.x (a NaN entry is returned as the minimum); we could not
  check what torch 1.4.0 does on the same input. We instrumented a CL3 seed-1 run (monkey-patching
  `torch.argmin` from a driver script outside the source tree) to count how often this happens:
  **never** (0 of 20,000 entropy vectors contained a NaN), so this cannot explain any CL3 gap.
- Different torch versions draw different random numbers for the same seed in some ops and use
  different kernels, so per-seed numbers are not expected to match the authors' per-seed numbers
  (which are not published anyway); only the distribution over seeds is comparable.

---

## Runs performed (2026-11-13, Apple M4, CPU, `--no_cuda`, paper defaults)

All runs started from `third_party/hypercl/mnist/` with `../../../.venv/bin/python`; outputs in
`third_party/hypercl/out/<name>/performance_overview.txt` (git-ignored). MNIST was downloaded once
to `third_party/hypercl/datasets/MNIST/` (4 `.gz` files + a 445 MB pickle cache).

| Name | Command | Wall time | `acc_after_mean` | `acc_task_infer_mean` | Paper (n=20) |
|---|---|---|---|---|---|
| `smoke_cl1_s1` | `train_splitMNIST.py --no_cuda --infer_task_id --cl_scenario 1 --random_seed 1 --out_dir ../out/smoke_cl1_s1` (also had `--n_iter 20`, which is ignored, see above) | 138 s | **99.79** (per task 99.95 / 99.66 / 100.0 / 99.85 / 99.50) | n/a | 99.79 ± 0.01 |
| `smoke_cl2_s1` | `... --infer_task_id --infer_with_entropy --cl_scenario 2 --random_seed 1` | 249 s (2 runs in parallel) | **85.78** (86.00 / 94.17 / 90.45 / 90.48 / 67.78) | 66.57 | 87.01 ± 0.47 |
| `smoke_cl3_s1` | `... --infer_task_id --infer_with_entropy --cl_scenario 3 --random_seed 1` | 246 s (2 runs in parallel) | **56.57** (86.38 / 62.29 / 75.99 / 35.90 / 22.29) | 56.57 | 69.48 ± 0.80 |
| `smoke_dsd_cl1` | `... --dont_set_default --infer_task_id --cl_scenario 1 --n_iter 20 --random_seed 1 --data_dir ../datasets` | 7.5 s | 97.63 (20 iterations/task, embeddings untrained; sanity check only) | n/a | — |
| `smoke_cl3_s2` | as `smoke_cl3_s1` with `--random_seed 2` | 543 s (4 runs in parallel) | **65.14** (94.23 / 74.98 / 55.28 / 68.73 / 32.48) | 65.14 | 69.48 ± 0.80 |
| `smoke_cl3_s3` | as `smoke_cl3_s1` with `--random_seed 3` | 538 s (4 runs in parallel) | **65.61** (87.61 / 84.82 / 64.19 / 61.18 / 30.26) | 65.61 | 69.48 ± 0.80 |
| `smoke_cl2_s2` | as `smoke_cl2_s1` with `--random_seed 2` | 540 s (4 runs in parallel) | **86.98** (98.87 / 93.19 / 78.98 / 91.54 / 72.31) | 65.30 | 87.01 ± 0.47 |
| `diag_cl3_s1` | CL3 seed 1 again, via the NaN-counting driver (scratch script, source untouched) | ~9 min (4 in parallel) | **56.57** (identical to `smoke_cl3_s1`, bit-for-bit `56.570564`) | 56.57 | — |

Summary of what we have so far (seed values, mean ± SEM over our seeds vs. the paper):

| Scenario | Our seeds (`acc_after_mean`) | Ours | Paper (n = 20) |
|---|---|---|---|
| CL1 | 99.79 (seed 1) | 99.79 (n = 1) | 99.79 ± 0.01 |
| CL2 | 85.78, 86.98 (seeds 1-2) | 86.38 ± 0.60 (n = 2) | 87.01 ± 0.47 (std ≈ 2.1) |
| CL3 | 56.57, 65.14, 65.61 (seeds 1-3) | 62.44 ± 2.94 (n = 3) | 69.48 ± 0.80 (std ≈ 3.6) |

CL1 and CL2 are consistent with the paper. CL3 is lower: seeds 2-3 are about one paper-std below
the paper mean, seed 1 is ~3.6 paper-std below. With n = 3 this is suggestive, not conclusive; the
Colab notebook (10 seeds, optionally in the original torch 1.4.0 environment) is the way to settle
whether this is seed noise or a torch-version effect. The NaN-entropy hypothesis is **ruled out**:
in `diag_cl3_s1` all 20,000 entropy vectors passed to `torch.argmin` (10k during-training tests +
10k final) were NaN-free. In CL3 every error is a task-inference error (`acc_after_mean ==
acc_task_infer_mean`), i.e. the within-head classification is essentially perfect and the gap is
entirely in the entropy-based task inference, whose accuracy on later tasks (tasks 3-4: 22-36 %)
is poor in our runs.

Extrapolation for the full experiment on this machine (sequential): 10 seeds × (138 + 249 + 246) s
≈ 6,300 s ≈ **1.8 h**; four runs in parallel on the 10-core M4 took ~540 s each (≈ 2.25 min of wall
time per run), so 30 runs ≈ **70 min** with 4-way parallelism. For the paper's 20 seeds: ≈ 3.5 h
sequential / ≈ 2.3 h with 4 in parallel. On a Colab T4 the hypernet forward
passes are faster but the CL2/CL3 test loop (batch size 1, 10k images × 5 embeddings) is
latency-bound; expect ~1–2 min per run, i.e. ~1 h for 30 runs.
