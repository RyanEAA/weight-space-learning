# Weight-space programming vs. catastrophic forgetting

**Advanced Deep Learning, final project (Texas State University, Fall 2026). Ryan Aparicio and Kory.**
Report and code due 2026-12-01; presentation 2026-12-02.

Can a frontier LLM reduce catastrophic forgetting by **reading and editing a neural
network's weights directly**, with no gradient descent, no code execution and no access to the
test set? This repository is a small, fully reproducible continual-learning benchmark
(van de Ven, Tuytelaars & Tolias 2022; Wang et al. 2024 review) in which the "learner" at a task
boundary is either a classical method (EWC, SI, LwF, replay, A-GEM), a task-conditioned
hypernetwork (HNET+ENT, von Oswald et al. 2020, run with the authors' code), a weight-space
baseline given the same information as the LLM, a budget-matched gradient-free search, or
Claude Opus 5.5 acting through a strictly read/write tool harness.

**Main setting:** MNIST-1D (Greydanus & Kobak 2020; 40-point signals, generated procedurally from
the seed), a 2,986-parameter strided 1-D CNN, two tasks (digits 0-4, then 5-9),
class-incremental, **Merge** protocol: the editor receives W_A (trained on 0-4), W_B (W_A
fine-tuned on 5-9, which has forgotten 0-4) and 10 probe examples per class, and must return one
network that is good on all ten digits. Everything is small on purpose: the whole network fits in
a prompt and every edit is inspectable. A 49 → 32 → 10 MLP on 7×7 MNIST (`arch: mlp`) remains
available for the earlier Split / Permuted MNIST sweeps.

**Headline result** (details in "Results" below): the LLM with 25 forward passes reaches 0.449
all-digit accuracy on the main setting, below naive W_B (0.470) and far below HNET+ENT (0.708)
and joint training (0.882); when task B trains only the last layers (partial-freezing regimes) it
becomes competitive with the best training-free calibration methods (0.542 vs 0.502, 0.504 vs
0.518) but not better; given a numpy sandbox it writes its own training code and reaches 0.670.
The pre-registered decision rules and the negative outcome are recorded below, unchanged.

**Agent SDK version of the agent:** [`agent_sdk/README.md`](agent_sdk/README.md) covers the same
harness tools, prompt and rules on the Claude Agent SDK (Python), with its tool design,
constraints and limitations. Status: built and verified offline (unit tests and an end-to-end mock
run); not yet evaluated live due to API cost. Its live counterpart is the Claude Code harness run
(`results/main_llm`), which uses the same `EditSession.dispatch` tool code.

## Project summary (updated 2026-12-21)

Three parts. Detailed results are in the stage reports linked here; every verdict below uses
the pre-registered rules, judged on paired differences over seeds 0–2 (95 % t-interval, t = 4.30).
With 3 seeds a criterion that is not met is not evidence of no effect.

**1. Course project (MNIST-1D, 3k CNN, Merge; Nov 2026).** LLM weight editing did not beat simple
baselines. Opus 5.5 with 25 forward passes reached 0.449 all-digit accuracy, below naive W_B (0.472),
and the pre-registered rule (beat CMA-ES and the best output-layer fix by 5 points) was not met at
any budget. Under partial freezing it was competitive with the best training-free methods but not
clearly better. Details: "Results" below, `report_assets/canonical_merge_table.md`,
`report_assets/regime_table.md`, `report_assets/failure_analysis.md`.

**2. Extension: architectures × datasets, merge and LLM in the loop (Dec 2026).** Four datasets
(MNIST-1D, sklearn Digits, Synthetic, Fashion-MNIST 14×14) × {MLP, CNN} under 25k weights; Opus 5.5,
K = 25, three freezing regimes, plus the in-the-loop controller on the MLP cells.

| part | status | result | report |
|---|---|---|---|
| Stage 3: non-LLM baselines, 8 cells × 3 regimes + loop controllers | done | — | `results/ext_arch_datasets/stage5/stage4_5_report.md` (baseline section) |
| Stages 4–5: MNIST-1D MLP (below 0.92) | done | merge full, last and loop **not met**; head **met** with a margin far inside the CI (+0.002 ± 0.069) | `results/ext_arch_datasets/stage5/stage4_5_report.md` |
| Stage 6: Digits MLP / CNN | done | merge **met** in all 6 cell × regime pairs (full regime +0.28 to +0.34 over CMA-ES and Weight Aligning); loop **met** on the mean, CI includes 0 | `results/ext_arch_datasets/stage6/stage6_report.md` |
| Stage 6: Synthetic MLP / CNN | done | MLP: full and last **not met**, head met (CI includes 0), loop **not met**. CNN (below 0.92): all three regimes met (last with CI excluding 0) | same |
| Stage 6: MNIST-1D CNN | done | full **not met**; last and head met (head +0.049 ± 0.019) | same |
| Stage 6: Fashion MLP (below 0.92) | merge done (one episode over cap, kept); loop **not run: budget / plan limits** | full met on the mean (CI includes 0, includes the over-cap episode); last **not met**; head met (CI includes 0) | same |
| Stage 6: Fashion CNN (below 0.92) | **not run: budget / plan limits** (held 2026-12-20) | — | — |
| Architecture criterion (Amendment 1: MLP helps in ≥ 2 of 3 of Digits / Synthetic / Fashion) | judged on Digits and Synthetic | **not met**: the CNN gained more over the best training-free baseline in both, so 2 of 3 is out of reach without Fashion CNN | same |

In plain terms:

- **LLM editing met the full-network gate on Digits, but only matched the strongest simple
  baseline (the probe-fitted head).** The paired difference to that head is +0.05 (MLP) and +0.19
  (CNN), with both CIs including zero.
- **The architecture criterion was not met: the CNN gained more than the MLP** (MLP − CNN gain
  −0.136 on Digits, −0.084 on Synthetic).

Opus's clearest gains are on Digits in the full regime (+0.28 to +0.34 over the pre-registered
comparators, CIs excluding zero; against the strongest training-free baseline, a probe-fitted
head, +0.05 for the MLP and +0.19 for the CNN, CIs including zero). In the full regime it does not
beat the training-free baselines on Synthetic MLP, MNIST-1D (MLP or CNN) or Fashion MLP. Cost so far (nominal $ = API list price of the
tokens, billed to a plan): stages 4–5 $102.40, stage 6 $218.92 of the $680 limit (11.6 h; includes $3.44 for
episodes cut off by the plan's session limit and re-run).

**3. Diffusion replay (A) and a hypernetwork-conditioned diffusion model (B), Split MNIST (Dec 2026).**
No LLM. All four pre-registered criteria are **not met**: B1 generator forgetting +8.0 ± 9.4
(B-reg − A-diff task-1 sample accuracy; positive in all three seeds), B2 +13.5 ± 57.2 over
HNET+ENT, B3 +5.5 ± 51.5 replay, embedding-only claim −56.3 ± 36.7. *Note (2026-12-20, verdicts
unchanged):* B1 favoured B-reg partly because B-reg learns later tasks poorly; its sample accuracy
after task 5 falls from 94.7 % on task 1 to 16.1 % on task 5, while A-diff forgets task 1 (86.7 %)
and keeps tasks 2–5 (89–96 %).

CL3 final average accuracy (%) and stored floats, mean ± 95 % CI over seeds 0–2:

| method | CL3 | stored floats |
|---|---|---|
| Joint (reference) | 98.0 ± 0.3 | 34.5 M |
| A-per-task + diffusion-classifier rule | 97.0 ± 0.2 | 3.78 M |
| **A-VAE replay → classifier** | **93.1 ± 0.5** | 1.47 M |
| ER, 96 images / class | 87.9 ± 1.3 | 1.23 M |
| B-reg + diffusion-classifier rule | 83.2 ± 15.8 | 0.88 M |
| B-reg + B2 (generate-and-compare) | 77.0 ± 44.9 | 1.30 M |
| B-reg replay → classifier | 75.2 ± 40.3 | 1.35 M |
| A-diff replay → classifier | 69.8 ± 27.8 | 1.24 M |
| ER, 15 images / class | 65.1 ± 2.7 | 0.60 M |
| HNET+ENT (authors' hypercl) | 63.5 ± 15.7 | 0.47 M |
| A-diff + diffusion-classifier rule | 60.5 ± 12.9 | 0.76 M |
| Naive | 19.9 ± 0.1 | 0.48 M |

In plain terms:

- **B-reg + diffusion-classifier (83.2) beats both A-diff + diffusion-classifier (60.5) and
  HNET+ENT (63.5) at similar memory** (0.88 M vs 0.76 M and 0.47 M stored floats). This holds on
  the mean; the 95 % CIs are wide (about ±16) and overlap.
- **A-per-task + diffusion-classifier (97.0) and VAE replay (93.1) are higher.**

A-VAE replay is the best method below 2 M stored floats, and the most stable across seeds.
A-per-task with the diffusion-classifier rule is higher but stores 5 denoisers. The A-diff and
A-per-task diffusion-classifier rows were missing from the pre-registered runs; they were added
on 2026-12-20 (exploratory, `run_b2 --dc-only`, same n_t validation as B-reg). Per-task generator
quality and FID: `results/diffusion/stage3/stage3_report.md`; full table:
`results/diffusion/stage3/cl3_memory_table.md`; MNIST-1D (exploratory):
`results/diffusion/stage4/stage4_report.md`.

**Pre-registrations and amendments (all dated, all kept in this README unchanged):**

| date | what | section |
|---|---|---|
| 2026-11-13 | Merge decision rule (Opus vs CMA-ES and best output-layer fix, +5 points); superseded plan-v2 rule recorded | "Pre-registered decision rule" |
| 2026-11-14 | LLM-in-the-loop (Gate 4) rule; Merge pilot outcome and rule applied | "LLM in the loop", "Pilot outcome" |
| 2026-11-18 | Partial-freezing (C7) criterion | "Partial-freezing regimes" |
| 2026-12-03 | Extension criteria (full / partial regimes, architecture, loop) | "Extension (2026-12)" |
| 2026-12-04 | Extension Amendment 1: architecture criterion on 3 datasets, 3 seeds, 0.92 as reporting threshold | "Amendment 1" |
| 2026-12-04 | Diffusion criteria B1–B3 and embedding-only claim; seeds 5 → 3 | "Diffusion-based replay", "Seeds" |
| 2026-12-20 | Extension Amendment 2: Fashion per-episode cap $25 / 75 min, over-cap episode kept (caps only, no criterion) | "Amendment 2" |
| 2026-12-20 | Diffusion: dated interpretive note on B1 (verdicts unchanged) | `results/diffusion/stage3/stage3_report.md` |

## Contents

```
wsl/                      the package
  data.py                 datasets (MNIST-1D, Split/Permuted MNIST 7x7, optional CIFAR-10 features),
                          task-/domain-/class-IL scenarios, probe sets, contamination controls
  model.py                the networks as dicts of numpy arrays (+ torch mirror): cnn1d (main), mlp, mlp2
  freeze.py               partial-freezing regimes for task B (full / last / head)
  metrics.py              accuracy matrix R, ACC, BWT, FWT, forgetting measure, edit statistics, CIs
  loop.py                 "LLM in the loop" setting (check-ins during task-B training, protection maps)
  baselines/gradient.py   naive, joint, EWC, SI, LwF, experience replay, A-GEM (PyTorch)
  baselines/hypernet_hypercl.py  HNET+ENT built from the authors' hypercl code (main HNET row)
  baselines/hypernet.py   compact approximate re-implementation of HNET+ENT (secondary)
  baselines/weightspace.py naive_ws, weight averaging, interpolation (probe / ORACLE), Weight Aligning,
                          bias calibration, splice + calibrate, imprinting, random-edit control
  baselines/search.py     random search, (1+1)-ES, CMA-ES with an exact forward-pass budget
  baselines/recipe.py     scripted version of the recipe the LLM wrote in the sandbox (labelled "fits")
  llm/tools.py            the tool API the LLM uses (describe, get/set weights, stats, low-rank, blend,
                          forward_pass with budget, checkpoint/revert, submit)
  llm/prompts.py          system / user prompts, weight serialisation, one-shot reply parser
  llm/cli_backend.py      the claude-cli backend (one headless `claude -p` process per episode)
  llm/mcp_server.py       the harness as an MCP server for that backend
  llm/sandbox.py          the optional numpy-only analysis sandbox (run_python), OS + interpreter isolation
  llm/client.py           Anthropic Messages-API client (reply cache, hard caps, ledger) and the mock client
  llm/conditions.py       episode runners for C0 (one-shot), C1 (agentic, no forward passes), C2 (agentic + K passes)
  llm/estimate.py         analytic token/cost model used by --dry-run
  runner.py               one (method, scenario, seeds) run -> one CSV row
  sweep.py                YAML sweeps, resume, dry-run, cost report
  plots.py                heatmaps, ACC/BWT bars with CIs, accuracy-vs-budget curves
agent_sdk/                the same agent on the Claude Agent SDK (backend llm.backend: agent-sdk; see agent_sdk/README.md)
configs/                  one YAML per sweep (see "Running")
scripts/                  report assets, canonical tables, failure analysis, Block A drivers, checks
tests/                    fast unit tests (no network, no data download)
results/<sweep>/          runs.csv (one row per run), episodes/*.jsonl (full LLM transcripts), deltas/*.npz
                          (the LLM's saved edits, used by the random-edit controls), ledger.json
report_assets/            every table and figure of the report (committed; regenerated by scripts/)
figures/                  figures of the earlier Split / Permuted MNIST sweeps
third_party/hypercl/      von Oswald et al.'s code (Apache 2.0, LICENSE kept), ported to current PyTorch;
                          every change is listed in third_party/hypercl/CHANGES.md
notebooks/blockA_colab.ipynb  Block A in the paper's original environment (Python 3.7 / torch 1.4)
```

## Setup

Tested on macOS (Apple M4, CPU only) with Python 3.13 and torch 2.15; Python 3.11+ and any
torch ≥ 2.2 should work. Nothing needs a GPU.

```bash
git clone <this repo> && cd weight-space-learning
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                                 # 18 tests, < 10 s, no downloads
```

**Data.** Nothing has to be downloaded by hand; `data/` and `third_party/hypercl/datasets/` are
git-ignored and filled on first use.

| dataset | used by | how it is obtained |
|---|---|---|
| MNIST-1D (main setting) | every `mnist1d_*` sweep and all LLM runs | generated procedurally by the `mnist1d` package from the data seed; no download |
| MNIST (7×7, legacy MLP setting) | `baselines_split_mnist.yaml`, `baselines_other_datasets.yaml` | downloaded once through torchvision, cached as `data/mnist_7x7.npz` |
| MNIST (Block A, authors' code) | `scripts/run_blockA_local.py`, `scripts/blockA_stable_entropy.py` | downloaded by hypercl through torchvision into `third_party/hypercl/datasets/` on first run |
| CIFAR-10 features (optional) | `dataset: cifar10_feats` | torchvision CIFAR-10 + ImageNet ResNet-18, several minutes on CPU |

**LLM runs.** LLM conditions have three backends (`llm.backend` in the YAML): `mock` (no model,
for tests and dry runs), `api` (Anthropic Messages API; export `ANTHROPIC_API_KEY`, which is read
by the SDK only and never stored or logged) and `claude-cli` (the backend used for every real run
in the report: Claude Code in headless mode on a Claude subscription; needs the `claude` CLI
installed and logged in, see "The claude-cli backend and its isolation" below). No key or
credential is stored anywhere in this repository.

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # api backend only
claude --version                          # claude-cli backend: 2.1.292 was used
```

## Results

Every number in the report comes from a file in `report_assets/`, regenerated by
`python scripts/make_report_assets.py` and `python scripts/canonical_table.py --seeds 0 1 2`
from the `results/<sweep>/runs.csv` files that are committed here.

| what | file |
|---|---|
| **Canonical Merge table** (every method on the same three seeds; the comparison the report is built on) | `report_assets/canonical_merge_table.md` (+ `.csv`), per seed in `canonical_per_seed.md` |
| Full Merge table (all seeds, every condition incl. sandbox and informed-prompt rows, forward-pass accounting) | `report_assets/merge_table.md` (+ `.csv`) |
| Partial-freezing regimes (full / last / head) with the C7 outcome and the pre-registered verdict | `report_assets/regime_table.md`, `fig_regimes.png` |
| Old-vs-new accuracy of every method and seed, with the W_A → W_B interpolation path | `report_assets/fig_old_vs_new.png` |
| Block A: HNET+ENT on Split MNIST vs. the paper's Table 1 (authors' code, NaN-free entropy, our re-implementation) | `report_assets/blockA_table.md` |
| Input-permutation control, accuracy vs forward-pass budget, in-the-loop forgetting curve | `fig_controls.png`, `fig_budget.png`, `fig_loop_curve.png`, `loop_table.md`, `loop_notes.md` |
| What the LLM actually did, episode by episode (edits, assumptions, where it went wrong) | `report_assets/failure_analysis.md` (+ `.csv`), `llm_examples.md` |
| Exactly what the model receives in each condition (prompts, tool schemas, data reach) | `report_assets/llm_prompts.md`, `sandbox_instructions.md` |
| Settings, model sizing, harness rules, HNET entropy caveat, random-edit control | `report_assets/methods_notes.md` |
| Cost and wall time of every LLM condition (nominal $ = API list price of the tokens used) | `report_assets/cost_table.md` |
| Isolation checks of the claude-cli backend and of the sandbox | `report_assets/isolation_check.md`, `isolation_check_sandbox.md` |
| Sanity checks of the Merge setting, splice + calibrate check | `report_assets/checks_merge.md`, `splice_check.md` |

Headline numbers (all-digit test accuracy, mean ± 95 % t-interval; canonical seeds ds0-2 unless
stated): joint 0.879 ± 0.077; HNET+ENT with the authors' code 0.718 ± 0.041 (10 seeds: 0.708 ±
0.016; 0.744 ± 0.019 with a NaN-free entropy, reported as a labelled second row); ER 0.589 ±
0.075; naive W_B 0.472 ± 0.024; Opus K=25 (harness only) 0.449 ± 0.114; Opus K=10 + numpy sandbox
0.670 (one seed, it writes its own training code); scripted version of that recipe 0.688 ± 0.027.
Under the partial-freezing regimes Opus K=25 reaches 0.542 (last; +0.040 ± 0.160 vs CMA-ES,
criterion met) and 0.504 (head; −0.014 ± 0.174 vs bias calibration, criterion not met); the
matched random-edit control is 0.17. Every episode transcript is in `results/<sweep>/episodes/`.

## Protocol

**Benchmarks.** Split MNIST (5 tasks × 2 classes; task-, domain- and class-IL),
Permuted MNIST (5 tasks, domain-IL), MNIST-1D (5 tasks, 40 inputs, procedurally
generated = low contamination), optional Split CIFAR-10 on frozen ResNet-18 features
with only the MLP head editable. Inputs are standardised to zero mean / unit variance
(one global scalar each); with raw `[0,1]` pixels a 49-32-10 ReLU net loses about two
thirds of its hidden units under sequential fine-tuning, which would confound every
weight-space comparison. Width is configurable (`width: 16 | 32 | 64`).

**Metrics** (all in `wsl/metrics.py`): the full accuracy matrix `R[i, j]` (test
accuracy on task *j* after task *i*), average accuracy ACC, backward transfer BWT
(Lopez-Paz & Ranzato 2017), forward transfer FWT (relative to a random-init model), and
the forgetting measure FM (Chaudhry et al. 2018). For every edit: fraction of weights
changed, relative weight change, tokens (uncached / cache write / cache read / output),
tool calls, forward passes, wall-clock time and cost. Five paired seeds per setting
(data seed and model seed are separate streams); tables report mean ± 95 % t-interval.

**Task boundary for the weight-space family.** After task *t−1* the learner has `old`.
In **merge** mode the harness fine-tunes `old` on task *t* with plain SGD to get `new`
(accurate on task *t*, forgot the rest) and the method must combine them; the LLM's
working model starts as a copy of `new`. In **extend** mode there is no fine-tuning: the
method receives `old` plus *k* labelled examples per new class and must add the new
classes itself (the setting of weight imprinting). Both modes share the same probe set.

**Probe set.** `k_examples` per class of the new task (the "examples shown") plus
`probe_old_per_class` (default 10) retained examples per old class, i.e. exactly the
buffer an experience-replay baseline keeps. All probes come from the training split;
the test set is never reachable by any tool. Probe fitness is *task-balanced*
accuracy (mean over tasks), because the final metric weights tasks equally and the
probe set does not.

**Baselines.**

| family | methods | information used |
|---|---|---|
| gradient (lower/upper bounds) | `naive`, `joint` | full task data |
| regularisation / distillation | `ewc`, `si`, `lwf` | full task data |
| replay | `er`, `agem` (10 examples per class) | full task data + buffer |
| weight-space, information-matched | `average`, `interp_probe`, `imprint`, `naive_ws` | `old`, `new`, probe set |
| oracle | `interp_oracle` | **test sets** (upper bound for interpolation; marked as oracle) |
| budget-matched search | `random_search`, `es_1p1`, `cma_es` | probe set, exactly *K* forward passes |
| control | `random_edit` | a random edit with the LLM edit's sparsity and magnitude |

**LLM conditions** (`method: llm`, `llm.condition`):

* **C0** one-shot: all weights (working + references) as text in one prompt, one reply,
  no tools; the reply's last ```` ```json ```` block is applied (sparse `edits` or full layers).
* **C1** agentic, read/write only: tool loop with `describe_model`, `get_weights`,
  `weight_stats`, `set_weights`, `add_low_rank`, `blend_weights`, `checkpoint`/`revert`,
  `submit`; no way to run the network.
* **C2** agentic + forward passes: C1 plus `forward_pass` on the probe set with a budget
  *K* ∈ {10, 25, 50}; a call costs one unit regardless of how many probes it covers (the same
  accounting as one fitness evaluation of the search baselines) and is refused when exhausted.

Every condition is crossed with `k_examples` ∈ {0, 5, 20} and the controls below.
`blend_weights` (interpolate a slice towards a reference) is a convenience added to the
specified API; it is pure read/write and can be disabled with `llm.allow_blend: false`.

**Contamination / validity controls.** `input_perm_control: true` applies a fixed secret
permutation to the input features (prior knowledge of digit shapes becomes useless);
`hidden_shuffle: true` permutes the hidden units (and the matching rows of `W2`) before
the weights are shown, a function-preserving change that should not hurt a model that
truly reads weights; MNIST-1D is procedurally generated. No tool computes gradients,
runs an optimiser or executes code.

## Main setting of the report: MNIST-1D, 3k 1-D CNN, two-task Merge

The report's main experiment (`configs/mnist1d_cnn_*.yaml`) uses MNIST-1D (40-point signals,
procedurally generated per data seed) and a **2,986-parameter strided 1-D CNN**
(`arch: cnn1d`: three Conv1d layers 1→16→16→16 with kernels 5/5/3 and stride 2, ReLU, linear
head 80→10; joint-training test accuracy 0.86-0.88). Two tasks, digits 0-4 then 5-9,
class-incremental (one 10-way head, no task identity at test time). **Merge:** W_A is trained on
0-4, W_B is W_A fine-tuned on 5-9 only (it has forgotten 0-4); every method receives W_A, W_B and
a probe set of 10 training examples per class (100 examples) and must return one network that is
good on all ten digits. **Extend** (W_A only) is optional and not part of the main results. The
previous 49-32-10 MLP on 7×7 MNIST remains available (`arch: mlp`) and all earlier sweeps still run.

The 1-D CNN was chosen from a sizing sweep (see `report_assets/methods_notes.md`): within the
3-5k-parameter band the instructor asked for, the strided design reaches 0.86 joint accuracy;
the conv kernels are shown to the LLM as 2-D matrices (row = output channel, column =
input channel × tap) so every tool works unchanged.

## The claude-cli backend and its isolation

`llm.backend: claude-cli` runs each editing episode as one `claude -p` process
(`wsl/llm/cli_backend.py`) that talks to the weight harness through an MCP server
(`wsl/llm/mcp_server.py`, same tool names and JSON schemas as the API backend). Flags, with
their meaning from the Claude Code CLI reference (https://code.claude.com/docs/en/cli-reference,
https://code.claude.com/docs/en/headless, https://code.claude.com/docs/en/mcp; checked 2026-11-13,
CLI 2.1.292):

| flag | effect |
|---|---|
| fresh empty temp dir as cwd | no project files, no CLAUDE.md, no `.mcp.json` to pick up |
| `--tools ""` | removes every built-in tool (Bash, Read, Write, Edit, Glob, Grep, WebFetch, WebSearch, Agent, …) from the model's tool list |
| `--strict-mcp-config --mcp-config mcp.json` | load only the MCP servers in the given file and ignore every other configured server |
| `--allowedTools "mcp__wsl__*"` and `--permission-prompts none` | pre-approve the harness tools; anything else that would prompt is denied |
| `--setting-sources project` | read settings only from the (empty) project scope: no user-level hooks, MCP servers or memory (`""` is not accepted by the CLI) |
| `--system-prompt …` | replaces Claude Code's default system prompt with the experiment's |
| `--no-session-persistence` | nothing is written to `~/.claude/projects` |
| `--output-format stream-json --verbose` | the full event stream (tool list at init, every assistant message, tool call, tool result and the final usage/cost) is saved to the episode transcript |
| `--max-turns N`, `--effort`, `--model` | hard turn cap on top of the harness's tool-call cap; effort and model as logged |
| `ANTHROPIC_API_KEY` removed from the child environment | the run cannot switch to API billing; `--bare` is not used because it disables subscription (OAuth) login |

Harness rules enforced server-side regardless of the model: no gradients, optimisers, fitting
or code execution; the test set is unreachable; forward passes run on the probe set only and each
call costs one unit of the budget K; per-episode caps on tool calls (and, for the API backend,
tokens and dollars); an append-only JSONL transcript per episode. Costs of subscription-billed
runs are logged as **nominal $** (the API list price of the tokens used, as reported by the CLI).

**Isolation check** (`scripts/isolation_check.py`, output in `report_assets/isolation_check.md`):
a headless episode was asked to list its tools, read a project file, run a shell command and
obtain the test set. The CLI's own `init` event listed exactly the ten `mcp__wsl__*` tools and no
built-in tool, the model reported having no file or shell tool, and its request for probe ids
outside the probe set was refused by the harness. Verdict: PASS.

### Python analysis sandbox (`llm.sandbox: true`)

For the Gate 3 condition the harness adds one tool, `run_python`: numpy code over the weight
arrays only. The sandboxed process (`wsl/llm/sandbox.py`) receives dicts `working`
(editable), `old`, `new` and `checkpoints` as plain arrays and nothing else: no data, no probe
set, no model code (so it cannot run the network; forward passes still go through the budgeted
`forward_pass` tool), no files and no network. Two isolation layers, both logged with every call:
the OS layer (`sandbox-exec` profile: all network denied, writes only inside the job's temp dir,
reads of user directories, `/tmp` and `/etc` denied, no other executable may be launched, 30 s
CPU limit) and the interpreter layer (`python -I -S`, empty environment, `__import__` limited to
numpy/math/itertools/functools/collections, `open`/`exec`/`eval`/`compile` removed). Changes the
code makes to `working` are applied only if every layer keeps its shape and all values are
finite. Every call's code and output is written to the episode transcript (`sandbox_run`
records) and shown in `report_assets/failure_analysis.md`. The isolation check with the sandbox
exposed is in `report_assets/isolation_check_sandbox.md` (adversarial code run both by the model
and directly by the script).

## "LLM in the loop" (Gate 4): pre-registered rule (written 2026-11-14, before the pilot)

Setting (`wsl/loop.py`, `configs/loop_*.yaml`): start from W_A and train on digits 5-9 exactly
as in Merge (Adam, lr 2e-3, batch 64, 60 epochs = 2,280 steps). Training pauses at three
check-ins, at gradient steps **0** (before task B starts), **10**, and **38** (end of epoch 1).
At each check-in the controller may edit the current weights and set a **protection map**: one
scale in [0, 1] per weight that multiplies every later optimiser update of that weight
(0 = frozen); the map stays in force until a later check-in changes it. The LLM controller gets
W_A, the current weights, the earlier check-in checkpoints, the sandbox, and K = 10 forward
passes per check-in on a probe set of **new digits only** (10 per class); the labelled variant
`probe_old` adds 10 old digits per class, in which case ER gets the same examples.

Baselines at the same check-ins: naive; EWC acting from step 0; ER with the matched examples;
random, magnitude (|W_A|) and Fisher (task-A EWC importance) masks that freeze the same number
of weights as the LLM protected, from step 0; CMA-ES editing at every check-in with the same
forward budget. Metrics: the forgetting curve with check-ins marked, final old / new / all-digit
accuracy, number and layers of protected and edited weights, cost per check-in.

**Rule.** Scale to 3 seeds (plus one Sonnet run) only if the LLM beats **both** EWC **and** the
Fisher mask (matched protected count) on final all-digit accuracy by **at least 5 points**
(mean over the pilot's 3 repeats, same seed). Otherwise: failure analysis as for Merge.

## Pre-registered decision rule (written before any LLM result; 2026-11-13)

The pilot is Opus 5.5 on the MNIST-1D Merge setting (one data/model seed, one-shot K = 0 and
with feedback K = 10 and K = 25, two to three repeats each, `claude-cli` backend). Its
all-digit accuracy is compared with the non-LLM baselines run on the same seed.

**Original rule (plan v2, superseded before the pilot).** Run the Sonnet 5.5 grid (3 seeds,
plus Opus on 3 seeds) only if Opus beats *both* CMA-ES at the matched forward-pass budget *and*
probe-chosen interpolation on all-digit accuracy; otherwise no Sonnet grid, Opus on 3 seeds to
confirm, the input-permutation control and a failure analysis from the transcripts.

**Why it changed.** With two tasks in class-incremental mode, plain and probe-chosen
interpolation between W_A and W_B are useless (no interpolation point exceeds the better of
the two endpoints, about 0.47 all-digit accuracy on one seed), so "beats interpolation" would
be met trivially. Catastrophic forgetting in this setting was expected to be largely an
output-layer effect (the new-class logits dominate), which gradient-free head corrections can
fix cheaply. Two such baselines were therefore added before the pilot:
(a) **Weight Aligning** (Zhao et al., CVPR 2020): rescale the new-class columns of the output
layer of W_B to the mean norm of the old-class columns; uses no data;
(b) **probe-calibrated bias correction**: one scale and one offset for the new-class logits,
chosen on the probe set with exactly the matched number of forward passes.

**Rule in force.** Run the Sonnet 5.5 grid (3 seeds, plus Opus on 3 seeds for the same
conditions) only if Opus beats **both** CMA-ES at the matched forward-pass budget **and** the
better of (a) and (b) by **at least 5 points of all-digit accuracy** (mean over the pilot's
repeats). Otherwise: no Sonnet grid; Opus on 3 seeds to confirm, the input-permutation control,
and a failure analysis from the transcripts (what it changed, what it assumed, where its
reasoning went wrong). A clean negative result is an acceptable outcome.

*Note recorded before the pilot:* on the 5-seed baseline sweep the two added baselines turned
out not to help in the chosen fine-tuning regime (Weight Aligning is a no-op because the head
column norms of W_B are already balanced, and the oracle head calibration recovers under 3
points), i.e. the forgetting lives in the shared feature layers, not only in the head. The rule
is kept as written; the bar it sets is therefore "CMA-ES or naive W_B plus 5 points".

### Pilot outcome and rule applied (2026-11-14)

Opus 5.5 (effort high, claude-cli), seed ds0/ms10, three repeats per condition, all-digit test
accuracy (mean ± 95 % CI over repeats): one-shot K=0 **0.351 ± 0.097**; K=10 **0.428 ± 0.055**;
K=25 **0.425 ± 0.111**. On the same seed: naive W_B 0.468, Weight Aligning 0.468, bias
calibration 0.467 (K=10) / 0.469 (K=25), CMA-ES 0.378 (K=10) / 0.388 (K=25), HNET+ENT 0.685,
joint 0.847. The rule requires Opus ≥ max(CMA-ES, best of WA/bias-calib) + 0.05 = 0.518 at every
K: **not met at any K** (every LLM condition is below naive W_B). Decision: **no Sonnet grid**;
next are Opus on 3 seeds, the input-permutation control and the failure analysis
(`report_assets/failure_analysis.md`). Nine episodes took 3.1 h and $45.32 nominal.

### Partial-freezing regimes (C7): pre-registered criterion (written 2026-11-18, before the episodes)

Opus 5.5, K = 25, harness only (no sandbox), under the two partial-freezing regimes of
`wsl/freeze.py` (task B trains **last** = conv3 + output layer, or **head** = output layer only;
frozen layers are identical in W_A and W_B and the harness refuses edits to them), 3 seeds
(ds0-2) × 1 episode per regime = 6 episodes, plus the **W_B-only** ablation in the head regime
(3 episodes; the model sees only W_B and may edit only the output layer). Every baseline of
`configs/mnist1d_cnn_freeze.yaml` was run under the same freezing on the same seeds before
these episodes.

**Criterion.** In each regime, Opus K=25 *succeeds* if its paired difference (per seed, then
mean over the 3 seeds) against the best no-training method of that regime on all-digit test
accuracy is positive. The comparison methods are fixed now from the baseline table:
**head regime: bias calibration K=25** (0.518); **last regime: CMA-ES K=25** (0.502). The paired
difference with its 95 % t-interval over seeds is reported either way, together with old / new /
all / harmonic per seed, the fraction of the regime's joint ceiling (joint training with the same
layers frozen: last 0.752, head 0.673), and the random-edit control matched to each episode's
edit. The W_B-only ablation is compared with the W_A + W_B episodes of the same regime and seeds
and with the single-model baselines (Weight Aligning, bias calibration, probe-fitted head); no
success criterion is attached to it. Outcome: see `report_assets/regime_table.md` (section
"C7 outcome").

## Extension (2026-12): architecture ablation, three new datasets, LLM in the loop: pre-registered criteria

Setting: two tasks per dataset (classes 0-4, then 5-9; one shared 10-way head; no task label at
test) on MNIST-1D, sklearn Digits (8×8), Fashion-MNIST average-pooled to 14×14 and a fixed
Synthetic `make_classification` dataset, each with a CNN and an MLP chosen on validation accuracy
under a 25,000-weight cap (stage 1: `results/ext_arch_datasets/stage1/stage1_summary.md`). All
results of the extension go to `results/ext_arch_datasets/`. **No Opus episode of the extension
had been run when the criteria and the amendment below were written and committed.**

**Criteria as first specified (2026-12-03, before stage 1).**

- *Full regime:* Opus must beat both CMA-ES and the best output-layer fix by ≥ 5 points (same gate as before).
- *Partial regimes (last, head):* Opus's paired difference against the regime's best training-free baseline is positive.
- *Seeds:* every criterion is judged over the same 5 seeds (0-4).
- *Architecture question (exploratory):* the MLP helps if the Opus − best-baseline paired difference
  is higher for the MLP than for the CNN in at least 3 of 4 datasets (full regime), reported with CIs.
- *LLM in the loop:* the Opus controller beats the best non-LLM controller (excluding ER) by ≥ 5
  points of all-class accuracy, or keeps old-class accuracy ≥ 10 points higher at equal new-class
  accuracy (within 2 points).

### Amendment 1 (2026-12-04, before any LLM result of the extension was seen)

1. **Architecture criterion.** *Reason: "Stage 1 showed only 4 of 8 cells reach 92% under the
   cap; amended before any LLM results were seen."* New criterion (exploratory): on the datasets
   where the CNN's and the MLP's mean joint accuracies are within 5 points (sklearn Digits,
   Synthetic, Fashion-MNIST 14×14), the MLP helps if the Opus − best-training-free-baseline paired
   difference (full regime) is higher for the MLP than for the CNN in **at least 2 of 3**, reported
   with CIs. MNIST-1D (CNN 0.927 vs. MLP 0.687) is reported separately and is not part of the
   criterion.
2. **Seeds.** *Reason: "reduced from 5 to 3 seeds for cost and time, decided before any LLM
   results were seen."* Every experiment and every method from stage 2 on (merge, partial
   freezing, LLM in the loop, joint and naive references, linear probes, Opus included) uses seeds
   **0, 1, 2** (model seed = data seed + 10), so all comparisons stay paired over the same 3 seeds.
   Every criterion above is judged over these 3 seeds. Result files are per seed, so seeds 3 and 4
   can be added later without rerunning anything. The stage 1 architecture confirmations keep
   their 5 seeds. With 3 seeds the 95 % t-interval uses t = 4.30, so a CI excluding zero requires a
   large, consistent effect.
3. **The 0.92 joint-accuracy bar** becomes a reporting threshold. Every cell is run; the four
   cells below it (MNIST-1D MLP 0.687, Synthetic CNN 0.897, Fashion-MNIST 14×14 CNN 0.892 and MLP
   0.881) carry the label "below 0.92" in every table and figure.

All other criteria stay unchanged.

### Amendment 2 (2026-12-20, during stage 6; changes run caps only, no criterion)

1. **Per-episode cap for Fashion-MNIST 14×14.** *Reason: the Fashion networks are the largest in
   the extension (20-23k weights, 52-61k tokens per weight dump), so reading them costs more turns
   and tokens.* Stage 6 stopped on 2026-12-08 when the Fashion MLP full-regime seed-2 episode took
   $17.37 nominal and 50.8 min, over the $15 / 60-min cap. The remaining Fashion runs (MLP last and
   head seed 2, all 9 CNN merge episodes, the 3 loop runs) use **$25 nominal / 75 min** per episode
   (loop: per run; the claude-cli timeout of the merge episodes rises to 75 min to match). Every
   other cell keeps $15 / 60 min. The stage-6 limit stays $680 nominal and counts all stage-6 runs.
2. **The over-cap episode is kept.** `llm-C2-…_ext-fashion14-mlp_merge-k10-o10-K25_ds2-ms12` stays in
   `results/ext_arch_datasets/merge_opus/runs.csv`. It is labelled **"over cap"** in
   `results/ext_arch_datasets/merge_opus/cap_flags.csv` and in every table that includes it.
3. **Order of the remaining 23 runs:** MNIST-1D CNN merge (9), Fashion MLP merge (2), Fashion CNN
   merge (9), Fashion MLP loop (3). Driver: `scripts/ext_run_opus.py 6`.

## Diffusion-based replay (A) and a hypernetwork-conditioned diffusion model (B)

New code is in `cl_diffusion/` and new results are in `results/diffusion/`. Everything that already existed stays frozen. These experiments involve no LLM. They train standard diffusion models on whatever device is available: CUDA if present, then Apple MPS, then CPU (`cl_diffusion/device.py`). `$CL_DIFFUSION_DEVICE` overrides the choice.

* **A, diffusion generative replay.**
  * A-diff: one class-conditional DDPM that replays samples from a frozen copy of itself, as in DDGR.
  * A-VAE: the same loop with a conditional VAE.
  * A-per-task: one frozen diffusion model per task, as a memory-heavy reference.
* **B, hypernetwork-conditioned diffusion.**
  * A shared UNet whose task-specific part comes from hypercl's chunked hypernetwork, driven by a learned task embedding. The task-specific part is the within-task class table and one FiLM vector per residual block.
  * The hypernetwork is protected by the HNET output regulariser with look-ahead.
  * B-reg updates θ under the regulariser. B-embed-only freezes θ after task 1 and learns only the new embedding.
  * B1 measures generator forgetting, B2 classifies by generate-and-compare, and B3 uses B as a replay source.

The Stage 0 design is in `results/diffusion/stage0_design.md` and the methods note with every deviation is in `results/diffusion/methods_note.md`.

```bash
.venv/bin/python -m cl_diffusion.stage1_sanity --seed 0      # Stage 1 sanity checks (Split MNIST task 1)
```

### Seeds (amended 2026-12-04, before any main run)

The plan originally used 5 seeds (0–4). It now uses 3 seeds (0, 1, 2) for every method and every cell, so all comparisons stay paired over the same seeds. Reason: reduced from 5 to 3 seeds for cost and time, decided before any results of the main runs were seen.

Results are stored per seed: per-seed JSON plus CSV rows keyed by seed. Seeds 3 and 4 can therefore be added later without rerunning anything.

**Statistical power with 3 seeds.** A 95 % t-interval over n = 3 paired differences uses the critical value t(0.975, 2) = 4.30. The interval excludes zero only when |mean difference| > 4.30 · sd / √3 ≈ 2.48 · sd of the per-seed differences.

For example, with a seed-to-seed sd of 1 point, the mean difference must exceed about 2.5 points. With an sd of 3 points it must exceed about 7.5 points. A "CI excluding zero" verdict over 3 seeds therefore only detects large, consistent effects. A criterion that is not met is not evidence of no effect.

### Pre-registered criteria (3 seeds, 0–2; written 2026-12-04, before the main runs)

Every criterion is judged on the paired differences over the same 3 seeds (0, 1, 2), with 95 % t-intervals (df = 2).

* **B1 (generator forgetting).** On Split MNIST, B-reg's task-1 sample quality after the final task is higher than A-diff's. The 95 % CI of the paired difference must exclude zero.
  * Quality is the frozen evaluation classifier's accuracy on generated task-1 samples.
  * The FID-style distance is reported alongside as a secondary measure.
* **B2 (generate-and-compare classification).** On Split MNIST, B2's CL3 accuracy beats HNET+ENT's by at least 2 points, with the 95 % CI of the paired difference excluding zero.
* **B3 (replay).** A classifier trained with B-reg replay beats one trained with A-diff replay on final average accuracy, with the paired CI excluding zero.
* **Embedding-only claim.** B-embed-only's final CL3 accuracy is within 3 points of B-reg's, judged on the mean paired difference.
* Everything else is exploratory and is labelled as such.

### Glossary

* **DDPM** (denoising diffusion probabilistic model). Training corrupts data with Gaussian noise over T steps and trains a network to predict the added noise. Sampling reverses the chain step by step from pure noise. Here T = 1000, a linear β schedule and an ε-prediction loss.
* **DDIM** (denoising diffusion implicit model). A deterministic sampler for a DDPM-trained network that skips most of the T steps, for example 10, 25 or 50 steps instead of 1000. Quality is traded against speed. The step count here is fixed on validation.
* **Classifier-free guidance.** One network is trained both with and without the condition, because the label is dropped to a "null" class with probability 0.1. At sampling time the two noise predictions are combined as (1 + w)·ε(x, c) − w·ε(x, ∅). A larger w gives samples that match the condition more closely but are less diverse.
* **Generative replay.** Instead of storing old data, a generator trained on earlier tasks produces synthetic examples of old classes. These are mixed into training on the new task.
* **Diffusion classifier.** The class whose condition gives the lowest denoising error on the input is the prediction (Li et al., 2023). The error is averaged over shared random (t, noise) draws. It needs no extra network.
* **NFE** (number of function evaluations). The number of denoiser forward passes. For B2 the NFE per test input is tasks × classes × N candidates × sampling steps, ×2 with classifier-free guidance. This is the test-time cost measure.

### Related work

* H. Shin, J. K. Lee, J. Kim, J. Kim. *Continual Learning with Deep Generative Replay.* Advances in Neural Information Processing Systems 30 (NIPS 2017). Verified at papers.nips.cc. (DGR)
* R. Gao, W. Liu. *DDGR: Continual Learning with Deep Diffusion-based Generative Replay.* Proceedings of the 40th International Conference on Machine Learning (ICML 2023), PMLR 202:10744–10763. Verified at proceedings.mlr.press.
* J. von Oswald, C. Henning, B. F. Grewe, J. Sacramento. *Continual learning with hypernetworks.* International Conference on Learning Representations (ICLR 2020). Verified against arXiv:1906.00695, which states "Published at ICLR 2020"; the OpenReview page could not be opened from here because of a browser check.
  * This is our closest prior work. It also introduces the replay variants HNET+R, a hypernetwork-protected replay generator, and HNET+TIR, which uses a replay model for task inference.
* J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems 33 (NeurIPS 2020). Verified at proceedings.neurips.cc.
* J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* International Conference on Learning Representations (ICLR 2021). Verified against arXiv:2010.02502, which states "ICLR 2021".
* J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications; extended version arXiv:2207.12598 (2022). Verified at arXiv.
* A. C. Li, M. Prabhudesai, S. Duggal, E. Brown, D. Pathak. *Your Diffusion Model is Secretly a Zero-Shot Classifier.* IEEE/CVF International Conference on Computer Vision (ICCV 2023). Verified against arXiv:2303.16203 ("In ICCV 2023"); the CVF open-access page returned HTTP 403 here.
* G. Koch, R. Zemel, R. Salakhutdinov. *Siamese Neural Networks for One-shot Image Recognition.* ICML 2015 Deep Learning Workshop, Lille. Checked against the authors' PDF (cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf).
  * The PDF carries the ICML 2015 proceedings template footer, but the paper was presented at the ICML 2015 Deep Learning Workshop. The workshop venue is from secondary sources and is unverified on an official proceedings page.

## Running

One command per experiment. Every sweep resumes (runs whose id is already in
`results/<name>/runs.csv` are skipped, so re-running a command on this repository does nothing
unless you delete the CSV) and writes one row per run; LLM sweeps also write one JSONL
transcript per episode under `results/<name>/episodes/` and the edit under `deltas/`.
LLM commands are subscription-billed through the `claude` CLI and take 10-60 min per episode;
everything else runs on CPU in minutes. Times are for an M4 laptop.

```bash
# --- main setting: MNIST-1D, 3k 1-D CNN, two-task Merge; non-LLM methods ---------------------
python -m wsl.sweep configs/mnist1d_cnn_baselines.yaml    # every non-LLM method, 5 seeds (~3 min with 4 workers)
python -m wsl.sweep configs/mnist1d_cnn_hnet_hypercl.yaml # HNET+ENT with the authors' hypercl code, 10 seeds (~1 min)
python -m wsl.sweep configs/mnist1d_cnn_hnet.yaml         # HNET+ENT, approximate re-implementation, 5 seeds (~1 min)
python -m wsl.sweep configs/mnist1d_cnn_hnet_beta.yaml    # its beta grid (appendix)
python -m wsl.sweep configs/mnist1d_cnn_ewc_lambda.yaml   # EWC lambda sweep (appendix)
python -m wsl.sweep configs/mnist1d_cnn_balance.yaml      # balance-matched baselines (alpha / CMA-ES chosen for the harmonic mean)
python -m wsl.sweep configs/mnist1d_cnn_recipe.yaml       # scripted version of the LLM's sandbox recipe ("fits"), 5 seeds
python -m wsl.sweep configs/mnist1d_cnn_freeze.yaml       # partial-freezing regimes (last / head): every baseline, 3 seeds (~3 min)
python scripts/checks_merge.py                            # sanity checks of the Merge setting -> report_assets/checks_merge.md
python scripts/splice_check.py                            # splice + calibrate under freezing, oracle calibration -> splice_check.md

# --- LLM runs (claude-cli backend; see the pre-registered rules above) ------------------------
python -m wsl.sweep configs/smoke_cli.yaml                # one smoke episode (Sonnet, ~30 s)
python scripts/isolation_check.py --model claude-sonnet-5-5   # isolation check -> report_assets/isolation_check.md
python -m wsl.sweep configs/pilot_opus.yaml               # pilot: Opus, 1 seed, K=0/10/25 x 3 repeats (9 episodes, ~3 h)
python -m wsl.sweep configs/random_edit.yaml              # random-edit control matched to the pilot's edits (needs the pilot)
python -m wsl.sweep configs/main_llm.yaml                 # Opus, 3 seeds, K=0/10/25 (9 episodes)
python -m wsl.sweep configs/controls_perm.yaml            # input-permutation control: LLM + nearest baselines, 3 seeds
python -m wsl.sweep configs/sandbox_opus.yaml             # Gate 3: Opus K=10 + numpy sandbox (3 episodes, seed 0)
python -m wsl.sweep configs/sandbox_strict_opus.yaml      # weights-only sandbox variant (3 episodes)
python -m wsl.sweep configs/informed_opus.yaml            # K=25 with the diagnosis sentence in the prompt (3 seeds)
python -m wsl.sweep configs/freeze_opus.yaml              # C7: Opus K=25 under the last / head regimes (6 episodes)
python -m wsl.sweep configs/freeze_opus_wbonly.yaml       # C7 ablation: W_B only, head regime (3 episodes)
python -m wsl.sweep configs/freeze_random_edit.yaml       # random-edit controls matched to the C7 edits
python -m wsl.sweep configs/freeze_random_edit_wbonly.yaml

# --- "LLM in the loop" (Gate 4): baselines only (the LLM pilot was not run, see loop_notes.md) --
python -m wsl.sweep configs/loop_baselines.yaml           # check-ins at steps 0/10/38, new-digit probes
python -m wsl.sweep configs/loop_baselines_probeold.yaml  # labelled variant with old-digit probes

# --- Block A: HNET+ENT on Split MNIST with the authors' code -----------------------------------
python scripts/run_blockA_local.py --seeds 10 --workers 3       # ported hypercl, CPU (~50 min with 3 workers)
python scripts/blockA_stable_entropy.py --seeds 10 --workers 3  # CL2/CL3 again with a NaN-free entropy
#   notebooks/blockA_colab.ipynb: same grid in the original Python 3.7 / torch 1.4 environment on Colab;
#   save its blockA_results.csv as report_assets/blockA_results_colab.csv to add the column to the table.
python scripts/validate_hnet_split_mnist.py --seeds 3 --epochs 21 --width 400 --arch mlp2 \
       --chunk 42000 --hidden 10,10 --emb 96 --batch 128 --beta 0.01   # our re-implementation vs. the paper (~8 min)

# --- report assets (everything in report_assets/) ------------------------------------------------
python scripts/make_report_assets.py                      # merge / regime / Block A / cost / loop tables, fig_budget, fig_controls,
                                                          #   fig_regimes, fig_loop_curve, methods_notes, llm_examples
python scripts/canonical_table.py --seeds 0 1 2           # canonical tables, per-seed table, fig_old_vs_new.png
python scripts/failure_analysis.py results/pilot_opus results/main_llm results/sandbox_opus \
       results/sandbox_strict_opus results/informed_opus results/freeze_opus results/freeze_opus_wbonly

# --- legacy MLP setting (Split / Permuted MNIST, 5 tasks) -------------------------------------
python -m wsl.sweep configs/baselines_split_mnist.yaml
python -m wsl.sweep configs/baselines_other_datasets.yaml
python -m wsl.sweep configs/budget_curves.yaml
python -m wsl.sweep configs/mock_e2e.yaml --dry-run       # mock LLM end to end + cost estimate (no model calls)
python scripts/estimate_cost.py configs/llm_full.yaml      # API-backend cost estimate for any sweep
python scripts/make_figures.py results/baselines_split_mnist/runs.csv figures/baselines
```

Useful flags: `--list` (print the run ids), `--max-runs N`, `--workers N`, `--dry-run` (mock
client). API-backend replies are cached under `cache/llm/` by a hash of the full request;
`results/<name>/ledger.json` records spend (nominal $ for the claude-cli backend).

| output | produced by |
|---|---|
| `report_assets/canonical_merge_table.md` / `.csv`, `canonical_per_seed.md`, `fig_old_vs_new.png` | `canonical_table.py --seeds 0 1 2` |
| `report_assets/merge_table.md` / `.csv` | `make_report_assets.py` from the `mnist1d_cnn_*`, `pilot_opus`, `main_llm`, `sandbox_*`, `informed_opus` sweeps |
| `report_assets/regime_table.md`, `fig_regimes.png` | `make_report_assets.py` from `mnist1d_cnn_freeze`, `freeze_opus*` |
| `report_assets/blockA_table.md` | `make_report_assets.py` from `blockA_results*.csv`, `hnet_validation.csv` |
| `report_assets/fig_budget.png` | `make_report_assets.py` (curves from `results/<sweep>/curves/*.json`) |
| `report_assets/fig_controls.png` | `make_report_assets.py` from `results/controls_perm` |
| `report_assets/fig_loop_curve.png`, `loop_table.md`, `forgetting_curve.csv` | `make_report_assets.py` from `results/loop_baselines*` |
| `report_assets/cost_table.md`, `methods_notes.md`, `llm_examples.md` | `make_report_assets.py` |
| `report_assets/failure_analysis.md` / `.csv` | `failure_analysis.py` from the episode transcripts |
| `report_assets/splice_check.md`, `checks_merge.md` | `splice_check.py`, `checks_merge.py` |
| `report_assets/isolation_check*.md` | `isolation_check.py` (with and without `--sandbox`) |

### Budget safety

* per-episode caps (`llm.caps`): `max_input_tokens`, `max_output_tokens`, `max_tool_calls`,
  `max_dollars`; the episode ends (keeping the edits made so far) when any is hit;
* a global `budget.max_dollars` per sweep, enforced before every request and persisted;
* `--dry-run` runs the whole grid with the mock client and prints the estimate.

### Expected cost

Prices: Claude Opus 5.5 at $4 / $20 per million input / output tokens, cache reads $0.20.
The dry-run model assumes 20 (C1) / 30 (C2) tool-call turns, 800 output tokens per
turn (including thinking) and that the model reads all weights once; see
`wsl/llm/estimate.py`. Per run (4 task boundaries), Split MNIST class-IL, width 32:

| condition | est. tokens in / out per episode | est. $ per episode | est. $ per run |
|---|---|---|---|
| C0 one-shot, k=5 | 17 k / 8 k | 0.23 | 0.92 |
| C2, K=10, k=5 | 1,220 k (almost all cache reads) / 24 k | 1.09 | 4.38 |

(`python scripts/estimate_cost.py configs/llm_pilot.yaml`; the token heuristic is
characters / 2.5, deliberately conservative; `--count-tokens-api` gives exact counts.)
The pilot (`configs/llm_pilot.yaml`: C0 and C2 K=10, one seed) is about $5. The
one-seed grid of `configs/mock_e2e.yaml` (72 runs) is about $260 and the full five-seed
grid in `configs/llm_full.yaml` (360 runs) about $1,290; prune the grid before running it.

## Reproducing the legacy Split / Permuted MNIST figures

| figure | command |
|---|---|
| `figures/baselines/heatmaps_split_mnist_<il>.png` accuracy matrices | `python -m wsl.sweep configs/baselines_split_mnist.yaml && python scripts/make_figures.py results/baselines_split_mnist/runs.csv figures/baselines` |
| `figures/baselines/bars_split_mnist_<il>.png` ACC / BWT with 95 % CIs | same |
| `figures/budget/budget_split_mnist_class.png` accuracy vs forward-pass budget (LLM C2 vs ES) | `python -m wsl.sweep configs/budget_curves.yaml && python scripts/make_figures.py results/budget_curves/runs.csv results/llm_full/runs.csv figures/budget` |
| `figures/*/summary.md` table of every method | written by every `make_figures.py` call |

## Baseline sanity check (Split MNIST, 5 seeds)

The gradient baselines reproduce the known qualitative pattern (see
`figures/baselines/summary.md` for the full table with CIs): in class-IL naive fine-tuning
collapses to ≈ 0.19 accuracy with BWT ≈ −0.98, EWC / SI / LwF barely help (0.20–0.26),
replay helps most (ER 0.71, A-GEM 0.80) and joint training reaches 0.94; task-IL is easy
for every method (0.95–0.99); domain-IL sits in between. Among the information-matched
weight-space baselines, plain averaging of `old` and `new` already recovers ≈ 0.50 in
class-IL, the probe-chosen interpolation ≈ 0.52–0.55 and the oracle interpolation ≈ 0.59;
CMA-ES over per-layer interpolation coefficients with 25 forward passes reaches ≈ 0.54,
while (1+1)-ES in the full weight space over-fits the probe set and ends below its
starting point. These are the numbers the LLM conditions have to beat.

## Design notes

* `wsl/llm/client.py` uses the Messages API directly with an append-only history
  (thinking blocks are returned verbatim), adaptive thinking, `output_config.effort`,
  and prompt caching on the system prompt and the latest user turn.
* The mock client (`MockClient`) exercises every tool and returns the plain weight
  average; it exists to test the pipeline and to measure prompt sizes, not to perform well.
* `random_edit` needs the deltas saved by the reference LLM run
  (`results/<sweep>/deltas/<run_id>.npz`); the sweep name in
  `configs/random_edit_control.yaml` therefore matches the pilot's.
* Seeds: `data_seed` drives permutations, MNIST-1D generation, probe / example / buffer
  sampling and the secret input permutation; `model_seed` drives initialisation and
  minibatch order. `seed_mode: paired` pairs them by index; `cross` takes the product.

## Future work

* **Three-model merge with standard merging baselines.** The Merge setting gives the editor W_A and W_B, where W_B
  was fine-tuned *from* W_A. A cleaner weight-space problem is the three-model version: W_A (digits 0-4), W_A→B
  (W_A fine-tuned on 5-9, our W_B) and W_B-only (trained on 5-9 from the same initialisation), which makes the
  task vectors τ_A = W_A − W_0 and τ_B = W_B-only − W_0 available. Required baselines for that setting: **task
  arithmetic** (W_0 + λ(τ_A + τ_B); Ilharco et al., ICLR 2023), **TIES-merging** (trim, elect sign, disjoint merge;
  Yadav et al., NeurIPS 2023) and **Git Re-Basin** (permutation alignment of the hidden units before merging;
  Ainsworth et al., ICLR 2023), each at the same information level as the LLM (weights plus the probe set for
  choosing λ). None of these was run here; the LLM would have to beat them, not plain interpolation.
* The optional items not run before the freeze (2026-11-16): head-only W_B (features frozen during task B) with
  3 Opus episodes; the in-the-loop LLM variant with old-digit probes and six check-ins spread across training,
  compared with ER on the same examples; the hidden-unit (channel) shuffle control for the CNN; the weights-only
  sandbox under the input permutation (separates generator knowledge from model inversion); a 3-task sequence
  (0-3, 4-6, 7-9) with checkpoints.

## References

* van de Ven, Tuytelaars & Tolias (2022). Three types of incremental learning. *Nature Machine Intelligence*.
* Wang, Zhang, Su & Zhu (2024). A comprehensive survey of continual learning. arXiv:2403.05175.
* Lopez-Paz & Ranzato (2017). Gradient episodic memory for continual learning. *NeurIPS*.
* Chaudhry, Dokania, Ajanthan & Torr (2018). Riemannian walk for incremental learning. *ECCV*.
* Kirkpatrick et al. (2017) EWC; Zenke, Poole & Ganguli (2017) SI; Li & Hoiem (2017) LwF; Chaudhry et al. (2019) A-GEM; Qi, Brown & Lowe (2018) weight imprinting; Hansen (2016) CMA-ES.
* Greydanus & Kobak (2020). Scaling down deep learning with MNIST-1D.
* Weight-space programming: https://rikiyat.github.io/blog/weight-space-programming/
