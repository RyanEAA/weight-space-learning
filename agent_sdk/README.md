# Weight-editing agent on the Claude Agent SDK

This directory holds a version of the project's weight-editing agent built on the
[Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/python) (Python package
`claude-agent-sdk`, import `claude_agent_sdk`; built against 0.2.200, which bundles Claude Code
2.1.353). It is the same agent as in the main experiments, which ran through headless Claude Code
(`claude -p`, `wsl/llm/cli_backend.py`). The model, prompts, tools and rules are unchanged; only the
runtime differs. The section is meant to be read on its own.

**Status: built and verified offline (unit tests + an end-to-end mock run); not yet evaluated live
due to API cost.** The existing live evaluation of this agent is the Claude Code harness run
(`results/main_llm`, summarised under [Results](#results)). Both backends call the same tool code,
`EditSession.dispatch` in `wsl/llm/tools.py`. Only the runtime around the model differs.

## What the agent does

A small classifier was trained on task A (digits 0–4) and then fine-tuned on task B (digits 5–9),
and has forgotten task A. This is catastrophic forgetting. The agent gets two references:

- **W_A**, the model before task B;
- **W_B**, the model after task B.

It also gets 10 labelled probe examples per class from the training split. Its job is to return one
set of weights that classifies all ten digits, with no task label at test time.

The agent can only read and edit weights through tools. It cannot use gradient descent, execute
code, read files or see the test set. It may run at most K forward passes on the probe set. When it
calls `submit`, the working model is evaluated on the held-out test set by the harness, not by the
agent.

## Files

| file | role |
|---|---|
| `client.py` | `AgentSdkClient`: one episode = one SDK session. Builds the SDK tools from the harness, sets the isolation options, logs everything, enforces budgets. |
| `mock_api.py` | A local stand-in for the Anthropic Messages API with a scripted policy, for end-to-end runs with no API call. |
| `mock_episode.py` | Runs one full episode against `mock_api.py` and writes `examples/`. |
| `examples/` | The mock episode: transcript, result row, and every request the CLI sent to the mock API. |
| `compare.py` | The results table below (`results.md`, `results_per_seed.csv`). |
| `../configs/agent_sdk_eval.yaml` | The evaluation sweep: 3 seeds, C2, K = 25. |
| `../tests/test_agent_sdk.py` | Offline tests: tool registration, budget enforcement through the SDK tool layer, isolation options, credentials, message logging. No API call. |

The backend is selected with `llm.backend: agent-sdk` (`wsl/runner.py`). The episode runner in
`wsl/llm/conditions.py` treats it exactly like the claude-cli backend: same system prompt, same
first user message, same tool list, same statistics.

## Tool design

The tools are the project's existing harness (`wsl/llm/tools.py`, class `EditSession`), exposed as
SDK tools. Each JSON-schema spec from `tool_specs()` is registered with the SDK's `@tool` decorator,
and the set is served in-process with `create_sdk_mcp_server`. The model sees the tools as
`mcp__wsl__<name>`. Every handler calls `EditSession.dispatch`, the same code path the Claude Code
runs used. Shapes, budgets and rules are therefore enforced identically.

| tool | what it does |
|---|---|
| `describe_model` | Architecture, layer shapes, meaning of each output unit, task history, probe-set listing, remaining budgets. |
| `get_weights`, `weight_stats` | Read a slice of a layer, or summary statistics (norms, sparsity, top entries), of `working`, `old` (W_A) or `new` (W_B). |
| `set_weights`, `add_low_rank` | Edit: overwrite a slice of the working model, or add a rank-1 update. |
| `checkpoint`, `revert` | Snapshot the working model and restore it. |
| `forward_pass` | Run a model on probe examples and return predictions, logits or hidden activations, with accuracy. Each call costs one unit of the K budget and is refused when the budget is used up. |
| `submit` | End the episode with a written reason. |

`blend_weights` (interpolation) and `run_python` (numpy sandbox) exist in the harness but are
switched off here, as in the original runs (`allow_blend: false`, no sandbox).

## Constraints and isolation

- **No code execution, no files, no web.** `tools=[]` removes every built-in Claude Code tool
  (Bash, Read, Write, Edit, Glob, Grep, WebFetch, WebSearch, Agent, …). Only the `mcp__wsl__*`
  tools are listed in `allowed_tools`. `permission_mode="dontAsk"` denies anything else.
- **No outside configuration.** The options set:
  - `strict_mcp_config=True` and `setting_sources=[]`: no user, project or local settings, hooks,
    MCP servers or memory.
  - A fresh empty working directory and a fresh empty `CLAUDE_CONFIG_DIR` per episode.
  - Session persistence off.
  - Our system prompt in place of Claude Code's.
- **No test-set access.** The harness only holds the probe set (training split) and the model
  weights. The test set lives in the runner and is used after `submit`.
- **Budgets:**
  - K forward passes and 60 tool calls, enforced in `EditSession`.
  - 80 agent turns (`max_turns`).
  - $15 per episode (`max_budget_usd`, the SDK's own estimate) and 60 min wall clock.
  - $45 for the whole sweep (ledger). The ledger refuses to start an episode that could cross this
    cap.
- **Credentials from the environment only.** `ANTHROPIC_API_KEY` must be set. It is passed to the
  SDK explicitly, and every other inherited `ANTHROPIC_*` / `CLAUDE*` variable is blanked. Without
  the key the episode is refused before anything starts, so the run can never fall back to a stored
  login. Costs are therefore real API dollars.
- **Logging.** The episode transcript (`results/agent_sdk_eval/episodes/*.jsonl`) contains:
  - The options.
  - Every SDK message: init with the tool list and model; assistant text, thinking and `tool_use`
    blocks with per-message usage; tool results; and the final result with `total_cost_usd`,
    `usage` and `model_usage`.
  - A handler-side log of every tool call (name, arguments, result, error flag, duration).

  The run's CSV row records:
  - Token totals and cost.
  - Tool calls, tool errors and forward passes used.
  - The models seen.
  - The tool list the model was offered.

**One difference from the claude-cli runs:** the SDK validates tool arguments against the JSON
schema before the handler runs. A schema-invalid call is returned to the model as an error without
reaching `EditSession`, so it does not count towards the 60-call cap. In the claude-cli runs such a
call reached the harness and counted.

## Evaluation method

- **Setting:** the main setting of the report.
  - MNIST-1D (40-point signals), the original 2,986-parameter 1-D CNN.
  - Two tasks (0–4, then 5–9), class-incremental, Merge protocol, full regime (task B trains all
    layers).
- **Agent:** condition C2 (agentic, with forward passes), K = 25, Opus 5.5 at effort high.
  - One episode per seed, seeds 0, 1, 2 (model seed = data seed + 10).
  - These are the same seeds, probe sets, W_A and W_B as the original runs.
- **Comparators** on the same seeds:
  - **naive W_B**: submit the fine-tuned model unchanged.
  - **CMA-ES K = 25**: gradient-free search with the same forward-pass budget.
  - **The original Claude Code agent**, C2 K = 25 (`results/main_llm`).
- **Metric:** all-digit test accuracy, with old-class and new-class accuracy as well. Results are
  reported as mean ± 95 % t-interval over the 3 seeds (t = 4.30), with paired per-seed differences.
- **Scope:** the evaluation checks that the SDK agent reproduces the Claude Code agent. It is not a
  new hypothesis test, and no success criterion is attached. With 3 seeds only large, consistent
  differences are detectable.

## Offline verification: end-to-end mock run

`.venv/bin/python -m agent_sdk.mock_episode` runs one complete episode of the evaluation setting
(seed 0) with `ANTHROPIC_API_KEY` unset. The runner trains W_A and W_B, builds the `EditSession`,
and `AgentSdkClient` starts a real SDK session with the bundled Claude Code CLI. Only the model is
replaced: `ANTHROPIC_BASE_URL` points the CLI at `mock_api.py` on 127.0.0.1. That server answers
with a fixed script, which is built to hit every limit rather than to edit well:

1. Inspect: `describe_model`, `weight_stats`, `get_weights`, `checkpoint`.
2. Send one schema-invalid `forward_pass`.
3. Make one no-op `add_low_rank` edit.
4. Call `forward_pass` 26 times, one more than K.
5. Call `weight_stats` until the harness refuses, then `submit`.

What the logs in `examples/` show:

| check | result |
|---|---|
| Requests | 64 requests, all `POST /v1/messages` to the mock; no other endpoint was contacted |
| Tools offered | only the 9 `mcp__wsl__*` tools (no built-ins, no `blend_weights`, no `run_python`) |
| Schema-invalid call | rejected by the SDK ("Additional properties are not allowed"), never reached the harness, not counted |
| K budget | forward passes 1–25 answered; the 26th refused ("forward-pass budget exhausted (25 used)") |
| 60-call cap | harness call 61 refused ("tool-call budget exhausted; call submit"); `submit` (call 62) accepted |
| Episode end | `ResultMessage` subtype `success`, 64 turns, episode marked submitted, no error |
| Test accuracy | 0.468 all-digit, identical to naive W_B on seed 0, as expected for a no-op edit |
| Logging | 62 handler-side tool records, 192 SDK messages, token totals in the result row |

The cost field ($1.80) is the CLI's price for the mock's made-up token counts (characters / 2.5).
Nothing was billed: no key was set, and every request went to the local server.

The mock run also found one bug, which is now fixed and covered by a unit test. The message logger
flattened nested content blocks, so the SDK-side counts of tool_use and text blocks would have
been recorded as 0.

## Results

The Agent SDK agent has not been run live. The live evaluation of this agent is the original
Claude Code harness run below, on the same seeds, prompts and tools, through the same
`EditSession.dispatch` code. Comparator table (`results.md`, generated by `compare.py`):

| method | old (0–4) | new (5–9) | all digits | seed 0 | seed 1 | seed 2 | $ / episode | min / episode |
|---|---|---|---|---|---|---|---|---|
| Agent SDK agent (Opus 5.5, K=25) | not run | | | | | | | |
| Claude Code agent (Opus 5.5, K=25; `results/main_llm`) | 0.466 ± 0.082 | 0.446 ± 0.293 | 0.455 ± 0.107 | 0.448 | 0.415 | 0.501 | 5.73 (nominal) | 19.1 |
| naive W_B | 0.000 ± 0.000 | 0.947 ± 0.020 | 0.472 ± 0.024 | 0.468 | 0.483 | 0.465 | — | — |
| CMA-ES K=25 | 0.752 ± 0.235 | 0.064 ± 0.214 | 0.408 ± 0.043 | 0.388 | 0.417 | 0.418 | — | — |
| Claude Code agent, 3 pilot repeats on seed 0 (context) | 0.244 ± 0.553 | 0.613 ± 0.740 | 0.425 ± 0.111 | 0.379, 0.427, 0.468 | — | — | 6.84 (nominal) | 22.7 |

## How to run it live

This needs an Anthropic API key, and the cost is billed in real API dollars. The config is set to
seed 0 only, capped at $15. To run all three seeds, set
`seeds: {data: [0, 1, 2], model: [10, 11, 12]}` and `max_dollars: 45` in
`configs/agent_sdk_eval.yaml`.

```bash
export ANTHROPIC_API_KEY=...
.venv/bin/python -m pytest -q tests/test_agent_sdk.py
.venv/bin/python -m wsl.sweep configs/agent_sdk_eval.yaml
.venv/bin/python -m agent_sdk.compare   # -> agent_sdk/results.md
```

**Expected cost.** The 6 Claude Code episodes of this condition used 2.1–4.1 M input tokens (mostly
cache reads) and 0.10–0.24 M output tokens each, which is $4.16–$10.06 per episode at API prices
(mean $6.28). Expect about **$6 for seed 0** and about **$19 for all three seeds** (range $13–30).
The hard caps are $15 per episode and $45 per sweep. Each episode takes about 20–40 minutes.

## Limitations

- **Three seeds, one episode each.** The Claude Code agent's spread across seeds and repeats is
  large (0.379–0.501 all-digit). Only a large difference between the two runtimes would be
  detectable.
- **Not a frozen comparison.** The SDK bundles a newer Claude Code (2.1.353) than the original runs
  used (2.1.292). Model sampling is not seeded, so identical inputs do not give
  identical episodes.
- **Real API billing versus plan billing.** The original costs are nominal (the same tokens at API
  prices). The SDK's costs are billed. Both come from the CLI's own cost estimate.
- **Schema validation moved into the SDK** (see above). Invalid calls are not counted towards the
  tool-call cap, which could give the SDK agent slightly more calls in practice.
- **Same setting as the report only.** The extension's other datasets, the freezing regimes and the
  in-the-loop controller are not evaluated with this backend, though the code supports them through
  `llm.backend: agent-sdk`.
