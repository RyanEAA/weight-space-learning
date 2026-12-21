#!/usr/bin/env python
"""One full Agent SDK episode against the local mock API (agent_sdk/mock_api.py): no API call, no cost.

Same setting and code path as a live episode of configs/agent_sdk_eval.yaml (MNIST-1D, 3k 1-D CNN,
two-task Merge, full regime, C2, K = 25, seed 0): the runner trains W_A and W_B, builds the
EditSession, and AgentSdkClient runs the SDK session with the bundled Claude Code CLI. Only the
model is replaced, by a scripted policy served on 127.0.0.1. Writes agent_sdk/examples/:

    mock_episode_transcript.jsonl   the episode transcript (options, every SDK message, handler log)
    mock_episode_row.json           the run's result row (accuracy, tool calls, tokens, errors)
    mock_api_requests.jsonl         every request the CLI sent to the mock API

    .venv/bin/python -m agent_sdk.mock_episode
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from agent_sdk.client import AgentSdkClient  # noqa: E402
from agent_sdk.mock_api import MockApi  # noqa: E402
from wsl.runner import run_one  # noqa: E402
from wsl.sweep import expand  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")


def main():
    sweep = yaml.safe_load(open("configs/agent_sdk_eval.yaml"))
    sweep["seeds"] = {"data": [0], "model": [10]}
    cfg = expand(sweep)[0]
    tmp = tempfile.mkdtemp(prefix="wsl-sdk-mock-")
    cfg["out_dir"] = tmp
    os.makedirs(OUT, exist_ok=True)
    with MockApi() as api:
        client = AgentSdkClient(model=cfg["llm"]["model"], effort=cfg["llm"]["effort"], base_url=api.url,
                                **cfg["llm"].get("sdk", {}))
        row = run_one(cfg, client=client)
    tr = sorted(glob.glob(os.path.join(tmp, "episodes", "*.jsonl")))
    shutil.copy(tr[0], os.path.join(OUT, "mock_episode_transcript.jsonl"))
    json.dump({k: v for k, v in row.items()}, open(os.path.join(OUT, "mock_episode_row.json"), "w"),
              indent=1, default=str)
    with open(os.path.join(OUT, "mock_api_requests.jsonl"), "w") as f:
        for r in api.requests:
            f.write(json.dumps(r) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    keys = ["acc_all", "acc_old", "acc_new", "sum_tool_calls", "sum_tool_errors", "sum_forward_passes",
            "sum_n_turns", "sum_cost_usd", "episodes_submitted", "errors", "models_seen"]
    print(json.dumps({k: row.get(k) for k in keys}, indent=1, default=str))
    print(f"{len(api.requests)} requests to the mock API; files in {OUT}")


if __name__ == "__main__":
    main()
