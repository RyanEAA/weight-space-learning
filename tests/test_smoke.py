"""Fast checks (no network, no MNIST download): metrics, tool API, parsing, mock episode."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from wsl.data import ProbeSet, Scenario, Task  # noqa: E402
from wsl.metrics import cl_metrics, edit_stats, mean_ci  # noqa: E402
from wsl.model import forward, init_params, shuffle_hidden  # noqa: E402
from wsl.llm.prompts import parse_oneshot_reply  # noqa: E402
from wsl.llm.tools import EditSession  # noqa: E402


def toy_scenario(n_in=8, n_tasks=3):
    rng = np.random.default_rng(0)
    tasks = []
    for t in range(n_tasks):
        cls = [2 * t, 2 * t + 1]
        x = rng.normal(size=(40, n_in)).astype(np.float32)
        y = rng.choice(cls, 40)
        tasks.append(Task(t, f"{cls[0]}+{cls[1]}", cls, x, y, x[:10], y[:10], cls))
    return Scenario("toy/class", "toy", "class", n_in, 2 * n_tasks, tasks)


def test_metrics_known_matrix():
    R = np.array([[0.9, 0.1, 0.1], [0.5, 0.95, 0.1], [0.2, 0.4, 0.97]])
    m = cl_metrics(R, b=np.array([0.1, 0.1, 0.1]))
    assert abs(m["ACC"] - np.mean([0.2, 0.4, 0.97])) < 1e-9
    assert abs(m["BWT"] - np.mean([0.2 - 0.9, 0.4 - 0.95])) < 1e-9
    assert abs(m["FM"] - np.mean([0.9 - 0.2, 0.95 - 0.4])) < 1e-9
    assert abs(m["FWT"] - 0.0) < 1e-9
    assert mean_ci([1.0, 1.0, 1.0])[1] == 0.0


def test_hidden_shuffle_preserves_function():
    p = init_params(8, 16, 6, 0)
    q = shuffle_hidden(p, 5)
    x = np.random.default_rng(1).normal(size=(20, 8)).astype(np.float32)
    assert np.allclose(forward(p, x), forward(q, x), atol=1e-5)
    assert not np.allclose(p["W1"], q["W1"])


def make_session(budget=2):
    sc = toy_scenario()
    p = init_params(8, 16, 6, 0)
    probe = ProbeSet(sc.tasks[1].x_train[:6], sc.tasks[1].y_train[:6], np.ones(6, int), np.ones(6, bool), np.arange(6))
    return EditSession(sc, 1, p, {"old": p, "new": p}, probe, forward_budget=budget, max_tool_calls=50,
                       output_unit_names={i: str(i) for i in range(6)}), p


def test_forward_budget_is_enforced():
    s, _ = make_session(budget=2)
    for _ in range(2):
        text, err = s.dispatch("forward_pass", {"model": "working"})
        assert not err and "accuracy" in json.loads(text)
    text, err = s.dispatch("forward_pass", {})
    assert err and "exhausted" in text
    assert s.forward_used == 2


def test_set_get_blend_revert():
    s, p = make_session()
    s.dispatch("checkpoint", {})
    text, err = s.dispatch("set_weights", {"layer": "b2", "values": [1, 2, 3, 4, 5, 6]})
    assert not err
    assert np.allclose(s.working["b2"], [1, 2, 3, 4, 5, 6])
    text, err = s.dispatch("set_weights", {"layer": "W2", "values": [[1, 2]], "row_start": 0, "row_end": 1})
    assert err  # wrong shape
    text, err = s.dispatch("get_weights", {"model": "old", "layer": "W2", "row_start": 0, "row_end": 2})
    assert not err and len(json.loads(text)["values"]) == 2
    text, err = s.dispatch("blend_weights", {"source": "old", "layer": "b2", "alpha": 1.0})
    assert not err and np.allclose(s.working["b2"], p["b2"])
    s.dispatch("set_weights", {"layer": "b2", "values": [0] * 6})
    text, err = s.dispatch("revert", {"checkpoint_id": 0})
    assert not err and np.allclose(s.working["b2"], p["b2"])
    text, err = s.dispatch("add_low_rank", {"layer": "W2", "u": [1.0] * 16, "v": [0.5] * 6, "scale": 2.0})
    assert not err and np.allclose(s.working["W2"] - p["W2"], 1.0)
    text, err = s.dispatch("no_such_tool", {})
    assert err
    s.dispatch("submit", {"reason": "done"})
    assert s.done


def test_parse_oneshot_edits_and_full_layers():
    p = init_params(8, 16, 6, 0)
    txt = 'thinking...\n```json\n{"edits": [{"layer": "W2", "row": 1, "col": 2, "value": 9.0}, {"layer": "b2", "row": 0, "col": null, "value": -1.0}]}\n```'
    q = parse_oneshot_reply(txt, p)
    assert q["W2"][1, 2] == 9.0 and q["b2"][0] == -1.0 and np.allclose(q["W1"], p["W1"])
    full = {"b2": [0.5] * 6}
    q = parse_oneshot_reply("```json\n" + json.dumps(full) + "\n```", p)
    assert np.allclose(q["b2"], 0.5)
    assert parse_oneshot_reply("no json here", p) is None
    assert parse_oneshot_reply('```json\n{"b2": [1, 2]}\n```', p) is None  # wrong shape


def test_edit_stats():
    p = init_params(8, 16, 6, 0)
    q = {k: v.copy() for k, v in p.items()}
    q["b2"][0] += 1.0
    st = edit_stats(p, q)
    assert st["n_changed"] == 1 and st["max_abs_change"] == 1.0


def test_mock_episode_runs():
    from wsl.llm.client import Caps, MockClient
    from wsl.llm.conditions import run_episode

    sc = toy_scenario()
    p = init_params(8, 16, 6, 0)
    probe = ProbeSet(sc.tasks[1].x_train[:6], sc.tasks[1].y_train[:6], np.ones(6, int), np.ones(6, bool), np.arange(6))
    for cond in ("C0", "C1", "C2"):
        ep = run_episode(cond, sc, 1, p, {"old": p, "new": p}, probe, "merge", MockClient(), Caps(),
                         forward_budget=5)
        assert ep.stats["error"] == "" and ep.stats["submitted"]
        if cond == "C2":
            assert ep.stats["forward_passes"] == 2


def test_caps_stop_episode():
    from wsl.llm.client import Caps, MockClient
    from wsl.llm.conditions import run_episode

    sc = toy_scenario()
    p = init_params(8, 16, 6, 0)
    probe = ProbeSet(sc.tasks[1].x_train[:6], sc.tasks[1].y_train[:6], np.ones(6, int), np.ones(6, bool), np.arange(6))
    ep = run_episode("C2", sc, 1, p, {"old": p, "new": p}, probe, "merge", MockClient(), Caps(max_tool_calls=2),
                     forward_budget=5)
    assert ep.stats["error"].startswith("budget")
