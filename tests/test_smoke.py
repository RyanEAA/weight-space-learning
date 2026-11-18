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


# ---------------------------------------------------------------------------
# 1-D CNN (the 3k network of the report)
# ---------------------------------------------------------------------------

def test_cnn_forward_matches_torch_and_counts():
    import torch
    from wsl.model import (describe_arch, eval_union, flatten, from_torch, head_names, layer_names, n_params,
                           to_torch, unflatten, view2d)

    p = init_params(40, 16, 10, 3, arch="cnn1d")
    assert n_params(p) == 2986                      # sizing table of methods_notes.md
    assert layer_names(p) == ["conv1.W", "conv1.b", "conv2.W", "conv2.b", "conv3.W", "conv3.b", "head.W", "head.b"]
    assert head_names(p) == ("head.W", "head.b") and p["head.W"].shape == (80, 10)
    x = np.random.default_rng(0).normal(size=(17, 40)).astype(np.float32)
    ref = to_torch(p)(torch.from_numpy(x)).detach().numpy()
    assert np.allclose(forward(p, x), ref, atol=1e-4)
    q = from_torch(to_torch(p))
    assert all(np.array_equal(p[k], q[k]) for k in p)
    assert np.allclose(flatten(unflatten(flatten(p), p)), flatten(p))
    v = view2d(p["conv2.W"]); v[0, 0] = 123.0            # the 2-D view writes through
    assert p["conv2.W"][0, 0, 0] == 123.0
    assert "cnn1d" == describe_arch(p)["family"]


def test_cnn_hidden_shuffle_preserves_function():
    p = init_params(40, 16, 10, 1, arch="cnn1d")
    q = shuffle_hidden(p, 9)
    x = np.random.default_rng(2).normal(size=(8, 40)).astype(np.float32)
    assert np.allclose(forward(p, x), forward(q, x), atol=1e-5)
    assert not np.array_equal(p["conv3.W"], q["conv3.W"])


def test_tools_on_cnn_layers():
    from wsl.llm.tools import tool_specs

    sc = toy_scenario(n_in=40)
    p = init_params(40, 16, 6, 0, arch="cnn1d")
    probe = ProbeSet(sc.tasks[1].x_train[:6], sc.tasks[1].y_train[:6], np.ones(6, int), np.ones(6, bool), np.arange(6))
    s = EditSession(sc, 1, p, {"old": p, "new": p}, probe, forward_budget=1, max_tool_calls=50,
                    output_unit_names={i: str(i) for i in range(6)})
    d = json.loads(s.dispatch("describe_model", {})[0])
    assert d["layers"]["conv2.W"]["shown_as"] == [16, 80] and d["n_parameters"] == 2662
    text, err = s.dispatch("get_weights", {"model": "old", "layer": "conv1.W"})
    assert not err and np.asarray(json.loads(text)["values"]).shape == (16, 5)
    text, err = s.dispatch("set_weights", {"layer": "conv1.W", "values": [[0, 0, 0, 0, 0]], "row_start": 0, "row_end": 1})
    assert not err and np.all(s.working["conv1.W"][0] == 0)
    text, err = s.dispatch("set_weights", {"layer": "W1", "values": [0]})
    assert err and "unknown layer" in text
    text, err = s.dispatch("forward_pass", {})
    assert not err and s.forward_examples == 6
    assert "conv3.W" in tool_specs(True, True, layers=s.layers)[1]["input_schema"]["properties"]["layer"]["enum"]


def test_weight_align_and_bias_calib():
    from wsl.baselines.weightspace import EditContext, bias_calib, weight_align

    sc = toy_scenario(n_in=8, n_tasks=2)
    old = init_params(8, 16, 4, 0); new = init_params(8, 16, 4, 1)
    new["W2"][:, 2:] *= 5.0                      # new-class columns blown up (what fine-tuning does)
    probe = ProbeSet(np.concatenate([sc.tasks[0].x_train[:5], sc.tasks[1].x_train[:5]]),
                     np.concatenate([sc.tasks[0].y_train[:5], sc.tasks[1].y_train[:5]]),
                     np.array([0] * 5 + [1] * 5), np.array([False] * 5 + [True] * 5), np.arange(10))
    ctx = EditContext(sc, 1, old, new, probe, budget=0)
    q = weight_align(ctx)
    n = np.linalg.norm(q["W2"], axis=0)
    assert abs(n[:2].mean() - n[2:].mean()) < 1e-5 and np.allclose(q["b2"], new["b2"])
    ctx = EditContext(sc, 1, old, new, probe, budget=10)
    q = bias_calib(ctx)
    assert ctx.extra["forward_passes_used"] == 10 and ctx.extra["forward_examples_used"] == 100
    assert np.allclose(q["W1"], new["W1"])        # only the output layer is touched
    ctx0 = EditContext(sc, 1, old, new, probe, budget=0)
    assert np.allclose(bias_calib(ctx0)["b2"], new["b2"])


def test_parse_oneshot_cnn_view():
    p = init_params(40, 16, 10, 0, arch="cnn1d")
    txt = '```json\n{"edits": [{"layer": "conv1.W", "row": 2, "col": 4, "value": 7.0}]}\n```'
    q = parse_oneshot_reply(txt, p)
    assert q["conv1.W"][2, 0, 4] == 7.0
    full = {"conv1.W": np.zeros((16, 5)).tolist()}
    q = parse_oneshot_reply("```json\n" + json.dumps(full) + "\n```", p)
    assert np.all(q["conv1.W"] == 0) and q["conv1.W"].shape == (16, 1, 5)


def test_mlp2_forward_matches_torch():
    import torch
    from wsl.model import from_torch, head_names, to_torch

    p = init_params(12, 7, 4, 0, arch="mlp2")
    assert head_names(p) == ("W3", "b3") and list(p) == ["W1", "b1", "W2", "b2", "W3", "b3"]
    x = np.random.default_rng(0).normal(size=(5, 12)).astype(np.float32)
    assert np.allclose(forward(p, x), to_torch(p)(torch.from_numpy(x)).detach().numpy(), atol=1e-5)
    assert all(np.array_equal(p[k], from_torch(to_torch(p))[k]) for k in p)
    q = shuffle_hidden(p, 1)
    assert np.allclose(forward(p, x), forward(q, x), atol=1e-5)


# ---------------------------------------------------------------------------
# Python sandbox (numpy over the weight arrays only)
# ---------------------------------------------------------------------------

def test_sandbox_blocks_everything_but_numpy():
    from wsl.llm.sandbox import apply_working, run_sandboxed

    w = init_params(40, 16, 10, 0, arch="cnn1d"); old = init_params(40, 16, 10, 1, arch="cnn1d")
    r = run_sandboxed("working['head.b'][:] = 0.5 * working['head.b'] + 0.5 * old['head.b']; print(len(checkpoints))",
                      w, {"old": old}, [w], timeout_s=30, cpu_seconds=10)
    assert r["ok"] and r["output"].strip() == "1"
    w2 = {k: v.copy() for k, v in w.items()}
    assert apply_working(w2, r["working_out"]) == ["head.b"]
    assert np.allclose(w2["head.b"], 0.5 * w["head.b"] + 0.5 * old["head.b"])
    for code in ("import os", "open('/etc/passwd')", "import socket", "import subprocess",
                 "np.save('/tmp/x.npy', np.zeros(2))", "import sys; sys.exit(0)"):
        r = run_sandboxed(code, w, {"old": old}, [], timeout_s=30, cpu_seconds=10)
        assert not r["ok"] or r["error"], code
    for code, msg in (("working['head.b'] = np.zeros(3)", "shape"), ("working['head.b'][0] = np.inf", "non-finite"),
                      ("del working['head.b']", "exactly the layers")):
        r = run_sandboxed(code, w, {"old": old}, [], timeout_s=30, cpu_seconds=10)
        with pytest.raises(ValueError, match=msg):
            apply_working({k: v.copy() for k, v in w.items()}, r["working_out"])
    r = run_sandboxed("while True: pass", w, {"old": old}, [], timeout_s=30, cpu_seconds=2)
    assert "CPU-time" in r["error"]


def test_run_python_tool_hidden_unless_enabled():
    from wsl.llm.tools import tool_specs

    sc = toy_scenario(n_in=40)
    p = init_params(40, 16, 6, 0, arch="cnn1d")
    probe = ProbeSet(sc.tasks[1].x_train[:6], sc.tasks[1].y_train[:6], np.ones(6, int), np.ones(6, bool), np.arange(6))
    s = EditSession(sc, 1, p, {"old": p, "new": p}, probe, forward_budget=0, max_tool_calls=50,
                    output_unit_names={i: str(i) for i in range(6)})
    text, err = s.dispatch("run_python", {"code": "print(1)"})
    assert err and "not available" in text
    assert "run_python" not in [t["name"] for t in tool_specs(True, True, layers=s.layers)]
    s.sandbox_enabled = True
    assert "run_python" in [t["name"] for t in tool_specs(True, True, layers=s.layers, with_sandbox=True)]
    text, err = s.dispatch("run_python", {"code": "working['head.b'][:] = 1.0; print('done')"})
    assert not err and json.loads(text)["working_layers_changed"] == ["head.b"] and np.all(s.working["head.b"] == 1.0)
    assert len(s.sandbox_runs) == 1 and s.sandbox_runs[0]["code"].startswith("working")
    text, err = s.dispatch("run_python", {"code": "working['head.b'] = np.zeros(2)"})
    assert err and "shape" in text and np.all(s.working["head.b"] == 1.0)


def test_hypercl_main_net_matches_wsl_cnn():
    """The hypercl MainNetInterface wrapper of the 1-D CNN computes the same function as wsl.model."""
    import torch
    from wsl.baselines.hypernet_hypercl import Cnn1dMainNet

    p = init_params(40, 16, 10, 3, "cnn1d")
    m = Cnn1dMainNet(p)
    assert sum(int(np.prod(s)) for s in m.param_shapes) == 2986
    ws = [torch.from_numpy(p[k].T.copy() if k == "head.W" else p[k]) for k in p]
    x = np.random.default_rng(0).normal(size=(7, 40)).astype(np.float32)
    assert np.allclose(m.forward(torch.from_numpy(x), ws).numpy(), forward(p, x), atol=1e-5)
    q = m.to_params(ws)
    assert list(q) == list(p) and all(np.array_equal(q[k], p[k]) for k in p)


def test_hypercl_train_sequence_runs():
    """Two tiny class-IL tasks on 40-d inputs through the authors' hypernet + regulariser + entropy inference."""
    from wsl.baselines.hypernet_hypercl import HypercLConfig, train_sequence

    rng = np.random.default_rng(0)
    tasks = []
    for t in range(2):
        cls = list(range(5 * t, 5 * t + 5))
        x = rng.normal(size=(64, 40)).astype(np.float32)
        y = rng.choice(cls, 64)
        tasks.append(Task(t, "", cls, x, y, x[:16], y[:16], cls))
    sc = Scenario("toy/class", "toy", "class", 40, 10, tasks)
    p0 = init_params(40, 16, 10, 0, "cnn1d")
    out = train_sequence(sc, p0, HypercLConfig(epochs=2, batch_size=32), 0)
    assert out["R"].shape == (2, 2) and len(out["params_after"]) == 2
    assert list(out["params_after"][1]) == list(p0) and out["params_after"][1]["head.W"].shape == (80, 10)
    assert out["extra"]["n_chunks"] == 1 and out["extra"]["chunk_size_effective"] == 2986
    assert out["examples_seen"] == 2 * 2 * 64 and out["memory_floats"] == out["extra"]["hnet_params"]
