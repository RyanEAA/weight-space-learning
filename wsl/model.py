"""A tiny MLP kept as a plain dict of numpy arrays.

params = {"W1": (n_in, width), "b1": (width,), "W2": (width, n_out), "b2": (n_out,)}

The LLM, the weight-space baselines and the search baselines all operate on this
dict. Gradient baselines use the torch mirror ``TorchMLP`` and convert back and forth.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

Params = Dict[str, np.ndarray]
LAYER_ORDER = ["W1", "b1", "W2", "b2"]


def init_params(n_in: int, width: int, n_out: int, model_seed: int) -> Params:
    """Kaiming-uniform style init (same scheme as torch.nn.Linear) from ``model_seed``."""
    rng = np.random.default_rng([int(model_seed), 42])
    b1 = 1.0 / np.sqrt(n_in)
    b2 = 1.0 / np.sqrt(width)
    return {
        "W1": rng.uniform(-b1, b1, (n_in, width)).astype(np.float32),
        "b1": rng.uniform(-b1, b1, (width,)).astype(np.float32),
        "W2": rng.uniform(-b2, b2, (width, n_out)).astype(np.float32),
        "b2": rng.uniform(-b2, b2, (n_out,)).astype(np.float32),
    }


def copy_params(p: Params) -> Params:
    return {k: v.copy() for k, v in p.items()}


def forward(p: Params, x: np.ndarray, return_hidden: bool = False):
    h = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    logits = h @ p["W2"] + p["b2"]
    return (logits, h) if return_hidden else logits


def predict(p: Params, x: np.ndarray, active_outputs: Optional[List[int]] = None) -> np.ndarray:
    """Arg-max prediction; ``active_outputs`` restricts the arg-max (task-IL)."""
    logits = forward(p, x)
    if active_outputs is not None:
        mask = np.full(logits.shape[1], -np.inf, dtype=logits.dtype)
        mask[active_outputs] = 0.0
        logits = logits + mask
    return logits.argmax(1)


def accuracy(p: Params, x: np.ndarray, y: np.ndarray, active_outputs: Optional[List[int]] = None) -> float:
    if len(x) == 0:
        return float("nan")
    return float((predict(p, x, active_outputs) == y).mean())


def eval_task(p: Params, task, il_type: str) -> float:
    """Test accuracy on one task under the scenario's evaluation rule."""
    active = task.active_outputs if il_type == "task" else None
    return accuracy(p, task.x_test, task.y_test, active)


def eval_all(p: Params, scenario) -> np.ndarray:
    return np.array([eval_task(p, t, scenario.il_type) for t in scenario.tasks])


def flatten(p: Params) -> np.ndarray:
    return np.concatenate([p[k].ravel() for k in LAYER_ORDER])


def unflatten(vec: np.ndarray, like: Params) -> Params:
    out, i = {}, 0
    for k in LAYER_ORDER:
        n = like[k].size
        out[k] = vec[i:i + n].reshape(like[k].shape).astype(np.float32)
        i += n
    return out


def n_params(p: Params) -> int:
    return int(sum(v.size for v in p.values()))


def shuffle_hidden(p: Params, seed: int) -> Params:
    """Function-preserving permutation of the hidden units (contamination control).

    Permutes the columns of W1 / entries of b1 and the matching rows of W2, so the
    network computes exactly the same function but 'looks' different in the prompt.
    """
    rng = np.random.default_rng([int(seed), 2024])
    perm = rng.permutation(p["W1"].shape[1])
    return {"W1": p["W1"][:, perm].copy(), "b1": p["b1"][perm].copy(),
            "W2": p["W2"][perm, :].copy(), "b2": p["b2"].copy()}


# ----------------------------------------------------------------------------
# torch mirror (used by the gradient baselines only)
# ----------------------------------------------------------------------------

def to_torch(p: Params):
    import torch
    from torch import nn

    class TorchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            n_in, width = p["W1"].shape
            n_out = p["W2"].shape[1]
            self.fc1 = nn.Linear(n_in, width)
            self.fc2 = nn.Linear(width, n_out)
            with torch.no_grad():
                self.fc1.weight.copy_(torch.from_numpy(p["W1"].T))
                self.fc1.bias.copy_(torch.from_numpy(p["b1"]))
                self.fc2.weight.copy_(torch.from_numpy(p["W2"].T))
                self.fc2.bias.copy_(torch.from_numpy(p["b2"]))

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    return TorchMLP()


def from_torch(m) -> Params:
    return {"W1": m.fc1.weight.detach().numpy().T.copy(), "b1": m.fc1.bias.detach().numpy().copy(),
            "W2": m.fc2.weight.detach().numpy().T.copy(), "b2": m.fc2.bias.detach().numpy().copy()}
