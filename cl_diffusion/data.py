"""Split MNIST (28x28) with a fixed validation split, and MNIST-1D, for the diffusion experiments.

Split MNIST: 5 tasks of class pairs (0/1, 2/3, 4/5, 6/7, 8/9). Validation = a stratified 10 % of
the official training set drawn with rng [data_seed, 4242] (same split for every method of a seed);
the official test set is only used for final reporting. Images are returned in [0, 1]; the
diffusion models work in [-1, 1] (``to_model`` / ``from_model``).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SPLIT_MNIST_TASKS: List[Tuple[int, ...]] = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
VAL_FRAC = 0.1


@dataclass
class TaskData:
    classes: Tuple[int, ...]
    x_train: np.ndarray            # (N, C, H, W) or (N, C, L), float32 in [0, 1] (MNIST-1D: standardised)
    y_train: np.ndarray            # global labels
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


@dataclass
class SplitData:
    name: str
    tasks: List[TaskData]
    shape: Tuple[int, ...]         # per-example shape (C, H, W) / (C, L)
    x_train_all: np.ndarray        # all classes (for the evaluation classifier only)
    y_train_all: np.ndarray
    x_val_all: np.ndarray
    y_val_all: np.ndarray


def _val_split(y: np.ndarray, data_seed: int, frac: float = VAL_FRAC):
    rng = np.random.default_rng([int(data_seed), 4242])
    val = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        val.append(idx[: int(round(frac * len(idx)))])
    val = np.sort(np.concatenate(val))
    mask = np.zeros(len(y), bool); mask[val] = True
    return np.flatnonzero(~mask), val


def split_mnist(data_seed: int, tasks=SPLIT_MNIST_TASKS) -> SplitData:
    d = np.load(os.path.join(ROOT, "data", "mnist_28x28.npz"))
    xtr, ytr = d["x_train"].reshape(-1, 1, 28, 28).astype(np.float32), d["y_train"]
    xte, yte = d["x_test"].reshape(-1, 1, 28, 28).astype(np.float32), d["y_test"]
    tr, va = _val_split(ytr, data_seed)
    xt, yt, xv, yv = xtr[tr], ytr[tr], xtr[va], ytr[va]
    out = []
    for cls in tasks:
        m_t, m_v, m_e = np.isin(yt, cls), np.isin(yv, cls), np.isin(yte, cls)
        out.append(TaskData(tuple(cls), xt[m_t], yt[m_t], xv[m_v], yv[m_v], xte[m_e], yte[m_e]))
    return SplitData("split_mnist", out, (1, 28, 28), xt, yt, xv, yv)


def mnist1d(data_seed: int) -> SplitData:
    """MNIST-1D, task A = 0-4, task B = 5-9, train / val / test from wsl.data (val=True split)."""
    from wsl.data import make_scenario
    sc = make_scenario("mnist1d", "class", data_seed, n_tasks=2, classes_per_task=5, val=True)
    out = []
    for t in sc.tasks:
        f = lambda a: a.reshape(len(a), 1, -1).astype(np.float32)
        out.append(TaskData(tuple(int(c) for c in np.unique(t.y_train)), f(t.x_train), t.y_train,
                            f(t.x_val), t.y_val, f(t.x_test), t.y_test))
    xa = np.concatenate([t.x_train for t in out]); ya = np.concatenate([t.y_train for t in out])
    xv = np.concatenate([t.x_val for t in out]); yv = np.concatenate([t.y_val for t in out])
    return SplitData("mnist1d", out, out[0].x_train.shape[1:], xa, ya, xv, yv)


def to_model(x):
    return x * 2.0 - 1.0


def from_model(x):
    return (x + 1.0) / 2.0
