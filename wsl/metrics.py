"""Continual-learning metrics and edit statistics.

R[i, j] = test accuracy on task j after training (or editing) through task i.
Rows i < j are accuracies on not-yet-seen tasks (used for forward transfer only).

  ACC  = mean_j R[T-1, j]                                  (average accuracy)
  BWT  = mean_{j<T-1} (R[T-1, j] - R[j, j])                 (Lopez-Paz & Ranzato 2017)
  FWT  = mean_{j>0}  (R[j-1, j] - b[j])                     (b[j]: random-init accuracy)
  FM   = mean_{j<T-1} max_{l<T-1} (R[l, j] - R[T-1, j])     (Chaudhry et al. 2018 forgetting)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats


def cl_metrics(R: np.ndarray, b: np.ndarray | None = None) -> Dict[str, float]:
    T = R.shape[0]
    out = {"ACC": float(np.nanmean(R[T - 1]))}
    if T > 1:
        out["BWT"] = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
        out["FM"] = float(np.mean([max(R[l, j] for l in range(T - 1)) - R[T - 1, j] for j in range(T - 1)]))
        if b is not None:
            out["FWT"] = float(np.mean([R[j - 1, j] - b[j] for j in range(1, T)]))
    else:
        out["BWT"] = out["FM"] = out["FWT"] = float("nan")
    out["ACC_new"] = float(np.mean([R[i, i] for i in range(T)]))  # mean plasticity
    return out


def edit_stats(before: Dict[str, np.ndarray], after: Dict[str, np.ndarray], tol: float = 1e-6) -> Dict[str, float]:
    """How much of the network an edit touched."""
    from .model import flatten

    a, b = flatten(before), flatten(after)
    delta = b - a
    changed = np.abs(delta) > tol
    return {
        "frac_changed": float(changed.mean()),
        "n_changed": int(changed.sum()),
        "rel_change": float(np.linalg.norm(delta) / (np.linalg.norm(a) + 1e-12)),
        "max_abs_change": float(np.abs(delta).max()) if delta.size else 0.0,
    }


def mean_ci(values, conf: float = 0.95):
    """Mean and half-width of a t-based confidence interval (NaN-safe)."""
    v = np.asarray([x for x in values if x == x], dtype=float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(v[0]), float("nan")
    h = stats.t.ppf((1 + conf) / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(h)
