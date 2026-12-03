"""Partial-freezing regimes for task B (C5 of the 2026-11-18 plan).

  full : every layer trains on task B (the main setting)
  last : only the last hidden layer and the output layer train (CNN: conv3 + head; MLP with
         two or more hidden layers: last hidden layer + output layer); earlier layers stay as in W_A
  head : only the output layer trains; all other layers stay as in W_A

For the one-hidden-layer ``mlp`` (W1, W2) 'last' equals 'head' (unchanged since 2026-11-18).
Depth-aware since 2026-12 (extension): the output layer is the highest-numbered dense layer
(W2 for mlp, W3 for mlp2, W4 for mlp3) and the last hidden layer the one before it; for the
3k CNN of the main results the regimes are exactly as before.

The regime applies to W_B's fine-tuning AND to every method's own training from task B on
(gradient methods, the hypernetwork), to the search space of CMA-ES and to the harness
(edits to frozen layers are refused). Frozen layers are therefore identical in W_A, W_B and
every result.
"""
from __future__ import annotations

from typing import List

REGIMES = ("full", "last", "head")


def _dense_depth(layers: List[str]) -> int:
    n = 0
    while f"W{n + 1}" in layers:
        n += 1
    return n


def trainable_layers(regime: str, layers: List[str]) -> List[str]:
    if regime not in REGIMES:
        raise ValueError(f"unknown freeze_regime {regime}; choose from {REGIMES}")
    if regime == "full":
        return list(layers)
    if "W1" in layers:                                      # MLPs
        n = _dense_depth(layers)
        keep = {f"W{n}", f"b{n}"}
        if regime == "last" and n >= 3:
            keep |= {f"W{n - 1}", f"b{n - 1}"}
        return [k for k in layers if k in keep]
    convs = sorted({k.split(".")[0] for k in layers if k.startswith("conv")}, key=lambda c: int(c[4:]))
    last_conv = convs[-1] if convs else None
    if regime == "last":
        return [k for k in layers if k.startswith("head") or (last_conv and k.split(".")[0] == last_conv)]
    return [k for k in layers if k.startswith("head")]


def frozen_layers(regime: str, layers: List[str]) -> List[str]:
    t = set(trainable_layers(regime, layers))
    return [k for k in layers if k not in t]
