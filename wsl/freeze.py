"""Partial-freezing regimes for task B (C5 of the 2026-11-18 plan).

  full : every layer trains on task B (the main setting)
  last : only conv3 and the output layer train; conv1, conv2 stay as in W_A
  head : only the output layer trains; all conv layers stay as in W_A

The regime applies to W_B's fine-tuning AND to every method's own training from task B on
(gradient methods, the hypernetwork), to the search space of CMA-ES and to the harness
(edits to frozen layers are refused). Frozen layers are therefore identical in W_A, W_B and
every result.
"""
from __future__ import annotations

from typing import List

REGIMES = ("full", "last", "head")


def trainable_layers(regime: str, layers: List[str]) -> List[str]:
    if regime == "full":
        return list(layers)
    if regime == "last":
        return [k for k in layers if k.startswith("conv3") or k.startswith("head") or k in ("W2", "b2")]
    if regime == "head":
        return [k for k in layers if k.startswith("head") or k in ("W2", "b2")]
    raise ValueError(f"unknown freeze_regime {regime}; choose from {REGIMES}")


def frozen_layers(regime: str, layers: List[str]) -> List[str]:
    t = set(trainable_layers(regime, layers))
    return [k for k in layers if k not in t]
