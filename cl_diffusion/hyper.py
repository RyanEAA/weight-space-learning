"""Experiment B: a hypernetwork that generates the task-specific part of the denoiser.

Design (ii) of Stage 0 ("shared backbone + generated conditioning"): the hypernetwork is hypercl's
``ChunkedHyperNetworkHandler`` (von Oswald et al., ICLR 2020; vendored in third_party/hypercl). For
task t it maps the learned task embedding e_t (plus its chunk embeddings) to
  * the within-task class table: (classes_per_task + 1) x emb_dim vectors (last row = null class
    for classifier-free guidance), and
  * one FiLM vector (gamma, beta) per residual block of the shared UNet.
Old tasks are protected by hypercl's output regulariser ``calc_fix_target_reg`` with the Adam
look-ahead ``calc_delta_theta`` (exactly as in their train_splitMNIST.py). The regulariser only
covers generated weights, so the shared backbone is trained on task 1 and frozen afterwards
(Stage 0 decision; see results/diffusion/stage0_design.md).

Design (i) ("chunked full weights", the hypernetwork generates every denoiser weight) is available
for parameter counting via ``full_weight_hnet``.
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import List

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYPERCL_DIR = os.path.join(ROOT, "third_party", "hypercl")
if HYPERCL_DIR not in sys.path:
    sys.path.insert(0, HYPERCL_DIR)

from mnist.chunked_hyper_model import ChunkedHyperNetworkHandler        # noqa: E402
from utils import hnet_regularizer as hreg                              # noqa: E402,F401
from utils import optim_step as opstep                                  # noqa: E402,F401

from .unet import UNet  # noqa: E402

warnings.filterwarnings("ignore", message=".*deprecated.*", category=UserWarning, module="utils.optim_step")

FILM_SCALE = 0.1          # generated FiLM vectors are multiplied by this (keeps the init near identity)


def build_chunked_hnet(target_shapes: List[List[int]], n_tasks: int, chunk_dim: int, layers=(100, 100),
                       te_dim: int = 32, ce_dim: int = 32) -> ChunkedHyperNetworkHandler:
    """hypercl's chunked hypernetwork with the init of their train_utils._generate_classifier
    (Xavier-uniform weights, zero biases, N(0, 1) task and chunk embeddings)."""
    n_target = int(sum(np.prod(s) for s in target_shapes))
    chunk = int(min(chunk_dim, n_target))
    h = ChunkedHyperNetworkHandler(target_shapes, n_tasks, chunk_dim=chunk, layers=list(layers),
                                   activation_fn=nn.ReLU(), te_dim=te_dim, ce_dim=ce_dim,
                                   dropout_rate=-1, noise_dim=-1, temb_std=-1)
    for W in h.parameters():
        if W.ndimension() == 1:
            nn.init.constant_(W, 0)
        else:
            nn.init.xavier_uniform_(W)
    for temb in h.get_task_embs():
        nn.init.normal_(temb, mean=0., std=1.)
    for emb in h.chunk_embeddings:
        nn.init.normal_(emb, mean=0., std=1.)
    return h


class HnetDenoiser(nn.Module):
    """Shared UNet backbone + hypernetwork-generated class table and per-block task FiLM."""

    def __init__(self, n_tasks: int, classes_per_task: int, dims: int = 2, ch=(32, 64, 64), emb_dim: int = 128,
                 chunk_dim: int = 1000, hnet_layers=(100, 100), te_dim: int = 32, ce_dim: int = 32):
        super().__init__()
        self.unet = UNet(dims, 1, ch, emb_dim)
        self.cpt = classes_per_task
        self.target_shapes = [[classes_per_task + 1, emb_dim]] + [[d] for d in self.unet.film_dims()]
        self.hnet = build_chunked_hnet(self.target_shapes, n_tasks, chunk_dim, hnet_layers, te_dim, ce_dim)

    @property
    def null_label(self) -> int:
        return self.cpt

    def generated(self, task_id: int, dTheta=None):
        return self.hnet.forward(task_id=task_id, dTheta=dTheta)

    def eps(self, x, t, y_local, task_id: int, weights=None):
        """y_local in [0, classes_per_task]; classes_per_task = null class."""
        w = self.generated(task_id) if weights is None else weights
        table, films = w[0], [f * FILM_SCALE for f in w[1:]]
        return self.unet(x, t, table[y_local], films)

    def backbone_parameters(self):
        return self.unet.parameters()


def full_weight_hnet(unet: UNet, n_tasks: int, chunk_dim: int = 4000, layers=(100, 100), te_dim: int = 32,
                     ce_dim: int = 32) -> ChunkedHyperNetworkHandler:
    """Design (i): a chunked hypernetwork that outputs every UNet weight (parameter counting only)."""
    shapes = [list(p.shape) for p in unet.parameters()]
    return build_chunked_hnet(shapes, n_tasks, chunk_dim, layers, te_dim, ce_dim)
