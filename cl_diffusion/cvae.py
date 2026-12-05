"""Conditional VAE generator for A-VAE (Deep Generative Replay with a VAE generator; Shin et al.,
2017 used a GAN, the VAE variant is the common lightweight choice, e.g. van de Ven et al. 2020)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CVAE(nn.Module):
    def __init__(self, n_classes: int = 10, z_dim: int = 32, side: int = 28, hidden: int = 400):
        super().__init__()
        self.n_classes, self.z_dim, self.side = n_classes, z_dim, side
        d = side * side
        self.enc = nn.Sequential(nn.Linear(d + n_classes, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, z_dim); self.logvar = nn.Linear(hidden, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim + n_classes, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def forward(self, x, y):                  # x in [0, 1], (B, 1, H, W)
        oh = F.one_hot(y, self.n_classes).float()
        h = self.enc(torch.cat([x.flatten(1), oh], 1))
        mu, lv = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        logits = self.dec(torch.cat([z, oh], 1))
        rec = F.binary_cross_entropy_with_logits(logits, x.flatten(1), reduction="sum") / len(x)
        kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(x)
        return rec + kl

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.z_dim, device=y.device)
        oh = F.one_hot(y, self.n_classes).float()
        return torch.sigmoid(self.dec(torch.cat([z, oh], 1))).view(-1, 1, self.side, self.side)
