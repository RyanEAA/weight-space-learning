"""Evaluation classifier (frozen judge of sample quality), FID-style distance, and the Siamese
match classifier of B2.

The evaluation classifier is trained once per (dataset, data seed) on the real training split of all
classes, selected on the validation split, and then frozen. It is never used to train anything else;
its penultimate features (128-d) define the FID-style distance.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch import nn


def _conv(dims):
    return nn.Conv2d if dims == 2 else nn.Conv1d


def _pool(dims):
    return nn.MaxPool2d(2) if dims == 2 else nn.MaxPool1d(2)


class EvalNet(nn.Module):
    def __init__(self, dims: int = 2, in_ch: int = 1, side: int = 28, n_classes: int = 10, feat: int = 128):
        super().__init__()
        C = _conv(dims)
        self.body = nn.Sequential(C(in_ch, 32, 3, padding=1), nn.ReLU(), _pool(dims),
                                  C(32, 64, 3, padding=1), nn.ReLU(), _pool(dims), nn.Flatten())
        n_flat = 64 * (side // 4) ** dims
        self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(n_flat, feat), nn.ReLU())
        self.head = nn.Linear(feat, n_classes)

    def features(self, x):
        return self.fc(self.body(x))

    def forward(self, x):
        return self.head(self.features(x))


class MatchNet(nn.Module):
    """Binary "same class?" classifier on the channel-concatenated pair (input, candidate)
    (Siamese-style; Koch et al., 2015 use twin towers, we concatenate so the network can compare
    pixels directly)."""

    def __init__(self, dims: int = 2, side: int = 28, width: int = 32):
        super().__init__()
        C = _conv(dims)
        self.body = nn.Sequential(C(2, width, 3, padding=1), nn.ReLU(), _pool(dims),
                                  C(width, 2 * width, 3, padding=1), nn.ReLU(), _pool(dims), nn.Flatten(),
                                  nn.Linear(2 * width * (side // 4) ** dims, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, a, b):
        return self.body(torch.cat([a, b], 1)).squeeze(1)


def train_classifier(net, x, y, xv, yv, device, epochs=5, bs=128, lr=1e-3, seed=0, log=print):
    """Adam on (x, y); keeps the epoch with the best validation accuracy. Returns (net, val_acc)."""
    g = torch.Generator().manual_seed(seed)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X, Y = torch.from_numpy(x), torch.from_numpy(y).long()
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        for s in range(0, len(X), bs):
            i = perm[s:s + bs]
            loss = F.cross_entropy(net(X[i].to(device)), Y[i].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = accuracy(net, xv, yv, device)
        log(f"  eval-classifier epoch {ep}: val acc {acc:.4f}")
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    return net, best


@torch.no_grad()
def predict(net, x, device, bs=1000):
    net.eval()
    out = []
    for s in range(0, len(x), bs):
        xb = x[s:s + bs]
        xb = torch.from_numpy(xb) if isinstance(xb, np.ndarray) else xb
        out.append(net(xb.to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def accuracy(net, x, y, device) -> float:
    return float((predict(net, x, device) == np.asarray(y)).mean())


@torch.no_grad()
def features(net, x, device, bs=1000) -> np.ndarray:
    net.eval()
    out = []
    for s in range(0, len(x), bs):
        xb = x[s:s + bs]
        xb = torch.from_numpy(xb) if isinstance(xb, np.ndarray) else xb
        out.append(net.features(xb.to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def frechet_distance(fa: np.ndarray, fb: np.ndarray) -> float:
    """FID-style distance between two feature sets (Gaussian fit, Heusel et al. 2017 formula),
    computed in the evaluation classifier's feature space (not Inception)."""
    mu1, mu2 = fa.mean(0), fb.mean(0)
    s1, s2 = np.cov(fa, rowvar=False), np.cov(fb, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
