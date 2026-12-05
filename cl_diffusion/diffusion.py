"""DDPM training (Ho et al., 2020; epsilon prediction, linear betas, T = 1000) and deterministic
DDIM sampling (Song et al., 2021; eta = 0) with classifier-free guidance (Ho & Salimans, 2022)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def _randn(shape, device, generator=None):
    """Noise drawn on the CPU from ``generator`` (reproducible across cuda / mps / cpu), then moved."""
    if generator is None:
        return torch.randn(shape, device=device)
    return torch.randn(shape, generator=generator).to(device)


class Schedule:
    def __init__(self, T: int = 1000, beta1: float = 1e-4, beta2: float = 0.02, device="cpu"):
        self.T = T
        betas = torch.linspace(beta1, beta2, T, dtype=torch.float32)
        self.abar = torch.cumprod(1.0 - betas, 0).to(device)

    def q_sample(self, x0, t, noise):
        a = self.abar[t].view(-1, *([1] * (x0.dim() - 1)))
        return a.sqrt() * x0 + (1 - a).sqrt() * noise


def ddpm_loss(eps_fn: Callable, sched: Schedule, x0, y, null_label: int, p_uncond: float = 0.1):
    """eps_fn(x_t, t, y) -> predicted noise. Labels are replaced by ``null_label`` with prob p_uncond."""
    t = torch.randint(0, sched.T, (len(x0),), device=x0.device)
    noise = torch.randn_like(x0)
    drop = torch.rand(len(y), device=y.device) < p_uncond
    y = torch.where(drop, torch.full_like(y, null_label), y)
    return F.mse_loss(eps_fn(sched.q_sample(x0, t, noise), t, y), noise)


@torch.no_grad()
def ddim_sample(eps_fn: Callable, sched: Schedule, y, shape, steps: int = 25, guidance: float = 2.0,
                null_label: int = None, x_T=None, t_start: int = None, generator=None):
    """Deterministic DDIM from x_T (or from a noised input when ``t_start`` < T, SDEdit-style).
    Guided noise: (1 + w) eps(x, y) - w eps(x, null)."""
    dev = y.device
    T = sched.T if t_start is None else t_start
    ts = torch.linspace(T - 1, 0, steps, device=dev).round().long()
    x = _randn((len(y),) + tuple(shape), dev, generator) if x_T is None else x_T
    for i, t in enumerate(ts):
        tt = t.repeat(len(y))
        if guidance and guidance > 0:
            e = eps_fn(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, torch.full_like(y, null_label)]))
            ec, eu = e.chunk(2)
            eps = (1 + guidance) * ec - guidance * eu
        else:
            eps = eps_fn(x, tt, y)
        a = sched.abar[t]
        a_prev = sched.abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()       # keep eps consistent with the clipped x0
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x


@torch.no_grad()
def denoising_error(eps_fn: Callable, sched: Schedule, x0, y, n_t: int = 32, generator=None):
    """Mean epsilon-MSE of x0 under label y over n_t random (t, noise) draws: the diffusion-classifier
    score of Li et al. (ICCV 2023); lower = more likely class. The same (t, noise) draws should be
    reused across candidate labels (pass the same generator state)."""
    errs = torch.zeros(len(x0), device=x0.device)
    for _ in range(n_t):
        t = torch.randint(0, sched.T, (len(x0),), generator=generator).to(x0.device)
        noise = _randn(x0.shape, x0.device, generator)
        e = eps_fn(sched.q_sample(x0, t, noise), t, y)
        errs += ((e - noise) ** 2).flatten(1).mean(1)
    return errs / n_t
