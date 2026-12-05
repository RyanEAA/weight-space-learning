"""Training loops shared by the stage scripts: plain class-conditional denoiser and the
hypernetwork-conditioned denoiser (with hypercl's output regulariser for t > 0)."""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import numpy as np
import torch

from .data import to_model
from .device import sync
from .diffusion import Schedule, ddpm_loss
from .hyper import HnetDenoiser, hreg, opstep


def _batches(x, y, bs, steps, seed):
    g = torch.Generator().manual_seed(seed)
    X, Y = torch.from_numpy(x), torch.from_numpy(y).long()
    n, s = len(X), 0
    perm = torch.randperm(n, generator=g)
    for _ in range(steps):
        if s + bs > n:
            perm, s = torch.randperm(n, generator=g), 0
        i = perm[s:s + bs]; s += bs
        yield X[i], Y[i]


def train_class_denoiser(model, x, y_local, device, steps=4000, bs=128, lr=2e-4, p_uncond=0.1, seed=0,
                         log=print, log_every=500) -> Dict:
    """x in [0, 1]; y_local in [0, n_classes). Returns timing / loss stats."""
    model.to(device).train()
    sched = Schedule(device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    null = model.n_classes
    losses = []
    sync(device); t0 = time.time()
    for it, (xb, yb) in enumerate(_batches(x, y_local, bs, steps, seed)):
        xb, yb = to_model(xb.to(device)), yb.to(device)
        loss = ddpm_loss(model, sched, xb, yb, null, p_uncond)
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 50 == 0:
            losses.append(loss.item())
        if (it + 1) % log_every == 0:
            log(f"  step {it + 1}/{steps} loss {np.mean(losses[-10:]):.4f} ({time.time() - t0:.0f}s)")
    sync(device)
    model.eval()
    return {"train_s": time.time() - t0, "steps": steps, "batch": bs, "final_loss": float(np.mean(losses[-10:])) if losses else float("nan")}


def train_hnet_denoiser(model: HnetDenoiser, task_id: int, x, y_local, device, steps=4000, bs=128, lr=2e-4,
                        lr_emb: Optional[float] = None, p_uncond=0.1, beta=0.01, lookahead=True,
                        train_backbone: bool = True, train_theta: bool = True, seed=0, log=print,
                        log_every=500) -> Dict:
    """Train task ``task_id``: its embedding always; theta unless ``train_theta`` is False (B-embed-only
    after task 1); the backbone only if ``train_backbone`` (task 1). For t > 0 and beta > 0 the output
    regulariser keeps h(e_j, theta) of earlier tasks at their stored targets (hypercl
    calc_fix_target_reg, look-ahead dTheta from calc_delta_theta). Logs the regulariser per step."""
    model.to(device).train()
    sched = Schedule(device=device)
    hnet = model.hnet
    theta = list(hnet.theta)
    opt_theta = torch.optim.Adam(theta + (list(model.backbone_parameters()) if train_backbone else []), lr=lr) \
        if train_theta else None
    for p in model.backbone_parameters():
        p.requires_grad_(train_backbone)
    for p in theta:
        p.requires_grad_(train_theta)
    emb = hnet.get_task_emb(task_id)
    opt_emb = torch.optim.Adam([emb], lr=lr_emb or lr)
    calc_reg = task_id > 0 and beta > 0 and train_theta
    targets = hreg.get_current_targets(task_id, hnet) if calc_reg else None
    null = model.null_label
    losses, regs = [], []
    sync(device); t0 = time.time()
    for it, (xb, yb) in enumerate(_batches(x, y_local, bs, steps, seed)):
        xb, yb = to_model(xb.to(device)), yb.to(device)
        if opt_theta is not None:
            opt_theta.zero_grad()
        opt_emb.zero_grad()
        w = model.generated(task_id)
        loss = ddpm_loss(lambda a, t, y: model.eps(a, t, y, task_id, weights=w), sched, xb, yb, null, p_uncond)
        loss.backward(retain_graph=calc_reg)
        if calc_reg:
            # calc_delta_theta must see theta's optimizer only (look-ahead of the hypernetwork step)
            dTheta = opstep.calc_delta_theta(_theta_only(opt_theta, theta), False, lr=lr, detach_dt=True) \
                if lookahead else None
            loss_reg = beta * hreg.calc_fix_target_reg(hnet, task_id, targets=targets, dTheta=dTheta)
            loss_reg.backward()
            regs.append(float(loss_reg.item()) / beta)
        if opt_theta is not None:
            opt_theta.step()
        opt_emb.step()
        if (it + 1) % 50 == 0:
            losses.append(loss.item())
        if (it + 1) % log_every == 0:
            msg = f"  [hnet t{task_id}] step {it + 1}/{steps} loss {np.mean(losses[-10:]) if losses else float('nan'):.4f}"
            if regs:
                msg += f" reg {np.mean(regs[-log_every:]):.3e}"
            log(msg + f" ({time.time() - t0:.0f}s)")
    sync(device)
    model.eval()
    return {"train_s": time.time() - t0, "steps": steps, "batch": bs, "final_loss": float(np.mean(losses[-10:])),
            "reg_curve": regs[::10]}


class _theta_only:
    """View of the theta+backbone Adam optimizer restricted to theta (for calc_delta_theta, which
    returns one delta per parameter of the optimizer and must match hnet.theta)."""

    def __new__(cls, opt, theta):
        ids = {id(p) for p in theta}
        sub = torch.optim.Adam([p for g in opt.param_groups for p in g["params"] if id(p) in ids],
                               lr=opt.param_groups[0]["lr"], betas=opt.param_groups[0]["betas"])
        for p in sub.param_groups[0]["params"]:
            if p in opt.state:
                sub.state[p] = opt.state[p]
        return sub


def save_ckpt(path, **objs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({k: (v.state_dict() if hasattr(v, "state_dict") else v) for k, v in objs.items()}, path + ".tmp")
    os.replace(path + ".tmp", path)
