"""Scripted version of the recipe the LLM wrote in the Gate 3 sandbox episodes, as a labelled
baseline ("fits; uses the probe set as training data"):

  start from the 0.5 * (W_A + W_B) average (repeat 1 started from W_B; both are reported),
  train the whole network with Adam on the 100 probe examples (real inputs of both tasks: the
  LLM reconstructed the old-digit inputs by inverting activations, the script uses the actual
  probes, which can only favour the script), with augmentation (random shift, scale, Gaussian
  noise, within-task mixup), loss = 10-way cross-entropy + temperature-2 distillation from W_A
  on old-digit inputs and from W_B on new-digit inputs; 300 steps, lr 1e-3.

Nothing here is available to the harness conditions; it quantifies what the recipe itself is
worth when executed deterministically, independent of the LLM.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model import Params, from_torch, to_torch
from .weightspace import EditContext, _lerp


def recipe_distill(ctx: EditContext, steps: int = 300, lr: float = 1e-3, T: float = 2.0, alpha_kd: float = 1.0,
                   start: str = "average") -> Params:
    pr = ctx.probe
    if ctx.new is None or len(pr) == 0:
        return {k: v.copy() for k, v in ctx.start.items()}
    rng = np.random.default_rng(int(ctx.rng.integers(1, 2**31 - 1)))
    torch.manual_seed(int(rng.integers(1, 2**31 - 1)))
    init = _lerp(ctx.old, ctx.new, 0.5) if start == "average" else {k: v.copy() for k, v in ctx.new.items()}
    model = to_torch(init)
    t_old, t_new = to_torch(ctx.old).eval(), to_torch(ctx.new).eval()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = pr.x.astype(np.float32); Y = pr.y; is_new = pr.is_new
    old_units = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs})
    new_units = list(ctx.scenario.tasks[ctx.t].active_outputs)
    n = len(X)
    for _ in range(steps):
        # augmentation: shift, scale, noise, within-task mixup
        xb = X.copy()
        shift = rng.integers(-2, 3, size=n)
        xb = np.stack([np.roll(x, int(s)) for x, s in zip(xb, shift)])
        xb = xb * rng.uniform(0.85, 1.15, size=(n, 1)).astype(np.float32) + rng.normal(0, 0.1, size=xb.shape).astype(np.float32)
        lam = rng.uniform(0.7, 1.0, size=(n, 1)).astype(np.float32)
        perm = np.arange(n)
        for grp in (np.flatnonzero(~is_new), np.flatnonzero(is_new)):
            perm[grp] = rng.permutation(grp)
        xmix = lam * xb + (1 - lam) * xb[perm]
        xt = torch.from_numpy(xmix); yt = torch.from_numpy(Y); yt2 = torch.from_numpy(Y[perm]); lt = torch.from_numpy(lam[:, 0])
        opt.zero_grad()
        logits = model(xt)
        ce = (lt * F.cross_entropy(logits, yt, reduction="none") + (1 - lt) * F.cross_entropy(logits, yt2, reduction="none")).mean()
        with torch.no_grad():
            p_old = F.softmax(t_old(xt)[:, old_units] / T, 1)
            p_new = F.softmax(t_new(xt)[:, new_units] / T, 1)
        m_old = torch.from_numpy(~is_new); m_new = torch.from_numpy(is_new)
        kd = 0.0
        if m_old.any():
            kd = kd + F.kl_div(F.log_softmax(logits[m_old][:, old_units] / T, 1), p_old[m_old], reduction="batchmean") * T * T
        if m_new.any():
            kd = kd + F.kl_div(F.log_softmax(logits[m_new][:, new_units] / T, 1), p_new[m_new], reduction="batchmean") * T * T
        loss = ce + alpha_kd * kd
        loss.backward()
        opt.step()
    ctx.extra["forward_passes_used"] = 0
    ctx.extra["forward_examples_used"] = 3 * steps * n + 2 * steps * n     # training + two teacher passes
    return from_torch(model.eval())


def recipe_distill_from_new(ctx: EditContext) -> Params:
    return recipe_distill(ctx, start="new")
