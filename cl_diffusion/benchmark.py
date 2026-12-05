#!/usr/bin/env python
"""Micro-benchmarks for the compute estimate (Stage 1), on the current device (cuda > mps > cpu).

Measures seconds per training step for the step types the later stages use but Stage 1 does not
run end to end (hnet task t > 0 with frozen backbone + output regulariser, A-diff replay steps at
double batch, the 1-D denoiser, the match classifier), and generation throughput at 10/25/50 DDIM
steps. Random tensors of the right shapes are used: only timing matters here.

    .venv/bin/python -m cl_diffusion.benchmark --out results/diffusion/stage1/seed0/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .classifiers import MatchNet
from .device import device_name, get_device, seed_all, sync
from .diffusion import Schedule, ddim_sample, ddpm_loss
from .hyper import HnetDenoiser
from .train import train_hnet_denoiser
from .unet import ClassDenoiser


def per_step(fn, n, dev, warm=10):
    for _ in range(warm):
        fn()
    sync(dev); t0 = time.time()
    for _ in range(n):
        fn()
    sync(dev)
    return (time.time() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    dev = get_device(); seed_all(0)
    res = {"device": str(dev), "device_name": device_name(dev), "torch": torch.__version__}
    sched = Schedule(device=dev)

    def denoiser_step(model, bs, shape, n_cls):
        opt = torch.optim.Adam(model.parameters(), lr=2e-4)
        x = torch.rand((bs,) + shape, device=dev) * 2 - 1; y = torch.randint(0, n_cls, (bs,), device=dev)

        def f():
            loss = ddpm_loss(model, sched, x, y, n_cls); opt.zero_grad(); loss.backward(); opt.step()
        return f

    m2 = ClassDenoiser(10).to(dev)
    res["s_per_step_2d_bs128"] = per_step(denoiser_step(m2, 128, (1, 28, 28), 10), a.n, dev)
    res["s_per_step_2d_bs256"] = per_step(denoiser_step(m2, 256, (1, 28, 28), 10), a.n, dev)   # A-diff 1:1 replay
    res["s_per_step_2d_bs384"] = per_step(denoiser_step(m2, 384, (1, 28, 28), 10), a.n // 2, dev)  # 2:1 replay
    m1 = ClassDenoiser(10, dims=1).to(dev)
    res["s_per_step_1d_bs128"] = per_step(denoiser_step(m1, 128, (1, 40), 10), a.n, dev)
    res["s_per_step_1d_bs256"] = per_step(denoiser_step(m1, 256, (1, 40), 10), a.n, dev)

    # hnet: task 0 (backbone trains), task 3 (frozen backbone, regulariser over 3 earlier tasks)
    h = HnetDenoiser(5, 2).to(dev)
    xs = np.random.rand(4000, 1, 28, 28).astype(np.float32); ys = np.random.randint(0, 2, 4000)
    quiet = lambda *_: None
    r0 = train_hnet_denoiser(h, 0, xs, ys, dev, steps=a.n, log=quiet)
    for t in (1, 2):
        train_hnet_denoiser(h, t, xs, ys, dev, steps=5, train_backbone=False, log=quiet)
    r3 = train_hnet_denoiser(h, 3, xs, ys, dev, steps=a.n, train_backbone=False, log=quiet)
    r3e = train_hnet_denoiser(h, 3, xs, ys, dev, steps=a.n, train_backbone=False, train_theta=False, log=quiet)
    res["s_per_step_hnet_task0_bs128"] = r0["train_s"] / a.n
    res["s_per_step_hnet_task3_reg_bs128"] = r3["train_s"] / a.n
    res["s_per_step_hnet_embed_only_bs128"] = r3e["train_s"] / a.n

    mt = MatchNet().to(dev); opt = torch.optim.Adam(mt.parameters(), lr=1e-3)
    xa = torch.rand(128, 1, 28, 28, device=dev); xb = torch.rand(128, 1, 28, 28, device=dev)
    yl = (torch.rand(128, device=dev) > 0.5).float()

    def mstep():
        loss = F.binary_cross_entropy_with_logits(mt(xa, xb), yl); opt.zero_grad(); loss.backward(); opt.step()
    res["s_per_step_match_bs128"] = per_step(mstep, a.n, dev)

    m2.eval(); m1.eval()
    for name, m, shape in (("2d", m2, (1, 28, 28)), ("1d", m1, (1, 40))):
        for st in (10, 25, 50):
            y = torch.zeros(500, dtype=torch.long, device=dev)
            ddim_sample(m, sched, y[:8], shape, 2, 1.0, 10)
            sync(dev); t0 = time.time()
            ddim_sample(m, sched, y, shape, st, 1.0, 10)
            sync(dev)
            res[f"s_per_1000_samples_{name}_cfg_steps{st}"] = 2 * (time.time() - t0)
        # throughput in denoiser evaluations per second (batch 1000 = 500 x 2 for CFG)
        res[f"nfe_per_s_{name}"] = 1000 * 25 * 2 / res[f"s_per_1000_samples_{name}_cfg_steps25"]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
