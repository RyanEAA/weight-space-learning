"""Device selection (cuda, then mps, then cpu) and seeding, used by every cl_diffusion script."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device(prefer: str | None = None) -> torch.device:
    """``prefer`` (or $CL_DIFFUSION_DEVICE) forces a device; otherwise cuda > mps > cpu."""
    prefer = prefer or os.environ.get("CL_DIFFUSION_DEVICE")
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds cuda / mps generators


def sync(device: torch.device) -> None:
    """Wait for queued kernels, so wall-clock timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        import platform
        return f"Apple MPS ({platform.machine()}, {platform.platform()})"
    return "cpu"
