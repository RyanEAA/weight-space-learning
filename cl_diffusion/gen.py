"""Continual generators for Stages 2-4 with one interface (A-diff, A-VAE, A-per-task, B-reg,
B-embed-only, and design (i) for the Stage 2 comparison), plus shared sampling / quality helpers.

Every generator works in the "unit" space of ``data.py`` (images in [0, 1]; for MNIST-1D the
standardised signal is mapped to unit space by ``to_unit`` so that the denoisers' fixed [0, 1] ->
[-1, 1] map gives x / 4, i.e. +-1 covers +-4 standard deviations, > 99.9 % of MNIST-1D values).

Interface (task t, within-task labels ``y_local`` in [0, classes_per_task)):
    gen.train_task(t, x_unit, y_local, log) -> stats dict       (no real data of earlier tasks)
    gen.eps_fn(t) -> (eps(x, tt, y_local_or_null), null_label)
    gen.sample(t, y_local, steps, guidance, seed) -> np.ndarray in unit space
    gen.state_dict() / gen.load_state_dict(sd)
"""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from .classifiers import features, frechet_distance, predict
from .cvae import CVAE
from .data import from_model, to_model
from .device import seed_all, sync
from .diffusion import Schedule, ddim_sample, ddpm_loss
from .hyper import HnetDenoiser, build_chunked_hnet
from .train import train_hnet_denoiser
from .unet import ClassDenoiser, UNet

MNIST1D_SCALE = 4.0


def to_unit(x: np.ndarray, dataset: str) -> np.ndarray:
    return x if dataset == "split_mnist" else ((x / MNIST1D_SCALE + 1.0) / 2.0).astype(np.float32)


def from_unit(u: np.ndarray, dataset: str) -> np.ndarray:
    return u if dataset == "split_mnist" else ((2.0 * u - 1.0) * MNIST1D_SCALE).astype(np.float32)


def _batches(arrs: Sequence[np.ndarray], bs: int, steps: int, seed: int):
    """Endless shuffled mini-batches (reshuffled each pass) over aligned arrays."""
    g = torch.Generator().manual_seed(seed)
    T = [torch.from_numpy(a) for a in arrs]
    n, s = len(T[0]), 0
    perm = torch.randperm(n, generator=g)
    for _ in range(steps):
        if s + bs > n:
            perm, s = torch.randperm(n, generator=g), 0
        i = perm[s:s + bs]; s += bs
        yield [t[i] for t in T]


@torch.no_grad()
def sample_eps(eps_fn, null, y_local: np.ndarray, shape, device, steps=25, guidance=0.0, seed=0, bs=1000) -> np.ndarray:
    g = torch.Generator().manual_seed(int(seed))
    sched = Schedule(device=device)
    out = []
    for s in range(0, len(y_local), bs):
        y = torch.from_numpy(np.asarray(y_local[s:s + bs])).long().to(device)
        out.append(from_model(ddim_sample(eps_fn, sched, y, shape, steps, guidance, null, generator=g)).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0,) + tuple(shape), np.float32)


class Generator:
    name = "base"

    def __init__(self, n_tasks, cpt, shape, device, steps=4000, lr=3e-4, bs=128, seed=0):
        self.n_tasks, self.cpt, self.shape, self.device = n_tasks, cpt, tuple(shape), device
        self.steps, self.lr, self.bs, self.seed = steps, lr, bs, seed
        self.dims = len(shape) - 1

    def sample(self, t, y_local, steps=25, guidance=0.0, seed=0):
        eps, null = self.eps_fn(t)
        return sample_eps(eps, null, y_local, self.shape, self.device, steps, guidance, seed)


# ------------------------------------------------------------------------------------------
# A: one class-conditional denoiser with self-replay (DDGR-style)
# ------------------------------------------------------------------------------------------
class ADiff(Generator):
    """Labels are global (t * cpt + local); before task t a frozen copy generates a replay set of
    old classes (size = ``replay_frac`` x the new task's training set, classes balanced) and every
    step uses ``bs`` real + ``ratio`` x ``bs`` replayed examples."""
    name = "a_diff"

    def __init__(self, *a, ratio=1.0, replay_frac=1.0, replay_steps=25, **k):
        super().__init__(*a, **k)
        self.n_classes = self.n_tasks * self.cpt
        self.model = ClassDenoiser(self.n_classes, dims=self.dims).to(self.device)
        self.ratio, self.replay_frac, self.replay_steps = ratio, replay_frac, replay_steps

    def eps_fn(self, t):
        off, null_g = t * self.cpt, self.n_classes

        def eps(x, tt, y):
            yg = torch.where(y >= self.cpt, torch.full_like(y, null_g), y + off)
            return self.model(x, tt, yg)
        return eps, self.cpt

    def train_task(self, t, x, y_local, log=print):
        dev = self.device
        st: Dict = {"replay_n": 0, "replay_gen_s": 0.0}
        yg = (y_local + t * self.cpt).astype(np.int64)
        xr = yr = None
        if t > 0:
            frozen = copy.deepcopy(self.model).eval()
            n = int(round(self.replay_frac * len(x)))
            rng = np.random.default_rng([self.seed, t, 91])
            yr = rng.integers(0, t * self.cpt, n).astype(np.int64)
            sync(dev); t0 = time.time()
            xr = sample_eps(lambda a, b, c: frozen(a, b, c), self.n_classes, yr, self.shape, dev, self.replay_steps, 0.0,
                            seed=self.seed * 1000 + t)
            sync(dev); st.update(replay_n=n, replay_gen_s=time.time() - t0)
            del frozen
            log(f"  [a_diff t{t}] replay set {n} samples of classes 0-{t * self.cpt - 1} in {st['replay_gen_s']:.0f}s")
        sched = Schedule(device=dev)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        real = _batches([x, yg], self.bs, self.steps, self.seed * 100 + t)
        rep = _batches([xr, yr], int(round(self.ratio * self.bs)), self.steps, self.seed * 100 + t + 50) if xr is not None else None
        losses = []
        sync(dev); t0 = time.time()
        for it, (xb, yb) in enumerate(real):
            if rep is not None:
                xb2, yb2 = next(rep)
                xb, yb = torch.cat([xb, xb2]), torch.cat([yb, yb2])
            loss = ddpm_loss(self.model, sched, to_model(xb.to(dev)), yb.long().to(dev), self.n_classes)
            opt.zero_grad(); loss.backward(); opt.step()
            if (it + 1) % 50 == 0:
                losses.append(loss.item())
            if (it + 1) % 1000 == 0:
                log(f"  [a_diff t{t}] step {it + 1}/{self.steps} loss {np.mean(losses[-10:]):.4f} ({time.time() - t0:.0f}s)")
        sync(dev); self.model.eval()
        st.update(train_s=time.time() - t0, final_loss=float(np.mean(losses[-10:])))
        return st

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)


class AVAE(Generator):
    """Conditional VAE with the same self-replay loop (DGR with a VAE generator)."""
    name = "a_vae"

    def __init__(self, *a, ratio=1.0, replay_frac=1.0, vae_lr=1e-3, **k):
        super().__init__(*a, **k)
        self.n_classes = self.n_tasks * self.cpt
        side = self.shape[-1]
        self.model = _CVAEAny(self.n_classes, int(np.prod(self.shape)), self.shape).to(self.device)
        self.ratio, self.replay_frac, self.vae_lr = ratio, replay_frac, vae_lr

    def eps_fn(self, t):
        raise NotImplementedError("A-VAE is not a diffusion model")

    @torch.no_grad()
    def sample(self, t, y_local, steps=None, guidance=None, seed=0):
        return self._sample_global(np.asarray(y_local) + t * self.cpt, seed)

    @torch.no_grad()
    def _sample_global(self, yg, seed, model=None):
        m = model or self.model
        torch.manual_seed(int(seed))
        out = []
        for s in range(0, len(yg), 2000):
            out.append(m.sample(torch.from_numpy(np.asarray(yg[s:s + 2000])).long().to(self.device)).cpu())
        return torch.cat(out).numpy()

    def train_task(self, t, x, y_local, log=print):
        dev = self.device
        st: Dict = {"replay_n": 0, "replay_gen_s": 0.0}
        yg = (y_local + t * self.cpt).astype(np.int64)
        xr = yr = None
        if t > 0:
            frozen = copy.deepcopy(self.model).eval()
            n = int(round(self.replay_frac * len(x)))
            rng = np.random.default_rng([self.seed, t, 92])
            yr = rng.integers(0, t * self.cpt, n).astype(np.int64)
            t0 = time.time()
            xr = self._sample_global(yr, self.seed * 1000 + t, model=frozen)
            st.update(replay_n=n, replay_gen_s=time.time() - t0)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.vae_lr)
        self.model.train()
        real = _batches([x, yg], self.bs, self.steps, self.seed * 100 + t)
        rep = _batches([xr, yr], int(round(self.ratio * self.bs)), self.steps, self.seed * 100 + t + 50) if xr is not None else None
        losses = []
        sync(dev); t0 = time.time()
        for it, (xb, yb) in enumerate(real):
            if rep is not None:
                xb2, yb2 = next(rep)
                xb, yb = torch.cat([xb, xb2]), torch.cat([yb, yb2])
            loss = self.model(xb.to(dev), yb.long().to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            if (it + 1) % 50 == 0:
                losses.append(loss.item())
        sync(dev); self.model.eval()
        st.update(train_s=time.time() - t0, final_loss=float(np.mean(losses[-10:])))
        log(f"  [a_vae t{t}] {self.steps} steps, loss {st['final_loss']:.2f} ({st['train_s']:.0f}s)")
        return st

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)


class _CVAEAny(CVAE):
    """cvae.CVAE for any input shape. 2-D images: Bernoulli likelihood (cvae.CVAE). 1-D signals:
    Gaussian likelihood with unit variance on the standardised signal (a Bernoulli decoder on the
    rescaled signal collapsed to the class mean in the first Stage 4 run)."""

    def __init__(self, n_classes, d, shape, z_dim=32, hidden=400):
        nn.Module.__init__(self)
        self.gaussian = len(shape) == 2
        self.n_classes, self.z_dim, self.shape = n_classes, z_dim, tuple(shape)
        self.enc = nn.Sequential(nn.Linear(d + n_classes, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, z_dim); self.logvar = nn.Linear(hidden, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim + n_classes, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def forward(self, x, y):
        if not self.gaussian:
            return super().forward(x.clamp(0, 1), y)
        # MNIST-1D: Gaussian likelihood (unit variance) on the standardised signal z = (2u - 1) * 4
        z_in = (2 * x - 1) * MNIST1D_SCALE
        oh = F.one_hot(y, self.n_classes).float()
        h = self.enc(torch.cat([z_in.flatten(1), oh], 1))
        mu, lv = self.mu(h), self.logvar(h)
        zl = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        out = self.dec(torch.cat([zl, oh], 1))
        rec = 0.5 * ((out - z_in.flatten(1)) ** 2).sum() / len(x)
        kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(x)
        return rec + kl

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.z_dim, device=y.device)
        oh = F.one_hot(y, self.n_classes).float()
        out = self.dec(torch.cat([z, oh], 1))
        if self.gaussian:
            return ((out / MNIST1D_SCALE + 1) / 2).view((-1,) + self.shape)
        return torch.sigmoid(out).view((-1,) + self.shape)


class APerTask(Generator):
    """A separate class-conditional denoiser per task (cpt classes each), frozen after its task."""
    name = "a_per_task"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.models = nn.ModuleList()

    def eps_fn(self, t):
        return self.models[t], self.cpt

    def train_task(self, t, x, y_local, log=print):
        from .train import train_class_denoiser
        seed_all(self.seed * 100 + 10 + t)
        m = ClassDenoiser(self.cpt, dims=self.dims).to(self.device)
        st = train_class_denoiser(m, x, y_local, self.device, steps=self.steps, bs=self.bs, lr=self.lr,
                                  seed=self.seed * 100 + t, log=log, log_every=1000)
        self.models.append(m)
        return st

    def state_dict(self):
        return {"n": len(self.models), "models": [m.state_dict() for m in self.models]}

    def load_state_dict(self, sd):
        self.models = nn.ModuleList()
        for s in sd["models"]:
            m = ClassDenoiser(self.cpt, dims=self.dims).to(self.device); m.load_state_dict(s); m.eval()
            self.models.append(m)


# ------------------------------------------------------------------------------------------
# B: hypernetwork-conditioned denoiser (design ii, default) and design (i)
# ------------------------------------------------------------------------------------------
class BHnet(Generator):
    """B-reg (``embed_only=False``) / B-embed-only (``embed_only=True``: theta and backbone frozen
    after task 1, only e_t is learned). Backbone trained on task 1 only (Stage 0 decision)."""

    def __init__(self, *a, beta=0.01, te_dim=32, embed_only=False, lookahead=True, design="ii", rank=4, lr_later=None, **k):
        super().__init__(*a, **k)
        self.lr_later = lr_later or self.lr
        self.beta, self.embed_only, self.lookahead, self.design = beta, embed_only, lookahead, design
        if design == "ii":
            self.model = HnetDenoiser(self.n_tasks, self.cpt, dims=self.dims, te_dim=te_dim).to(self.device)
        elif design == "lora":
            self.model = LoraHnetDenoiser(self.n_tasks, self.cpt, dims=self.dims, te_dim=te_dim, rank=rank).to(self.device)
        else:
            self.model = FullHnetDenoiser(self.n_tasks, self.cpt, dims=self.dims, te_dim=te_dim).to(self.device)
        self.name = ("b_embed_only" if embed_only else "b_reg") + {"ii": "", "i": "_design_i", "lora": "_lora"}[design]
        self.reg_curves: Dict[int, List[float]] = {}

    def eps_fn(self, t):
        w = [x.detach() for x in self.model.generated(t)]
        return (lambda x, tt, y: self.model.eps(x, tt, y, t, weights=w)), self.model.null_label

    def train_task(self, t, x, y_local, log=print):
        seed_all(self.seed * 100 + 10 + t)
        later_frozen = self.embed_only and t > 0
        st = train_hnet_denoiser(self.model, t, x, y_local, self.device, steps=self.steps, bs=self.bs,
                                 lr=self.lr if t == 0 else self.lr_later,
                                 beta=self.beta, lookahead=self.lookahead, train_backbone=(t == 0),
                                 train_theta=not later_frozen, seed=self.seed * 100 + t, log=log, log_every=1000)
        self.reg_curves[t] = st.pop("reg_curve", [])
        return st

    def state_dict(self):
        return {"model": self.model.state_dict(), "reg_curves": self.reg_curves}

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"]); self.reg_curves = sd.get("reg_curves", {})


LORA_SCALE = 0.005        # generated low-rank deltas are multiplied by this (keeps them small at initialisation)


class LoraHnetDenoiser(HnetDenoiser):
    """Fallback of design (ii) (Stage 0 design, Stage 2 decision): the hypernetwork additionally
    generates rank-``rank`` adapters dW = LORA_SCALE * A @ B for both 3x3 convolutions of every
    residual block (down, middle and up path); the shared backbone is still trained on task 1 only
    and frozen afterwards, and the output regulariser covers the adapters like every generated output."""

    def __init__(self, n_tasks, classes_per_task, dims=2, ch=(32, 64, 64), emb_dim=128, chunk_dim=1000,
                 hnet_layers=(100, 100), te_dim=32, ce_dim=32, rank=4):
        nn.Module.__init__(self)
        self.unet = UNet(dims, 1, ch, emb_dim)
        self.cpt, self.rank = classes_per_task, rank
        self.lora_names = []
        lora_shapes = []
        for n, prm in self.unet.named_parameters():
            if (".c1.weight" in n or ".c2.weight" in n):
                cout, rest = prm.shape[0], int(np.prod(prm.shape[1:]))
                self.lora_names.append(n)
                lora_shapes += [[cout, rank], [rank, rest]]
        film = [[d] for d in self.unet.film_dims()]
        self.n_film = len(film)
        self.target_shapes = [[classes_per_task + 1, emb_dim]] + film + lora_shapes
        self.hnet = build_chunked_hnet(self.target_shapes, n_tasks, chunk_dim, hnet_layers, te_dim, ce_dim)

    def eps(self, x, t, y_local, task_id, weights=None):
        from .hyper import FILM_SCALE
        w = self.generated(task_id) if weights is None else weights
        table, films, lora = w[0], [f * FILM_SCALE for f in w[1:1 + self.n_film]], w[1 + self.n_film:]
        base = dict(self.unet.named_parameters())
        params = {}
        for i, n in enumerate(self.lora_names):
            A, B = lora[2 * i], lora[2 * i + 1]
            params[n] = base[n] + LORA_SCALE * (A @ B).view_as(base[n])
        return functional_call(self.unet, params, (x, t, table[y_local], films), strict=False)


class FullHnetDenoiser(nn.Module):
    """Design (i): hypercl's chunked hypernetwork generates the class table AND every UNet weight;
    the UNet module only provides the architecture (its own parameters are never used)."""

    def __init__(self, n_tasks, classes_per_task, dims=2, ch=(32, 64, 64), emb_dim=128, chunk_dim=4000,
                 hnet_layers=(100, 100), te_dim=32, ce_dim=32):
        super().__init__()
        self.cpt = classes_per_task
        self._unet = [UNet(dims, 1, ch, emb_dim)]           # list: not registered as a submodule
        self.names = [n for n, _ in self._unet[0].named_parameters()]
        self.target_shapes = [[classes_per_task + 1, emb_dim]] + [list(p.shape) for p in self._unet[0].parameters()]
        self.hnet = build_chunked_hnet(self.target_shapes, n_tasks, chunk_dim, hnet_layers, te_dim, ce_dim)

    def to(self, *a, **k):
        self._unet[0].to(*a, **k)
        return super().to(*a, **k)

    @property
    def null_label(self):
        return self.cpt

    def generated(self, task_id, dTheta=None):
        return self.hnet.forward(task_id=task_id, dTheta=dTheta)

    def eps(self, x, t, y_local, task_id, weights=None):
        w = self.generated(task_id) if weights is None else weights
        table, params = w[0], dict(zip(self.names, w[1:]))
        return functional_call(self._unet[0], params, (x, t, table[y_local]))

    def backbone_parameters(self):
        return iter(())


def make_generator(method: str, n_tasks, cpt, shape, device, seed, cfg: Dict):
    common = dict(steps=cfg.get("steps", 4000), lr=cfg.get("lr", 3e-4), bs=cfg.get("bs", 128), seed=seed)
    if method == "a_diff":
        return ADiff(n_tasks, cpt, shape, device, ratio=cfg.get("ratio", 1.0), **common)
    if method == "a_vae":
        return AVAE(n_tasks, cpt, shape, device, ratio=cfg.get("ratio", 1.0), **{**common, "steps": cfg.get("vae_steps", 4000)})
    if method == "a_per_task":
        return APerTask(n_tasks, cpt, shape, device, **common)
    if method in ("b_reg", "b_embed_only", "b_reg_design_i", "b_embed_only_design_i"):
        design = "i" if method.endswith("design_i") else cfg.get("design", "ii")
        return BHnet(n_tasks, cpt, shape, device, beta=cfg.get("beta", 0.01), te_dim=cfg.get("te_dim", 32),
                     embed_only=method.startswith("b_embed_only"), design=design, rank=cfg.get("rank", 4),
                     lr_later=cfg.get("lr_later"), **common)
    raise ValueError(method)


# ------------------------------------------------------------------------------------------
# quality (B1) and grids
# ------------------------------------------------------------------------------------------
def quality(evalnet, x_gen_data, y_global, f_ref: Dict[str, np.ndarray], device) -> Dict[str, float]:
    """Frozen evaluation classifier's accuracy on generated samples + FID-style distance to each
    reference feature set (``fid_val``: selection; ``fid_test``: reporting only)."""
    fg = features(evalnet, x_gen_data, device)
    out = {"eval_acc": float((predict(evalnet, x_gen_data, device) == np.asarray(y_global)).mean())}
    for k, f in f_ref.items():
        out["fid_" + k] = frechet_distance(fg, f)
    return out


def save_grid(x: np.ndarray, path: str, nrow: int, dataset: str = "split_mnist"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if dataset == "split_mnist":
        x = np.clip(x[:, 0], 0, 1)
        n = len(x); ncol = int(np.ceil(n / nrow)); H, W = x.shape[1:]
        canvas = np.ones((nrow * (H + 2), ncol * (W + 2)))
        for i in range(n):
            r, c = divmod(i, ncol)
            canvas[r * (H + 2):r * (H + 2) + H, c * (W + 2):c * (W + 2) + W] = x[i]
        plt.imsave(path, canvas, cmap="gray", vmin=0, vmax=1)
        return
    n = len(x); ncol = int(np.ceil(n / nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.0, nrow * 0.8), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.plot(x[i, 0], lw=0.8)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
