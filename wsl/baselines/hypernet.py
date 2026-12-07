"""Compact re-implementation of HNET+ENT (von Oswald, Henning, Grewe & Sacramento, ICLR 2020).

A task-conditioned *chunked* hypernetwork h(e_t, c_k; theta) produces the parameters of the
main network (any ``wsl.model`` architecture: the MLP or the 1-D CNN) chunk by chunk:
for task embedding e_t and chunk embedding c_k the hypernetwork MLP outputs ``chunk_size``
weights; the concatenation over k is reshaped into the main-network parameter dict.

Continual learning (their eq. 2; see ``third_party/hypercl`` for the reference code):

    L = L_task(f(x; h(e_t)), y)  +  beta / (t) * sum_{j < t} || h(e_j; theta + dtheta) - h(e_j; theta*) ||^2

where theta* are the hypernetwork parameters frozen at the start of task t, the targets
h(e_j; theta*) are computed once per task boundary ("stored targets"), and dtheta is the
*look-ahead*: the (detached) parameter change the optimiser is about to make for the task loss,
emulated for Adam exactly as hypercl's ``utils/optim_step.calc_delta_theta`` does
(``lookahead=False`` drops the term, i.e. evaluates the regulariser at theta). The task
embeddings of earlier tasks are frozen; only e_t and theta are trained on task t.

Scenarios (same conventions as the rest of the package / van de Ven et al. 2022):
  task-IL   : the task id is given -> use e_t and arg-max over that task's output units
  domain-IL : shared output units; HNET+ENT infers the task: run the main net once per task
              embedding, pick the embedding with the lowest predictive entropy, predict with it
  class-IL  : one output head per task (its own output units, trained with a masked
              cross-entropy); HNET+ENT infers the task by lowest entropy over each task's own
              units and predicts the arg-max within the chosen task's units
Entropy-based task inference is the "ENT" of HNET+ENT (hypercl: --infer_task_id
--infer_with_entropy). Test-time cost: one main-network forward pass per task embedding.

Validation against the paper (Split MNIST, 5 tasks, Table 1) is done by
``scripts/validate_hnet_split_mnist.py``; see report_assets/blockA_table.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import Scenario
from ..model import Params, flatten, n_params, to_torch, unflatten

torch.set_num_threads(1)


@dataclass
class HnetConfig:
    emb_size: int = 8                 # task-embedding dimension
    chunk_emb_size: int = 8           # chunk-embedding dimension
    chunk_size: int = 1000            # main-net weights produced per hypernetwork call
    hidden: List[int] = field(default_factory=lambda: [50, 50])   # hypernetwork MLP
    beta: float = 0.01                # strength of the output regulariser
    epochs: int = 20                  # per task
    lr: float = 1e-3
    batch_size: int = 64
    reg_batch_tasks: int = -1         # number of earlier tasks sampled per step (-1 = all)
    init_scale: float = 1.0           # scales the hypernet output init (keeps main-net init sane)
    grad_clip: float = 1.0            # global-norm gradient clipping (training is unstable without it)
    lookahead: bool = True            # evaluate the regulariser at theta + dtheta (hypercl default)


class ChunkedHypernet(nn.Module):
    """h(e_t, c_k) = MLP([e_t, c_k]) + o_k, where o_k is a learnable per-chunk offset initialised to a
    standard main-network init (``init_vec``). Without the offset the generated network starts at a
    scale set by the hypernetwork init, and on some seeds every ReLU unit is dead from the start
    (see the 2026-11-13 tuning log); hypercl avoids this with its own init scheme."""

    def __init__(self, n_target: int, cfg: HnetConfig, n_tasks: int, init_vec: Optional[np.ndarray] = None):
        super().__init__()
        self.n_target = n_target
        self.cfg = cfg
        self.n_chunks = int(np.ceil(n_target / cfg.chunk_size))
        off = np.zeros(self.n_chunks * cfg.chunk_size, dtype=np.float32)
        if init_vec is not None:
            off[:n_target] = np.asarray(init_vec, dtype=np.float32)
        self.offset = nn.Parameter(torch.from_numpy(off.reshape(self.n_chunks, cfg.chunk_size)))
        self.task_emb = nn.Parameter(torch.randn(n_tasks, cfg.emb_size) * 0.1)
        self.chunk_emb = nn.Parameter(torch.randn(self.n_chunks, cfg.chunk_emb_size) * 0.1)
        dims = [cfg.emb_size + cfg.chunk_emb_size] + list(cfg.hidden) + [cfg.chunk_size]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        with torch.no_grad():        # small output so the generated main net starts near a normal init
            self.net[-1].weight.mul_(cfg.init_scale * 0.1)
            self.net[-1].bias.zero_()

    def forward(self, t: int, task_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Flat main-network parameter vector for task ``t`` (or an explicit embedding)."""
        e = self.task_emb[t] if task_emb is None else task_emb
        inp = torch.cat([e.unsqueeze(0).expand(self.n_chunks, -1), self.chunk_emb], dim=1)
        out = (self.net(inp) + self.offset).reshape(-1)
        return out[: self.n_target]


class _FunctionalMain:
    """Runs a ``wsl.model`` architecture with parameters supplied as a flat tensor; layers in
    ``fixed`` are taken from that dict instead of the flat vector (partial-freezing regimes)."""

    def __init__(self, like: Params, fixed: Optional[Dict[str, np.ndarray]] = None):
        self.like = like
        self.fixed = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in (fixed or {}).items()}
        self.keys = [k for k in like if k not in self.fixed]
        self.shapes = {k: like[k].shape for k in like}
        self.sizes = {k: int(np.prod(like[k].shape)) for k in like}
        self.is_cnn = "conv1.W" in like
        self.is_mlp2 = "W3" in like
        if self.is_cnn:
            from ..model import arch_of
            self.convs = arch_of(like).convs

    @property
    def n_generated(self) -> int:
        return int(sum(self.sizes[k] for k in self.keys))

    def unpack(self, vec: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, i = dict(self.fixed), 0
        for k in self.keys:
            n = self.sizes[k]
            out[k] = vec[i:i + n].reshape(self.shapes[k])
            i += n
        return out

    def __call__(self, vec: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        p = self.unpack(vec)
        if not self.is_cnn:                    # mlp / mlp2 / mlp3: every dense layer W1..Wn, ReLU between
            n = sum(1 for k in p if k.startswith("W") and k[1:].isdigit())
            h = x
            for i in range(1, n):
                h = torch.relu(h @ p[f"W{i}"] + p[f"b{i}"])
            return h @ p[f"W{n}"] + p[f"b{n}"]
        if p["conv1.W"].ndim == 3:
            h, conv = x.unsqueeze(1), F.conv1d
        else:                                  # 2-D CNN (extension cells): square images
            side = int(round(x.shape[1] ** 0.5))
            h, conv = x.view(x.shape[0], 1, side, side), F.conv2d
        for s in self.convs:
            h = torch.relu(conv(h, p[f"{s.name}.W"], p[f"{s.name}.b"], stride=s.stride, padding=s.pad))
        h = h.flatten(1)
        return h @ p["head.W"] + p["head.b"]


def adam_delta(opt: torch.optim.Adam, params: List[torch.nn.Parameter]) -> List[torch.Tensor]:
    """The change each parameter is about to receive from ``opt.step()`` given the current .grad
    (Adam without weight decay / amsgrad), detached; mirrors hypercl's calc_delta_theta."""
    out = []
    for group in opt.param_groups:
        lr, (b1, b2), eps = group["lr"], group["betas"], group["eps"]
        for p in group["params"]:
            if p.grad is None:
                out.append(torch.zeros_like(p)); continue
            g = p.grad.detach()
            st = opt.state.get(p, {})
            step = int(st["step"]) + 1 if "step" in st else 1
            m = st["exp_avg"] * b1 + (1 - b1) * g if "exp_avg" in st else (1 - b1) * g
            v = st["exp_avg_sq"] * b2 + (1 - b2) * g * g if "exp_avg_sq" in st else (1 - b2) * g * g
            m_hat = m / (1 - b1 ** step)
            v_hat = v / (1 - b2 ** step)
            out.append(-lr * m_hat / (v_hat.sqrt() + eps))
    return out


class HnetModel:
    """Hypernetwork + functional main net + task inference. ``predict`` implements HNET+ENT."""

    def __init__(self, scenario: Scenario, like: Params, cfg: HnetConfig, fixed: Optional[Dict[str, np.ndarray]] = None):
        self.sc = scenario
        self.main = _FunctionalMain(like, fixed)
        init_vec = np.concatenate([like[k].ravel() for k in self.main.keys])
        self.hnet = ChunkedHypernet(self.main.n_generated, cfg, scenario.n_tasks, init_vec=init_vec)
        self.cfg = cfg
        self.n_trained = 0

    def _units(self, t: int) -> List[int]:
        return list(self.sc.tasks[t].active_outputs)

    @torch.no_grad()
    def logits_per_task(self, x: torch.Tensor, tasks: List[int]) -> List[torch.Tensor]:
        return [self.main(self.hnet(t), x) for t in tasks]

    @torch.no_grad()
    def predict(self, x: np.ndarray, true_task: Optional[int] = None) -> np.ndarray:
        """Labels as the scenario defines them (class ids for class-IL, within-task labels
        for domain-IL, class ids restricted to the given task for task-IL)."""
        xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
        tasks = list(range(self.n_trained))
        if self.sc.il_type == "task":
            lg = self.main(self.hnet(true_task), xt)
            units = self._units(true_task)
            return np.array(units)[lg[:, units].argmax(1).numpy()]
        # entropy-based task inference
        ents, preds = [], []
        for t in tasks:
            lg = self.main(self.hnet(t), xt)
            units = self._units(t)
            sub = lg[:, units]
            logp = F.log_softmax(sub, dim=1)
            ents.append(-(logp.exp() * logp).sum(1))
            preds.append(np.array(units)[sub.argmax(1).numpy()])
        ents = torch.stack(ents, 1)                       # (N, T)
        best = ents.argmin(1).numpy()
        preds = np.stack(preds, 1)                        # (N, T)
        return preds[np.arange(len(best)), best]

    def accuracy(self, task_idx: int) -> float:
        tk = self.sc.tasks[task_idx]
        if task_idx >= self.n_trained and self.sc.il_type != "task":
            # untrained task: its embedding is random; still evaluate (needed for FWT rows)
            pass
        pred = self.predict(tk.x_test, true_task=task_idx)
        return float((pred == tk.y_test).mean())

    def eval_all(self) -> np.ndarray:
        return np.array([self.accuracy(j) for j in range(self.sc.n_tasks)])

    def eval_union(self, upto: int) -> float:
        tasks = self.sc.tasks[: upto + 1]
        if self.sc.il_type == "task":
            return float(np.mean([self.accuracy(j) for j in range(upto + 1)]))
        x = np.concatenate([t.x_test for t in tasks]); y = np.concatenate([t.y_test for t in tasks])
        return float((self.predict(x) == y).mean())

    def main_params(self, t: int) -> Params:
        with torch.no_grad():
            d = self.main.unpack(self.hnet(t))
            return {k: d[k].detach().numpy().astype(np.float32).copy() for k in self.main.like}

    def memory_floats(self) -> int:
        return int(sum(p.numel() for p in self.hnet.parameters()))


def train_sequence(scenario: Scenario, params0: Params, cfg: HnetConfig, model_seed: int,
                   epoch_callback: Optional[Callable] = None, verbose: bool = False,
                   fixed_from: Optional[Params] = None, trainable: Optional[List[str]] = None) -> Dict:
    """Train HNET+ENT through the task sequence. Same return layout as gradient.train_sequence
    plus ``extra`` (acc_all of the final model, hypernet size) and ``model`` (the HnetModel).
    Partial-freezing regimes: ``fixed_from`` (W_A) supplies the frozen layers (those not in
    ``trainable``); the hypernetwork then generates only the trainable layers, with its offsets
    initialised at W_A's values."""
    torch.manual_seed(int(model_seed))
    rng = np.random.default_rng([int(model_seed), 7])
    fixed = None
    like = params0
    if fixed_from is not None and trainable is not None:
        fixed = {k: fixed_from[k] for k in params0 if k not in trainable}
        like = fixed_from
    model = HnetModel(scenario, like, cfg, fixed=fixed)
    T = scenario.n_tasks
    R = np.zeros((T, T))
    params_after = []
    examples_seen = 0
    forward_examples = 0
    targets: List[torch.Tensor] = []            # h(e_j; theta*) for j < t, recomputed at each boundary

    for t, task in enumerate(scenario.tasks):
        X = torch.from_numpy(task.x_train); Y = torch.from_numpy(task.y_train)
        units = model._units(t)
        remap = torch.full((scenario.n_outputs,), -1, dtype=torch.long)
        remap[units] = torch.arange(len(units))
        # frozen targets for the regulariser
        with torch.no_grad():
            targets = [model.hnet(j).detach().clone() for j in range(t)]
        # only theta and e_t are trained; earlier embeddings are frozen through masking
        opt = torch.optim.Adam(model.hnet.parameters(), lr=cfg.lr)
        emb_mask = torch.zeros_like(model.hnet.task_emb); emb_mask[t] = 1.0
        n = len(X)
        for epoch in range(cfg.epochs):
            order = torch.from_numpy(rng.permutation(n))
            for s in range(0, n, cfg.batch_size):
                bi = order[s:s + cfg.batch_size]
                xb, yb = X[bi], Y[bi]
                opt.zero_grad()
                w = model.hnet(t)
                logits = model.main(w, xb)
                if scenario.il_type == "domain":
                    loss = F.cross_entropy(logits, yb)
                else:
                    loss = F.cross_entropy(logits[:, units], remap[yb])
                examples_seen += int(len(bi)); forward_examples += 3 * int(len(bi))
                loss.backward()
                model.hnet.task_emb.grad.mul_(emb_mask)
                if t > 0 and cfg.beta > 0:
                    js = list(range(t))
                    if 0 < cfg.reg_batch_tasks < t:
                        js = rng.choice(t, cfg.reg_batch_tasks, replace=False).tolist()
                    if cfg.lookahead:
                        # regulariser evaluated at theta + dtheta, dtheta = the task-loss Adam step (detached)
                        names = [n for n, _ in model.hnet.named_parameters()]
                        plist = [q for _, q in model.hnet.named_parameters()]
                        deltas = adam_delta(opt, plist)
                        shifted = {n: q + d for n, q, d in zip(names, plist, deltas)}

                        def h_shift(j):
                            return torch.func.functional_call(model.hnet, shifted, (j,))
                        reg = sum(((h_shift(j) - targets[j]) ** 2).sum() for j in js) / len(js)
                    else:
                        reg = sum(((model.hnet(j) - targets[j]) ** 2).sum() for j in js) / len(js)
                    (cfg.beta * reg).backward()
                    model.hnet.task_emb.grad.mul_(emb_mask)
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.hnet.parameters(), cfg.grad_clip)
                opt.step()
            model.n_trained = t + 1
            if epoch_callback is not None:
                accs = model.eval_all()
                epoch_callback(t, epoch, model.main_params(t), examples_seen, forward_examples,
                               accs=accs, acc_all=model.eval_union(t))
            if verbose:
                print(f"  task {t} epoch {epoch}: acc {np.round(model.eval_all()[: t + 1], 3)}")
        model.n_trained = t + 1
        params_after.append(model.main_params(t))
        R[t] = model.eval_all()
    return {"R": R, "params_after": params_after, "examples_seen": examples_seen,
            "forward_examples": forward_examples, "memory_floats": model.memory_floats(),
            "extra": {"acc_all": model.eval_union(T - 1), "hnet_params": model.memory_floats(),
                      "inference_passes_per_example": T if scenario.il_type != "task" else 1},
            "model": model}
