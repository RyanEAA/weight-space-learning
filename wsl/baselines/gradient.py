"""Gradient-based continual-learning baselines (PyTorch).

All methods share one training loop (``_train``) parameterised by hooks:

  naive  : sequential fine-tuning, no protection (lower bound)
  joint  : at every task, train on the union of all tasks seen so far (upper bound)
  ewc    : Elastic Weight Consolidation (Kirkpatrick et al. 2017), one diagonal Fisher per task
  si     : Synaptic Intelligence (Zenke et al. 2017)
  lwf    : Learning without Forgetting (Li & Hoiem 2017), distillation on old outputs
  er     : experience replay with a small class-balanced buffer
  agem   : Averaged GEM (Chaudhry et al. 2019), gradient projection with the same buffer

The loss respects the scenario: task-IL uses only the active output units of each
example's task; domain-IL and class-IL use the full head. Hyper-parameters live in
``GradConfig`` and are set from YAML (see configs/).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..data import Scenario, Task
from ..model import Params, from_torch, to_torch

torch.set_num_threads(1)


@dataclass
class GradConfig:
    epochs: int = 5
    lr: float = 1e-3
    batch_size: int = 128
    ewc_lambda: float = 100.0
    ewc_fisher_samples: int = 1000
    si_c: float = 1.0
    si_xi: float = 0.1
    lwf_alpha: float = 1.0
    lwf_T: float = 2.0
    buffer_per_class: int = 10


def _masked_ce(logits: torch.Tensor, y: torch.Tensor, task_ids: torch.Tensor,
               scenario: Scenario) -> torch.Tensor:
    """Cross-entropy under the scenario's rule (task-IL masks to each task's outputs)."""
    if scenario.il_type != "task":
        return F.cross_entropy(logits, y)
    loss = 0.0
    n = 0
    for t in task_ids.unique().tolist():
        m = task_ids == t
        active = scenario.tasks[t].active_outputs
        sub = logits[m][:, active]
        remap = torch.full((logits.shape[1],), -1, dtype=torch.long)
        remap[active] = torch.arange(len(active))
        loss = loss + F.cross_entropy(sub, remap[y[m]], reduction="sum")
        n += int(m.sum())
    return loss / n


class _Buffer:
    """Class-balanced memory: ``per_class`` examples of every class of every task."""

    def __init__(self, per_class: int):
        self.per_class = per_class
        self.x: List[np.ndarray] = []
        self.y: List[np.ndarray] = []
        self.t: List[np.ndarray] = []

    def add_task(self, task: Task, rng: np.random.Generator):
        for c in np.unique(task.y_train):
            pool = np.flatnonzero(task.y_train == c)
            idx = rng.choice(pool, min(self.per_class, len(pool)), replace=False)
            self.x.append(task.x_train[idx]); self.y.append(task.y_train[idx])
            self.t.append(np.full(len(idx), task.id))

    def __len__(self):
        return sum(len(a) for a in self.x)

    def sample(self, n: int, rng: np.random.Generator):
        x = np.concatenate(self.x); y = np.concatenate(self.y); t = np.concatenate(self.t)
        idx = rng.choice(len(x), min(n, len(x)), replace=False)
        return (torch.from_numpy(x[idx]), torch.from_numpy(y[idx]), torch.from_numpy(t[idx]))


def _flat_grad(model) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()])


def _set_flat_grad(model, g: torch.Tensor):
    i = 0
    for p in model.parameters():
        n = p.numel()
        if p.grad is not None:
            p.grad.copy_(g[i:i + n].view_as(p))
        i += n


def _diag_fisher(model, task: Task, scenario: Scenario, n_samples: int, rng: np.random.Generator):
    """Empirical diagonal Fisher of the (masked) log-likelihood on task data."""
    idx = rng.choice(len(task.x_train), min(n_samples, len(task.x_train)), replace=False)
    x = torch.from_numpy(task.x_train[idx]); y = torch.from_numpy(task.y_train[idx])
    fisher = [torch.zeros_like(p) for p in model.parameters()]
    model.eval()
    for i in range(len(x)):
        model.zero_grad()
        logits = model(x[i:i + 1])
        loss = _masked_ce(logits, y[i:i + 1], torch.tensor([task.id]), scenario)
        loss.backward()
        for f, p in zip(fisher, model.parameters()):
            if p.grad is not None:
                f += p.grad.detach() ** 2
    return [f / len(x) for f in fisher]


def _freeze(model, like: Params, trainable: Optional[List[str]]):
    """requires_grad only on the parameters whose layer name is in ``trainable`` (None = all).
    TorchNet declares layers in dict order (weight then bias), matching ``like``'s keys."""
    from ..model import layer_names
    names = layer_names(like)
    for name, p in zip(names, model.parameters()):
        p.requires_grad_(trainable is None or name in trainable)


def _opt(model, lr):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def train_sequence(method: str, scenario: Scenario, params0: Params, cfg: GradConfig,
                   model_seed: int, callback=None, epoch_callback=None, batch_callback=None,
                   batch_every: int = 5, trainable_from_task1: Optional[List[str]] = None) -> Dict:
    """Train ``method`` through the whole task sequence.

    Returns {"R": accuracy matrix (T x T), "params_after": list of param dicts,
             "examples_seen": training examples processed (incl. replayed ones),
             "forward_examples": forward-pass equivalents on the classifier (3 per example
             per gradient step: forward + backward ~ 3 forward passes; A-GEM reference
             batches and EWC Fisher samples are counted the same way),
             "memory_floats": extra numbers the method stores besides the model}.
    ``callback(t, params)`` is called after each task and ``epoch_callback(t, epoch, params,
    examples_seen, forward_examples)`` after every epoch (used for the accuracy curves);
    ``batch_callback(t, epoch, step, params, examples_seen, forward_examples)`` every
    ``batch_every`` gradient steps (fine-grained forgetting curves). ``trainable_from_task1``:
    layer names that may change from task 1 on (partial-freezing regimes); the others keep
    their task-0 values.
    """
    from ..model import eval_all, n_params

    torch.manual_seed(int(model_seed))
    rng = np.random.default_rng([int(model_seed), 7])
    model = to_torch(params0)
    T = scenario.n_tasks
    R = np.zeros((T, T))
    params_after = []
    examples_seen = 0          # training examples processed (replay examples included)
    forward_examples = 0       # forward-pass equivalents (3 per example per gradient step)

    # method state
    fishers, anchors = [], []           # EWC
    si_omega = [torch.zeros_like(p) for p in model.parameters()]  # SI
    old_model = None                    # LwF
    buffer = _Buffer(cfg.buffer_per_class) if method in ("er", "agem") else None

    for t, task in enumerate(scenario.tasks):
        # ---- data for this task -------------------------------------------------
        if method == "joint":
            xs = np.concatenate([tk.x_train for tk in scenario.tasks[: t + 1]])
            ys = np.concatenate([tk.y_train for tk in scenario.tasks[: t + 1]])
            ts = np.concatenate([np.full(len(tk.x_train), tk.id) for tk in scenario.tasks[: t + 1]])
        else:
            xs, ys, ts = task.x_train, task.y_train, np.full(len(task.x_train), t)
        X = torch.from_numpy(xs); Y = torch.from_numpy(ys); TI = torch.from_numpy(ts)

        old_outputs: List[int] = []
        if method == "lwf" and t > 0:
            old_model = to_torch(from_torch(model)); old_model.eval()
            seen = set()
            for tk in scenario.tasks[:t]:
                seen.update(tk.active_outputs)
            old_outputs = sorted(seen)

        _freeze(model, params0, trainable_from_task1 if t >= 1 else None)
        opt = _opt(model, cfg.lr)
        start_params = [p.detach().clone() for p in model.parameters()]
        si_w = [torch.zeros_like(p) for p in model.parameters()]

        model.train()
        n = len(X)
        for epoch in range(cfg.epochs):
            order = torch.from_numpy(rng.permutation(n))
            for s in range(0, n, cfg.batch_size):
                bi = order[s:s + cfg.batch_size]
                xb, yb, tb = X[bi], Y[bi], TI[bi]
                if method in ("er",) and len(buffer) > 0:
                    rx, ry, rt = buffer.sample(len(bi), rng)
                    xb = torch.cat([xb, rx]); yb = torch.cat([yb, ry]); tb = torch.cat([tb, rt])

                prev = [p.detach().clone() for p in model.parameters()] if method == "si" else None
                examples_seen += int(len(xb))
                forward_examples += 3 * int(len(xb))
                opt.zero_grad()
                logits = model(xb)
                loss = _masked_ce(logits, yb, tb, scenario)
                task_loss_grads = None
                if method == "si":
                    tp = [p for p in model.parameters() if p.requires_grad]
                    gr = torch.autograd.grad(loss, tp, retain_graph=True)
                    it = iter(gr)
                    task_loss_grads = [next(it) if p.requires_grad else torch.zeros_like(p) for p in model.parameters()]
                if method == "ewc":
                    for fisher, anchor in zip(fishers, anchors):
                        for f, a, p in zip(fisher, anchor, model.parameters()):
                            loss = loss + (cfg.ewc_lambda / 2) * (f * (p - a) ** 2).sum()
                elif method == "si" and t > 0:
                    for om, a, p in zip(si_omega, start_params, model.parameters()):
                        loss = loss + cfg.si_c * (om * (p - a) ** 2).sum()
                elif method == "lwf" and old_model is not None and old_outputs:
                    with torch.no_grad():
                        old_logits = old_model(xb)[:, old_outputs]
                    forward_examples += int(len(xb))          # the frozen teacher's forward pass
                    new_logits = logits[:, old_outputs]
                    Tm = cfg.lwf_T
                    kd = F.kl_div(F.log_softmax(new_logits / Tm, 1), F.softmax(old_logits / Tm, 1),
                                  reduction="batchmean") * Tm * Tm
                    loss = loss + cfg.lwf_alpha * kd
                loss.backward()

                if method == "agem" and len(buffer) > 0:
                    g = _flat_grad(model).clone()
                    rx, ry, rt = buffer.sample(cfg.batch_size, rng)
                    examples_seen += int(len(rx)); forward_examples += 3 * int(len(rx))
                    opt.zero_grad()
                    _masked_ce(model(rx), ry, rt, scenario).backward()
                    g_ref = _flat_grad(model).clone()
                    dot = torch.dot(g, g_ref)
                    if dot < 0:
                        g = g - (dot / (torch.dot(g_ref, g_ref) + 1e-12)) * g_ref
                    _set_flat_grad(model, g)
                opt.step()

                if method == "si":
                    with torch.no_grad():
                        for w, g, p, pp in zip(si_w, task_loss_grads, model.parameters(), prev):
                            w -= g * (p - pp)
                if batch_callback is not None and (s // cfg.batch_size) % batch_every == 0:
                    model.eval()
                    batch_callback(t, epoch, s // cfg.batch_size, from_torch(model), examples_seen, forward_examples)
                    model.train()
            if epoch_callback is not None:
                model.eval()
                epoch_callback(t, epoch, from_torch(model), examples_seen, forward_examples)
                model.train()

        # ---- end-of-task bookkeeping --------------------------------------------
        model.eval()
        if method == "ewc":
            fishers.append(_diag_fisher(model, task, scenario, cfg.ewc_fisher_samples, rng))
            anchors.append([p.detach().clone() for p in model.parameters()])
            n_f = min(cfg.ewc_fisher_samples, len(task.x_train))
            examples_seen += n_f; forward_examples += 3 * n_f
        elif method == "si":
            with torch.no_grad():
                for om, w, p, a in zip(si_omega, si_w, model.parameters(), start_params):
                    om += w / ((p - a) ** 2 + cfg.si_xi)
        if buffer is not None:
            buffer.add_task(task, rng)

        params = from_torch(model)
        params_after.append(params)
        R[t] = eval_all(params, scenario)
        if callback is not None:
            callback(t, params)
    npar = n_params(params0)
    memory = {"ewc": 2 * npar * (T - 1), "si": 2 * npar, "lwf": npar,
              "er": len(buffer) * scenario.n_inputs if buffer is not None else 0,
              "agem": len(buffer) * scenario.n_inputs if buffer is not None else 0}.get(method, 0)
    if method == "joint":
        memory = sum(len(tk.x_train) for tk in scenario.tasks[:-1]) * scenario.n_inputs   # keeps all old data
    return {"R": R, "params_after": params_after, "examples_seen": examples_seen,
            "forward_examples": forward_examples, "memory_floats": int(memory)}


def finetune_cost(task: Task, cfg: GradConfig) -> Dict[str, int]:
    """Examples seen and forward-pass equivalents of ``finetune`` (3 per example per step)."""
    n = len(task.x_train) * cfg.epochs
    return {"examples_seen": n, "forward_examples": 3 * n}


def finetune(params: Params, task: Task, scenario: Scenario, cfg: GradConfig, model_seed: int,
             trainable: Optional[List[str]] = None, epoch_callback=None) -> Params:
    """Plain fine-tuning of ``params`` on one task (used to produce the 'after' model
    that the weight-space methods and the LLM merge). ``trainable`` restricts the layers
    that change (partial-freezing regimes). ``epoch_callback(epoch, torch_model)`` is called
    after every epoch (used by the extension's size search; it must not change the model)."""
    torch.manual_seed(int(model_seed) * 1000 + task.id)
    rng = np.random.default_rng([int(model_seed), 7, task.id])
    model = to_torch(params)
    _freeze(model, params, trainable)
    opt = _opt(model, cfg.lr)
    X = torch.from_numpy(task.x_train); Y = torch.from_numpy(task.y_train)
    TI = torch.full((len(X),), task.id)
    model.train()
    for _ in range(cfg.epochs):
        order = torch.from_numpy(rng.permutation(len(X)))
        for s in range(0, len(X), cfg.batch_size):
            bi = order[s:s + cfg.batch_size]
            opt.zero_grad()
            _masked_ce(model(X[bi]), Y[bi], TI[bi], scenario).backward()
            opt.step()
        if epoch_callback is not None:
            model.eval()
            with torch.no_grad():
                epoch_callback(_, model)
            model.train()
    model.eval()
    return from_torch(model)
