"""Weight-space baselines whose information matches what the LLM is given.

At the boundary where task t is added, every method receives an ``EditContext``:

  old      : parameters after tasks 0..t-1 (good on old tasks, knows nothing of task t)
  new      : parameters after naive fine-tuning of ``old`` on task t (good on task t,
             has forgotten the old ones); None in 'extend' mode
  probe    : labelled examples from the training split (k per new class, plus the
             small retained buffer of old classes if configured)
  budget   : number of forward passes on the probe set the method may use (search)

and returns edited parameters. Nothing here computes a gradient.

  naive_ws      : return ``new`` (the fine-tuned model) - identical to naive fine-tuning
  average       : 0.5 * old + 0.5 * new (weight averaging)
  interp_probe  : best alpha in old + alpha*(new-old) chosen on the probe set
  interp_oracle : best alpha chosen on the TEST sets of tasks 0..t   (ORACLE)
  imprint       : weight imprinting (Qi et al. 2018) of the new classes from the k
                  examples: output column = scaled mean hidden activation
  random_edit   : a random perturbation with the same sparsity and magnitude as a
                  reference LLM edit (control; needs the LLM run's saved delta)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..data import ProbeSet, Scenario
from ..model import LAYER_ORDER, Params, accuracy, copy_params, eval_task, forward


@dataclass
class EditContext:
    scenario: Scenario
    t: int                      # index of the task being added
    old: Params
    new: Optional[Params]
    probe: ProbeSet
    budget: int = 0             # forward passes allowed on the probe set
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    extra: Dict = field(default_factory=dict)   # method-specific inputs (e.g. reference delta)

    @property
    def start(self) -> Params:
        """Where editing starts: the fine-tuned model in merge mode, the old model otherwise."""
        return self.new if self.new is not None else self.old


class FitnessCounter:
    """Fitness for the search baselines, counting each call as one forward pass.

    fitness = task-balanced accuracy + 0.01 * task-balanced mean log p(correct class)
    The second term is a tie-breaker: accuracy on a few dozen probes is a step
    function, and a pure (1+1)-ES random-walks on ties; the log-probability term
    (always <= 0, typically > -5) only orders candidates with equal accuracy.
    """

    def __init__(self, ctx: EditContext):
        self.ctx = ctx
        self.calls = 0

    def __call__(self, p: Params) -> float:
        self.calls += 1
        return probe_fitness(p, self.ctx)


def probe_fitness(p: Params, ctx: EditContext) -> float:
    pr = ctx.probe
    if len(pr) == 0:
        return float("nan")
    logits = forward(p, pr.x)
    accs, lps = [], []
    for tid in np.unique(pr.task_ids):
        m = pr.task_ids == tid
        lg = logits[m].astype(np.float64)
        if ctx.scenario.il_type == "task":
            mask = np.full(lg.shape[1], -np.inf)
            mask[ctx.scenario.tasks[int(tid)].active_outputs] = 0.0
            lg = lg + mask
        lg = lg - lg.max(1, keepdims=True)
        logp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        accs.append(float((lg.argmax(1) == pr.y[m]).mean()))
        lps.append(float(np.clip(logp[np.arange(len(lg)), pr.y[m]], -20, 0).mean()))
    return float(np.mean(accs) + 0.01 * np.mean(lps))


def probe_accuracy(p: Params, ctx: EditContext) -> float:
    """Task-balanced accuracy on the probe set: the mean over tasks of the per-task
    accuracy (respecting task-IL masking). Balancing matters because the probe set
    holds a different number of examples per task (k per new class vs the small
    old-class buffer), and the evaluation metric weights every task equally."""
    pr = ctx.probe
    if len(pr) == 0:
        return float("nan")
    accs = []
    for tid in np.unique(pr.task_ids):
        m = pr.task_ids == tid
        active = ctx.scenario.tasks[int(tid)].active_outputs if ctx.scenario.il_type == "task" else None
        accs.append(accuracy(p, pr.x[m], pr.y[m], active))
    return float(np.mean(accs))


def _lerp(a: Params, b: Params, alpha: float) -> Params:
    return {k: ((1 - alpha) * a[k] + alpha * b[k]).astype(np.float32) for k in LAYER_ORDER}


def naive_ws(ctx: EditContext) -> Params:
    return copy_params(ctx.start)


def average(ctx: EditContext) -> Params:
    if ctx.new is None:
        return copy_params(ctx.old)
    return _lerp(ctx.old, ctx.new, 0.5)


def interp_probe(ctx: EditContext, n_alphas: int = 11) -> Params:
    """Best interpolation coefficient chosen on the probe set (uses n_alphas forward passes)."""
    if ctx.new is None:
        return copy_params(ctx.old)
    alphas = np.linspace(0, 1, n_alphas)
    fit = FitnessCounter(ctx)
    scores = [fit(_lerp(ctx.old, ctx.new, a)) for a in alphas]
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["chosen_alpha"] = float(alphas[int(np.argmax(scores))])
    return _lerp(ctx.old, ctx.new, alphas[int(np.argmax(scores))])


def interp_oracle(ctx: EditContext, n_alphas: int = 21) -> Params:
    """ORACLE: alpha chosen on the test sets of all tasks seen so far. Reported only
    as an upper bound on what any interpolation-based method could achieve."""
    if ctx.new is None:
        return copy_params(ctx.old)
    alphas = np.linspace(0, 1, n_alphas)
    tasks = ctx.scenario.tasks[: ctx.t + 1]
    scores = [np.mean([eval_task(_lerp(ctx.old, ctx.new, a), tk, ctx.scenario.il_type) for tk in tasks])
              for a in alphas]
    ctx.extra["chosen_alpha"] = float(alphas[int(np.argmax(scores))])
    return _lerp(ctx.old, ctx.new, alphas[int(np.argmax(scores))])


def imprint(ctx: EditContext, blend: float = 0.5) -> Params:
    """Weight imprinting from the k shown examples of the new task.

    For each new class c the output column W2[:, c] is set to the mean hidden
    activation of its examples, rescaled to the typical column norm of the already
    trained classes, and b2[c] to the mean trained bias. Starts from ``old`` (extend
    mode): no fine-tuning is used at all. In domain-IL the output units are shared with
    the old tasks, so the imprinted column is blended with the existing one.
    """
    p = copy_params(ctx.old)
    pr = ctx.probe.new
    if len(pr) == 0:
        return p
    _, h = forward(p, pr.x, return_hidden=True)
    task = ctx.scenario.tasks[ctx.t]
    old_outputs = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs})
    ref_norm = np.linalg.norm(p["W2"][:, old_outputs], axis=0).mean() if old_outputs else 1.0
    ref_bias = p["b2"][old_outputs].mean() if old_outputs else 0.0
    shared = ctx.scenario.il_type == "domain"
    for c in np.unique(pr.y):
        v = h[pr.y == c].mean(0)
        v = v / (np.linalg.norm(v) + 1e-8) * ref_norm
        col = int(c)
        if shared:
            p["W2"][:, col] = (1 - blend) * p["W2"][:, col] + blend * v
        else:
            p["W2"][:, col] = v
            p["b2"][col] = ref_bias
    return p


def random_edit(ctx: EditContext) -> Params:
    """Control: apply a random edit with the same support size and the same values
    (permuted over randomly chosen positions, signs flipped at random) as a reference
    edit ``ctx.extra['reference_delta']`` (a flat vector, LLM_params - start_params)."""
    from ..model import flatten, unflatten

    delta = np.asarray(ctx.extra["reference_delta"], dtype=np.float32)
    start = flatten(ctx.start)
    nz = np.flatnonzero(np.abs(delta) > 1e-6)
    out = np.zeros_like(start)
    if len(nz):
        pos = ctx.rng.choice(len(start), len(nz), replace=False)
        vals = delta[nz] * ctx.rng.choice([-1.0, 1.0], len(nz))
        out[pos] = ctx.rng.permutation(vals)
    return unflatten(start + out, ctx.start)


METHODS = {
    "naive_ws": naive_ws,
    "average": average,
    "interp_probe": interp_probe,
    "interp_oracle": interp_oracle,
    "imprint": imprint,
    "random_edit": random_edit,
}
