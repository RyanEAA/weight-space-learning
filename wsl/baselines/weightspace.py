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
  weight_align  : Weight Aligning (Zhao et al., CVPR 2020): rescale the new-class columns
                  of the output layer of ``new`` so their mean norm matches the old-class
                  columns. Uses no data at all.
  probe_head    : refit the whole output layer by ridge regression on the probe set's
                  penultimate features of ``new`` (one forward pass on the probe set; the
                  features are kept). Information-matched to the LLM (probe set + weights) but
                  it does FIT a head, which the harness forbids the LLM; reported as the
                  data-driven head-only ceiling, not as a competitor.
  probe_head_oracle : the same ridge head fitted on the FULL training split of all tasks
                  (uses old-task data the LLM never sees) -> ORACLE upper bound for head-only repair.
  bias_calib    : probe-calibrated correction of the new-class logits, logit' = a*logit + c,
                  folded into the output layer; (a, c) chosen on the probe set with exactly
                  ``budget`` forward passes (one per candidate pair). budget 0 -> unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..data import ProbeSet, Scenario
from ..model import Params, accuracy, copy_params, eval_task, forward, head_names, layer_names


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


def probe_task_accuracies(p: Params, ctx: EditContext) -> Dict[int, float]:
    pr = ctx.probe
    out = {}
    for tid in np.unique(pr.task_ids):
        m = pr.task_ids == tid
        active = ctx.scenario.tasks[int(tid)].active_outputs if ctx.scenario.il_type == "task" else None
        out[int(tid)] = accuracy(p, pr.x[m], pr.y[m], active)
    return out


def harmonic(vals) -> float:
    v = np.asarray(list(vals), dtype=float)
    return float(len(v) / np.sum(1.0 / (v + 1e-9))) if len(v) else float("nan")


def probe_harmonic(p: Params, ctx: EditContext) -> float:
    """Harmonic mean over tasks of the per-task probe accuracy (balance-matched fitness)."""
    return harmonic(probe_task_accuracies(p, ctx).values())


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
    return {k: ((1 - alpha) * a[k] + alpha * b[k]).astype(np.float32) for k in layer_names(a)}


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
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["chosen_alpha"] = float(alphas[int(np.argmax(scores))])
    return _lerp(ctx.old, ctx.new, alphas[int(np.argmax(scores))])


def interp_harmonic(ctx: EditContext) -> Params:
    """Interpolation old -> new with alpha chosen to maximise the probe HARMONIC mean of the
    per-task accuracies; exactly ``budget`` alphas on a 0..1 grid (K=25 -> 25 forward passes)."""
    if ctx.new is None:
        return copy_params(ctx.old)
    n = max(int(ctx.budget), 2)
    alphas = np.linspace(0, 1, n)
    scores = [probe_harmonic(_lerp(ctx.old, ctx.new, a), ctx) for a in alphas]
    ctx.extra["forward_passes_used"] = n
    ctx.extra["forward_examples_used"] = n * len(ctx.probe)
    ctx.extra["chosen_alpha"] = float(alphas[int(np.argmax(scores))])
    return _lerp(ctx.old, ctx.new, alphas[int(np.argmax(scores))])


def interp_harmonic_oracle(ctx: EditContext, n_alphas: int = 21) -> Params:
    """ORACLE: alpha maximising the harmonic mean of the per-task TEST accuracies."""
    if ctx.new is None:
        return copy_params(ctx.old)
    alphas = np.linspace(0, 1, n_alphas)
    tasks = ctx.scenario.tasks[: ctx.t + 1]
    scores = [harmonic(eval_task(_lerp(ctx.old, ctx.new, a), tk, ctx.scenario.il_type) for tk in tasks) for a in alphas]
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
    Wk, bk = head_names(p)
    task = ctx.scenario.tasks[ctx.t]
    old_outputs = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs})
    ref_norm = np.linalg.norm(p[Wk][:, old_outputs], axis=0).mean() if old_outputs else 1.0
    ref_bias = p[bk][old_outputs].mean() if old_outputs else 0.0
    shared = ctx.scenario.il_type == "domain"
    for c in np.unique(pr.y):
        v = h[pr.y == c].mean(0)
        v = v / (np.linalg.norm(v) + 1e-8) * ref_norm
        col = int(c)
        if shared:
            p[Wk][:, col] = (1 - blend) * p[Wk][:, col] + blend * v
        else:
            p[Wk][:, col] = v
            p[bk][col] = ref_bias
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
    # under a freezing regime the positions are drawn within the editable layers only
    # (the reference edit could not touch frozen layers either)
    trainable = ctx.extra.get("trainable")
    from ..model import layer_names
    editable = np.concatenate([np.full(ctx.start[k].size, trainable is None or k in trainable) for k in layer_names(ctx.start)])
    if len(nz):
        pos = ctx.rng.choice(np.flatnonzero(editable), len(nz), replace=False)
        vals = delta[nz] * ctx.rng.choice([-1.0, 1.0], len(nz))
        out[pos] = ctx.rng.permutation(vals)
    return unflatten(start + out, ctx.start)


def weight_align(ctx: EditContext) -> Params:
    """Weight Aligning (Zhao et al. 2020, 'Maintaining discrimination and fairness in class
    incremental learning'). After fine-tuning on the new classes, the output-layer weight
    vectors of the new classes are much larger than those of the old classes, which biases
    every prediction towards the new classes. WA rescales the new-class columns by
    gamma = mean ||w_old|| / mean ||w_new||. Only the weights are touched (as in the paper);
    biases are left alone. Needs no data and no forward pass."""
    p = copy_params(ctx.start)
    Wk, _ = head_names(p)
    new_units = list(ctx.scenario.tasks[ctx.t].active_outputs)
    old_units = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs} - set(new_units))
    if not old_units or not new_units:
        return p
    norms = np.linalg.norm(p[Wk], axis=0)
    gamma = float(norms[old_units].mean() / (norms[new_units].mean() + 1e-12))
    p[Wk][:, new_units] *= gamma
    ctx.extra["wa_gamma"] = gamma
    return p


def probe_head(ctx: EditContext, l2: float = 1.0) -> Params:
    """Ridge-regression head (one-hot targets) on the probe set's penultimate features of the
    start model. l2 = 1.0 is fixed a priori (100 examples, 80 features). Costs one forward pass."""
    p = copy_params(ctx.start)
    pr = ctx.probe
    if len(pr) == 0:
        return p
    Wk, bk = head_names(p)
    _, h = forward(p, pr.x, return_hidden=True)
    X = np.hstack([h, np.ones((len(h), 1))]).astype(np.float64)
    Y = np.eye(p[bk].shape[0])[pr.y]
    W = np.linalg.solve(X.T @ X + l2 * np.eye(X.shape[1]), X.T @ Y)
    p[Wk] = W[:-1].astype(np.float32)
    p[bk] = W[-1].astype(np.float32)
    ctx.extra["forward_passes_used"] = 1
    ctx.extra["forward_examples_used"] = len(pr)
    return p


def probe_head_oracle(ctx: EditContext, l2: float = 1e-3) -> Params:
    """ORACLE: ridge head on the penultimate features of ``start`` fitted on the full training
    split of every task seen so far (old-task training data included). Upper bound for any
    head-only repair of W_B; reported as oracle, never as a competitor."""
    p = copy_params(ctx.start)
    Wk, bk = head_names(p)
    tasks = ctx.scenario.tasks[: ctx.t + 1]
    x = np.concatenate([tk.x_train for tk in tasks]); y = np.concatenate([tk.y_train for tk in tasks])
    _, h = forward(p, x, return_hidden=True)
    X = np.hstack([h, np.ones((len(h), 1))]).astype(np.float64)
    Y = np.eye(p[bk].shape[0])[y]
    W = np.linalg.solve(X.T @ X + l2 * np.eye(X.shape[1]), X.T @ Y)
    p[Wk] = W[:-1].astype(np.float32)
    p[bk] = W[-1].astype(np.float32)
    ctx.extra["forward_examples_used"] = len(x)
    return p


def bias_calib(ctx: EditContext) -> Params:
    """Probe-calibrated new-class logit correction, logit_new' = a * logit_new + c.

    The correction is folded into the output layer (W[:, new] *= a; b[new] = a*b[new] + c),
    so the result is an ordinary weight edit. (a, c) are chosen by grid search on the probe
    set with the task-balanced fitness used by every search baseline; each candidate costs
    one forward pass and exactly ``ctx.budget`` candidates are evaluated, so the method is
    budget-matched to the LLM condition it is compared with. Grid: budget <= 12 -> a = 1 and
    ``budget`` offsets c; otherwise a (sqrt(budget)) x (budget // sqrt) grid over
    a in [0.25, 1] and c in [-c_max, 0], c_max = 2 * std of the start model's probe logits."""
    p = copy_params(ctx.start)
    if ctx.budget <= 0 or len(ctx.probe) == 0:
        return p
    Wk, bk = head_names(p)
    new_units = list(ctx.scenario.tasks[ctx.t].active_outputs)
    old_units = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs} - set(new_units))
    if not old_units:
        return p
    fit = FitnessCounter(ctx)
    c_max = 2.0 * float(np.std(forward(p, ctx.probe.x)))     # scale only; not charged (no labels used)
    K = int(ctx.budget)
    if K <= 12:
        grid = [(1.0, c) for c in np.linspace(-c_max, 0.0, K)]
    else:
        na = int(np.sqrt(K)); nc = K // na
        grid = [(a, c) for a in np.linspace(0.25, 1.0, na) for c in np.linspace(-c_max, 0.0, nc)]

    def apply(a: float, c: float) -> Params:
        q = copy_params(p)
        q[Wk][:, new_units] *= a
        q[bk][new_units] = a * q[bk][new_units] + c
        return q

    best, best_f = (1.0, 0.0), -np.inf
    for a, c in grid:
        f = fit(apply(a, c))
        if f > best_f:
            best, best_f = (a, c), f
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["best_probe_fitness"] = best_f
    ctx.extra["calib_a"], ctx.extra["calib_c"] = float(best[0]), float(best[1])
    return apply(*best)


METHODS = {
    "naive_ws": naive_ws,
    "average": average,
    "interp_probe": interp_probe,
    "interp_oracle": interp_oracle,
    "imprint": imprint,
    "random_edit": random_edit,
    "weight_align": weight_align,
    "bias_calib": bias_calib,
    "probe_head": probe_head,
    "probe_head_oracle": probe_head_oracle,
}


def _recipe(ctx):            # scripted Gate-3 recipe (fits on the probe set); see baselines/recipe.py
    from .recipe import recipe_distill
    return recipe_distill(ctx)


def _recipe_new(ctx):
    from .recipe import recipe_distill_from_new
    return recipe_distill_from_new(ctx)


def splice_calibrate(ctx: EditContext) -> Params:
    """Scripted 'splice + calibrate': old-class output columns and biases from W_A, new-class
    ones from W_B (conv layers from W_B, i.e. the start model), then one scale and one offset
    for the OLD-class logits relative to the new-class logits, logit_old' = a * logit_old + c,
    chosen on the probe set with a 5 x 5 grid = exactly 25 forward passes (only the relative
    scale/offset between the two groups matters for the arg-max). Reported as a scripted baseline.

    Grid: a in geomspace(0.5, 8), c in [-c_max, c_max], c_max = 2 std of the spliced model's probe
    logits. Checked 2026-11-18 (scripts/splice_check.py -> report_assets/splice_check.md): the
    family's own ceiling with (a, c) fit on the TEST set is 0.48-0.54 all-digit in the head regime,
    because W_A's old-class logits are as confident on new digits as on old ones; a wider grid or
    an offset-before-scale parametrisation moves the probe-chosen result by at most ±0.02-0.05 in
    either direction, so the grid was left as pre-registered."""
    p = copy_params(ctx.start)
    if ctx.new is None or len(ctx.probe) == 0:
        return p
    Wk, bk = head_names(p)
    new_units = list(ctx.scenario.tasks[ctx.t].active_outputs)
    old_units = sorted({u for tk in ctx.scenario.tasks[: ctx.t] for u in tk.active_outputs} - set(new_units))
    p[Wk][:, old_units] = ctx.old[Wk][:, old_units]
    p[bk][old_units] = ctx.old[bk][old_units]
    fit = FitnessCounter(ctx)
    lg = forward(p, ctx.probe.x)
    c_max = 2.0 * float(np.std(lg))
    K = max(int(ctx.budget), 4)
    na = int(np.sqrt(K)); nc = K // na
    best, best_f = (1.0, 0.0), -np.inf

    def apply(a, c):
        q = copy_params(p)
        q[Wk][:, old_units] *= a
        q[bk][old_units] = a * q[bk][old_units] + c
        return q
    for a in np.geomspace(0.5, 8.0, na):
        for c in np.linspace(-c_max, c_max, nc):
            f = fit(apply(a, c))
            if f > best_f:
                best, best_f = (a, c), f
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["calib_a"], ctx.extra["calib_c"] = float(best[0]), float(best[1])
    return apply(*best)


METHODS["splice_calibrate"] = splice_calibrate
METHODS["interp_harmonic"] = interp_harmonic
METHODS["interp_harmonic_oracle"] = interp_harmonic_oracle
METHODS["recipe_distill"] = _recipe
METHODS["recipe_distill_from_new"] = _recipe_new
