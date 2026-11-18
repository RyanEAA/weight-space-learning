"""Budget-matched gradient-free search baselines.

Each method gets exactly ``ctx.budget`` evaluations of the fitness function
(accuracy on the probe set = one forward pass each), the same number the LLM
condition C2 may spend through its forward_pass tool. They show whether the LLM's
edits beat blind search with identical information and identical compute.

  random_search : best of K Gaussian perturbations around the start point
  es_1p1        : (1+1)-ES with the 1/5 success rule, K generations
  cma_es        : CMA-ES (Hansen) in a low-dimensional 'merge' space: per-layer
                  interpolation coefficients between old and new (one per parameter
                  tensor: 4 for the MLP, 8 for the 1-D CNN) plus per-output bias offsets
                  (full-space CMA-ES is meaningless with K <= 50 evaluations)

With budget 0 every method returns the start point unchanged. In merge mode the start
point is the plain weight average of old and new (the same starting point the LLM is
told about); in extend mode it is the imprinted model.
"""
from __future__ import annotations

import numpy as np

from ..model import Params, flatten, head_names, layer_names, unflatten
from .weightspace import EditContext, FitnessCounter, average, imprint, probe_harmonic


def _start(ctx: EditContext) -> Params:
    return average(ctx) if ctx.new is not None else imprint(ctx)


def _sigma(ctx: EditContext, start: Params) -> float:
    """Perturbation scale: a fraction of the per-parameter RMS of the start point, or,
    in merge mode, of the old-new difference (the natural scale of the merge problem)."""
    rel = float(ctx.extra.get("search_sigma_rel", 0.1))
    ref = flatten(ctx.new) - flatten(ctx.old) if ctx.new is not None else flatten(start)
    return rel * float(np.sqrt(np.mean(ref ** 2)) + 1e-8)


def random_search(ctx: EditContext) -> Params:
    start = _start(ctx)
    if ctx.budget <= 0:
        return start
    fit = FitnessCounter(ctx)
    x0 = flatten(start)
    sigma = _sigma(ctx, start)
    best_x, best_f = x0, -np.inf
    for _ in range(ctx.budget):
        cand = x0 + ctx.rng.normal(0, sigma, size=x0.shape).astype(np.float32)
        f = fit(unflatten(cand, start))
        if f > best_f:
            best_x, best_f = cand, f
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["best_probe_fitness"] = best_f
    return unflatten(best_x, start)


def es_1p1(ctx: EditContext) -> Params:
    """(1+1)-ES: mutate the incumbent, keep the child if it is at least as good;
    sigma grows on success and shrinks on failure (1/5 rule)."""
    start = _start(ctx)
    if ctx.budget <= 0:
        return start
    fit = FitnessCounter(ctx)
    x = flatten(start)
    sigma = _sigma(ctx, start)
    f_x = fit(unflatten(x, start))          # evaluating the parent costs one pass
    while fit.calls < ctx.budget:
        child = x + ctx.rng.normal(0, sigma, size=x.shape).astype(np.float32)
        f_c = fit(unflatten(child, start))
        if f_c >= f_x:
            x, f_x = child, f_c
            sigma *= 1.5
        else:
            sigma *= 1.5 ** (-0.25)
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["best_probe_fitness"] = f_x
    return unflatten(x, start)


class HarmonicFitness(FitnessCounter):
    """Balance-matched fitness: harmonic mean of per-task probe accuracy (+ the same log-p tie-breaker)."""

    def __call__(self, p: Params) -> float:
        self.calls += 1
        return probe_harmonic(p, self.ctx) + 0.01 * (probe_fitness_logp(p, self.ctx))


def probe_fitness_logp(p: Params, ctx: EditContext) -> float:
    from .weightspace import probe_fitness, probe_accuracy
    return probe_fitness(p, ctx) - probe_accuracy(p, ctx)        # the 0.01 * mean log p term alone (x100)


def cma_es_harmonic(ctx: EditContext) -> Params:
    """CMA-ES with the harmonic-mean fitness (balance-matched); otherwise identical to cma_es."""
    ctx.extra["fitness"] = "harmonic"
    return cma_es(ctx)


def cma_es(ctx: EditContext) -> Params:
    """CMA-ES over a low-dimensional merge parameterisation.

    genotype z = [alpha_W1, alpha_b1, alpha_W2, alpha_b2, bias_offsets(n_out)];
    phenotype = old + alpha_layer * (new - old) per layer, plus b2 += bias_offsets.
    In extend mode (no ``new``) only the bias offsets are searched around the
    imprinted model.
    """
    import cma

    start = _start(ctx)
    if ctx.budget <= 0:
        return start
    fit = HarmonicFitness(ctx) if ctx.extra.get("fitness") == "harmonic" else FitnessCounter(ctx)
    names = [k for k in layer_names(start) if k in ctx.extra["trainable"]] if ctx.extra.get("trainable") else layer_names(start)
    Wk, bk = head_names(start)
    n_layers = len(names)
    n_out = start[bk].shape[0]
    merge = ctx.new is not None

    def decode(z: np.ndarray) -> Params:
        p = {k: start[k].copy() for k in layer_names(start)}      # frozen tensors stay (identical in old/new)
        if merge:
            for i, k in enumerate(names):
                a = float(np.clip(z[i], -0.5, 1.5))
                p[k] = ((1 - a) * ctx.old[k] + a * ctx.new[k]).astype(np.float32)
            off = z[n_layers:]
        else:
            p = {k: start[k].copy() for k in names}
            off = z
        p[bk] = (p[bk] + off.astype(np.float32)).astype(np.float32)
        return p

    z0 = np.concatenate([[0.5] * n_layers, np.zeros(n_out)]) if merge else np.zeros(n_out)
    bscale = float(np.std(start[bk]) + 0.1)
    opts = {"seed": int(ctx.rng.integers(1, 2**31 - 1)), "verbose": -9, "maxfevals": ctx.budget,
            "popsize": max(4, min(8, ctx.budget // 2)),
            "CMA_stds": ([0.25] * n_layers if merge else []) + [bscale] * n_out}
    es = cma.CMAEvolutionStrategy(z0, 1.0, opts)
    best_z, best_f = z0, fit(decode(z0))
    while fit.calls < ctx.budget and not es.stop():
        zs = es.ask()
        fs = []
        for z in zs:
            if fit.calls >= ctx.budget:
                fs.append(1.0)  # unevaluated: worst fitness
                continue
            f = fit(decode(z))
            fs.append(1.0 - f)
            if f > best_f:
                best_z, best_f = z, f
        es.tell(zs, fs)
    ctx.extra["forward_passes_used"] = fit.calls
    ctx.extra["forward_examples_used"] = fit.calls * len(ctx.probe)
    ctx.extra["best_probe_fitness"] = best_f
    return decode(best_z)


METHODS = {"random_search": random_search, "es_1p1": es_1p1, "cma_es": cma_es, "cma_es_harmonic": cma_es_harmonic}
