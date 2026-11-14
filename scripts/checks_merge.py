#!/usr/bin/env python
"""Sanity checks on the Merge setting (no LLM), written to report_assets/checks_merge.md:
  (a) Weight Aligning: output-column norms before/after, fraction of test predictions changed,
      old/new/all accuracy, on all 5 seeds (it equals naive: why).
  (b) Linear probe on W_B's 80-d penultimate features (fit on the training split of all ten
      digits, evaluated on the test split) vs. the same probe on W_A's and a random net's
      features: are the old-digit features destroyed, or only the head biased?
  (c) Forgetting curves during task-B fine-tuning (naive, EWC, ER): old/new/all test accuracy
      after every epoch and every 5 gradient steps in epoch 1 -> fig_forgetting_curve.png + CSV.

    .venv/bin/python scripts/checks_merge.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wsl.baselines import gradient  # noqa: E402
from wsl.baselines.weightspace import EditContext, weight_align  # noqa: E402
from wsl.data import make_probe_set, make_scenario  # noqa: E402
from wsl.model import accuracy, eval_union, forward, init_params, predict  # noqa: E402
from wsl.plots import CAT, INK, INK2  # noqa: E402

SEEDS = [(0, 10), (1, 11), (2, 12), (3, 13), (4, 14)]
GCFG = gradient.GradConfig(epochs=60, lr=2e-3, batch_size=64, ewc_lambda=100.0, buffer_per_class=10)
OUT = "report_assets"


def models_for(ds, ms):
    sc = make_scenario("mnist1d", "class", ds, n_tasks=2, classes_per_task=5)
    p0 = init_params(40, 16, 10, ms, "cnn1d")
    wa = gradient.finetune(p0, sc.tasks[0], sc, GCFG, ms)
    wb = gradient.finetune(wa, sc.tasks[1], sc, GCFG, ms)
    return sc, p0, wa, wb


def linear_probe(feats_tr, y_tr, feats_te, y_te, classes, l2=1e-3):
    """Multinomial logistic regression (closed-form ridge on one-hot targets is enough here:
    80-d features, 4800 examples) restricted to ``classes``; returns test accuracy on those classes."""
    m_tr = np.isin(y_tr, classes); m_te = np.isin(y_te, classes)
    X = np.hstack([feats_tr[m_tr], np.ones((m_tr.sum(), 1))]); Y = np.eye(10)[y_tr[m_tr]][:, classes]
    W = np.linalg.solve(X.T @ X + l2 * np.eye(X.shape[1]), X.T @ Y)
    Xte = np.hstack([feats_te[m_te], np.ones((m_te.sum(), 1))])
    pred = np.array(classes)[(Xte @ W).argmax(1)]
    return float((pred == y_te[m_te]).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# Merge setting checks (no LLM)", ""]
    # ---------------- (a) Weight Aligning ---------------------------------------------------
    md += ["## (a) Weight Aligning equals naive: why", "",
           "| seed | old-col norm W_B | new-col norm W_B | gamma | new-col norm after | predictions changed | old acc before/after | new acc before/after | all before/after |",
           "|---|---|---|---|---|---|---|---|---|"]
    cache = {}
    for ds, ms in SEEDS:
        sc, p0, wa, wb = models_for(ds, ms); cache[(ds, ms)] = (sc, p0, wa, wb)
        probe = make_probe_set(sc, 1, 10, 10, ds)
        ctx = EditContext(sc, 1, wa, wb, probe, budget=0)
        q = weight_align(ctx)
        n = np.linalg.norm(wb["head.W"], axis=0); n2 = np.linalg.norm(q["head.W"], axis=0)
        xte = np.concatenate([t.x_test for t in sc.tasks]); yte = np.concatenate([t.y_test for t in sc.tasks])
        changed = float((predict(wb, xte) != predict(q, xte)).mean())
        o, nw = sc.tasks
        md.append(f"| ds{ds} | {n[:5].mean():.3f} | {n[5:].mean():.3f} | {ctx.extra['wa_gamma']:.3f} | {n2[5:].mean():.3f} | "
                  f"{100 * changed:.1f} % | {accuracy(wb, o.x_test, o.y_test):.3f} / {accuracy(q, o.x_test, o.y_test):.3f} | "
                  f"{accuracy(wb, nw.x_test, nw.y_test):.3f} / {accuracy(q, nw.x_test, nw.y_test):.3f} | "
                  f"{eval_union(wb, sc):.3f} / {eval_union(q, sc):.3f} |")
    md += ["", "Fine-tuning with Adam did not inflate the new-class columns (gamma ≈ 1), so rescaling them changes "
           "almost nothing. WA's premise (new-class weight vectors grow large) does not hold for this optimiser/"
           "architecture: the old classes are suppressed through the shared features and the old-class columns, not "
           "through the norm of the new-class columns.", ""]
    # ---------------- (b) linear probe -------------------------------------------------------
    md += ["## (b) Linear probe on the 80-d penultimate features (ridge-regression classifier, fit on the full "
           "training split, test accuracy)", "",
           "| seed | features | old digits 0-4 (5-way) | new digits 5-9 (5-way) | all digits (10-way) |", "|---|---|---|---|---|"]
    rows_b = []
    for ds, ms in SEEDS:
        sc, p0, wa, wb = cache[(ds, ms)]
        xtr = np.concatenate([t.x_train for t in sc.tasks]); ytr = np.concatenate([t.y_train for t in sc.tasks])
        xte = np.concatenate([t.x_test for t in sc.tasks]); yte = np.concatenate([t.y_test for t in sc.tasks])
        for name, p in (("W_A", wa), ("W_B", wb), ("random init", p0)):
            ftr = forward(p, xtr, return_hidden=True)[1]; fte = forward(p, xte, return_hidden=True)[1]
            r = (ds, name, linear_probe(ftr, ytr, fte, yte, list(range(5))), linear_probe(ftr, ytr, fte, yte, list(range(5, 10))),
                 linear_probe(ftr, ytr, fte, yte, list(range(10))))
            rows_b.append(r)
            md.append(f"| ds{ds} | {name} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} |")
    b = pd.DataFrame(rows_b, columns=["seed", "features", "old5", "new5", "all10"])
    g = b.groupby("features")[["old5", "new5", "all10"]].mean()
    md += ["", "Means over seeds: " + "; ".join(f"{k}: old {v.old5:.3f}, new {v.new5:.3f}, all {v.all10:.3f}" for k, v in g.iterrows()), ""]
    # the same head fit on the 100-example probe set only (what the LLM could reach with 1 forward pass)
    from wsl.baselines.weightspace import probe_head
    md += ["Head refit on the **probe set only** (100 examples, ridge l2 = 1, one forward pass; method `probe_head`):", "",
           "| seed | old | new | all |", "|---|---|---|---|"]
    ph = []
    for ds, ms in SEEDS:
        sc, p0, wa, wb = cache[(ds, ms)]
        ctx = EditContext(sc, 1, wa, wb, make_probe_set(sc, 1, 10, 10, ds), budget=1)
        q = probe_head(ctx)
        r = (accuracy(q, sc.tasks[0].x_test, sc.tasks[0].y_test), accuracy(q, sc.tasks[1].x_test, sc.tasks[1].y_test), eval_union(q, sc))
        ph.append(r); md.append(f"| ds{ds} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} |")
    md += [f"| mean | {np.mean([r[0] for r in ph]):.3f} | {np.mean([r[1] for r in ph]):.3f} | {np.mean([r[2] for r in ph]):.3f} |", "",
           "Reading: W_B's features are NOT destroyed. With a linear head refitted on the full training split they classify "
           "the old digits at 0.81 (W_A's features: 0.89; random features: 0.55) and all ten digits at 0.66, about the level "
           "of ER and HNET+ENT. What fine-tuning broke is the *old-class head columns* (and biases), which no longer match the "
           "drifted features; rescaling them (Weight Aligning) or shifting the new-class logits (bias calibration, oracle "
           "calibration) cannot fix that. A refit needs data, though: from the 100-example probe set alone the refitted head "
           "reaches only 0.36 all-digit accuracy (over-fit; below naive's 0.47), so at the LLM's information level a "
           "head-only repair does not beat W_B either. The earlier statement that 'the forgetting lives in the features' was "
           "too strong; the accurate statement is: the features drifted enough that the stored old-class head is useless, "
           "and recovering them needs a head fitted on far more labelled data than the probe set provides.", ""]
    # ---------------- (c) forgetting curves -------------------------------------------------
    md += ["## (c) Forgetting curves during task-B fine-tuning (seed ds0/ms10)", ""]
    sc, p0, wa, wb = cache[(0, 10)]
    curves = []

    def make_cb(method):
        def cb(t, epoch, step, params, seen, fwd):
            if t != 1:
                return
            curves.append({"method": method, "epoch": epoch, "step": step, "examples_seen_B": seen,
                           "old": accuracy(params, sc.tasks[0].x_test, sc.tasks[0].y_test),
                           "new": accuracy(params, sc.tasks[1].x_test, sc.tasks[1].y_test), "all": eval_union(params, sc)})
        return cb

    for method in ("naive", "ewc", "er"):
        def epoch_cb(t, epoch, params, seen, fwd, m=method):
            make_cb(m)(t, epoch, 38, params, seen, fwd)      # end of epoch (38 steps per epoch)
        def batch_cb(t, epoch, step, params, seen, fwd, m=method):
            if epoch == 0:
                make_cb(m)(t, epoch, step, params, seen, fwd)
        gradient.train_sequence(method, sc, p0, GCFG, 10, epoch_callback=epoch_cb, batch_callback=batch_cb, batch_every=5)
    c = pd.DataFrame(curves)
    c["x"] = c["epoch"] + c["step"] / 38.0
    c.to_csv(os.path.join(OUT, "forgetting_curve.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (lo, hi, title) in zip(axes, ((0, 1.02, "epoch 1 (every 5 gradient steps)"), (0, 60, "60 epochs"))):
        for i, m in enumerate(("naive", "ewc", "er")):
            d = c[c.method == m]
            d = d[(d.x >= lo) & (d.x <= hi)] if hi > 2 else d[d.epoch == 0]
            ax.plot(d.x, d.old, color=CAT[i], linewidth=1.3, label=f"{m}: old (0-4)")
            ax.plot(d.x, d.new, color=CAT[i], linewidth=1.3, linestyle="--", label=f"{m}: new (5-9)")
            ax.plot(d.x, d["all"], color=CAT[i], linewidth=0.9, linestyle=":", label=f"{m}: all")
        ax.set_xlabel("epochs of task-B fine-tuning"); ax.set_title(title, fontsize=9, color=INK); ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy"); axes[1].legend(fontsize=6, ncol=3, loc="upper right")
    fig.suptitle("Forgetting during task B (digits 5-9) on the 3k 1-D CNN, seed ds0", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_forgetting_curve.png")); plt.close(fig)
    md += ["| method | step/epoch | old | new | all |", "|---|---|---|---|---|"]
    for m in ("naive", "ewc", "er"):
        d = c[c.method == m]
        for _, r in d[(d.epoch == 0) & (d.step.isin([0, 5, 10, 20, 38]))].iterrows():
            md.append(f"| {m} | epoch 1, step {int(r.step)} | {r.old:.3f} | {r.new:.3f} | {r['all']:.3f} |")
        for ep in (1, 2, 3, 5, 10, 20, 59):
            r = d[(d.epoch == ep) & (d.step == 38)]
            if len(r):
                r = r.iloc[0]; md.append(f"| {m} | end of epoch {ep + 1} | {r.old:.3f} | {r.new:.3f} | {r['all']:.3f} |")
    md += ["", "![forgetting curve](fig_forgetting_curve.png)", "", "Full curves: `forgetting_curve.csv`."]
    open(os.path.join(OUT, "checks_merge.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
