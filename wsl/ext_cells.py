"""The eight dataset x architecture cells of the 2026-12 extension, frozen after stage 1.

Chosen on validation accuracy (scripts/ext_arch_search.py; results/ext_arch_datasets/stage1/), with the
stage 1 gate decisions of 2026-12-04: 0.92 is a reporting threshold, every cell is run, and the four cells
below it carry ``below_bar=True`` (labelled in every table and figure). Training settings (lr, epochs, Adam,
batch 64) are fixed per cell for every method.

A sweep config selects a cell with ``ext_cell: <dataset>/<family>``; ``runner.merge_cfg`` fills in the
scenario arguments, architecture and training settings from here.
"""
from __future__ import annotations

from typing import Any, Dict

SYNTHETIC = {"class_sep": 2.5, "n_informative": 10}          # all other settings: wsl.data.SYNTHETIC_DEFAULTS

# joint_test: mean joint test accuracy over seeds 0-4 (stage 1 confirmation)
CELLS: Dict[str, Dict[str, Any]] = {
    "mnist1d/cnn": dict(dataset="mnist1d", arch="cnn1d", width=16, arch_spec={"channels": [16, 16, 16], "kernels": [5, 5, 3]},
                        lr=0.01, epochs=100, n_params=2986, joint_test=0.927, below_bar=False),
    "mnist1d/mlp": dict(dataset="mnist1d", arch="mlp3", width=96, arch_spec=None,
                        lr=0.003, epochs=60, n_params=23530, joint_test=0.687, below_bar=True),
    "sklearn_digits/cnn": dict(dataset="sklearn_digits", arch="cnn2d", width=8, arch_spec={"channels": [8, 8, 8], "kernels": [3, 3, 3]},
                               lr=0.003, epochs=100, n_params=1338, joint_test=0.965, below_bar=False),
    "sklearn_digits/mlp": dict(dataset="sklearn_digits", arch="mlp2", width=16, arch_spec=None,
                               lr=0.01, epochs=50, n_params=1482, joint_test=0.974, below_bar=False),
    "synthetic/cnn": dict(dataset="synthetic", arch="cnn1d", width=16, arch_spec={"channels": [16, 16, 16], "kernels": [5, 5, 3]},
                          lr=0.003, epochs=150, n_params=2986, joint_test=0.897, below_bar=True),
    "synthetic/mlp": dict(dataset="synthetic", arch="mlp2", width=32, arch_spec=None,
                          lr=0.003, epochs=60, n_params=2698, joint_test=0.920, below_bar=False),
    "fashion14/cnn": dict(dataset="fashion_mnist", mnist_side=14, arch="cnn2d", width=32,
                          arch_spec={"channels": [32, 32, 32], "kernels": [3, 3, 3]},
                          lr=0.001, epochs=20, n_params=20106, joint_test=0.892, below_bar=True),
    "fashion14/mlp": dict(dataset="fashion_mnist", mnist_side=14, arch="mlp2", width=80, arch_spec=None,
                          lr=0.001, epochs=30, n_params=23050, joint_test=0.881, below_bar=True),
}
SEEDS = [0, 1, 2]              # Amendment 1 (2026-12-04); seeds 3 and 4 can be appended later
MODEL_SEED_OFFSET = 10         # model seed = data seed + 10


def cell_cfg(name: str) -> Dict[str, Any]:
    """Config fields of one cell (merged into a run config by runner.merge_cfg)."""
    c = CELLS[name]
    out = {"dataset": c["dataset"], "il_type": "class", "n_tasks": 2, "classes_per_task": 5,
           "arch": c["arch"], "width": c["width"], "arch_spec": c["arch_spec"], "val": True,
           "mnist_side": c.get("mnist_side", 7), "synthetic": SYNTHETIC if c["dataset"] == "synthetic" else None,
           "grad": {"epochs": c["epochs"], "lr": c["lr"], "batch_size": 64}}
    return out


def label(name: str) -> str:
    """Display label; cells below the 0.92 joint-accuracy threshold are marked."""
    c = CELLS[name]
    return name + (f" (below 0.92: {c['joint_test']:.3f})" if c["below_bar"] else "")
