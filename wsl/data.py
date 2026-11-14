"""Datasets and incremental-learning scenarios.

Everything here is plain numpy. Datasets are small on purpose (7x7 MNIST, 40-d
MNIST-1D) so that the whole network fits in an LLM prompt.

Seeds
-----
Two independent seeds are used throughout:
  * ``data_seed``  -> task permutations (Permuted MNIST), MNIST-1D generation,
                      per-task subsampling, probe / example / buffer sampling,
                      and the secret input permutation of the contamination control
  * ``model_seed`` -> weight initialisation and SGD minibatch order
(see wsl.runner for how they are threaded through)

Scenario types (van de Ven, Tuytelaars & Tolias, Nat. Mach. Intell. 2022)
-------------------------------------------------------------------------
  task-IL   : task identity given at test time -> predict among the task's own classes
              (implemented as a shared 10-way head masked to the active classes)
  domain-IL : task identity NOT given, labels shared across tasks -> 2-way head for
              Split MNIST ("first vs second class of the pair"), 10-way for Permuted MNIST
  class-IL  : task identity NOT given, must pick among ALL classes seen so far -> 10-way head
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

DATA_DIR = os.environ.get("WSL_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))


# ----------------------------------------------------------------------------
# Raw datasets
# ----------------------------------------------------------------------------

def _mnist_cache_path(side: int) -> str:
    return os.path.join(DATA_DIR, f"mnist_{side}x{side}.npz")


def load_mnist(side: int = 7) -> Dict[str, np.ndarray]:
    """MNIST, average-pooled from 28x28 to ``side`` x ``side`` and scaled to [0, 1].

    Downloaded once through torchvision and cached as an .npz in DATA_DIR.
    Returns dict with x_train (60000, side*side) float32, y_train int64, x_test, y_test.
    """
    assert 28 % side == 0, "side must divide 28"
    path = _mnist_cache_path(side)
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    os.makedirs(DATA_DIR, exist_ok=True)
    from torchvision.datasets import MNIST  # imported lazily: only needed once

    out = {}
    for split, name in (("train", True), ("test", False)):
        ds = MNIST(os.path.join(DATA_DIR, "mnist_raw"), train=name, download=True)
        x = ds.data.numpy().astype(np.float32) / 255.0  # (N, 28, 28)
        f = 28 // side
        x = x.reshape(-1, side, f, side, f).mean(axis=(2, 4)).reshape(-1, side * side)
        out[f"x_{split}"] = x.astype(np.float32)
        out[f"y_{split}"] = ds.targets.numpy().astype(np.int64)
    np.savez_compressed(path, **out)
    return out


def load_mnist1d(data_seed: int, num_samples: int = 6000, train_split: float = 0.8) -> Dict[str, np.ndarray]:
    """MNIST-1D (Greydanus & Kobak 2020), procedurally generated with ``data_seed``.

    Because the data are generated from a seed rather than downloaded, each data seed
    gives a genuinely new sample; this is the low-contamination dataset of the study.
    40 features per example, 10 classes.
    """
    from mnist1d.data import get_dataset_args, make_dataset

    args = get_dataset_args()
    args.seed = int(data_seed)
    args.num_samples = int(num_samples)
    args.train_split = float(train_split)
    d = make_dataset(args)
    return {
        "x_train": d["x"].astype(np.float32),
        "y_train": d["y"].astype(np.int64),
        "x_test": d["x_test"].astype(np.float32),
        "y_test": d["y_test"].astype(np.int64),
    }


def load_cifar10_features(n_components: int = 64) -> Dict[str, np.ndarray]:
    """Optional: CIFAR-10 passed through a frozen ImageNet ResNet-18, then PCA to
    ``n_components`` dims so that a 64 -> 32 -> 10 head is still inspectable.
    Cached in DATA_DIR after the first (slow, CPU-only) extraction."""
    path = os.path.join(DATA_DIR, f"cifar10_resnet18_pca{n_components}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return {k: d[k] for k in d.files}
    os.makedirs(DATA_DIR, exist_ok=True)
    import torch
    from torchvision import transforms
    from torchvision.datasets import CIFAR10
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval()
    tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                             transforms.Normalize(weights.transforms().mean, weights.transforms().std)])
    feats = {}
    with torch.no_grad():
        for split, train in (("train", True), ("test", False)):
            ds = CIFAR10(os.path.join(DATA_DIR, "cifar_raw"), train=train, download=True, transform=tf)
            dl = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=2)
            xs, ys = [], []
            for xb, yb in dl:
                xs.append(net(xb).numpy())
                ys.append(yb.numpy())
            feats[f"x_{split}"] = np.concatenate(xs)
            feats[f"y_{split}"] = np.concatenate(ys).astype(np.int64)
    # PCA fitted on the training features, then rescaled to roughly [0, 1]
    mu = feats["x_train"].mean(0)
    u, s, vt = np.linalg.svd(feats["x_train"] - mu, full_matrices=False)
    proj = vt[:n_components].T
    out = {}
    for split in ("train", "test"):
        z = (feats[f"x_{split}"] - mu) @ proj
        out[f"x_{split}"] = z.astype(np.float32)
        out[f"y_{split}"] = feats[f"y_{split}"]
    lo, hi = out["x_train"].min(0), out["x_train"].max(0)
    for split in ("train", "test"):
        out[f"x_{split}"] = ((out[f"x_{split}"] - lo) / (hi - lo + 1e-8)).astype(np.float32)
    np.savez_compressed(path, **out)
    return out


# ----------------------------------------------------------------------------
# Scenario construction
# ----------------------------------------------------------------------------

@dataclass
class Task:
    """One task of a sequence.

    ``classes`` are the original dataset labels that make up the task; ``y_*`` hold
    the labels *as the network sees them* (already remapped for domain-IL).
    ``active_outputs`` lists the output units that are valid for this task; it is used
    for task-IL masking at test time and for the per-task cross-entropy in training.
    """
    id: int
    name: str
    classes: List[int]
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    active_outputs: List[int]
    perm: Optional[np.ndarray] = None  # pixel permutation (permuted MNIST)


@dataclass
class Scenario:
    name: str            # e.g. "split_mnist/class"
    dataset: str         # split_mnist | permuted_mnist | mnist1d | cifar10_feats
    il_type: str         # task | domain | class
    n_inputs: int
    n_outputs: int
    tasks: List[Task]
    class_names: Dict[int, str] = field(default_factory=dict)
    input_perm: Optional[np.ndarray] = None  # secret input permutation (contamination control)
    notes: str = ""

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    def description(self) -> str:
        """Human-readable description used in LLM prompts (never mentions test data)."""
        d = {
            "task": "Task-incremental: at test time the task identity is known, so the prediction "
                    "is the arg-max over the output units that belong to that task only.",
            "domain": "Domain-incremental: the task identity is NOT known at test time and all tasks "
                      "share the same output units; the network must handle inputs from every task.",
            "class": "Class-incremental: the task identity is NOT known at test time and the "
                     "prediction is the arg-max over ALL output units, so the network must "
                     "distinguish classes from different tasks.",
        }[self.il_type]
        return f"Dataset: {self.dataset}. {d}"


def _subsample(x: np.ndarray, y: np.ndarray, n: Optional[int], rng: np.random.Generator):
    if n is None or n >= len(x):
        return x, y
    idx = rng.choice(len(x), n, replace=False)
    return x[idx], y[idx]


def make_scenario(dataset: str, il_type: str, data_seed: int, n_tasks: int = 5,
                  classes_per_task: int = 2, train_per_task: Optional[int] = None,
                  input_perm_control: bool = False, mnist_side: int = 7,
                  mnist1d_samples: int = 6000, standardize: bool = True) -> Scenario:
    """Build a task sequence.

    dataset: 'split_mnist' | 'permuted_mnist' | 'mnist1d' | 'cifar10_feats'
    il_type: 'task' | 'domain' | 'class'   (permuted_mnist is domain-IL only)
    input_perm_control: apply a fixed secret permutation of the input features to all
        data (train, test, probes). It preserves everything an MLP can learn but destroys
        any prior knowledge of what a digit looks like.
    standardize: subtract the global training mean and divide by the global std (one
        scalar each). Zero-mean inputs keep ReLU units alive under sequential
        fine-tuning; with raw [0, 1] pixels a 49-32-10 net loses ~2/3 of its hidden
        units by the last task, which would confound every weight-space comparison.
    """
    rng = np.random.default_rng([int(data_seed), 1234])
    if dataset in ("split_mnist", "permuted_mnist"):
        raw = load_mnist(mnist_side)
        names = {i: str(i) for i in range(10)}
    elif dataset == "mnist1d":
        raw = load_mnist1d(data_seed, mnist1d_samples)
        names = {i: str(i) for i in range(10)}
    elif dataset == "cifar10_feats":
        raw = load_cifar10_features()
        names = dict(enumerate(["airplane", "automobile", "bird", "cat", "deer", "dog", "frog",
                                "horse", "ship", "truck"]))
    else:
        raise ValueError(dataset)

    n_inputs = raw["x_train"].shape[1]
    if standardize:
        mu, sd = float(raw["x_train"].mean()), float(raw["x_train"].std())
        for k in ("x_train", "x_test"):
            raw[k] = ((raw[k] - mu) / sd).astype(np.float32)
    input_perm = None
    if input_perm_control:
        # drawn from a separate stream so that it does not shift the other draws
        input_perm = np.random.default_rng([int(data_seed), 9999]).permutation(n_inputs)
        for k in ("x_train", "x_test"):
            raw[k] = raw[k][:, input_perm]

    tasks: List[Task] = []
    if dataset == "permuted_mnist":
        if il_type != "domain":
            raise ValueError("permuted_mnist is a domain-IL benchmark")
        n_out = 10
        for t in range(n_tasks):
            perm = np.arange(n_inputs) if t == 0 else rng.permutation(n_inputs)
            xtr, ytr = _subsample(raw["x_train"], raw["y_train"], train_per_task, rng)
            tasks.append(Task(t, f"perm{t}", list(range(10)), xtr[:, perm], ytr,
                              raw["x_test"][:, perm], raw["y_test"], list(range(10)), perm))
        notes = "task 0 is the identity permutation"
    else:
        n_classes = 10
        groups = [list(range(i, i + classes_per_task)) for i in range(0, n_classes, classes_per_task)][:n_tasks]
        n_out = classes_per_task if il_type == "domain" else n_classes
        for t, cls in enumerate(groups):
            tr = np.isin(raw["y_train"], cls)
            te = np.isin(raw["y_test"], cls)
            xtr, ytr = _subsample(raw["x_train"][tr], raw["y_train"][tr], train_per_task, rng)
            xte, yte = raw["x_test"][te], raw["y_test"][te]
            if il_type == "domain":
                remap = {c: i for i, c in enumerate(cls)}
                ytr = np.vectorize(remap.get)(ytr)
                yte = np.vectorize(remap.get)(yte)
                active = list(range(classes_per_task))
            else:
                active = list(cls)
            tasks.append(Task(t, "+".join(names[c] for c in cls), cls, xtr, ytr, xte, yte, active))
        notes = f"{classes_per_task} classes per task, fixed class order"
    return Scenario(f"{dataset}/{il_type}", dataset, il_type, n_inputs, n_out, tasks, names, input_perm, notes)


# ----------------------------------------------------------------------------
# Probe sets / example sets (what the LLM and the search baselines may look at)
# ----------------------------------------------------------------------------

@dataclass
class ProbeSet:
    """Labelled examples a method may look at at a task boundary.

    Drawn from the TRAINING split only. ``task_ids`` says which task each probe came
    from and ``is_new`` whether it belongs to the task being added. ``ids`` are stable
    identifiers used by the forward_pass tool.
    """
    x: np.ndarray
    y: np.ndarray
    task_ids: np.ndarray
    is_new: np.ndarray
    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    @property
    def new(self) -> "ProbeSet":
        m = self.is_new
        return ProbeSet(self.x[m], self.y[m], self.task_ids[m], self.is_new[m], self.ids[m])


def sample_per_class(x: np.ndarray, y: np.ndarray, per_class: int, rng: np.random.Generator):
    """Class-balanced sample: ``per_class`` indices from every class present in y."""
    idx = []
    for c in np.unique(y):
        pool = np.flatnonzero(y == c)
        idx.extend(rng.choice(pool, min(per_class, len(pool)), replace=False).tolist())
    return np.array(sorted(idx), dtype=np.int64)


def make_probe_set(scenario: Scenario, t: int, k_new: int, old_per_class: int,
                   data_seed: int) -> ProbeSet:
    """Probe set for the boundary where task ``t`` is added.

    k_new examples per class of task t (the 'examples shown' of the protocol) plus
    ``old_per_class`` examples per class of every earlier task (the same amount of
    retained data an experience-replay buffer holds). Set old_per_class = 0 to give
    weight-space methods no information at all about earlier tasks.
    """
    rng = np.random.default_rng([int(data_seed), 777, int(t)])
    xs, ys, ts, news = [], [], [], []
    for j in range(t + 1):
        task = scenario.tasks[j]
        per = k_new if j == t else old_per_class
        if per <= 0:
            continue
        # old-task samples are drawn with the stream of *their* task so that the same
        # buffer is reused at every later boundary (as a replay buffer would be)
        r = rng if j == t else np.random.default_rng([int(data_seed), 777, int(j), 1])
        idx = sample_per_class(task.x_train, task.y_train, per, r)
        xs.append(task.x_train[idx]); ys.append(task.y_train[idx])
        ts.append(np.full(len(idx), j)); news.append(np.full(len(idx), j == t))
    if not xs:
        return ProbeSet(np.zeros((0, scenario.n_inputs), np.float32), np.zeros(0, np.int64),
                        np.zeros(0, np.int64), np.zeros(0, bool), np.zeros(0, np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys)
    tid = np.concatenate(ts); new = np.concatenate(news)
    return ProbeSet(x, y, tid, new, np.arange(len(x)))
