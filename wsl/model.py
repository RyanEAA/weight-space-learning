"""Small networks kept as plain dicts of numpy arrays.

Two architectures are registered (``ARCHS``):

  mlp     params = {"W1": (n_in, width), "b1": (width,), "W2": (width, n_out), "b2": (n_out,)}
          logits = relu(x @ W1 + b1) @ W2 + b2
  mlp2    two hidden layers of ``width`` (W1,b1,W2,b2,W3,b3); used only to validate the compact
          HNET+ENT against hypercl's 400-400 Split MNIST classifier
  cnn1d   the 3k-parameter strided 1-D CNN used for MNIST-1D (40 inputs):
            conv1: 1 -> C channels, kernel 5, stride 2, pad 2   (40 -> 20)
            conv2: C -> C channels, kernel 5, stride 2, pad 2   (20 -> 10)
            conv3: C -> C channels, kernel 3, stride 2, pad 1   (10 -> 5)
            head : flatten (C*5) -> n_out
          params = {"conv1.W": (C, 1, 5), "conv1.b": (C,), "conv2.W": (C, C, 5), "conv2.b": (C,),
                    "conv3.W": (C, C, 3), "conv3.b": (C,), "head.W": (C*5, n_out), "head.b": (n_out,)}
          ReLU after every conv; no ReLU after the head.

Conventions shared by both: the *output layer* weight is stored as (in_features, n_out)
so that **column j of the head is output unit j** (``head_names(p)`` returns its keys),
and the key order of the dict is the canonical layer order (``layer_names(p)``). The
architecture is inferred from the keys (``arch_of(p)``), so a params dict is fully
self-describing and every consumer (LLM tools, weight-space baselines, search, metrics)
works on either network. Gradient baselines use the torch mirror (``to_torch`` /
``from_torch``); everything else is numpy and never computes a gradient.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

Params = Dict[str, np.ndarray]
LAYER_ORDER = ["W1", "b1", "W2", "b2"]          # MLP layer order (kept for backwards compatibility)
CNN_CHANNELS = 16                                 # the 3k network of the report (2,986 parameters)
CNN_INPUT_LEN = 40                                # MNIST-1D


# ----------------------------------------------------------------------------
# architecture specs
# ----------------------------------------------------------------------------

@dataclass
class ConvSpec:
    name: str
    c_in: int
    c_out: int
    k: int
    stride: int
    pad: int


@dataclass
class Arch:
    """Static description of a network family. ``init`` builds params; ``forward`` runs them."""
    name: str
    convs: List[ConvSpec] = field(default_factory=list)      # cnn1d only
    hidden_key: Tuple[str, str] = ("W1", "b1")                # mlp only

    @property
    def is_cnn(self) -> bool:
        return self.name == "cnn1d"


MLP_ARCH = Arch("mlp")
MLP2_ARCH = Arch("mlp2")


def cnn_arch(channels: int = CNN_CHANNELS) -> Arch:
    c = int(channels)
    return Arch("cnn1d", convs=[ConvSpec("conv1", 1, c, 5, 2, 2), ConvSpec("conv2", c, c, 5, 2, 2),
                                ConvSpec("conv3", c, c, 3, 2, 1)])


ARCHS = {"mlp": MLP_ARCH, "mlp2": MLP2_ARCH, "cnn1d": cnn_arch()}


def arch_of(p: Params) -> Arch:
    """Infer the architecture from the parameter keys."""
    if "W3" in p:
        return MLP2_ARCH
    if "W1" in p:
        return MLP_ARCH
    if "conv1.W" in p:
        return cnn_arch(p["conv1.W"].shape[0])
    raise ValueError(f"unknown architecture with layers {list(p)}")


def layer_names(p: Params) -> List[str]:
    return list(p.keys())


def head_names(p: Params) -> Tuple[str, str]:
    """(weight key, bias key) of the output layer; weight is (in_features, n_out)."""
    if "W3" in p:
        return ("W3", "b3")
    return ("W2", "b2") if "W1" in p else ("head.W", "head.b")


def n_outputs(p: Params) -> int:
    return int(p[head_names(p)[1]].shape[0])


def conv_out_len(L: int, s: ConvSpec) -> int:
    return (L + 2 * s.pad - s.k) // s.stride + 1


def describe_arch(p: Params) -> Dict[str, object]:
    """Human-readable architecture description for prompts and the describe_model tool."""
    a = arch_of(p)
    if a.name == "mlp2":
        return {"family": "mlp2", "summary": f"MLP {p['W1'].shape[0]} -> {p['W1'].shape[1]} -> {p['W2'].shape[1]} (ReLU) -> {p['W3'].shape[1]}",
                "forward": "logits = relu(relu(x @ W1 + b1) @ W2 + b2) @ W3 + b3",
                "layers": {k: list(p[k].shape) for k in layer_names(p)}, "n_parameters": n_params(p)}
    if not a.is_cnn:
        n_in, width = p["W1"].shape
        return {"family": "mlp",
                "summary": f"MLP {n_in} inputs -> {width} hidden (ReLU) -> {p['W2'].shape[1]} outputs",
                "forward": "logits = relu(x @ W1 + b1) @ W2 + b2",
                "layers": {k: list(p[k].shape) for k in layer_names(p)},
                "n_parameters": n_params(p)}
    L = CNN_INPUT_LEN
    stages = []
    for s in a.convs:
        Lo = conv_out_len(L, s)
        stages.append(f"{s.name}: Conv1d({s.c_in}->{s.c_out} channels, kernel {s.k}, stride {s.stride}, "
                      f"padding {s.pad}) + ReLU, length {L}->{Lo}")
        L = Lo
    c = a.convs[-1].c_out
    stages.append(f"head: flatten ({c} channels x {L} positions = {c * L} features, index = channel*{L} + position) "
                  f"-> Linear -> {p['head.W'].shape[1]} outputs (logits)")
    return {"family": "cnn1d",
            "summary": f"1-D CNN for {CNN_INPUT_LEN}-point signals: 3 strided conv layers ({c} channels) + linear head, "
                       f"{n_params(p)} parameters",
            "forward": " ; ".join(stages),
            "layers": {k: list(p[k].shape) for k in layer_names(p)},
            "n_parameters": n_params(p)}


def layer_layout_note(p: Params, key: str) -> str:
    """How a layer is shown to the LLM tools (2-D view of conv kernels)."""
    arr = p[key]
    if arr.ndim == 3:
        c_out, c_in, k = arr.shape
        return (f"conv kernel {key} has shape (out_channels={c_out}, in_channels={c_in}, kernel={k}); "
                f"it is shown as a {c_out} x {c_in * k} matrix, row = output channel, column = in_channel*{k} + tap")
    if arr.ndim == 2:
        if key == head_names(p)[0]:
            return f"{key} has shape (in_features={arr.shape[0]}, outputs={arr.shape[1]}); column j = output unit j"
        return f"{key} has shape {tuple(arr.shape)}; column j = hidden unit j"
    return f"{key} is a bias vector of length {arr.shape[0]}"


def view2d(arr: np.ndarray) -> np.ndarray:
    """2-D (or 1-D) view of a layer: conv kernels (c_out, c_in, k) -> (c_out, c_in*k). A view,
    so in-place writes reach the underlying parameter."""
    if arr.ndim == 3:
        return arr.reshape(arr.shape[0], -1)
    return arr


# ----------------------------------------------------------------------------
# init / forward
# ----------------------------------------------------------------------------

def init_params(n_in: int, width: int, n_out: int, model_seed: int, arch: str = "mlp") -> Params:
    """Kaiming-uniform style init (the scheme of torch.nn.Linear / Conv1d) from ``model_seed``.
    For ``arch='cnn1d'`` ``width`` is the channel count and ``n_in`` must be 40."""
    rng = np.random.default_rng([int(model_seed), 42])
    if arch == "mlp":
        b1 = 1.0 / np.sqrt(n_in)
        b2 = 1.0 / np.sqrt(width)
        return {
            "W1": rng.uniform(-b1, b1, (n_in, width)).astype(np.float32),
            "b1": rng.uniform(-b1, b1, (width,)).astype(np.float32),
            "W2": rng.uniform(-b2, b2, (width, n_out)).astype(np.float32),
            "b2": rng.uniform(-b2, b2, (n_out,)).astype(np.float32),
        }
    if arch == "mlp2":
        b1, b2 = 1.0 / np.sqrt(n_in), 1.0 / np.sqrt(width)
        return {"W1": rng.uniform(-b1, b1, (n_in, width)).astype(np.float32), "b1": rng.uniform(-b1, b1, (width,)).astype(np.float32),
                "W2": rng.uniform(-b2, b2, (width, width)).astype(np.float32), "b2": rng.uniform(-b2, b2, (width,)).astype(np.float32),
                "W3": rng.uniform(-b2, b2, (width, n_out)).astype(np.float32), "b3": rng.uniform(-b2, b2, (n_out,)).astype(np.float32)}
    if arch == "cnn1d":
        assert n_in == CNN_INPUT_LEN, f"cnn1d expects {CNN_INPUT_LEN} inputs, got {n_in}"
        a = cnn_arch(width)
        p: Params = {}
        L = CNN_INPUT_LEN
        for s in a.convs:
            bound = 1.0 / np.sqrt(s.c_in * s.k)
            p[f"{s.name}.W"] = rng.uniform(-bound, bound, (s.c_out, s.c_in, s.k)).astype(np.float32)
            p[f"{s.name}.b"] = rng.uniform(-bound, bound, (s.c_out,)).astype(np.float32)
            L = conv_out_len(L, s)
        feat = a.convs[-1].c_out * L
        bound = 1.0 / np.sqrt(feat)
        p["head.W"] = rng.uniform(-bound, bound, (feat, n_out)).astype(np.float32)
        p["head.b"] = rng.uniform(-bound, bound, (n_out,)).astype(np.float32)
        return p
    raise ValueError(f"unknown arch {arch}; choose from {list(ARCHS)}")


def copy_params(p: Params) -> Params:
    return {k: v.copy() for k, v in p.items()}


def _conv1d(x: np.ndarray, W: np.ndarray, b: np.ndarray, s: ConvSpec) -> np.ndarray:
    """x: (N, C_in, L) -> (N, C_out, L_out), cross-correlation like torch.nn.Conv1d."""
    N, C_in, L = x.shape
    if s.pad:
        x = np.pad(x, ((0, 0), (0, 0), (s.pad, s.pad)))
    Lo = conv_out_len(L, s)
    idx = np.arange(Lo)[:, None] * s.stride + np.arange(s.k)[None, :]       # (Lo, k)
    cols = x[:, :, idx]                                                       # (N, C_in, Lo, k)
    out = np.einsum("nilk,oik->nol", cols, W, optimize=True)
    return out + b[None, :, None]


def forward(p: Params, x: np.ndarray, return_hidden: bool = False):
    """Logits for a batch ``x`` (N, n_in). With ``return_hidden`` also the features that feed
    the output layer (hidden activations for the MLP, flattened conv features for the CNN)."""
    a = arch_of(p)
    x = np.asarray(x, dtype=np.float32)
    if a.name == "mlp2":
        h = np.maximum(x @ p["W1"] + p["b1"], 0.0)
        h = np.maximum(h @ p["W2"] + p["b2"], 0.0)
    elif not a.is_cnn:
        h = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    else:
        h = x[:, None, :]
        for s in a.convs:
            h = np.maximum(_conv1d(h, p[f"{s.name}.W"], p[f"{s.name}.b"], s), 0.0)
        h = h.reshape(h.shape[0], -1)
    Wk, bk = head_names(p)
    logits = h @ p[Wk] + p[bk]
    return (logits, h) if return_hidden else logits


def predict(p: Params, x: np.ndarray, active_outputs: Optional[List[int]] = None) -> np.ndarray:
    """Arg-max prediction; ``active_outputs`` restricts the arg-max (task-IL)."""
    logits = forward(p, x)
    if active_outputs is not None:
        mask = np.full(logits.shape[1], -np.inf, dtype=logits.dtype)
        mask[active_outputs] = 0.0
        logits = logits + mask
    return logits.argmax(1)


def accuracy(p: Params, x: np.ndarray, y: np.ndarray, active_outputs: Optional[List[int]] = None) -> float:
    if len(x) == 0:
        return float("nan")
    return float((predict(p, x, active_outputs) == y).mean())


def eval_task(p: Params, task, il_type: str) -> float:
    """Test accuracy on one task under the scenario's evaluation rule."""
    active = task.active_outputs if il_type == "task" else None
    return accuracy(p, task.x_test, task.y_test, active)


def eval_all(p: Params, scenario) -> np.ndarray:
    return np.array([eval_task(p, t, scenario.il_type) for t in scenario.tasks])


def eval_union(p: Params, scenario, upto: Optional[int] = None) -> float:
    """Accuracy on the pooled test sets of tasks 0..upto (the 'all digits' number).
    Only meaningful when the task identity is not needed (domain-/class-IL)."""
    tasks = scenario.tasks if upto is None else scenario.tasks[: upto + 1]
    x = np.concatenate([t.x_test for t in tasks]); y = np.concatenate([t.y_test for t in tasks])
    if scenario.il_type == "task":
        return float(np.mean([eval_task(p, t, "task") for t in tasks]))
    return accuracy(p, x, y)


def flatten(p: Params) -> np.ndarray:
    return np.concatenate([p[k].ravel() for k in layer_names(p)])


def unflatten(vec: np.ndarray, like: Params) -> Params:
    out, i = {}, 0
    for k in layer_names(like):
        n = like[k].size
        out[k] = vec[i:i + n].reshape(like[k].shape).astype(np.float32)
        i += n
    return out


def n_params(p: Params) -> int:
    return int(sum(v.size for v in p.values()))


def param_counts(p: Params) -> Dict[str, int]:
    return {k: int(v.size) for k, v in p.items()}


def shuffle_hidden(p: Params, seed: int) -> Params:
    """Function-preserving permutation of the units feeding the output layer (control).

    MLP: permute the hidden units (columns of W1 / b1, rows of W2).
    CNN: permute the channels of the last conv layer (its output channels and bias) and the
    matching rows of the head (row index = channel * L + position).
    """
    rng = np.random.default_rng([int(seed), 2024])
    if arch_of(p).name == "mlp2":
        perm = rng.permutation(p["W2"].shape[1])
        q = copy_params(p); q["W2"] = p["W2"][:, perm].copy(); q["b2"] = p["b2"][perm].copy(); q["W3"] = p["W3"][perm, :].copy()
        return q
    if not arch_of(p).is_cnn:
        perm = rng.permutation(p["W1"].shape[1])
        return {"W1": p["W1"][:, perm].copy(), "b1": p["b1"][perm].copy(),
                "W2": p["W2"][perm, :].copy(), "b2": p["b2"].copy()}
    a = arch_of(p)
    last = a.convs[-1].name
    C = p[f"{last}.W"].shape[0]
    L = p["head.W"].shape[0] // C
    perm = rng.permutation(C)
    q = copy_params(p)
    q[f"{last}.W"] = p[f"{last}.W"][perm].copy()
    q[f"{last}.b"] = p[f"{last}.b"][perm].copy()
    rows = (perm[:, None] * L + np.arange(L)[None, :]).ravel()
    q["head.W"] = p["head.W"][rows].copy()
    return q


# ----------------------------------------------------------------------------
# torch mirror (used by the gradient baselines and the hypernetwork only)
# ----------------------------------------------------------------------------

def to_torch(p: Params):
    """A torch.nn.Module with the same parameters (names kept: same keys as ``p``)."""
    import torch
    from torch import nn

    a = arch_of(p)

    class TorchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = a
            if a.name == "mlp2":
                self.fc1 = nn.Linear(*p["W1"].shape); self.fc2 = nn.Linear(*p["W2"].shape); self.fc3 = nn.Linear(*p["W3"].shape)
                with torch.no_grad():
                    for fc, W, b in ((self.fc1, "W1", "b1"), (self.fc2, "W2", "b2"), (self.fc3, "W3", "b3")):
                        fc.weight.copy_(torch.from_numpy(p[W].T)); fc.bias.copy_(torch.from_numpy(p[b]))
            elif not a.is_cnn:
                n_in, width = p["W1"].shape
                self.fc1 = nn.Linear(n_in, width)
                self.fc2 = nn.Linear(width, p["W2"].shape[1])
                with torch.no_grad():
                    self.fc1.weight.copy_(torch.from_numpy(p["W1"].T)); self.fc1.bias.copy_(torch.from_numpy(p["b1"]))
                    self.fc2.weight.copy_(torch.from_numpy(p["W2"].T)); self.fc2.bias.copy_(torch.from_numpy(p["b2"]))
            else:
                self.convs = nn.ModuleList()
                for s in a.convs:
                    conv = nn.Conv1d(s.c_in, s.c_out, s.k, stride=s.stride, padding=s.pad)
                    with torch.no_grad():
                        conv.weight.copy_(torch.from_numpy(p[f"{s.name}.W"]))
                        conv.bias.copy_(torch.from_numpy(p[f"{s.name}.b"]))
                    self.convs.append(conv)
                self.head = nn.Linear(p["head.W"].shape[0], p["head.W"].shape[1])
                with torch.no_grad():
                    self.head.weight.copy_(torch.from_numpy(p["head.W"].T)); self.head.bias.copy_(torch.from_numpy(p["head.b"]))

        def forward(self, x):
            if self.arch.name == "mlp2":
                return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))
            if not self.arch.is_cnn:
                return self.fc2(torch.relu(self.fc1(x)))
            h = x.unsqueeze(1)
            for conv in self.convs:
                h = torch.relu(conv(h))
            return self.head(h.flatten(1))

        def to_params(self) -> Params:
            if self.arch.name == "mlp2":
                return {"W1": self.fc1.weight.detach().numpy().T.copy(), "b1": self.fc1.bias.detach().numpy().copy(),
                        "W2": self.fc2.weight.detach().numpy().T.copy(), "b2": self.fc2.bias.detach().numpy().copy(),
                        "W3": self.fc3.weight.detach().numpy().T.copy(), "b3": self.fc3.bias.detach().numpy().copy()}
            if not self.arch.is_cnn:
                return {"W1": self.fc1.weight.detach().numpy().T.copy(), "b1": self.fc1.bias.detach().numpy().copy(),
                        "W2": self.fc2.weight.detach().numpy().T.copy(), "b2": self.fc2.bias.detach().numpy().copy()}
            out: Params = {}
            for s, conv in zip(self.arch.convs, self.convs):
                out[f"{s.name}.W"] = conv.weight.detach().numpy().copy()
                out[f"{s.name}.b"] = conv.bias.detach().numpy().copy()
            out["head.W"] = self.head.weight.detach().numpy().T.copy()
            out["head.b"] = self.head.bias.detach().numpy().copy()
            return out

    return TorchNet()


def from_torch(m) -> Params:
    return m.to_params()
