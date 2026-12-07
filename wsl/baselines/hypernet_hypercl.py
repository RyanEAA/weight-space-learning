"""HNET+ENT built from the AUTHORS' code (von Oswald, Henning, Grewe & Sacramento, ICLR 2020).

This is the counterpart of ``wsl/baselines/hypernet.py`` (our compact re-implementation): the
same experiment, the same return layout, but every HNET+ENT component is the vendored
``third_party/hypercl`` code (commit e325678, ported to torch 2.15; see
``third_party/hypercl/CHANGES.md``, heading "Adaptation to MNIST-1D"):

  * chunked task-conditioned hypernetwork  ``mnist/chunked_hyper_model.py:ChunkedHyperNetworkHandler``
    (wrapping ``toy_example/hyper_model.py:HyperNetwork``), built with the sizes their
    Split-MNIST classifier hypernetwork uses (``mnist/train_args_default.py:_set_default_split``:
    hnet arch 10,10 / ReLU, task-embedding 96, chunk-embedding 96, chunk size 42000, beta 0.01,
    Adam lr 1e-3 for theta and for the task embedding) and initialised as
    ``mnist/train_utils.py:_generate_classifier`` does (Xavier-uniform weights, zero biases,
    N(0, 1) task and chunk embeddings);
  * the output regulariser ``utils/hnet_regularizer.py:calc_fix_target_reg`` with stored targets
    (``get_current_targets``) and the Adam look-ahead ``utils/optim_step.py:calc_delta_theta``,
    exactly as ``mnist/train_splitMNIST.py:train_class_one_t`` calls them;
  * the task loss ``mnets/classifier_interface.py:Classifier.softmax_and_cross_entropy`` on the
    current task's output head (cl_scenario 3 with ``infer_output_head``);
  * entropy-based task inference as in ``mnist/train_splitMNIST.py:test`` (cl_scenario 3,
    ``infer_with_entropy``): softmax entropy of every task's own head, arg-min over the task
    embeddings trained so far, prediction = arg-max inside the inferred head.

What is ours: the main network. hypercl only ships MLPs / ResNets, so ``Cnn1dMainNet`` below
implements their ``mnets/mnet_interface.py:MainNetInterface`` for the ``wsl.model`` 1-D CNN
(conv1 1->16 k5 s2 p2, conv2 16->16 k5 s2 p2, conv3 16->16 k3 s2 p1, ReLU after each conv,
linear head 80->10) and consumes the hypernetwork's list of weight tensors functionally
(``F.conv1d`` / ``F.linear``), the way their ``mnets/mlp.py:MLP.forward`` does. The weight
tensors are declared in torch layout (conv (out,in,k); head (out,in)); ``to_params`` converts the
head to the (in,out) layout of ``wsl.model``.

Setting (``configs/mnist1d_cnn_hnet_hypercl.yaml``): MNIST-1D, class-incremental, two tasks
(digits 0-4, then 5-9), each task owns five output units; train task t with the cross-entropy
restricted to its units, test with entropy-based inference over the trained embeddings.
"""
from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import Scenario
from ..model import Params, arch_of, n_params

# --- the authors' code, imported from the vendored tree (not installed) ------------------------
HYPERCL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "third_party", "hypercl")
if HYPERCL_DIR not in sys.path:
    sys.path.insert(0, HYPERCL_DIR)

from mnets.mnet_interface import MainNetInterface                      # noqa: E402
from mnets.classifier_interface import Classifier                       # noqa: E402
from mnist.chunked_hyper_model import ChunkedHyperNetworkHandler        # noqa: E402
from utils import hnet_regularizer as hreg                              # noqa: E402
from utils import optim_step as opstep                                  # noqa: E402

torch.set_num_threads(1)

# hypercl's calc_delta_theta uses the legacy ``Tensor.add_(scalar, tensor)`` overloads, which
# torch 2.x still executes (same arithmetic) but flags with a UserWarning on every call.
warnings.filterwarnings("ignore", message=".*deprecated.*", category=UserWarning, module="utils.optim_step")


@dataclass
class HypercLConfig:
    """Defaults = the authors' Split-MNIST classifier-hypernet values (train_args_default.py),
    except ``epochs`` / ``batch_size`` (our MNIST-1D protocol) and ``grad_clip`` (off = theirs)."""
    epochs: int = 60                  # per task (hypercl counts iterations; see CHANGES.md)
    lr: float = 1e-3                  # class_lr and class_lr_emb (both 1e-3 in hypercl)
    beta: float = 0.01                # class_beta
    batch_size: int = 64
    chunk_size: int = 42000           # class_hyper_chunks; clamped to the main-net size (-> 1 chunk)
    temb_size: int = 96               # class_temb_size
    cemb_size: int = 96               # class_emb_size
    hnet_arch: List[int] = field(default_factory=lambda: [10, 10])   # class_hnet_arch '10,10'
    lookahead: bool = True            # not config.no_lookahead
    grad_clip: float = 0.0            # hypercl has none; > 0 clips the global grad norm (ours)
    soft_temp: float = 1.0            # --soft_temp (softmax temperature of the entropy)


def _dense_w(k: str) -> bool:
    """Dense weight matrices are (in, out) in wsl.model and (out, in) in torch."""
    return k == "head.W" or (k.startswith("W") and k[1:].isdigit())


class Cnn1dMainNet(nn.Module, MainNetInterface):
    """The ``wsl.model`` 1-D CNN as a hypercl main network without internal weights: all eight
    tensors (conv1.W, conv1.b, conv2.W, conv2.b, conv3.W, conv3.b, head.W, head.b) are passed to
    ``forward`` as a list, in torch layout (head weight is (n_out, in_features))."""

    def __init__(self, like: Params):
        nn.Module.__init__(self)
        MainNetInterface.__init__(self)
        self.like = like
        self.convs = arch_of(like).convs
        self.keys = list(like)
        shapes = []
        for k in self.keys:
            s = list(like[k].shape)
            if _dense_w(k):
                s = [s[1], s[0]]                      # (in, out) -> torch (out, in)
            shapes.append(s)
        self._param_shapes = shapes
        self._hyper_shapes_learned = shapes
        self._weights = None
        self._has_bias = True
        self._has_fc_out = True
        self._mask_fc_out = True
        self._has_linear_out = True
        self._layer_weight_tensors = nn.ParameterList()
        self._layer_bias_vectors = nn.ParameterList()
        self._is_properly_setup()

    def distillation_targets(self):
        return None

    def forward(self, x, weights=None, distilled_params=None, condition=None):
        assert weights is not None and len(weights) == len(self.param_shapes)
        if not self.convs:                            # MLP (extension cells): dense layers, ReLU between
            h = x
            for i in range(0, len(weights) - 2, 2):
                h = torch.relu(F.linear(h, weights[i], weights[i + 1]))
            return F.linear(h, weights[-2], weights[-1])
        if self.like["conv1.W"].ndim == 3:
            h, conv = x.unsqueeze(1), F.conv1d        # (N, 1, 40)
        else:                                         # 2-D CNN (extension cells): square images
            side = int(round(x.shape[1] ** 0.5))
            h, conv = x.view(x.shape[0], 1, side, side), F.conv2d
        for i, s in enumerate(self.convs):
            h = torch.relu(conv(h, weights[2 * i], weights[2 * i + 1], stride=s.stride, padding=s.pad))
        h = h.flatten(1)                              # index = channel * L + position (as wsl.model)
        return F.linear(h, weights[-2], weights[-1])

    def to_params(self, weights: List[torch.Tensor]) -> Params:
        out: Params = {}
        for k, w in zip(self.keys, weights):
            a = w.detach().cpu().numpy().astype(np.float32)
            out[k] = a.T.copy() if _dense_w(k) else a.copy()
        return out


def build_hypernet(mnet: Cnn1dMainNet, n_tasks: int, cfg: HypercLConfig) -> ChunkedHyperNetworkHandler:
    """``sim_utils.get_hnet_model`` (chunked FC branch) + the init of ``train_utils._generate_classifier``."""
    n_target = MainNetInterface.shapes_to_num_weights(mnet.param_shapes)
    chunk = int(min(cfg.chunk_size, n_target))
    hnet = ChunkedHyperNetworkHandler(mnet.param_shapes, n_tasks, chunk_dim=chunk, layers=list(cfg.hnet_arch),
                                      activation_fn=nn.ReLU(), te_dim=cfg.temb_size, ce_dim=cfg.cemb_size,
                                      dropout_rate=-1, noise_dim=-1, temb_std=-1)
    for W in hnet.parameters():                       # train_utils.py: xavier weights, zero biases
        if W.ndimension() == 1:
            nn.init.constant_(W, 0)
        else:
            nn.init.xavier_uniform_(W)
    for temb in hnet.get_task_embs():                 # std_normal_temb = 1
        nn.init.normal_(temb, mean=0., std=1.)
    for emb in hnet.chunk_embeddings:                 # std_normal_emb = 1
        nn.init.normal_(emb, mean=0., std=1.)
    hnet.chunk_dim_effective = chunk
    return hnet


class HypercLModel:
    """Main net + authors' hypernetwork + their entropy-based task inference."""

    def __init__(self, scenario: Scenario, like: Params, cfg: HypercLConfig):
        self.sc = scenario
        self.cfg = cfg
        self.mnet = Cnn1dMainNet(like)
        self.hnet = build_hypernet(self.mnet, scenario.n_tasks, cfg)
        self.n_trained = 0
        self.nan_entropies = 0                        # diagnostic (CHANGES.md: NaN entropy on p == 0)
        self.stable_entropy = False

    def _units(self, t: int) -> List[int]:
        return list(self.sc.tasks[t].active_outputs)

    @torch.no_grad()
    def predict(self, x: np.ndarray, true_task: Optional[int] = None):
        """Labels as the scenario defines them, plus the inferred task per example.
        Mirrors ``train_splitMNIST.test`` (batched instead of one example at a time; the
        per-example entropies and arg-mins are the same numbers)."""
        self.hnet.eval(); self.mnet.eval()
        xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
        il = self.sc.il_type
        if il == "task":                              # cl_scenario 1: task id given
            lg = self.mnet.forward(xt, self.hnet.forward(true_task))
            units = self._units(true_task)
            return np.array(units)[lg[:, units].argmax(1).numpy()], np.full(len(xt), true_task)
        tasks = list(range(max(self.n_trained, 1)))
        ents, preds = [], []
        for e in tasks:
            lg = self.mnet.forward(xt, self.hnet.forward(e))
            units = list(range(self.sc.n_outputs)) if il == "domain" else self._units(e)   # CL2: [0, od]; CL3: head e
            sub = lg[:, units]
            Y = F.softmax(sub / self.cfg.soft_temp, -1)
            if self.stable_entropy:                   # diagnostic only: NaN-free entropy (not the authors' formula)
                ents.append(-1 * torch.sum(Y * F.log_softmax(sub / self.cfg.soft_temp, -1), dim=1))
            else:
                ents.append(-1 * torch.sum(Y * torch.log(Y), dim=1))   # same formula as test(), per example
            preds.append(np.array(units)[sub.argmax(1).numpy()])
        ents = torch.stack(ents, 1)                   # (N, T)
        self.nan_entropies += int(torch.isnan(ents).sum())
        inf = ents.argmin(1).numpy()                  # torch.argmin as in test(); NaN propagates alike
        preds = np.stack(preds, 1)
        return preds[np.arange(len(inf)), inf], inf

    def accuracy(self, task_idx: int) -> float:
        tk = self.sc.tasks[task_idx]
        pred, _ = self.predict(tk.x_test, true_task=task_idx)
        return float((pred == tk.y_test).mean())

    def eval_all(self) -> np.ndarray:
        return np.array([self.accuracy(j) for j in range(self.sc.n_tasks)])

    def eval_union(self, upto: int, with_task_acc: bool = False):
        tasks = self.sc.tasks[: upto + 1]
        if self.sc.il_type == "task":
            acc = float(np.mean([self.accuracy(j) for j in range(upto + 1)]))
            return (acc, 1.0) if with_task_acc else acc
        x = np.concatenate([t.x_test for t in tasks]); y = np.concatenate([t.y_test for t in tasks])
        true_t = np.concatenate([np.full(len(t.x_test), j) for j, t in enumerate(tasks)])
        pred, inf = self.predict(x)
        acc = float((pred == y).mean())
        return (acc, float((inf == true_t).mean())) if with_task_acc else acc

    def main_params(self, t: int) -> Params:
        with torch.no_grad():
            self.hnet.eval()
            return self.mnet.to_params(self.hnet.forward(t))

    def memory_floats(self) -> int:
        return int(sum(p.numel() for p in self.hnet.parameters()))


def train_sequence(scenario: Scenario, params0: Params, cfg: HypercLConfig, model_seed: int,
                   epoch_callback: Optional[Callable] = None, verbose: bool = False) -> Dict:
    """Train the authors' HNET+ENT through the task sequence (``train_class_one_t`` per task).
    Same return layout as ``wsl.baselines.hypernet.train_sequence``."""
    torch.manual_seed(int(model_seed))
    np.random.seed(int(model_seed))                   # hypercl's regulariser batch sampling uses np.random
    rng = np.random.default_rng([int(model_seed), 7])
    model = HypercLModel(scenario, params0, cfg)
    hnet, mnet = model.hnet, model.mnet
    T = scenario.n_tasks
    od = len(scenario.tasks[0].active_outputs)
    R = np.zeros((T, T))
    params_after = []
    examples_seen = 0
    forward_examples = 0
    n_target = n_params(params0)
    print(f"[hnet_hypercl] main net {n_target} weights in {len(mnet.param_shapes)} tensors; chunk size "
          f"{hnet.chunk_dim_effective} (requested {cfg.chunk_size}) -> {hnet._num_chunks} chunk(s); "
          f"hnet params {model.memory_floats()}; temb {cfg.temb_size}, cemb {cfg.cemb_size}, arch {cfg.hnet_arch}")

    for t, task in enumerate(scenario.tasks):
        X = torch.from_numpy(task.x_train); Y = torch.from_numpy(task.y_train)
        units = model._units(t)
        if scenario.il_type == "domain":
            task_out = list(range(scenario.n_outputs))            # CL2: the single shared head
        else:
            task_out = units                                      # CL1 / CL3 (infer_output_head): head t
        remap = torch.full((scenario.n_outputs,), -1, dtype=torch.long)
        remap[task_out] = torch.arange(len(task_out))

        # --- train_class_one_t (training_with_hnet) ---
        mnet.train(); hnet.train()
        params_to_regularize = list(hnet.theta)
        optimizer = torch.optim.Adam(params_to_regularize, lr=cfg.lr, betas=(0.9, 0.999))
        c_emb_optimizer = torch.optim.Adam([hnet.get_task_emb(t)], lr=cfg.lr, betas=(0.9, 0.999))
        targets_C = hreg.get_current_targets(t, hnet) if t > 0 else None
        calc_reg = t > 0 and cfg.beta > 0
        n = len(X)
        for epoch in range(cfg.epochs):
            hnet.train(); mnet.train()
            order = torch.from_numpy(rng.permutation(n))
            for s in range(0, n, cfg.batch_size):
                bi = order[s:s + cfg.batch_size]
                X_real, yb = X[bi], Y[bi]
                T_real = F.one_hot(remap[yb], len(task_out)).float()
                optimizer.zero_grad(); c_emb_optimizer.zero_grad()
                weights_c = hnet.forward(t)
                Y_hat_logits = mnet.forward(X_real, weights_c)[:, task_out]
                loss_task = Classifier.softmax_and_cross_entropy(Y_hat_logits, T_real)
                loss_task.backward(retain_graph=calc_reg, create_graph=False)
                if calc_reg:
                    dTheta = opstep.calc_delta_theta(optimizer, False, lr=cfg.lr, detach_dt=True) \
                        if cfg.lookahead else None
                    loss_reg = cfg.beta * hreg.calc_fix_target_reg(hnet, t, targets=targets_C, mnet=mnet,
                                                                   dTheta=dTheta, dTembs=None, prev_theta=None,
                                                                   prev_task_embs=None, batch_size=None)
                    loss_reg.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params_to_regularize + [hnet.get_task_emb(t)], cfg.grad_clip)
                optimizer.step()
                c_emb_optimizer.step()
                examples_seen += int(len(bi)); forward_examples += 3 * int(len(bi))
            model.n_trained = t + 1
            if epoch_callback is not None:
                accs = model.eval_all()
                epoch_callback(t, epoch, model.main_params(t), examples_seen, forward_examples,
                               accs=accs, acc_all=model.eval_union(t))
            if verbose:
                print(f"  task {t} epoch {epoch}: loss {loss_task.item():.3f} acc {np.round(model.eval_all()[: t + 1], 3)}")
        model.n_trained = t + 1
        params_after.append(model.main_params(t))
        R[t] = model.eval_all()
    model.nan_entropies = 0                           # report the count for the final pooled evaluation only
    acc_all, task_acc = model.eval_union(T - 1, with_task_acc=True)
    nan_count = int(model.nan_entropies)
    model.stable_entropy = True                       # diagnostic: same model, NaN-free entropy
    acc_all_stable, task_acc_stable = model.eval_union(T - 1, with_task_acc=True)
    model.stable_entropy = False
    return {"R": R, "params_after": params_after, "examples_seen": examples_seen,
            "forward_examples": forward_examples, "memory_floats": model.memory_floats(),
            "extra": {"acc_all": acc_all, "hnet_params": model.memory_floats(),
                      "inference_passes_per_example": T if scenario.il_type != "task" else 1,
                      "task_infer_acc": task_acc, "chunk_size_effective": int(hnet.chunk_dim_effective),
                      "n_chunks": int(hnet._num_chunks), "nan_entropies": nan_count,
                      "acc_all_stable_ent": acc_all_stable, "task_infer_acc_stable_ent": task_acc_stable},
            "model": model}
