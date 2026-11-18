"""The weight-editing tool API offered to the LLM in the agentic conditions.

The harness executes every tool; the model only sends JSON arguments. No tool can
compute a gradient, run an optimiser, fit to data, or run arbitrary code, and the
test set is never reachable: forward passes run on the probe set only and are
capped by a budget.

Tools (see TOOL_SPECS for the exact schemas):
  describe_model   architecture, layers, task history, probe set listing, budgets
  get_weights      a rectangular slice of one layer, rounded (capped size per call)
  weight_stats     row/column norms, mean/std, sparsity, top-k entries of one layer
  set_weights      overwrite a slice of the working model
  add_low_rank     W += scale * outer(u, v)   (b += scale * u for bias vectors)
  blend_weights    working[slice] = (1-alpha)*working[slice] + alpha*source[slice]
                   (convenience for merging; pure read/write, added to the spec'd API)
  forward_pass     run the model on probe ids; counts 1 against the budget K
  checkpoint       snapshot the working model; revert(checkpoint_id) restores it
  run_python       (optional, ``sandbox_enabled``) numpy code over the weight arrays only, in an
                   OS-level sandbox (wsl.llm.sandbox); edits to ``working`` are applied after validation
  submit           end the episode
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..data import ProbeSet, Scenario
from ..model import Params, copy_params, describe_arch, forward, layer_layout_note, layer_names, view2d

MAX_NUMBERS_PER_CALL = 2500
TOP_K = 10


def _r(arr, decimals: int):
    """Round to plain Python floats (float32 -> float64 first, so 0.155 does not
    serialise as 0.1550000011920929 and waste tokens)."""
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


class ToolError(Exception):
    pass


class EditSession:
    """Mutable state of one editing episode (one task boundary)."""

    def __init__(self, scenario: Scenario, t: int, working: Params, references: Dict[str, Params],
                 probe: ProbeSet, forward_budget: int, max_tool_calls: int,
                 output_unit_names: Dict[int, str], notes: str = "", sandbox_enabled: bool = False):
        self.scenario = scenario
        self.t = t
        self.models: Dict[str, Params] = {"working": copy_params(working)}
        self.models.update({k: copy_params(v) for k, v in references.items()})
        self.initial = copy_params(working)
        self.probe = probe
        self.forward_budget = int(forward_budget)
        self.forward_used = 0
        self.max_tool_calls = int(max_tool_calls)
        self.tool_calls = 0
        self.checkpoints: List[Params] = [copy_params(working)]
        self.done = False
        self.submit_reason: Optional[str] = None
        self.log: List[Dict[str, Any]] = []
        self.output_unit_names = output_unit_names
        self.notes = notes
        self.layers = layer_names(working)
        self.forward_examples = 0          # raw number of probe examples pushed through the network
        self.sandbox_enabled = bool(sandbox_enabled)
        self.sandbox_strict = False        # weights-only variant: no hidden/logits from forward_pass, no checkpoints in the sandbox
        self.frozen_layers: List[str] = []  # partial-freezing regimes: edits to these layers are refused
        self.sandbox_runs: List[Dict[str, Any]] = []   # every run_python call: code, output, outcome

    # ---- helpers -------------------------------------------------------------
    @property
    def working(self) -> Params:
        return self.models["working"]

    def _model(self, name: str) -> Params:
        if name not in self.models:
            raise ToolError(f"unknown model '{name}'; available: {sorted(self.models)}")
        return self.models[name]

    def _layer(self, p: Params, layer: str) -> np.ndarray:
        """The 2-D (or 1-D) view of a layer; writes through to the parameter."""
        if layer not in self.layers:
            raise ToolError(f"unknown layer '{layer}'; layers are {self.layers}")
        return view2d(p[layer])

    @staticmethod
    def _slice(n: int, start: Optional[int], end: Optional[int], what: str) -> slice:
        s = 0 if start is None else int(start)
        e = n if end is None else int(end)
        if not (0 <= s < e <= n):
            raise ToolError(f"invalid {what} slice [{s}, {e}) for size {n}")
        return slice(s, e)

    def _probe_subset(self, probe_ids: Optional[List[int]]) -> np.ndarray:
        if probe_ids is None or len(probe_ids) == 0:
            return np.arange(len(self.probe))
        ids = np.asarray(probe_ids, dtype=int)
        if ids.min() < 0 or ids.max() >= len(self.probe):
            raise ToolError(f"probe ids must be in [0, {len(self.probe) - 1}]")
        return np.unique(ids)

    # ---- tools ---------------------------------------------------------------
    def describe_model(self) -> Dict[str, Any]:
        sc = self.scenario
        p = self.working
        tasks = []
        for tk in sc.tasks[: self.t + 1]:
            tasks.append({
                "task_id": tk.id, "name": tk.name,
                "status": "NEW (being added now)" if tk.id == self.t else "old (already learned)",
                "output_units": tk.active_outputs,
                "n_train_examples_used_for_training": int(len(tk.x_train)),
            })
        probe = [{"id": int(i), "label_output_unit": int(y), "task_id": int(tid), "is_new_task": bool(nw)}
                 for i, y, tid, nw in zip(self.probe.ids, self.probe.y, self.probe.task_ids, self.probe.is_new)]
        d = describe_arch(p)
        return {
            "architecture": d["summary"],
            "forward": d["forward"] + " ; prediction = argmax(logits)" +
                       (" restricted to the task's output units (task identity is given)" if sc.il_type == "task" else " over ALL output units"),
            "layers": {k: {"shape": list(p[k].shape), "shown_as": list(view2d(p[k]).shape),
                           "n_parameters": int(p[k].size), "layout": layer_layout_note(p, k)} for k in self.layers},
            "n_parameters": d["n_parameters"],
            "output_units": {int(k): v for k, v in self.output_unit_names.items()},
            "scenario": sc.description(),
            "task_history": tasks,
            "models": {name: ("the model you are editing" if name == "working" else
                              "reference, read-only: " + {"old": "parameters BEFORE the new task (good on old tasks)",
                                                          "new": "parameters AFTER naive fine-tuning on the new task (good on it, forgot old tasks)"}[name])
                       for name in self.models},
            "probe_set": {"n": len(self.probe), "items": probe,
                          "note": "labelled examples from the training split; forward_pass runs on these"},
            "budgets": {"forward_passes_remaining": max(self.forward_budget - self.forward_used, 0),
                        "tool_calls_remaining": max(self.max_tool_calls - self.tool_calls, 0)},
            "checkpoints": list(range(len(self.checkpoints))),
            "frozen_layers": list(getattr(self, "frozen_layers", [])),
            "notes": self.notes,
        }

    def get_weights(self, model: str, layer: str, row_start=None, row_end=None,
                    col_start=None, col_end=None, decimals: int = 3) -> Dict[str, Any]:
        arr = self._layer(self._model(model), layer)
        decimals = int(max(0, min(6, decimals)))
        if arr.ndim == 1:
            rs = self._slice(arr.shape[0], row_start, row_end, "row")
            vals = arr[rs]
            if vals.size > MAX_NUMBERS_PER_CALL:
                raise ToolError(f"slice has {vals.size} numbers; max {MAX_NUMBERS_PER_CALL} per call")
            return {"model": model, "layer": layer, "rows": [rs.start, rs.stop],
                    "values": _r(vals, decimals)}
        rs = self._slice(arr.shape[0], row_start, row_end, "row")
        cs = self._slice(arr.shape[1], col_start, col_end, "col")
        vals = arr[rs, cs]
        if vals.size > MAX_NUMBERS_PER_CALL:
            raise ToolError(f"slice has {vals.size} numbers; max {MAX_NUMBERS_PER_CALL} per call "
                            f"(request fewer rows/columns)")
        return {"model": model, "layer": layer, "rows": [rs.start, rs.stop], "cols": [cs.start, cs.stop],
                "values": _r(vals, decimals)}

    def weight_stats(self, model: str, layer: str) -> Dict[str, Any]:
        arr = self._layer(self._model(model), layer)
        flat = arr.ravel()
        top = np.argsort(-np.abs(flat))[:TOP_K]
        out = {"model": model, "layer": layer, "shape": list(arr.shape),
               "mean": float(flat.mean()), "std": float(flat.std()),
               "min": float(flat.min()), "max": float(flat.max()),
               "frac_abs_below_1e-3": float((np.abs(flat) < 1e-3).mean()),
               "frac_abs_below_1e-2": float((np.abs(flat) < 1e-2).mean())}
        if arr.ndim == 2:
            out["row_norms"] = _r(np.linalg.norm(arr, axis=1), 3)
            out["col_norms"] = _r(np.linalg.norm(arr, axis=0), 3)
            out["col_means"] = _r(arr.mean(0), 3)
            out["top_entries"] = [{"row": int(i // arr.shape[1]), "col": int(i % arr.shape[1]),
                                   "value": round(float(flat[i]), 4)} for i in top]
        else:
            out["values_sorted_desc_idx"] = np.argsort(-arr).tolist()[:TOP_K]
            out["top_entries"] = [{"index": int(i), "value": round(float(flat[i]), 4)} for i in top]
        for k in ("mean", "std", "min", "max", "frac_abs_below_1e-3", "frac_abs_below_1e-2"):
            out[k] = round(out[k], 5)
        return out

    def _check_editable(self, layer: str):
        if layer in getattr(self, "frozen_layers", []):
            raise ToolError(f"layer '{layer}' is frozen in this condition (it did not change during the fine-tuning); it cannot be edited")

    def set_weights(self, layer: str, values, row_start=None, row_end=None,
                    col_start=None, col_end=None) -> Dict[str, Any]:
        self._check_editable(layer)
        arr = self._layer(self.working, layer)
        vals = np.asarray(values, dtype=np.float32)
        if not np.all(np.isfinite(vals)):
            raise ToolError("values must be finite numbers")
        if arr.ndim == 1:
            rs = self._slice(arr.shape[0], row_start, row_end, "row")
            if vals.shape != (rs.stop - rs.start,):
                raise ToolError(f"values must have shape ({rs.stop - rs.start},), got {vals.shape}")
            arr[rs] = vals
            return {"ok": True, "layer": layer, "rows": [rs.start, rs.stop], "n_set": int(vals.size)}
        rs = self._slice(arr.shape[0], row_start, row_end, "row")
        cs = self._slice(arr.shape[1], col_start, col_end, "col")
        want = (rs.stop - rs.start, cs.stop - cs.start)
        if vals.shape != want:
            raise ToolError(f"values must be a nested list of shape {want}, got {vals.shape}")
        arr[rs, cs] = vals
        return {"ok": True, "layer": layer, "rows": [rs.start, rs.stop], "cols": [cs.start, cs.stop],
                "n_set": int(vals.size)}

    def add_low_rank(self, layer: str, u, v=None, scale: float = 1.0) -> Dict[str, Any]:
        self._check_editable(layer)
        arr = self._layer(self.working, layer)
        u = np.asarray(u, dtype=np.float32)
        if arr.ndim == 1:
            if u.shape != arr.shape:
                raise ToolError(f"u must have shape {arr.shape} for bias layer {layer}")
            arr += float(scale) * u
            return {"ok": True, "layer": layer, "applied": "b += scale * u"}
        if v is None:
            raise ToolError("v is required for a matrix layer")
        v = np.asarray(v, dtype=np.float32)
        if u.shape != (arr.shape[0],) or v.shape != (arr.shape[1],):
            raise ToolError(f"u must have length {arr.shape[0]} and v length {arr.shape[1]}")
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            raise ToolError("u and v must be finite")
        arr += float(scale) * np.outer(u, v)
        return {"ok": True, "layer": layer, "applied": "W += scale * outer(u, v)"}

    def blend_weights(self, source: str, layer: str, alpha: float, row_start=None, row_end=None,
                      col_start=None, col_end=None) -> Dict[str, Any]:
        if source == "working":
            raise ToolError("source must be a reference model (e.g. 'old' or 'new')")
        self._check_editable(layer)
        src = self._layer(self._model(source), layer)
        arr = self._layer(self.working, layer)
        a = float(alpha)
        if arr.ndim == 1:
            rs = self._slice(arr.shape[0], row_start, row_end, "row")
            arr[rs] = (1 - a) * arr[rs] + a * src[rs]
            return {"ok": True, "layer": layer, "rows": [rs.start, rs.stop], "alpha": a}
        rs = self._slice(arr.shape[0], row_start, row_end, "row")
        cs = self._slice(arr.shape[1], col_start, col_end, "col")
        arr[rs, cs] = (1 - a) * arr[rs, cs] + a * src[rs, cs]
        return {"ok": True, "layer": layer, "rows": [rs.start, rs.stop], "cols": [cs.start, cs.stop], "alpha": a}

    def forward_pass(self, model: str = "working", probe_ids: Optional[List[int]] = None,
                     return_: str = "predictions") -> Dict[str, Any]:
        if self.forward_used >= self.forward_budget:
            raise ToolError(f"forward-pass budget exhausted ({self.forward_budget} used)")
        if getattr(self, "sandbox_strict", False) and return_ in ("logits", "hidden"):
            raise ToolError("in this condition forward_pass returns predictions and accuracy only")
        p = self._model(model)
        idx = self._probe_subset(probe_ids)
        self.forward_used += 1
        self.forward_examples += int(len(idx))
        x, y, tid = self.probe.x[idx], self.probe.y[idx], self.probe.task_ids[idx]
        logits, hidden = forward(p, x, return_hidden=True)
        if self.scenario.il_type == "task":
            masked = np.full_like(logits, -np.inf)
            for t in np.unique(tid):
                act = self.scenario.tasks[int(t)].active_outputs
                m = tid == t
                masked[np.ix_(m, act)] = logits[np.ix_(m, act)]
            pred = masked.argmax(1)
        else:
            pred = logits.argmax(1)
        correct = pred == y
        items = []
        for i in range(len(idx)):
            it = {"id": int(self.probe.ids[idx[i]]), "label": int(y[i]), "task_id": int(tid[i]),
                  "pred": int(pred[i]), "correct": bool(correct[i])}
            if return_ == "logits":
                it["logits"] = _r(logits[i], 2)
            elif return_ == "hidden":
                it["hidden"] = _r(hidden[i], 2)
            items.append(it)
        per_task = {int(t): round(float(correct[tid == t].mean()), 3) for t in np.unique(tid)}
        return {"model": model, "n": int(len(idx)), "accuracy": round(float(correct.mean()), 3),
                "accuracy_per_task": per_task,
                "task_balanced_accuracy": round(float(np.mean(list(per_task.values()))), 3),
                "note": "the final evaluation weights every task equally (task-balanced accuracy)",
                "items": items,
                "forward_passes_remaining": self.forward_budget - self.forward_used}

    def checkpoint(self) -> Dict[str, Any]:
        self.checkpoints.append(copy_params(self.working))
        return {"checkpoint_id": len(self.checkpoints) - 1}

    def revert(self, checkpoint_id: int) -> Dict[str, Any]:
        cid = int(checkpoint_id)
        if not (0 <= cid < len(self.checkpoints)):
            raise ToolError(f"unknown checkpoint {cid}; available: {list(range(len(self.checkpoints)))}")
        self.models["working"] = copy_params(self.checkpoints[cid])
        return {"ok": True, "reverted_to": cid}

    def run_python(self, code: str) -> Dict[str, Any]:
        if not self.sandbox_enabled:
            raise ToolError("run_python is not available in this condition")
        from .sandbox import apply_working, run_sandboxed
        refs = {k: v for k, v in self.models.items() if k != "working"}
        res = run_sandboxed(str(code), self.working, refs, [] if getattr(self, "sandbox_strict", False) else self.checkpoints)
        changed: List[str] = []
        error = res["error"]
        if not error and res["working_out"] is not None:
            try:
                for k in getattr(self, "frozen_layers", []):
                    if k in res["working_out"] and not np.array_equal(np.asarray(res["working_out"][k], dtype=np.float32), self.working[k]):
                        raise ValueError(f"layer '{k}' is frozen in this condition and cannot be edited")
                changed = apply_working(self.working, res["working_out"])
            except ValueError as e:
                error = f"edit rejected: {e}"
        rec = {"code": str(code), "ok": bool(res["ok"]) and not error, "output": res["output"],
               "error": error, "changed_layers": changed, "os_sandbox": res["os_sandbox"]}
        self.sandbox_runs.append(rec)
        if error:
            raise ToolError(error + (("\noutput:\n" + res["output"]) if res["output"] else ""))
        return {"ok": bool(res["ok"]), "output": res["output"], "working_layers_changed": changed,
                "note": "" if res["ok"] else "the code raised an exception (see output); 'working' was not changed"
                if not changed else ""}

    def submit(self, reason: str = "") -> Dict[str, Any]:
        self.done = True
        self.submit_reason = reason
        return {"ok": True, "message": "episode ended; the working model will be evaluated"}

    # ---- dispatch ------------------------------------------------------------
    def dispatch(self, name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
        """Execute a tool call. Returns (json_text, is_error). Counts every call."""
        self.tool_calls += 1
        args = dict(args or {})
        try:
            if self.tool_calls > self.max_tool_calls and name != "submit":
                raise ToolError("tool-call budget exhausted; call submit")
            if name == "forward_pass" and "return" in args:
                args["return_"] = args.pop("return")
            fn = getattr(self, name, None)
            if fn is None or name.startswith("_") or name == "dispatch":
                raise ToolError(f"unknown tool '{name}'")
            out = fn(**args)
            text, err = json.dumps(out, separators=(",", ":")), False
        except ToolError as e:
            text, err = json.dumps({"error": str(e)}), True
        except TypeError as e:
            text, err = json.dumps({"error": f"bad arguments: {e}"}), True
        except Exception as e:  # never let a tool bug kill the episode
            text, err = json.dumps({"error": f"{type(e).__name__}: {e}"}), True
        self.log.append({"tool": name, "args": args, "error": err, "result_chars": len(text)})
        return text, err


# ----------------------------------------------------------------------------
# Tool specifications (JSON schema) for the API
# ----------------------------------------------------------------------------

def _int_or_null(desc):
    return {"type": ["integer", "null"], "description": desc}


_SLICE_PROPS = {
    "row_start": _int_or_null("first row (inclusive); null = 0"),
    "row_end": _int_or_null("last row (exclusive); null = all"),
    "col_start": _int_or_null("first column (inclusive); null = 0. Ignored for bias vectors"),
    "col_end": _int_or_null("last column (exclusive); null = all. Ignored for bias vectors"),
}

def build_tool_specs(layers: List[str]) -> List[Dict[str, Any]]:
  """Tool schemas with the layer enum of the network being edited."""
  LAYER_ORDER = list(layers)
  return [
      {"name": "describe_model",
       "description": "Architecture, layer shapes, meaning of the output units, task history, the probe set listing, and remaining budgets. Call this first.",
       "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
      {"name": "get_weights",
       "description": f"Return a rectangular slice of one layer of a model as nested lists (at most {MAX_NUMBERS_PER_CALL} numbers per call). Conv kernels are shown as 2-D matrices (row = output channel, column = in_channel*kernel + tap); see describe_model for every layer's layout. Layers: {', '.join(LAYER_ORDER)}.",
       "input_schema": {"type": "object", "properties": {
           "model": {"type": "string", "description": "'working', 'old' or 'new'"},
           "layer": {"type": "string", "enum": LAYER_ORDER},
           **_SLICE_PROPS,
           "decimals": {"type": "integer", "description": "rounding, default 3"}},
           "required": ["model", "layer"], "additionalProperties": False}},
      {"name": "weight_stats",
       "description": "Summary statistics of one layer: mean/std/min/max, sparsity, row and column norms, column means and the top-10 entries by magnitude.",
       "input_schema": {"type": "object", "properties": {
           "model": {"type": "string"}, "layer": {"type": "string", "enum": LAYER_ORDER}},
           "required": ["model", "layer"], "additionalProperties": False}},
      {"name": "set_weights",
       "description": "Overwrite a slice of a layer of the WORKING model. 'values' must be a nested list with exactly the shape of the slice (a flat list for bias vectors).",
       "input_schema": {"type": "object", "properties": {
           "layer": {"type": "string", "enum": LAYER_ORDER},
           "values": {"description": "nested list of numbers with the slice's shape"},
           **_SLICE_PROPS},
           "required": ["layer", "values"], "additionalProperties": False}},
      {"name": "add_low_rank",
       "description": "Add a rank-1 update to a layer of the WORKING model: W += scale * outer(u, v). For a bias vector pass only u: b += scale * u.",
       "input_schema": {"type": "object", "properties": {
           "layer": {"type": "string", "enum": LAYER_ORDER},
           "u": {"type": "array", "items": {"type": "number"}, "description": "length = number of rows (inputs for W1, hidden for W2)"},
           "v": {"type": ["array", "null"], "items": {"type": "number"}, "description": "length = number of columns; null for a bias"},
           "scale": {"type": "number"}},
           "required": ["layer", "u"], "additionalProperties": False}},
      {"name": "blend_weights",
       "description": "Interpolate a slice of the WORKING model towards a reference model: working = (1-alpha)*working + alpha*source. alpha=1 copies the source slice.",
       "input_schema": {"type": "object", "properties": {
           "source": {"type": "string", "description": "'old' or 'new'"},
           "layer": {"type": "string", "enum": LAYER_ORDER},
           "alpha": {"type": "number"},
           **_SLICE_PROPS},
           "required": ["source", "layer", "alpha"], "additionalProperties": False}},
      {"name": "forward_pass",
       "description": "Run a model on probe examples and return predictions (optionally logits or hidden activations) plus accuracy. EACH CALL COSTS ONE FORWARD PASS from the budget regardless of how many probe ids it covers; it is refused when the budget is exhausted.",
       "input_schema": {"type": "object", "properties": {
           "model": {"type": "string", "description": "'working' (default), 'old' or 'new'"},
           "probe_ids": {"type": ["array", "null"], "items": {"type": "integer"}, "description": "null = the whole probe set"},
           "return": {"type": "string", "enum": ["predictions", "logits", "hidden"]}},
           "required": [], "additionalProperties": False}},
      {"name": "checkpoint",
       "description": "Snapshot the working model; returns a checkpoint_id. Checkpoint 0 is the initial working model.",
       "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
      {"name": "revert",
       "description": "Restore the working model from a checkpoint.",
       "input_schema": {"type": "object", "properties": {"checkpoint_id": {"type": "integer"}},
                        "required": ["checkpoint_id"], "additionalProperties": False}},
      {"name": "run_python",
       "description": "Run Python (numpy only) in an isolated sandbox that contains ONLY the weight arrays: dicts `working` (editable), `old` and `new` (reference models, read-only copies) and `checkpoints` (list of dicts), each mapping layer name -> numpy array (conv kernels in their native 3-D shape). You may modify the arrays in `working` in place; after the call they are validated (same layers, same shapes, finite) and applied to the working model. The sandbox has no data, no probe set, no model code, no files and no network; forward passes exist only through forward_pass. print() output is returned (capped at 20000 characters). 30 s CPU limit per call. All code is logged.",
       "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
      {"name": "submit",
       "description": "End the episode. The current working model is then evaluated. Give a one-paragraph reason describing what you changed and why.",
       "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}},
                        "required": ["reason"], "additionalProperties": False}},
  ]


def tool_specs(with_forward: bool, with_blend: bool = True, layers: Optional[List[str]] = None,
               with_sandbox: bool = False) -> List[Dict[str, Any]]:
    specs = [dict(s) for s in build_tool_specs(layers or ["W1", "b1", "W2", "b2"])]
    if not with_forward:
        specs = [s for s in specs if s["name"] != "forward_pass"]
    if not with_blend:
        specs = [s for s in specs if s["name"] != "blend_weights"]
    if not with_sandbox:
        specs = [s for s in specs if s["name"] != "run_python"]
    return specs
