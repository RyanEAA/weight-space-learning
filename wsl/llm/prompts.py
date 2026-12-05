"""Prompt construction for the LLM conditions.

Everything shown to the model comes from the training split (examples / probe set)
or from the weights themselves. The test set is never mentioned in numbers.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from ..data import ProbeSet, Scenario
from ..model import Params, describe_arch, layer_names, view2d

SYSTEM_AGENTIC = """You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

Setting. A small MLP has been trained sequentially on a series of tasks. {scenario}
It has just been trained on a NEW task. {mode_text}

Your goal. Produce a working model that is as accurate as possible on held-out test data of
ALL tasks seen so far, old tasks and the new task together. The score is the mean over tasks
of the per-task accuracy, so every task counts equally regardless of how many probe examples it has.
Catastrophic forgetting of the old tasks is the main problem; losing the new task is just as bad.

Rules.
- You can only act through the tools; the harness executes them. There is no gradient,
  no optimiser, no access to the test set, and no code execution outside the tools listed.
- forward_pass evaluates on a fixed labelled probe set from the training split and each call
  consumes one unit of a fixed budget; it is refused once the budget is exhausted.{no_forward}
- Work deliberately: inspect before you edit, use checkpoint/revert, and call submit when you
  are done (or when the budget is exhausted). The working model at submit time is what is evaluated.
- Numbers you send must be finite. The harness validates shapes and reports errors.
"""

MODE_TEXT = {
    "merge": "You are given two reference models you may read: 'old' (the parameters before the "
             "new task; accurate on the old tasks, knows nothing about the new one) and 'new' (the "
             "parameters after plain fine-tuning on the new task; accurate on it, has largely forgotten "
             "the old tasks). The 'working' model starts as a copy of 'new'. Combine, repair or rewrite "
             "it as you see fit.",
    "wb_only": "You are given ONLY the 'working' model (no reference models). It was trained on the old task, then "
               "fine-tuned on the new task with its feature layers frozen (only the output layer changed), and it now "
               "forgets the old task: its old-class outputs no longer win. Repair it by editing the output layer.",
    "loop": "You are given the 'old' reference model (the parameters before any training on the new task) "
            "and the 'working' model, which is the network as it stands right now, part-way through training on "
            "the new task. Edit it and/or set a protection map for the training that follows (see below).",
    "extend": "You are given the 'old' reference model (the parameters before the new task). The "
              "'working' model starts as a copy of 'old'; it has never seen the new task. Using the "
              "labelled examples of the new task given below, edit the working model so that it also "
              "handles the new task without losing the old ones.",
}


def system_prompt(scenario: Scenario, mode: str, with_forward: bool, with_sandbox: bool = False) -> str:
    extra = "" if with_forward else ("\n- In this condition NO forward passes are available: "
                                     "you must reason from the weights and the examples alone.")
    if with_sandbox:
        extra += ("\n- run_python gives you a numpy sandbox over the weight arrays (and nothing else); "
                  "it is the only place code runs, and it cannot see data or run the network.")
    return SYSTEM_AGENTIC.format(scenario=scenario.description(), mode_text=MODE_TEXT[mode], no_forward=extra)


def format_examples(probe: ProbeSet, scenario: Scenario, decimals: int = 2, max_items: int = 100) -> str:
    """Labelled examples (the k per new class) as text."""
    pr = probe.new
    if len(pr) == 0:
        return "(no labelled examples of the new task are provided in this condition)"
    side = int(round(np.sqrt(scenario.n_inputs)))
    grid = scenario.dataset in ("split_mnist", "permuted_mnist", "sklearn_digits", "fashion_mnist") and side * side == scenario.n_inputs \
        and scenario.input_perm is None
    lines = []
    for i in range(min(len(pr), max_items)):
        x = pr.x[i]
        if grid:
            rows = [" ".join(f"{v:+.{decimals}f}" for v in x[r * side:(r + 1) * side]) for r in range(side)]
            body = "\n    " + "\n    ".join(rows)
        else:
            body = " ".join(f"{v:+.{decimals}f}" for v in x)
        lines.append(f"- probe id {int(pr.ids[i])}, label (output unit) {int(pr.y[i])}:{body}")
    layout = (f"{side}x{side} row-major grid of standardized pixel values (mean 0, std 1 over the dataset)"
              if grid else f"{scenario.n_inputs} standardized input features")
    return f"Each example is a {layout}.\n" + "\n".join(lines)


def output_unit_names(scenario: Scenario, t: int) -> Dict[int, str]:
    names = {}
    for tk in scenario.tasks[: t + 1]:
        for u, c in zip(tk.active_outputs, tk.classes):
            tag = scenario.class_names.get(c, str(c))
            if scenario.il_type == "domain":
                names[u] = names.get(u, "shared unit") + f"; task {tk.id}: class '{tag}'"
            else:
                names[u] = f"class '{tag}' (task {tk.id})"
    for u in range(scenario.n_outputs):
        names.setdefault(u, "unused so far")
    return names


INFORMED_DIAGNOSIS = (
    "Diagnosis from our own analysis of this setting (facts, not instructions): (1) the 'new' model's "
    "features still separate the old digits: a linear classifier fitted on its penultimate features reaches "
    "0.81 accuracy on digits 0-4; (2) the old-class output weights of the 'new' model no longer match those "
    "drifted features; (3) the new-class logits dominate every input, old digits included."
)


def initial_user_message_agentic(scenario: Scenario, t: int, probe: ProbeSet, mode: str,
                                 forward_budget: int, max_tool_calls: int, show_examples: bool = True,
                                 informed: bool = False) -> str:
    task = scenario.tasks[t]
    old = ", ".join(f"task {tk.id} = {tk.name} (output units {tk.active_outputs})" for tk in scenario.tasks[:t])
    if mode == "loop":
        examples = "The probe set is listed by describe_model.\n\n"
    elif show_examples:
        examples = f"Labelled examples of the new task (also part of the probe set):\n{format_examples(probe, scenario)}\n\n"
    else:
        examples = "The probe set (ids and labels only; input values are not shown in this condition) is listed by describe_model.\n\n"
    return (
        f"New task being {'trained' if mode == 'loop' else 'added'}: task {t} = {task.name}, output units {task.active_outputs}.\n"
        f"Old tasks: {old}.\n"
        f"Budgets for this episode: {forward_budget} forward passes, {max_tool_calls} tool calls.\n\n"
        + examples + (INFORMED_DIAGNOSIS + "\n\n" if informed else "") +
        "Start by calling describe_model, then inspect the weights and edit the working model. "
        "Call submit when you are done."
    )


# ----------------------------------------------------------------------------
# C0: everything in one prompt, one reply, no tools
# ----------------------------------------------------------------------------

def weights_to_text(p: Params, decimals: int = 3) -> str:
    parts = []
    for k in layer_names(p):
        a = view2d(p[k])
        if a.ndim == 1:
            parts.append(f"{k} (shape {list(a.shape)}):\n" + " ".join(f"{v:.{decimals}f}" for v in a))
        else:
            rows = "\n".join(" ".join(f"{v:.{decimals}f}" for v in row) for row in a)
            parts.append(f"{k} (shape {list(a.shape)}, one row per line):\n{rows}")
    return "\n\n".join(parts)


SYSTEM_ONESHOT = """You are an expert in neural-network weight-space programming: reading and editing the
parameters of a small network directly, without gradient descent.

{scenario}
{mode_text}

Your goal: output edited parameters that are as accurate as possible on held-out test data of ALL
tasks seen so far (old and new, weighted equally). You cannot run the network; reason from the
numbers. Reply with your reasoning followed by ONE fenced ```json block of the form
{{"edits": [{{"layer": "<layer name>", "row": 3, "col": 7, "value": 0.12}}, ...]}}
listing every entry you want to change (bias entries use "col": null), OR
{{"<layer name>": [[...]], ...}} with full layers (any subset of layers, in the shape shown).
Entries not mentioned stay as in the working model. The last json block in your reply is used."""


def oneshot_messages(scenario: Scenario, t: int, working: Params, references: Dict[str, Params],
                     probe: ProbeSet, mode: str, unit_names: Dict[int, str]):
    task = scenario.tasks[t]
    mode_text = MODE_TEXT[mode].replace("you may read", "shown below").replace("given below", "given below")
    system = SYSTEM_ONESHOT.format(scenario=scenario.description(), mode_text=mode_text)
    d = describe_arch(working)
    arch = f"{d['summary']}; {d['forward']}"
    hist = "\n".join(f"- task {tk.id} = {tk.name}: output units {tk.active_outputs}"
                     f"{'  <- NEW' if tk.id == t else ''}" for tk in scenario.tasks[: t + 1])
    units = "\n".join(f"- unit {u}: {n}" for u, n in unit_names.items())
    refs = "\n\n".join(f"=== reference model '{k}' ===\n{weights_to_text(v)}" for k, v in references.items())
    user = (f"Architecture: {arch}\n\nTasks:\n{hist}\n\nOutput units:\n{units}\n\n"
            f"Labelled examples of the new task {task.name}:\n{format_examples(probe, scenario)}\n\n"
            f"=== working model (starts as a copy of '{'new' if mode == 'merge' else 'old'}') ===\n"
            f"{weights_to_text(working)}\n\n{refs}\n\n"
            "Produce the edited parameters as instructed.")
    return system, [{"role": "user", "content": user}]


def parse_oneshot_reply(text: str, working: Params) -> Optional[Params]:
    """Apply the last fenced json block of ``text`` to a copy of ``working``.
    Returns None if nothing parseable was found."""
    import re

    from ..model import copy_params

    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if not blocks:
        m = re.search(r"(\{.*\})", text, flags=re.S)
        blocks = [m.group(1)] if m else []
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        p = copy_params(working)
        try:
            if "edits" in obj:
                for e in obj["edits"]:
                    layer = e["layer"]; val = float(e["value"])
                    if not np.isfinite(val):
                        continue
                    v2 = view2d(p[layer])
                    if v2.ndim == 1:
                        v2[int(e["row"])] = val
                    else:
                        v2[int(e["row"]), int(e["col"])] = val
            else:
                for k in layer_names(p):
                    if k in obj:
                        arr = np.asarray(obj[k], dtype=np.float32)
                        if arr.shape == view2d(p[k]).shape:       # 2-D view of a conv kernel
                            arr = arr.reshape(p[k].shape)
                        if arr.shape != p[k].shape or not np.all(np.isfinite(arr)):
                            raise ValueError(f"bad shape for {k}")
                        p[k] = arr
            return p
        except (KeyError, ValueError, IndexError, TypeError):
            continue
    return None
