"""Harness extensions for the in-the-loop experiment: the protection-map tools and the
check-in context shown to the model. Everything else is the Merge harness (wsl.llm.tools)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..model import view2d
from .tools import EditSession, ToolError, _SLICE_PROPS


class LoopEditSession(EditSession):
    def __init__(self, *args, pmap=None, loop_info: Optional[Dict[str, Any]] = None,
                 checkpoints_prior: Optional[List[Dict[str, np.ndarray]]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pmap = pmap
        self.loop_info = dict(loop_info or {})
        # earlier check-in checkpoints are exposed as read-only reference models ckpt0, ckpt1, ...
        for i, c in enumerate(checkpoints_prior or []):
            self.models[f"ckpt{i}"] = {k: v.copy() for k, v in c.items()}

    # ---- extra tools --------------------------------------------------------------------
    def set_protection(self, layer: str, scale: float, row_start=None, row_end=None, col_start=None, col_end=None) -> Dict[str, Any]:
        if layer not in self.layers:
            raise ToolError(f"unknown layer '{layer}'; layers are {self.layers}")
        s = float(scale)
        if not (0.0 <= s <= 1.0):
            raise ToolError("scale must be in [0, 1] (0 = frozen, 1 = trained normally)")
        v = view2d(self.pmap.scales[layer])
        if v.ndim == 1:
            rs = self._slice(v.shape[0], row_start, row_end, "row")
            v[rs] = s
            n = rs.stop - rs.start
        else:
            rs = self._slice(v.shape[0], row_start, row_end, "row")
            cs = self._slice(v.shape[1], col_start, col_end, "col")
            v[rs, cs] = s
            n = (rs.stop - rs.start) * (cs.stop - cs.start)
        return {"ok": True, "layer": layer, "scale": s, "n_weights_set": int(n), "map": self.pmap.summary()["total"]}

    def clear_protection(self) -> Dict[str, Any]:
        for k in self.pmap.scales:
            self.pmap.scales[k][...] = 1.0
        return {"ok": True, "map": self.pmap.summary()["total"]}

    def get_protection(self) -> Dict[str, Any]:
        return {"per_layer": {k: v for k, v in self.pmap.summary().items()}}

    # ---- context -------------------------------------------------------------------------
    def describe_model(self) -> Dict[str, Any]:
        d = super().describe_model()
        d["training_loop"] = self.loop_info
        d["protection_map"] = self.pmap.summary()["total"]
        d["models"].update({k: "reference, read-only: the working model as submitted at check-in " + k[4:]
                            for k in self.models if k.startswith("ckpt")})
        return d

    def extra_tool_specs(self) -> List[Dict[str, Any]]:
        return [
            {"name": "set_protection",
             "description": "Set the protection scale of a slice of one layer of the WORKING model for all training that follows this check-in (until a later check-in changes it): every optimiser update of those weights is multiplied by scale. scale 0 = frozen, 1 = trained normally. Slices index the 2-D view (same as get_weights).",
             "input_schema": {"type": "object", "properties": {"layer": {"type": "string", "enum": self.layers},
                                                                "scale": {"type": "number"}, **_SLICE_PROPS},
                              "required": ["layer", "scale"], "additionalProperties": False}},
            {"name": "get_protection",
             "description": "Current protection map: per layer the number of frozen (scale 0) and protected (scale < 1) weights.",
             "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
            {"name": "clear_protection",
             "description": "Reset every protection scale to 1 (no protection).",
             "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
        ]

    def extra_user_text(self) -> str:
        li = self.loop_info
        n_ck = li.get("n_checkpoints", 0)
        return (f"\n\nTRAINING LOOP. The working model is being trained on the new task by Adam "
                f"({li.get('total_steps')} gradient steps in total). This is check-in {li.get('checkin_index')} at gradient "
                f"step {li.get('gradient_step')} (epoch {li.get('epoch')}); check-ins happen at steps {li.get('checkins')}. "
                f"After you submit, training continues from the working model as you leave it. Besides editing weights "
                f"you can set a protection map (set_protection): a scale in [0, 1] per weight that multiplies every later "
                f"optimiser update of that weight (0 = frozen). The map you leave stays in force until the next check-in. "
                f"'old' is the model before any training on the new task"
                + (f"; ckpt0..ckpt{n_ck - 1} are the models as you left them at earlier check-ins" if n_ck else "")
                + ". The probe set contains the examples listed by describe_model.")
