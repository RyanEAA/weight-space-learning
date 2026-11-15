"""Python analysis sandbox for the LLM: numpy over the weight arrays, nothing else.

What the sandboxed code sees: ``np``/``numpy``, ``math``, and the dicts ``working`` (editable),
``old`` / ``new`` (reference models, read-only copies) and ``checkpoints`` (list of dicts), all
plain numpy arrays. It does NOT see data, the probe set, model code, the file system, the
network or the harness. Forward passes are only available through the harness tool
``forward_pass`` (budgeted); the sandbox cannot run the network because it has no inputs.

Isolation layers (both are logged with every call):
  1. OS level: on macOS the code runs under ``sandbox-exec`` with a profile that denies all
     network access, all file writes except the job's temp dir, all reads of user directories,
     /tmp, /etc and other volumes (the Python installation and the job's temp dir stay
     readable), and execution of any program but the interpreter itself. A CPU-time limit and
     a wall-clock timeout apply. (Without sandbox-exec the OS layer is reported as absent.)
  2. Interpreter level: ``python -I -S`` with an empty environment, ``__import__`` restricted
     to numpy / math / itertools / functools / collections, and ``open`` / ``exec`` / ``eval``
     / ``compile`` / ``input`` removed from builtins.

Edits: if the code changes arrays in ``working`` (same keys, same shapes, finite values), the
harness applies them to the working model and reports which layers changed. Every call's code,
stdout, stderr and outcome go to the episode's tool log.
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np

MAX_OUTPUT_CHARS = 20000
ALLOWED_MODULES = ("numpy", "math", "itertools", "functools", "collections")

RUNNER = r'''
import sys, json, builtins, math, itertools, functools, collections
import numpy as np
_allowed = set(%(allowed)r)
_real_import = builtins.__import__
def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in _allowed:
        raise ImportError(f"import of '{name}' is not allowed in the sandbox (numpy/math only)")
    return _real_import(name, globals, locals, fromlist, level)
import io, contextlib, traceback
_z = np.load("arrays.npz")
def _group(prefix):
    return {k[len(prefix):]: _z[k].copy() for k in _z.files if k.startswith(prefix)}
working = _group("working/")
old = _group("old/") or None
new = _group("new/") or None
_ckpt_keys = sorted({k.split("/")[1] for k in _z.files if k.startswith("checkpoints/")}, key=int)
checkpoints = [_group(f"checkpoints/{i}/") for i in _ckpt_keys]
_z.close()
# private handles kept by the runner; the sandboxed code cannot reach them (removed from builtins)
_open, _exec, _compile = builtins.open, builtins.exec, builtins.compile
for _b in ("open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit", "help"):
    if hasattr(builtins, _b):
        delattr(builtins, _b)
builtins.__import__ = _guarded_import
_ns = {"np": np, "numpy": np, "math": math, "working": working, "old": old, "new": new, "checkpoints": checkpoints}
_code = %(code)r
_buf = io.StringIO()
_ok = True
with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
    try:
        _exec(_compile(_code, "<sandbox>", "exec"), _ns)
    except BaseException:
        _ok = False
        traceback.print_exc(limit=3)
_w = _ns.get("working", working)
_out = {}
builtins.open = _open
builtins.__import__ = _real_import      # the runner's own export needs numpy's zipfile import
try:
    for k, v in _w.items():
        _out[k] = np.asarray(v, dtype=np.float32)
    np.savez("working_out.npz", **_out)
except Exception as e:
    _ok = False
    _buf.write(f"\ncould not export 'working': {e}")
sys.__stdout__.write(json.dumps({"ok": _ok, "output": _buf.getvalue()[:%(max_out)d]}))
'''

SANDBOX_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null"))
(deny file-read* (subpath "/Users") (subpath "/private/tmp") (subpath "/tmp") (subpath "/Volumes")
                 (subpath "/private/etc") (subpath "/etc") (subpath "/private/var/root"))
(allow file-read* (subpath "{site}") (subpath "{tmp}"))
(deny process-exec*)
(allow process-exec (literal "{python}"))
"""


def _real_python() -> str:
    """The interpreter binary that actually runs (the Homebrew framework stub re-execs
    Python.app/Contents/MacOS/Python, which sandbox-exec must allow explicitly)."""
    exe = os.path.realpath(sys.executable)
    if "Python.framework" in exe:
        cand = os.path.join(exe.split("Python.framework")[0], "Python.framework", "Versions",
                            f"{sys.version_info.major}.{sys.version_info.minor}", "Resources", "Python.app",
                            "Contents", "MacOS", "Python")
        if os.path.exists(cand):
            return cand
    return exe


def os_sandbox_available() -> bool:
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


def run_sandboxed(code: str, working: Dict[str, np.ndarray], references: Dict[str, Dict[str, np.ndarray]],
                  checkpoints: List[Dict[str, np.ndarray]], timeout_s: float = 30.0,
                  cpu_seconds: int = 30, memory_mb: int = 1024) -> Dict[str, Any]:
    """Run ``code``; returns {ok, output, os_sandbox, working_out (dict or None), error}."""
    tmp = tempfile.mkdtemp(prefix="wsl-sandbox-")
    out: Dict[str, Any] = {"ok": False, "output": "", "os_sandbox": os_sandbox_available(), "working_out": None, "error": ""}
    try:
        arrays = {f"working/{k}": v for k, v in working.items()}
        for name, p in references.items():
            arrays.update({f"{name}/{k}": v for k, v in p.items()})
        for i, c in enumerate(checkpoints):
            arrays.update({f"checkpoints/{i}/{k}": v for k, v in c.items()})
        np.savez(os.path.join(tmp, "arrays.npz"), **arrays)
        runner = os.path.join(tmp, "runner.py")
        with open(runner, "w") as f:
            f.write(RUNNER % {"allowed": ALLOWED_MODULES, "code": code, "max_out": MAX_OUTPUT_CHARS})
        exe = _real_python()
        site = _site_packages()          # the venv's site-packages (numpy) must stay readable
        cmd = [exe, "-I", "-S", "-c", f"import sys; sys.path.insert(0, {site!r}); exec(open('runner.py').read())"]
        if out["os_sandbox"]:
            profile = SANDBOX_PROFILE.format(python=exe, site=os.path.realpath(site), tmp=os.path.realpath(tmp))
            cmd = ["sandbox-exec", "-p", profile] + cmd

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
            except (ValueError, OSError):
                pass
        proc = subprocess.run(cmd, cwd=tmp, env={"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONHASHSEED": "0"},
                              capture_output=True, text=True, timeout=timeout_s, preexec_fn=limits)
        text = proc.stdout.strip().splitlines()
        payload = None
        for line in reversed(text):
            if line.startswith("{"):
                try:
                    payload = json.loads(line); break
                except json.JSONDecodeError:
                    continue
        if payload is None:
            why = "CPU-time limit exceeded" if proc.returncode == -24 else f"exit {proc.returncode}"
            out["error"] = f"sandbox produced no result ({why}): {(proc.stderr or proc.stdout)[-800:]}".strip()
            return out
        out["ok"] = bool(payload["ok"]); out["output"] = payload["output"]
        wpath = os.path.join(tmp, "working_out.npz")
        if os.path.exists(wpath):
            z = np.load(wpath)
            out["working_out"] = {k: z[k] for k in z.files}
    except subprocess.TimeoutExpired:
        out["error"] = f"sandbox timed out after {timeout_s:.0f}s"
    except Exception as e:  # never kill the episode
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def _site_packages() -> str:
    import numpy
    return os.path.dirname(os.path.dirname(os.path.realpath(numpy.__file__)))


def apply_working(session_working: Dict[str, np.ndarray], working_out: Optional[Dict[str, np.ndarray]]):
    """Validate and apply the sandbox's ``working`` back to the session. Returns the list of
    layers that changed, or raises ValueError."""
    if working_out is None:
        return []
    if set(working_out) != set(session_working):
        raise ValueError(f"working must keep exactly the layers {sorted(session_working)}")
    changed = []
    for k, v in working_out.items():
        v = np.asarray(v, dtype=np.float32)
        if v.shape != session_working[k].shape:
            raise ValueError(f"layer {k} must keep shape {session_working[k].shape}, got {v.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"layer {k} contains non-finite values")
        if not np.array_equal(v, session_working[k]):
            changed.append(k)
    for k in changed:
        session_working[k][...] = np.asarray(working_out[k], dtype=np.float32)
    return changed
