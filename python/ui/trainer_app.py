"""Standalone GVD Trainer UI app: local loopback HTTP + JSON API + single-page UI.

Three workflows, separate from the Supervisor UI:
1. LoRA fine-tuning config, deterministic GTX 1080 Ti FP32 VRAM guard, dry-run preview, managed launch.
2. Closed-loop RL session launcher (BeamNG.tech 0.41 + Supervisor). Never kills or relaunches over a
   live BeamNG session; there is no kill endpoint.
3. Unattended run monitor reading status.json, run_summary.json, metrics.jsonl, mistakes.jsonl
   (tolerant of missing / empty / partial / truncated files).

Pure Python stdlib. No torch, cv2, numpy, or beamngpy imports. Dry-run is the default for launches.
Subprocesses are spawned with explicit argv lists and shell=False.
"""
from __future__ import annotations

import ast
import html
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping

SCHEMA_VERSION = 1
BACKEND_ROOT = Path(__file__).resolve().parents[2]
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_BODY_BYTES = 64 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_VRAM_GB_CAP = 11.0
MIN_RUNUP_SEC = 15.0
LORA_TARGETS = ("driving_lora", "rv_diffusion_lora")
LORA_DTYPE = "fp32"
BEAMNG_VERSION = "0.41"
RUN_FILES = ("status.json", "run_summary.json", "metrics.jsonl", "mistakes.jsonl")
VALID_STATES = ("starting", "running", "paused", "completed", "failed", "interrupted")

_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


class TrainerAppError(ValueError):
    """Invalid input. ``status`` is the HTTP status to return (400 default)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = int(status)


class BackendMissingError(TrainerAppError):
    """A required backend is absent or incompatible with the generated command."""

    def __init__(self, detail: str) -> None:
        super().__init__("backend_missing", status=409)
        self.detail = detail


# ---------------------------------------------------------------------------
# Strict JSON
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> Any:
    raise TrainerAppError(f"non-standard JSON constant rejected: {token}")


def _check_finite(obj: Any, depth: int = 0) -> None:
    if depth > 64:
        raise TrainerAppError("JSON nesting too deep")
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TrainerAppError("non-finite number in JSON")
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _check_finite(v, depth + 1)
        return
    if isinstance(obj, list):
        for v in obj:
            _check_finite(v, depth + 1)


def loads_strict_json(raw: str | bytes) -> Any:
    """Parse RFC 8259 JSON; reject NaN/Infinity/-Infinity and overflow to inf."""
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TrainerAppError("request body is not valid UTF-8") from exc
    if not isinstance(raw, str):
        raise TrainerAppError("JSON input must be text")
    try:
        obj = json.loads(raw, parse_constant=_reject_constant)
    except TrainerAppError:
        raise
    except (ValueError, RecursionError) as exc:
        raise TrainerAppError(f"malformed JSON: {exc}") from exc
    _check_finite(obj)
    return obj


def _sanitize(obj: Any, depth: int = 0) -> Any:
    if depth > 64:
        return None
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float cannot be serialized as strict JSON")
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, depth + 1) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def dumps_strict_json(obj: Any) -> str:
    return json.dumps(_sanitize(obj), allow_nan=False, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_bind_host(host: Any) -> str:
    if not isinstance(host, str):
        raise TrainerAppError("bind host must be a loopback host string")
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if h not in LOOPBACK_HOSTS:
        raise TrainerAppError(f"bind host must be loopback (127.0.0.1, localhost, ::1), got {host!r}")
    return h


def _finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TrainerAppError(f"{name} must be a finite number, got {type(val).__name__}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise TrainerAppError(f"{name} is too large") from exc
    if not math.isfinite(f):
        raise TrainerAppError(f"{name} must be finite")
    return f


def _pos_float(val: Any, name: str) -> float:
    f = _finite_number(val, name)
    if f <= 0.0:
        raise TrainerAppError(f"{name} must be > 0")
    return f


def _pos_int(val: Any, name: str, maximum: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TrainerAppError(f"{name} must be an integer, got {type(val).__name__}")
    if val < 1:
        raise TrainerAppError(f"{name} must be >= 1")
    if val > maximum:
        raise TrainerAppError(f"{name} must be <= {maximum}")
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TrainerAppError(f"{name} must be a boolean, got {type(val).__name__}")
    return val


def _require_dict(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise TrainerAppError("request JSON must be an object")
    return payload


def _check_keys(payload: Mapping[str, Any], allowed: frozenset) -> None:
    unknown = sorted(str(k) for k in payload.keys() if k not in allowed)
    if unknown:
        raise TrainerAppError("unknown config keys: " + ", ".join(unknown))


def _safe_name(val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise TrainerAppError(f"{name} must be a string")
    if not _NAME_RE.match(val) or val in (".", ".."):
        raise TrainerAppError(f"{name} has invalid characters")
    return val


# ---------------------------------------------------------------------------
# Path guards
# ---------------------------------------------------------------------------


def _has_bad_chars(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if o < 32 or o == 127:
            return True
    return False


def resolve_under_root(root: str | Path, raw: Any) -> Path:
    """Resolve ``raw`` (relative to root, or absolute) and require it stays inside root.

    Rejects non-strings, empty strings, NUL/control chars, ``..`` segments, absolute paths
    outside root, and symlinks that escape root. Returns the resolved path.
    """
    if not isinstance(raw, str):
        raise TrainerAppError("path must be a string")
    if raw == "":
        raise TrainerAppError("path must not be empty")
    if _has_bad_chars(raw):
        raise TrainerAppError("path contains NUL or control characters")
    parts = raw.replace("\\", "/").split("/")
    if any(p == ".." for p in parts):
        raise TrainerAppError("path traversal rejected")
    root_r = Path(root).resolve()
    cand = Path(raw)
    if not cand.is_absolute():
        cand = root_r / cand
    resolved = cand.resolve()
    if resolved != root_r and root_r not in resolved.parents:
        raise TrainerAppError("path escapes configured root")
    return resolved


def check_url_path(raw_path: str) -> str:
    """Validate the raw request target path; return the decoded path."""
    if not isinstance(raw_path, str) or not raw_path.startswith("/"):
        raise TrainerAppError("bad request path")
    if _has_bad_chars(raw_path) or "\\" in raw_path:
        raise TrainerAppError("illegal character in request path")
    decoded = urllib.parse.unquote(raw_path, errors="replace")
    if _has_bad_chars(decoded) or "\\" in decoded or "\ufffd" in decoded:
        raise TrainerAppError("illegal encoded character in request path")
    if any(seg in ("..", ".") for seg in decoded.split("/")):
        raise TrainerAppError("path traversal rejected")
    return decoded


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

_LORA_KEYS = frozenset({
    "dataset_path", "target", "rank", "alpha", "lr", "epochs", "dtype",
    "batch_size", "max_vram_gb", "dry_run", "output_dir",
})

_LORA_BASE_GB = {"driving_lora": 1.6, "rv_diffusion_lora": 3.2}


def estimate_lora_vram_gb(target: str, rank: int, alpha: float, batch_size: int) -> float:
    """Deterministic conservative FP32 VRAM estimate (GB) for GTX 1080 Ti LoRA fine-tuning."""
    if target not in _LORA_BASE_GB:
        raise TrainerAppError(f"target must be one of {list(LORA_TARGETS)}")
    base = _LORA_BASE_GB[target]
    weights = 0.9 if target == "driving_lora" else 2.2
    per_sample = 0.45 if target == "driving_lora" else 0.9
    adapter = 0.004 * float(rank) * (1.0 + float(alpha) / max(float(rank), 1.0))
    est = base + weights + adapter + per_sample * float(batch_size)
    return round(est, 4)


def validate_lora_config(payload: Any, workspace_root: str | Path) -> dict:
    payload = _require_dict(payload)
    _check_keys(payload, _LORA_KEYS)
    if "dataset_path" not in payload:
        raise TrainerAppError("dataset_path is required")
    dataset = resolve_under_root(workspace_root, payload["dataset_path"])
    target = payload.get("target", "driving_lora")
    if not isinstance(target, str) or target not in LORA_TARGETS:
        raise TrainerAppError(f"target must be one of {list(LORA_TARGETS)}")
    dtype = payload.get("dtype", LORA_DTYPE)
    if not isinstance(dtype, str) or dtype != LORA_DTYPE:
        raise TrainerAppError("dtype must be 'fp32' (GTX 1080 Ti Pascal)")
    rank = _pos_int(payload.get("rank", 8), "rank", 256)
    alpha = _pos_float(payload.get("alpha", 16), "alpha")
    if alpha > 1024.0:
        raise TrainerAppError("alpha must be <= 1024")
    lr = _pos_float(payload.get("lr", 1e-4), "lr")
    if lr > 1.0:
        raise TrainerAppError("lr must be <= 1.0")
    epochs = _pos_int(payload.get("epochs", 1), "epochs", 10000)
    batch_size = _pos_int(payload.get("batch_size", 1), "batch_size", 256)
    max_vram = _pos_float(payload.get("max_vram_gb", MAX_VRAM_GB_CAP), "max_vram_gb")
    if max_vram > MAX_VRAM_GB_CAP:
        raise TrainerAppError("max_vram_gb must be <= 11.0 on GTX 1080 Ti")
    dry_run = _strict_bool(payload.get("dry_run", True), "dry_run")
    out_dir = None
    if "output_dir" in payload:
        out_dir = resolve_under_root(workspace_root, payload["output_dir"])
    est = estimate_lora_vram_gb(target, rank, alpha, batch_size)
    if est > max_vram:
        raise TrainerAppError(
            f"estimated VRAM {est:.3f} GB exceeds max_vram_gb {max_vram:.3f} GB"
        )
    return {
        "dataset_path": str(dataset),
        "target": target,
        "rank": rank,
        "alpha": alpha,
        "lr": lr,
        "epochs": epochs,
        "dtype": dtype,
        "batch_size": batch_size,
        "max_vram_gb": max_vram,
        "estimated_vram_gb": est,
        "dry_run": dry_run,
        "output_dir": str(out_dir) if out_dir is not None else None,
    }


def build_lora_argv(cfg: Mapping[str, Any]) -> list[str]:
    argv = [
        sys.executable, "-m", "python.train.lora_finetune",
        "--dataset", str(cfg["dataset_path"]),
        "--target", str(cfg["target"]),
        "--rank", str(cfg["rank"]),
        "--alpha", repr(float(cfg["alpha"])),
        "--lr", repr(float(cfg["lr"])),
        "--epochs", str(cfg["epochs"]),
        "--batch-size", str(cfg["batch_size"]),
        "--dtype", "fp32",
        "--max-vram-gb", repr(float(cfg["max_vram_gb"])),
    ]
    if cfg.get("output_dir"):
        argv += ["--output-dir", str(cfg["output_dir"])]
    return argv


# ---------------------------------------------------------------------------
# Closed-loop RL
# ---------------------------------------------------------------------------

_RL_KEYS = frozenset({
    "map_name", "scenario", "runup_sec", "continuous_recording", "auto_labeler",
    "beamng_version", "host", "port", "dry_run",
})


def validate_rl_config(payload: Any) -> dict:
    payload = _require_dict(payload)
    _check_keys(payload, _RL_KEYS)
    if "map_name" not in payload:
        raise TrainerAppError("map_name is required")
    map_name = _safe_name(payload["map_name"], "map_name")
    scenario = _safe_name(payload.get("scenario", "default"), "scenario")
    runup = _finite_number(payload.get("runup_sec", MIN_RUNUP_SEC), "runup_sec")
    if runup < MIN_RUNUP_SEC:
        raise TrainerAppError("runup_sec must be >= 15.0")
    if runup > 3600.0:
        raise TrainerAppError("runup_sec must be <= 3600")
    cont = _strict_bool(payload.get("continuous_recording", True), "continuous_recording")
    labeler = _strict_bool(payload.get("auto_labeler", True), "auto_labeler")
    version = payload.get("beamng_version", BEAMNG_VERSION)
    if not isinstance(version, str) or version != BEAMNG_VERSION:
        raise TrainerAppError("beamng_version must be '0.41'")
    host = validate_bind_host(payload.get("host", "127.0.0.1"))
    port = payload.get("port", 64256)
    if isinstance(port, bool) or not isinstance(port, int):
        raise TrainerAppError("port must be an integer")
    if port < 1 or port > 65535:
        raise TrainerAppError("port must be in 1..65535")
    dry_run = _strict_bool(payload.get("dry_run", True), "dry_run")
    return {
        "map_name": map_name,
        "scenario": scenario,
        "runup_sec": runup,
        "continuous_recording": cont,
        "auto_labeler": labeler,
        "beamng_version": version,
        "host": host,
        "port": port,
        "dry_run": dry_run,
    }


def build_rl_commands(cfg: Mapping[str, Any]) -> list[dict]:
    beamng = ["BeamNG.tech.x64.exe", "-console", "-tcom-listen-ip", str(cfg["host"]),
              "-tcom-listen-port", str(cfg["port"])]
    sup = [
        sys.executable, "-m", "python.run_vision",
        "--map", str(cfg["map_name"]),
        "--scenario", str(cfg["scenario"]),
        "--host", str(cfg["host"]),
        "--port", str(cfg["port"]),
        "--runup-sec", repr(float(cfg["runup_sec"])),
    ]
    if cfg["continuous_recording"]:
        sup.append("--continuous-recording")
    if cfg["auto_labeler"]:
        sup.append("--auto-labeler")
    return [
        {"name": "beamng", "argv": beamng},
        {"name": "supervisor", "argv": sup},
    ]


def detect_live_beamng() -> bool:
    """Read-only check for a running BeamNG process. Never signals or kills anything."""
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=10, shell=False, check=False,
        )
        return "beamng" in (out.stdout or "").lower()
    proc = Path("/proc")
    if not proc.is_dir():
        return False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            continue
        if "beamng" in comm:
            return True
    return False


def default_launcher(argv: list[str], **kw: Any) -> Any:
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise TrainerAppError("argv must be a non-empty list of strings")
    return subprocess.Popen(
        list(argv),
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


# ---------------------------------------------------------------------------
# Static backend availability checks (never imports or executes backends)
# ---------------------------------------------------------------------------

class _ScanStop(Exception):
    def __init__(self, flags: set[str] | None = None) -> None:
        self.flags = set(flags or ())


class _ScanReturn(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _ScanObject:
    def __init__(self, kind: str, value: Any = None, env: dict | None = None) -> None:
        self.kind = kind
        self.value = value
        self.env = env

    def __repr__(self) -> str:
        return f"<static {self.kind}>"


_SCAN_UNKNOWN = _ScanObject("unknown")


def _scan_contains(value: Any) -> bool:
    if isinstance(value, _ScanObject):
        return value.kind in ("parser", "group", "subparsers", "subparser")
    if isinstance(value, (list, tuple)):
        return any(_scan_contains(v) for v in value)
    if isinstance(value, dict):
        return any(_scan_contains(v) for v in value.values())
    return False


def _scan_bindings(nodes: list[ast.AST]) -> set[str]:
    """Names bound directly in one scope, excluding nested function/class bodies."""
    names: set[str] = set()

    def visit(n: ast.AST) -> None:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
            return
        if isinstance(n, ast.Lambda):
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for child in ast.walk(n):
                if isinstance(child, ast.NamedExpr):
                    names.add(child.target.id)
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.add(n.rest)
        for child in ast.iter_child_nodes(n):
            visit(child)

    for node in nodes:
        visit(node)
    return names


class _ScanFrame:
    def __init__(self, module: dict, local: dict | None = None) -> None:
        self.module = module
        self.local = local

    def get(self, name: str) -> Any:
        if self.local is not None and name in self.local:
            return self.local[name]
        if name in self.module:
            return self.module[name]
        if name in ("SystemExit", "exit", "quit"):
            return _ScanObject("exit")
        return _SCAN_UNKNOWN

    def set(self, name: str, value: Any) -> None:
        if self.local is None:
            self.module[name] = value
        else:
            self.local[name] = value


class _ParserScan:
    """Conservative interpretation of argparse setup up to the first parse_args()."""

    def __init__(self) -> None:
        self.depth = 0
        self.active: set[int] = set()
        self.modules: dict[str, dict] = {}
        self.steps = 0

    def fail(self) -> None:
        raise _ScanStop()

    def run(self, tree: ast.Module) -> set[str]:
        module: dict = {"__name__": _ScanObject("main_name")}
        try:
            self.block(tree.body, _ScanFrame(module))
        except _ScanStop as stop:
            return stop.flags
        except _ScanReturn:
            return set()
        return set()

    def block(self, body: list[ast.stmt], f: _ScanFrame) -> None:
        for stmt in body:
            self.steps += 1
            if self.steps > 20000:
                self.fail()
            self.stmt(stmt, f)

    def bind(self, target: ast.AST, value: Any, f: _ScanFrame) -> None:
        if isinstance(target, ast.Name):
            if isinstance(value, _ScanObject) and value.kind == "method":
                self.fail()
            f.set(target.id, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, list) and len(value) == len(target.elts) and not any(
                    isinstance(t, ast.Starred) for t in target.elts):
                for t, v in zip(target.elts, value):
                    self.bind(t, v, f)
            else:
                if _scan_contains(value):
                    self.fail()
                for n in ast.walk(target):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                        f.set(n.id, _SCAN_UNKNOWN)
                    elif isinstance(n, (ast.Attribute, ast.Subscript)):
                        self.fail()
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            base = self.expr(target.value, f)
            if _scan_contains(base) or _scan_contains(value):
                self.fail()
            if isinstance(base, _ScanObject) and base.kind in ("argparse", "sys", "constructor"):
                self.fail()
        else:
            self.fail()

    def import_module(self, name: str) -> dict:
        if name in self.modules:
            return self.modules[name]
        parts = name.split(".")
        if not parts or parts[0] != "python" or not all(p.isidentifier() for p in parts):
            self.fail()
        root = BACKEND_ROOT.resolve()
        path = root.joinpath(*parts).with_suffix(".py")
        try:
            resolved = path.resolve()
            if root not in resolved.parents or not resolved.is_file():
                self.fail()
            tree = ast.parse(resolved.read_text(encoding="utf-8-sig"), filename=str(resolved))
        except (OSError, SyntaxError, ValueError):
            self.fail()
        # Only extract helper definitions; imported module initialization is not executed.
        module: dict = {"__name__": _ScanObject("imported_name")}
        self.modules[name] = module
        frame = _ScanFrame(module)
        for n in tree.body:
            if isinstance(n, ast.FunctionDef):
                self.stmt(n, frame) if not n.decorator_list else module.update({n.name: _SCAN_UNKNOWN})
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                self.do_import(n, frame)
        # A later top-level rebinding makes the exported name ambiguous.
        counts: dict[str, int] = {}
        for n in tree.body:
            for bound in _scan_bindings([n]):
                counts[bound] = counts.get(bound, 0) + 1
        for bound, count in counts.items():
            if count > 1:
                module[bound] = _SCAN_UNKNOWN
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
                continue
            for bound in _scan_bindings([n]):
                module[bound] = _SCAN_UNKNOWN
        return module

    def do_import(self, n: ast.Import | ast.ImportFrom, f: _ScanFrame) -> None:
        if isinstance(n, ast.Import):
            for alias in n.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "argparse":
                    f.set(bound, _ScanObject("argparse"))
                elif alias.name == "sys":
                    f.set(bound, _ScanObject("sys"))
                else:
                    f.set(bound, _SCAN_UNKNOWN)
            return
        for alias in n.names:
            if alias.name == "*":
                self.fail()
            bound = alias.asname or alias.name
            if n.level == 0 and n.module == "argparse" and alias.name == "ArgumentParser":
                f.set(bound, _ScanObject("constructor"))
            elif n.level == 0 and n.module and n.module.startswith("python."):
                f.set(bound, _ScanObject("import", (n.module, alias.name)))
            else:
                f.set(bound, _SCAN_UNKNOWN)

    def uncertain(self, n: ast.AST, f: _ScanFrame) -> None:
        """Skip an unresolved branch only if it cannot invalidate already known parsers."""
        nodes: list[ast.AST] = []

        def collect(x: ast.AST, top: bool = False) -> None:
            if not top and isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return
            nodes.append(x)
            for child in ast.iter_child_nodes(x):
                collect(child)

        collect(n, top=True)
        ignored: set[int] = set()
        for x in nodes:
            if isinstance(x, (ast.Return, ast.Raise, ast.Break, ast.Continue, ast.Global, ast.Nonlocal,
                              ast.Yield, ast.YieldFrom, ast.Await)):
                self.fail()
            if isinstance(x, (ast.Import, ast.ImportFrom)) and any(a.name == "*" for a in x.names):
                self.fail()
            if isinstance(x, ast.Call):
                fn = x.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    receiver = f.get(fn.value.id)
                    if isinstance(receiver, _ScanObject):
                        if fn.attr == "add_argument" and receiver.kind in (
                                "parser", "group", "subparser"):
                            # Conditional declarations are not guaranteed, so do not count them.
                            ignored.add(id(fn.value))
                        elif receiver.kind == "sys" and fn.attr == "exit":
                            self.fail()
                elif isinstance(fn, ast.Name):
                    callee = f.get(fn.id)
                    if isinstance(callee, _ScanObject) and callee.kind in ("function", "import", "exit"):
                        self.fail()
                    elif fn.id in ("exec", "eval", "globals", "setattr", "delattr"):
                        self.fail()
        for x in nodes:
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and id(x) not in ignored:
                value = f.get(x.id)
                if _scan_contains(value):
                    self.fail()
            if isinstance(x, (ast.Attribute, ast.Subscript)) and isinstance(x.ctx, (ast.Store, ast.Del)):
                base = x.value
                if isinstance(base, ast.Name):
                    value = f.get(base.id)
                    if isinstance(value, _ScanObject) and value.kind in ("argparse", "sys", "constructor"):
                        self.fail()
        # Deleted parser objects and writes to aliases are handled through the bindings below.
        if isinstance(n, ast.If):
            changed = _scan_bindings(n.body + n.orelse)
        else:
            changed = _scan_bindings([n])
        for name in changed:
            f.set(name, _SCAN_UNKNOWN)

    def stmt(self, n: ast.stmt, f: _ScanFrame) -> None:
        if isinstance(n, ast.Pass):
            return
        if isinstance(n, ast.Expr):
            self.expr(n.value, f)
            return
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            self.do_import(n, f)
            return
        if isinstance(n, ast.Assign):
            value = self.expr(n.value, f)
            for target in n.targets:
                self.bind(target, value, f)
            return
        if isinstance(n, ast.AnnAssign):
            if f.local is None or n.value is not None:
                value = self.expr(n.value, f) if n.value is not None else None
                if n.value is not None:
                    self.bind(n.target, value, f)
            return
        if isinstance(n, ast.AugAssign):
            value = self.expr(n.value, f)
            if _scan_contains(value):
                self.fail()
            self.bind(n.target, _SCAN_UNKNOWN, f)
            return
        if isinstance(n, ast.Delete):
            for target in n.targets:
                if isinstance(target, ast.Name):
                    f.set(target.id, _SCAN_UNKNOWN)
                else:
                    self.fail()
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in n.decorator_list:
                self.expr(d, f)
            defaults = [self.expr(d, f) for d in n.args.defaults]
            kwdefaults = {
                arg.arg: self.expr(d, f)
                for arg, d in zip(n.args.kwonlyargs, n.args.kw_defaults) if d is not None
            }
            if n.decorator_list or isinstance(n, ast.AsyncFunctionDef) or f.local is not None:
                # Decorators and closures are not resolved statically.
                f.set(n.name, _SCAN_UNKNOWN)
            else:
                f.set(n.name, _ScanObject("function", (n, defaults, kwdefaults), f.module))
            return
        if isinstance(n, ast.ClassDef):
            # Class bodies execute immediately. Refuse classes that touch parser-related objects.
            for part in list(n.decorator_list) + list(n.bases) + [k.value for k in n.keywords] + list(n.body):
                for x in ast.walk(part):
                    if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
                        value = f.get(x.id)
                        if _scan_contains(value) or (
                                isinstance(value, _ScanObject) and value.kind in ("function", "argparse", "constructor")):
                            self.fail()
            f.set(n.name, _SCAN_UNKNOWN)
            return
        if isinstance(n, ast.If):
            test = self.expr(n.test, f)
            if test is None or isinstance(test, (bool, int, float, str, bytes)):
                if test:
                    self.block(n.body, f)
                else:
                    self.block(n.orelse, f)
                return
            self.uncertain(n, f)
            return
        if isinstance(n, ast.Return):
            raise _ScanReturn(self.expr(n.value, f) if n.value is not None else None)
        if isinstance(n, ast.Raise):
            if n.exc is not None:
                value = self.expr(n.exc, f)
                if _scan_contains(value):
                    self.fail()
            self.fail()
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            self.fail()
        if isinstance(n, ast.Assert):
            test = self.expr(n.test, f)
            if isinstance(test, (bool, int, str)) and test:
                return
            self.fail()
        self.uncertain(n, f)

    def expr(self, n: ast.AST, f: _ScanFrame) -> Any:
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return f.get(n.id)
        if isinstance(n, ast.Attribute):
            base = self.expr(n.value, f)
            if isinstance(base, _ScanObject):
                if base.kind == "argparse" and n.attr == "ArgumentParser":
                    return _ScanObject("constructor")
                if base.kind == "sys":
                    if n.attr == "exit":
                        return _ScanObject("exit")
                    if n.attr == "argv":
                        return _ScanObject("argv")
                if base.kind in ("parser", "group", "subparsers", "subparser"):
                    return _ScanObject("method", (base, n.attr))
                if base.kind in ("argparse", "sys"):
                    return _SCAN_UNKNOWN
                if base.kind == "method":
                    self.fail()
            return _SCAN_UNKNOWN
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            values = [self.expr(e.value if isinstance(e, ast.Starred) else e, f) for e in n.elts]
            if isinstance(n, ast.Set):
                return tuple(values) if not _scan_contains(values) else self._escaped()
            return values
        if isinstance(n, ast.Dict):
            for key, value in zip(n.keys, n.values):
                k = self.expr(key, f) if key is not None else None
                v = self.expr(value, f)
                if _scan_contains(k) or _scan_contains(v):
                    self.fail()
            return _SCAN_UNKNOWN
        if isinstance(n, ast.Call):
            return self.call(n, f)
        if isinstance(n, ast.Compare):
            left = self.expr(n.left, f)
            if len(n.ops) == 1:
                right = self.expr(n.comparators[0], f)
                op = n.ops[0]
                if isinstance(left, _ScanObject) and left.kind == "main_name":
                    left = "__main__"
                if isinstance(right, _ScanObject) and right.kind == "main_name":
                    right = "__main__"
                literal = (str, int, float, bool, type(None))
                if isinstance(left, literal) and isinstance(right, literal):
                    try:
                        if isinstance(op, ast.Eq):
                            return left == right
                        if isinstance(op, ast.NotEq):
                            return left != right
                    except Exception:
                        pass
                if (isinstance(op, (ast.In, ast.NotIn)) and isinstance(left, literal)
                        and isinstance(right, list)
                        and all(isinstance(v, literal) for v in right)):
                    return (left in right) if isinstance(op, ast.In) else (left not in right)
                if _scan_contains(left) or _scan_contains(right):
                    self.fail()
                return _SCAN_UNKNOWN
            for comp in n.comparators:
                self.expr(comp, f)
            return _SCAN_UNKNOWN
        if isinstance(n, ast.UnaryOp):
            value = self.expr(n.operand, f)
            if isinstance(n.op, ast.Not):
                if value is None or isinstance(value, (bool, int, float, str, bytes)):
                    return not value
                return _SCAN_UNKNOWN
            if isinstance(value, (int, float)) and isinstance(n.op, (ast.USub, ast.UAdd)):
                return -value if isinstance(n.op, ast.USub) else +value
            return _SCAN_UNKNOWN
        if isinstance(n, ast.BoolOp):
            value: Any = _SCAN_UNKNOWN
            for i, part in enumerate(n.values):
                value = self.expr(part, f)
                known = value is None or isinstance(value, (bool, int, float, str, bytes))
                if known:
                    if isinstance(n.op, ast.And) and not value:
                        return value
                    if isinstance(n.op, ast.Or) and value:
                        return value
                    continue
                remaining = n.values[i + 1:]
                if remaining:
                    self.uncertain_expressions(remaining, f)
                return _SCAN_UNKNOWN
            return value
        if isinstance(n, ast.IfExp):
            test = self.expr(n.test, f)
            if test is None or isinstance(test, (bool, int, float, str, bytes)):
                return self.expr(n.body if test else n.orelse, f)
            self.uncertain_expressions([n.body, n.orelse], f)
            return _SCAN_UNKNOWN
        if isinstance(n, ast.NamedExpr):
            value = self.expr(n.value, f)
            self.bind(n.target, value, f)
            return value
        if isinstance(n, ast.Subscript):
            base = self.expr(n.value, f)
            index = self.expr(n.slice, f)
            if isinstance(base, _ScanObject) and base.kind == "argv":
                if (isinstance(n.slice, ast.Slice) and isinstance(n.slice.lower, ast.Constant)
                        and n.slice.lower.value == 1 and n.slice.upper is None and n.slice.step is None):
                    return _ScanObject("command_args")
                return _SCAN_UNKNOWN
            if _scan_contains(base) or _scan_contains(index):
                self.fail()
            return _SCAN_UNKNOWN
        if isinstance(n, ast.Slice):
            for part in (n.lower, n.upper, n.step):
                if part is not None:
                    self.expr(part, f)
            return _SCAN_UNKNOWN
        if isinstance(n, ast.Lambda):
            defaults = list(n.args.defaults) + [d for d in n.args.kw_defaults if d is not None]
            for d in defaults:
                self.expr(d, f)
            return _SCAN_UNKNOWN
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.uncertain_expressions([n], f)
            return _SCAN_UNKNOWN

        # Other expressions: evaluate children in order and forget the resulting value.
        if isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.Starred)):
            self.fail()
        for child in ast.iter_child_nodes(n):
            if isinstance(child, ast.expr):
                value = self.expr(child, f)
                if _scan_contains(value):
                    self.fail()
        return _SCAN_UNKNOWN

    def _escaped(self) -> Any:
        self.fail()

    def uncertain_expressions(self, nodes: list[ast.AST], f: _ScanFrame) -> None:
        wrapper = ast.If(test=ast.Constant(value=None),
                         body=[ast.Expr(value=n) for n in nodes], orelse=[])
        self.uncertain(wrapper, f)

    def call(self, n: ast.Call, f: _ScanFrame) -> Any:
        fn = self.expr(n.func, f)
        args: list[Any] = []
        unpacked = False
        for arg in n.args:
            if isinstance(arg, ast.Starred):
                unpacked = True
                args.append(self.expr(arg.value, f))
            else:
                args.append(self.expr(arg, f))
        kwargs: dict[str, Any] = {}
        for kw in n.keywords:
            value = self.expr(kw.value, f)
            if kw.arg is None:
                unpacked = True
                kwargs[f"**{len(kwargs)}"] = value
            else:
                kwargs[kw.arg] = value

        kind = fn.kind if isinstance(fn, _ScanObject) else ""
        values = args + list(kwargs.values())

        if kind == "constructor":
            if unpacked or args:
                self.fail()
            if "prefix_chars" in kwargs and kwargs["prefix_chars"] != "-":
                self.fail()
            if "parents" in kwargs:
                self.fail()
            return _ScanObject("parser", set())

        if kind == "method":
            receiver, method = fn.value
            owner = receiver.value if receiver.kind == "group" else receiver
            if method == "add_argument" and receiver.kind in ("parser", "group", "subparser"):
                if unpacked:
                    self.fail()
                options = [a for a in args if isinstance(a, str)]
                if (options and len(options) == len(args) and options[0].startswith("-")):
                    flags = {a for a in options if a.startswith("--") and len(a) > 2}
                    if receiver.kind in ("parser", "group"):
                        owner.value.update(flags)
                return _SCAN_UNKNOWN
            if method in ("add_argument_group", "add_mutually_exclusive_group") and receiver.kind in (
                    "parser", "group", "subparser"):
                if any(_scan_contains(v) for v in values):
                    self.fail()
                return _ScanObject("group", owner) if receiver.kind != "subparser" else receiver
            if method == "add_subparsers" and receiver.kind in ("parser", "subparser"):
                if any(_scan_contains(v) for v in values):
                    self.fail()
                return _ScanObject("subparsers")
            if method == "add_parser" and receiver.kind == "subparsers":
                if any(_scan_contains(v) for v in values):
                    self.fail()
                return _ScanObject("subparser", set())
            if method == "set_defaults" and receiver.kind in ("parser", "group"):
                if any(_scan_contains(v) for v in values):
                    self.fail()
                return None
            if method == "parse_args" and receiver.kind == "parser":
                if unpacked or len(args) > 1 or set(kwargs) - {"args"} or (args and kwargs):
                    self.fail()
                supplied = args[0] if args else kwargs.get("args")
                if supplied is not None and not (
                        isinstance(supplied, _ScanObject) and supplied.kind == "command_args"):
                    self.fail()
                raise _ScanStop(set(receiver.value))
            self.fail()

        imported = False
        if kind == "import":
            imported = True
            module_name, attr = fn.value
            module = self.import_module(module_name)
            fn = module.get(attr, _SCAN_UNKNOWN)
            kind = fn.kind if isinstance(fn, _ScanObject) else ""

        if kind == "function":
            if unpacked:
                self.fail()
            if not imported and not any(_scan_contains(v) for v in values) and self.is_auxiliary(fn):
                return _SCAN_UNKNOWN
            return self.invoke(fn, args, kwargs)

        if kind == "exit":
            self.fail()

        if any(_scan_contains(v) for v in values):
            self.fail()
        if isinstance(n.func, ast.Name) and n.func.id in ("exec", "eval", "globals", "setattr", "delattr", "locals", "vars"):
            self.fail()
        return _SCAN_UNKNOWN

    def is_auxiliary(self, fn: _ScanObject) -> bool:
        # A helper that cannot reach argparse or an existing parser only supplies values.
        seen: set[int] = set()

        def check(obj: _ScanObject) -> bool:
            node = obj.value[0]
            if id(node) in seen:
                return True
            seen.add(id(node))
            env = obj.env or {}
            for x in ast.walk(node):
                if isinstance(x, (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom)):
                    if isinstance(x, (ast.Global, ast.Nonlocal)):
                        return False
                    if isinstance(x, ast.Import) and any(a.name in ("argparse", "sys") for a in x.names):
                        return False
                    if isinstance(x, ast.ImportFrom) and (
                            x.module in ("argparse", "sys") or any(a.name == "*" for a in x.names)):
                        return False
                if isinstance(x, ast.Attribute) and x.attr in (
                        "add_argument", "parse_args", "parse_known_args", "ArgumentParser", "_actions"):
                    return False
                if isinstance(x, ast.Name):
                    if x.id in ("exec", "eval", "globals", "setattr", "delattr", "locals", "vars", "exit", "quit"):
                        return False
                    value = env.get(x.id, _SCAN_UNKNOWN)
                    if _scan_contains(value):
                        return False
                    if isinstance(value, _ScanObject):
                        if value.kind in ("argparse", "constructor", "exit", "import", "method"):
                            return False
                        if value.kind == "function" and not check(value):
                            return False
            return True

        return check(fn)

    def invoke(self, fn: _ScanObject, args: list[Any], kwargs: dict[str, Any]) -> Any:
        node, defaults, kwdefaults = fn.value
        if self.depth >= 20 or id(node) in self.active:
            self.fail()
        a = node.args
        if a.vararg or a.kwarg:
            self.fail()
        positional = list(a.posonlyargs) + list(a.args)
        if len(args) > len(positional):
            self.fail()

        local_names = _scan_bindings(node.body)
        for arg in positional + list(a.kwonlyargs):
            local_names.add(arg.arg)
        local = {name: _SCAN_UNKNOWN for name in local_names}
        bound: dict[str, Any] = {}
        if defaults:
            for arg, default in zip(positional[-len(defaults):], defaults):
                bound[arg.arg] = default
        bound.update(kwdefaults)
        for arg, value in zip(positional, args):
            bound[arg.arg] = value
        positional_only = {arg.arg for arg in a.posonlyargs}
        allowed = {arg.arg for arg in list(a.args) + list(a.kwonlyargs)}
        for name, value in kwargs.items():
            if name not in allowed or name in positional_only:
                self.fail()
            if name in [arg.arg for arg in positional[:len(args)]]:
                self.fail()
            bound[name] = value
        for name in [arg.arg for arg in positional + list(a.kwonlyargs)]:
            if name not in bound:
                self.fail()
        local.update(bound)

        # Generators do not execute when called. Closures over other functions are not modeled.
        stack: list[ast.AST] = list(node.body)
        while stack:
            x = stack.pop()
            if isinstance(x, (ast.Yield, ast.YieldFrom, ast.Await)):
                self.fail()
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            stack.extend(ast.iter_child_nodes(x))

        frame = _ScanFrame(fn.env if fn.env is not None else {}, local)
        self.depth += 1
        self.active.add(id(node))
        try:
            self.block(node.body, frame)
        except _ScanReturn as ret:
            return ret.value
        finally:
            self.depth -= 1
            self.active.remove(id(node))
        return None


def _entrypoint_parser_flags(tree: ast.Module) -> set[str]:
    try:
        return _ParserScan().run(tree)
    except (RecursionError, SyntaxError, ValueError, TypeError, AttributeError):
        return set()


def default_backend_checker(kind: str, argv: list[str]) -> str | None:
    """Return a failure detail, or None when the backend is available."""
    paths = {
        "lora": "python/train/lora_finetune.py",
        "rl": "python/run_vision.py",
        "resume": "scripts/unattended_train_runner.py",
    }
    rel = paths[kind]
    path = BACKEND_ROOT / rel
    try:
        if not path.is_file():
            return rel
        if kind != "rl":
            return None
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
    except (OSError, SyntaxError, ValueError, RecursionError):
        return f"{rel}: cannot read or parse backend"

    supported = _entrypoint_parser_flags(tree)

    # The generated supervisor command alternates option/value pairs, followed by
    # boolean flags. Skip values so a user-supplied name cannot be treated as a flag.
    flags: list[str] = []
    i = 3
    while i < len(argv):
        flag = argv[i]
        flags.append(flag)
        i += 1 if flag in ("--continuous-recording", "--auto-labeler") else 2
    missing = [flag for flag in flags if flag not in supported]
    if missing:
        return f"{rel}: missing flags: {', '.join(missing)}"
    return None


def _supervisor_argv(commands: list[dict]) -> list[str]:
    return next(cmd["argv"] for cmd in commands if cmd["name"] == "supervisor")


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------


def _read_text_bounded(path: Path, root: Path, warnings: list[str], label: str) -> str | None:
    if not path.exists() and not path.is_symlink():
        warnings.append(f"missing {label}")
        return None
    try:
        real = path.resolve()
    except OSError:
        warnings.append(f"unreadable {label}")
        return None
    if real != root and root not in real.parents:
        warnings.append(f"skipped {label}: symlink escapes runs root")
        return None
    if not real.is_file():
        warnings.append(f"skipped {label}: not a regular file")
        return None
    try:
        size = real.stat().st_size
        with open(real, "rb") as fh:
            data = fh.read(MAX_FILE_BYTES + 1)
    except OSError:
        warnings.append(f"unreadable {label}")
        return None
    if len(data) > MAX_FILE_BYTES or size > MAX_FILE_BYTES:
        warnings.append(f"truncated read of {label}: larger than limit")
        data = data[:MAX_FILE_BYTES]
    return data.decode("utf-8", errors="replace")


def _load_json_obj(path: Path, root: Path, warnings: list[str], label: str) -> dict | None:
    text = _read_text_bounded(path, root, warnings, label)
    if text is None:
        return None
    if not text.strip():
        warnings.append(f"empty {label}")
        return None
    try:
        obj = json.loads(text, parse_constant=_reject_constant)
        _check_finite(obj)
    except (ValueError, RecursionError, TrainerAppError):
        warnings.append(f"corrupt {label}")
        return None
    if not isinstance(obj, dict):
        warnings.append(f"corrupt {label}: expected JSON object")
        return None
    return obj


def _load_jsonl(path: Path, root: Path, warnings: list[str], label: str) -> tuple[list[dict], int]:
    text = _read_text_bounded(path, root, warnings, label)
    if text is None:
        return [], 0
    rows: list[dict] = []
    skipped = 0
    lines = text.split("\n")
    if not text.endswith("\n"):
        tail = lines.pop()
        if tail.strip():
            skipped += 1
            warnings.append(f"partial trailing line in {label}")
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_constant=_reject_constant)
            _check_finite(obj)
        except (ValueError, RecursionError, TrainerAppError):
            skipped += 1
            continue
        if not isinstance(obj, dict):
            skipped += 1
            continue
        rows.append(obj)
    if skipped:
        warnings.append(f"skipped {skipped} malformed lines in {label}")
    return rows, skipped


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _nonneg_int(v: Any) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return None
    return v


def _row_loss(row: Mapping[str, Any]) -> float | None:
    for key in ("loss", "train_loss"):
        f = _num(row.get(key))
        if f is not None:
            return f
    m = row.get("metrics")
    if isinstance(m, dict):
        for key in ("loss", "train_loss"):
            f = _num(m.get(key))
            if f is not None:
                return f
    return None


def _mistake_labels(row: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    lab = row.get("label")
    if isinstance(lab, str) and lab:
        out.append(lab)
    labs = row.get("labels")
    if isinstance(labs, list):
        out.extend(x for x in labs if isinstance(x, str) and x)
    if not out:
        for key in ("kind", "mistake", "category", "type"):
            v = row.get(key)
            if isinstance(v, str) and v:
                out.append(v)
                break
    return out


def _state_of(d: Mapping[str, Any] | None) -> str | None:
    if d is None:
        return None
    s = d.get("state")
    return s if isinstance(s, str) and s in VALID_STATES else None


def monitor_run_dir(
    runs_root: str | Path,
    run: Any,
    *,
    backend_checker: Callable[[str, list[str]], str | None] | None = None,
) -> dict:
    root = Path(runs_root).resolve()
    run_dir = resolve_under_root(root, run)
    if not run_dir.exists():
        raise TrainerAppError("run directory not found", status=404)
    if not run_dir.is_dir():
        raise TrainerAppError("run path is not a directory")
    warnings: list[str] = []
    status = _load_json_obj(run_dir / "status.json", root, warnings, "status.json")
    summary = _load_json_obj(run_dir / "run_summary.json", root, warnings, "run_summary.json")
    metrics, skipped_m = _load_jsonl(run_dir / "metrics.jsonl", root, warnings, "metrics.jsonl")
    mistakes, skipped_k = _load_jsonl(run_dir / "mistakes.jsonl", root, warnings, "mistakes.jsonl")

    state = _state_of(status) or _state_of(summary)
    step = 0
    epoch = 0
    for src, sk, ek in ((status, "step", "epoch"), (summary, "final_step", "final_epoch")):
        if src is not None:
            s = _nonneg_int(src.get(sk))
            e = _nonneg_int(src.get(ek))
            if s is not None:
                step = max(step, s)
            if e is not None:
                epoch = max(epoch, e)
    losses: list[float] = []
    for row in metrics:
        s = _nonneg_int(row.get("step"))
        e = _nonneg_int(row.get("epoch"))
        if s is not None:
            step = max(step, s)
        if e is not None:
            epoch = max(epoch, e)
        lv = _row_loss(row)
        if lv is not None:
            losses.append(lv)

    counts: dict[str, int] = {}
    for row in mistakes:
        for lab in _mistake_labels(row):
            counts[lab] = counts.get(lab, 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    mistake_count = len(mistakes)
    if not (run_dir / "mistakes.jsonl").exists():
        for src in (status, summary):
            if src is not None:
                c = _nonneg_int(src.get("mistakes_count"))
                if c is not None:
                    mistake_count = max(mistake_count, c)

    ckpt = None
    for src in (status, summary):
        if src is not None and isinstance(src.get("latest_checkpoint"), str):
            ckpt = src["latest_checkpoint"]
            break
    if ckpt is None:
        for row in metrics:
            if isinstance(row.get("checkpoint"), str):
                ckpt = row["checkpoint"]

    resume = [
        sys.executable, "scripts/unattended_train_runner.py", "launch",
        "--run-dir", str(run_dir), "--resume",
    ]
    checker = backend_checker if backend_checker is not None else default_backend_checker
    resume_reason = checker("resume", list(resume))
    return {
        "ok": True,
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "state": state,
        "step": step,
        "epoch": epoch,
        "loss_latest": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "metrics_rows": len(metrics),
        "mistake_count": mistake_count,
        "top_mistake_labels": [{"label": k, "count": v} for k, v in top],
        "last_checkpoint": ckpt,
        "skipped_metrics_lines": skipped_m,
        "skipped_mistakes_lines": skipped_k,
        "warnings": warnings,
        "resume_command": resume,
        "resume_available": resume_reason is None,
        "resume_unavailable_reason": resume_reason,
    }


def list_runs(runs_root: str | Path) -> dict:
    root = Path(runs_root).resolve()
    runs = []
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            try:
                real = child.resolve()
            except OSError:
                continue
            if real != root and root not in real.parents:
                continue
            if not real.is_dir():
                continue
            if not any((real / f).exists() for f in RUN_FILES):
                continue
            st = None
            step = None
            try:
                info = monitor_run_dir(root, child.name)
                st = info["state"]
                step = info["step"]
            except TrainerAppError:
                pass
            runs.append({"name": child.name, "state": st, "step": step})
    return {"ok": True, "runs": runs}


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


class TrainerApp:
    def __init__(
        self,
        workspace_root: str | Path,
        runs_root: str | Path,
        *,
        launcher: Callable[..., Any] | None = None,
        beamng_detector: Callable[[], bool] | None = None,
        backend_checker: Callable[[str, list[str]], str | None] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.runs_root = Path(runs_root).resolve()
        self.launcher = launcher if launcher is not None else default_launcher
        self.beamng_detector = beamng_detector if beamng_detector is not None else detect_live_beamng
        self.backend_checker = backend_checker if backend_checker is not None else default_backend_checker
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _backend_status(self, kind: str, argv: list[str]) -> dict:
        reason = self.backend_checker(kind, list(argv))
        return {"backend_ready": reason is None, "backend_reason": reason}

    def _require_backend(self, kind: str, argv: list[str]) -> dict:
        status = self._backend_status(kind, argv)
        if not status["backend_ready"]:
            raise BackendMissingError(status["backend_reason"])
        return status

    def _track(self, kind: str, argv: list[str], proc: Any) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {"job_id": job_id, "kind": kind, "argv": list(argv), "proc": proc}
        return job_id

    def _job_view(self, job: Mapping[str, Any]) -> dict:
        proc = job["proc"]
        rc = None
        try:
            rc = proc.poll()
        except Exception:
            rc = None
        return {
            "job_id": job["job_id"],
            "kind": job["kind"],
            "argv": list(job["argv"]),
            "pid": getattr(proc, "pid", None),
            "returncode": rc,
            "state": "running" if rc is None else "exited",
        }

    def job_status(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise TrainerAppError("job not found", status=404)
        out = self._job_view(job)
        out["ok"] = True
        return out

    def _jobs_of(self, kind: str) -> list[dict]:
        with self._lock:
            jobs = [j for j in self._jobs.values() if j["kind"] == kind]
        return [self._job_view(j) for j in jobs]

    def lora_preview(self, payload: Any) -> dict:
        cfg = validate_lora_config(payload, self.workspace_root)
        argv = build_lora_argv(cfg)
        return {
            **self._backend_status("lora", argv),
            "ok": True,
            "dry_run": True,
            "launched": False,
            "argv": argv,
            "estimated_vram_gb": cfg["estimated_vram_gb"],
            "max_vram_gb": cfg["max_vram_gb"],
            "config": cfg,
        }

    def lora_launch(self, payload: Any) -> dict:
        cfg = validate_lora_config(payload, self.workspace_root)
        argv = build_lora_argv(cfg)
        res = {
            "ok": True,
            "dry_run": cfg["dry_run"],
            "launched": False,
            "argv": argv,
            "estimated_vram_gb": cfg["estimated_vram_gb"],
            "max_vram_gb": cfg["max_vram_gb"],
            "job_id": None,
        }
        if cfg["dry_run"]:
            res.update(self._backend_status("lora", argv))
            return res
        res.update(self._require_backend("lora", argv))
        proc = self.launcher(list(argv))
        res["launched"] = True
        res["job_id"] = self._track("lora", argv, proc)
        return res

    def _live_beamng(self) -> tuple[bool, str | None]:
        try:
            live = self.beamng_detector()
        except Exception:
            return True, "BeamNG live detection failed; treating as live (fail-closed)"
        if not isinstance(live, bool):
            return True, "BeamNG live detection returned non-bool; treating as live (fail-closed)"
        return live, None

    def rl_preview(self, payload: Any) -> dict:
        cfg = validate_rl_config(payload)
        live, note = self._live_beamng()
        commands = build_rl_commands(cfg)
        return {
            **self._backend_status("rl", _supervisor_argv(commands)),
            "ok": True,
            "dry_run": True,
            "launched": False,
            "commands": commands,
            "config": cfg,
            "live_beamng_detected": live,
            "warning": note or ("live BeamNG session detected; launch will be attach-only" if live else None),
        }

    def rl_launch(self, payload: Any) -> dict:
        cfg = validate_rl_config(payload)
        commands = build_rl_commands(cfg)
        live, note = self._live_beamng()
        res = {
            "ok": True,
            "dry_run": cfg["dry_run"],
            "launched": False,
            "attach_only": False,
            "commands": commands,
            "live_beamng_detected": live,
            "warning": None,
            "job_ids": [],
        }
        supervisor = _supervisor_argv(commands)
        if live:
            res["attach_only"] = True
            res["warning"] = note or (
                "live BeamNG session detected; not killed and not relaunched (attach-only)"
            )
            res.update(self._backend_status("rl", supervisor))
            return res
        if cfg["dry_run"]:
            res.update(self._backend_status("rl", supervisor))
            return res
        res.update(self._require_backend("rl", supervisor))
        for cmd in commands:
            proc = self.launcher(list(cmd["argv"]))
            res["job_ids"].append(self._track("rl", cmd["argv"], proc))
        res["launched"] = True
        return res

    def rl_status(self) -> dict:
        live, note = self._live_beamng()
        return {
            "ok": True,
            "live_beamng_detected": live,
            "warning": note,
            "jobs": self._jobs_of("rl"),
            "lora_jobs": self._jobs_of("lora"),
        }

    def monitor_run(self, payload: Any) -> dict:
        payload = _require_dict(payload)
        if "run" not in payload:
            raise TrainerAppError("run is required")
        return monitor_run_dir(self.runs_root, payload["run"], backend_checker=self.backend_checker)

    def monitor_runs(self) -> dict:
        return list_runs(self.runs_root)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GVD Trainer</title>
<style>
body { background:#0b1018; color:#cfe8f5; font-family:Consolas,Menlo,monospace; margin:0; padding:16px; }
h1 { color:#66d9ff; font-size:20px; letter-spacing:2px; margin:0 0 12px 0; }
.grid { display:flex; flex-wrap:wrap; gap:12px; }
.panel { border:1px solid #66d9ff; border-radius:6px; padding:12px; flex:1 1 320px; background:#0e1622; }
.panel h2 { color:#66d9ff; font-size:15px; margin:0 0 8px 0; }
label { display:block; margin:4px 0; font-size:12px; }
input, select { background:#0b1018; color:#cfe8f5; border:1px solid #2a4a5e; padding:3px; }
button { background:#16323c; color:#66d9ff; border:1px solid #66d9ff; padding:4px 10px; margin:6px 4px 0 0; cursor:pointer; }
.out { white-space:pre-wrap; border-top:1px dashed #2a4a5e; margin-top:8px; padding-top:6px; font-size:12px; min-height:20px; }
.live { color:#ffcc55; }
button:disabled { opacity:0.45; cursor:not-allowed; }
</style>
</head>
<body>
<h1>GVD TRAINER</h1>
<div class="grid">
  <div class="panel">
    <h2>LoRA Fine-Tuning</h2>
    <label>dataset path <input id="lora_dataset" value="datasets"></label>
    <label>target <select id="lora_target"><option>driving_lora</option><option>rv_diffusion_lora</option></select></label>
    <label>rank <input id="lora_rank" value="8"></label>
    <label>alpha <input id="lora_alpha" value="16"></label>
    <label>lr <input id="lora_lr" value="0.0001"></label>
    <label>epochs <input id="lora_epochs" value="1"></label>
    <label>batch size <input id="lora_batch" value="1"></label>
    <label>dtype <input id="lora_dtype" value="fp32" readonly></label>
    <label>max VRAM GB <input id="lora_vram" value="11.0"></label>
    <button id="lora_preview">Preview (dry-run)</button>
    <button id="lora_launch">Launch</button>
    <div class="live" id="lora_backend"></div>
    <div class="out" id="lora_out"></div>
  </div>
  <div class="panel">
    <h2>Closed-Loop RL Session</h2>
    <label>map <input id="rl_map" value="west_coast_usa"></label>
    <label>scenario <input id="rl_scenario" value="default"></label>
    <label>run-up sec (&gt;= 15) <input id="rl_runup" value="15"></label>
    <label><input type="checkbox" id="rl_cont" checked> continuous recording</label>
    <label><input type="checkbox" id="rl_label" checked> auto-labeler</label>
    <label>BeamNG.tech version <input id="rl_ver" value="0.41" readonly></label>
    <button id="rl_preview">Preview (dry-run)</button>
    <button id="rl_launch">Launch</button>
    <div class="live" id="rl_backend"></div>
    <button id="rl_status">Status</button>
    <div class="out" id="rl_out"></div>
  </div>
  <div class="panel">
    <h2>Unattended Run Monitor</h2>
    <label>run <input id="mon_run" value=""></label>
    <button id="mon_load">Load run</button>
    <button id="mon_list">List runs</button>
    <div class="out" id="mon_out"></div>
  </div>
</div>
<script>
(function () {
  'use strict';
  function $(id) { return document.getElementById(id); }
  function el(tag, text, cls) {
    var n = document.createElement(tag);
    if (text !== undefined && text !== null) { n.textContent = String(text); }
    if (cls) { n.setAttribute('class', cls); }
    return n;
  }
  function show(id, lines) {
    var box = $(id);
    var nodes = [];
    for (var i = 0; i < lines.length; i++) {
      nodes.push(el('div', lines[i].text, lines[i].cls || ''));
    }
    box.replaceChildren.apply(box, nodes);
  }
  function fmt(v) { return (v === null || v === undefined) ? '--' : String(v); }
  function argvLine(a) { return Array.isArray(a) ? a.join(' ') : fmt(a); }
  function num(id) { var s = $(id).value.trim(); if (s === '') { return null; } var n = Number(s); return isFinite(n) ? n : s; }
  function post(url, body) {
    return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
      .then(function (r) { return r.json(); });
  }
  function get(url) { return fetch(url).then(function (r) { return r.json(); }); }
  function fail(id) { return function () { show(id, [{text: 'error: request failed'}]); }; }
  function errLines(j) {
    var text = 'error: ' + fmt(j && j.error);
    if (j && j.detail) { text += ': ' + fmt(j.detail); }
    return [{text: text}];
  }
  function backendState(kind, j) {
    if (!j) { return; }
    var missing = j.backend_ready === false || j.error === 'backend_missing';
    if (!missing && j.backend_ready !== true) { return; }
    $(kind + '_launch').disabled = missing;
    var reason = j.error === 'backend_missing' ? j.detail : j.backend_reason;
    $(kind + '_backend').textContent = missing ? 'Launch unavailable: backend missing or incompatible: ' + fmt(reason) : '';
  }
  function loraBody(dry) {
    return {dataset_path: $('lora_dataset').value, target: $('lora_target').value,
      rank: num('lora_rank'), alpha: num('lora_alpha'), lr: num('lora_lr'),
      epochs: num('lora_epochs'), batch_size: num('lora_batch'), dtype: 'fp32',
      max_vram_gb: num('lora_vram'), dry_run: dry};
  }
  function loraLines(j) {
    if (!j || j.ok !== true) { return errLines(j); }
    var lines = [{text: 'estimated VRAM: ' + fmt(j.estimated_vram_gb) + ' GB (max ' + fmt(j.max_vram_gb) + ' GB)'}];
    lines.push({text: 'dry_run: ' + fmt(j.dry_run) + '  launched: ' + fmt(j.launched)});
    if (j.job_id) { lines.push({text: 'job: ' + fmt(j.job_id)}); }
    lines.push({text: argvLine(j.argv)});
    return lines;
  }
  $('lora_preview').addEventListener('click', function () {
    post('/api/lora/preview', loraBody(true)).then(function (j) { backendState('lora', j); show('lora_out', loraLines(j)); }, fail('lora_out'));
  });
  $('lora_launch').addEventListener('click', function () {
    if ($('lora_launch').disabled) { return; }
    post('/api/lora/launch', loraBody(false)).then(function (j) { backendState('lora', j); show('lora_out', loraLines(j)); }, fail('lora_out'));
  });
  function rlBody(dry) {
    return {map_name: $('rl_map').value, scenario: $('rl_scenario').value, runup_sec: num('rl_runup'),
      continuous_recording: $('rl_cont').checked, auto_labeler: $('rl_label').checked,
      beamng_version: '0.41', dry_run: dry};
  }
  function rlLines(j) {
    if (!j || j.ok !== true) { return errLines(j); }
    var lines = [];
    lines.push({text: 'live BeamNG detected: ' + fmt(j.live_beamng_detected), cls: j.live_beamng_detected ? 'live' : ''});
    if (j.warning) { lines.push({text: 'warning: ' + fmt(j.warning), cls: 'live'}); }
    if (j.launched !== undefined) { lines.push({text: 'dry_run: ' + fmt(j.dry_run) + '  launched: ' + fmt(j.launched)}); }
    var cmds = Array.isArray(j.commands) ? j.commands : [];
    for (var i = 0; i < cmds.length; i++) { lines.push({text: fmt(cmds[i].name) + ': ' + argvLine(cmds[i].argv)}); }
    var jobs = Array.isArray(j.jobs) ? j.jobs : [];
    for (var k = 0; k < jobs.length; k++) { lines.push({text: 'job ' + fmt(jobs[k].job_id) + ' ' + fmt(jobs[k].state)}); }
    return lines;
  }
  $('rl_preview').addEventListener('click', function () {
    post('/api/rl/preview', rlBody(true)).then(function (j) { backendState('rl', j); show('rl_out', rlLines(j)); }, fail('rl_out'));
  });
  $('rl_launch').addEventListener('click', function () {
    if ($('rl_launch').disabled) { return; }
    post('/api/rl/launch', rlBody(false)).then(function (j) { backendState('rl', j); show('rl_out', rlLines(j)); }, fail('rl_out'));
  });
  $('rl_status').addEventListener('click', function () {
    get('/api/rl/status').then(function (j) { show('rl_out', rlLines(j)); }, fail('rl_out'));
  });
  function monLines(j) {
    if (!j || j.ok !== true) { return errLines(j); }
    if (Array.isArray(j.runs)) {
      var ls = [{text: 'runs: ' + j.runs.length}];
      for (var i = 0; i < j.runs.length; i++) { ls.push({text: fmt(j.runs[i].name) + '  ' + fmt(j.runs[i].state) + '  step ' + fmt(j.runs[i].step)}); }
      return ls;
    }
    var lines = [
      {text: 'state: ' + fmt(j.state), cls: 'live'},
      {text: 'step: ' + fmt(j.step) + '  epoch: ' + fmt(j.epoch)},
      {text: 'loss latest: ' + fmt(j.loss_latest) + '  min: ' + fmt(j.loss_min)},
      {text: 'mistakes: ' + fmt(j.mistake_count)},
      {text: 'last checkpoint: ' + fmt(j.last_checkpoint)}
    ];
    var top = Array.isArray(j.top_mistake_labels) ? j.top_mistake_labels : [];
    for (var t = 0; t < top.length; t++) { lines.push({text: '  ' + fmt(top[t].label) + ' x' + fmt(top[t].count)}); }
    var ws = Array.isArray(j.warnings) ? j.warnings : [];
    for (var w = 0; w < ws.length; w++) { lines.push({text: 'warning: ' + fmt(ws[w])}); }
    if (j.resume_available === false) {
      lines.push({text: 'resume: unavailable: ' + fmt(j.resume_unavailable_reason), cls: 'live'});
    } else {
      lines.push({text: 'resume: ' + argvLine(j.resume_command)});
    }
    return lines;
  }
  $('mon_load').addEventListener('click', function () {
    post('/api/monitor/run', {run: $('mon_run').value}).then(function (j) { show('mon_out', monLines(j)); }, fail('mon_out'));
  });
  $('mon_list').addEventListener('click', function () {
    get('/api/monitor/runs').then(function (j) { show('mon_out', monLines(j)); }, fail('mon_out'));
  });
})();
</script>
</body>
</html>
"""


def build_trainer_html(app: "TrainerApp | None" = None) -> str:
    page = _HTML
    if app is None:
        return page
    rl_cfg = validate_rl_config({"map_name": "west_coast_usa"})
    statuses = {
        "lora": app._backend_status("lora", [sys.executable, "-m", "python.train.lora_finetune"]),
        "rl": app._backend_status("rl", _supervisor_argv(build_rl_commands(rl_cfg))),
    }
    for kind, status in statuses.items():
        if not status["backend_ready"]:
            message = "Launch unavailable: backend missing or incompatible: " + str(status["backend_reason"])
            safe = html.escape(message, quote=True).encode("ascii", "xmlcharrefreplace").decode("ascii")
            page = page.replace(f'<button id="{kind}_launch">', f'<button id="{kind}_launch" disabled>')
            page = page.replace(f'<div class="live" id="{kind}_backend"></div>',
                                f'<div class="live" id="{kind}_backend">{safe}</div>')
    return page


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


def _host_header_ok(value: str | None) -> bool:
    if value is None:
        return True
    v = value.strip().lower()
    if v.startswith("["):
        end = v.find("]")
        if end < 0:
            return False
        host = v[1:end]
    elif v.count(":") == 1:
        host = v.split(":", 1)[0]
    else:
        host = v
    return host in LOOPBACK_HOSTS


class _V6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class TrainerServer:
    def __init__(self, app: TrainerApp, host: str = "127.0.0.1", port: int = 8770) -> None:
        self.app = app
        self._host = validate_bind_host(host)
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise TrainerAppError("port must be an integer in 0..65535")
        self._port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self._port
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        h = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{h}:{self.port}"

    def _make_handler(self):
        app = self.app

        class Handler(BaseHTTPRequestHandler):
            server_version = "GVDTrainerUI/1"
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, status: int, ctype: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
                )
                if self.close_connection:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, payload: Any) -> None:
                self._send(status, "application/json; charset=utf-8", dumps_strict_json(payload).encode("utf-8"))

            def _error(self, exc: TrainerAppError) -> None:
                if isinstance(exc, BackendMissingError):
                    self._json(exc.status, {"ok": False, "error": "backend_missing", "detail": exc.detail})
                    return
                self._json(exc.status, {"ok": False, "error": str(exc)})

            def _guard(self) -> tuple[str, dict] | None:
                if not _host_header_ok(self.headers.get("Host")):
                    self.close_connection = True
                    self._json(403, {"ok": False, "error": "Host header must be loopback"})
                    return None
                split = urllib.parse.urlsplit(self.path)
                try:
                    path = check_url_path(split.path)
                except TrainerAppError as exc:
                    self.close_connection = True
                    self._error(exc)
                    return None
                qs = urllib.parse.parse_qs(split.query, keep_blank_values=True)
                return path, qs

            def _read_json_body(self) -> Any:
                if self.headers.get("Transfer-Encoding"):
                    self.close_connection = True
                    raise TrainerAppError("chunked transfer encoding not supported")
                cl = self.headers.get("Content-Length")
                if cl is None:
                    return {}
                cl = cl.strip()
                if not cl.isdigit():
                    self.close_connection = True
                    raise TrainerAppError("invalid Content-Length")
                n = int(cl)
                if n > MAX_BODY_BYTES:
                    self.close_connection = True
                    raise TrainerAppError("request body too large", status=413)
                data = self.rfile.read(n) if n else b""
                if len(data) != n:
                    self.close_connection = True
                    raise TrainerAppError("truncated request body")
                if not data.strip():
                    return {}
                obj = loads_strict_json(data)
                if not isinstance(obj, dict):
                    raise TrainerAppError("request JSON must be an object")
                return obj

            def do_GET(self) -> None:
                g = self._guard()
                if g is None:
                    return
                path, qs = g
                try:
                    if path in ("/", "/index.html"):
                        self._send(200, "text/html; charset=utf-8", build_trainer_html(app).encode("utf-8"))
                        return
                    if path == "/api/health":
                        self._json(200, {"ok": True, "app": "gvd_trainer_ui", "schema_version": SCHEMA_VERSION})
                        return
                    if path == "/api/rl/status":
                        self._json(200, app.rl_status())
                        return
                    if path == "/api/monitor/runs":
                        self._json(200, app.monitor_runs())
                        return
                    if path == "/api/monitor/run":
                        vals = qs.get("run")
                        if not vals:
                            raise TrainerAppError("run query parameter is required")
                        self._json(200, app.monitor_run({"run": vals[0]}))
                        return
                    if path.startswith("/api/jobs/"):
                        self._json(200, app.job_status(path[len("/api/jobs/"):]))
                        return
                    if path in ("/api/lora/preview", "/api/lora/launch", "/api/rl/preview", "/api/rl/launch"):
                        self._json(405, {"ok": False, "error": "method not allowed"})
                        return
                    self._json(404, {"ok": False, "error": "not found"})
                except TrainerAppError as exc:
                    self._error(exc)
                except Exception:
                    self._json(500, {"ok": False, "error": "internal error"})

            def do_POST(self) -> None:
                g = self._guard()
                if g is None:
                    return
                path, _qs = g
                routes = {
                    "/api/lora/preview": app.lora_preview,
                    "/api/lora/launch": app.lora_launch,
                    "/api/rl/preview": app.rl_preview,
                    "/api/rl/launch": app.rl_launch,
                    "/api/monitor/run": app.monitor_run,
                }
                try:
                    ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if ctype != "application/json":
                        self.close_connection = True
                        raise TrainerAppError("POST requires Content-Type application/json", status=415)
                    origin = self.headers.get("Origin")
                    host = self.headers.get("Host")
                    fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                    if ((origin is not None and (host is None or origin.lower() != "http://" + host.strip().lower()))
                            or fetch_site not in ("", "same-origin", "none")):
                        self.close_connection = True
                        raise TrainerAppError("cross-origin POST rejected", status=403)
                    body = self._read_json_body()
                    fn = routes.get(path)
                    if fn is None:
                        if path in ("/api/rl/status", "/api/monitor/runs", "/api/health", "/"):
                            self._json(405, {"ok": False, "error": "method not allowed"})
                        else:
                            self._json(404, {"ok": False, "error": "not found"})
                        return
                    self._json(200, fn(body))
                except TrainerAppError as exc:
                    self._error(exc)
                except Exception:
                    self._json(500, {"ok": False, "error": "internal error"})

        return Handler

    def start(self) -> "TrainerServer":
        if self._httpd is not None:
            return self
        host = "127.0.0.1" if self._host == "localhost" else self._host
        cls = _V6ThreadingHTTPServer if ":" in host else ThreadingHTTPServer
        self._httpd = cls((host, self._port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.start()
        assert self._thread is not None
        try:
            while self._thread.is_alive():
                self._thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "TrainerServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()
