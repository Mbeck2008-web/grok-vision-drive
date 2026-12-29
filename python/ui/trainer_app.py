"""Standalone GVD Trainer UI app: local loopback HTTP + JSON API + single-page UI.

Three workflows, separate from the Supervisor UI:
1. LoRA fine-tuning config, deterministic GTX 1080 Ti FP32 VRAM guard, dry-run preview, managed launch.
2. Closed-loop RL session launcher (BeamNG.tech 0.41 + Supervisor). Never kills or relaunches over a
   live BeamNG session; there is no kill endpoint.
3. Unattended run monitor reading status.json, run_summary.json, metrics.jsonl, mistakes.jsonl
   (tolerant of missing / empty / partial / truncated files).

Pure Python stdlib. No torch, cv2, numpy, or beamngpy imports. Dry-run is the default for launches.
Subprocesses are spawned with explicit argv lists and shell=False.

GVD backend validation contract: RL and LoRA backends are ready only if they implement
--gvd-validate-only. Validation runs the launch command with that one flag inserted after
the module name or script path (same interpreter, cwd, environment and script), with
GVD_VALIDATE_FD (an inherited pipe fd) and GVD_VALIDATE_NONCE (fresh random) in the child
environment. The backend must run its full parser and post-parse checks, write exactly
"GVD_VALIDATE_OK <nonce>" to that fd, and exit 0 before any side effect. Anything else
(nonzero exit, missing or wrong nonce, OK only on stdout/stderr, timeout, unknown flag)
is 409 backend_missing and nothing is spawned. See the section comment below.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import tempfile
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
        argv,
        shell=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


# ---------------------------------------------------------------------------
# Backend availability: explicit --gvd-validate-only contract.
#
# GVD backend validation contract
# -------------------------------
# The UI validates a backend by running the launch command with one extra flag:
#     launch:   [python, -m, MODULE, *args]        (or [python, script, *args])
#     validate: [python, -m, MODULE, --gvd-validate-only, *args]
# The validated and launched argv differ by exactly the token
# "--gvd-validate-only", inserted right after the module name or script path.
# Interpreter, cwd, environment and script are the same as the live launch.
# The child environment also carries GVD_VALIDATE_FD and GVD_VALIDATE_NONCE (fresh
# random hex for this check). On POSIX, GVD_VALIDATE_FD is a pipe fd inherited via
# pass_fds. On Windows it is a pipe handle inherited through STARTUPINFO handle_list;
# the backend converts it with msvcrt.open_osfhandle(handle, 0).
# A backend that implements the contract must:
#   1. accept --gvd-validate-only,
#   2. run its full parser and every post-parse argument check,
#   3. write "GVD_VALIDATE_OK <nonce>\n" to the fd in GVD_VALIDATE_FD,
#   4. read "GVD_VALIDATE_ACK <nonce>" from stdin (bounded wait), then write
#      "GVD_VALIDATE_ACKED <nonce>\n" to the same fd and exit 0 before any side effect.
# The UI accepts the OK only if poll() still reports the started process alive right
# after the OK was read; it then sends the ack. Ready requires OK, a passed alive
# check, the ack sent, the confirmation line, EOF, and exit code 0. Anything else is 409 backend_missing:
# nonzero exit, missing/wrong/extra pipe data, OK only on stdout/stderr, timeout,
# or a backend that does not know the flag (argparse exits 2).
# A backend runs in-process with the user's rights, so a hostile backend can
# always lie. The nonce and private pipe only stop accidental or naive forgery
# (for example printing an OK line to stdout).
# ---------------------------------------------------------------------------

VALIDATE_FLAG = "--gvd-validate-only"
VALIDATE_OK_PREFIX = "GVD_VALIDATE_OK "
VALIDATE_ACK_PREFIX = "GVD_VALIDATE_ACK "
VALIDATE_ACKED_PREFIX = "GVD_VALIDATE_ACKED "
VALIDATE_FD_ENV = "GVD_VALIDATE_FD"
VALIDATE_NONCE_ENV = "GVD_VALIDATE_NONCE"
VALIDATE_TIMEOUT = 20.0
DRY_PARSE_TIMEOUT = VALIDATE_TIMEOUT  # kept as an alias for existing callers
MAX_BACKEND_ARG_BYTES = 8192
MAX_BACKEND_ARGV_BYTES = 65536
MAX_VALIDATE_PIPE_BYTES = 4096
_LOG = logging.getLogger(__name__)
_SCRIPT_PIN = threading.local()


def _short_reason(value: Any, limit: int = 500) -> str:
    return " ".join(str(value).split())[:limit]


def _script_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_command(argv: list[str]) -> list[str]:
    """Return the launch argv with VALIDATE_FLAG inserted after the module or script."""
    cut = 3 if len(argv) >= 2 and argv[1] == "-m" else 2
    return list(argv[:cut]) + [VALIDATE_FLAG] + list(argv[cut:])


def _argv_input_error(argv: Any) -> str | None:
    if not isinstance(argv, list) or len(argv) < 2:
        return "invalid launch argv"
    total = 0
    for arg in argv:
        if not isinstance(arg, str):
            return "invalid launch argv: every argument must be a string"
        if "\x00" in arg:
            return "invalid launch argv: argument contains NUL"
        try:
            size = len(os.fsencode(arg))
        except (UnicodeError, ValueError):
            return "invalid launch argv: argument cannot be encoded"
        if size > MAX_BACKEND_ARG_BYTES:
            return f"invalid launch argv: argument longer than {MAX_BACKEND_ARG_BYTES} bytes"
        total += size + 1
    if total > MAX_BACKEND_ARGV_BYTES:
        return f"invalid launch argv: total argv longer than {MAX_BACKEND_ARGV_BYTES} bytes"
    return None


def _module_origin(module: str, cwd: str, env: Mapping[str, str]) -> str | None:
    import importlib.machinery
    search: list[str] = []
    pypath = env.get("PYTHONPATH")
    # python -m puts the working directory first, then the PYTHONPATH entries.
    if not env.get("PYTHONSAFEPATH"):
        search.append(cwd)
    if pypath and not env.get("PYTHONSAFEPATH"):
        search.extend(p for p in pypath.split(os.pathsep))
    parts = module.split(".")
    origin = None
    for i in range(len(parts)):
        spec = importlib.machinery.PathFinder.find_spec(".".join(parts[: i + 1]), search)
        if spec is None:
            return None
        if i == len(parts) - 1:
            origin = spec.origin
        else:
            if spec.submodule_search_locations is None:
                return None
            search = list(spec.submodule_search_locations)
    return origin


def _validation_is_windows() -> bool:
    return os.name == "nt"


def _make_pipe_reader(fd: int):
    """Return a nonblocking read function: bytes, b"" at EOF, or None if nothing is available."""
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        peek = kernel32.PeekNamedPipe
        peek.argtypes = [
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(wintypes.DWORD),
        ]
        peek.restype = wintypes.BOOL
        handle = msvcrt.get_osfhandle(fd)

        def read_windows():
            available = wintypes.DWORD(0)
            if not peek(handle, None, 0, None, ctypes.byref(available), None):
                error = ctypes.get_last_error()
                if error in (109, 233):  # ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED
                    return b""
                raise ctypes.WinError(error)
            if available.value:
                return os.read(fd, min(65536, available.value))
            return None
        return read_windows

    os.set_blocking(fd, False)

    def read_posix():
        try:
            return os.read(fd, 65536)
        except BlockingIOError:
            return None
    return read_posix


def _collect_validation_pipe_threaded(proc, command, read_fd: int, deadline: float,
                                      timeout: float, nonce: str, ack_fd: int) -> tuple[bytes, dict]:
    """Read the validation pipe in a thread and run the OK -> alive check -> ack handshake.

    Returns (pipe_bytes, info). info["late_ok"] is set when a complete valid OK line was
    read but poll() already reported the started process exited. info["ack_sent"] is set
    when the process was still alive and the ack was written to its stdin. info["ack_error"]
    holds a reason if writing or closing the ack failed. Chunks are never classified by an
    observed-exit flag. Raises TimeoutExpired if EOF or the exit misses the deadline.
    """
    owned_fd = os.dup(read_fd)
    try:
        read_available = _make_pipe_reader(owned_fd)
    except BaseException:
        os.close(owned_fd)
        raise

    cond = threading.Condition()
    stop = threading.Event()
    chunks: list[bytes] = []
    state: dict[str, Any] = {"eof": False, "error": None, "size": 0}

    def reader() -> None:
        interval = 0.002
        try:
            while not stop.is_set():
                # Read outside the condition lock. If a Windows pipe read blocks, the
                # collector can still enforce its deadline.
                batch = []
                saw_eof = False
                while not stop.is_set():
                    data = read_available()
                    if data is None:
                        break
                    if not data:
                        saw_eof = True
                        break
                    batch.append(data)
                    if sum(len(item) for item in batch) > MAX_VALIDATE_PIPE_BYTES:
                        break
                    with cond:
                        if state["size"] + sum(len(item) for item in batch) > MAX_VALIDATE_PIPE_BYTES:
                            break
                with cond:
                    previous = state["size"]
                    if not state["eof"]:
                        for item in batch:
                            chunks.append(item)
                            state["size"] += len(item)
                        if saw_eof:
                            state["eof"] = True
                    finished = state["eof"] or state["size"] > MAX_VALIDATE_PIPE_BYTES
                    changed = state["size"] != previous
                    if finished or changed:
                        cond.notify_all()
                if finished:
                    return
                interval = 0.002 if changed else min(interval * 2, 0.01)
                stop.wait(interval)
        except BaseException as exc:
            with cond:
                state["error"] = exc
                cond.notify_all()
        finally:
            os.close(owned_fd)

    thread = threading.Thread(target=reader, name="gvd-validate-pipe-reader", daemon=True)
    try:
        thread.start()
    except BaseException:
        os.close(owned_fd)
        raise
    expected_ok = (VALIDATE_OK_PREFIX + nonce).encode("ascii")
    info: dict[str, Any] = {"late_ok": False, "ack_sent": False, "ack_error": None, "decided": False, "ack_writer": None}
    ack_writer = None
    completed = False
    exited = False
    try:
        while True:
            with cond:
                if state["error"] is not None:
                    raise state["error"]
                data = b"".join(chunks)
                eof = state["eof"]
                oversized = state["size"] > MAX_VALIDATE_PIPE_BYTES
            if not info["decided"] and _complete_ok_seen(data, expected_ok, eof):
                info["decided"] = True
                # Ordering proof: the OK bytes were read before this liveness check, so if
                # poll() still reports the process alive, the OK was written before it exited.
                if proc.poll() is None:
                    info["ack_error"], ack_writer = _send_validation_ack(ack_fd, nonce)
                    ack_fd = -1
                    info["ack_sent"] = info["ack_error"] is None
                    info["ack_writer"] = ack_writer
                else:
                    info["late_ok"] = True
            if eof or oversized:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            with cond:
                cond.wait(min(remaining, 0.02))
        if not exited:
            remaining = deadline - time.monotonic()
            proc.wait(timeout=max(0.0, remaining))
            exited = True
        with cond:
            pipe = b"".join(chunks)
        completed = True
        return pipe, info
    finally:
        stop.set()
        writer = info.get("ack_writer")
        if writer is not None and writer.is_alive():
            if proc.poll() is None:
                try:
                    proc.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            _cancel_blocked_io(writer)
            writer.join(timeout=2.0)
        if os.name == "nt":
            # One 1 s cleanup budget in total: cancel blocked Windows I/O halfway through.
            cleanup_end = time.monotonic() + 1.0
            thread.join(timeout=0.5)
            if thread.is_alive():
                if proc.poll() is None:
                    try:
                        proc.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))
                    except OSError:
                        pass
                _cancel_blocked_io(thread)
                thread.join(timeout=max(0.0, cleanup_end - time.monotonic()))
        else:
            thread.join(timeout=1.0)
        if ack_fd >= 0:
            try:
                os.close(ack_fd)
            except OSError:
                pass
        if thread.is_alive() and completed:
            raise subprocess.TimeoutExpired(command, timeout)


def _complete_ok_seen(data: bytes, expected_ok: bytes, eof: bool) -> bool:
    """True once the first pipe line is the exact OK line (terminated, or complete at EOF)."""
    nl = data.find(b"\n")
    if nl >= 0:
        line = data[:nl]
        if line.endswith(b"\r"):
            line = line[:-1]
        return line == expected_ok
    if eof:
        return data == expected_ok
    return data.startswith(expected_ok) and len(data) > len(expected_ok) and not data.startswith(expected_ok + b"\r")


def _cancel_blocked_io(thread: threading.Thread) -> None:
    """Ask Windows to cancel a synchronous pipe read/write blocked in thread."""
    if os.name != "nt" or thread is None or not thread.is_alive():
        return
    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        from ctypes import wintypes
        tid = getattr(thread, "native_id", None)
        if not tid:
            return
        kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenThread.restype = wintypes.HANDLE
        kernel32.CancelSynchronousIo.argtypes = [wintypes.HANDLE]
        kernel32.CancelSynchronousIo.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenThread(0x0001, False, int(tid))  # THREAD_TERMINATE
        if not handle:
            return
        try:
            kernel32.CancelSynchronousIo(handle)
        finally:
            kernel32.CloseHandle(handle)
    except (AttributeError, OSError, ValueError):
        return


def _send_validation_ack(ack_fd: int, nonce: str) -> tuple[str | None, threading.Thread | None]:
    """Write the ack line from a daemon thread and close the pipe.

    Never changes the pipe to non-blocking: Windows anonymous pipes do not support that.
    A tiny blocking write fits in the pipe buffer. Returns (error reason or None, writer thread).
    If the join deadline expires, the caller kills the backend so the blocked write fails,
    then joins the writer.
    """
    payload = (VALIDATE_ACK_PREFIX + nonce + "\n").encode("ascii")
    result: dict[str, Any] = {"error": None}

    def writer() -> None:
        error = None
        try:
            view = memoryview(payload)
            while view:
                written = os.write(ack_fd, view)
                if written <= 0:
                    error = "backend validation could not send the ack: write returned no bytes"
                    break
                view = view[written:]
        except OSError as exc:
            error = f"backend validation could not send the ack: {type(exc).__name__}: {exc}"
        try:
            os.close(ack_fd)
        except OSError as exc:
            if error is None:
                error = f"backend validation could not close the ack pipe: {type(exc).__name__}: {exc}"
        result["error"] = error

    thread = threading.Thread(target=writer, name="gvd-validate-ack-writer", daemon=True)
    thread.start()
    thread.join(2.0)
    if thread.is_alive():
        return "backend validation ack write timed out", thread
    return result["error"], thread


def _run_validate_child(command: list[str], *, env: dict, cwd: str, timeout: float,
                        pass_fds: tuple[int, ...], read_fd: int,
                        release_write_fd, nonce: str) -> tuple[int | None, bytes, bytes, bytes, dict]:
    """Run the validation child with the ack handshake.

    Returns (rc, stdout, stderr, pipe_bytes, info). The child's stdin is a pipe owned by the
    UI. The parent's copy of the validation write end is closed right after spawn. Raises
    TimeoutExpired if EOF or the exit misses the deadline.
    """
    deadline = time.monotonic() + float(timeout)
    ack_r, ack_w = os.pipe()
    try:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            windows = _validation_is_windows()
            spawn: dict[str, Any] = dict(
                stdin=ack_r,
                stdout=out,
                stderr=err,
                cwd=cwd,
                env=env,
                shell=False,
                close_fds=True,
            )
            try:
                if windows:
                    import msvcrt
                    handle = msvcrt.get_osfhandle(pass_fds[0])
                    spawn["startupinfo"] = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})
                    spawn["env"] = dict(env)
                    spawn["env"][VALIDATE_FD_ENV] = str(handle)
                    try:
                        os.set_handle_inheritable(handle, True)
                        proc = subprocess.Popen(command, **spawn)
                    finally:
                        os.set_handle_inheritable(handle, False)
                else:
                    spawn["pass_fds"] = pass_fds
                    proc = subprocess.Popen(command, **spawn)
            except BaseException:
                os.close(ack_w)
                ack_w = -1
                raise
            finally:
                os.close(ack_r)
                ack_r = -1
            release_write_fd()
            try:
                pipe, info = _collect_validation_pipe_threaded(
                    proc, command, read_fd, deadline, timeout, nonce, ack_w)
                ack_w = -1
            except BaseException:
                if proc.poll() is None:
                    proc.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))
                proc.wait()
                raise
            code = proc.returncode
            out.seek(0)
            stdout = out.read(8192)
            err.seek(0, os.SEEK_END)
            size = err.tell()
            err.seek(max(0, size - 8192))
            stderr = err.read(8192)
            return code, stdout, stderr, pipe, info
    finally:
        for fd in (ack_r, ack_w):
            if fd is not None and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _validation_pipe_lines(pipe: bytes) -> list[bytes]:
    """Split pipe data into lines. LF and CRLF terminate a line; a bare CR does not."""
    if not pipe:
        return []
    parts = pipe.split(b"\n")
    if parts[-1] == b"":
        parts.pop()
    return [part[:-1] if part.endswith(b"\r") else part for part in parts]


def _unrecognized_arguments(err_text: str) -> list[str] | None:
    """Tokens listed after argparse's 'unrecognized arguments:' on that line, or None."""
    marker = "unrecognized arguments:"
    if marker not in err_text:
        return None
    rest = err_text.rsplit(marker, 1)[1].splitlines()
    return rest[0].split() if rest else []


def validate_backend_argv(
    script_path: Any,
    argv: list[str],
    *,
    python: str = sys.executable,
    env: Mapping[str, str] | None = None,
    cwd: Any = None,
    timeout: float = VALIDATE_TIMEOUT,
) -> tuple[bool, str | None]:
    """Check a backend through the --gvd-validate-only contract. Never caches results."""
    _SCRIPT_PIN.value = None

    def failed(reason: Any) -> tuple[bool, str]:
        detail = _short_reason(reason) or "backend validation failed"
        _LOG.warning("backend validation failed: %s", detail)
        return False, detail

    read_fd = write_fd = None
    try:
        problem = _argv_input_error(argv)
        if problem:
            return failed(problem)
        if not isinstance(python, str) or not python or "\x00" in python:
            return failed("invalid Python interpreter")
        if argv[0] != python:
            return failed("launch interpreter differs from validation interpreter")
        if argv[1] == "-m" and (len(argv) < 3 or not argv[2]):
            return failed("invalid module launch argv")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
                or not math.isfinite(timeout) or timeout <= 0:
            return failed("invalid validation timeout")
        directory = os.fspath(cwd) if cwd is not None else os.getcwd()
        path = Path(script_path)
        absolute = path if path.is_absolute() else Path(directory) / path
        if not absolute.is_file():
            return failed("backend script not found: " + str(path))
        child_env = dict(os.environ) if env is None else dict(env)
        if argv[1] == "-m":
            origin = _module_origin(argv[2], directory, child_env)
            if not origin or os.path.normcase(os.path.realpath(origin)) != os.path.normcase(
                    os.path.realpath(absolute)):
                return failed(f"launch resolves a different script for {argv[2]}: {origin}")
        else:
            invoked = Path(argv[1])
            if not invoked.is_absolute():
                invoked = Path(directory) / invoked
            if invoked.resolve() != absolute.resolve():
                return failed("launch argv refers to a different script")
        before = _script_digest(absolute)
        command = validation_command(argv)
        nonce = secrets.token_hex(16)
        read_fd, write_fd = os.pipe()
        child_env.pop(VALIDATE_FD_ENV, None)
        child_env.pop(VALIDATE_NONCE_ENV, None)
        child_env[VALIDATE_FD_ENV] = str(write_fd)
        child_env[VALIDATE_NONCE_ENV] = nonce
        deadline = time.monotonic() + float(timeout)
        def release_write_fd():
            nonlocal write_fd
            fd, write_fd = write_fd, None
            if fd is not None:
                os.close(fd)

        code, stdout, stderr, pipe, info = _run_validate_child(
            command, env=child_env, cwd=directory, timeout=float(timeout), pass_fds=(write_fd,),
            read_fd=read_fd, release_write_fd=release_write_fd, nonce=nonce)
        after = _script_digest(absolute)
        if after != before:
            return failed("backend script changed during validation")
        expected = (VALIDATE_OK_PREFIX + nonce).encode("ascii")
        lines = _validation_pipe_lines(pipe)
        err_text = stderr.decode("utf-8", "replace")
        out_text = stdout.decode("utf-8", "replace")
        tail_lines = err_text.strip().splitlines()
        tail = (": " + tail_lines[-1]) if tail_lines else ""
        if code != 0:
            unknown = _unrecognized_arguments(err_text)
            if unknown is not None and VALIDATE_FLAG in unknown:
                return failed(f"backend lacks {VALIDATE_FLAG} (validation exit {code}){tail}")
            if unknown:
                return failed(f"backend rejected unknown argument(s) (validation exit {code}){tail}")
            return failed(f"backend validation exited with code {code}{tail}")
        if info.get("late_ok"):
            return failed("OK written after backend exit")
        if info.get("ack_error"):
            return failed(info["ack_error"])
        if not pipe:
            if VALIDATE_OK_PREFIX in out_text or VALIDATE_OK_PREFIX in err_text:
                return failed("backend wrote GVD_VALIDATE_OK to stdout/stderr, not to the validation pipe")
            return failed(f"backend exited 0 without writing GVD_VALIDATE_OK to the validation pipe{tail}")
        if len(pipe) > MAX_VALIDATE_PIPE_BYTES or not lines or not hmac.compare_digest(lines[0], expected):
            if lines and lines[0].startswith(expected[:len(VALIDATE_OK_PREFIX)]) and info.get("late_ok"):
                return failed("OK written after backend exit")
            return failed("backend validation pipe did not carry GVD_VALIDATE_OK with the expected nonce")
        if not info.get("ack_sent"):
            return failed("backend did not confirm ack (old protocol?)")
        acked = (VALIDATE_ACKED_PREFIX + nonce).encode("ascii")
        if len(lines) < 2 or not hmac.compare_digest(lines[1], acked):
            return failed("backend did not confirm ack (old protocol?)")
        if len(lines) > 2:
            return failed("backend validation pipe carried extra data after the ack confirmation")
        _SCRIPT_PIN.value = (str(absolute.resolve()), after)
        return True, None
    except subprocess.TimeoutExpired:
        return failed(f"backend validation timed out after {timeout} s")
    except Exception as exc:
        return failed(f"backend validation failed: {type(exc).__name__}: {exc}")
    finally:
        for fd in (read_fd, write_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass


def check_script_pin() -> str | None:
    """Return a failure detail if the validated script bytes changed since validation."""
    pin = getattr(_SCRIPT_PIN, "value", None)
    if pin is None:
        return None
    path, digest = pin
    try:
        current = _script_digest(Path(path))
    except OSError as exc:
        return f"backend script unreadable before launch: {type(exc).__name__}"
    if current != digest:
        return "backend script changed after validation"
    return None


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
    except OSError:
        return f"{rel}: cannot read backend"
    if kind == "resume":
        return None
    ok, reason = validate_backend_argv(
        path, argv,
        python=sys.executable,
        env=dict(os.environ),
        cwd=os.getcwd(),
        timeout=VALIDATE_TIMEOUT,
    )
    if not ok:
        return f"{rel}: {reason or 'backend validation failed'}"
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
        _SCRIPT_PIN.value = None
        checker = self.backend_checker
        checked = argv if checker is default_backend_checker else list(argv)
        reason = checker(kind, checked)
        return {"backend_ready": reason is None, "backend_reason": reason}

    def _require_backend(self, kind: str, argv: list[str]) -> dict:
        original = list(argv)
        status = self._backend_status(kind, argv)
        if argv != original:
            raise BackendMissingError("launch argv changed during validation")
        if not status["backend_ready"]:
            raise BackendMissingError(status["backend_reason"])
        return status

    def _check_pin(self) -> None:
        """Re-hash the validated script immediately before spawning; 409 on mismatch."""
        changed = check_script_pin()
        if changed:
            raise BackendMissingError(changed)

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
        # The script can still change between this hash check and Popen; that window is not closed.
        self._check_pin()
        proc = self.launcher(argv)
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
        # The script can still change between this hash check and Popen; that window is not closed.
        self._check_pin()
        for cmd in commands:
            proc = self.launcher(cmd["argv"])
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


def _initial_lora_argv(app: "TrainerApp") -> list[str]:
    # Preserve the injected checker's initial-page contract; default checks use a full command.
    if app.backend_checker is not default_backend_checker:
        return [sys.executable, "-m", "python.train.lora_finetune"]
    cfg = validate_lora_config({"dataset_path": "datasets"}, app.workspace_root)
    return build_lora_argv(cfg)


def build_trainer_html(app: "TrainerApp | None" = None) -> str:
    page = _HTML
    if app is None:
        return page
    rl_cfg = validate_rl_config({"map_name": "west_coast_usa"})
    statuses = {
        "lora": app._backend_status("lora", _initial_lora_argv(app)),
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
