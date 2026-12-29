#!/usr/bin/env python3
"""Crash-safe run handoff files for unattended GVD training / RL / eval runs.

A long run writes two small JSON files into its run directory:

* ``status.json`` - crash-safe checkpoint, rewritten while the run is going
  (state, step, elapsed time, latest checkpoint, metrics).
* ``run_summary.json`` - written when the run ends (or fails), kept at or under
  2048 UTF-8 bytes so a small local model can read the whole result in one go
  (metrics, top mistake labels, clip paths, next hints).

Both are written atomically (temp file in the same directory, fsync, then
``os.replace``) as strict JSON (``allow_nan=False``) after NaN / +-inf floats are
turned into ``null``. Stdlib only. Imports nothing from the safety path.

CLI: ``python python/common/run_handoff.py --read <run_dir>`` prints one compact
JSON object ``{"status": ..., "summary": ..., "warnings": [...]}``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
STATUS_NAME = "status.json"
SUMMARY_NAME = "run_summary.json"
DEFAULT_MAX_BYTES = 2048
MIN_MAX_BYTES = 256

KINDS = ("train", "rl", "rl_eval", "eval", "collect", "rv", "other")
STATES = ("starting", "running", "paused", "done", "failed", "stopped")

_REPLACE_RETRIES = 10


class HandoffError(ValueError):
    """Invalid handoff input (bad run_dir, kind, state, step, duration or cap)."""


# ---------------------------------------------------------------- validation

def _run_dir(run_dir: Any) -> Path:
    if isinstance(run_dir, bool) or not isinstance(run_dir, (str, os.PathLike)):
        raise HandoffError(f"run_dir must be a str or path, got {type(run_dir).__name__}")
    text = os.fspath(run_dir)
    if isinstance(text, bytes):
        raise HandoffError("run_dir must be a text path, not bytes")
    if not text.strip() or "\x00" in text:
        raise HandoffError("run_dir must be a non-empty path")
    return Path(text)


def _text(value: Any, name: str, *, allow_none: bool = False, limit: int = 4096) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str):
        raise HandoffError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_none and not value.strip():
        raise HandoffError(f"{name} must be a non-empty string")
    return value[:limit]


def _enum(value: Any, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise HandoffError(f"{name} must be one of {', '.join(allowed)}, got {value!r}"[:300])
    return value


def _number(value: Any, name: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HandoffError(f"{name} must be a number, got {type(value).__name__}")
    if integer:
        if not isinstance(value, int):
            raise HandoffError(f"{name} must be an int, got {type(value).__name__}")
        if value < 0:
            raise HandoffError(f"{name} must be >= 0, got {value}")
        return value
    try:
        f = float(value)
    except OverflowError:
        raise HandoffError(f"{name} is too large") from None
    if not math.isfinite(f):
        raise HandoffError(f"{name} must be finite, got {value!r}")
    if f < 0:
        raise HandoffError(f"{name} must be >= 0, got {value!r}")
    return f


def _mapping(value: Any, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HandoffError(f"{name} must be a dict or None, got {type(value).__name__}")
    return value


def _sequence(value: Any, name: str) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise HandoffError(f"{name} must be a list or None, got {type(value).__name__}")
    return list(value)


# ---------------------------------------------------------------- sanitize

def sanitize(obj: Any, _depth: int = 0) -> Any:
    """Return a strict-JSON copy: NaN/+-inf -> None, odd types -> str, cycles -> None."""
    if _depth > 32:
        return None
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = k if isinstance(k, str) else (str(k) if isinstance(k, (int, float, bool)) or k is None else repr(k))
            out[key] = sanitize(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, _depth + 1) for v in obj]
    # numpy scalars / arrays and anything else: best effort, never crash.
    item = getattr(obj, "item", None)
    if callable(item) and getattr(obj, "shape", None) == ():
        try:
            return sanitize(item(), _depth + 1)
        except Exception:
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return sanitize(tolist(), _depth + 1)
        except Exception:
            pass
    try:
        return str(obj)
    except Exception:
        return None


def _dumps(payload: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(payload, allow_nan=False, indent=1, sort_keys=True, ensure_ascii=True)
    return json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


def atomic_write_json(path: Path, payload: Any, *, pretty: bool = False) -> Path:
    """Write strict JSON to ``path`` atomically (same-dir temp file + os.replace)."""
    path = Path(path)
    data = _dumps(sanitize(payload), pretty=pretty).encode("ascii")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except (NotADirectoryError, FileExistsError) as exc:
        raise HandoffError(f"run_dir is not a usable directory: {path.parent} ({exc.__class__.__name__})") from None
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    if os.name != "nt":  # mkstemp makes 0600; keep normal 0644 so other users/tools can read it
        try:
            os.chmod(tmp, 0o644)
        except OSError:
            pass
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(_REPLACE_RETRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: a reader may hold the target briefly
                if attempt == _REPLACE_RETRIES - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


# ---------------------------------------------------------------- writers

def write_status(
    run_dir: Any,
    *,
    run_id: str,
    kind: str,
    state: str,
    step: int = 0,
    total_steps: int | None = None,
    elapsed_s: float = 0.0,
    latest_checkpoint: str | None = None,
    metrics: dict[str, Any] | None = None,
    error: str | None = None,
) -> Path:
    """Write ``<run_dir>/status.json`` atomically and return its path."""
    rd = _run_dir(run_dir)
    payload = {
        "schema": SCHEMA_VERSION,
        "run_id": _text(run_id, "run_id"),
        "kind": _enum(kind, "kind", KINDS),
        "state": _enum(state, "state", STATES),
        "step": _number(step, "step", integer=True),
        "total_steps": None if total_steps is None else _number(total_steps, "total_steps", integer=True),
        "elapsed_s": _number(elapsed_s, "elapsed_s"),
        "latest_checkpoint": _text(latest_checkpoint, "latest_checkpoint", allow_none=True),
        "metrics": sanitize(_mapping(metrics, "metrics") or {}),
        "error": _text(error, "error", allow_none=True),
        "updated_unix": round(time.time(), 3),
    }
    return atomic_write_json(rd / STATUS_NAME, payload, pretty=True)


def _clip_str(value: Any, limit: int) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[: max(0, limit - 3)] + "..." if limit >= 3 else value[:limit]
    return value


def _size(payload: Any) -> int:
    return len(_dumps(payload).encode("ascii"))


def _fit_summary(payload: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Shrink optional fields (bounded loop) until the JSON fits ``max_bytes``."""
    p = json.loads(_dumps(payload))  # detached copy
    # Pre-clip very long strings so later steps work on bounded data.
    for key in ("run_id", "best_checkpoint", "latest_checkpoint", "config_path", "error"):
        p[key] = _clip_str(p.get(key), 400)
    for key in ("clip_paths", "next_hints"):
        p[key] = [_clip_str(v, 300) for v in p[key]]
    p["top_mistakes"] = [
        {k: _clip_str(v, 120) for k, v in m.items()} if isinstance(m, dict) else _clip_str(m, 120)
        for m in p["top_mistakes"]
    ]
    if isinstance(p["metrics"], dict):
        p["metrics"] = {
            _clip_str(k, 80): (_clip_str(v, 160) if isinstance(v, str) else v) for k, v in p["metrics"].items()
        }

    def fits() -> bool:
        return _size(p) <= max_bytes

    if fits():
        return p
    # 1) drop tail items of the list fields, round robin, keeping at least one of each.
    for _ in range(10000):
        if fits():
            return p
        longest = max(("clip_paths", "next_hints", "top_mistakes"), key=lambda k: len(p[k]))
        if len(p[longest]) <= 1:
            break
        p[longest].pop()
        p["truncated"] = True
    # 2) drop metric entries from the end (sorted keys -> deterministic).
    while not fits() and p["metrics"]:
        p["metrics"].pop(sorted(p["metrics"])[-1])
        p["truncated"] = True
    # 3) empty the lists entirely.
    for key in ("clip_paths", "next_hints", "top_mistakes"):
        if fits():
            return p
        if p[key]:
            p[key] = []
            p["truncated"] = True
    # 4) shorten long strings.
    for limit in (160, 80, 40, 16, 0):
        if fits():
            return p
        for key in ("error", "config_path", "latest_checkpoint", "best_checkpoint", "run_id"):
            p[key] = _clip_str(p.get(key), limit) if limit else (None if key != "run_id" else "")
        p["truncated"] = True
    if fits():
        return p
    # 5) last resort: core fields only.
    core = {
        "schema": p["schema"],
        "run_id": "",
        "kind": p["kind"],
        "state": p["state"],
        "duration_s": p["duration_s"],
        "truncated": True,
    }
    return core


def write_run_summary(
    run_dir: Any,
    *,
    run_id: str,
    kind: str,
    state: str,
    duration_s: float = 0.0,
    best_checkpoint: str | None = None,
    latest_checkpoint: str | None = None,
    metrics: dict[str, Any] | None = None,
    top_mistakes: list[Any] | None = None,
    clip_paths: list[Any] | None = None,
    config_path: str | None = None,
    next_hints: list[Any] | None = None,
    error: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Path:
    """Write ``<run_dir>/run_summary.json`` (<= ``max_bytes`` UTF-8 bytes) atomically."""
    rd = _run_dir(run_dir)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise HandoffError(f"max_bytes must be an int, got {type(max_bytes).__name__}")
    if max_bytes < MIN_MAX_BYTES:
        raise HandoffError(f"max_bytes must be >= {MIN_MAX_BYTES}, got {max_bytes}")
    payload = {
        "schema": SCHEMA_VERSION,
        "run_id": _text(run_id, "run_id"),
        "kind": _enum(kind, "kind", KINDS),
        "state": _enum(state, "state", STATES),
        "duration_s": _number(duration_s, "duration_s"),
        "best_checkpoint": _text(best_checkpoint, "best_checkpoint", allow_none=True),
        "latest_checkpoint": _text(latest_checkpoint, "latest_checkpoint", allow_none=True),
        "metrics": sanitize(_mapping(metrics, "metrics") or {}),
        "top_mistakes": sanitize(_sequence(top_mistakes, "top_mistakes") or []),
        "clip_paths": sanitize(_sequence(clip_paths, "clip_paths") or []),
        "config_path": _text(config_path, "config_path", allow_none=True),
        "next_hints": sanitize(_sequence(next_hints, "next_hints") or []),
        "error": _text(error, "error", allow_none=True),
        "truncated": False,
        "finished_unix": round(time.time(), 3),
    }
    fitted = _fit_summary(payload, max_bytes)
    if _size(fitted) > max_bytes:  # pragma: no cover - guarded by the core fallback
        raise HandoffError("could not fit run summary into max_bytes")
    return atomic_write_json(rd / SUMMARY_NAME, fitted)


# ---------------------------------------------------------------- reader

def _reject_constant(name: str) -> Any:
    """json.loads hook: NaN / Infinity / -Infinity are not strict JSON."""
    raise ValueError(f"non-strict JSON constant {name}")


def _read_one(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    if not path.exists():
        warnings.append(f"{path.name}: missing")
        return None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        warnings.append(f"{path.name}: unreadable ({exc.__class__.__name__})")
        return None
    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        warnings.append(f"{path.name}: corrupt JSON ({exc.__class__.__name__})")
        return None
    if not isinstance(obj, dict):
        warnings.append(f"{path.name}: not a JSON object")
        return None
    return obj


def read_handoff(run_dir: Any) -> dict[str, Any]:
    """Return ``{"status", "summary", "warnings"}``; never raises on missing/corrupt files."""
    warnings: list[str] = []
    try:
        rd = _run_dir(run_dir)
    except HandoffError as exc:
        return {"status": None, "summary": None, "warnings": [f"run_dir: {exc}"]}
    if not rd.is_dir():
        warnings.append("run_dir: missing or not a directory")
        return {"status": None, "summary": None, "warnings": warnings}
    status = _read_one(rd / STATUS_NAME, warnings)
    summary = _read_one(rd / SUMMARY_NAME, warnings)
    if summary is not None:
        try:
            if (rd / SUMMARY_NAME).stat().st_size > DEFAULT_MAX_BYTES:
                warnings.append(f"{SUMMARY_NAME}: larger than {DEFAULT_MAX_BYTES} bytes")
        except OSError:
            pass
    if status is not None and status.get("state") in ("starting", "running") and summary is None:
        warnings.append("run not finished: no run_summary.json yet")
    return {"status": status, "summary": summary, "warnings": warnings}


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read GVD run handoff files (status.json, run_summary.json).")
    ap.add_argument("--read", metavar="RUN_DIR", required=True, help="run directory to read")
    args = ap.parse_args(argv)
    result = read_handoff(args.read)
    sys.stdout.write(json.dumps(sanitize(result), allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True) + "\n")
    return 0 if (result["status"] is not None or result["summary"] is not None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
