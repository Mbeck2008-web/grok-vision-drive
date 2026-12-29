#!/usr/bin/env python3
"""Crash-safe unattended LoRA / closed-loop RL training runner & auto-save state machine.

Stdlib-only. Zero imports from safety/control paths.
Provides:
- Strict RFC 8259 atomic JSON writer (temp file + fsync + os.replace)
- Append-and-fsync JSONL writer for metrics.jsonl and mistakes.jsonl
- Periodic auto-save cadence (step and time) + graceful SIGINT/SIGTERM flush
- Crash-recovery loader tolerating truncated/corrupt JSONL lines and stale temp files
- Single-GPU atomic lockfile (GpuJobLock) with live-PID rejection and stale takeover
- CLI helpers: status, recover, launch (detached)
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1

STATUS_FILENAME = "status.json"
SUMMARY_FILENAME = "run_summary.json"
METRICS_FILENAME = "metrics.jsonl"
MISTAKES_FILENAME = "mistakes.jsonl"

VALID_STATES = (
    "starting",
    "running",
    "paused",
    "completed",
    "failed",
    "interrupted",
)
TERMINAL_STATES = frozenset({"completed", "failed", "interrupted"})

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "starting": frozenset({"starting", "running", "paused", "completed", "failed", "interrupted"}),
    "running": frozenset({"running", "paused", "completed", "failed", "interrupted"}),
    "paused": frozenset({"running", "paused", "completed", "failed", "interrupted"}),
    "completed": frozenset({"completed"}),
    "failed": frozenset({"failed"}),
    "interrupted": frozenset({"interrupted"}),
}

_MAX_SANITIZE_DEPTH = 32


class GpuLockError(RuntimeError):
    """Raised when the single-GPU job lock is held by a live process or cannot be acquired."""


# ---------------------------------------------------------------- helpers

def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    return fval


def _sanitize_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _validate_state(state: Any) -> str:
    if not isinstance(state, str) or state not in VALID_STATES:
        raise ValueError(f"invalid state {state!r}; expected one of {VALID_STATES}")
    return state


def _default_rss_mb() -> float | None:
    try:
        statm = Path("/proc/self/statm")
        if statm.exists():
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return round((pages * page_size) / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # On Linux ru_maxrss is in KiB; on macOS it is bytes.
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(float(ru.ru_maxrss) / divisor, 3)
    except Exception:
        return None


def _make_run_id(job_name: str) -> str:
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job_name.strip())[:24] or "run"
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{slug}-{ts}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------- JSON / IO

def sanitize_json_value(
    obj: Any,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    """Recursively convert values into strict RFC 8259 JSON-compatible Python types."""
    if _depth > _MAX_SANITIZE_DEPTH:
        return None
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, os.PathLike):
        raw = os.fspath(obj)
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return raw
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj).decode("utf-8", errors="replace")

    if not isinstance(obj, dict) and hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize_json_value(obj.item(), _depth=_depth + 1, _seen=_seen)
        except Exception:
            return str(obj)

    if _seen is None:
        _seen = set()

    if isinstance(obj, dict):
        oid = id(obj)
        if oid in _seen:
            return None
        _seen.add(oid)
        try:
            return {
                str(k): sanitize_json_value(v, _depth=_depth + 1, _seen=_seen)
                for k, v in obj.items()
            }
        finally:
            _seen.discard(oid)

    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in _seen:
            return None
        _seen.add(oid)
        try:
            return [
                sanitize_json_value(v, _depth=_depth + 1, _seen=_seen)
                for v in obj
            ]
        finally:
            _seen.discard(oid)

    if isinstance(obj, (set, frozenset)):
        oid = id(obj)
        if oid in _seen:
            return None
        _seen.add(oid)
        try:
            return [
                sanitize_json_value(v, _depth=_depth + 1, _seen=_seen)
                for v in sorted(obj, key=str)
            ]
        finally:
            _seen.discard(oid)

    return str(obj)


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    """Write strict RFC 8259 JSON atomically via same-dir temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_value(payload)
    encoded = (json.dumps(clean, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    tmp_name = f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
    tmp_path = target.parent / tmp_name

    fd: int | None = None
    try:
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        view = memoryview(encoded)
        total = 0
        while total < len(encoded):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise OSError("short write while writing atomic JSON temp file")
            total += written
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(str(tmp_path), str(target))
        return target
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def append_jsonl(path: str | os.PathLike[str], record: dict[str, Any]) -> Path:
    """Append one strict single-line JSON record and flush + fsync."""
    if not isinstance(record, dict):
        raise ValueError(f"JSONL record must be a dict, got {type(record).__name__}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_value(record)
    line = json.dumps(clean, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    # Repair a crash-truncated tail: if the file is non-empty and does not end with a
    # newline, terminate the partial line first so the new record starts on its own line
    # (the partial tail is then counted as one corrupt line by read_jsonl_tolerant).
    if target.exists() and target.is_file() and target.stat().st_size > 0:
        with open(target, "rb+") as rfh:
            rfh.seek(-1, os.SEEK_END)
            last = rfh.read(1)
            if last != b"\n":
                rfh.seek(0, os.SEEK_END)
                rfh.write(b"\n")
                rfh.flush()
                os.fsync(rfh.fileno())
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())
    return target


# ---------------------------------------------------------------- PID & GPU Lock

def is_pid_alive(pid: Any) -> bool:
    """Cross-platform PID liveness check. Rejects bool, non-int, and pid <= 0."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    # On Linux, treat zombie ('Z') processes as dead so reaped/exiting children don't stall lock takeover.
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        if stat_path.exists():
            txt = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = txt.rfind(")")
            if rparen != -1:
                fields = txt[rparen + 1 :].strip().split()
                if fields and fields[0] == "Z":
                    return False
    except OSError:
        pass
    return True


_LOCK_THREAD_REGISTRY: dict[str, threading.Lock] = {}
_LOCK_THREAD_REGISTRY_GUARD = threading.Lock()


def _resolved_lock_key(lock_path: Path) -> str:
    try:
        return os.path.normcase(str(lock_path.resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(str(lock_path)))


def _thread_lock_for(key: str) -> threading.Lock:
    with _LOCK_THREAD_REGISTRY_GUARD:
        lk = _LOCK_THREAD_REGISTRY.get(key)
        if lk is None:
            lk = threading.Lock()
            _LOCK_THREAD_REGISTRY[key] = lk
        return lk


def _guard_path_for(lock_path: Path) -> Path:
    return lock_path.with_name(lock_path.name + ".guard")


@contextlib.contextmanager
def _lock_critical_section(lock_path: Path):
    """Serialize lock state transitions across threads and processes.

    Takes the per-resolved-path in-process threading.Lock, then an OS advisory
    exclusive lock on the companion guard file `<lock_path>.guard` (opened fresh
    per operation, released and closed in `finally`). The guard file itself is
    never unlinked, so every participant locks the same inode.
    """
    key = _resolved_lock_key(lock_path)
    tlock = _thread_lock_for(key)
    tlock.acquire()
    fd: int | None = None
    locked = False
    try:
        guard = _guard_path_for(lock_path)
        guard.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(guard), os.O_CREAT | os.O_RDWR, 0o644)
        if os.name == "nt":
            import msvcrt
            # Windows byte-range locks are mandatory and may extend beyond EOF.
            # Lock byte 0 before initializing a new guard file, so concurrent
            # first-time creators cannot collide on an unlocked write.
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.01)
            # Mark locked now so the finally block releases it if sizing fails.
            locked = True
            if os.fstat(fd).st_size < 1:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.write(fd, b"\0") != 1:
                    raise OSError("short write while initializing GPU lock guard")
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        if fd is not None:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        tlock.release()


class GpuJobLock:
    """Single-GPU lockfile with live-PID rejection and serialized stale takeover.

    Every state transition (acquire, stale takeover, release, transfer_pid) runs
    inside `_lock_critical_section` (in-process threading.Lock + OS advisory lock
    on `<lock_path>.guard`), re-reads the lockfile payload inside that section,
    and only then unlinks / creates, so there is no unlink-by-path TOCTOU window
    between cooperating processes.
    """

    def __init__(
        self,
        lock_path: str | os.PathLike[str],
        *,
        run_id: str | None = None,
        job_name: str = "",
        stale_corrupt_grace_s: float = 2.0,
        pid_alive_fn: Callable[[Any], bool] | None = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.run_id = run_id or ""
        self.job_name = job_name
        self.stale_corrupt_grace_s = float(stale_corrupt_grace_s)
        self._pid_alive = pid_alive_fn or is_pid_alive
        self.token = uuid.uuid4().hex
        self._token = self.token
        self._pid: int | None = None
        self._acquired = False

    def _read_lock_payload(self) -> dict[str, Any] | None:
        try:
            raw = self.lock_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _create_locked(self, encoded: bytes, owner_pid: int) -> None:
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            view = memoryview(encoded)
            total = 0
            while total < len(encoded):
                written = os.write(fd, view[total:])
                if written <= 0:
                    raise OSError("short write while writing GPU lock file")
                total += written
            os.fsync(fd)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(str(self.lock_path))
            except OSError:
                pass
            raise
        os.close(fd)
        self._pid = owner_pid
        self._acquired = True

    def _unlink_lock(self) -> None:
        try:
            os.unlink(str(self.lock_path))
        except FileNotFoundError:
            pass

    def acquire(self, *, pid: int | None = None, max_attempts: int = 8) -> "GpuJobLock":
        owner_pid = os.getpid() if pid is None else _validate_positive_int(pid, "pid")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "pid": owner_pid,
            "token": self.token,
            "run_id": self.run_id,
            "job_name": self.job_name,
            "host": socket.gethostname(),
            "started_at_utc": utc_now_iso(),
        }
        encoded = (json.dumps(sanitize_json_value(payload), allow_nan=False, sort_keys=True) + "\n").encode("utf-8")

        for _ in range(max(1, max_attempts)):
            wait = False
            with _lock_critical_section(self.lock_path):
                try:
                    self._create_locked(encoded, owner_pid)
                    return self
                except FileExistsError:
                    pass
                # Lock exists: inspect the exact file present, inside the critical section.
                try:
                    st = self.lock_path.stat()
                except FileNotFoundError:
                    continue
                data = self._read_lock_payload()
                if data is not None and "pid" in data:
                    holder_pid = data.get("pid")
                    if self._pid_alive(holder_pid):
                        raise GpuLockError(
                            f"GPU lock {self.lock_path} held by live PID {holder_pid} "
                            f"(job={data.get('job_name')!r}, run_id={data.get('run_id')!r})"
                        )
                    # Dead PID -> stale. Re-verify identity, then unlink + create while
                    # still inside the critical section.
                    if self._read_lock_payload() != data:
                        continue
                    self._unlink_lock()
                    try:
                        self._create_locked(encoded, owner_pid)
                    except FileExistsError:
                        continue
                    return self

                # Corrupt or empty lock file: remove only if older than grace period.
                age_s = time.time() - st.st_mtime
                if age_s >= self.stale_corrupt_grace_s:
                    try:
                        st2 = self.lock_path.stat()
                    except FileNotFoundError:
                        continue
                    if (st2.st_ino, st2.st_mtime_ns, st2.st_size) != (st.st_ino, st.st_mtime_ns, st.st_size):
                        continue
                    if self._read_lock_payload() is not None:
                        continue
                    self._unlink_lock()
                    try:
                        self._create_locked(encoded, owner_pid)
                    except FileExistsError:
                        continue
                    return self
                wait = True
            if wait:
                time.sleep(0.05)

        raise GpuLockError(f"failed to acquire GPU lock {self.lock_path} after {max_attempts} attempts")

    def _owned_by_self(self, data: dict[str, Any] | None) -> bool:
        if data is None or self._pid is None:
            return False
        return data.get("pid") == self._pid and data.get("token") == self._token

    def transfer_pid(self, new_pid: int) -> None:
        """Update the lockfile PID after spawning a detached child process.

        Only the instance that acquired the lock (same pid + token recorded in the
        lockfile) may transfer it; any other instance raises GpuLockError.
        """
        valid_pid = _validate_positive_int(new_pid, "new_pid")
        with _lock_critical_section(self.lock_path):
            data = self._read_lock_payload()
            if not self._acquired or not self._owned_by_self(data):
                raise GpuLockError(f"cannot transfer GPU lock {self.lock_path}: not owned by caller")
            assert data is not None
            data["pid"] = valid_pid
            atomic_write_json(self.lock_path, data)
            self._acquired = False

    def release(self) -> bool:
        """Release lock only if the lockfile still records this instance's pid and token."""
        if not self._acquired:
            return False
        with _lock_critical_section(self.lock_path):
            if not self._acquired:
                return False
            self._acquired = False
            data = self._read_lock_payload()
            if data is None:
                return False
            if data.get("pid") != self._pid or data.get("token") != self._token:
                return False
            try:
                os.unlink(str(self.lock_path))
                return True
            except FileNotFoundError:
                return False

    def __enter__(self) -> "GpuJobLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


# ---------------------------------------------------------------- Recovery

def read_jsonl_tolerant(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], int]:
    """Read JSONL file tolerating truncated trailing lines, corrupt mid-file lines, and blanks."""
    target = Path(path)
    if not target.exists():
        return [], 0
    records: list[dict[str, Any]] = []
    corrupt_lines = 0
    with open(target, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                corrupt_lines += 1
                continue
            if not isinstance(parsed, dict):
                corrupt_lines += 1
                continue
            records.append(parsed)
    return records, corrupt_lines


def _list_stale_tmp_files(run_dir: Path) -> list[Path]:
    if not run_dir.exists() or not run_dir.is_dir():
        return []
    found: list[Path] = []
    for entry in sorted(run_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file() and entry.name.startswith(".") and ".tmp." in entry.name:
            found.append(entry)
    return found


def cleanup_stale_tmp_files(run_dir: str | os.PathLike[str]) -> list[str]:
    """Delete leftover atomic temp files (.*.tmp.*) in run_dir and return their names."""
    removed: list[str] = []
    for path in _list_stale_tmp_files(Path(run_dir)):
        try:
            path.unlink()
            removed.append(path.name)
        except OSError:
            pass
    return removed


def _read_json_dict(path: Path, warnings: list[str], label: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        warnings.append(f"corrupt {label}: {exc}")
        return None
    if not isinstance(data, dict):
        warnings.append(f"corrupt {label}: expected JSON object")
        return None
    return data


def _extract_nonneg_int(val: Any) -> int:
    if not isinstance(val, bool) and isinstance(val, int) and val >= 0:
        return val
    return 0


def load_run_state(
    run_dir: str | os.PathLike[str],
    *,
    cleanup_tmp: bool = False,
    pid_alive_fn: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """Load and recover unattended run state from run_dir without crashing on partial writes."""
    rdir = Path(run_dir)
    pid_alive = pid_alive_fn or is_pid_alive
    warnings: list[str] = []

    if not rdir.exists() or not rdir.is_dir():
        return {
            "schema_version": SCHEMA_VERSION,
            "run_dir": str(rdir),
            "exists": False,
            "status": None,
            "summary": None,
            "state": None,
            "orphaned": False,
            "recoverable": False,
            "step": 0,
            "epoch": 0,
            "latest_checkpoint": None,
            "metrics_count": 0,
            "mistakes_count": 0,
            "resume_count": 0,
            "corrupt_metrics_lines": 0,
            "corrupt_mistakes_lines": 0,
            "stale_tmp_files": [],
            "warnings": ["run_dir does not exist"],
        }

    status = _read_json_dict(rdir / STATUS_FILENAME, warnings, STATUS_FILENAME)
    summary = _read_json_dict(rdir / SUMMARY_FILENAME, warnings, SUMMARY_FILENAME)
    metrics_recs, corrupt_metrics = read_jsonl_tolerant(rdir / METRICS_FILENAME)
    mistakes_recs, corrupt_mistakes = read_jsonl_tolerant(rdir / MISTAKES_FILENAME)

    if corrupt_metrics > 0:
        warnings.append(f"ignored {corrupt_metrics} corrupt line(s) in {METRICS_FILENAME}")
    if corrupt_mistakes > 0:
        warnings.append(f"ignored {corrupt_mistakes} corrupt line(s) in {MISTAKES_FILENAME}")

    stale_tmp_paths = _list_stale_tmp_files(rdir)
    stale_tmp_names = [p.name for p in stale_tmp_paths]
    if cleanup_tmp and stale_tmp_paths:
        cleanup_stale_tmp_files(rdir)

    step = 0
    epoch = 0
    latest_checkpoint: str | None = None
    resume_count = 0
    status_metrics_count = 0
    status_mistakes_count = 0

    if status is not None:
        step = max(step, _extract_nonneg_int(status.get("step")))
        epoch = max(epoch, _extract_nonneg_int(status.get("epoch")))
        if isinstance(status.get("latest_checkpoint"), str) and status["latest_checkpoint"]:
            latest_checkpoint = status["latest_checkpoint"]
        resume_count = max(resume_count, _extract_nonneg_int(status.get("resume_count")))
        status_metrics_count = _extract_nonneg_int(status.get("metrics_count"))
        status_mistakes_count = _extract_nonneg_int(status.get("mistakes_count"))

    if summary is not None:
        step = max(step, _extract_nonneg_int(summary.get("final_step")))
        epoch = max(epoch, _extract_nonneg_int(summary.get("final_epoch")))
        if latest_checkpoint is None and isinstance(summary.get("latest_checkpoint"), str):
            latest_checkpoint = summary["latest_checkpoint"]
        resume_count = max(resume_count, _extract_nonneg_int(summary.get("resume_count")))
        status_metrics_count = max(status_metrics_count, _extract_nonneg_int(summary.get("metrics_count")))
        status_mistakes_count = max(status_mistakes_count, _extract_nonneg_int(summary.get("mistakes_count")))

    for rec in metrics_recs:
        step = max(step, _extract_nonneg_int(rec.get("step")))
        epoch = max(epoch, _extract_nonneg_int(rec.get("epoch")))
        ckpt = rec.get("checkpoint")
        if isinstance(ckpt, str) and ckpt:
            latest_checkpoint = ckpt

    for rec in mistakes_recs:
        step = max(step, _extract_nonneg_int(rec.get("step")))
        epoch = max(epoch, _extract_nonneg_int(rec.get("epoch")))

    metrics_count = max(len(metrics_recs), status_metrics_count)
    mistakes_count = max(len(mistakes_recs), status_mistakes_count)

    raw_state: str | None = None
    if status is not None and isinstance(status.get("state"), str) and status["state"] in VALID_STATES:
        raw_state = status["state"]
    elif summary is not None and isinstance(summary.get("state"), str) and summary["state"] in VALID_STATES:
        raw_state = summary["state"]
    elif metrics_recs or mistakes_recs or (rdir / STATUS_FILENAME).exists():
        raw_state = "interrupted"

    orphaned = False
    recovered_state = raw_state
    if raw_state in ("starting", "running"):
        pid = status.get("pid") if status is not None else None
        if pid is not None and not pid_alive(pid):
            orphaned = True
            recovered_state = "interrupted"
            warnings.append(f"orphaned {raw_state} run (PID {pid} is not alive); marked interrupted")

    recoverable = recovered_state in ("interrupted", "paused", "failed") or orphaned

    return {
        "schema_version": SCHEMA_VERSION,
        "run_dir": str(rdir),
        "exists": True,
        "status": status,
        "summary": summary,
        "state": recovered_state,
        "orphaned": orphaned,
        "recoverable": recoverable,
        "step": step,
        "epoch": epoch,
        "latest_checkpoint": latest_checkpoint,
        "metrics_count": metrics_count,
        "mistakes_count": mistakes_count,
        "resume_count": resume_count,
        "corrupt_metrics_lines": corrupt_metrics,
        "corrupt_mistakes_lines": corrupt_mistakes,
        "stale_tmp_files": stale_tmp_names,
        "warnings": warnings,
    }


# ---------------------------------------------------------------- Runner

class ResumeConflictError(RuntimeError):
    """Raised when resume=True would take over a run whose recorded PID is still alive."""


def live_run_owner_pid(run_dir: str | os.PathLike[str]) -> int | None:
    """Return the recorded PID if run_dir is starting/running under a live *other* PID."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return None
    warnings: list[str] = []
    status = _read_json_dict(rdir / STATUS_FILENAME, warnings, STATUS_FILENAME)
    if status is None:
        return None
    if status.get("state") not in ("starting", "running"):
        return None
    pid = status.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid == os.getpid():
        return None
    return pid if is_pid_alive(pid) else None


class UnattendedTrainRunner:
    """Crash-safe unattended training job runner with periodic auto-save and signal flush."""

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        *,
        job_name: str = "train",
        run_id: str | None = None,
        total_steps: int | None = None,
        total_epochs: int | None = None,
        save_every_steps: int = 10,
        save_every_s: float = 30.0,
        resume: bool = False,
        lock_path: str | os.PathLike[str] | None = None,
        install_signals: bool = False,
        raise_on_signal: bool = True,
        clock: Callable[[], float] = time.monotonic,
        telemetry_fn: Callable[[], tuple[float | None, float | None]] | None = None,
        best_metric_key: str | None = None,
        best_metric_mode: str = "min",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.job_name = str(job_name).strip() or "train"
        self.save_every_steps = _validate_positive_int(save_every_steps, "save_every_steps")
        self.save_every_s = _validate_positive_float(save_every_s, "save_every_s")
        self.total_steps = None if total_steps is None else _validate_positive_int(total_steps, "total_steps")
        self.total_epochs = None if total_epochs is None else _validate_positive_int(total_epochs, "total_epochs")
        if best_metric_mode not in ("min", "max"):
            raise ValueError(f"best_metric_mode must be 'min' or 'max', got {best_metric_mode!r}")

        self.best_metric_key = best_metric_key
        self.best_metric_mode = best_metric_mode
        self._clock = clock
        self._telemetry_fn = telemetry_fn
        self._install_signals_opt = bool(install_signals)
        self._raise_on_signal = bool(raise_on_signal)

        self.status_path = self.run_dir / STATUS_FILENAME
        self.summary_path = self.run_dir / SUMMARY_FILENAME
        self.metrics_path = self.run_dir / METRICS_FILENAME
        self.mistakes_path = self.run_dir / MISTAKES_FILENAME

        self.state: str = "starting"
        self.step: int = 0
        self.epoch: int = 0
        self.latest_checkpoint: str | None = None
        self.last_error: str | None = None
        self.autosave_count: int = 0
        self.metrics_count: int = 0
        self.mistakes_count: int = 0
        self.resume_count: int = 0
        self.vram_mb: float | None = None
        self.rss_mb: float | None = None
        self.peak_vram_mb: float | None = None
        self.peak_rss_mb: float | None = None
        self.best_metric: dict[str, Any] | None = None
        self.stop_requested: bool = False
        self.received_signal: int | None = None

        self._prior_elapsed_s: float = 0.0
        self._elapsed_s: float = 0.0
        self._start_mono: float = float(self._clock())
        self._last_saved_step: int = 0
        self._last_saved_mono: float = self._start_mono
        self.started_at_utc: str = utc_now_iso()
        self.updated_at_utc: str = self.started_at_utc
        self.finished_at_utc: str | None = None

        self._prev_sig_handlers: dict[int, Any] = {}
        self._signals_installed: bool = False
        self._resume_requested: bool = bool(resume)

        if resume and self.run_dir.exists():
            live_pid = live_run_owner_pid(self.run_dir)
            if live_pid is not None and lock_path is None:
                raise ResumeConflictError(
                    f"cannot resume {self.run_dir}: run is still active under live PID {live_pid}"
                )
            recovered = load_run_state(self.run_dir, cleanup_tmp=(live_pid is None))  # never delete a live run's temp files
            prior_status = recovered.get("status") or {}
            prior_summary = recovered.get("summary") or {}
            prior_run_id = prior_status.get("run_id") or prior_summary.get("run_id")
            self.run_id = run_id or (str(prior_run_id) if prior_run_id else _make_run_id(self.job_name))
            self.step = int(recovered["step"])
            self.epoch = int(recovered["epoch"])
            self.latest_checkpoint = recovered["latest_checkpoint"]
            self.metrics_count = int(recovered["metrics_count"])
            self.mistakes_count = int(recovered["mistakes_count"])
            self.resume_count = int(recovered["resume_count"]) + 1
            prior_elapsed = _sanitize_nonneg_float(
                prior_status.get("elapsed_s", prior_summary.get("elapsed_s"))
            )
            if prior_elapsed is not None:
                self._prior_elapsed_s = prior_elapsed
                self._elapsed_s = prior_elapsed
            if isinstance(prior_status.get("started_at_utc"), str):
                self.started_at_utc = prior_status["started_at_utc"]
            if isinstance(prior_summary.get("best_metric"), dict):
                self.best_metric = dict(prior_summary["best_metric"])
            self.peak_vram_mb = _sanitize_nonneg_float(prior_summary.get("peak_vram_mb"))
            self.peak_rss_mb = _sanitize_nonneg_float(prior_summary.get("peak_rss_mb"))
            self._last_saved_step = self.step
        else:
            self.run_id = run_id or _make_run_id(self.job_name)

        self._lock: GpuJobLock | None = (
            GpuJobLock(lock_path, run_id=self.run_id, job_name=self.job_name)
            if lock_path is not None
            else None
        )

    @property
    def elapsed_s(self) -> float:
        return self._elapsed_s

    def _update_elapsed(self) -> float:
        now = float(self._clock())
        delta = max(0.0, now - self._start_mono)
        candidate = self._prior_elapsed_s + delta
        if math.isfinite(candidate) and candidate >= self._elapsed_s:
            self._elapsed_s = round(candidate, 6)
        return now

    def _compute_eta_s(self) -> float | None:
        if self.total_steps is None or self.step <= 0 or self._elapsed_s <= 0.0:
            return None
        remaining = max(0, self.total_steps - self.step)
        eta = self._elapsed_s * (float(remaining) / float(self.step))
        return round(eta, 3) if math.isfinite(eta) and eta >= 0.0 else None

    def _sample_telemetry(self, vram_mb: Any = None, rss_mb: Any = None) -> None:
        if vram_mb is None and rss_mb is None and self._telemetry_fn is not None:
            try:
                tv, tr = self._telemetry_fn()
                vram_mb, rss_mb = tv, tr
            except Exception:
                pass
        if rss_mb is None:
            rss_mb = _default_rss_mb()

        sv = _sanitize_nonneg_float(vram_mb)
        sr = _sanitize_nonneg_float(rss_mb)
        if sv is not None:
            self.vram_mb = sv
            if self.peak_vram_mb is None or sv > self.peak_vram_mb:
                self.peak_vram_mb = sv
        if sr is not None:
            self.rss_mb = sr
            if self.peak_rss_mb is None or sr > self.peak_rss_mb:
                self.peak_rss_mb = sr

    def _update_best_metric(self, metrics: dict[str, Any]) -> None:
        if not self.best_metric_key or self.best_metric_key not in metrics:
            return
        raw = metrics[self.best_metric_key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return
        val = float(raw)
        if not math.isfinite(val):
            return
        if self.best_metric is None:
            self.best_metric = {"key": self.best_metric_key, "value": val, "step": self.step}
            return
        prev = float(self.best_metric["value"])
        better = (val < prev) if self.best_metric_mode == "min" else (val > prev)
        if better:
            self.best_metric = {"key": self.best_metric_key, "value": val, "step": self.step}

    def build_status_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "job_name": self.job_name,
            "state": self.state,
            "pid": os.getpid(),
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "elapsed_s": self._elapsed_s,
            "step": self.step,
            "total_steps": self.total_steps,
            "epoch": self.epoch,
            "total_epochs": self.total_epochs,
            "eta_s": self._compute_eta_s(),
            "vram_mb": self.vram_mb,
            "rss_mb": self.rss_mb,
            "latest_checkpoint": self.latest_checkpoint,
            "last_error": self.last_error,
            "autosave_count": self.autosave_count,
            "metrics_count": self.metrics_count,
            "mistakes_count": self.mistakes_count,
            "resume_count": self.resume_count,
        }

    def build_summary_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "job_name": self.job_name,
            "state": self.state,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "elapsed_s": self._elapsed_s,
            "final_step": self.step,
            "final_epoch": self.epoch,
            "latest_checkpoint": self.latest_checkpoint,
            "best_metric": self.best_metric,
            "metrics_count": self.metrics_count,
            "mistakes_count": self.mistakes_count,
            "peak_vram_mb": self.peak_vram_mb,
            "peak_rss_mb": self.peak_rss_mb,
            "resume_count": self.resume_count,
            "last_error": self.last_error,
        }

    def save_checkpoint(self, *, write_summary: bool = False) -> None:
        now = self._update_elapsed()
        self.updated_at_utc = utc_now_iso()
        self.autosave_count += 1
        atomic_write_json(self.status_path, self.build_status_payload())
        if write_summary:
            atomic_write_json(self.summary_path, self.build_summary_payload())
        self._last_saved_step = self.step
        self._last_saved_mono = now

    def install_signal_handlers(self) -> None:
        if self._signals_installed:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        sigs = [signal.SIGINT]
        if hasattr(signal, "SIGTERM"):
            sigs.append(signal.SIGTERM)

        def _handle(signum: int, _frame: Any) -> None:
            self.stop_requested = True
            self.received_signal = signum
            if self.state not in TERMINAL_STATES:
                self.finish("interrupted", error=f"received signal {signum}")
            if self._raise_on_signal:
                raise SystemExit(128 + signum)

        for sig in sigs:
            self._prev_sig_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle)
        self._signals_installed = True

    def restore_signal_handlers(self) -> None:
        if not self._signals_installed:
            return
        for sig, prev in list(self._prev_sig_handlers.items()):
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_sig_handlers.clear()
        self._signals_installed = False

    def start(self) -> "UnattendedTrainRunner":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self._lock is not None:
            self._lock.acquire()
        if self._resume_requested:
            live_pid = live_run_owner_pid(self.run_dir)
            if live_pid is not None:
                if self._lock is not None:
                    self._lock.release()
                raise ResumeConflictError(
                    f"cannot resume {self.run_dir}: run is still active under live PID {live_pid}"
                )
        if self._install_signals_opt:
            self.install_signal_handlers()
        self._start_mono = float(self._clock())
        self._last_saved_mono = self._start_mono
        self._sample_telemetry()
        self.state = "running"
        self.save_checkpoint(write_summary=False)
        return self

    def set_state(self, new_state: str, *, error: str | None = None) -> None:
        validated = _validate_state(new_state)
        if validated not in ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(f"invalid state transition {self.state!r} -> {validated!r}")
        self.state = validated
        if error is not None:
            self.last_error = str(error)
        is_term = validated in TERMINAL_STATES
        if is_term and self.finished_at_utc is None:
            self.finished_at_utc = utc_now_iso()
        self.save_checkpoint(write_summary=is_term)

    def record_step(
        self,
        step: int,
        *,
        epoch: int = 0,
        metrics: dict[str, Any] | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        mistakes: dict[str, Any] | list[dict[str, Any]] | None = None,
        vram_mb: float | None = None,
        rss_mb: float | None = None,
        force_save: bool = False,
    ) -> bool:
        if self.state in TERMINAL_STATES:
            raise ValueError(f"cannot record_step in terminal state {self.state!r}")
        valid_step = _validate_nonneg_int(step, "step")
        valid_epoch = _validate_nonneg_int(epoch, "epoch")
        if self.state == "starting":
            self.state = "running"

        self.step = max(self.step, valid_step)
        self.epoch = max(self.epoch, valid_epoch)
        ckpt_str: str | None = None
        if checkpoint is not None:
            ckpt_str = os.fspath(checkpoint)
            if isinstance(ckpt_str, bytes):
                ckpt_str = ckpt_str.decode("utf-8", errors="replace")
            self.latest_checkpoint = ckpt_str

        now = self._update_elapsed()
        self._sample_telemetry(vram_mb=vram_mb, rss_mb=rss_mb)
        ts = utc_now_iso()

        if metrics is not None:
            if not isinstance(metrics, dict):
                raise ValueError(f"metrics must be a dict, got {type(metrics).__name__}")
            self._update_best_metric(metrics)
            rec: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "ts_utc": ts,
                "step": self.step,
                "epoch": self.epoch,
                "metrics": metrics,
            }
            if ckpt_str is not None:
                rec["checkpoint"] = ckpt_str
            append_jsonl(self.metrics_path, rec)
            self.metrics_count += 1

        if mistakes is not None:
            items = [mistakes] if isinstance(mistakes, dict) else list(mistakes)
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError(f"each mistake must be a dict, got {type(item).__name__}")
                mrec = dict(item)
                mrec["schema_version"] = SCHEMA_VERSION
                mrec["ts_utc"] = ts
                mrec["step"] = self.step
                mrec["epoch"] = self.epoch
                append_jsonl(self.mistakes_path, mrec)
                self.mistakes_count += 1

        step_due = (self.step - self._last_saved_step) >= self.save_every_steps
        time_due = (now - self._last_saved_mono) >= self.save_every_s
        if force_save or step_due or time_due:
            self.save_checkpoint(write_summary=True)
            return True
        return False

    def finish(self, state: str = "completed", *, error: str | None = None) -> None:
        validated = _validate_state(state)
        if validated not in TERMINAL_STATES:
            raise ValueError(f"finish state must be terminal ({sorted(TERMINAL_STATES)}), got {validated!r}")
        try:
            if self.state not in TERMINAL_STATES:
                self.state = validated
                if error is not None:
                    self.last_error = str(error)
                self.finished_at_utc = utc_now_iso()
                self.save_checkpoint(write_summary=True)
        finally:
            self.restore_signal_handlers()
            if self._lock is not None:
                self._lock.release()

    def __enter__(self) -> "UnattendedTrainRunner":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.state in TERMINAL_STATES:
            self.restore_signal_handlers()
            if self._lock is not None:
                self._lock.release()
            return
        if exc_type is None:
            self.finish("completed")
        elif issubclass(exc_type, KeyboardInterrupt) or self.stop_requested:
            self.finish("interrupted", error=str(exc_val) if exc_val else "interrupted")
        elif issubclass(exc_type, SystemExit):
            code = exc_val.code if exc_val is not None else 0
            if code in (None, 0):
                self.finish("completed")
            else:
                self.finish("failed", error=f"SystemExit({code})")
        else:
            self.finish("failed", error=f"{exc_type.__name__}: {exc_val}")


# ---------------------------------------------------------------- CLI

def _cmd_status(args: argparse.Namespace) -> int:
    info = load_run_state(args.run_dir, cleanup_tmp=False)
    print(json.dumps(sanitize_json_value(info), allow_nan=False, sort_keys=True))
    return 0 if info["exists"] else 2


def _cmd_recover(args: argparse.Namespace) -> int:
    info = load_run_state(args.run_dir, cleanup_tmp=bool(args.cleanup_tmp))
    print(json.dumps(sanitize_json_value(info), allow_nan=False, sort_keys=True))
    return 0 if info["exists"] else 2


def _cmd_launch(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(json.dumps({"error": "missing command after --"}), file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_count = 0
    step = 0
    epoch = 0
    latest_checkpoint = None
    run_id = _make_run_id(args.job_name)
    if args.resume:
        live_pid = live_run_owner_pid(run_dir)
        if live_pid is not None:
            print(json.dumps({"error": f"cannot resume: run is still active under live PID {live_pid}"}), file=sys.stderr)
            return 4
        rec = load_run_state(run_dir, cleanup_tmp=True)
        prior_status = rec.get("status") or {}
        if isinstance(prior_status.get("run_id"), str) and prior_status["run_id"]:
            run_id = prior_status["run_id"]
        step = int(rec["step"])
        epoch = int(rec["epoch"])
        latest_checkpoint = rec["latest_checkpoint"]
        resume_count = int(rec["resume_count"]) + 1

    lock: GpuJobLock | None = None
    if args.lock_file:
        lock = GpuJobLock(args.lock_file, run_id=run_id, job_name=args.job_name)
        try:
            lock.acquire()
        except GpuLockError as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 3

    env = os.environ.copy()
    env["GVD_RUN_DIR"] = str(run_dir)
    env["GVD_RUN_ID"] = run_id
    env["GVD_JOB_NAME"] = args.job_name
    if args.lock_file:
        env["GVD_LOCK_FILE"] = str(args.lock_file)

    log_path = run_dir / "launch_stdout.log"
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
            | getattr(subprocess, "DETACHED_PROCESS", 0x8)
        )
    else:
        popen_kwargs["start_new_session"] = True

    try:
        with open(log_path, "ab") as log_fh:
            popen_kwargs["stdout"] = log_fh
            popen_kwargs["stderr"] = subprocess.STDOUT
            proc = subprocess.Popen(cmd, **popen_kwargs)
    except BaseException:
        if lock is not None:
            lock.release()
        raise

    child_pid = proc.pid
    # Intentionally detached daemon process; suppress Popen.__del__ ResourceWarning.
    proc._child_created = False  # type: ignore[attr-defined]

    if lock is not None:
        lock.transfer_pid(child_pid)

    now_iso = utc_now_iso()
    status_path = run_dir / STATUS_FILENAME
    atomic_write_json(
        status_path,
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "job_name": args.job_name,
            "state": "starting",
            "pid": child_pid,
            "started_at_utc": now_iso,
            "updated_at_utc": now_iso,
            "elapsed_s": 0.0,
            "step": step,
            "total_steps": None,
            "epoch": epoch,
            "total_epochs": None,
            "eta_s": None,
            "vram_mb": None,
            "rss_mb": None,
            "latest_checkpoint": latest_checkpoint,
            "last_error": None,
            "autosave_count": 1,
            "metrics_count": 0,
            "mistakes_count": 0,
            "resume_count": resume_count,
        },
    )

    out = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "pid": child_pid,
        "run_dir": str(run_dir),
        "status_path": str(status_path),
        "lock_file": str(args.lock_file) if args.lock_file else None,
        "log_path": str(log_path),
    }
    print(json.dumps(sanitize_json_value(out), allow_nan=False, sort_keys=True))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crash-safe unattended training runner CLI (status / recover / launch)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_status = sub.add_parser("status", help="Print JSON status of a run directory.")
    p_status.add_argument("--run-dir", required=True)
    p_status.set_defaults(func=_cmd_status)

    p_recover = sub.add_parser("recover", help="Inspect and recover a run directory.")
    p_recover.add_argument("--run-dir", required=True)
    p_recover.add_argument("--cleanup-tmp", action="store_true")
    p_recover.set_defaults(func=_cmd_recover)

    p_launch = sub.add_parser("launch", help="Launch a detached training job.")
    p_launch.add_argument("--run-dir", required=True)
    p_launch.add_argument("--job-name", required=True)
    p_launch.add_argument("--lock-file", default=None)
    p_launch.add_argument("--resume", action="store_true")
    p_launch.add_argument("cmd", nargs=argparse.REMAINDER)
    p_launch.set_defaults(func=_cmd_launch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
