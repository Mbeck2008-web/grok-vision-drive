"""Closed-loop RL Phase 1: continuous segmented drive logger (opt-in, default OFF).

Writes rolling chunks to a target directory (e.g. external USB / RAID0 bay) without
fixed 30 s clip stops:
  - Staging dir ``.staging/chunk_XXXXXX/`` holds the active chunk; consumers reading
    ``chunks/`` never see a half-written chunk.
  - Chunk rotation on ``chunk_duration_s`` or ``max_chunk_bytes`` (whichever hits first).
  - Atomic chunk finalization (``fsync`` + atomic ``chunk_meta.json`` + directory rename
    into ``chunks/chunk_XXXXXX`` + atomic ``session_manifest.json`` update).
  - Strict RFC 8259 JSONL (non-finite floats sanitized to ``null``, ``allow_nan=False``).
  - Optional rolling retention (``max_total_bytes``) and free-space guard (``min_free_bytes``).
  - Graceful ``STOP`` file handling matching ``python/collect/clip_mode.py``: finalizes
    all buffered frames atomically and sets ``stop_reason="stop_file"``.

Torch-free, offline-safe, never touches the live safety path (heartbeat/AEB/engage).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

SCHEMA_VERSION = 1
STOP_FILE_REASON = "stop_file"
LOW_DISK_REASON = "low_disk"
CLOSED_REASON = "closed"


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and numpy scalars to Python types."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    # Support numpy scalars/arrays without importing numpy unconditionally
    item_fn = getattr(obj, "item", None)
    if callable(item_fn) and not hasattr(obj, "ndim") or getattr(obj, "ndim", None) == 0:
        if callable(item_fn):
            return _sanitize_json(item_fn())
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn):
        return _sanitize_json(tolist_fn())
    return obj


def _dumps_strict(obj: Any) -> str:
    return json.dumps(_sanitize_json(obj), allow_nan=False, separators=(",", ":"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, fsync: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    data = json.dumps(_sanitize_json(payload), allow_nan=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(65536)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _row_time(row: Mapping[str, Any]) -> float:
    t = _finite_float(row.get("t"))
    if t is not None:
        return t
    ego = row.get("ego")
    if isinstance(ego, Mapping):
        sim_t = _finite_float(ego.get("sim_t"))
        if sim_t is not None:
            return sim_t
    return time.time()


def _row_sim_time(row: Mapping[str, Any]) -> float | None:
    ego = row.get("ego")
    if isinstance(ego, Mapping):
        st = _finite_float(ego.get("sim_t"))
        if st is not None:
            return st
    return _finite_float(row.get("sim_t"))


@dataclass(frozen=True)
class ContinuousLoggerConfig:
    """Configuration for ``ContinuousLogger`` (default OFF / opt-in)."""

    root_dir: Path | str
    enabled: bool = False
    session_id: str | None = None
    chunk_duration_s: float = 120.0
    max_chunk_bytes: int = 256 * 1024 * 1024
    max_total_bytes: int | None = None
    min_free_bytes: int = 0
    stop_file: Path | str | None = None
    fsync_on_finalize: bool = True

    def __post_init__(self) -> None:
        dur = _finite_float(self.chunk_duration_s)
        if dur is None or dur <= 0.0:
            raise ValueError(f"chunk_duration_s must be finite and > 0, got {self.chunk_duration_s}")
        if isinstance(self.max_chunk_bytes, bool) or int(self.max_chunk_bytes) <= 0:
            raise ValueError(f"max_chunk_bytes must be > 0, got {self.max_chunk_bytes}")
        if self.max_total_bytes is not None:
            if isinstance(self.max_total_bytes, bool) or int(self.max_total_bytes) <= 0:
                raise ValueError(f"max_total_bytes must be > 0 when set, got {self.max_total_bytes}")
        if isinstance(self.min_free_bytes, bool) or int(self.min_free_bytes) < 0:
            raise ValueError(f"min_free_bytes must be >= 0, got {self.min_free_bytes}")


class ContinuousLogger:
    """Continuous segmented drive logger with atomic chunk finalization and STOP file."""

    def __init__(self, config: ContinuousLoggerConfig) -> None:
        self.config = config
        self.root_dir = Path(config.root_dir)
        self.chunks_dir = self.root_dir / "chunks"
        self.staging_dir = self.root_dir / ".staging"
        self.manifest_path = self.root_dir / "session_manifest.json"
        self.stop_file = (
            Path(config.stop_file)
            if config.stop_file is not None
            else (self.root_dir / "STOP")
        )
        self.session_id = config.session_id or f"session_{time.strftime('%Y%m%d_%H%M%S')}"
        self.started_wall = time.time()

        self.stopped: bool = False
        self.stop_reason: str | None = None
        self._closed: bool = False
        self._global_i: int = 0
        self._chunk_seq: int = 0
        self._finalized_chunks: list[dict[str, Any]] = []

        # Active chunk handles/metadata
        self._active_dir: Path | None = None
        self._active_id: str | None = None
        self._state_fh: Any = None
        self._gt_fh: Any = None
        self._active_rows: int = 0
        self._active_bytes: int = 0
        self._active_first_i: int | None = None
        self._active_last_i: int | None = None
        self._active_t_start: float | None = None
        self._active_t_end: float | None = None
        self._active_sim_t_start: float | None = None
        self._active_sim_t_end: float | None = None

        if self.config.enabled:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self.chunks_dir.mkdir(parents=True, exist_ok=True)
            self.staging_dir.mkdir(parents=True, exist_ok=True)
            self._write_manifest(active=True)

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def __enter__(self) -> ContinuousLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def check_stop_file(self) -> bool:
        if not self.config.enabled:
            return False
        try:
            return self.stop_file.exists()
        except OSError:
            return False

    def _has_disk_space(self) -> bool:
        if self.config.min_free_bytes <= 0:
            return True
        try:
            usage = shutil.disk_usage(self.root_dir)
            return int(usage.free) >= int(self.config.min_free_bytes)
        except OSError:
            return True

    def _open_new_chunk(self) -> None:
        cid = f"chunk_{self._chunk_seq:06d}"
        self._chunk_seq += 1
        stage = self.staging_dir / cid
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        self._active_dir = stage
        self._active_id = cid
        self._state_fh = (stage / "state.jsonl").open("w", encoding="utf-8")
        self._gt_fh = None
        self._active_rows = 0
        self._active_bytes = 0
        self._active_first_i = None
        self._active_last_i = None
        self._active_t_start = None
        self._active_t_end = None
        self._active_sim_t_start = None
        self._active_sim_t_end = None

    def _close_active_handles(self) -> None:
        for fh in (self._state_fh, self._gt_fh):
            if fh is not None:
                try:
                    fh.flush()
                    if self.config.fsync_on_finalize:
                        os.fsync(fh.fileno())
                finally:
                    fh.close()
        self._state_fh = None
        self._gt_fh = None

    def _enforce_retention(self) -> None:
        cap = self.config.max_total_bytes
        if cap is None:
            return
        total = sum(int(c.get("bytes", 0)) for c in self._finalized_chunks)
        while len(self._finalized_chunks) > 1 and total > cap:
            oldest = self._finalized_chunks.pop(0)
            total -= int(oldest.get("bytes", 0))
            old_dir = self.chunks_dir / str(oldest["chunk_id"])
            shutil.rmtree(old_dir, ignore_errors=True)

    def _write_manifest(self, *, active: bool) -> None:
        if not self.config.enabled:
            return
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "started_wall": self.started_wall,
            "updated_wall": time.time(),
            "active": bool(active),
            "stop_reason": self.stop_reason,
            "chunk_duration_s": float(self.config.chunk_duration_s),
            "max_chunk_bytes": int(self.config.max_chunk_bytes),
            "total_rows": sum(int(c["n_rows"]) for c in self._finalized_chunks),
            "total_bytes": sum(int(c["bytes"]) for c in self._finalized_chunks),
            "n_chunks": len(self._finalized_chunks),
            "chunks": list(self._finalized_chunks),
        }
        _atomic_write_json(self.manifest_path, manifest, fsync=self.config.fsync_on_finalize)

    def _finalize_active_chunk(self) -> dict[str, Any] | None:
        if self._active_dir is None or self._active_id is None:
            return None
        stage = self._active_dir
        cid = self._active_id
        n_rows = self._active_rows
        has_gt = self._gt_fh is not None
        self._close_active_handles()

        self._active_dir = None
        self._active_id = None

        if n_rows <= 0:
            shutil.rmtree(stage, ignore_errors=True)
            return None

        state_path = stage / "state.jsonl"
        gt_path = stage / "gt.jsonl"
        state_bytes = state_path.stat().st_size
        state_sha = _sha256_file(state_path)
        gt_bytes = gt_path.stat().st_size if has_gt and gt_path.is_file() else 0
        gt_sha = _sha256_file(gt_path) if has_gt and gt_path.is_file() else None

        t0 = float(self._active_t_start) if self._active_t_start is not None else 0.0
        t1 = float(self._active_t_end) if self._active_t_end is not None else t0
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "chunk_id": cid,
            "status": "finalized",
            "first_i": int(self._active_first_i or 0),
            "last_i": int(self._active_last_i or 0),
            "n_rows": int(n_rows),
            "t_start": t0,
            "t_end": t1,
            "span_s": max(0.0, t1 - t0),
            "sim_t_start": self._active_sim_t_start,
            "sim_t_end": self._active_sim_t_end,
            "state_file": "state.jsonl",
            "state_sha256": state_sha,
            "gt_file": "gt.jsonl" if gt_sha is not None else None,
            "gt_sha256": gt_sha,
            "bytes": int(state_bytes + gt_bytes),
            "finalized_wall": time.time(),
        }
        _atomic_write_json(stage / "chunk_meta.json", meta, fsync=self.config.fsync_on_finalize)

        dest = self.chunks_dir / cid
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(stage, dest)

        self._finalized_chunks.append(meta)
        self._enforce_retention()
        self._write_manifest(active=not (self.stopped or self._closed))
        return meta

    def _trigger_stop(self, reason: str) -> None:
        self.stopped = True
        self.stop_reason = reason
        self._finalize_active_chunk()
        self._write_manifest(active=False)

    def poll_stop(self) -> bool:
        """Check STOP file and disk guard; finalize cleanly if triggered."""
        if not self.config.enabled or self._closed:
            return True
        if self.stopped:
            return True
        if self.check_stop_file():
            self._trigger_stop(STOP_FILE_REASON)
            return True
        if not self._has_disk_space():
            self._trigger_stop(LOW_DISK_REASON)
            return True
        return False

    def rotate(self) -> dict[str, Any] | None:
        """Atomically finalize the current chunk (if non-empty)."""
        if not self.config.enabled or self._closed:
            return None
        return self._finalize_active_chunk()

    def log_frame(
        self,
        state_row: Mapping[str, Any],
        *,
        gt_row: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append one frame to the active chunk, rotating atomically when needed.

        Returns the written record metadata (``chunk_id``, ``i``, ``t``) or ``None``
        when disabled, stopped, or closed.
        """
        if not self.config.enabled or self._closed or self.stopped:
            return None
        if self.poll_stop():
            return None

        t = _row_time(state_row)
        sim_t = _row_sim_time(state_row)

        # Rotate before appending if the active chunk reached duration or byte ceiling
        if self._active_dir is not None and self._active_rows > 0:
            dur_hit = (
                self._active_t_start is not None
                and (t - self._active_t_start) >= float(self.config.chunk_duration_s)
            )
            bytes_hit = self._active_bytes >= int(self.config.max_chunk_bytes)
            if dur_hit or bytes_hit:
                self._finalize_active_chunk()

        if self._active_dir is None:
            self._open_new_chunk()

        idx = self._global_i
        self._global_i += 1

        out_row = dict(state_row)
        if "i" in out_row and out_row["i"] != idx:
            out_row.setdefault("source_i", out_row["i"])
        out_row["i"] = idx
        out_row["t"] = t

        line = _dumps_strict(out_row) + "\n"
        self._state_fh.write(line)
        self._active_bytes += len(line.encode("utf-8"))

        if gt_row is not None:
            if self._gt_fh is None:
                assert self._active_dir is not None
                self._gt_fh = (self._active_dir / "gt.jsonl").open("w", encoding="utf-8")
            out_gt = dict(gt_row)
            out_gt["i"] = idx
            out_gt.setdefault("t", t)
            gt_line = _dumps_strict(out_gt) + "\n"
            self._gt_fh.write(gt_line)
            self._active_bytes += len(gt_line.encode("utf-8"))

        self._active_rows += 1
        if self._active_first_i is None:
            self._active_first_i = idx
        self._active_last_i = idx
        if self._active_t_start is None:
            self._active_t_start = t
        self._active_t_end = t
        if sim_t is not None:
            if self._active_sim_t_start is None:
                self._active_sim_t_start = sim_t
            self._active_sim_t_end = sim_t

        return {"chunk_id": self._active_id, "i": idx, "t": t}

    def close(self) -> None:
        if not self.config.enabled or self._closed:
            return
        self._closed = True
        if self.stop_reason is None:
            self.stop_reason = CLOSED_REASON
        self._finalize_active_chunk()
        self._write_manifest(active=False)


def load_session_chunks(session_dir: Path | str) -> list[dict[str, Any]]:
    """Return finalized chunk metadata dicts sorted by chunk_id.

    Ignores ``.staging/`` and any unfinalized directories lacking a valid
    ``chunk_meta.json`` with ``status == "finalized"`` and ``state.jsonl``.
    """
    root = Path(session_dir)
    chunks_root = root / "chunks"
    if not chunks_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(chunks_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        meta_path = child / "chunk_meta.json"
        state_path = child / "state.jsonl"
        if not (meta_path.is_file() and state_path.is_file()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("status") != "finalized":
            continue
        out.append(meta)
    return out


def iter_session_rows(session_dir: Path | str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream ``(chunk_id, row)`` seamlessly across all finalized chunks in order."""
    root = Path(session_dir)
    for meta in load_session_chunks(root):
        cid = str(meta["chunk_id"])
        state_path = root / "chunks" / cid / str(meta.get("state_file") or "state.jsonl")
        with state_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                item = json.loads(s)
                if isinstance(item, dict):
                    yield cid, item


def iter_session_gt_rows(session_dir: Path | str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream ``(chunk_id, gt_row)`` across all finalized chunks that contain ``gt.jsonl``."""
    root = Path(session_dir)
    for meta in load_session_chunks(root):
        gt_name = meta.get("gt_file")
        if not gt_name:
            continue
        cid = str(meta["chunk_id"])
        gt_path = root / "chunks" / cid / str(gt_name)
        if not gt_path.is_file():
            continue
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                item = json.loads(s)
                if isinstance(item, dict):
                    yield cid, item


def extract_session_context(
    session_dir: Path | str,
    *,
    event_t_start: float,
    event_t_end: float,
    pre_s: float = 15.0,
    post_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Extract chronological state rows covering ``[event_t_start - pre_s, event_t_end + post_s]``
    across chunk boundaries without loading unrelated chunks.
    """
    rows, _gt = extract_session_context_with_gt(
        session_dir,
        event_t_start=event_t_start,
        event_t_end=event_t_end,
        pre_s=pre_s,
        post_s=post_s,
    )
    return rows


def extract_session_context_with_gt(
    session_dir: Path | str,
    *,
    event_t_start: float,
    event_t_end: float,
    pre_s: float = 15.0,
    post_s: float = 5.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract chronological ``(state_rows, gt_rows)`` across chunk boundaries."""
    w0 = float(event_t_start) - max(0.0, float(pre_s))
    w1 = float(event_t_end) + max(0.0, float(post_s))
    root = Path(session_dir)
    chunks = load_session_chunks(root)
    # Include the last chunk strictly before w0 (if any) so discrete-rate
    # recordings can bracket w0 and guarantee >= pre_s run-up coverage.
    selected_indices: list[int] = []
    last_before_idx: int | None = None
    for idx_c, meta in enumerate(chunks):
        c_t0 = _finite_float(meta.get("t_start"))
        c_t1 = _finite_float(meta.get("t_end"))
        if c_t1 is not None and c_t1 < w0 - 1e-9:
            last_before_idx = idx_c
            continue
        if c_t0 is not None and c_t0 > w1 + 1e-9:
            continue
        selected_indices.append(idx_c)
    if last_before_idx is not None and selected_indices:
        selected_indices = [last_before_idx] + selected_indices

    state_out: list[dict[str, Any]] = []
    gt_out: list[dict[str, Any]] = []
    kept_ids: set[int] = set()
    last_state_before: dict[str, Any] | None = None

    for idx_c in selected_indices:
        meta = chunks[idx_c]
        cid = str(meta["chunk_id"])
        state_path = root / "chunks" / cid / str(meta.get("state_file") or "state.jsonl")
        with state_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                item = json.loads(s)
                if not isinstance(item, dict):
                    continue
                t = _finite_float(item.get("t"))
                if t is None:
                    continue
                if t < w0 - 1e-9:
                    last_state_before = item
                elif t <= w1 + 1e-9:
                    if not state_out and t > w0 + 1e-9 and last_state_before is not None:
                        state_out.append(last_state_before)
                        if isinstance(last_state_before.get("i"), int):
                            kept_ids.add(last_state_before["i"])
                    state_out.append(item)
                    if isinstance(item.get("i"), int):
                        kept_ids.add(item["i"])

    for idx_c in selected_indices:
        meta = chunks[idx_c]
        gt_name = meta.get("gt_file")
        if not gt_name:
            continue
        cid = str(meta["chunk_id"])
        gt_path = root / "chunks" / cid / str(gt_name)
        if not gt_path.is_file():
            continue
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                g = json.loads(s)
                if not isinstance(g, dict):
                    continue
                gi = g.get("i")
                gt_t = _finite_float(g.get("t"))
                if (isinstance(gi, int) and gi in kept_ids) or (
                    not kept_ids and gt_t is not None and w0 - 1e-9 <= gt_t <= w1 + 1e-9
                ):
                    gt_out.append(g)
    return state_out, gt_out
