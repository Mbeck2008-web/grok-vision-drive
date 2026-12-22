"""Crash-safe continuous closed-loop BeamNG session recorder and episode indexer.

Records arbitrarily long closed-loop driving sessions as sequential crash-safe
JSONL chunks (not fixed 30 s clips) with strictly monotonic zero-gap timestamp
tracking, attaches good/non_ideal/bad/critical action spans, and exports
contiguous hindsight-relabel segments that guarantee >= 15 s pre-event run-up
context (or cleanly flag insufficient run-up).

Pure stdlib + numpy only (torch-free, beamngpy-free, cv2-free, 0 VRAM, Windows-safe).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ACTION_QUALITIES: tuple[str, ...] = ("good", "non_ideal", "bad", "critical")
MANIFEST_FILENAME = "session_manifest.json"
SPANS_FILENAME = "spans.jsonl"
DEFAULT_MIN_PRE_EVENT_S = 15.0
DEFAULT_POST_EVENT_S = 5.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float, got bool {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _recover_jsonl_file(
    path: Path,
    validator: Any = None,
) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL file, recovering cleanly from torn tail lines and corrupt mid-file lines.

    - A corrupt/incomplete **tail** line (crash mid-write) is truncated on disk so
      subsequent appends stay well-formed.
    - A corrupt **middle** line followed by valid lines is skipped without discarding
      the subsequent good records.
    - When ``validator`` is supplied (e.g. ``FrameRecord.from_dict``), records missing
      required keys or with invalid field types are treated as corrupt.

    Returns ``(parsed_records, dropped_corrupt_lines)``.
    """
    if not path.exists():
        return [], 0
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return [], 0

    lines = raw_bytes.splitlines(keepends=True)
    parsed_per_line: list[tuple[bool, dict[str, Any] | None, int]] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            parsed_per_line.append((True, None, len(raw_line)))
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSONL record must be an object")
            if validator is not None:
                validator(obj)
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            parsed_per_line.append((False, None, len(raw_line)))
            continue
        parsed_per_line.append((True, obj, len(raw_line)))

    # Find last valid non-empty record to distinguish torn tail from mid-file corruption.
    last_good_idx = -1
    for idx, (ok, obj, _) in enumerate(parsed_per_line):
        if ok and obj is not None:
            last_good_idx = idx

    records: list[dict[str, Any]] = []
    dropped = 0
    has_torn_tail = False
    valid_byte_end = 0
    offset = 0
    for idx, (ok, obj, length) in enumerate(parsed_per_line):
        if ok:
            if obj is not None:
                records.append(obj)
            offset += length
            if idx <= last_good_idx:
                valid_byte_end = offset
        else:
            dropped += 1
            offset += length
            if idx > last_good_idx:
                has_torn_tail = True

    if has_torn_tail:
        with open(path, "r+b") as fh:
            fh.truncate(valid_byte_end)
            fh.flush()
            os.fsync(fh.fileno())

    return records, dropped


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecorderConfig:
    """Configuration for :class:`ContinuousSessionRecorder`."""

    chunk_max_frames: int = 1000
    chunk_max_duration_s: float = 120.0
    max_gap_s: float = 0.25  # frame-to-frame dt > max_gap_s is flagged as a recording gap
    min_pre_event_s: float = DEFAULT_MIN_PRE_EVENT_S
    post_event_s: float = DEFAULT_POST_EVENT_S
    fsync_on_flush: bool = False  # set True for strict per-frame fsync

    def __post_init__(self) -> None:
        if isinstance(self.chunk_max_frames, bool) or self.chunk_max_frames < 1:
            raise ValueError(f"chunk_max_frames must be >= 1, got {self.chunk_max_frames!r}")
        _require_finite(self.chunk_max_duration_s, "chunk_max_duration_s")
        if self.chunk_max_duration_s <= 0.0:
            raise ValueError("chunk_max_duration_s must be > 0")
        _require_finite(self.max_gap_s, "max_gap_s")
        if self.max_gap_s <= 0.0:
            raise ValueError("max_gap_s must be > 0")
        _require_finite(self.min_pre_event_s, "min_pre_event_s")
        if self.min_pre_event_s < 0.0:
            raise ValueError("min_pre_event_s must be >= 0")
        _require_finite(self.post_event_s, "post_event_s")
        if self.post_event_s < 0.0:
            raise ValueError("post_event_s must be >= 0")


@dataclass(frozen=True)
class FrameRecord:
    """One monotonic closed-loop telemetry/control frame."""

    frame_index: int
    ts_s: float
    speed_mps: float
    steer: float
    throttle: float
    brake: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "ts_s": self.ts_s,
            "speed_mps": self.speed_mps,
            "steer": self.steer,
            "throttle": self.throttle,
            "brake": self.brake,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameRecord:
        meta = data.get("metadata")
        return cls(
            frame_index=int(data["frame_index"]),
            ts_s=_require_finite(data["ts_s"], "ts_s"),
            speed_mps=_require_finite(data.get("speed_mps", 0.0), "speed_mps"),
            steer=_require_finite(data.get("steer", 0.0), "steer"),
            throttle=_require_finite(data.get("throttle", 0.0), "throttle"),
            brake=_require_finite(data.get("brake", 0.0), "brake"),
            metadata=dict(meta) if isinstance(meta, Mapping) else {},
        )


@dataclass(frozen=True)
class ChunkMeta:
    """Index entry for one sequential JSONL chunk file."""

    chunk_id: int
    filename: str
    start_frame_index: int
    end_frame_index: int
    start_ts_s: float
    end_ts_s: float
    frame_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "start_frame_index": self.start_frame_index,
            "end_frame_index": self.end_frame_index,
            "start_ts_s": self.start_ts_s,
            "end_ts_s": self.end_ts_s,
            "frame_count": self.frame_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChunkMeta:
        return cls(
            chunk_id=int(data["chunk_id"]),
            filename=str(data["filename"]),
            start_frame_index=int(data["start_frame_index"]),
            end_frame_index=int(data["end_frame_index"]),
            start_ts_s=_require_finite(data["start_ts_s"], "start_ts_s"),
            end_ts_s=_require_finite(data["end_ts_s"], "end_ts_s"),
            frame_count=int(data["frame_count"]),
        )


@dataclass(frozen=True)
class TimestampGap:
    """Detected recording discontinuity where ``dt_s > max_gap_s``."""

    prev_frame_index: int
    frame_index: int
    start_ts_s: float
    end_ts_s: float
    gap_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prev_frame_index": self.prev_frame_index,
            "frame_index": self.frame_index,
            "start_ts_s": self.start_ts_s,
            "end_ts_s": self.end_ts_s,
            "gap_s": self.gap_s,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TimestampGap:
        return cls(
            prev_frame_index=int(data["prev_frame_index"]),
            frame_index=int(data["frame_index"]),
            start_ts_s=_require_finite(data["start_ts_s"], "start_ts_s"),
            end_ts_s=_require_finite(data["end_ts_s"], "end_ts_s"),
            gap_s=_require_finite(data["gap_s"], "gap_s"),
        )


@dataclass(frozen=True)
class ActionSpan:
    """Labeled good / non_ideal / bad / critical action span on the session timeline."""

    span_id: str
    start_ts_s: float
    end_ts_s: float
    quality: str
    label: str
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.span_id or not isinstance(self.span_id, str):
            raise ValueError("span_id must be a non-empty string")
        s = _require_finite(self.start_ts_s, "start_ts_s")
        e = _require_finite(self.end_ts_s, "end_ts_s")
        if e < s:
            raise ValueError(f"end_ts_s ({e}) must be >= start_ts_s ({s})")
        if self.quality not in ACTION_QUALITIES:
            raise ValueError(f"quality must be one of {ACTION_QUALITIES}, got {self.quality!r}")
        if not self.label or not isinstance(self.label, str):
            raise ValueError("label must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "start_ts_s": self.start_ts_s,
            "end_ts_s": self.end_ts_s,
            "quality": self.quality,
            "label": self.label,
            "notes": self.notes,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSpan:
        meta = data.get("metadata")
        return cls(
            span_id=str(data["span_id"]),
            start_ts_s=_require_finite(data["start_ts_s"], "start_ts_s"),
            end_ts_s=_require_finite(data["end_ts_s"], "end_ts_s"),
            quality=str(data["quality"]),
            label=str(data["label"]),
            notes=str(data.get("notes", "")),
            metadata=dict(meta) if isinstance(meta, Mapping) else {},
        )


@dataclass(frozen=True)
class HindsightSegment:
    """Contiguous hindsight-relabel segment anchored on an :class:`ActionSpan`."""

    span: ActionSpan
    session_id: str
    frames: tuple[FrameRecord, ...]
    chunk_ids: tuple[int, ...]
    requested_pre_event_s: float
    actual_pre_event_s: float
    actual_post_event_s: float
    max_internal_dt_s: float
    insufficient_runup: bool
    insufficient_runup_reason: str | None
    mean_speed_mps: float
    max_abs_steer: float

    @property
    def has_sufficient_runup(self) -> bool:
        return not self.insufficient_runup

    @property
    def start_ts_s(self) -> float | None:
        return self.frames[0].ts_s if self.frames else None

    @property
    def end_ts_s(self) -> float | None:
        return self.frames[-1].ts_s if self.frames else None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "span": self.span.to_dict(),
            "frame_count": len(self.frames),
            "chunk_ids": list(self.chunk_ids),
            "start_ts_s": self.start_ts_s,
            "end_ts_s": self.end_ts_s,
            "requested_pre_event_s": self.requested_pre_event_s,
            "actual_pre_event_s": self.actual_pre_event_s,
            "actual_post_event_s": self.actual_post_event_s,
            "max_internal_dt_s": self.max_internal_dt_s,
            "insufficient_runup": self.insufficient_runup,
            "insufficient_runup_reason": self.insufficient_runup_reason,
            "mean_speed_mps": self.mean_speed_mps,
            "max_abs_steer": self.max_abs_steer,
        }


@dataclass(frozen=True)
class EpisodeIndex:
    """Compact summary index for a continuous recorded session."""

    session_id: str
    session_dir: str
    total_frames: int
    start_ts_s: float | None
    end_ts_s: float | None
    duration_s: float
    chunk_count: int
    gap_count: int
    recovered_corrupt_lines: int
    span_counts_by_quality: dict[str, int]
    hindsight_ready_count: int
    hindsight_insufficient_runup_count: int
    chunks: tuple[ChunkMeta, ...]
    gaps: tuple[TimestampGap, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "session_dir": self.session_dir,
            "total_frames": self.total_frames,
            "start_ts_s": self.start_ts_s,
            "end_ts_s": self.end_ts_s,
            "duration_s": self.duration_s,
            "chunk_count": self.chunk_count,
            "gap_count": self.gap_count,
            "recovered_corrupt_lines": self.recovered_corrupt_lines,
            "span_counts_by_quality": dict(self.span_counts_by_quality),
            "hindsight_ready_count": self.hindsight_ready_count,
            "hindsight_insufficient_runup_count": self.hindsight_insufficient_runup_count,
            "chunks": [c.to_dict() for c in self.chunks],
            "gaps": [g.to_dict() for g in self.gaps],
        }


# ---------------------------------------------------------------------------
# Continuous session recorder & indexer
# ---------------------------------------------------------------------------


class ContinuousSessionRecorder:
    """Crash-safe streaming chunked recorder and hindsight segment exporter."""

    def __init__(
        self,
        session_dir: str | Path,
        session_id: str,
        *,
        config: RecorderConfig | None = None,
    ) -> None:
        if not session_id or not isinstance(session_id, str):
            raise ValueError("session_id must be a non-empty string")
        self._dir = Path(session_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._session_id = session_id
        self._config = config if config is not None else RecorderConfig()

        self._chunks: list[ChunkMeta] = []
        self._gaps: list[TimestampGap] = []
        self._spans: list[ActionSpan] = []
        self._total_frames: int = 0
        self._next_frame_index: int = 0
        self._last_ts_s: float | None = None
        self._recovered_corrupt_lines: int = 0

        self._active_chunk_id: int | None = None
        self._active_chunk_fh: Any = None
        self._active_chunk_start_frame: int = 0
        self._active_chunk_start_ts: float = 0.0
        self._active_chunk_end_ts: float = 0.0
        self._active_chunk_frames: int = 0

        self._recover_or_init()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def session_dir(self) -> Path:
        return self._dir

    @property
    def config(self) -> RecorderConfig:
        return self._config

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def chunks(self) -> tuple[ChunkMeta, ...]:
        return tuple(self._chunks)

    @property
    def gaps(self) -> tuple[TimestampGap, ...]:
        return tuple(self._gaps)

    @property
    def spans(self) -> tuple[ActionSpan, ...]:
        return tuple(self._spans)

    @property
    def recovered_corrupt_lines(self) -> int:
        return self._recovered_corrupt_lines

    def _chunk_filename(self, chunk_id: int) -> str:
        return f"chunk_{chunk_id:06d}.jsonl"

    def _recover_or_init(self) -> None:
        """Rebuild state cleanly from chunk files and spans.jsonl on reopen or after a crash."""
        manifest_path = self._dir / MANIFEST_FILENAME
        if manifest_path.is_file():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                existing_manifest = None
            if isinstance(existing_manifest, dict):
                existing_sid = existing_manifest.get("session_id")
                if isinstance(existing_sid, str) and existing_sid and existing_sid != self._session_id:
                    raise ValueError(
                        f"session_id mismatch on reopen: existing={existing_sid!r}, requested={self._session_id!r}"
                    )

        numbered_chunks: list[tuple[int, Path]] = []
        for path in sorted(self._dir.glob("chunk_*.jsonl")):
            stem = path.stem  # chunk_000000
            try:
                cid = int(stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            numbered_chunks.append((cid, path))
        numbered_chunks.sort(key=lambda item: item[0])

        if numbered_chunks:
            present_cids = {cid for cid, _ in numbered_chunks}
            max_cid = numbered_chunks[-1][0]
            missing_cids = [c for c in range(0, max_cid + 1) if c not in present_cids]
            if missing_cids:
                raise ValueError(f"missing chunk file(s) in session directory: {missing_cids}")

        rebuilt_chunks: list[ChunkMeta] = []
        rebuilt_gaps: list[TimestampGap] = []
        total_frames = 0
        prev_ts: float | None = None
        prev_frame_idx = -1
        dropped_total = 0

        for idx_pos, (cid, path) in enumerate(numbered_chunks):
            rows, dropped = _recover_jsonl_file(path, validator=FrameRecord.from_dict)
            dropped_total += dropped
            if not rows:
                if idx_pos < len(numbered_chunks) - 1:
                    raise ValueError(
                        f"middle chunk {path.name} has zero valid frames while later chunks exist"
                    )
                continue
            first_f = FrameRecord.from_dict(rows[0])
            last_f = FrameRecord.from_dict(rows[-1])
            for row in rows:
                fr = FrameRecord.from_dict(row)
                if prev_ts is not None:
                    dt = fr.ts_s - prev_ts
                    if dt > self._config.max_gap_s:
                        rebuilt_gaps.append(
                            TimestampGap(
                                prev_frame_index=prev_frame_idx,
                                frame_index=fr.frame_index,
                                start_ts_s=prev_ts,
                                end_ts_s=fr.ts_s,
                                gap_s=dt,
                            )
                        )
                prev_ts = fr.ts_s
                prev_frame_idx = fr.frame_index
            rebuilt_chunks.append(
                ChunkMeta(
                    chunk_id=cid,
                    filename=path.name,
                    start_frame_index=first_f.frame_index,
                    end_frame_index=last_f.frame_index,
                    start_ts_s=first_f.ts_s,
                    end_ts_s=last_f.ts_s,
                    frame_count=len(rows),
                )
            )
            total_frames += len(rows)

        span_rows, dropped_spans = _recover_jsonl_file(self._dir / SPANS_FILENAME, validator=ActionSpan.from_dict)
        dropped_total += dropped_spans

        self._chunks = rebuilt_chunks
        self._gaps = rebuilt_gaps
        self._spans = [ActionSpan.from_dict(r) for r in span_rows]
        self._total_frames = total_frames
        self._next_frame_index = max(total_frames, prev_frame_idx + 1)
        self._last_ts_s = prev_ts
        self._recovered_corrupt_lines = dropped_total
        self._write_manifest()

    def _write_manifest(self) -> None:
        manifest = {
            "session_id": self._session_id,
            "total_frames": self._total_frames,
            "max_gap_s": self._config.max_gap_s,
            "chunk_max_frames": self._config.chunk_max_frames,
            "chunk_max_duration_s": self._config.chunk_max_duration_s,
            "chunks": [c.to_dict() for c in self._chunks],
            "gaps": [g.to_dict() for g in self._gaps],
            "span_count": len(self._spans),
        }
        _atomic_write_json(self._dir / MANIFEST_FILENAME, manifest)

    def _open_next_chunk(self, first_frame_idx: int, first_ts_s: float) -> None:
        self._close_active_chunk()
        next_cid = (self._chunks[-1].chunk_id + 1) if self._chunks else 0
        fname = self._chunk_filename(next_cid)
        path = self._dir / fname
        self._active_chunk_fh = open(path, "ab")
        self._active_chunk_id = next_cid
        self._active_chunk_start_frame = first_frame_idx
        self._active_chunk_start_ts = first_ts_s
        self._active_chunk_end_ts = first_ts_s
        self._active_chunk_frames = 0

    def _sync_active_chunk_meta(self) -> None:
        if self._active_chunk_id is None or self._active_chunk_frames == 0:
            return
        meta = ChunkMeta(
            chunk_id=self._active_chunk_id,
            filename=self._chunk_filename(self._active_chunk_id),
            start_frame_index=self._active_chunk_start_frame,
            end_frame_index=self._active_chunk_start_frame + self._active_chunk_frames - 1,
            start_ts_s=self._active_chunk_start_ts,
            end_ts_s=self._active_chunk_end_ts,
            frame_count=self._active_chunk_frames,
        )
        if self._chunks and self._chunks[-1].chunk_id == self._active_chunk_id:
            self._chunks[-1] = meta
        else:
            self._chunks.append(meta)

    def _close_active_chunk(self) -> None:
        if self._active_chunk_fh is not None:
            self._active_chunk_fh.flush()
            if self._config.fsync_on_flush:
                os.fsync(self._active_chunk_fh.fileno())
            self._active_chunk_fh.close()
            self._active_chunk_fh = None
        self._sync_active_chunk_meta()
        self._active_chunk_id = None
        self._active_chunk_frames = 0

    def append_frame(
        self,
        ts_s: float,
        *,
        speed_mps: float = 0.0,
        steer: float = 0.0,
        throttle: float = 0.0,
        brake: float = 0.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> FrameRecord:
        """Append one strictly monotonic frame, rolling chunks without gaps."""
        t = _require_finite(ts_s, "ts_s")
        spd = _require_finite(speed_mps, "speed_mps")
        st = _require_finite(steer, "steer")
        th = _require_finite(throttle, "throttle")
        br = _require_finite(brake, "brake")

        if self._last_ts_s is not None and t <= self._last_ts_s:
            raise ValueError(
                f"non-monotonic timestamp: ts_s={t} <= prev_ts_s={self._last_ts_s}"
            )

        frame_idx = self._next_frame_index
        self._next_frame_index += 1
        if self._last_ts_s is not None:
            dt = t - self._last_ts_s
            if dt > self._config.max_gap_s:
                self._gaps.append(
                    TimestampGap(
                        prev_frame_index=frame_idx - 1,
                        frame_index=frame_idx,
                        start_ts_s=self._last_ts_s,
                        end_ts_s=t,
                        gap_s=dt,
                    )
                )

        # Roll chunk if needed before writing this frame.
        need_new_chunk = self._active_chunk_fh is None
        if not need_new_chunk:
            if self._active_chunk_frames >= self._config.chunk_max_frames:
                need_new_chunk = True
            elif (t - self._active_chunk_start_ts) >= self._config.chunk_max_duration_s:
                need_new_chunk = True
        if need_new_chunk:
            self._open_next_chunk(frame_idx, t)

        rec = FrameRecord(
            frame_index=frame_idx,
            ts_s=t,
            speed_mps=spd,
            steer=st,
            throttle=th,
            brake=br,
            metadata=dict(metadata) if metadata is not None else {},
        )
        line = (json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        self._active_chunk_fh.write(line)
        self._active_chunk_fh.flush()
        if self._config.fsync_on_flush:
            os.fsync(self._active_chunk_fh.fileno())

        self._active_chunk_frames += 1
        self._active_chunk_end_ts = t
        self._total_frames += 1
        self._last_ts_s = t
        self._sync_active_chunk_meta()
        return rec

    def add_span(self, span: ActionSpan) -> ActionSpan:
        """Persist a labeled good / non_ideal / bad / critical action span."""
        line = (json.dumps(span.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with open(self._dir / SPANS_FILENAME, "ab") as fh:
            fh.write(line)
            fh.flush()
            if self._config.fsync_on_flush:
                os.fsync(fh.fileno())
        self._spans.append(span)
        self._write_manifest()
        return span

    def flush(self) -> None:
        """Flush active chunk and atomically update ``session_manifest.json``."""
        if self._active_chunk_fh is not None:
            self._active_chunk_fh.flush()
            if self._config.fsync_on_flush:
                os.fsync(self._active_chunk_fh.fileno())
        self._sync_active_chunk_meta()
        self._write_manifest()

    def close(self) -> None:
        """Flush, close active chunk, and persist final manifest."""
        self._close_active_chunk()
        self._write_manifest()

    def __enter__(self) -> ContinuousSessionRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -----------------------------------------------------------------------
    # Contiguous hindsight-relabel segment extraction & indexing
    # -----------------------------------------------------------------------

    def _load_frames_in_window(
        self, window_start_s: float, window_end_s: float
    ) -> tuple[list[FrameRecord], list[int]]:
        """Stream only overlapping chunks from disk to collect frames in ``[window_start_s, window_end_s]``."""
        self.flush()
        frames: list[FrameRecord] = []
        used_cids: list[int] = []
        for meta in self._chunks:
            if meta.end_ts_s < window_start_s or meta.start_ts_s > window_end_s:
                continue
            path = self._dir / meta.filename
            if not path.exists():
                continue
            chunk_hit = False
            with open(path, "rb") as fh:
                for raw_line in fh:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    try:
                        fr = FrameRecord.from_dict(obj)
                    except (KeyError, ValueError, TypeError):
                        continue
                    if window_start_s <= fr.ts_s <= window_end_s:
                        frames.append(fr)
                        chunk_hit = True
            if chunk_hit:
                used_cids.append(meta.chunk_id)
        return frames, used_cids

    def extract_hindsight_segment(
        self,
        span: ActionSpan,
        *,
        min_pre_event_s: float | None = None,
        post_event_s: float | None = None,
    ) -> HindsightSegment:
        """Extract a contiguous hindsight-relabel segment with >= ``min_pre_event_s`` run-up.

        Stitches seamlessly across chunk boundaries. Never stitches across a
        recording gap (> ``max_gap_s``); if a gap or the session start prevents
        achieving ``min_pre_event_s`` of contiguous run-up before ``span.start_ts_s``,
        sets ``insufficient_runup=True`` with a clear reason.
        """
        req_pre = self._config.min_pre_event_s if min_pre_event_s is None else _require_finite(min_pre_event_s, "min_pre_event_s")
        req_post = self._config.post_event_s if post_event_s is None else _require_finite(post_event_s, "post_event_s")
        if req_pre < 0.0:
            raise ValueError("min_pre_event_s must be >= 0")
        if req_post < 0.0:
            raise ValueError("post_event_s must be >= 0")

        win_start = span.start_ts_s - req_pre
        win_end = span.end_ts_s + req_post
        # Pad left by max_gap_s so off-grid frame timestamps still include the
        # bounding frame at or just before win_start when contiguous.
        pad_start = win_start - self._config.max_gap_s
        raw_frames, chunk_ids = self._load_frames_in_window(pad_start, win_end)

        if not raw_frames:
            return HindsightSegment(
                span=span,
                session_id=self._session_id,
                frames=(),
                chunk_ids=(),
                requested_pre_event_s=req_pre,
                actual_pre_event_s=0.0,
                actual_post_event_s=0.0,
                max_internal_dt_s=0.0,
                insufficient_runup=True,
                insufficient_runup_reason="no_frames_in_window",
                mean_speed_mps=0.0,
                max_abs_steer=0.0,
            )

        # Find the first frame at or after span.start_ts_s.
        anchor_idx: int | None = None
        for i, fr in enumerate(raw_frames):
            if fr.ts_s >= span.start_ts_s:
                anchor_idx = i
                break
        if anchor_idx is None:
            return HindsightSegment(
                span=span,
                session_id=self._session_id,
                frames=(),
                chunk_ids=(),
                requested_pre_event_s=req_pre,
                actual_pre_event_s=0.0,
                actual_post_event_s=0.0,
                max_internal_dt_s=0.0,
                insufficient_runup=True,
                insufficient_runup_reason="event_after_session_end",
                mean_speed_mps=0.0,
                max_abs_steer=0.0,
            )

        # Walk backward from anchor while frame-to-frame dt <= max_gap_s,
        # stopping once we reach the first frame at or before win_start.
        gap_cut_pre = False
        left = anchor_idx
        while left > 0 and raw_frames[left].ts_s > win_start:
            dt = raw_frames[left].ts_s - raw_frames[left - 1].ts_s
            if dt > self._config.max_gap_s:
                gap_cut_pre = True
                break
            left -= 1

        # Walk forward from anchor while frame-to-frame dt <= max_gap_s.
        right = anchor_idx
        while right + 1 < len(raw_frames):
            dt = raw_frames[right + 1].ts_s - raw_frames[right].ts_s
            if dt > self._config.max_gap_s:
                break
            right += 1

        contig = raw_frames[left : right + 1]
        actual_pre = max(0.0, span.start_ts_s - contig[0].ts_s)
        actual_post = max(0.0, contig[-1].ts_s - span.end_ts_s)

        if len(contig) >= 2:
            ts_arr = np.asarray([f.ts_s for f in contig], dtype=np.float64)
            max_dt = float(np.max(np.diff(ts_arr)))
        else:
            max_dt = 0.0

        speeds = np.asarray([f.speed_mps for f in contig], dtype=np.float64)
        steers = np.asarray([abs(f.steer) for f in contig], dtype=np.float64)
        mean_speed = float(np.mean(speeds))
        max_abs_steer = float(np.max(steers))

        # Determine whether the pre-event run-up guarantee holds (allowing 1 frame-step tolerance? No: strict >= req_pre - 1e-6).
        eps = 1e-6
        gap_in_pre_window = gap_cut_pre or any(
            g.start_ts_s < span.start_ts_s and g.end_ts_s > win_start for g in self._gaps
        )
        if raw_frames[anchor_idx].ts_s > span.end_ts_s + self._config.max_gap_s:
            insufficient = True
            reason = "no_frames_in_span"
        elif actual_pre < req_pre - eps:
            insufficient = True
            reason = (
                "recording_gap_truncated_runup"
                if gap_in_pre_window
                else "session_start_within_pre_event_window"
            )
        else:
            insufficient = False
            reason = None

        # Narrow chunk_ids to chunks that actually contributed frames to contig.
        c_start, c_end = contig[0].ts_s, contig[-1].ts_s
        contig_cids = tuple(
            m.chunk_id
            for m in self._chunks
            if m.chunk_id in chunk_ids and not (m.end_ts_s < c_start or m.start_ts_s > c_end)
        )

        return HindsightSegment(
            span=span,
            session_id=self._session_id,
            frames=tuple(contig),
            chunk_ids=contig_cids,
            requested_pre_event_s=req_pre,
            actual_pre_event_s=actual_pre,
            actual_post_event_s=actual_post,
            max_internal_dt_s=max_dt,
            insufficient_runup=insufficient,
            insufficient_runup_reason=reason,
            mean_speed_mps=mean_speed,
            max_abs_steer=max_abs_steer,
        )

    def export_hindsight_segments(
        self,
        out_dir: str | Path,
        *,
        qualities: Sequence[str] = ("non_ideal", "bad", "critical"),
        min_pre_event_s: float | None = None,
        post_event_s: float | None = None,
    ) -> tuple[HindsightSegment, ...]:
        """Extract and atomically export hindsight segments for matching action spans."""
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        qset = set(qualities)
        exported: list[HindsightSegment] = []
        used_filenames: set[str] = set()
        segment_summaries: list[dict[str, Any]] = []

        for span in self._spans:
            if span.quality not in qset:
                continue
            seg = self.extract_hindsight_segment(
                span,
                min_pre_event_s=min_pre_event_s,
                post_event_s=post_event_s,
            )
            exported.append(seg)
            safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in span.span_id)
            fname = f"segment_{safe_id}.json"
            if fname in used_filenames:
                suffix = 2
                while f"segment_{safe_id}_{suffix}.json" in used_filenames:
                    suffix += 1
                fname = f"segment_{safe_id}_{suffix}.json"
            used_filenames.add(fname)
            summary = seg.to_summary_dict()
            summary["filename"] = fname
            segment_summaries.append(summary)
            seg_payload = {
                "summary": summary,
                "frames": [f.to_dict() for f in seg.frames],
            }
            _atomic_write_json(dest / fname, seg_payload)

        _atomic_write_json(
            dest / "hindsight_export_index.json",
            {
                "session_id": self._session_id,
                "segment_count": len(exported),
                "ready_count": sum(1 for s in exported if s.has_sufficient_runup),
                "insufficient_runup_count": sum(1 for s in exported if s.insufficient_runup),
                "segments": segment_summaries,
            },
        )
        return tuple(exported)

    def build_episode_index(
        self,
        *,
        min_pre_event_s: float | None = None,
        post_event_s: float | None = None,
    ) -> EpisodeIndex:
        """Build a complete :class:`EpisodeIndex` for the session."""
        self.flush()
        start_ts = self._chunks[0].start_ts_s if self._chunks else None
        end_ts = self._chunks[-1].end_ts_s if self._chunks else None
        duration = (end_ts - start_ts) if (start_ts is not None and end_ts is not None) else 0.0

        counts = {q: 0 for q in ACTION_QUALITIES}
        ready = 0
        insuff = 0
        for sp in self._spans:
            counts[sp.quality] += 1
            if sp.quality in ("non_ideal", "bad", "critical"):
                seg = self.extract_hindsight_segment(
                    sp,
                    min_pre_event_s=min_pre_event_s,
                    post_event_s=post_event_s,
                )
                if seg.has_sufficient_runup:
                    ready += 1
                else:
                    insuff += 1

        return EpisodeIndex(
            session_id=self._session_id,
            session_dir=str(self._dir),
            total_frames=self._total_frames,
            start_ts_s=start_ts,
            end_ts_s=end_ts,
            duration_s=duration,
            chunk_count=len(self._chunks),
            gap_count=len(self._gaps),
            recovered_corrupt_lines=self._recovered_corrupt_lines,
            span_counts_by_quality=counts,
            hindsight_ready_count=ready,
            hindsight_insufficient_runup_count=insuff,
            chunks=tuple(self._chunks),
            gaps=tuple(self._gaps),
        )
