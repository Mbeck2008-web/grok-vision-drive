"""Training-only GT decode off the recorder tick.

``train_gt_from_raw`` does not query live BeamNG state. It only reads the
depth / annotation buffers and camera metadata (resolution, flags, far
plane, palette). Those buffers may be shared-memory views the game can
overwrite, so the tick takes an owned snapshot at capture time and the
worker computes from that snapshot only.

The tick never calls ``train_gt_from_raw``. A bounded queue, non-blocking
put: a full queue drops the label, counts it, and logs it. Colour still
goes out. Results are handed to the writer keyed by (cam_id, seq).
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

_STOP = object()
DEFAULT_MAX_DEPTH = 512
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_WORKERS = 2

OnResult = Callable[["GtJob", dict[str, Any]], None]
OnFail = Callable[["GtJob", BaseException], None]
OnDrop = Callable[["GtJob"], None]

_DECODE_FAIL = {"n": 0}


def decode_failures() -> int:
    """Worker-thread decode failures (the collector adds in-thread ones)."""
    return int(_DECODE_FAIL["n"])


def note_decode_failure() -> int:
    _DECODE_FAIL["n"] = int(_DECODE_FAIL["n"]) + 1
    return int(_DECODE_FAIL["n"])



def _owned(value: Any) -> Any:
    """A buffer the game cannot overwrite. None stays None."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return np.array(value, order="C", copy=True)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    try:
        arr = np.asarray(value)
    except Exception:
        return value
    if arr.dtype == object or arr.ndim == 0:
        try:
            return bytes(value)
        except Exception:
            return value
    return np.array(arr, order="C", copy=True)


def _palette_copy(palette: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, colour in dict(palette or {}).items():
        try:
            out[str(name)] = tuple(int(v) for v in list(colour)[:3])
        except (TypeError, ValueError):
            out[str(name)] = colour
    return out


@dataclass(frozen=True)
class GtCamSnap:
    """Camera metadata frozen at capture. No live methods, no sim handle."""

    resolution: Any
    is_render_depth: bool
    is_render_annotations: bool
    near_far_planes: tuple[float, float]
    gvd_sem_palette: dict[str, Any]


@dataclass
class GtJob:
    """One camera's GT work, keyed by (cam_id, seq)."""

    cam_id: str
    raw: dict[str, Any]
    cam: GtCamSnap
    seq: int | None = None
    sim_frame_id: int | None = None
    cap_est: float | None = None
    stamp: dict[str, Any] | None = None
    nbytes: int = 0
    drop_reason: str | None = None


def snapshot_nbytes(raw: dict[str, Any] | None) -> int:
    n = 0
    for key in ("depth", "annotation"):
        value = None if raw is None else raw.get(key)
        if isinstance(value, np.ndarray):
            n += int(value.nbytes)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            n += len(value)
    return n


def snapshot_train_gt(cam_id: str, cam: Any, raw: Any) -> GtJob | None:
    """Owned copies of the inputs ``train_gt_from_raw`` needs, or None.

    None when the camera is not a train-gt head, ``raw`` is not a mapping,
    or resolution is unreadable. Never calls ``train_gt_from_raw``.
    """
    if not isinstance(raw, dict) and not hasattr(raw, "get"):
        return None
    if not (
        getattr(cam, "is_render_depth", False) is True
        or getattr(cam, "is_render_annotations", False) is True
    ):
        return None
    res = getattr(cam, "resolution", None)
    try:
        width, height = int(res[0]), int(res[1])
        resolution: Any = (width, height)
    except Exception:
        # Keep the raw value so a later decode fails the same way (and is counted).
        resolution = res
    near_far = getattr(cam, "near_far_planes", None) or (0.0, 0.0)
    try:
        planes = (float(near_far[0]), float(near_far[1]))
    except Exception:
        planes = (0.0, 0.0)
    owned = {
        "depth": _owned(raw.get("depth") if hasattr(raw, "get") else None),
        "annotation": _owned(raw.get("annotation") if hasattr(raw, "get") else None),
    }
    snap = GtCamSnap(
        resolution=resolution,
        is_render_depth=bool(getattr(cam, "is_render_depth", False)),
        is_render_annotations=bool(getattr(cam, "is_render_annotations", False)),
        near_far_planes=planes,
        gvd_sem_palette=_palette_copy(getattr(cam, "gvd_sem_palette", None)),
    )
    return GtJob(cam_id=str(cam_id), raw=owned, cam=snap, nbytes=snapshot_nbytes(owned))


def labels_from_job(job: GtJob) -> dict[str, np.ndarray]:
    """Decode one snapshot. The only call site for ``train_gt_from_raw`` off the tick."""
    from python.data.raw_frames import train_gt_from_raw

    return dict(train_gt_from_raw(str(job.cam_id), job.cam, job.raw) or {})


class TrainGtOfftick:
    """Bounded, non-blocking queue + worker(s) that decode snapshotted GT."""

    def __init__(
        self,
        max_depth: int = DEFAULT_MAX_DEPTH,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        workers: int = DEFAULT_WORKERS,
        on_result: OnResult | None = None,
        on_fail: OnFail | None = None,
        on_drop: OnDrop | None = None,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.max_bytes = max(1, int(max_bytes))
        self.on_result = on_result
        self.on_fail = on_fail
        self.on_drop = on_drop
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._bytes = 0
        self._queued = 0
        self.enqueued = 0
        self.labeled = 0
        self.dropped = 0
        self.dropped_job_cap = 0
        self.dropped_byte_cap = 0
        self.failed = 0
        self.peak = 0
        self._closed = False
        self._nworkers = max(1, int(workers))
        self._threads = [
            threading.Thread(target=self._run, name=f"gvd-gt-offtick-{i}", daemon=True)
            for i in range(self._nworkers)
        ]
        for thread in self._threads:
            thread.start()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "gt_queue_depth": int(self._queued),
                "gt_queue_max": int(self.max_depth),
                "gt_queue_bytes": int(self._bytes),
                "gt_queue_peak": int(self.peak),
                "gt_enqueued": int(self.enqueued),
                "gt_labeled": int(self.labeled),
                "gt_dropped": int(self.dropped),
                "gt_dropped_job_cap": int(self.dropped_job_cap),
                "gt_dropped_byte_cap": int(self.dropped_byte_cap),
                "gt_failed": int(self.failed),
            }

    def try_submit(self, job: GtJob) -> bool:
        """Non-blocking put. False on a full queue or after close; never waits."""
        nbytes = int(job.nbytes or snapshot_nbytes(job.raw))
        job.nbytes = nbytes
        with self._lock:
            if self._closed:
                reason = "closed"
            elif self._queued >= self.max_depth:
                reason = "job_cap"
            elif self._bytes + nbytes > self.max_bytes:
                reason = "byte_cap"
            else:
                reason = None
            if reason is not None:
                self.dropped += 1
                if reason == "job_cap":
                    self.dropped_job_cap += 1
                elif reason == "byte_cap":
                    self.dropped_byte_cap += 1
                accepted = False
            else:
                self._queued += 1
                self._bytes += nbytes
                self.enqueued += 1
                self.peak = max(self.peak, self._queued)
                accepted = True
        if not accepted:
            job.drop_reason = reason
            if self.on_drop is not None:
                try:
                    self.on_drop(job)
                except Exception:
                    pass
            return False
        try:
            self._q.put_nowait(job)
        except queue.Full:
            with self._lock:
                self._queued = max(0, self._queued - 1)
                self._bytes = max(0, self._bytes - nbytes)
                self.enqueued = max(0, self.enqueued - 1)
                self.dropped += 1
                self.dropped_job_cap += 1
            job.drop_reason = "job_cap"
            if self.on_drop is not None:
                try:
                    self.on_drop(job)
                except Exception:
                    pass
            return False
        return True

    def close(self, timeout_s: float = 120.0) -> dict[str, Any]:
        """Finish every queued job, then stop the workers. Idempotent."""
        import time

        with self._lock:
            if self._closed:
                already = True
            else:
                already = False
                self._closed = True
        if already:
            return self.stats()
        for _ in self._threads:
            self._q.put(_STOP)
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return self.stats()

    def _run(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is _STOP:
                    return
                assert isinstance(job, GtJob)
                try:
                    planes = labels_from_job(job)
                except Exception as exc:  # noqa: BLE001 — counted, colour stays
                    with self._lock:
                        self.failed += 1
                    try:
                        if self.on_fail is not None:
                            self.on_fail(job, exc)
                        elif self.on_result is not None:
                            self.on_result(job, {})
                    except Exception:
                        pass
                else:
                    with self._lock:
                        self.labeled += 1
                    if self.on_result is not None:
                        self.on_result(job, planes)
            finally:
                if job is not _STOP:
                    nbytes = int(getattr(job, "nbytes", 0) or 0)
                    with self._lock:
                        self._queued = max(0, self._queued - 1)
                        self._bytes = max(0, self._bytes - nbytes)
                self._q.task_done()
