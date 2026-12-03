"""Disk writes off the capture thread.

Several threads encode lossless PNG. One commit keeps state lines in
capture order. The queue is bounded by item count and by the bytes of
the arrays still waiting, so a slow disk does not grow without a limit.
A full queue drops the tick, counts it, and the caller logs it: the
capture loop never waits on disk. ``close`` flushes everything still queued;
``flush_report`` says whether every enqueued tick reached disk, and the
collector stops with ``writer_failed`` when it did not.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

import numpy as np

from python.data.raw_frames import encode_cameras

_STOP = object()
DEFAULT_QUEUE_BYTES = 512 * 1024 * 1024
DEFAULT_WORKERS = 4


class RawWriteQueue:
    def __init__(
        self,
        writer: Any,
        max_depth: int = 64,
        *,
        max_bytes: int = DEFAULT_QUEUE_BYTES,
        workers: int = DEFAULT_WORKERS,
        gt_worker: Any = None,
    ) -> None:
        self.writer = writer
        self.max_depth = max(1, int(max_depth))
        self.max_bytes = max(1, int(max_bytes))
        self._q: queue.Queue = queue.Queue()
        self.dropped = 0
        self.enqueued = 0
        self.written = 0
        self.failed = 0
        self.error: str | None = None
        self._peak = 0
        self._queued = 0
        self._encoding = 0
        self._ready_n = 0
        self._committing = 0
        self._bytes = 0
        self._encoded = callable(getattr(writer, "write_encoded", None))
        self._seq = 0
        self._next = 1
        self._ready: dict[int, tuple[Any, dict[str, Any], int]] = {}
        self._stops = 0
        self._closed = False
        self._close_failed = False
        self._unflushed = 0
        # Seconds the last encode and the last commit took, and the slowest
        # commit. The collector logs them per tick (ticks.jsonl).
        self._encode_s_last = 0.0
        self._commit_s_last = 0.0
        self._commit_s_max = 0.0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        # Off-tick train-gt: expected / resolved keys per submit seq, plus
        # decoded planes waiting to merge into the same write as the colour.
        self._gt = None
        self._gt_owned = False
        self._gt_expect: dict[int, set[str]] = {}
        self._gt_done: dict[int, set[str]] = {}
        self._gt_ready: dict[int, dict[str, Any]] = {}
        self._gt_stamps: dict[int, dict[str, Any]] = {}
        self._gt_dropped: dict[int, set[str]] = {}
        self._gt_drop_reasons: dict[int, dict[str, str]] = {}
        self._gt_drop_counts: dict[int, dict[str, int]] = {}
        nworkers = max(1, int(workers))
        self._nworkers = nworkers
        self._threads = [
            threading.Thread(target=self._encode, name=f"gvd-raw-encode-{i}", daemon=True)
            for i in range(nworkers)
        ]
        self._commit = threading.Thread(target=self._commit_loop, name="gvd-raw-commit", daemon=True)
        for thread in self._threads:
            thread.start()
        self._commit.start()
        if gt_worker is not None:
            self._gt = gt_worker
            self._gt_owned = False
            if getattr(self._gt, "on_result", None) is None:
                self._gt.on_result = self._on_gt_result
            if getattr(self._gt, "on_fail", None) is None:
                self._gt.on_fail = self._on_gt_fail

    def _inflight(self) -> int:
        return int(self._queued + self._encoding + self._ready_n + self._committing)

    def submit(self, frames: Any, *, gt_jobs: Any = None, **kwargs: Any) -> bool:
        copied = {}
        nbytes = 0
        for cam_id, image in dict(frames or {}).items():
            if isinstance(image, np.ndarray) and image.size and image.ndim >= 2:
                arr = np.ascontiguousarray(image)
                copied[str(cam_id)] = arr
                nbytes += int(arr.nbytes)
        if not copied:
            return True
        jobs = list(gt_jobs or [])
        with self._lock:
            if self._inflight() >= self.max_depth or self._bytes + nbytes > self.max_bytes:
                self.dropped += 1
                return False
            self._seq += 1
            seq = self._seq
            self._queued += 1
            self._bytes += nbytes
            self.enqueued += 1
            self._peak = max(self._peak, self._inflight())
            if jobs:
                self._gt_expect[seq] = {str(job.cam_id) for job in jobs}
                self._gt_done[seq] = set()
                self._gt_ready[seq] = {}
                self._gt_stamps[seq] = {}
                self._gt_dropped[seq] = set()
                self._gt_drop_reasons[seq] = {}
        if jobs:
            self._ensure_gt()
            for job in jobs:
                job.seq = seq
                if not self._gt.try_submit(job):
                    reason = str(getattr(job, "drop_reason", None) or "job_cap")
                    self._mark_gt_resolved(seq, str(job.cam_id), dropped=True, reason=reason)
                    print(
                        f"collect drop train_gt queue full cam={job.cam_id} seq={seq} reason={reason}",
                        flush=True,
                    )
        self._q.put((seq, copied, kwargs, nbytes))
        return True

    def _ensure_gt(self) -> None:
        if self._gt is not None:
            return
        import os

        from python.data.gt_offtick import DEFAULT_MAX_BYTES, TrainGtOfftick

        # Match writer depth so a deep test queue (fake collect) does not
        # drop labels. Byte cap is one 640x480 depth+ann plane-pair (~2.5 MiB)
        # times that job budget, hard-capped at 8 GiB so a mocked 100k-deep
        # loop cannot try to hold terabytes. The default 512 MiB only covers
        # ~25 ticks of 8-cam snaps and would starve GT while colour still fits.
        job_budget = max(64, int(self.max_depth) * 8)
        per_job = 640 * 480 * 8
        max_bytes = min(8 * 1024 * 1024 * 1024, max(int(DEFAULT_MAX_BYTES), job_budget * per_job))
        nworkers = max(2, min(8, int(os.cpu_count() or 4)))
        self._gt = TrainGtOfftick(
            max_depth=job_budget,
            max_bytes=max_bytes,
            workers=nworkers,
            on_result=self._on_gt_result,
            on_fail=self._on_gt_fail,
        )
        self._gt_owned = True

    def _on_gt_result(self, job: Any, planes: dict[str, Any]) -> None:
        seq = int(job.seq)
        with self._cv:
            ready = self._gt_ready.setdefault(seq, {})
            ready.update(dict(planes or {}))
            if job.stamp is not None:
                stamps = self._gt_stamps.setdefault(seq, {})
                for key in planes or {}:
                    stamps[str(key)] = job.stamp
            self._gt_done.setdefault(seq, set()).add(str(job.cam_id))
            self._cv.notify_all()

    def _on_gt_fail(self, job: Any, exc: BaseException) -> None:
        from python.data.gt_offtick import note_decode_failure

        n = note_decode_failure()
        if n == 1:
            print(
                f"collect WARNING train_gt decode failed for {job.cam_id} "
                f"({type(exc).__name__}: {exc}); GT skipped, colour kept "
                "(count in train_gt_failures)",
                flush=True,
            )
        self._mark_gt_resolved(int(job.seq), str(job.cam_id), dropped=False)

    def _mark_gt_resolved(
        self, seq: int, cam_id: str, *, dropped: bool, reason: str | None = None
    ) -> None:
        with self._cv:
            self._gt_done.setdefault(int(seq), set()).add(str(cam_id))
            if dropped:
                self._gt_dropped.setdefault(int(seq), set()).add(str(cam_id))
                if reason:
                    self._gt_drop_reasons.setdefault(int(seq), {})[str(cam_id)] = str(reason)
                if self._gt is not None:
                    st = self._gt.stats()
                    self._gt_drop_counts[int(seq)] = {
                        "gt_dropped_n": int(st.get("gt_dropped") or 0),
                        "gt_dropped_job_cap": int(st.get("gt_dropped_job_cap") or 0),
                        "gt_dropped_byte_cap": int(st.get("gt_dropped_byte_cap") or 0),
                    }
            self._cv.notify_all()

    def _gt_complete(self, seq: int) -> bool:
        expect = self._gt_expect.get(int(seq))
        if not expect:
            return True
        return expect <= self._gt_done.get(int(seq), set())

    def _wait_gt(
        self, seq: int
    ) -> tuple[dict[str, Any], dict[str, Any], set[str], dict[str, str], dict[str, int]]:
        """Block the encode thread (not the tick) until this seq's GT is resolved."""
        with self._cv:
            while not self._gt_complete(seq):
                self._cv.wait(timeout=0.05)
            planes = dict(self._gt_ready.pop(int(seq), {}) or {})
            stamps = dict(self._gt_stamps.pop(int(seq), {}) or {})
            dropped = set(self._gt_dropped.pop(int(seq), set()) or set())
            reasons = dict(self._gt_drop_reasons.pop(int(seq), {}) or {})
            counts = dict(self._gt_drop_counts.pop(int(seq), {}) or {})
            self._gt_expect.pop(int(seq), None)
            self._gt_done.pop(int(seq), None)
            return planes, stamps, dropped, reasons, counts

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = {
                "queue_depth": self._inflight(),
                "queue_max": int(self.max_depth),
                "queue_bytes": int(self._bytes),
                "queue_max_bytes": int(self.max_bytes),
                "queue_peak": int(self._peak),
                "dropped_frames": int(self.dropped),
                "enqueued": int(self.enqueued),
                "written": int(self.written),
                "failed": int(self.failed),
                "error": self.error,
                "bytes_written": int(getattr(self.writer, "stored_bytes", 0) or 0),
                "encode_s_last": round(float(self._encode_s_last), 4),
                "commit_s_last": round(float(self._commit_s_last), 4),
                "commit_s_max": round(float(self._commit_s_max), 4),
            }
        if self._gt is not None:
            out.update(self._gt.stats())
        return out

    def wait_empty(self, timeout_s: float = 30.0) -> bool:
        """Block until every submitted frame has been committed, or time runs out."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            with self._lock:
                idle = self._inflight() == 0 and int(self.written) + int(self.failed) >= int(self.enqueued)
            if idle:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def close(self, timeout_s: float = 120.0) -> dict[str, Any]:
        """Flush every queued tick, stop the threads, close the writer. Idempotent.

        Returns ``flush_report()``. It does not raise: the caller checks
        ``flush_report()["ok"]`` and fails the run loudly (``writer_failed``).
        Ticks still in flight when ``timeout_s`` runs out count as
        ``unflushed``; a writer ``close`` error becomes ``error``.
        """
        if self._closed:
            return self.flush_report()
        self._closed = True
        if self._gt is not None:
            try:
                self._gt.close(timeout_s=max(0.1, float(timeout_s)))
            except Exception as exc:  # noqa: BLE001 — reported in flush_report
                if not self.error:
                    self.error = f"gt close {type(exc).__name__}: {exc}"
        for _ in self._threads:
            self._q.put(_STOP)
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        for thread in self._threads:
            thread.join(timeout=max(0.1, deadline - time.monotonic()))
        self._commit.join(timeout=max(0.1, deadline - time.monotonic()))
        with self._lock:
            self._unflushed = self._inflight()
            if self._commit.is_alive() or any(t.is_alive() for t in self._threads):
                self._unflushed = max(1, self._unflushed)
        closer = getattr(self.writer, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception as exc:  # noqa: BLE001 — reported, never swallowed silently
                with self._lock:
                    if not self.error:
                        self.error = f"writer close {type(exc).__name__}: {exc}"
                    self._close_failed = True
                print(f"collect write failed: writer close {type(exc).__name__}: {exc}", flush=True)
        return self.flush_report()

    def flush_report(self) -> dict[str, Any]:
        """``ok`` only when every enqueued tick was written and nothing failed."""
        with self._lock:
            unflushed = int(self._unflushed if self._closed else self._inflight())
            ok = (
                self.error is None
                and int(self.failed) == 0
                and unflushed == 0
                and not self._close_failed
                and int(self.written) == int(self.enqueued)
            )
            report = {
                "ok": bool(ok),
                "closed": bool(self._closed),
                "enqueued": int(self.enqueued),
                "written": int(self.written),
                "failed": int(self.failed),
                "dropped": int(self.dropped),
                "unflushed": unflushed,
                "error": self.error,
            }
        if self._gt is not None:
            report.update(self._gt.stats())
            report["gt_attempts"] = int(report.get("gt_enqueued") or 0) + int(report.get("gt_dropped") or 0)
        return report

    def _merge_gt(self, seq: int, payload: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        planes, stamps, dropped, reasons, counts = self._wait_gt(int(seq))
        if planes:
            if self._encoded:
                payload = list(payload or [])
                payload.extend(encode_cameras(planes))
            elif isinstance(payload, dict):
                payload = dict(payload)
                payload.update(planes)
        if stamps or dropped:
            kwargs = dict(kwargs or {})
        if stamps:
            ts = dict(kwargs.get("timestamps") or {})
            ts.update(stamps)
            kwargs["timestamps"] = ts
        if dropped:
            # Extend the existing gt_dropped_cams tag; do not invent a clip_qc
            # mask reason (MASK_REASON_ORDER is driving-target QC, not train-gt).
            tags = dict(kwargs.get("tags") or {})
            tags["gt_dropped"] = True
            tags["gt_dropped_cams"] = sorted(dropped)
            if reasons:
                tags["gt_dropped_reason"] = {str(k): str(v) for k, v in reasons.items()}
            for key in ("gt_dropped_n", "gt_dropped_job_cap", "gt_dropped_byte_cap"):
                if key in counts:
                    tags[key] = int(counts[key])
            kwargs["tags"] = tags
        return payload, kwargs

    def _encode(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is _STOP:
                    with self._cv:
                        self._stops += 1
                        self._cv.notify_all()
                    return
                seq, frames, kwargs, nbytes = item
                with self._lock:
                    self._queued -= 1
                    self._encoding += 1
                began = time.monotonic()
                try:
                    payload: Any = encode_cameras(frames) if self._encoded else frames
                except Exception as exc:
                    print(f"collect encode failed: {type(exc).__name__}: {exc}", flush=True)
                    payload = None
                else:
                    if self._encoded and not payload:
                        print("collect encode failed: no camera bytes", flush=True)
                        payload = None
                if payload is not None:
                    payload, kwargs = self._merge_gt(seq, payload, kwargs)
                spent = time.monotonic() - began
                with self._cv:
                    self._encode_s_last = spent
                    self._encoding -= 1
                    self._ready[int(seq)] = (payload, kwargs, int(nbytes))
                    self._ready_n += 1
                    self._cv.notify_all()
            finally:
                self._q.task_done()

    def _commit_loop(self) -> None:
        while True:
            with self._cv:
                while self._next not in self._ready and self._stops < self._nworkers:
                    self._cv.wait()
                if self._next not in self._ready:
                    return
                payload, kwargs, nbytes = self._ready.pop(self._next)
                self._ready_n -= 1
                self._committing += 1
                self._next += 1
            began = time.monotonic()
            ok = False
            err: str | None = None
            try:
                if payload is None:
                    err = "encode failed: no camera bytes"
                elif self._encoded:
                    self.writer.write_encoded(payload, **kwargs)
                    ok = True
                else:
                    self.writer.write(payload, **kwargs)
                    ok = True
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                print(f"collect write failed: {exc}", flush=True)
            spent = time.monotonic() - began
            with self._lock:
                self._commit_s_last = spent
                self._commit_s_max = max(self._commit_s_max, spent)
                self._committing -= 1
                self._bytes = max(0, self._bytes - nbytes)
                if ok:
                    self.written += 1
                else:
                    self.failed += 1
                    if err and not self.error:
                        self.error = err
