#!/usr/bin/env python3
"""Train-gt decode is off the recorder tick, keyed to the capture-time snapshot.

Fail-first checks (red if GT still runs in ``_poll_cameras`` / on the tick,
if the worker re-reads live buffers, if put blocks, or if drops are silent):

1. Timestamp / state pairing: a fake sim whose buffers change every tick plus
   a slow worker; each written label equals ``train_gt_from_raw`` on that
   frame's snapshot, never a later state.
2. Tick does no GT: ``_poll_cameras`` and ``submit`` wall time stay flat when
   decode sleeps 200 ms (fails on main, where decode is inside the poll).
3. Bounded queue full: drops are counted, logged, and in the summary;
   labeled + dropped + failed == attempts; colour still written.
   Overflow submits return without blocking the capture tick (fails if
   try_submit blocks only when the queue is full).
4. Shutdown flush: a clean close writes every queued label.
5. Byte cap: big frames drop on ``max_bytes`` before the job-count cap
   is reached (fails if try_submit ignores the byte cap).
6. A frame whose GT was dropped is marked on the state row
   (``gt_dropped``, ``gt_dropped_cams``, ``gt_dropped_reason``) and is
   never emitted as labeled (no unpaired colour row without the mark).
   Fails if drop marking is stripped.
7. Training loaders honor that mark: leftover train-gt files are
   masked, never served as labels. Fails if the loader ignores
   ``gt_dropped_cams``.
8. ``recording_to_shards`` skips a dropped cam (1 of 8: other 7 kept)
   and excludes a tick whose 8 cams were all dropped. Fails if
   ``recording_to_shards`` ignores ``gt_dropped``.
"""
from __future__ import annotations

import io
import sys
import tempfile
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.data.gt_offtick import (  # noqa: E402
    TrainGtOfftick,
    labels_from_job,
    snapshot_train_gt,
)
from python.data.raw_frames import RawFrameWriter, train_gt_from_raw  # noqa: E402
from python.data.raw_queue import RawWriteQueue  # noqa: E402


PALETTE = {"road": (128, 64, 128), "car": (0, 0, 142)}


class _LiveCam:
    """Colour + depth + annotation whose buffers can be mutated in place."""

    def __init__(self, w: int = 16, h: int = 12, *, seed: int = 0) -> None:
        self.resolution = (w, h)
        self.is_render_depth = True
        self.is_render_annotations = True
        self.near_far_planes = (0.05, 100.0)
        self.gvd_sem_palette = dict(PALETTE)
        rng = np.random.default_rng(seed)
        self.colour = rng.integers(1, 256, size=(h, w, 3), dtype=np.uint8)
        self.depth = np.full((h, w), 0.10, dtype=np.float32)
        self.ann = np.zeros((h, w, 4), dtype=np.uint8)
        self.ann[..., :3] = (128, 64, 128)

    def stream_raw(self) -> dict:
        return {"colour": self.colour, "depth": self.depth, "annotation": self.ann}

    def set_state(self, tick: int) -> None:
        # Unique, exact depth so uint16 cm is tick * 100 (far=100 m, depth=tick/100).
        self.depth.fill(min(max(tick, 0), 99) / 100.0)
        if tick % 2 == 0:
            self.ann[..., :3] = (128, 64, 128)
        else:
            self.ann[..., :3] = (0, 0, 142)


def _expect_depth_cm(tick: int) -> int:
    # depth fraction * far_m * 100 cm; far is 100 m.
    return int(round((min(max(tick, 0), 99) / 100.0) * 100.0 * 100.0))


def _payload(i: int) -> dict:
    return {
        "t": float(i) * 0.1,
        "driver": "gvd",
        "ego": {"speed_mps": 4.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]},
        "wheel": {"steer": 0.0},
        "pedals": {"throttle": 0.1, "brake": 0.0},
        "tags": {},
    }


def _write_tick(queue: RawWriteQueue, cam: _LiveCam, tick: int) -> bool:
    import scripts.collect_scene_lanes as collect

    cam.set_state(tick)
    frames, stamps, reasons = collect._poll_cameras({"main": cam})
    assert "main" in frames and not reasons, reasons
    snaps = collect.take_train_gt_snaps()
    assert "main" in snaps
    job = snaps["main"]
    job.stamp = stamps.get("main")
    job.cap_est = (stamps.get("main") or {}).get("cap_est")
    job.sim_frame_id = tick
    # Mutate live buffers *after* the snapshot, as the game would on the next frame.
    cam.set_state(tick + 50)
    return queue.submit({"main": frames["main"]}, timestamps=stamps, gt_jobs=[job], **_payload(tick))


def check_poll_does_not_call_train_gt_from_raw() -> None:
    """Tick / poll wall time is independent of a 200 ms decode (fails on main)."""
    import python.data.raw_frames as raw_frames
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    cam.set_state(3)
    calls = {"n": 0}
    real = raw_frames.train_gt_from_raw

    def sleepy(cid, cam_obj, raw, *a, **k):
        calls["n"] += 1
        time.sleep(0.2)
        return real(cid, cam_obj, raw, *a, **k)

    raw_frames.train_gt_from_raw = sleepy  # type: ignore[method-assign]
    try:
        t0 = time.perf_counter()
        frames, _stamps, reasons = collect._poll_cameras({"main": cam})
        spent = time.perf_counter() - t0
        assert "main" in frames and not reasons
        assert calls["n"] == 0, f"poll still decodes GT ({calls['n']} calls)"
        assert spent < 0.08, f"poll spent {spent:.3f}s with a 200 ms decode hook; GT is still on the tick"
        snaps = collect.take_train_gt_snaps()
        assert "main" in snaps
    finally:
        raw_frames.train_gt_from_raw = real  # type: ignore[method-assign]
    print(f"poll does not decode GT: spent={spent*1000:.1f} ms, decode_calls=0")


def check_submit_does_not_wait_for_slow_gt() -> None:
    import python.data.raw_frames as raw_frames
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    real = raw_frames.train_gt_from_raw

    def sleepy(cid, cam_obj, raw, *a, **k):
        time.sleep(0.2)
        return real(cid, cam_obj, raw, *a, **k)

    raw_frames.train_gt_from_raw = sleepy  # type: ignore[method-assign]
    with tempfile.TemporaryDirectory() as tmp:
        queue = RawWriteQueue(RawFrameWriter(Path(tmp), [{"id": "main"}]), max_depth=8)
        recorded = []
        try:
            for i in range(3):
                cam.set_state(i + 1)
                t0 = time.perf_counter()
                frames, stamps, _r = collect._poll_cameras({"main": cam})
                snaps = collect.take_train_gt_snaps()
                ok = queue.submit(
                    {"main": frames["main"]},
                    timestamps=stamps,
                    gt_jobs=[snaps["main"]],
                    **_payload(i),
                )
                recorded.append(time.perf_counter() - t0)
                assert ok
            assert max(recorded) < 0.08, recorded
        finally:
            raw_frames.train_gt_from_raw = real  # type: ignore[method-assign]
            queue.close()
    print(f"submit does not wait for 200 ms GT: tick max={max(recorded)*1000:.1f} ms")


def check_pairing_uses_capture_snapshot_not_later_state() -> None:
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # One worker, slight delay so later ticks mutate live state first.
        worker = TrainGtOfftick(max_depth=32, workers=1)
        real_labels = labels_from_job

        def slow_labels(job):
            time.sleep(0.02)
            return real_labels(job)

        # Don't patch labels_from_job globally for long; use the worker as-is
        # and mutate live buffers immediately after snapshot (see _write_tick).
        queue = RawWriteQueue(
            RawFrameWriter(root, [{"id": "main"}]),
            max_depth=32,
            gt_worker=worker,
        )
        worker.on_result = queue._on_gt_result
        worker.on_fail = queue._on_gt_fail
        n = 8
        try:
            for i in range(n):
                assert _write_tick(queue, cam, i + 1)
            report = queue.close()
        finally:
            worker.close()
        assert report.get("ok") is True, report
        assert int(report.get("gt_labeled") or 0) == n, report
        assert int(report.get("gt_dropped") or 0) == 0, report
        state = [__import__("json").loads(line) for line in (root / "state.jsonl").read_text().splitlines() if line.strip()]
        assert len(state) == n
        from python.data.raw_frames import load_raw_camera

        for i, row in enumerate(state, start=1):
            assert "main" in row["cams"]
            assert "main_depth" in row["cams"], f"row {i} missing depth: {sorted(row['cams'])}"
            assert "main_sem" in row["cams"]
            depth = load_raw_camera(root, "main_depth", row["i"])
            assert depth is not None and depth.dtype == np.uint16
            want = _expect_depth_cm(i)
            got = int(depth[0, 0])
            later = _expect_depth_cm(i + 50)
            assert got == want, f"row {i}: depth_cm={got} want={want} (later state would be {later})"
            assert got != later
            # Recompute from a snapshot rebuilt at that tick's state and compare bytes.
            cam.set_state(i)
            raw = cam.stream_raw()
            snap = snapshot_train_gt("main", cam, raw)
            assert snap is not None
            snap.cam_id = "main"
            expected = labels_from_job(snap)
            assert np.array_equal(depth, expected["main_depth"])
            sem = load_raw_camera(root, "main_sem", row["i"])
            assert sem is not None and np.array_equal(sem, expected["main_sem"])
    print(f"pairing: {n} labels match capture-time snapshots, not later live state")


def check_bounded_queue_counts_and_logs_drops() -> None:
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    hold = threading.Event()
    started = threading.Event()

    worker = TrainGtOfftick(max_depth=2, workers=1)
    attempts = 6
    buf = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = RawWriteQueue(
            RawFrameWriter(root, [{"id": "main"}]),
            max_depth=32,
            gt_worker=worker,
        )
        orig_result = queue._on_gt_result

        def held_result(job, planes):
            started.set()
            hold.wait(5.0)
            orig_result(job, planes)

        worker.on_result = held_result
        worker.on_fail = queue._on_gt_fail
        try:
            with redirect_stdout(buf):
                for i in range(attempts):
                    assert _write_tick(queue, cam, i + 1)
                assert started.wait(2.0)
                time.sleep(0.05)
                hold.set()
                report = queue.close()
        finally:
            hold.set()
            worker.close()
        text = buf.getvalue()
        st = report
        labeled = int(st.get("gt_labeled") or 0)
        dropped = int(st.get("gt_dropped") or 0)
        failed = int(st.get("gt_failed") or 0)
        enqueued = int(st.get("gt_enqueued") or 0)
        assert dropped >= 1, st
        assert "collect drop train_gt queue full" in text, text
        assert labeled + dropped + failed == attempts, (labeled, dropped, failed, attempts, st)
        assert enqueued + dropped == attempts, (enqueued, dropped, attempts, st)
        assert int(st.get("written") or 0) == attempts, st  # colour not dropped
        state = [__import__("json").loads(line) for line in (root / "state.jsonl").read_text().splitlines() if line.strip()]
        assert len(state) == attempts
        labeled_rows = [r for r in state if "main_depth" in r["cams"]]
        dropped_rows = [r for r in state if "main_depth" not in r["cams"]]
        assert len(labeled_rows) == labeled
        assert len(dropped_rows) == dropped
        assert all("gt_dropped_cams" in r and "main" in r["gt_dropped_cams"] for r in dropped_rows)
        from python.data.raw_frames import load_raw_camera

        for row in dropped_rows:
            assert load_raw_camera(root, "main_depth", row["i"]) is None
            assert load_raw_camera(root, "main", row["i"]) is not None
    print(f"queue full: labeled={labeled} dropped={dropped} attempts={attempts}, logged, colour kept")


def check_full_queue_submit_never_blocks() -> None:
    """Overflow puts on a full GT queue must not block the capture tick.

    Fills a 2-deep worker (one job held in the worker, one queued), then
    times later submits. Each must return quickly and still write colour.
    A try_submit that sleeps only when the queue is full fails this check.
    """
    cam = _LiveCam()
    hold = threading.Event()
    started = threading.Event()

    worker = TrainGtOfftick(max_depth=2, workers=1)
    times: list[float] = []
    dropped_before = 0
    dropped_after = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = RawWriteQueue(
            RawFrameWriter(root, [{"id": "main"}]),
            max_depth=32,
            gt_worker=worker,
        )
        orig_result = queue._on_gt_result

        def held_result(job, planes):
            started.set()
            hold.wait(5.0)
            orig_result(job, planes)

        worker.on_result = held_result
        worker.on_fail = queue._on_gt_fail
        try:
            assert _write_tick(queue, cam, 1)
            assert started.wait(2.0), "worker never picked up the first job"
            assert _write_tick(queue, cam, 2)
            time.sleep(0.05)
            dropped_before = int(worker.stats().get("gt_dropped") or 0)
            for i in range(3, 9):
                t0 = time.perf_counter()
                ok = _write_tick(queue, cam, i)
                times.append(time.perf_counter() - t0)
                assert ok, f"colour submit failed on overflow tick {i}"
            dropped_after = int(worker.stats().get("gt_dropped") or 0)
            assert dropped_after - dropped_before >= 1, worker.stats()
            assert max(times) < 0.08, (
                f"full-queue submit blocked the tick: overflow times_s={times}"
            )
        finally:
            hold.set()
            queue.close(timeout_s=10.0)
            worker.close(timeout_s=5.0)
    print(
        "full-queue submit never blocks: "
        f"overflow n={len(times)} max={max(times)*1000:.2f} ms "
        f"mean={sum(times)/len(times)*1000:.2f} ms "
        f"dropped=+{dropped_after - dropped_before}"
    )



def check_byte_cap_drops_before_job_count() -> None:
    """Big frames must drop on max_bytes while still under max_depth.

    A 32-job queue with a byte cap that only fits 3 x 640x480 snapshots
    must accept 3 and drop the rest. A try_submit that ignores max_bytes
    accepts all 8 and fails this check.
    """
    hold = threading.Event()
    started = threading.Event()

    def held(_job, _planes):
        started.set()
        hold.wait(5.0)

    per = 640 * 480 * 8
    max_depth = 32
    max_bytes = per * 3 + 100  # 3 jobs fit; the 4th exceeds the byte cap
    worker = TrainGtOfftick(
        max_depth=max_depth,
        max_bytes=max_bytes,
        workers=1,
        on_result=held,
    )
    cam = _LiveCam(w=640, h=480)
    accepted = 0
    dropped = 0
    try:
        for i in range(8):
            job = snapshot_train_gt("main", cam, {"depth": cam.depth, "annotation": cam.ann})
            assert job is not None and job.nbytes == per, (job.nbytes if job else None, per)
            job.seq = i
            if worker.try_submit(job):
                accepted += 1
            else:
                dropped += 1
            if i == 0:
                assert started.wait(2.0), "worker never picked up the first job"
        st = worker.stats()
        assert accepted == 3, (accepted, dropped, st)
        assert dropped == 5, (accepted, dropped, st)
        assert accepted < max_depth
        assert int(st.get("gt_dropped") or 0) == dropped
        assert int(st.get("gt_enqueued") or 0) == accepted
        assert int(st.get("gt_queue_bytes") or 0) <= max_bytes
        assert int(st.get("gt_queue_peak") or 0) <= accepted
    finally:
        hold.set()
        worker.close(timeout_s=5.0)
    print(
        f"byte cap: accepted={accepted} dropped={dropped} "
        f"max_depth={max_depth} max_bytes={max_bytes} per_job={per} "
        f"(dropped on bytes before job count)"
    )



def _gt_row_status(row: dict, cam: str = "main") -> str:
    """labeled / dropped / silent for one camera's train-gt on a state row."""
    cams = row.get("cams") or {}
    has_planes = f"{cam}_depth" in cams or f"{cam}_sem" in cams
    marked = bool(row.get("gt_dropped")) and cam in (row.get("gt_dropped_cams") or [])
    if has_planes and not marked:
        return "labeled"
    if (not has_planes) and marked:
        return "dropped"
    return "silent"


def check_dropped_gt_row_is_marked_not_labeled() -> None:
    """A dropped-GT colour row is marked and never looks labeled.

    Covers both job_cap and byte_cap. A mutant that strips gt_dropped*
    tags leaves an unpaired colour row (status=silent) and fails.
    Running totals live in collect.json / worker.stats(), not on each row.
    """
    hold = threading.Event()
    started = threading.Event()

    def _run(cam, worker, attempts, reason):
        hold.clear()
        started.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = RawWriteQueue(
                RawFrameWriter(root, [{"id": "main"}]),
                max_depth=32,
                gt_worker=worker,
            )
            orig = queue._on_gt_result

            def held(job, planes):
                started.set()
                hold.wait(5.0)
                orig(job, planes)

            worker.on_result = held
            worker.on_fail = queue._on_gt_fail
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    assert _write_tick(queue, cam, 1)
                    assert started.wait(2.0)
                    for i in range(2, attempts + 1):
                        assert _write_tick(queue, cam, i)
                hold.set()
                report = queue.close(timeout_s=10.0)
            finally:
                hold.set()
                queue.close(timeout_s=10.0)
                worker.close(timeout_s=5.0)
            state = [
                __import__("json").loads(line)
                for line in (root / "state.jsonl").read_text().splitlines()
                if line.strip()
            ]
            assert len(state) == attempts, (len(state), attempts, report)
            dropped_rows = [r for r in state if _gt_row_status(r) != "labeled"]
            assert dropped_rows, (report, [_gt_row_status(r) for r in state])
            for row in dropped_rows:
                status = _gt_row_status(row)
                assert status == "dropped", (
                    f"unpaired colour row passed as {status}: { {k: row.get(k) for k in ('gt_dropped','gt_dropped_cams','gt_dropped_reason','cams')} }"
                )
                assert "main" in row["cams"]
                assert "main_depth" not in row["cams"] and "main_sem" not in row["cams"]
                reasons = row.get("gt_dropped_reason") or {}
                assert reasons.get("main") == reason, (reason, reasons, row)
            text = buf.getvalue()
            assert "collect drop train_gt queue full" in text
            assert f"reason={reason}" in text, text
            return report, dropped_rows

    # job_cap: 2-deep worker, small frames, 6 attempts (2 labeled, 4 dropped).
    cam = _LiveCam()
    worker = TrainGtOfftick(max_depth=2, workers=1)
    report, dropped = _run(cam, worker, 6, "job_cap")
    assert int(report.get("gt_dropped_job_cap") or 0) == len(dropped)
    assert int(report.get("gt_dropped") or 0) == len(dropped)

    # byte_cap: 32-job cap, only 3 x 640x480 snaps fit.
    per = 640 * 480 * 8
    cam_big = _LiveCam(w=640, h=480)
    worker = TrainGtOfftick(max_depth=32, max_bytes=per * 3 + 100, workers=1)
    report, dropped = _run(cam_big, worker, 8, "byte_cap")
    assert int(report.get("gt_dropped_byte_cap") or 0) == len(dropped)
    assert len(dropped) == 5, (len(dropped), report)
    print(
        "dropped GT marked, not labeled: "
        "job_cap and byte_cap rows have gt_dropped/reason, "
        "no unpaired colour row passed as labeled"
    )


def check_loader_honors_gt_dropped() -> None:
    """labels_for_row / load_sensor_aux_targets mask a dropped cam.

    Leftover PNGs and a populated aux cache must not be served as labels
    (same all-masked tensors as a missing file).
    """
    from python.data.raw_frames import RawFrameWriter, write_sem_classes
    from python.train.scene_net import labels_for_row
    from python.train.sensor_aux import AUX_H, AUX_W, load_sensor_aux_targets

    h, w = 48, 64
    ones = lambda dt: np.ones((AUX_H, AUX_W), dt)
    poison = type("C", (), {"get": lambda self, *a, **k: {
        "depth_m": ones(np.float32), "depth_valid": ones(np.float32),
        "sem_id": ones(np.int64), "sem_valid": ones(np.float32), "sem_classes": {},
    }})()
    dropped_row = {"i": 0, "gt_dropped": True, "gt_dropped_cams": ["main"],
                   "gt_dropped_reason": {"main": "job_cap"}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "aux"
        RawFrameWriter(root, []).write(
            {"main": np.full((h, w, 3), 40, np.uint8),
             "main_depth": np.full((h, w), 1500, np.uint16),
             "main_sem": np.ones((h, w), np.uint8)},
            t=0.0, timestamps={"main": 1.0},
        )
        write_sem_classes(root, PALETTE)
        leftover = load_sensor_aux_targets(root, 0, cam="main")
        assert leftover["depth_valid"].sum() > 0 and leftover["sem_valid"].sum() > 0
        got = load_sensor_aux_targets(root, 0, cam="main", row=dropped_row, aux_cache=poison)
        assert got["depth_valid"].sum() == 0 and got["sem_valid"].sum() == 0 and got["depth_m"].sum() == 0
        labels = labels_for_row(dropped_row, root=root, aux_depth=True, aux_sem=True)
        assert labels["aux_depth_valid"].sum() == 0 and labels["aux_sem_valid"].sum() == 0
        kept = labels_for_row({"i": 0}, root=root, aux_depth=True, aux_sem=True)
        assert kept["aux_depth_valid"].sum() > 0 and kept["aux_sem_valid"].sum() > 0
    print("loader honors gt_dropped: leftover aux masked")


def _occ_recording_with_drops(tmp: Path):
    """3 ticks x 8 cams: none dropped, rear only, all 8. Leftover planes stay on disk."""
    import json

    import cv2
    import yaml

    from python.perception.occ_geometry import rig_cams

    sys.path.insert(0, str(ROOT / "tests"))
    from synthetic_occ import SEM_CLASSES, render

    cfg = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))
    cams = {c.cam_id: c.scaled(64) for c in rig_cams(cfg)}
    assert len(cams) == 8 and "rear" in cams
    cfg = dict(cfg)
    cfg["cameras"] = [
        dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36])
        for c in cfg["cameras"]
    ]
    rec = Path(tmp) / "rec8"
    rows = []
    for i, drop in enumerate((frozenset(), frozenset({"rear"}), frozenset(cams))):
        files = {}
        for cid, cam in cams.items():
            d, s, bgr = render(cam)
            for kind, arr in (("", bgr), ("_depth", d), ("_sem", s)):
                rel = f"raw/{cid}{kind}/{i:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel}
        row = {"i": i, "t": 0.1 * i, "cams": files, "ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}}
        if drop:
            row.update(gt_dropped=True, gt_dropped_cams=sorted(drop),
                       gt_dropped_reason={c: "job_cap" for c in sorted(drop)})
        rows.append(row)
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
    return rec, cfg, cams


def _assert_occ_partial_drop(ds, cams) -> None:
    """(a) 1 of 8 dropped: leftover rear plane skipped, other 7 kept, RGB intact."""
    by_i = {int(ds[i]["meta"]["i"]): ds[i] for i in range(len(ds))}
    assert 1 in by_i, sorted(by_i)
    s1 = by_i[1]
    kept7 = sorted(c for c in cams if c != "rear")
    assert sorted(s1["images"]) == sorted(cams)
    assert "rear" not in s1["meta"]["label_cams"]
    assert sorted(s1["meta"]["label_cams"]) == kept7


def _assert_occ_full_drop(ds) -> None:
    """(b) All 8 dropped: that tick is excluded (no sample)."""
    by_i = {int(ds[i]["meta"]["i"]): ds[i] for i in range(len(ds))}
    assert 2 not in by_i, "all-dropped tick was emitted as a labeled sample"
    assert len(ds) == 2, len(ds)


def check_occ_shards_honor_gt_dropped() -> None:
    """recording_to_shards must not fuse leftover planes for gt_dropped cams."""
    from python.data.occ_shards import OccShardDataset, recording_to_shards

    with tempfile.TemporaryDirectory() as tmp:
        rec, cfg, cams = _occ_recording_with_drops(Path(tmp))
        ds = OccShardDataset(recording_to_shards(rec, Path(tmp) / "sh", cfg))
        try:
            s0 = ds[0]
            assert int(s0["meta"]["i"]) == 0
            assert sorted(s0["meta"]["label_cams"]) == sorted(cams)
            _assert_occ_partial_drop(ds, cams)
            _assert_occ_full_drop(ds)
        finally:
            ds.close()
    print("occ shards honor gt_dropped: 7/8 kept, all-dropped tick excluded")


def check_shutdown_flush_keeps_queued_labels() -> None:
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        queue = RawWriteQueue(RawFrameWriter(root, [{"id": "main"}]), max_depth=16)
        n = 10
        for i in range(n):
            assert _write_tick(queue, cam, i + 1)
        report = queue.close()
        assert report.get("ok") is True, report
        assert int(report.get("gt_labeled") or 0) == n, report
        assert int(report.get("gt_dropped") or 0) == 0, report
        state = [__import__("json").loads(line) for line in (root / "state.jsonl").read_text().splitlines() if line.strip()]
        assert len(state) == n
        assert all("main_depth" in r["cams"] and "main_sem" in r["cams"] for r in state)
    print(f"shutdown flush: {n}/{n} queued labels reached disk")



def _occ_mutant_case(which: str) -> None:
    """Run one occ assertion through the currently patched recording_to_shards."""
    from python.data.occ_shards import OccShardDataset
    import python.data.occ_shards as occ_shards

    with tempfile.TemporaryDirectory() as tmp:
        rec, cfg, cams = _occ_recording_with_drops(Path(tmp))
        ds = OccShardDataset(occ_shards.recording_to_shards(rec, Path(tmp) / "sh", cfg))
        try:
            if which == "partial":
                _assert_occ_partial_drop(ds, cams)
            elif which == "full":
                _assert_occ_full_drop(ds)
            else:
                raise ValueError(which)
        finally:
            ds.close()


def _catch(fn) -> bool:
    try:
        fn()
        return False
    except AssertionError:
        return True


def check_mutants_are_caught() -> None:
    """Source-level and hook mutants of the three failure modes must fail the checks."""
    import python.data.gt_offtick as gt_mod
    import python.data.raw_frames as raw_frames

    # 1) No snapshot: worker decodes the live buffer the caller still holds.
    #     Rebuild a job.raw alias to the live array inside labels_from_job.
    real_labels = gt_mod.labels_from_job
    live_holder: dict = {"raw": None}

    def no_snapshot(job):
        # Pretend the worker re-queried the live camera: use the mutated raw.
        if live_holder["raw"] is not None:
            job = type(job)(
                cam_id=job.cam_id,
                raw=live_holder["raw"],
                cam=job.cam,
                seq=job.seq,
                sim_frame_id=job.sim_frame_id,
                cap_est=job.cap_est,
                stamp=job.stamp,
                nbytes=job.nbytes,
            )
        return real_labels(job)

    # Drive a tiny pairing case with the mutant hook.
    cam = _LiveCam()
    caught = False
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gt_mod.labels_from_job = no_snapshot  # type: ignore[method-assign]
        try:
            worker = TrainGtOfftick(max_depth=16, workers=1)
            queue = RawWriteQueue(RawFrameWriter(root, [{"id": "main"}]), max_depth=16, gt_worker=worker)
            worker.on_result = queue._on_gt_result
            worker.on_fail = queue._on_gt_fail
            # Manual ticks so we can point the mutant at the live raw.
            import scripts.collect_scene_lanes as collect

            for i in range(4):
                cam.set_state(i + 1)
                frames, stamps, _r = collect._poll_cameras({"main": cam})
                snaps = collect.take_train_gt_snaps()
                live_holder["raw"] = {"depth": cam.depth, "annotation": cam.ann}
                cam.set_state(i + 50)
                assert queue.submit({"main": frames["main"]}, timestamps=stamps, gt_jobs=[snaps["main"]], **_payload(i))
            queue.close()
            from python.data.raw_frames import load_raw_camera

            rows = [__import__("json").loads(line) for line in (root / "state.jsonl").read_text().splitlines() if line.strip()]
            # At least one early row should show the later state's depth if the mutant worked.
            bad = False
            for i, row in enumerate(rows, start=1):
                depth = load_raw_camera(root, "main_depth", row["i"])
                if depth is not None and int(depth[0, 0]) != _expect_depth_cm(i):
                    bad = True
            caught = bad
        finally:
            gt_mod.labels_from_job = real_labels  # type: ignore[method-assign]
    assert caught, "no-snapshot mutant was not caught (labels still matched capture-time state)"
    print("mutant caught: no snapshot (worker reads live state)")

    # 2) Blocking put: try_submit sleeps, so the tick-time check fails.
    real_submit = TrainGtOfftick.try_submit

    def blocking_put(self, job):
        time.sleep(0.2)
        return real_submit(self, job)

    TrainGtOfftick.try_submit = blocking_put  # type: ignore[method-assign]
    try:
        # _write_tick / submit path must now exceed the 80 ms budget.
        import scripts.collect_scene_lanes as collect

        cam = _LiveCam()
        with tempfile.TemporaryDirectory() as tmp:
            queue = RawWriteQueue(RawFrameWriter(Path(tmp), [{"id": "main"}]), max_depth=4)
            cam.set_state(1)
            t0 = time.perf_counter()
            frames, stamps, _r = collect._poll_cameras({"main": cam})
            snaps = collect.take_train_gt_snaps()
            queue.submit({"main": frames["main"]}, timestamps=stamps, gt_jobs=[snaps["main"]], **_payload(0))
            spent = time.perf_counter() - t0
            queue.close()
        caught_block = spent >= 0.08
    finally:
        TrainGtOfftick.try_submit = real_submit  # type: ignore[method-assign]
    assert caught_block, f"blocking-put mutant was not caught (tick spent {spent:.3f}s)"
    print("mutant caught: blocking put")

    # 2b) Blocking put only when the queue is full. The empty-queue tick
    # budget still passes; check_full_queue_submit_never_blocks must fail.
    def blocking_put_when_full(self, job):
        nbytes = int(job.nbytes or 0)
        with self._lock:
            full = (
                self._closed
                or self._queued >= self.max_depth
                or self._bytes + nbytes > self.max_bytes
            )
        if full:
            time.sleep(0.2)
        return real_submit(self, job)

    TrainGtOfftick.try_submit = blocking_put_when_full  # type: ignore[method-assign]
    try:
        caught_full = _catch(check_full_queue_submit_never_blocks)
    finally:
        TrainGtOfftick.try_submit = real_submit  # type: ignore[method-assign]
    assert caught_full, "full-queue blocking-put mutant was not caught"
    print("mutant caught: blocking put when queue is full")

    # 3) Silent drop: try_submit rejects without incrementing dropped.
    def silent_drop(self, job):
        return False

    TrainGtOfftick.try_submit = silent_drop  # type: ignore[method-assign]
    try:
        # Replicate the accounting assertion from the queue-full check.
        cam = _LiveCam()
        with tempfile.TemporaryDirectory() as tmp:
            worker = TrainGtOfftick(max_depth=32, workers=1)
            queue = RawWriteQueue(RawFrameWriter(Path(tmp), [{"id": "main"}]), max_depth=8, gt_worker=worker)
            worker.on_result = queue._on_gt_result
            worker.on_fail = queue._on_gt_fail
            attempts = 4
            for i in range(attempts):
                _write_tick(queue, cam, i + 1)
            report = queue.close()
            labeled = int(report.get("gt_labeled") or 0)
            dropped = int(report.get("gt_dropped") or 0)
            failed = int(report.get("gt_failed") or 0)
            caught_silent = labeled + dropped + failed != attempts
    finally:
        TrainGtOfftick.try_submit = real_submit  # type: ignore[method-assign]
    assert caught_silent, f"silent-drop mutant was not caught (labeled={labeled} dropped={dropped} failed={failed})"
    print("mutant caught: silent drop")

    # 4) Ignore the byte cap: raise max_bytes during try_submit so only the
    # job-count cap can fire. check_byte_cap_drops_before_job_count must fail.
    def ignore_byte_cap(self, job):
        saved = self.max_bytes
        self.max_bytes = 2**62
        try:
            return real_submit(self, job)
        finally:
            self.max_bytes = saved

    TrainGtOfftick.try_submit = ignore_byte_cap  # type: ignore[method-assign]
    try:
        caught_bytes = _catch(check_byte_cap_drops_before_job_count)
    finally:
        TrainGtOfftick.try_submit = real_submit  # type: ignore[method-assign]
    assert caught_bytes, "byte-cap-ignored mutant was not caught"
    print("mutant caught: ignore byte cap")

    # 5) Strip drop marks so an unpaired colour row looks unlabeled-but-unmarked.
    real_merge = RawWriteQueue._merge_gt

    def strip_drop_marks(self, seq, payload, kwargs):
        payload, kwargs = real_merge(self, seq, payload, kwargs)
        tags = dict((kwargs or {}).get("tags") or {})
        for key in list(tags):
            if str(key).startswith("gt_dropped"):
                tags.pop(key)
        kwargs = dict(kwargs or {})
        if tags:
            kwargs["tags"] = tags
        else:
            kwargs.pop("tags", None)
        return payload, kwargs

    RawWriteQueue._merge_gt = strip_drop_marks  # type: ignore[method-assign]
    try:
        caught_mark = _catch(check_dropped_gt_row_is_marked_not_labeled)
    finally:
        RawWriteQueue._merge_gt = real_merge  # type: ignore[method-assign]
    assert caught_mark, "drop-mark-stripped mutant was not caught"
    print("mutant caught: strip gt_dropped marks")

    # 6) Loader ignores gt_dropped_cams: leftover files / cache are served as labels.
    import python.train.sensor_aux as sensor_aux

    real_dropped = sensor_aux.dropped_train_gt_cams

    def ignore_dropped(row):
        return frozenset()

    sensor_aux.dropped_train_gt_cams = ignore_dropped
    try:
        caught_loader = _catch(check_loader_honors_gt_dropped)
    finally:
        sensor_aux.dropped_train_gt_cams = real_dropped
    assert caught_loader, "loader-ignores-gt_dropped mutant was not caught"
    print("mutant caught: loader ignores gt_dropped")

    # 7) recording_to_shards ignores gt_dropped: leftover planes are fused.
    import python.data.occ_shards as occ_shards
    import python.train.sensor_aux as sensor_aux_occ

    real_rts = occ_shards.recording_to_shards

    def ignore_occ_dropped(root, out_dir, cams_cfg, **kwargs):
        saved = sensor_aux_occ.dropped_train_gt_cams
        sensor_aux_occ.dropped_train_gt_cams = lambda row: frozenset()
        try:
            return real_rts(root, out_dir, cams_cfg, **kwargs)
        finally:
            sensor_aux_occ.dropped_train_gt_cams = saved

    occ_shards.recording_to_shards = ignore_occ_dropped
    try:
        caught_partial = _catch(lambda: _occ_mutant_case("partial"))
        caught_full = _catch(lambda: _occ_mutant_case("full"))
    finally:
        occ_shards.recording_to_shards = real_rts
    assert caught_partial, "occ-ignore-gt_dropped mutant was not caught on partial 1-of-8 drop"
    assert caught_full, "occ-ignore-gt_dropped mutant was not caught on full-drop exclusion"
    print("mutant caught: recording_to_shards ignores gt_dropped (partial and full)")

def check_take_train_gt_compat_still_decodes() -> None:
    """Existing tests call take_train_gt() after poll and still get arrays."""
    import scripts.collect_scene_lanes as collect

    cam = _LiveCam()
    cam.set_state(2)
    frames, _s, reasons = collect._poll_cameras({"main": cam})
    assert "main" in frames and not reasons
    gt = collect.take_train_gt()
    assert "main_depth" in gt and "main_sem" in gt
    assert collect.take_train_gt() == {}
    print("take_train_gt compat still returns planes after poll")


def main() -> None:
    check_poll_does_not_call_train_gt_from_raw()
    check_submit_does_not_wait_for_slow_gt()
    check_pairing_uses_capture_snapshot_not_later_state()
    check_bounded_queue_counts_and_logs_drops()
    check_full_queue_submit_never_blocks()
    check_byte_cap_drops_before_job_count()
    check_dropped_gt_row_is_marked_not_labeled()
    check_loader_honors_gt_dropped()
    check_occ_shards_honor_gt_dropped()
    check_shutdown_flush_keeps_queued_labels()
    check_take_train_gt_compat_still_decodes()
    check_mutants_are_caught()
    print("test_recorder_gt_offtick: all checks passed")


if __name__ == "__main__":
    main()
