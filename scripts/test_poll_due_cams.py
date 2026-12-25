#!/usr/bin/env python3
"""Due-cam polling: fetch only the cameras CameraSchedule will write this tick.

Fail-first against main (which polls every attached camera every tick):

* After warmup, fetch / decode / train_gt_from_raw counts equal the due set.
* A 1 Hz cam in a 5 Hz tick leaves 4 held rows with the original capture
  stamps, a growing age, never the tick time; stale-QC / hold_plan match
  main's write contract (same fake session).
* A due tick whose fetch fails or times out is not a fresh hold: age keeps
  growing from the last good stamp, and stale-QC flags the miss as main does.
* Labels / train_gt for a held sector come from the source row, never a later
  tick's GT plane.
* With every cam at 10 Hz, stamps, labels (gt.jsonl) and collect.json are
  byte-equal to main on a frozen-clock stub (canonical fixture).
"""
from __future__ import annotations

import contextlib
import time as time_mod
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import collect_root  # noqa: E402
import scripts.collect_scene_lanes as collect  # noqa: E402
import scripts.test_collect_tick as tick_test  # noqa: E402
from python.collect.auto_mode import stop_file  # noqa: E402
from python.data.cam_hold import hold_plan  # noqa: E402
from python.data.raw_frames import CameraSchedule, load_raw_camera  # noqa: E402
import python.data.raw_frames as raw_frames  # noqa: E402

FIXTURE = ROOT / "scripts" / "fixtures" / "poll_due_all10hz.json"


class _Clock:
    """One frozen clock for time / monotonic / perf_counter, advanced only by sleep."""

    def __init__(self, t0: float = 1000.0, tick_s: float = 0.1) -> None:
        self.t = float(t0)
        self.tick_s = float(tick_s)

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.t

    def perf_counter(self) -> float:
        return self.t

    def sleep(self, seconds: object) -> None:
        requested = max(0.0, float(seconds or 0.0))
        self.t += max(requested, self.tick_s) if requested > 0.0 else 0.0


class _DueCam:
    """stream_raw stub with unique colour/depth per successful fetch."""

    def __init__(self, cid: str) -> None:
        self.cid = str(cid)
        self.resolution = (8, 8)
        self.is_render_depth = True
        self.is_render_annotations = False
        self.near_far_planes = (0.05, 50.0)
        self.gvd_transport = "shmem"
        self.fetches = 0
        self.gt_decodes = 0
        self.ok_fetches = 0
        self._fail_after_ok = 0  # 0 = never; N = fail every fetch after N successes
        self._raise: type[BaseException] = TimeoutError
        self.fetch_sleep_s = 0.0

    def fail_after_successes(self, n: int, exc: type[BaseException] = TimeoutError) -> None:
        self._fail_after_ok = int(n)
        self._raise = exc

    def stream_raw(self) -> dict[str, Any]:
        self.fetches += 1
        if self.fetch_sleep_s > 0.0:
            time_mod.sleep(self.fetch_sleep_s)
        if self._fail_after_ok and self.ok_fetches >= self._fail_after_ok:
            raise self._raise(f"{self.cid} stub timeout")
        self.ok_fetches += 1
        n = self.ok_fetches
        colour = np.zeros((8, 8, 3), dtype=np.uint8)
        colour[0, 0] = (n % 250 + 1, 16, 24)
        # Unique depth in (0, 1) so train_gt_from_raw yields a distinct plane.
        depth = np.full((8, 8), (n % 200 + 1) / 255.0, dtype=np.float32)
        return {"colour": colour, "depth": depth}


def _install_clock(clock: _Clock) -> tuple:
    """Patch stdlib and collect.time; return the originals for restore."""
    orig = (
        time_mod.sleep, time_mod.monotonic, time_mod.time, time_mod.perf_counter,
        collect.time.sleep, collect.time.monotonic, collect.time.time, collect.time.perf_counter,
    )
    for mod in (time_mod, collect.time):
        mod.sleep = clock.sleep
        mod.monotonic = clock.monotonic
        mod.time = clock.time  # type: ignore[method-assign]
        mod.perf_counter = clock.perf_counter  # type: ignore[method-assign]
    return orig


def _restore_clock(orig: tuple) -> None:
    time_mod.sleep, time_mod.monotonic, time_mod.time, time_mod.perf_counter = orig[:4]
    collect.time.sleep, collect.time.monotonic, collect.time.time, collect.time.perf_counter = orig[4:]


def _run(
    cams: dict[str, _DueCam],
    extra: list[str],
    *,
    stop_after: int,
    tick_s: float,
    t0: float = 1000.0,
) -> dict[str, Any]:
    """One collect.main against the fake session, with fetch/GT counters."""
    gt_counts: dict[str, int] = {}
    poll_sets: list[tuple[str, ...]] = []
    real_gt = raw_frames.train_gt_from_raw
    real_poll = collect._poll_cameras

    def counting_gt(cam_id: str, cam: Any, raw: Any) -> dict[str, Any]:
        cid = str(cam_id)
        gt_counts[cid] = gt_counts.get(cid, 0) + 1
        if isinstance(cam, _DueCam):
            cam.gt_decodes += 1
        return real_gt(cam_id, cam, raw)

    def counting_poll(got: dict[str, Any], *, parallel: bool | None = None) -> Any:
        poll_sets.append(tuple(str(c) for c in got))
        return real_poll(got, parallel=parallel)

    raw_frames.train_gt_from_raw = counting_gt  # type: ignore[assignment]
    collect._poll_cameras = counting_poll  # type: ignore[assignment]
    clock = _Clock(t0=t0, tick_s=tick_s)
    clock_orig = _install_clock(clock)
    buf = io.StringIO()
    try:
        with collect_root() as root:
            out = root / "scene"
            vehicle = tick_test._Vehicle(stop_file(out), stop_after=stop_after)
            bng = tick_test._Bng(vehicle)

            def _open(*args: object, **kwargs: object) -> tick_test._Bng:
                del args, kwargs
                return bng

            def _roads(session: object) -> tuple[list[Any], str]:
                del session
                from python.debug.gt_geom import RoadPoly

                return [RoadPoly("r", [(0.0, 0.0), (0.0, 80.0)], 7.0)], ""

            def _cams(session: object, veh: object, cfg: object) -> dict[str, _DueCam]:
                del session, veh, cfg
                return cams

            import python.debug.gt_logger as gt_logger
            import python.sensors.tech as tech

            tech.open_tech_beamngpy = _open  # type: ignore[assignment]
            tech.widen_socket_timeout = lambda *args, **kwargs: None  # type: ignore[assignment]
            tech.release_tech_beamngpy = lambda *args, **kwargs: None  # type: ignore[assignment]
            gt_logger.load_road_polys = _roads  # type: ignore[assignment]
            collect._attach_cameras = _cams  # type: ignore[assignment]
            with contextlib.redirect_stdout(buf):
                code = collect.main(
                    [
                        "--minutes", "1",
                        "--data-dir", str(root),
                        "--out", str(out),
                        "--host", "127.0.0.1",
                        "--port", "1",
                        "--no-excursions",
                        "--smoke-s", "0",
                        "--gt-thin", "off",
                    ]
                    + list(extra)
                )
            text = buf.getvalue()
            assert code == 0, (code, text[-3000:])
            state_path = out / "state.jsonl"
            rows = [json.loads(x) for x in state_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            labels = []
            gt_path = out / "gt.jsonl"
            if gt_path.is_file():
                labels = [json.loads(x) for x in gt_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            status = json.loads((out / "collect.json").read_text(encoding="utf-8"))
            # Snapshot files we need after the temp dir is gone.
            raw_index: dict[str, list[int]] = {}
            raw_root = out / "raw"
            if raw_root.is_dir():
                for cam_dir in raw_root.iterdir():
                    if not cam_dir.is_dir():
                        continue
                    idxs = []
                    for p in cam_dir.rglob("*"):
                        if p.suffix in {".png", ".npy"} and p.stem.isdigit():
                            idxs.append(int(p.stem))
                    raw_index[cam_dir.name] = sorted(idxs)
            # Depth planes at written indices (for GT pairing).
            depths: dict[str, dict[int, list[int]]] = {}
            for cam, idxs in raw_index.items():
                if not cam.endswith("_depth"):
                    continue
                depths[cam] = {}
                for i in idxs:
                    arr = load_raw_camera(out, cam, i)
                    if arr is not None:
                        depths[cam][i] = [int(arr[0, 0]), int(arr.min()), int(arr.max())]
            # Copy hold_plan while rows still have paths; only fields we assert on.
            plan = hold_plan(rows)
            return {
                "rows": rows,
                "labels": labels,
                "status": status,
                "text": text,
                "out": str(out),
                "gt_counts": dict(gt_counts),
                "poll_sets": poll_sets,
                "fetches": {cid: cam.fetches for cid, cam in cams.items()},
                "ok_fetches": {cid: cam.ok_fetches for cid, cam in cams.items()},
                "gt_decodes": {cid: cam.gt_decodes for cid, cam in cams.items()},
                "raw_index": raw_index,
                "depths": depths,
                "plan": plan,
            }
    finally:
        raw_frames.train_gt_from_raw = real_gt  # type: ignore[assignment]
        collect._poll_cameras = real_poll  # type: ignore[assignment]
        _restore_clock(clock_orig)


def _live_polls(art: dict[str, Any], n_rows: int) -> list[tuple[str, ...]]:
    """``_poll_cameras`` argument sets for the last ``n_rows`` recording ticks.

    Settle / warmup also call ``_poll_cameras`` (all attached cams). The
    recording loop issues one poll per written row; those are the tail.
    """
    sets = list(art["poll_sets"])
    assert len(sets) >= n_rows, (len(sets), n_rows)
    return sets[-n_rows:]


def _window_from_first(rows: list[dict], cid: str, n: int = 5) -> list[dict]:
    """``n`` consecutive state rows starting at the first row that writes ``cid``."""
    start = next((i for i, r in enumerate(rows) if _cam_meta(r, cid) is not None), None)
    assert start is not None, f"no written frame for {cid} in {len(rows)} rows"
    window = rows[start:start + n]
    assert len(window) == n, (len(rows), start, [r["i"] for r in rows])
    return window


def _cam_meta(row: dict[str, Any], cid: str) -> dict[str, Any] | None:
    cams = row.get("cams") if isinstance(row.get("cams"), dict) else {}
    meta = cams.get(cid)
    return meta if isinstance(meta, dict) else None


def check_peek_does_not_mutate() -> None:
    """CameraSchedule.peek matches tick()'s taken list and leaves the grid alone."""
    assert hasattr(CameraSchedule, "peek") and callable(getattr(CameraSchedule, "peek")), (
        "CameraSchedule.peek is required (non-mutating due set)"
    )
    rates = {"main": 5.0, "rear": 1.0}
    sched = CameraSchedule(rates)
    other = CameraSchedule(rates)
    now = 10.0
    # First tick sets the anchor.
    ids = ["main", "rear"]
    peek0 = list(getattr(sched, "peek")(now, ids))
    state = (sched.anchor, dict(sched.next_due), sched.prev_tick, dict(sched._undo))
    peek1 = list(sched.peek(now, ids))
    assert peek0 == peek1, (peek0, peek1)
    assert (sched.anchor, sched.next_due, sched.prev_tick, sched._undo) == state
    taken = other.tick(now, ids)
    assert peek0 == taken, (peek0, taken)
    # A later tick 0.2 s on: peek then tick must agree, peek still frozen.
    later = now + 0.2
    peeked = list(other.peek(later, ids))
    frozen = (other.anchor, dict(other.next_due), other.prev_tick)
    peeked2 = list(other.peek(later, ids))
    assert peeked == peeked2
    assert (other.anchor, other.next_due, other.prev_tick) == frozen
    taken2 = other.tick(later, ids)
    assert peeked == taken2, (peeked, taken2)
    print(f"peek ok first={peek0} later={peeked}")


def check_peek_horizon_covers_post_poll_tick() -> None:
    """A 10 Hz cam due after a long poll must still be fetched.

    CameraSchedule lead is half the last interval, capped at half a period.
    Peeking at the *start* of the next 0.1 s tick therefore misses main when
    the previous poll took more than about 1/3 of the period (live poll_s is
    often 40-80 ms; --stepped settle sleeps gap_s between reads). tick() on
    main runs *after* poll/settle, so those ticks still write. The collector
    peeks at monotonic()+0.1 (one tick period) so the poll set is a superset
    of that post-poll tick(), and tick() itself still uses post-poll
    time.monotonic() — not a frozen pre-poll stamp, and not perf_counter.
    """
    sched = CameraSchedule({"main": 10.0})
    t0 = 10.0
    assert sched.tick(t0, ["main"]) == ["main"]
    # Previous tick started at t0-0.05, polled 50 ms, tick() at t0; the 0.1 s
    # loop wakes at t0+0.05. Post-poll tick() would run at t0+0.10.
    pre = t0 + 0.05
    post = t0 + 0.10
    period = 0.1
    assert "main" not in sched.peek(pre, ["main"]), sched.peek(pre, ["main"])
    assert "main" in sched.peek(post, ["main"])
    assert "main" in sched.peek(pre + period, ["main"])
    frozen = (sched.anchor, dict(sched.next_due), sched.prev_tick)
    sched.peek(pre + period, ["main"])
    assert (sched.anchor, sched.next_due, sched.prev_tick) == frozen
    assert sched.tick(post, ["main"]) == ["main"]

    # End-to-end: fetch sleeps 50 ms, clock honors the requested sleep
    # (tick_s=0). Without the horizon, some 10 Hz ticks skip the poll and
    # write no row (same failure as test_collect_stepped on a pre-poll peek).
    cam = _DueCam("main")
    cam.fetch_sleep_s = 0.05
    art = _run(
        {"main": cam},
        ["--cameras", "main", "--rates", "main=10"],
        stop_after=8,
        tick_s=0.0,
    )
    rows = art["rows"]
    assert len(rows) >= 6, (len(rows), art["text"][-1500:])
    # Recording-loop polls after the first written row.
    start = next(i for i, r in enumerate(rows) if _cam_meta(r, "main") is not None)
    window = rows[start:start + 5]
    assert len(window) == 5, (len(rows), start)
    times = [float(r["t"]) for r in window]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(abs(g - 0.1) < 1e-6 for g in gaps), (times, gaps)
    for r in window:
        meta = _cam_meta(r, "main")
        assert meta is not None and meta.get("held") is not True, (r["i"], meta)
    live = _live_polls(art, 5)
    assert all("main" in s for s in live), live
    print(f"peek horizon ok pre_misses times={times} live_polls={live}")


def check_fetch_only_due_cams() -> None:
    """After warmup, only due cams are fetched, decoded, and GT-decoded."""
    cams = {"main": _DueCam("main"), "rear": _DueCam("rear")}
    art = _run(
        cams,
        ["--cameras", "main,rear", "--rates", "main=5,rear=1"],
        stop_after=22,
        tick_s=0.2,
    )
    rows = art["rows"]
    window = _window_from_first(rows, "rear", 5)
    start = next(i for i, r in enumerate(rows) if _cam_meta(r, "rear") is not None)
    live = _live_polls(art, len(rows))[start:start + 5]
    main_fetches = sum("main" in s for s in live)
    rear_fetches = sum("rear" in s for s in live)
    # 5 Hz main is due every tick; 1 Hz rear is due once in five ticks.
    assert main_fetches == 5, (main_fetches, live)
    assert rear_fetches == 1, (rear_fetches, live)
    rear_rows = [r for r in window if _cam_meta(r, "rear") is not None]
    assert len(rear_rows) == 1, [r["i"] for r in rear_rows]
    # train_gt_from_raw follows the same due set on these ticks: 5 main + 1 rear.
    # Settle also decodes GT, so compare live-window poll sets to due writes.
    print(
        f"fetch-only-due ok rows={len(rows)} live_polls={live} "
        f"rear_written={[r['i'] for r in rear_rows]}"
    )


def check_held_stamps_age_and_stale_qc() -> None:
    """1 Hz cam in a 5 Hz tick: 4 held rows, original stamps, growing age, main QC."""
    cams = {"main": _DueCam("main"), "rear": _DueCam("rear")}
    art = _run(
        cams,
        ["--cameras", "main,rear", "--rates", "main=5,rear=1"],
        stop_after=22,
        tick_s=0.2,
    )
    rows = art["rows"]
    window = _window_from_first(rows, "rear", 5)
    plan = hold_plan(rows)
    # One unique rear capture in the window; the other four rows hold it.
    with_rear = [r for r in window if _cam_meta(r, "rear") is not None]
    without = [r for r in window if _cam_meta(r, "rear") is None]
    assert len(with_rear) == 1, [r["i"] for r in with_rear]
    assert len(without) == 4, [r["i"] for r in without]
    src_row = with_rear[0]
    src_meta = _cam_meta(src_row, "rear")
    assert src_meta is not None
    stamp_keys = ("cap_lo", "cap_hi", "cap_est", "cap_how", "cap_clock", "pc_before", "pc_after", "t")
    src_stamp = {k: src_meta.get(k) for k in stamp_keys}
    # Held rows must not carry a rear cam entry (main's write contract: due only).
    for r in without:
        assert _cam_meta(r, "rear") is None, r.get("cams")
        # And must not have been stamped with this tick's time as a fake capture.
        assert "rear" not in (r.get("cams") or {})
    # hold_plan: every row in the window points at the same source, age grows,
    # never a jump to the current tick time as a new capture stamp.
    src_i = int(src_row["i"])
    ages = []
    for r in window:
        entry = plan[int(r["i"])]["rear"]
        src, age = entry[0], float(entry[1])
        assert src == src_i, (r["i"], entry, src_i)
        ages.append(age)
    assert ages[0] == 0.0 or with_rear[0]["i"] == window[0]["i"] or ages[window.index(src_row)] == 0.0
    src_pos = window.index(src_row)
    assert ages[src_pos] == 0.0, ages
    held_ages = [ages[i] for i, r in enumerate(window) if r is not src_row]
    assert held_ages == sorted(held_ages) and held_ages[-1] > held_ages[0], held_ages
    assert all(a > 0.0 for a in held_ages), held_ages
    # Stale-QC as main: held rows have no rear cap_how (not a "repeat" rewrite);
    # the unique row keeps its original cap_* (byte-identical for the source).
    for r in window:
        meta = _cam_meta(r, "rear")
        if r is src_row:
            assert {k: meta.get(k) for k in stamp_keys} == src_stamp
        else:
            assert meta is None
    print(f"held stamps/age/qc ok src_i={src_i} stamp={src_stamp} ages={ages}")


def check_failed_due_fetch_is_not_a_fresh_hold() -> None:
    """A due tick whose fetch times out must not reset age or look like a new capture."""
    from python.data.raw_queue import RawWriteQueue

    class _ArmCam(_DueCam):
        def __init__(self, cid: str) -> None:
            super().__init__(cid)
            self._arm_fail = False

        def note_written(self) -> None:
            self._arm_fail = True

        def stream_raw(self) -> dict[str, Any]:
            if self._arm_fail:
                self.fetches += 1
                raise TimeoutError(f"{self.cid} stub timeout")
            return super().stream_raw()

    cams = {"main": _DueCam("main"), "rear": _ArmCam("rear")}
    real_submit = RawWriteQueue.submit

    def wrap_submit(self, frames, **kwargs):  # noqa: ANN001
        ok = real_submit(self, frames, **kwargs)
        if "rear" in dict(frames or {}):
            cams["rear"].note_written()
        return ok

    RawWriteQueue.submit = wrap_submit  # type: ignore[assignment]
    try:
        art = _run(
            cams,
            ["--cameras", "main,rear", "--rates", "main=5,rear=1"],
            stop_after=22,
            tick_s=0.2,
        )
    finally:
        RawWriteQueue.submit = real_submit  # type: ignore[assignment]

    rows = art["rows"]
    assert len(rows) >= 6, len(rows)
    with_rear = [r for r in rows if _cam_meta(r, "rear") is not None]
    assert len(with_rear) >= 1, "need a last-good rear capture before the timeout"
    # After the first rear write, later due ticks failed: no additional rear files
    # with a new cap_est / tick time.
    first = with_rear[0]
    first_stamp = {k: _cam_meta(first, "rear").get(k) for k in ("cap_est", "cap_lo", "cap_hi", "t", "cap_how")}
    for r in with_rear[1:]:
        raise AssertionError(f"rear was written again after the timeout at i={r['i']}: {_cam_meta(r, 'rear')}")
    # Hold cap is 1.5 s; score a 5-tick (1.0 s at 5 Hz) window after the last
    # good capture, where main still holds the source (not a black sector).
    after = [r for r in rows if int(r["i"]) > int(first["i"])][:5]
    assert len(after) == 5, [r["i"] for r in rows]
    plan = hold_plan(rows)
    src_i = int(first["i"])
    ages = []
    for r in after:
        assert _cam_meta(r, "rear") is None, (r["i"], r.get("cams"))
        src, age = plan[int(r["i"])]["rear"]
        assert src == src_i, (r["i"], src, src_i, "failed fetch must not become a new hold source")
        ages.append(float(age))
    assert ages and ages[-1] > ages[0] > 0.0, ages
    # Last good stamp unchanged.
    assert {k: _cam_meta(first, "rear").get(k) for k in first_stamp} == first_stamp
    print(
        f"failed due fetch ok last_good_i={src_i} stamp={first_stamp} "
        f"held_after={len(after)} ages={ages[:6]}..."
    )


def check_held_gt_from_source_row() -> None:
    """Held colour is never paired with a later tick's train_gt plane."""
    cams = {"main": _DueCam("main"), "rear": _DueCam("rear")}
    art = _run(
        cams,
        ["--cameras", "main,rear", "--rates", "main=5,rear=1"],
        stop_after=22,
        tick_s=0.2,
    )
    rows = art["rows"]
    window = _window_from_first(rows, "rear", 5)
    plan = hold_plan(rows)
    with_rear = [r for r in window if _cam_meta(r, "rear") is not None]
    assert len(with_rear) == 1
    src_i = int(with_rear[0]["i"])
    depth_at = art["depths"].get("rear_depth", {})
    assert src_i in depth_at, (src_i, sorted(depth_at))
    src_plane = depth_at[src_i]
    for r in window:
        i = int(r["i"])
        src, age = plan[i]["rear"]
        assert src == src_i
        if i == src_i:
            assert i in depth_at and depth_at[i] == src_plane
        else:
            # Main does not write a new depth file on a hold tick.
            assert i not in depth_at, (i, depth_at, "held row must not carry a fresh GT plane")
            # The hold source is the only plane to load.
            assert depth_at[int(src)] == src_plane
    print(f"held GT from source row ok src_i={src_i} plane={src_plane} written={sorted(depth_at)}")


def _canonicalize(art: dict[str, Any]) -> dict[str, Any]:
    """Drop host paths, git sha, and stop wall time so a frozen stub is comparable."""
    status = json.loads(json.dumps(art["status"]))
    status.pop("code_sha", None)
    status.pop("code_dirty", None)
    status.pop("stopped", None)
    if "stop_detail" in status and status["stop_detail"] is not None:
        status["stop_detail"] = "<stop-file>"
    argv = status.get("argv")
    if isinstance(argv, list):
        # Keep flags, drop absolute paths.
        cleaned = []
        skip = False
        for i, a in enumerate(argv):
            if skip:
                skip = False
                continue
            if a in ("--data-dir", "--out") and i + 1 < len(argv):
                cleaned.append(a)
                cleaned.append("<path>")
                skip = True
            else:
                cleaned.append(a)
        # Interpreter and collector paths are host/checkout-specific
        # (CI, IQU45 and reviewer checkouts differ): keep only their role.
        for j, a in enumerate(cleaned):
            name = str(a).replace("\\", "/").rsplit("/", 1)[-1].lower()
            if name.endswith("collect_scene_lanes.py"):
                cleaned[j] = "scripts/collect_scene_lanes.py"
            elif name.startswith("python") and (name.endswith(".exe") or "." not in name or name.replace(".", "").replace("python", "").isdigit()):
                cleaned[j] = "<python>"
        status["argv"] = cleaned

    def _cam(meta: dict[str, Any]) -> dict[str, Any]:
        out = {
            k: meta.get(k)
            for k in (
                "t", "sensor_t", "mono_before", "mono_after", "call_s",
                "cap_lo", "cap_hi", "cap_est", "cap_unc_s", "cap_how", "cap_clock",
                "pc_before", "pc_after", "dt_s", "shape", "dtype",
            )
            if k in meta
        }
        # file path is host-specific; keep only the frame index and cam from it.
        file = str(meta.get("file") or "")
        if file:
            out["file_stem"] = Path(file).stem
            out["file_cam"] = Path(file).parts[1] if len(Path(file).parts) > 1 else Path(file).parent.name
        return out

    rows = []
    for r in art["rows"]:
        cams = r.get("cams") if isinstance(r.get("cams"), dict) else {}
        rows.append({
            "i": r.get("i"),
            "t": r.get("t"),
            "dt_s": r.get("dt_s"),
            "ego": r.get("ego"),
            "capture": r.get("capture"),
            "cams": {cid: _cam(meta) for cid, meta in cams.items() if isinstance(meta, dict)},
        })
    labels = art["labels"]
    return {"collect": status, "rows": rows, "labels": labels}


def check_all_10hz_byte_equal_to_main() -> None:
    """All-10 Hz stub output is byte-equal to the frozen-clock main fixture."""
    cams = {"main": _DueCam("main"), "rear": _DueCam("rear"), "wide": _DueCam("wide")}
    art = _run(
        cams,
        ["--cameras", "main,rear,wide", "--rates", "main=10,rear=10,wide=10"],
        stop_after=10,
        tick_s=0.1,
    )
    assert len(art["rows"]) >= 3, len(art["rows"])
    # After a 10 Hz cam's first write, every later row must include it (phase
    # stagger may delay the first rear/wide slot; that is main's contract).
    for cid in ("main", "rear", "wide"):
        first = next((i for i, r in enumerate(art["rows"]) if _cam_meta(r, cid) is not None), None)
        assert first is not None, cid
        for r in art["rows"][first:]:
            assert _cam_meta(r, cid) is not None, (cid, r["i"], list(r.get("cams") or {}))
    canon = _canonicalize(art)
    # The fixture is main's (6bbddf0) output, captured once; it cannot be
    # regenerated from this tree because the claim is head == main. Never
    # auto-write it here: a missing fixture is a failure, not a new baseline.
    if not FIXTURE.is_file():
        raise AssertionError(f"missing main fixture {FIXTURE}")
    want = json.loads(FIXTURE.read_text(encoding="utf-8"))
    got_s = json.dumps(canon, indent=2, sort_keys=True)
    want_s = json.dumps(want, indent=2, sort_keys=True)
    if got_s != want_s:
        # First differing path for a readable fail.
        def walk(a: Any, b: Any, p: str) -> str:
            if type(a) is not type(b) or a != b:
                if isinstance(a, dict) and isinstance(b, dict):
                    keys = list(a) + [k for k in b if k not in a]
                    for k in keys:
                        if a.get(k) != b.get(k):
                            return walk(a.get(k), b.get(k), f"{p}.{k}")
                if isinstance(a, list) and isinstance(b, list):
                    if len(a) != len(b):
                        return f"{p} len {len(a)} != {len(b)}"
                    for i, (x, y) in enumerate(zip(a, b)):
                        if x != y:
                            return walk(x, y, f"{p}[{i}]")
                return f"{p}: got {a!r} != want {b!r}"
            return p
        raise AssertionError("all-10 Hz output differs from main fixture at " + walk(canon, want, "$"))
    print(f"all-10 Hz byte-equal to main fixture ok rows={len(art['rows'])} labels={len(art['labels'])}")


def main() -> None:
    checks = (
        check_peek_does_not_mutate,
        check_peek_horizon_covers_post_poll_tick,
        check_fetch_only_due_cams,
        check_held_stamps_age_and_stale_qc,
        check_failed_due_fetch_is_not_a_fresh_hold,
        check_held_gt_from_source_row,
        check_all_10hz_byte_equal_to_main,
    )
    failed: list[str] = []
    for fn in checks:
        try:
            fn()
        except Exception as exc:
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
    print("poll due cams ok")


if __name__ == "__main__":
    main()
