#!/usr/bin/env python3
"""Recorder capture stamp: the bracket contains the true render instant, consumers use it.

* A stub shared-memory camera "renders" at known perf_counter instants; the
  recorder's own ``_poll_cameras`` + ``RawFrameWriter`` must store a bracket
  [cap_lo, cap_hi] that contains each render and an estimate inside it.
  ``cams.<cid>.t`` (wall after the ~us buffer copy) is not that instant.
* Synthetic skewed stamp: the label pose for a frame comes from the stamp,
  not from the tick (``row.t`` / ``row.tick_pc``) or ``cams.<cid>.t``.
* A failed or missing bracket is an unstamped frame: the row is still written,
  the consumer falls back to the row pose marked "unstamped", nothing raises,
  and the tick is not held up.
* Not-label-grade gate is fail-closed on the reprojection p95.

Each check runs on its own so a failure on main shows which part is missing.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.collect_scene_lanes as collect  # noqa: E402
from python.data.raw_frames import RawFrameWriter  # noqa: E402


class _GE:
    """Deterministic game engine: ``render()`` writes a new buffer and logs its perf instant."""

    def __init__(self) -> None:
        self.n = 0
        self.buf = np.zeros((16, 16, 3), np.uint8)
        self.rendered: dict[int, float] = {}

    def render(self) -> None:
        self.n += 1
        self.buf = np.full((16, 16, 3), self.n % 250 + 1, np.uint8)
        self.rendered[self.n % 250 + 1] = time.perf_counter()


class _ShmCam:
    resolution = (16, 16)

    def __init__(self, ge: _GE, update_s: float | None = None) -> None:
        self.ge = ge
        self.gvd_update_s = update_s

    def stream_raw(self) -> dict:
        return {"colour": self.ge.buf.copy()}


def _ids(frame) -> int:
    return int(np.asarray(frame).reshape(-1)[0])


def check_bracket_contains_render() -> None:
    getattr(collect, "_CAP_PREV", {}).clear()  # absent on main: the bracket assertions then fail
    ge = _GE()
    cams = {"main": _ShmCam(ge), "wide": _ShmCam(ge, update_s=0.004)}
    with tempfile.TemporaryDirectory() as d:
        w = RawFrameWriter(d, [])
        rows = []
        truth = []
        for k in range(12):
            if k % 4 != 3:  # every 4th tick re-reads the same picture (stale buffer)
                time.sleep(0.003)
                ge.render()
            time.sleep(0.006)  # render -> read gap: cams.t is born after this
            frames, stamps, _ = collect._poll_cameras(cams)
            truth.append({cid: ge.rendered[_ids(f)] for cid, f in frames.items()})
            rows.append(w.write(frames, t=time.time(), timestamps=stamps))
    for k, (row, tr) in enumerate(zip(rows, truth)):
        for cid in ("main", "wide"):
            meta = row["cams"][cid]
            assert "cap_est" in meta and "cap_lo" in meta and "cap_hi" in meta, f"no capture bracket in row: {sorted(meta)}"
            if k == 0:
                assert meta["cap_lo"] is None, meta  # first read: no lower bound
                continue
            lo, hi, est = meta["cap_lo"], meta["cap_hi"], meta["cap_est"]
            assert lo is not None and est is not None, (k, cid, meta)
            assert lo - 1e-6 <= tr[cid] <= hi + 1e-6, f"tick {k} {cid}: render {tr[cid]:.6f} outside [{lo:.6f}, {hi:.6f}]"
            assert lo - 1e-6 <= est <= hi + 1e-6, (k, cid, meta)
            if k % 4 == 3:
                assert meta["cap_how"] == "repeat" and est == rows[k - 1]["cams"][cid]["cap_est"], (k, cid, meta)
    # The wide cam declares a 4 ms update: its estimate is U/2 before the read (clamped).
    assert rows[1]["cams"]["wide"]["cap_how"] == "update_half", rows[1]["cams"]["wide"]
    assert rows[1]["cams"]["main"]["cap_how"] == "bracket_mid", rows[1]["cams"]["main"]
    print("  bracket contains every render; repeats keep their capture")


def _rows(skew_s: float) -> list[dict]:
    """Ego at 10 m/s along +x; ego read at pc 10.0, 10.2, 10.4; main captured ``skew_s`` before each read."""
    rows = []
    for i in range(3):
        pc = 10.0 + 0.2 * i
        rows.append({
            "i": i, "t": 1000.0 + 0.2 * i + 0.05, "tick_pc": pc + 0.05, "segment": "s0",
            "ego": {"pos": [2.0 * i, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "pc_before": pc - 0.01, "pc_after": pc + 0.01},
            # cams.t deliberately lies (a copy instant 30 ms after the tick read): must be ignored.
            "cams": {"main": {"t": 1000.0 + 0.2 * i + 0.03, "cap_lo": pc - skew_s - 0.02, "cap_hi": pc,
                              "cap_est": pc - skew_s, "cap_how": "update_half"}},
        })
    return rows


def check_consumer_uses_stamp() -> None:
    from python.data.capture_stamp import pose_at_stamp

    rows = _rows(0.1)
    got = pose_at_stamp(rows, 1, "main")
    assert got is not None and got["how"] == "stamped", got
    # Captured 0.1 s before the row-1 ego read at 10 m/s: 1.0 m behind the row pose.
    assert abs(got["pos"][0] - 1.0) < 1e-9, got
    assert abs(got["pos"][0] - rows[1]["ego"]["pos"][0]) > 0.5, "consumer returned the tick pose"
    zero = pose_at_stamp(_rows(0.0), 1, "main")
    assert zero["how"] == "stamped" and abs(zero["pos"][0] - 2.0) < 1e-9, zero
    print("  consumer pose follows the skewed stamp (1.0 m back), not tick t / cams.t")


def check_failed_bracket_falls_back() -> None:
    from python.data.capture_stamp import capture_bracket, pose_at_stamp

    for bad in [(None, 1.0), (1.0, None), (2.0, 1.0), (float("nan"), 1.0), ("x", 1.0), (1.0, float("inf"))]:
        fields, keep = capture_bracket({"pc_before": 0.5, "sig": 1, "cap_est": 0.4}, *bad, 7)
        assert fields["cap_est"] is None and fields["cap_how"] == "none" and keep == {}, (bad, fields)
    # Recorder: a read whose window has no perf pair is written unstamped, promptly.
    getattr(collect, "_CAP_PREV", {}).clear()  # absent on main: the bracket assertions then fail
    ge = _GE()
    ge.render()
    real = collect._read_camera

    def broken(cid, cam, window=None):
        image, reason, raw = real(cid, cam, window)
        if window is not None:
            window.pop("perf_before", None)
        return image, reason, raw

    collect._read_camera = broken
    try:
        t0 = time.perf_counter()
        frames, stamps, reasons = collect._poll_cameras({"main": _ShmCam(ge)})
        spent = time.perf_counter() - t0
    finally:
        collect._read_camera = real
    assert "main" in frames and not reasons, (frames.keys(), reasons)
    assert spent < 0.05, f"failed bracket held the poll {spent:.3f} s"
    assert stamps["main"]["cap_est"] is None, stamps["main"]
    with tempfile.TemporaryDirectory() as d:
        row = RawFrameWriter(d, []).write(frames, t=time.time(), timestamps=stamps)
    assert row is not None and row["cams"]["main"]["cap_est"] is None, row["cams"]["main"]
    row["ego"] = {"pos": [5.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0], "pc_before": 1.0, "pc_after": 1.1}
    got = pose_at_stamp([row], 0, "main")
    assert got == {"pos": [5.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0], "how": "unstamped", "stamp": None}, got
    # Old recordings (no bracket keys at all): no keys added, unstamped.
    with tempfile.TemporaryDirectory() as d:
        old = RawFrameWriter(d, []).write(frames, t=1.0, timestamps={"main": {"wall": 0.9, "mono_before": 1.0, "mono_after": 1.0}})
    assert "cap_est" not in old["cams"]["main"], old["cams"]["main"]
    old["ego"] = {"pos": [1.0, 2.0, 3.0], "dir": [1.0, 0.0, 0.0]}
    assert pose_at_stamp([old], 0, "main")["how"] == "unstamped"
    # A stamp outside every ego bracket is not extrapolated.
    rows = _rows(0.1)
    rows[0]["cams"]["main"]["cap_est"] = 9.0
    rows[0]["cams"]["main"]["cap_lo"] = 8.9
    assert pose_at_stamp(rows, 0, "main")["how"] == "unstamped"
    print("  failed/missing bracket -> unstamped row pose, no raise, poll not held")


def check_label_grade_fail_closed() -> None:
    from python.data.capture_stamp import QC_FILE, clip_label_grade, label_grade

    assert label_grade(None)["label_grade"] is False
    assert label_grade(float("nan"))["label_grade"] is False
    assert label_grade(0.26)["label_grade"] is False
    assert label_grade(0.25)["label_grade"] is True
    assert label_grade(0.1, n=0)["label_grade"] is False
    with tempfile.TemporaryDirectory() as d:
        assert clip_label_grade(d)["label_grade"] is False  # no QC file: not label-grade
        (Path(d) / QC_FILE).write_text("{bad json", encoding="utf-8")
        assert clip_label_grade(d)["label_grade"] is False
        (Path(d) / QC_FILE).write_text(json.dumps({"reproj": {"p95_m": 0.4, "n": 30}}), encoding="utf-8")
        assert clip_label_grade(d)["reason"] == "not_label_grade"
        (Path(d) / QC_FILE).write_text(json.dumps({"reproj": {"p95_m": 0.12, "n": 30}}), encoding="utf-8")
        assert clip_label_grade(d)["label_grade"] is True
    print("  label-grade gate fail-closed at 0.25 m p95")


def check_latency_report() -> None:
    from python.data.capture_stamp import stamp_latency_ms

    rep = stamp_latency_ms(_rows(0.1))
    assert rep["main"]["n"] == 3 and abs(rep["main"]["p50"] - 150.0) < 1e-6, rep
    print(f"  latency report {rep['main']}")


def check_reproj_script_roundtrip() -> None:
    from python.perception.lanes import CameraPose, pose_pixel_of_ground
    from scripts.stamp_reproj_check import reproj

    rows = _rows(0.1)
    mount = {"pos_m": [0.0, 1.5, 1.4], "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_v": 50.0, "resolution": [640, 480]}
    for r in rows:
        r["cams"]["main"].update(mount)
    cam = CameraPose("main", 0.0, 1.5, 1.4, 0.0, -4.0, 50.0, 640, 480)
    marks = []
    for k, (ex, ey) in enumerate([(-0.5, 10.0), (1.2, 7.0), (0.0, 14.0)]):
        uv = pose_pixel_of_ground(cam, ex, ey)
        assert uv is not None
        at_x = 2.0 * 1 - 1.0  # row 1 captured 0.1 s (1.0 m) before its ego read
        # ego heading +x: forward = +x, right = -y
        marks.append({"i": 1, "cam": "main", "u": uv[0], "v": uv[1], "world": [at_x + ey, -ex, 0.0]})
    got = reproj(rows, marks)
    assert got["n"] == 3 and got["p95_m"] < 1e-6, got
    assert abs(got["row_pose"]["p95_m"] - 1.0) < 1e-6, got  # the tick pose is 1.0 m off
    print(f"  reprojection script: stamped p95 {got['p95_m']} m, row pose p95 {got['row_pose']['p95_m']} m")


def check_runtime_does_not_import() -> None:
    hits = []
    for sub in ("python/perception", "python/planning", "python/control", "python/runtime"):
        for path in (ROOT / sub).rglob("*.py"):
            if "capture_stamp" in path.read_text(encoding="utf-8", errors="ignore"):
                hits.append(str(path))
    if "capture_stamp" in (ROOT / "python/run_vision.py").read_text(encoding="utf-8", errors="ignore"):
        hits.append("python/run_vision.py")
    assert not hits, hits


def main() -> int:
    failed = 0
    for check in (check_bracket_contains_render, check_consumer_uses_stamp, check_failed_bracket_falls_back,
                  check_label_grade_fail_closed, check_latency_report, check_reproj_script_roundtrip,
                  check_runtime_does_not_import):
        try:
            check()
            print(f"ok   {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc(limit=2, file=sys.stdout)
    print("test_capture_stamp:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
