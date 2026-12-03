#!/usr/bin/env python3
"""Recorder capture stamp: a bracket that contains the true render, and its consumers.

beamngpy gives a camera frame no sim time (logs/stamp_beamngpy_clock.txt), so
the unstepped stamp is a host perf_counter bracket [cap_lo, cap_hi] with cap_est
its middle and cap_unc_s its half width (declared, never fitted). The stepped
clock (sim_state) is tested in test_capture_clock.py.

* A deterministic stub GE renders at known instants; the recorder's own
  ``_poll_cameras`` + ``RawFrameWriter`` must store brackets that contain
  every render, and repeats must keep their bracket.
* The recorder's repeat test is stale-frame QC's ``frame_signature`` definition
  on the same pixels the PNG holds (one definition).
* Synthetic clip with a known skew: the true capture lies inside every
  bracket for stop bars, crosswalk edges and signal lamps, and
  ``stamp_reproj_check`` grades on the worst case over the bracket (fail-closed).
  No offset is fitted.
* A failed or missing bracket is unstamped: row pose, no raise, no wait.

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

    def __init__(self, ge: _GE) -> None:
        self.ge = ge

    def stream_raw(self) -> dict:
        return {"colour": self.ge.buf.copy()}


def _reset() -> None:
    getattr(collect, "_CAP_PREV", {}).clear()  # absent on main: the bracket assertions then fail


def check_bracket_contains_render() -> None:
    _reset()
    ge = _GE()
    cams = {"main": _ShmCam(ge), "wide": _ShmCam(ge)}
    rows, truth = [], []
    with tempfile.TemporaryDirectory() as d:
        w = RawFrameWriter(d, [])
        for k in range(12):
            if k % 4 != 3:  # every 4th tick re-reads the same picture
                time.sleep(0.003)
                ge.render()
            time.sleep(0.006)
            frames, stamps, _ = collect._poll_cameras(cams)
            truth.append({cid: ge.rendered[int(np.asarray(f).reshape(-1)[0])] for cid, f in frames.items()})
            rows.append(w.write(frames, t=time.time(), timestamps=stamps))
    for k, (row, tr) in enumerate(zip(rows, truth)):
        for cid in ("main", "wide"):
            meta = row["cams"][cid]
            assert "cap_lo" in meta and "cap_hi" in meta, f"no capture bracket in row: {sorted(meta)}"
            if k == 0:
                assert meta["cap_lo"] is None and meta["cap_how"] == "first", meta
                assert meta["cap_est"] is None and meta["cap_clock"] is None, meta
                continue
            lo, hi = meta["cap_lo"], meta["cap_hi"]
            assert lo is not None and lo - 1e-6 <= tr[cid] <= hi + 1e-6, f"tick {k} {cid}: render {tr[cid]:.6f} outside {lo}..{hi}"
            assert abs(meta["cap_unc_s"] - 0.5 * (hi - lo)) < 2e-6, meta
            assert meta["cap_clock"] == "perf" and abs(meta["cap_est"] - 0.5 * (lo + hi)) < 2e-6, meta
            if k % 4 == 3:
                prev = rows[k - 1]["cams"][cid]
                assert meta["cap_how"] == "repeat" and (lo, hi) == (prev["cap_lo"], prev["cap_hi"]), (k, cid, meta)
    print("  every render inside [cap_lo, cap_hi]; repeats keep their bracket")


def check_signature_is_stale_frame_qc() -> None:
    from python.data.raw_frames import read_image_file

    try:
        from python.train.stale_frame_qc import frame_signature  # type: ignore[import-not-found]
    except ImportError:  # not on main yet: the recorder uses its byte-identical twin
        from python.collect.stepped import _local_signature
        from python.data.raw_frames import read_image_file

        def frame_signature(src):  # type: ignore[no-redef]
            return _local_signature(src if isinstance(src, np.ndarray) else read_image_file(src))

    _reset()
    ge = _GE()
    ge.render()
    got = collect._fetch_camera("main", _ShmCam(ge))
    with tempfile.TemporaryDirectory() as d:
        row = RawFrameWriter(d, []).write({"main": got["image"]}, t=time.time(), timestamps={"main": 1.0})
        on_disk = frame_signature(Path(d) / row["cams"]["main"]["file"])
        disk_img = read_image_file(Path(d) / row["cams"]["main"]["file"])
    # The written PNG is the signed frame (stale_frame_qc definition, full frame) ...
    assert frame_signature(got["image"]) == on_disk, on_disk
    # ... and the bracket sig is the strided sig of those same pixels (gvd-cam-fetch-parallel AC3).
    from python.data.capture_stamp import frame_sig_strided

    assert got["window"]["sig"] == frame_sig_strided(got["image"]) == frame_sig_strided(disk_img), got["window"].get("sig")
    print("  written PNG == stale_frame_qc.frame_signature of the frame; bracket sig == frame_sig_strided of it")


# ---- synthetic clip: ego at v m/s along +x, ego read every 0.2 s, true capture DELTA before it ----
DELTA = -0.15
MOUNT = {"pos_m": [0.0, 1.5, 1.4], "yaw_deg": 0.0, "pitch_deg": -4.0, "fov_v": 50.0, "resolution": [640, 480]}


def _clip(v: float, skew: float = DELTA, n: int = 12) -> list[dict]:
    rows = []
    for k in range(n):
        e = 10.0 + 0.2 * k
        rows.append({
            "i": k, "t": 1000.0 + 0.2 * k, "tick_pc": e + 0.01, "segment": "s0",
            "ego": {"pos": [v * (e - 10.0), 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "pc_before": e - 0.005, "pc_after": e + 0.005},
            # cams.t lies on purpose; the bracket is [previous read start, this read end].
            "cams": {"main": {**MOUNT, "t": 1000.0 + 0.2 * k + 0.03, "cap_lo": None if k == 0 else round(e - 0.2 - 0.1, 6),
                              "cap_hi": round(e - 0.1 + 1e-5, 6), "cap_how": "first" if k == 0 else "changed",
                              "cap_est": None if k == 0 else round(e - 0.2 + 1e-5 / 2, 6),
                              "cap_clock": None if k == 0 else "perf"}},
        })
    return rows


def _marks(rows: list[dict], v: float, skew: float = DELTA) -> list[dict]:
    from python.perception.lanes import CameraPose
    from scripts.stamp_reproj_check import pixel_of

    cam = CameraPose("main", *MOUNT["pos_m"], MOUNT["yaw_deg"], MOUNT["pitch_deg"], MOUNT["fov_v"], 640, 480)
    marks = []
    for k in range(2, len(rows) - 1):
        x_true = v * (10.0 + 0.2 * k + skew - 10.0)  # ego x at the true capture; heading +x, ego-right = -y
        u, vv, _ = pixel_of(cam, 0.7, 10.0, 0.0)
        marks.append({"type": "stop_bar", "i": k, "cam": "main", "u": u, "v": vv,
                      "world_seg": [[x_true + 10.0, -3.0, 0.0], [x_true + 10.0, 3.0, 0.0]]})
        u, vv, _ = pixel_of(cam, -1.0, 14.0, 0.0)
        marks.append({"type": "crosswalk_edge", "i": k, "cam": "main", "u": u, "v": vv,
                      "world_seg": [[x_true + 14.0, -4.0, 0.0], [x_true + 14.0, 4.0, 0.0]]})
        u, vv, _ = pixel_of(cam, -4.0, 25.0, 5.5)
        marks.append({"type": "signal_lamp", "i": k, "cam": "main", "u": u, "v": vv,
                      "world": [x_true + 25.0, 4.0, 5.5], "ground_z": 0.0})
    return marks


def check_true_capture_inside_bracket() -> None:
    """Known skew: the true capture time is inside every stamped bracket; no offset is fitted or applied."""
    from python.data.capture_stamp import pose_bracket
    from scripts.stamp_reproj_check import obs_error, reproj, _prepared

    for v in (10.0, 3.0):
        rows = _clip(v)
        marks = _marks(rows, v)
        for m, k, cam in _prepared(rows, marks):
            pb = pose_bracket(rows, k, "main")
            assert pb["how"] == "stamped" and pb["clock"] == "perf", pb
            t_true = 10.0 + 0.2 * k + DELTA
            assert pb["lo"] <= t_true <= pb["hi"], (k, pb["lo"], t_true, pb["hi"])
            e = [obs_error(m, cam, p, 0.0) for p in pb["poses"]]
            truth = obs_error(m, cam, {"pos": [v * (0.2 * k + DELTA), 0.0, 0.0], "dir": [1.0, 0.0, 0.0]}, 0.0)
            assert truth is not None and truth < 0.01 and max(e) >= truth, (m["type"], e, truth)
        rep = reproj(rows, marks)
        assert rep["n"] == len(marks) and rep["p95_worst_m"] is not None, rep
        assert set(rep["by_type_worst"]) == {"stop_bar", "crosswalk_edge", "signal_lamp"}, rep
        # Row pose (the tick read) is off by v*|DELTA| along track.
        assert abs(rep["row_pose"]["p50_m"] - v * abs(DELTA)) < 0.05 * v, rep["row_pose"]
    import scripts.stamp_reproj_check as src

    assert not hasattr(src, "fit_offset"), "no fitted offset anywhere"
    print(f"  true capture (skew {DELTA} s) inside every bracket for stop_bar / crosswalk_edge / signal_lamp at 10 and 3 m/s")


def check_grade_uses_bracket_worst_case() -> None:
    from python.data.capture_stamp import label_grade
    from scripts.stamp_reproj_check import reproj

    fast = reproj(_clip(10.0), _marks(_clip(10.0), 10.0))
    slow = reproj(_clip(0.5), _marks(_clip(0.5), 0.5))
    # 10 m/s with a ~0.21 s bracket: worst case ~1 m even though the mid is close. Not label-grade.
    assert fast["p95_worst_m"] > 0.25 and label_grade(fast["p95_worst_m"], fast["n"])["label_grade"] is False, fast
    assert slow["p95_worst_m"] <= 0.25 and label_grade(slow["p95_worst_m"], slow["n"])["label_grade"] is True, slow
    print(f"  grade on worst case: 10 m/s p95_worst {fast['p95_worst_m']} m (not label-grade), 0.5 m/s {slow['p95_worst_m']} m")


def check_failed_bracket_falls_back() -> None:
    from python.data.capture_stamp import capture_bracket, pose_bracket

    for bad in [(None, 1.0), (1.0, None), (2.0, 1.0), (float("nan"), 1.0), ("x", 1.0), (1.0, float("inf"))]:
        fields, keep = capture_bracket({"pc_before": 0.5, "sig": "a", "cap_lo": 0.4, "cap_hi": 0.6}, *bad, "b")
        assert fields["cap_lo"] is None and fields["cap_hi"] is None and keep == {}, (bad, fields)
    _reset()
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
    assert stamps["main"]["cap_hi"] is None, stamps["main"]
    with tempfile.TemporaryDirectory() as d:
        row = RawFrameWriter(d, []).write(frames, t=time.time(), timestamps=stamps)
        old = RawFrameWriter(d + "/o", []).write(frames, t=1.0, timestamps={"main": {"wall": 0.9}})
    assert row is not None and row["cams"]["main"]["cap_hi"] is None, row["cams"]["main"]
    assert "cap_hi" not in old["cams"]["main"], old["cams"]["main"]  # pre-stamp writers add no keys
    for r in (row, old):
        r["ego"] = {"pos": [5.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0], "pc_before": 1.0, "pc_after": 1.1}
        got = pose_bracket([r], 0, "main")
        assert got["how"] == "unstamped" and got["poses"][0]["pos"] == [5.0, 1.0, 0.0], got
    rows = _clip(10.0)
    assert pose_bracket(rows, 1, "main")["how"] == "unstamped"  # bracket needs ego reads on both sides: not extrapolated
    print("  failed/missing bracket -> unstamped row pose, no raise, poll not held")


def check_label_grade_fail_closed() -> None:
    from python.data.capture_stamp import QC_FILE, clip_label_grade, label_grade

    assert label_grade(None)["label_grade"] is False
    assert label_grade(0.1)["label_grade"] is False  # no n: not measured
    assert label_grade(float("nan"), 5)["label_grade"] is False
    assert label_grade(0.26, 5)["label_grade"] is False
    assert label_grade(0.25, 5)["label_grade"] is True
    with tempfile.TemporaryDirectory() as d:
        assert clip_label_grade(d)["label_grade"] is False
        (Path(d) / QC_FILE).write_text("{bad", encoding="utf-8")
        assert clip_label_grade(d)["label_grade"] is False
        (Path(d) / QC_FILE).write_text(json.dumps({"reproj": {"p95_m": 0.1, "n": 9}}), encoding="utf-8")
        assert clip_label_grade(d)["label_grade"] is False  # a point p95 is not accepted
        (Path(d) / QC_FILE).write_text(json.dumps({"reproj": {"p95_worst_m": 0.12, "n": 9}}), encoding="utf-8")
        assert clip_label_grade(d)["label_grade"] is True
    print("  label-grade fail-closed on worst-case p95 <= 0.25 m")


def check_latency_report() -> None:
    from python.data.capture_stamp import stamp_latency_ms

    rep = stamp_latency_ms(_clip(10.0))["main"]
    assert rep["n"] == 11 and rep["unstamped"] == 1, rep
    assert abs(rep["max_lat"]["p50"] - 310.0) < 1e-3 and abs(rep["min_lat"]["p50"] - 109.99) < 1e-3, rep
    print(f"  latency (tick - bracket) {rep}")


def check_runtime_does_not_import() -> None:
    hits = [str(p) for sub in ("python/perception", "python/planning", "python/control", "python/runtime")
            for p in (ROOT / sub).rglob("*.py") if "capture_stamp" in p.read_text(encoding="utf-8", errors="ignore")]
    if "capture_stamp" in (ROOT / "python/run_vision.py").read_text(encoding="utf-8", errors="ignore"):
        hits.append("python/run_vision.py")
    assert not hits, hits


def main() -> int:
    failed = 0
    for check in (check_bracket_contains_render, check_signature_is_stale_frame_qc, check_true_capture_inside_bracket,
                  check_grade_uses_bracket_worst_case, check_failed_bracket_falls_back, check_label_grade_fail_closed,
                  check_latency_report, check_runtime_does_not_import):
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
