#!/usr/bin/env python3
"""Per-frame lane fit metrics are opt-in; disabled output matches main."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import test_lane_vs_hough_eval as fixtures  # noqa: E402
from test_lane_fallback_identity import FIXTURES, adaptive_road, encoded, load_base  # noqa: E402
from python.debug import drive_log, lane_vs_hough_eval as ev  # noqa: E402
from python.perception import lanes  # noqa: E402
from python.perception.lane_select import sanitize_result  # noqa: E402

ENV = "GVD_LANE_FIT_METRICS"


def frames():
    rain = cv2.imread(str(FIXTURES / "rain_000041.png"))
    assert rain is not None
    return [adaptive_road(), rain, np.full((480, 640, 3), 100, np.uint8), None]


def samples():
    out = []
    template = fixtures.fixture()[0]
    for i, img in enumerate(frames()):
        s = dict(template)
        s["_name"] = f"f{i:02d}"
        s["main"] = img
        out.append(s)
    return out


def report(module, **kwargs):
    return module.to_json(module.evaluate(
        samples(), {"hough": lambda s: lanes.lanes_from_view(s["main"])}, **kwargs
    )).encode("utf-8")


def drive_rows(module, results, **kwargs):
    cmd = SimpleNamespace(steer=0.0, throttle=0.0, brake=0.5, reason="plan")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "drive.jsonl"
        log = module.DriveLog(path)
        try:
            for i, result in enumerate(results):
                obs = {"frame_id": i, "lane_x": 0.25, "steer_cmd": 0.0}
                extra = {k: v(result) if callable(v) else v for k, v in kwargs.items()}
                module.record_drive_tick(log, cmd, obs, **extra)
        finally:
            log.close()
        return path.read_bytes()


def test_flag_off_metrics_keys_match_main() -> None:
    base_ev = load_base("python/debug/lane_vs_hough_eval.py")
    base_log = load_base("python/debug/drive_log.py")
    want = report(base_ev)
    results = [lanes.lanes_from_view(img) for img in frames()]
    want_log = drive_rows(base_log, results)
    for value in (None, "0", "", "false"):
        with mock.patch.dict(os.environ):
            os.environ.pop(ENV, None)
            if value is not None:
                os.environ[ENV] = value
            got = report(ev)
            got_log = drive_rows(drive_log, results)
            assert list(json.loads(got)) == list(json.loads(want))
            assert got == want, value
            assert got_log == want_log, value
            state = {"lane_conf": 0.8}
            out = lanes.add_lane_fit_metrics(state, results[0])
            assert list(out) == ["lane_conf"]
            assert json.dumps(out) == json.dumps({"lane_conf": 0.8})
    with mock.patch.dict(os.environ, {ENV: "1"}):
        assert report(ev, include_lane_fit=False) == want
        assert drive_rows(drive_log, results, lane_fit=None) == want_log


def test_flag_on_metrics_report_each_frame() -> None:
    results = [lanes.lanes_from_view(img) for img in frames()]
    expected = ["adaptive", "fallback", "none", "none"]
    with mock.patch.dict(os.environ, {ENV: "1"}):
        enabled = json.loads(report(ev))
        rows = [json.loads(line) for line in drive_rows(
            drive_log, results, lane_fit=lanes.lane_fit_path
        ).splitlines()]
        assert [r["lane_fit"] for r in rows] == expected, rows
        for result, want in zip(results, expected):
            state = lanes.add_lane_fit_metrics({}, sanitize_result(result))
            assert state == {"lane_fit": want}, (state, want)
    assert enabled["methods"]["hough"]["lane_fit"] == expected, enabled["methods"]["hough"]
    del enabled["methods"]["hough"]["lane_fit"]
    with mock.patch.dict(os.environ):
        os.environ.pop(ENV, None)
        assert enabled == json.loads(report(ev))
        assert json.loads(report(ev, include_lane_fit=True))["methods"]["hough"]["lane_fit"] == expected

    # Combining forward and side-camera lines into a new result keeps the source.
    from python.perception import stitch360
    from python.sensors import cameras
    side = [[{"x": 2.0, "y": 3.0}, {"x": 2.0, "y": 4.0}]]
    image = np.ones((8, 8, 3), np.uint8)
    with mock.patch.object(lanes, "_full_stitch", return_value=True), \
         mock.patch.object(stitch360, "forward_lane_view", return_value=image), \
         mock.patch.object(stitch360, "windshield_x_spans", return_value=((0, 8),)), \
         mock.patch.object(cameras, "frame_is_unrendered", return_value=False), \
         mock.patch.object(lanes, "estimate_lanes", return_value=results[1]), \
         mock.patch.object(lanes, "camera_pose", return_value=object()), \
         mock.patch.object(lanes, "_stitch_sector", return_value=image), \
         mock.patch.object(lanes, "posed_lanes_from_image", return_value=side):
        merged = lanes.lanes_from_view(None, image)
    assert len(merged.lanes_bev) > len(results[1].lanes_bev)
    assert lanes.lane_fit_path(merged) == "fallback"


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_flag_off_metrics_keys_match_main()
    test_flag_on_metrics_report_each_frame()
    print("test_lane_fit_metrics: OK")
