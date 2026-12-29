#!/usr/bin/env python3
"""Unrouted adaptive lines must not report confidence that main does not.

Breaker's counterexample is one faint line: main returns conf 0, and the
previous head returned conf 0.4 with no route. At engage that positive
confidence drives a centered path. The returned fit must match main.

The 53 recorded frames are the held-out clip_000 frames and clip015 tune
frames where 4d2cdf1c had conf > 0 while main had conf 0.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.perception import lanes  # noqa: E402
from python.planning.path_predictor import predict_path  # noqa: E402
from gvd_test_env import skip_check  # noqa: E402
from test_lane_fallback_identity import encoded, load_base  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "lane_unrouted" / "counterexample_unrouted.png"
CLIPS = {
    "clip_000": Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/raw/main/000"),
    "clip015": Path("/workspace/rv-preview-run/clips/clip015/raw/main/000"),
}
FRAMES = {
    "clip_000": [109, 114, 123, 124, 128, 204, 206],
    "clip015": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 157],
}


def _routed(res) -> bool:
    plan = predict_path(
        lanes_bev=res.lanes_bev,
        lane_conf=res.conf,
        curvature=res.curvature,
        tracks=[],
        ego_speed_mps=8.0,
    )
    return bool(plan.drivable and plan.path_ego)


RECORDED = FIXTURE.parent / "main_20ba050_53_frames.json.gz"


def _engage(img, lanes_mod) -> dict:
    """Engage command for the committed repro through perception and the controller."""
    from dataclasses import asdict
    from unittest import mock

    from python.perception import pipeline
    from python.perception.detect import EmptyDetector
    from python.runtime.shadow import E2EPolicy, shadow_tick

    perc = pipeline.ModularPerception(allow_synthetic=False, detector_id="empty")
    perc.set_detector(EmptyDetector(), ["yolo_weights"])
    with mock.patch.object(pipeline, "lanes_from_view", side_effect=lanes_mod.lanes_from_view):
        perc.arm_lane_seed()
        out = perc.tick(img.copy(), ego_speed_mps=8.0)
    tick = shadow_tick(
        policy="modular", engaged=True, heartbeat_ok=True,
        path_debug_preview=bool(out.path_debug_preview), allow_preview_drive=False,
        path_ego=out.path_ego, planner=out.planner, ego_speed_mps=8.0,
        lane_conf=float(out.lane_conf), path_conf=float(out.path_conf), seq=1,
        e2e_policy=E2EPolicy(),
    )
    a = asdict(tick.applied)
    return {"lane_conf": float(out.lane_conf), "reason": a["reason"],
            "throttle": float(a["throttle"]), "brake": float(a["brake"]),
            "steer": float(a["steer"])}


def test_breaker_unrouted_repro_matches_main() -> None:
    base = load_base("python/perception/lanes.py")
    img = cv2.imread(str(FIXTURE))
    assert img is not None, FIXTURE
    got = lanes.estimate_lanes(img.copy())
    want = base.estimate_lanes(img.copy())
    print(f"repro: head conf={got.conf} lines={len(got.lanes_bev)} main conf={want.conf} lines={len(want.lanes_bev)}")
    assert want.conf == 0.0, want.conf
    assert got.conf == 0.0, got.conf
    assert encoded(got) == encoded(want), (encoded(got), encoded(want))
    assert not _routed(got), "head repro route"
    assert not _routed(want), "main repro route"
    engage = _engage(img, lanes)
    main_engage = _engage(img, base)
    assert engage == main_engage, (engage, main_engage)
    assert engage["brake"] == 1.0 and engage["throttle"] == 0.0, engage
    assert engage["reason"] == "preview_blocked", engage
    print(f"repro engage: head={engage} main={main_engage}")
    print("breaker unrouted repro matches main: OK")


def _recorded() -> dict:
    with gzip.open(RECORDED, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["main"] == "20ba0505c7619a6efa468d71e9fb94fa842ed4d8", data["main"]
    keys = [f"{clip}/{f:06d}" for clip, frames in FRAMES.items() for f in frames]
    assert sorted(data["cases"]) == sorted(keys), "recorded frames differ from FRAMES"
    assert len(keys) == 53, len(keys)
    return data["cases"]


def test_53_recorded_fits_match_main() -> None:
    """Replay the adaptive and legacy fits of all 53 frames on every machine."""
    from unittest import mock
    import numpy as np

    cases = _recorded()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    failed = []
    for key, case in cases.items():
        calls = []

        def fit(bgr, *args, legacy, **kwargs):
            calls.append(legacy)
            value = case["main"] if legacy else case["adaptive"]
            return lanes.LaneResult(conf=value["conf"], lanes_bev=json.loads(json.dumps(value["lanes_bev"])),
                                    curvature=value["curvature"])

        with mock.patch.object(lanes, "_fit_forward_lanes", side_effect=fit):
            got = lanes.estimate_lanes(img.copy())
        want = case["main"]
        want_bytes = encoded(lanes.LaneResult(conf=want["conf"], lanes_bev=want["lanes_bev"], curvature=want["curvature"]))
        adaptive = case["adaptive"]
        # The recorded adaptive fit had confidence but no route: the unsafe case.
        assert adaptive["conf"] > 0.0, (key, adaptive)
        assert not _routed(lanes.LaneResult(conf=adaptive["conf"], lanes_bev=adaptive["lanes_bev"],
                                            curvature=adaptive["curvature"])), key
        if (calls != [False, True] or encoded(got) != want_bytes
                or float(got.conf) != float(want["conf"]) or _routed(got) != case["route"]):
            failed.append((key, calls, encoded(got), want_bytes, _routed(got), case["route"]))
    assert not failed, failed
    print(f"recorded unrouted fits match main 20ba0505 conf/route and bytes: {len(cases)}")


def test_53_unrouted_frames_match_main() -> None:
    base = load_base("python/perception/lanes.py")
    recorded = _recorded()
    n = 0
    skipped = 0
    failed = []
    for clip, frames in FRAMES.items():
        if not CLIPS[clip].is_dir():
            skip_check(f"test_53_unrouted_frames_match_main:{clip}",
                       f"clip not on this machine ({CLIPS[clip]}); {len(frames)} frames not run; committed fixtures still run")
            skipped += len(frames)
            continue
        for f in frames:
            path = CLIPS[clip] / f"{f:06d}.png"
            img = cv2.imread(str(path))
            assert img is not None, path
            got = lanes.estimate_lanes(img.copy())
            want = base.estimate_lanes(img.copy())
            frozen = recorded[f"{clip}/{f:06d}"]
            same = encoded(got) == encoded(want)
            conf_ok = float(got.conf) == float(want.conf)
            route_ok = _routed(got) == _routed(want)
            frozen_ok = json.loads(encoded(want)) == frozen["main"] and _routed(want) == frozen["route"]
            n += 1
            if not (same and conf_ok and route_ok and frozen_ok):
                failed.append((clip, f, got.conf, want.conf, _routed(got), _routed(want)))
    assert n + skipped == 53, (n, skipped)
    assert not failed, failed
    print(f"unrouted frames match main conf/route and bytes: {n} (skipped {skipped})")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_breaker_unrouted_repro_matches_main()
    test_53_recorded_fits_match_main()
    test_53_unrouted_frames_match_main()
    print("test_lane_unrouted_main: OK")
