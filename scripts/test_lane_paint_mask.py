#!/usr/bin/env python3
"""Lane paint is a thin bright stripe relative to the road around it.

The old fixed HSV cut (V >= 185, S <= 18) marked most of a sunlit or wet road
as paint, and Canny then followed the trapezoid ROI border.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception import lanes  # noqa: E402

H, W = 480, 640
LEFT = ((170, H - 10), (295, 230))
RIGHT = ((470, H - 10), (345, 230))


def _road(kind: str, stripes: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    if kind == "sunlit":
        base = np.full((H, W), 208.0)
    elif kind == "rain":
        base = np.linspace(225.0, 240.0, H)[:, None] * np.ones((1, W))
    elif kind == "shadow":
        base = np.full((H, W), 90.0)
    else:
        raise ValueError(kind)
    img = np.repeat(base[:, :, None], 3, axis=2)
    gt = np.zeros((H, W), np.uint8)
    if stripes:
        cv2.line(gt, LEFT[0], LEFT[1], 255, 8)
        right = np.zeros((H, W), np.uint8)
        cv2.line(right, RIGHT[0], RIGHT[1], 255, 8)
        lift = 12.0 if kind == "rain" else 34.0
        if kind == "rain":
            img[:] -= 8.0
        img[gt > 0] = (140, 190, 205) if kind == "sunlit" else (30, 150, 190)
        if kind == "rain":
            # Wet yellow paint washed out to a pale stripe.
            img[gt > 0] = (205, 222, 240)
        img[right > 0] = np.minimum(img[right > 0] + lift, 250)
        gt |= right
    img += rng.normal(0.0, 2.0, (H, W, 1))
    return np.clip(img, 0, 255).astype(np.uint8), gt


def _capture(img: np.ndarray, paint: np.ndarray | None = None):
    seen: dict = {}
    orig = cv2.HoughLinesP

    def spy(edges, *args, **kwargs):
        seen["edges"] = edges.copy()
        return orig(edges, *args, **kwargs)

    with mock.patch.object(cv2, "HoughLinesP", side_effect=spy):
        if paint is None:
            res = lanes.estimate_lanes(img)
        else:
            with mock.patch.object(lanes, "lane_paint_mask", return_value=paint):
                res = lanes.estimate_lanes(img)
    return res, seen.get("edges")


def test_bright_bare_road_does_not_saturate_mask() -> None:
    roi = lanes.lane_roi_mask(H, W) > 0
    for kind in ("sunlit", "rain"):
        img, _ = _road(kind)
        mask = lanes.lane_paint_mask(img)
        frac = float(np.mean(mask[roi] > 0))
        assert frac < 0.05, (kind, frac)
        res = lanes.estimate_lanes(img)
        assert res.lanes_bev == [] and res.conf == 0.0, (kind, res)


MAIN_STRIPES = ROOT / "tests" / "fixtures" / "lane_unrouted" / "main_20ba050_synthetic_stripes.json"


def _assert_close(got, want, where: str, tol: float = 1e-9) -> None:
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), (where, got, want)
        for key in want:
            _assert_close(got[key], want[key], f"{where}.{key}", tol)
    elif isinstance(want, list):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), (where, got, want)
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_close(g, w, f"{where}[{i}]", tol)
    elif isinstance(want, bool) or not isinstance(want, (int, float)):
        assert got == want, (where, got, want)
    else:
        assert got is not None and abs(float(got) - float(want)) <= tol, (where, got, want)


def test_stripes_survive_sun_rain_and_shadow() -> None:
    from python.planning.path_predictor import predict_path

    frozen = json.loads(MAIN_STRIPES.read_text(encoding="utf-8"))
    assert frozen["main"] == "20ba0505c7619a6efa468d71e9fb94fa842ed4d8"
    for kind in ("sunlit", "rain", "shadow"):
        img, gt = _road(kind, stripes=True)
        mask = lanes.lane_paint_mask(img)
        assert mask.dtype == np.uint8 and mask.shape == (H, W)
        assert set(np.unique(mask)).issubset({0, 255})
        recall = float(np.mean(mask[gt > 0] > 0))
        assert recall > 0.7, (kind, recall)
        far = cv2.dilate(gt, np.ones((9, 9), np.uint8)) == 0
        fp = float(np.mean(mask[far] > 0))
        assert fp < 0.05, (kind, fp)
        res = lanes.estimate_lanes(img)
        # These synthetic stripes are detected by the adaptive mask, but the
        # planner cannot build a route from them. Unrouted adaptive lines with
        # conf > 0 drive a centered path at engage. The safe result is main's
        # legacy fit. The mask assertions above still require the stripes.
        # Expected output frozen from main 20ba0505, independent of this code.
        want = frozen["cases"][kind]
        plan = predict_path(
            lanes_bev=res.lanes_bev,
            lane_conf=res.conf,
            curvature=res.curvature,
            tracks=[],
            ego_speed_mps=8.0,
        )
        got = {
            "conf": float(res.conf),
            "n_lanes": len(res.lanes_bev),
            "lanes_bev": res.lanes_bev,
            "curvature": float(res.curvature),
            "route": bool(plan.drivable and plan.path_ego),
            "path_ego": plan.path_ego or [],
        }
        _assert_close(got, want, kind)
        # Sunlit and rain have no legacy lines; shadow has one legacy line.
        want_tag = "fallback" if kind == "shadow" else "none"
        assert lanes.lane_fit_path(res) == want_tag, (kind, lanes.lane_fit_path(res), want_tag)


def test_broad_shadow_edge_is_not_paint() -> None:
    img, _ = _road("shadow")
    img[:, 320:] = 220
    mask = lanes.lane_paint_mask(img)
    roi = lanes.lane_roi_mask(H, W) > 0
    assert float(np.mean(mask[roi] > 0)) < 0.05
    res = lanes.estimate_lanes(img)
    assert res.lanes_bev == [], res


def test_roi_border_never_produces_lines() -> None:
    img, _ = _road("sunlit")
    # A fully saturated mask can only create edges where the ROI cuts it.
    paint = np.full((H, W), 255, np.uint8)
    for top in (0.30, 0.40, 0.55):
        seen: dict = {}

        def spy(edges, *args, **kwargs):
            seen["edges"] = edges.copy()
            return None

        with mock.patch.object(lanes, "lane_paint_mask", return_value=paint):
            with mock.patch.object(cv2, "HoughLinesP", side_effect=spy):
                lanes.estimate_lanes(img, roi_top=top)
        roi = lanes.lane_roi_mask(H, W, top)
        inner = cv2.erode(roi, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        band = (roi > 0) & (inner == 0)
        assert int(np.count_nonzero(seen["edges"][band])) == 0, top

    # Paint that exactly fills the trapezoid: its own edges are the ROI border.
    roi = lanes.lane_roi_mask(H, W)
    res, edges = _capture(img, roi.copy())
    assert int(np.count_nonzero(edges)) == 0
    assert res.lanes_bev == [] and res.conf == 0.0, res


def test_stripe_crossing_roi_is_kept() -> None:
    img = np.full((H, W, 3), 100, np.uint8)
    cv2.line(img, (60, H - 1), (300, 180), (240, 240, 240), 8)
    cv2.line(img, (590, H - 1), (340, 180), (240, 240, 240), 8)
    res = lanes.estimate_lanes(img)
    assert len(res.lanes_bev) >= 2, res


def test_real_recorded_frames_when_available() -> None:
    paths = [
        Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/raw/main/000/000030.png"),
        Path("/workspace/rv-preview/drift_eval/clip_005_rain_italy/clip005/raw/main/000/000080.png"),
    ]
    roi = lanes.lane_roi_mask(H, W) > 0
    for p in paths:
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        assert img is not None
        frac = float(np.mean(lanes.lane_paint_mask(img)[roi] > 0))
        assert frac < 0.30, (str(p), frac)



def _stripe(h: int, w: int, yellow: bool = True) -> np.ndarray:
    img = np.full((h, w, 3), 60, np.uint8)
    if yellow:
        img[:, w // 2] = (20, 180, 220)
    else:
        x0 = max(0, w // 2 - 1)
        img[:, x0:min(w, x0 + 2)] = (250, 250, 250)
    return img


def _paint_count(h: int, w: int) -> int:
    yellow = int(np.count_nonzero(lanes.lane_paint_mask(_stripe(h, w, True))))
    white = int(np.count_nonzero(lanes.lane_paint_mask(_stripe(h, w, False))))
    return max(yellow, white)


def test_small_image_guard_boundaries() -> None:
    """Images with a side below 3 px return an empty mask. Sides of 3 and 4 px are processed.

    A yellow stripe on width 3 is paint once the guard lets the frame through,
    so a guard that rejects height or width 3, or that zeros every mask, fails.
    A side of 1 or 2 must stay empty even when the other side is large.
    """
    for h in (1, 2, 3, 4):
        for w in (1, 2, 3, 4):
            img = _stripe(h, w)
            mask = lanes.lane_paint_mask(img)
            assert mask.shape == (h, w) and mask.dtype == np.uint8, (h, w, mask.shape, mask.dtype)
            if h < 3 or w < 3:
                assert int(np.count_nonzero(mask)) == 0, (h, w, int(np.count_nonzero(mask)))
    for h, w in ((2, 16), (16, 2), (1, 16), (16, 1)):
        mask = lanes.lane_paint_mask(_stripe(h, w))
        assert mask.shape == (h, w)
        assert int(np.count_nonzero(mask)) == 0, (h, w, int(np.count_nonzero(mask)))
    for h, w in ((3, 3), (3, 4), (4, 3), (4, 4), (3, 8), (8, 3)):
        assert _paint_count(h, w) > 0, (h, w, _paint_count(h, w))
    # Width 1 and 2 can produce paint if the width guard is relaxed.
    # These frames are empty only because a side is below 3 px.
    narrow = [
        np.array([[[157, 88, 128]], [[85, 187, 145]], [[185, 193, 142]]], np.uint8),
        np.array([[[19, 96, 237], [229, 54, 218]], [[6, 171, 237], [9, 240, 226]], [[177, 112, 18], [50, 227, 39]]], np.uint8),
    ]
    for img in narrow:
        mask = lanes.lane_paint_mask(img)
        assert mask.shape == img.shape[:2]
        assert int(np.count_nonzero(mask)) == 0, (img.shape, int(np.count_nonzero(mask)))
    flt = np.full((8, 8, 3), 0.3, np.float32)
    out = lanes.lane_paint_mask(flt)
    assert out.dtype == np.uint8 and int(np.count_nonzero(out)) == 0
    print("small image guard boundaries: OK")

def main() -> None:
    for fn in (
        test_bright_bare_road_does_not_saturate_mask,
        test_stripes_survive_sun_rain_and_shadow,
        test_broad_shadow_edge_is_not_paint,
        test_roi_border_never_produces_lines,
        test_stripe_crossing_roi_is_kept,
        test_real_recorded_frames_when_available,
        test_small_image_guard_boundaries,
    ):
        fn()
    print("test_lane_paint_mask: OK")


if __name__ == "__main__":
    main()
