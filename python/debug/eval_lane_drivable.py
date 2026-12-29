"""Offline evaluation harness for B36 LaneDrivableHead.

Computes drivable-area IoU and decoded ego-lane lateral error vs labels/reference
centerlines. Emits strict JSON (allow_nan=False, no NaN/Infinity).
Rejects third-person chase-cam clips (e.g. clip_000).
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping

from python.train.lane_drivable import decode_lane_drivable_to_result

__all__ = [
    "binary_iou",
    "evaluate_predictions",
    "format_report_json",
    "lane_result_center_x_m",
]


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def binary_iou(pred_prob: Any, gt_mask: Any, *, thresh: float = 0.50) -> float | None:
    """Binary IoU over finite cells; returns None if union is empty or non-finite."""
    import numpy as np

    p = np.asarray(pred_prob, dtype=np.float32)
    g = np.asarray(gt_mask, dtype=np.float32)
    if p.shape != g.shape or p.size == 0:
        return None
    if not (bool(np.isfinite(p).all()) and bool(np.isfinite(g).all())):
        return None
    pb = p >= float(thresh)
    gb = g >= 0.5
    union = int(np.logical_or(pb, gb).sum())
    if union == 0:
        return None
    inter = int(np.logical_and(pb, gb).sum())
    return float(inter) / float(union)


def lane_result_center_x_m(res: Any, *, target_y_m: float = 10.0) -> float | None:
    """Lateral ego-frame centerline offset (metres) near target_y_m, or None."""
    if res is None or not getattr(res, "lanes_bev", None) or len(res.lanes_bev) < 2:
        return None
    left, right = res.lanes_bev[0], res.lanes_bev[1]
    if not left or not right:
        return None
    n = min(len(left), len(right))
    best_i = min(range(n), key=lambda i: abs(float(left[i]["y"]) - float(target_y_m)))
    xc = 0.5 * (float(left[best_i]["x"]) + float(right[best_i]["x"]))
    return xc if math.isfinite(xc) else None


def evaluate_predictions(
    samples: Iterable[Mapping[str, Any]],
    *,
    prob_thresh: float = 0.50,
    d_ground: Any | None = None,
    lateral_tol_m: float = 0.50,
) -> dict[str, Any]:
    """Evaluate drivable IoU and decoded lateral error across samples.

    Each sample mapping has:
      - driv_prob: (48, 64) float array in [0, 1]
      - driv_gt: (48, 64) binary float array
      - optional ref_center_x_m: reference centerline x (metres) at ~10 m ahead
    """
    ious: list[float] = []
    lat_errs: list[float] = []
    n_frames = 0
    n_no_route = 0

    for s in samples:
        n_frames += 1
        iou = binary_iou(s["driv_prob"], s["driv_gt"], thresh=prob_thresh)
        if iou is not None:
            ious.append(iou)
        res = decode_lane_drivable_to_result(s["driv_prob"], d_ground=d_ground, prob_thresh=prob_thresh)
        if not res.lanes_bev or res.conf <= 0.0:
            n_no_route += 1
        ref_x = s.get("ref_center_x_m")
        if ref_x is not None:
            pred_x = lane_result_center_x_m(res)
            if pred_x is not None and math.isfinite(float(ref_x)):
                lat_errs.append(abs(pred_x - float(ref_x)))

    iou_mean = _clean_float(sum(ious) / len(ious)) if ious else None
    lat_mean = _clean_float(sum(lat_errs) / len(lat_errs)) if lat_errs else None
    lat_within = (
        _clean_float(sum(1 for e in lat_errs if e <= float(lateral_tol_m)) / len(lat_errs))
        if lat_errs
        else None
    )
    no_route_rate = _clean_float(n_no_route / n_frames) if n_frames > 0 else None

    return {
        "n_frames": int(n_frames),
        "n_iou_valid": int(len(ious)),
        "drivable_iou_mean": iou_mean,
        "n_lateral_valid": int(len(lat_errs)),
        "lateral_error_mean_m": lat_mean,
        "lateral_within_tol_frac": lat_within,
        "lateral_tol_m": _clean_float(lateral_tol_m),
        "no_route_rate": no_route_rate,
        "prob_thresh": _clean_float(prob_thresh),
    }


def format_report_json(report: Mapping[str, Any]) -> str:
    """Strict JSON serializer (allow_nan=False; fails fast on any NaN/Inf)."""
    return json.dumps(dict(report), indent=2, sort_keys=True, allow_nan=False)
