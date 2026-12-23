"""Legacy corridor wrapper. The drive route is ``predict_path``.

Wheel angle is not read. A caller that still has ``steer_deg`` does not
bend the path with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from python.planning.path_predictor import predict_path


@dataclass
class CorridorResult:
    path_ego: list[dict[str, float]]
    path_width: float
    path_conf: float
    curvature: float
    from_planner: bool


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except OverflowError:
        # An int too large for a float is not a usable coordinate.
        return False


def _path_finite(path: list[dict[str, float]]) -> bool:
    for pt in path:
        for key in ("x", "y", "z"):
            v = pt.get(key)
            if v is not None and not _finite(v):
                return False
    return True


def build_path_ego(
    *,
    lanes_bev: list[list[dict[str, float]]],
    lane_conf: float,
    curvature: float,
    cipv: dict[str, Any] | None,
    ego_speed_mps: float | None,
    steer_deg: float = 0.0,
    length_m: float = 36.0,
    step: float = 1.0,
    path_width: float = 2.0,
) -> CorridorResult:
    """Lane centerline, continued when a side is missing. ``steer_deg`` is ignored.

    ``path_width`` is the corridor width reported to the caller.
    """
    del steer_deg
    tracks = [cipv] if isinstance(cipv, dict) else []
    try:
        width = float(path_width)
    except OverflowError:
        width = 0.0
    if not math.isfinite(width) or width < 0.0:
        # Not a width: report none rather than NaN / inf / a negative corridor.
        width = 0.0
    try:
        plan = predict_path(
            lanes_bev=lanes_bev,
            lane_conf=lane_conf,
            curvature=curvature,
            tracks=tracks,
            ego_speed_mps=ego_speed_mps,
            length_m=length_m,
            step_m=step,
        )
    except OverflowError:
        # A numeric input too large for a float: no route, not drivable.
        plan = None
    # Non-finite lane points can make the route NaN / inf while it is still
    # marked drivable. Such a route is not one: answer as for no route.
    if (
        plan is None
        or not _path_finite(plan.path_ego)
        or not _finite(plan.path_conf)
        or not _finite(plan.curvature)
    ):
        return CorridorResult(
            path_ego=[],
            path_width=width,
            path_conf=0.35,
            curvature=0.0,
            from_planner=False,
        )
    return CorridorResult(
        path_ego=plan.path_ego,
        path_width=width,
        path_conf=plan.path_conf,
        curvature=plan.curvature,
        from_planner=plan.drivable,
    )
