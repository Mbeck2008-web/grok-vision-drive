"""Longitudinal: target_v + AEB flags from TTC (state only for M2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class SpeedPlan:
    target_v: float | None  # None when the ego speed is unknown
    ttc_lead: float | None
    aeb: str | None


def _bad_number(x: Any) -> bool:
    """True for a numeric NaN / +-inf, or an int too large for a float.

    Non-numeric values are not judged here: they raise where main raised.
    """
    if isinstance(x, float):
        return not math.isfinite(x)
    if isinstance(x, int):  # bool is an int and always finite
        try:
            return not math.isfinite(float(x))
        except OverflowError:
            return True
    return False


def _negative_number(x: Any) -> bool:
    """True for a numeric value below zero (a bigint included), without converting it."""
    if isinstance(x, (int, float)):
        return bool(x < 0.0) and x == x
    return False


def plan_speed(
    *,
    ego_speed_mps: float | None,
    curvature: float,
    ttc_lead: float | None,
    aeb: str,
    v_cap: float = 18.0,
) -> SpeedPlan:
    if ego_speed_mps is None:
        # The warn/TTC caps scale with the ego speed: unknown speed, no target at all.
        return SpeedPlan(target_v=None, ttc_lead=None, aeb=None)
    # A NaN / +-inf ego speed is not a usable speed either: no cruise target.
    ego_bad = _bad_number(ego_speed_mps)
    # A NaN / inf curvature is not a straight road: use the tightest curve limit.
    curv_bad = _bad_number(curvature)
    # A NaN / +-inf / negative cap cannot bound a speed: stop.
    cap_bad = _bad_number(v_cap) or _negative_number(v_cap)
    # curvature speed limit
    v_curve = v_cap
    if curv_bad:
        v_curve = min(v_cap, 4.0)
    elif abs(curvature) > 1e-4:
        v_curve = min(v_cap, max(4.0, math_safe_sqrt(1.5 / abs(curvature))))
    target = min(v_cap, v_curve)
    if ego_bad or cap_bad or aeb == "brake":
        target = 0.0
    elif aeb == "warn" and ttc_lead is not None:
        target = min(target, max(2.0, ego_speed_mps * 0.6))
    elif ttc_lead is not None and (ttc_lead < 4.0 or ttc_lead != ttc_lead):
        # A NaN TTC is not a far lead.
        target = min(target, max(3.0, ego_speed_mps * 0.85))
    return SpeedPlan(target_v=float(target), ttc_lead=ttc_lead, aeb=aeb)


def math_safe_sqrt(x: float) -> float:
    import math

    return math.sqrt(max(0.0, x))
