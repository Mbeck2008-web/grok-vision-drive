"""Longitudinal: target_v + AEB flags from TTC (state only for M2)."""

from __future__ import annotations

import decimal
import math
import numbers
from dataclasses import dataclass
from typing import Any

_AEB_SEVERITY = {"off": 0, "warn": 1, "brake": 2}


@dataclass
class SpeedPlan:
    target_v: float | None  # None when the ego speed is unknown
    ttc_lead: float | None
    aeb: str | None


def _below(x: Any, limit: float) -> bool:
    """x < limit; a decimal NaN (which raises decimal.InvalidOperation) is not below anything."""
    try:
        return bool(x < limit)
    except decimal.InvalidOperation:
        return False


def _is_nan(x: Any) -> bool:
    """x != x, also for a signaling decimal NaN, which raises decimal.InvalidOperation (a quiet one is simply != itself)."""
    try:
        return bool(x != x)
    except decimal.InvalidOperation:
        return True


def _is_numeric(x: Any) -> bool:
    """numbers.Real scalars, plus decimal.Decimal (numeric, comparable, but not a Real)."""
    return isinstance(x, numbers.Real) or isinstance(x, decimal.Decimal)


def _bad_number(x: Any) -> bool:
    """True for a numeric NaN / +-inf, or an int too large for a float.

    Numeric means any numbers.Real scalar: int, float, bool, Fraction and the
    numpy scalars (np.float16 / np.float32 / np.int64 ...), which are Real but
    not all int / float, and decimal.Decimal. Non-numeric values are not judged here: they raise
    where main raised.
    """
    if not _is_numeric(x):
        return False
    try:
        return not math.isfinite(float(x))
    except (OverflowError, ValueError):
        # An int too large for a float, or a decimal signaling NaN, is not a usable number.
        return True


def _negative_number(x: Any) -> bool:
    """True for a numeric value below zero (a bigint or numpy scalar included), without converting it."""
    if _is_numeric(x):
        # NaN is never below zero, so no separate NaN check is needed.
        return bool(x < 0.0)
    return False


def _valid_ttc(x: Any) -> bool:
    if isinstance(x, bool) or not _is_numeric(x):
        return False
    try:
        return math.isfinite(float(x)) and bool(x >= 0)
    except OverflowError:
        return False


def _merge_conservative_ttc(base_ttc: float | None, sf_ttc: float | None) -> float | None:
    # Ignore invalid scene-flow values; never replace an invalid existing base.
    if not isinstance(sf_ttc, numbers.Real) or not _valid_ttc(sf_ttc):
        return base_ttc
    if base_ttc is None:
        return sf_ttc
    if _valid_ttc(base_ttc) and sf_ttc < base_ttc:
        return sf_ttc
    return base_ttc


def plan_speed(
    *,
    ego_speed_mps: float | None,
    curvature: float,
    ttc_lead: float | None,
    aeb: str,
    v_cap: float = 18.0,
    sf_ttc_lead: float | None = None,
    sf_aeb: str | None = None,
    use_sceneflow_ttc: bool = False,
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
    if cap_bad:
        # A bad cap is never compared: a decimal NaN cap raises decimal.InvalidOperation in min().
        base_target = 0.0
    else:
        # curvature speed limit
        v_curve = v_cap
        if curv_bad:
            v_curve = min(v_cap, 4.0)
        elif abs(curvature) > 1e-4:
            v_curve = min(v_cap, max(4.0, math_safe_sqrt(1.5 / abs(curvature))))
        base_target = min(v_cap, v_curve)

    def _apply_ttc_aeb(cur_target: float, cur_ttc: float | None, cur_aeb: str) -> float:
        if ego_bad or cap_bad or cur_aeb == "brake":
            return 0.0
        if cur_aeb == "warn" and cur_ttc is not None:
            return min(cur_target, max(2.0, ego_speed_mps * 0.6))
        if cur_ttc is not None and (_below(cur_ttc, 4.0) or _is_nan(cur_ttc)):
            # A NaN TTC is not a far lead.
            return min(cur_target, max(3.0, ego_speed_mps * 0.85))
        return cur_target

    target = _apply_ttc_aeb(base_target, ttc_lead, aeb)
    eff_ttc = ttc_lead
    eff_aeb = aeb

    if use_sceneflow_ttc:
        # Strictly conservative opt-in fusion: can only lower target_v / TTC or escalate AEB.
        if isinstance(sf_aeb, str) and sf_aeb in _AEB_SEVERITY and _AEB_SEVERITY[sf_aeb] > _AEB_SEVERITY.get(eff_aeb, 0):
            eff_aeb = sf_aeb
        eff_ttc = _merge_conservative_ttc(eff_ttc, sf_ttc_lead)
        sf_target = _apply_ttc_aeb(base_target, eff_ttc, eff_aeb)
        target = min(target, sf_target)

    return SpeedPlan(target_v=float(target), ttc_lead=eff_ttc, aeb=eff_aeb)


def math_safe_sqrt(x: float) -> float:
    import math

    return math.sqrt(max(0.0, x))
