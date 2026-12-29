"""Opt-in P11 conformal safety shield with P12 hotfix built in.

Pure post-filter over C0 longitudinal/corridor outputs:
  1. Speed monotonicity (min-only): 0 <= target_v <= base_target_v (None stays None).
  2. Margin monotonicity (max-only): margin_m >= base_margin_m.
  3. AEB non-weakening: C0 brake stays brake with target_v == 0.0; warn stays >= warn.
  4. P12 hotfix (Hough 0.0 = UNKNOWN): when Hough returns 0.0 (no lane seen), apply a
     mild calibrated cap (UNKNOWN) instead of max lane uncertainty.
  5. P12 hotfix (no T1/T2 compounding): every tier cap is computed from base_target_v
     and combined with min(), never multiplied sequentially.
  6. Fail-safe on invalid inputs: NaN, inf, None, or negative uncertainty inputs apply
     at least the UNKNOWN cap and never emit NaN.
  7. Isolation: stdlib-only; zero references to heartbeat, AEB, engage, or actuate.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Sequence

LANE_STATUS_KNOWN = "KNOWN"
LANE_STATUS_UNKNOWN = "UNKNOWN"

DEFAULT_UNKNOWN_LANE_SCALE = 0.85
DEFAULT_UNKNOWN_LANE_HW_M = 0.50
DEFAULT_ZERO_LANE_EPS = 1e-6

_AEB_RANK = {None: -1, "off": 0, "warn": 1, "brake": 2}


@dataclass(frozen=True)
class ShieldAction:
    """Result of one conformal shield evaluation."""

    tier: int
    tier_name: str
    target_v: float | None
    margin_m: float
    aeb: str | None
    aeb_prearm: bool
    handover_request: bool
    ttc_safe_lower: float | None
    lane_half_width_m: float
    lane_status: str
    ood_score: float
    cap_binding: bool


def _is_valid_nonneg(val: float | None) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(f) and f >= 0.0


def _sanitize_floor(val: float | None, default: float) -> float:
    return float(val) if _is_valid_nonneg(val) else default


def classify_hough_lane(
    hough_lane_x_m: float | None,
    *,
    zero_eps: float = DEFAULT_ZERO_LANE_EPS,
) -> str:
    """Classify Hough lateral lane output at 10 m lookahead as KNOWN or UNKNOWN.

    Hough returns 0.0 when no lane is detected. None, non-finite, or |x| <= zero_eps
    all map to UNKNOWN. Finite non-zero offsets (left or right, negative or positive)
    map to KNOWN.
    """
    if hough_lane_x_m is None or isinstance(hough_lane_x_m, bool):
        return LANE_STATUS_UNKNOWN
    try:
        x = float(hough_lane_x_m)
    except (TypeError, ValueError, OverflowError):
        return LANE_STATUS_UNKNOWN
    if not math.isfinite(x):
        return LANE_STATUS_UNKNOWN
    eps = float(zero_eps) if _is_valid_nonneg(zero_eps) else DEFAULT_ZERO_LANE_EPS
    if abs(x) <= eps:
        return LANE_STATUS_UNKNOWN
    return LANE_STATUS_KNOWN


def _clean_scores(scores: Sequence[float]) -> list[float]:
    out: list[float] = []
    for s in scores:
        if _is_valid_nonneg(s):
            out.append(float(s))
    return out


def split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split conformal quantile ceil((n+1)(1-alpha))/n.

    Returns +inf when there are too few scores: n < ceil((n+1)(1-alpha)).
    """
    clean = sorted(_clean_scores(scores))
    n = len(clean)
    if n == 0:
        return float("inf")
    a = float(alpha) if (isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and math.isfinite(alpha)) else 0.10
    a = max(0.0, min(1.0, a))
    k = math.ceil((n + 1) * (1.0 - a))
    if k > n:
        return float("inf")
    idx = max(0, k - 1)
    return float(clean[idx])


def weighted_quantile(
    scores: Sequence[float],
    weights: Sequence[float],
    q: float,
) -> float:
    """Finite-sample weighted conformal quantile with conservative test-point mass."""
    pairs: list[tuple[float, float]] = []
    for s, w in zip(scores, weights):
        if _is_valid_nonneg(s):
            wf = float(w) if _is_valid_nonneg(w) else 1e-6
            pairs.append((float(s), max(wf, 1e-6)))
    if not pairs:
        return float("inf")
    pairs.sort(key=lambda item: item[0])
    s_sorted = [p[0] for p in pairs]
    w_sorted = [p[1] for p in pairs]
    w_for_med = sorted(w_sorted)
    mid = len(w_for_med) // 2
    if len(w_for_med) % 2 == 1:
        w_test = w_for_med[mid]
    else:
        w_test = 0.5 * (w_for_med[mid - 1] + w_for_med[mid])
    total_w = sum(w_sorted) + w_test
    cdf: list[float] = []
    acc = 0.0
    for w in w_sorted:
        acc += w
        cdf.append(acc / total_w)
    qf = float(q) if (isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q)) else 0.90
    qf = max(0.0, min(1.0, qf))
    idx = bisect.bisect_left(cdf, qf)
    if idx >= len(s_sorted):
        return float("inf")
    return float(s_sorted[idx])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class OnlineConformalCalibrator:
    """Split Conformal (sc), Weighted Conformal (wcp), ACI-PID (aci_pid),
    and Hybrid WCP+ACI (hybrid_wcp_aci) calibrator."""

    def __init__(
        self,
        cal_scores: Sequence[float],
        cal_ood: Sequence[float],
        *,
        alpha: float = 0.10,
        mode: str = "hybrid_wcp_aci",
        gamma: float = 0.05,
        ki: float = 0.015,
        wcp_beta: float = 0.85,
        q_min: float = 0.25,
        q_max: float = 12.0,
    ) -> None:
        if mode not in ("sc", "wcp", "aci_pid", "hybrid_wcp_aci"):
            raise ValueError(f"Unknown calibrator mode: {mode}")
        scores_clean: list[float] = []
        ood_clean: list[float] = []
        for s, o in zip(cal_scores, cal_ood):
            if _is_valid_nonneg(s):
                scores_clean.append(float(s))
                ood_clean.append(float(o) if _is_valid_nonneg(o) else 0.0)
        self.cal_scores = scores_clean
        self.cal_ood = ood_clean
        self._ood_sorted = sorted(ood_clean)
        self._ood_med = _percentile(self._ood_sorted, 50.0)
        self._ood_p95 = _percentile(self._ood_sorted, 95.0)

        self.alpha = max(0.005, min(0.50, float(alpha))) if _is_valid_nonneg(alpha) else 0.10
        self.mode = mode
        self.gamma = float(gamma) if _is_valid_nonneg(gamma) else 0.05
        self.ki = float(ki) if _is_valid_nonneg(ki) else 0.015
        self.wcp_beta = float(wcp_beta) if _is_valid_nonneg(wcp_beta) else 0.85
        self.q_min = float(q_min) if _is_valid_nonneg(q_min) else 0.25
        self.q_max = max(self.q_min, float(q_max) if _is_valid_nonneg(q_max) else 12.0)

        self.alpha_t = self.alpha
        self.err_integral = 0.0
        q_raw = split_conformal_quantile(self.cal_scores, self.alpha)
        self.q_sc = float("inf") if q_raw == float("inf") else max(self.q_min, min(self.q_max, q_raw))
        self.q_t = self.q_sc

    def _wcp_quantile(self, ood_t: float | None, alpha_eff: float) -> float:
        if not self.cal_scores:
            return float("inf")
        ood_f = float(ood_t) if _is_valid_nonneg(ood_t) else 3.0
        shift = max(0.0, ood_f - self._ood_med)
        shift_c = min(shift, 4.0)
        logits = [
            max(-20.0, min(20.0, self.wcp_beta * shift_c * min(o, 5.0)))
            for o in self.cal_ood
        ]
        max_l = max(logits)
        weights = [math.exp(l - max_l) for l in logits]
        q = weighted_quantile(self.cal_scores, weights, 1.0 - alpha_eff)
        if q == float("inf"):
            return float("inf")
        excess = max(0.0, ood_f - self._ood_p95)
        q = q * (1.0 + 0.25 * min(excess, 4.0))
        return max(self.q_min, min(self.q_max, q))

    def predict_quantile(self, ood_t: float | None) -> float:
        if not _is_valid_nonneg(ood_t):
            # Fail safe on invalid OOD input: use conservative high-OOD quantile.
            ood_eval: float | None = 3.0
        else:
            ood_eval = float(ood_t)  # type: ignore[arg-type]

        if self.mode == "sc":
            q = self.q_sc
        elif self.mode == "wcp":
            q = self._wcp_quantile(ood_eval, self.alpha)
        elif self.mode == "aci_pid":
            a_eff = max(0.005, min(0.50, self.alpha_t))
            q_base = split_conformal_quantile(self.cal_scores, a_eff)
            q = q_base * (1.0 + max(0.0, self.err_integral))
        else:
            a_eff = max(0.005, min(0.50, self.alpha_t))
            q_wcp = self._wcp_quantile(ood_eval, a_eff)
            q = q_wcp * (1.0 + max(0.0, self.err_integral))
        # Preserve +inf so apply_conformal_shield treats it as UNKNOWN.
        self.q_t = float("inf") if q == float("inf") else max(self.q_min, min(self.q_max, q))
        return self.q_t

    def update(self, missed: bool) -> None:
        if self.mode in ("sc", "wcp"):
            return
        err = 1.0 if missed else 0.0
        self.alpha_t = max(0.005, min(0.50, self.alpha_t + self.gamma * (self.alpha - err)))
        self.err_integral = max(-0.3, min(2.5, self.err_integral + self.ki * (err - self.alpha)))


def apply_conformal_shield(
    *,
    base_target_v: float | None,
    base_margin_m: float,
    base_aeb: str | None,
    ego_speed_mps: float | None,
    ttc_pred: float | None,
    sigma_ttc: float | None,
    q_ttc: float | None,
    sigma_lane: float | None,
    q_lane: float | None,
    ood_score: float | None,
    sustained_ood_ticks: int = 0,
    hough_lane_x_m: float | None = None,
    unknown_lane_scale: float = DEFAULT_UNKNOWN_LANE_SCALE,
    v_floor_unknown: float = 4.0,
    v_floor_tier1: float = 4.0,
    v_floor_tier2: float = 3.0,
    v_floor_tier3: float = 2.0,
    zero_lane_eps: float = DEFAULT_ZERO_LANE_EPS,
) -> ShieldAction:
    """Apply strictly monotone, min()-only 4-tier conformal safety shield.

    P12 hotfix guarantees:
      - Hough 0.0 (or None / non-finite hough_lane_x_m) -> lane_status == UNKNOWN
        with a mild cap (unknown_lane_scale), never max lane uncertainty.
      - T1, T2, T3, T4, and UNKNOWN caps are each computed from base_target_v and
        combined with min(), so T1 and T2 never compound multiplicatively.
      - Any NaN, inf, None, or negative uncertainty input fails safe (cap at least
        as strict as UNKNOWN, never NaN output).
    """
    m0 = float(base_margin_m) if _is_valid_nonneg(base_margin_m) else 0.4
    u_scale = (
        max(0.10, min(1.0, float(unknown_lane_scale)))
        if _is_valid_nonneg(unknown_lane_scale)
        else DEFAULT_UNKNOWN_LANE_SCALE
    )
    f_unk = _sanitize_floor(v_floor_unknown, 4.0)
    f_t1 = _sanitize_floor(v_floor_tier1, 4.0)
    f_t2 = _sanitize_floor(v_floor_tier2, 3.0)
    f_t3 = _sanitize_floor(v_floor_tier3, 2.0)

    lane_status = classify_hough_lane(hough_lane_x_m, zero_eps=zero_lane_eps)

    # Validate uncertainty inputs; any invalid value fails safe (at least UNKNOWN cap).
    fail_safe = False

    if _is_valid_nonneg(sigma_lane) and _is_valid_nonneg(q_lane):
        s_lane = float(sigma_lane)  # type: ignore[arg-type]
        ql = float(q_lane)  # type: ignore[arg-type]
    else:
        fail_safe = True
        lane_status = LANE_STATUS_UNKNOWN
        s_lane = 0.0
        ql = 0.0

    if _is_valid_nonneg(ood_score):
        ood = float(ood_score)  # type: ignore[arg-type]
    else:
        fail_safe = True
        ood = 0.0

    if _is_valid_nonneg(sigma_ttc) and _is_valid_nonneg(q_ttc):
        s_ttc = float(sigma_ttc)  # type: ignore[arg-type]
        qt = float(q_ttc)  # type: ignore[arg-type]
    else:
        fail_safe = True
        s_ttc = 0.0
        qt = 0.0

    ttc_safe: float | None = None
    if ttc_pred is not None:
        if _is_valid_nonneg(ttc_pred):
            ttc_safe = max(0.0, float(ttc_pred) - qt * s_ttc)
        else:
            fail_safe = True

    ego_v: float | None = float(ego_speed_mps) if _is_valid_nonneg(ego_speed_mps) else None
    sust_ticks = int(sustained_ood_ticks) if isinstance(sustained_ood_ticks, int) and not isinstance(sustained_ood_ticks, bool) and sustained_ood_ticks > 0 else 0

    # Lane half-width: only computed from conformal product when lane is KNOWN.
    if lane_status == LANE_STATUS_KNOWN:
        lane_hw = min(2.0, ql * s_lane)
    else:
        lane_hw = DEFAULT_UNKNOWN_LANE_HW_M

    # Sanitize base_target_v: None stays None; invalid/negative fails safe to 0.0.
    v_base: float | None
    if base_target_v is None:
        v_base = None
    elif _is_valid_nonneg(base_target_v):
        v_base = float(base_target_v)
    else:
        v_base = 0.0

    caps: list[float] = []
    if v_base is not None:
        caps.append(v_base)

    margin_out = m0
    aeb_out = base_aeb if base_aeb in _AEB_RANK else None
    aeb_prearm = False
    handover = False
    tier = 0
    tier_name = "T0_Nominal"

    # Mild cap for UNKNOWN lane (Hough 0.0 / no lane seen) or fail-safe invalid input.
    if lane_status == LANE_STATUS_UNKNOWN or fail_safe:
        tier = 1
        tier_name = "T1_UnknownLane"
        if v_base is not None:
            caps.append(max(f_unk, v_base * u_scale))

    # Tier 1: Slow Down (OOD >= 1.6 or KNOWN lane_hw >= 0.65).
    lane_t1 = lane_status == LANE_STATUS_KNOWN and lane_hw >= 0.65
    if ood >= 1.6 or lane_t1:
        tier = 1
        tier_name = "T1_SlowDown"
        if v_base is not None:
            lane_term = max(0.0, lane_hw - 0.5) if lane_status == LANE_STATUS_KNOWN else 0.0
            scale_t1 = max(0.55, min(0.88, 1.0 - 0.14 * max(0.0, ood - 1.2) - 0.10 * lane_term))
            caps.append(max(f_t1, v_base * scale_t1))

    # Tier 2: Widen Margins + Deeper Slowdown (OOD >= 2.2 or KNOWN lane_hw >= 1.05).
    # Computed from v_base (never from T1-reduced speed) so T1 and T2 never compound.
    lane_t2 = lane_status == LANE_STATUS_KNOWN and lane_hw >= 1.05
    if ood >= 2.2 or lane_t2:
        tier = 2
        tier_name = "T2_WidenMargins"
        margin_out = max(margin_out, m0 + min(1.2, 0.5 * lane_hw))
        if v_base is not None:
            caps.append(max(f_t2, v_base * 0.72))

    # Tier 3: Handover Request (sustained OOD >= 2.8 for >= 3 ticks, or OOD >= 3.8).
    if (ood >= 2.8 and sust_ticks >= 3) or ood >= 3.8:
        tier = 3
        tier_name = "T3_Handover"
        handover = True
        margin_out = max(margin_out, m0 + min(1.2, 0.6 * lane_hw))
        if v_base is not None:
            caps.append(max(f_t3, v_base * 0.55))

    # Tier 4: AEB Pre-Arm (conformal lower bound TTC < 2.5 s).
    if ttc_safe is not None and ttc_safe < 2.5:
        tier = 4
        tier_name = "T4_AEBPreArm"
        aeb_prearm = True
        if _AEB_RANK.get(aeb_out, -1) < _AEB_RANK["warn"] and ego_v is not None and ego_v > 0.05:
            aeb_out = "warn"
        if v_base is not None:
            ref_v = ego_v if ego_v is not None else v_base
            v_pre = 0.0 if ttc_safe < 1.2 else max(2.0, ref_v * 0.55)
            caps.append(v_pre)

    # Combine all applicable caps with min() only + hard post-condition enforcement.
    v_out: float | None
    if v_base is None:
        v_out = None
    else:
        v_out = max(0.0, min(v_base, min(caps)))

    if base_aeb == "brake":
        aeb_out = "brake"
        if v_out is not None:
            v_out = 0.0
    elif base_aeb == "warn" and _AEB_RANK.get(aeb_out, -1) < _AEB_RANK["warn"]:
        aeb_out = "warn"

    margin_out = max(m0, margin_out)
    # Report missing or invalid uncertainty as UNKNOWN, after keeping every stricter cap.
    if fail_safe:
        lane_status = LANE_STATUS_UNKNOWN
    cap_binding = v_base is not None and v_out is not None and v_out < v_base - 1e-6

    return ShieldAction(
        tier=tier,
        tier_name=tier_name,
        target_v=v_out,
        margin_m=margin_out,
        aeb=aeb_out,
        aeb_prearm=aeb_prearm,
        handover_request=handover,
        ttc_safe_lower=ttc_safe,
        lane_half_width_m=lane_hw,
        lane_status=lane_status,
        ood_score=ood,
        cap_binding=cap_binding,
    )
