#!/usr/bin/env python3
"""Standalone tests for opt-in P11 conformal safety shield + P12 hotfix.

Verifies:
1. Default-off byte-identical pass-through (CLI flag + config default False).
2. P12 hotfix: Hough 0.0 (no lane seen) -> UNKNOWN mild cap, not max uncertainty.
3. P12 hotfix: T1 + T2 (and T3) combine via min() of base-derived caps, never product.
4. Fail-safe on NaN / inf / None / negative inputs: cap >= as strict as UNKNOWN, never NaN.
5. Monotonicity & safety invariants (Hypothesis + seeded random fuzz):
   0 <= v_out <= v_base, margin_out >= margin_base, aeb severity non-weakening,
   C0 brake -> brake & v_out == 0.0.
6. AST isolation: zero references to heartbeat / AEB / engage / actuate / gvd.*.
"""
from __future__ import annotations

import argparse
import ast
import copy
import math
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.perception.cipv import CipvResult  # noqa: E402
from python.planning.conformal_shield import (  # noqa: E402
    LANE_STATUS_KNOWN,
    LANE_STATUS_UNKNOWN,
    OnlineConformalCalibrator,
    ShieldAction,
    apply_conformal_shield,
    classify_hough_lane,
    split_conformal_quantile,
    weighted_quantile,
)
from python.planning.shield_adapter import (  # noqa: E402
    DEFAULT_SHIELD_CONFIG,
    ShieldConfig,
    add_p11_shield_args,
    apply_shield_to_plan,
    load_shield_config,
    shield_config_from_args,
)
from python.planning.speed import SpeedPlan, plan_speed  # noqa: E402

_AEB_RANK = {None: -1, "off": 0, "warn": 1, "brake": 2}
_FORBIDDEN_SAFETY_NAMES = {
    "engage_io",
    "gvd_engage",
    "gvd_bot_engage",
    "conf_veto_blocks",
    "heartbeat",
    "actuate",
    "rvcomp",
    "pixlean",
    "rv_far_view",
}


def test_default_off_and_parity() -> None:
    """Flag and config default to False; disabled path is identical to C0."""
    assert DEFAULT_SHIELD_CONFIG.enabled is False
    assert ShieldConfig().enabled is False

    cfg_path = ROOT / "config" / "p11_shield.yaml"
    assert cfg_path.is_file(), "config/p11_shield.yaml must exist"
    loaded = load_shield_config(cfg_path)
    assert loaded.enabled is False

    parser = argparse.ArgumentParser()
    add_p11_shield_args(parser)
    ns_default = parser.parse_args([])
    assert ns_default.enable_p11_shield is False
    cfg_default = shield_config_from_args(ns_default, loaded)
    assert cfg_default.enabled is False

    ns_on = parser.parse_args(["--enable-p11-shield"])
    assert ns_on.enable_p11_shield is True
    cfg_on = shield_config_from_args(ns_on, loaded)
    assert cfg_on.enabled is True

    # Byte-identical / value-identical parity across C0 cases when disabled
    cases = [
        dict(ego_speed_mps=15.0, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0),
        dict(ego_speed_mps=15.0, curvature=0.02, ttc_lead=3.0, aeb="warn", v_cap=18.0),
        dict(ego_speed_mps=12.0, curvature=0.0, ttc_lead=0.9, aeb="brake", v_cap=18.0),
        dict(ego_speed_mps=None, curvature=0.0, ttc_lead=None, aeb="off", v_cap=18.0),
    ]
    for kw in cases:
        sp = plan_speed(**kw)
        sp_before = copy.deepcopy(sp)
        cipv = CipvResult(track=None, ttc_lead=sp.ttc_lead, aeb=sp.aeb)
        cipv_before = copy.deepcopy(cipv)
        out_sp, out_cipv, act = apply_shield_to_plan(
            sp,
            cipv,
            config=cfg_default,
            ego_speed_mps=kw["ego_speed_mps"],
            hough_lane_x_m=0.0,
            sigma_lane=2.0,
            q_lane=5.0,
            ood_score=4.5,
            sustained_ood_ticks=10,
        )
        assert act is None
        assert out_sp == sp_before
        assert out_cipv == cipv_before
        assert out_sp is sp
        assert out_cipv is cipv


def test_hough_zero_is_unknown_mild_cap() -> None:
    """Hough 0.0 (no lane seen) -> UNKNOWN mild cap, not T2 max-width cap."""
    assert classify_hough_lane(0.0) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(-0.0) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(1e-8) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(None) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(float("nan")) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(float("inf")) == LANE_STATUS_UNKNOWN
    assert classify_hough_lane(0.45) == LANE_STATUS_KNOWN
    assert classify_hough_lane(-1.2) == LANE_STATUS_KNOWN

    v_base = 18.0
    # With Hough 0.0 and nominal OOD, even huge sigma_lane * q_lane must NOT trigger T2 (0.72x)
    act_unk = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=0.4,
        base_aeb="off",
        ego_speed_mps=15.0,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=5.0,
        q_lane=4.0,
        ood_score=0.2,
        hough_lane_x_m=0.0,
    )
    assert act_unk.lane_status == LANE_STATUS_UNKNOWN
    assert act_unk.tier == 1
    assert act_unk.tier_name == "T1_UnknownLane"
    expected_mild = max(4.0, v_base * 0.85)
    assert act_unk.target_v is not None
    assert math.isclose(act_unk.target_v, expected_mild, rel_tol=1e-9)
    assert act_unk.target_v > v_base * 0.72  # strictly milder than T2
    assert act_unk.cap_binding is True

    # Contrast: real KNOWN lane with high uncertainty DOES trigger T2 (0.72x)
    act_known_high = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=0.4,
        base_aeb="off",
        ego_speed_mps=15.0,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=1.5,
        q_lane=2.0,
        ood_score=0.2,
        hough_lane_x_m=0.75,
    )
    assert act_known_high.lane_status == LANE_STATUS_KNOWN
    assert act_known_high.tier == 2
    assert act_known_high.target_v is not None
    assert act_known_high.target_v < act_unk.target_v
    assert math.isclose(act_known_high.target_v, max(3.0, v_base * 0.72), rel_tol=1e-9)


def test_t1_t2_no_multiplicative_compounding() -> None:
    """When both T1 and T2 trigger, output is min(cap_t1, cap_t2), never cap_t1 * 0.72."""
    v_base = 18.0
    # Case A: lane_hw = 1.5 (>= 0.65 and >= 1.05), ood = 0.0 -> T1 scale = 0.88, T2 scale = 0.72
    # Non-compounding min: 0.72 * 18 = 12.96. Compounding bug gave 0.88 * 0.72 * 18 = 11.4048.
    act_a = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=0.4,
        base_aeb="off",
        ego_speed_mps=16.0,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=0.75,
        q_lane=2.0,
        ood_score=0.0,
        hough_lane_x_m=0.5,
    )
    assert act_a.tier == 2
    assert act_a.target_v is not None
    assert math.isclose(act_a.target_v, 18.0 * 0.72, rel_tol=1e-9), f"got {act_a.target_v}"

    # Case B: high OOD = 3.5 -> T1 scale = 1 - 0.14*(3.5-1.2) = 0.678, T2 scale = 0.72
    # Non-compounding min is 0.678 * 18 = 12.204. Compounding bug gave 0.678 * 0.72 * 18 = 8.787.
    act_b = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=0.4,
        base_aeb="off",
        ego_speed_mps=16.0,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=0.2,
        q_lane=1.0,
        ood_score=3.5,
        sustained_ood_ticks=0,
        hough_lane_x_m=-0.4,
    )
    assert act_b.tier == 2
    assert act_b.target_v is not None
    assert math.isclose(act_b.target_v, 18.0 * (1.0 - 0.14 * 2.3), rel_tol=1e-9), f"got {act_b.target_v}"

    # Case C: T1 + T2 + T3 all active (ood = 4.0) -> min is 0.55 * 18 = 9.90, not 0.55*0.72*0.55
    act_c = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=0.4,
        base_aeb="off",
        ego_speed_mps=16.0,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=1.0,
        q_lane=2.0,
        ood_score=4.0,
        sustained_ood_ticks=5,
        hough_lane_x_m=0.8,
    )
    assert act_c.tier == 3
    assert act_c.handover_request is True
    assert act_c.target_v is not None
    assert math.isclose(act_c.target_v, 18.0 * 0.55, rel_tol=1e-9), f"got {act_c.target_v}"


def test_invalid_inputs_fail_safe() -> None:
    """NaN, inf, None, and negative uncertainty inputs fail safe (>= as strict as UNKNOWN)."""
    v_base = 18.0
    unknown_cap = max(4.0, v_base * 0.85)
    bad_vals = [None, float("nan"), float("inf"), float("-inf"), -0.01, -5.0]

    for bv in bad_vals:
        for field in ("sigma_lane", "q_lane", "ood_score", "sigma_ttc", "q_ttc"):
            kw = dict(
                base_target_v=v_base,
                base_margin_m=0.4,
                base_aeb="off",
                ego_speed_mps=15.0,
                ttc_pred=None,
                sigma_ttc=0.5,
                q_ttc=1.0,
                sigma_lane=0.1,
                q_lane=1.0,
                ood_score=0.1,
                hough_lane_x_m=0.5,
            )
            kw[field] = bv
            act = apply_conformal_shield(**kw)
            assert act.target_v is not None and math.isfinite(act.target_v), f"{field}={bv}"
            assert 0.0 <= act.target_v <= unknown_cap + 1e-9, (
                f"{field}={bv} failed open: {act.target_v} > {unknown_cap}"
            )
            assert math.isfinite(act.margin_m) and act.margin_m >= 0.4

    # Invalid ttc_pred (NaN, -inf, negative) must fail safe, never NaN
    for bad_ttc in (float("nan"), float("-inf"), -1.0):
        act = apply_conformal_shield(
            base_target_v=v_base,
            base_margin_m=0.4,
            base_aeb="off",
            ego_speed_mps=15.0,
            ttc_pred=bad_ttc,
            sigma_ttc=0.5,
            q_ttc=1.0,
            sigma_lane=0.1,
            q_lane=1.0,
            ood_score=0.1,
            hough_lane_x_m=0.5,
        )
        assert act.target_v is not None and math.isfinite(act.target_v)
        assert 0.0 <= act.target_v <= unknown_cap + 1e-9

    # Invalid base_target_v: None stays None; NaN/inf/negative -> 0.0 (never NaN)
    act_none = apply_conformal_shield(
        base_target_v=None,
        base_margin_m=0.4,
        base_aeb=None,
        ego_speed_mps=None,
        ttc_pred=None,
        sigma_ttc=0.0,
        q_ttc=0.0,
        sigma_lane=0.5,
        q_lane=2.0,
        ood_score=2.5,
        hough_lane_x_m=0.0,
    )
    assert act_none.target_v is None

    for bad_v in (float("nan"), float("inf"), float("-inf"), -3.0):
        act_bv = apply_conformal_shield(
            base_target_v=bad_v,
            base_margin_m=0.4,
            base_aeb="off",
            ego_speed_mps=10.0,
            ttc_pred=None,
            sigma_ttc=0.0,
            q_ttc=0.0,
            sigma_lane=0.1,
            q_lane=1.0,
            ood_score=0.1,
            hough_lane_x_m=0.5,
        )
        assert act_bv.target_v == 0.0, f"bad base_target_v={bad_v} -> {act_bv.target_v}"


def test_calibrator_modes_and_robustness() -> None:
    """OnlineConformalCalibrator works across all 4 modes and handles bad values."""
    scores = [0.2, 0.3, 0.4, 0.5, 0.8, 1.0, 1.1, 1.4, 1.7, 2.0, float("nan"), -1.0]
    oods = [0.1, 0.1, 0.2, 0.2, 0.4, 0.6, 0.8, 1.2, 1.6, 2.0, 0.5, 0.5]
    q_sc = split_conformal_quantile(scores, 0.10)
    assert math.isfinite(q_sc) and q_sc > 0.0
    q_w = weighted_quantile([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5], [1.0] * 9, 0.90)
    assert math.isfinite(q_w) and q_w > 0.0

    for mode in ("sc", "wcp", "aci_pid", "hybrid_wcp_aci"):
        cal = OnlineConformalCalibrator(scores, oods, alpha=0.10, mode=mode)
        q1 = cal.predict_quantile(0.5)
        q2 = cal.predict_quantile(float("nan"))
        q3 = cal.predict_quantile(-2.0)
        assert all(math.isfinite(q) and cal.q_min <= q <= cal.q_max for q in (q1, q2, q3))
        cal.update(missed=True)
        cal.update(missed=False)


def _check_invariant_once(
    v_base: float | None,
    m0: float,
    aeb: str | None,
    ego_v: float | None,
    ttc: float | None,
    s_ttc: float | None,
    q_ttc: float | None,
    s_lane: float | None,
    q_lane: float | None,
    ood: float | None,
    sust: int,
    hough_x: float | None,
) -> None:
    act = apply_conformal_shield(
        base_target_v=v_base,
        base_margin_m=m0,
        base_aeb=aeb,
        ego_speed_mps=ego_v,
        ttc_pred=ttc,
        sigma_ttc=s_ttc,
        q_ttc=q_ttc,
        sigma_lane=s_lane,
        q_lane=q_lane,
        ood_score=ood,
        sustained_ood_ticks=sust,
        hough_lane_x_m=hough_x,
    )
    assert isinstance(act, ShieldAction)
    if v_base is None:
        assert act.target_v is None
    else:
        assert act.target_v is not None and math.isfinite(act.target_v)
        assert act.target_v >= 0.0
        if math.isfinite(v_base) and v_base >= 0.0:
            assert act.target_v <= v_base + 1e-12
        else:
            assert act.target_v == 0.0

    m0_clean = m0 if (math.isfinite(m0) and m0 >= 0.0) else 0.4
    assert math.isfinite(act.margin_m) and act.margin_m >= m0_clean - 1e-12
    assert _AEB_RANK[act.aeb] >= _AEB_RANK[aeb]
    if aeb == "brake":
        assert act.aeb == "brake"
        if act.target_v is not None:
            assert act.target_v == 0.0


def test_fuzz_invariants() -> None:
    """Fuzz safety/monotonicity invariants (Hypothesis when installed + seeded RNG)."""
    rng = random.Random(20261228)
    edge_floats = [None, 0.0, -0.0, 1e-9, -1.0, 0.5, 1.5, 4.0, 18.0, 35.0, float("nan"), float("inf"), float("-inf")]
    aebs = [None, "off", "warn", "brake"]

    def pick_f(allow_none: bool = True) -> float | None:
        if rng.random() < 0.28:
            v = rng.choice(edge_floats)
            if v is None and not allow_none:
                return 0.4
            return v
        return rng.uniform(-2.0, 25.0)

    for _ in range(3000):
        _check_invariant_once(
            v_base=pick_f(True),
            m0=float(pick_f(False)),
            aeb=rng.choice(aebs),
            ego_v=pick_f(True),
            ttc=pick_f(True),
            s_ttc=pick_f(True),
            q_ttc=pick_f(True),
            s_lane=pick_f(True),
            q_lane=pick_f(True),
            ood=pick_f(True),
            sust=rng.randint(-1, 10),
            hough_x=pick_f(True),
        )

    # Also run Hypothesis property test when available (skip cleanly if blocked/absent)
    try:
        from hypothesis import given, settings
        from hypothesis import strategies as st
    except Exception:
        return

    special_f = st.sampled_from([0.0, -0.0, float("nan"), float("inf"), float("-inf")])
    flt = st.one_of(
        st.none(),
        special_f,
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    )
    m0_st = st.one_of(
        special_f,
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )

    @settings(max_examples=250, derandomize=True, database=None)
    @given(
        v_base=flt,
        m0=m0_st,
        aeb=st.sampled_from(aebs),
        ego_v=flt,
        ttc=flt,
        s_ttc=flt,
        q_ttc=flt,
        s_lane=flt,
        q_lane=flt,
        ood=flt,
        sust=st.integers(min_value=-2, max_value=10),
        hough_x=flt,
    )
    def _prop(v_base, m0, aeb, ego_v, ttc, s_ttc, q_ttc, s_lane, q_lane, ood, sust, hough_x):
        _check_invariant_once(v_base, m0, aeb, ego_v, ttc, s_ttc, q_ttc, s_lane, q_lane, ood, sust, hough_x)

    _prop()


def test_adapter_enabled_behavior() -> None:
    """When enabled, adapter wraps SpeedPlan/CipvResult via min() without mutating inputs."""
    sp = SpeedPlan(target_v=18.0, ttc_lead=3.5, aeb="off")
    cipv = CipvResult(track={"id": 1, "y": 20.0}, ttc_lead=3.5, aeb="off")
    cfg = ShieldConfig(enabled=True)
    out_sp, out_cipv, act = apply_shield_to_plan(
        sp,
        cipv,
        config=cfg,
        ego_speed_mps=16.0,
        hough_lane_x_m=0.0,
        sigma_lane=2.0,
        q_lane=3.0,
        ood_score=0.3,
    )
    assert act is not None and act.lane_status == LANE_STATUS_UNKNOWN
    assert out_sp.target_v is not None and out_sp.target_v <= sp.target_v
    assert math.isclose(out_sp.target_v, 18.0 * 0.85, rel_tol=1e-9)
    assert sp.target_v == 18.0  # input not mutated
    assert out_cipv is not None and out_cipv.aeb == "off"

    # Config loader from temp YAML with enabled: true
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "shield.yaml"
        p.write_text("p11_shield:\n  enabled: true\n  unknown_lane_scale: 0.80\n", encoding="utf-8")
        c2 = load_shield_config(p)
        assert c2.enabled is True
        assert math.isclose(c2.unknown_lane_scale, 0.80, rel_tol=1e-9)


def test_adapter_most_severe_aeb_and_ttc() -> None:
    """Either source braking stops the car; neither output may weaken either input."""
    states = [None, "off", "warn", "brake"]
    cfg = ShieldConfig(enabled=True)
    for plan_aeb in states:
        for cipv_aeb in states:
            for ttc_plan, ttc_cipv in ((None, None), (6.0, 6.0), (6.0, 2.0), (2.0, 6.0), (6.0, 1.0), (6.0, float("nan")), (float("nan"), 6.0)):
                sp = SpeedPlan(target_v=18.0, ttc_lead=ttc_plan, aeb=plan_aeb)
                cp = CipvResult(track=None, ttc_lead=ttc_cipv, aeb=cipv_aeb)
                out_sp, out_cp, act = apply_shield_to_plan(
                    sp, cp, config=cfg, ego_speed_mps=16.0,
                    sigma_ttc=0.0, q_ttc=0.0, sigma_lane=0.0, q_lane=0.0,
                    ood_score=0.0, hough_lane_x_m=0.5,
                )
                assert out_cp is not None and act is not None
                assert out_sp.target_v is not None and math.isfinite(out_sp.target_v)
                assert 0.0 <= out_sp.target_v <= 18.0
                worst = max(_AEB_RANK[plan_aeb], _AEB_RANK[cipv_aeb])
                assert _AEB_RANK[out_sp.aeb] >= worst, (plan_aeb, cipv_aeb, out_sp)
                assert _AEB_RANK[out_cp.aeb] >= worst, (plan_aeb, cipv_aeb, out_cp)
                if "brake" in (plan_aeb, cipv_aeb):
                    assert out_sp.aeb == out_cp.aeb == "brake"
                    assert out_sp.target_v == 0.0
                elif ttc_plan == 6.0 and ttc_cipv == 1.0:
                    assert out_sp.target_v == 0.0
                elif (ttc_plan, ttc_cipv) in ((6.0, 2.0), (2.0, 6.0)):
                    assert out_sp.target_v <= 16.0 * 0.55
                    assert out_sp.aeb == "warn"
                elif any(x is not None and math.isnan(x) for x in (ttc_plan, ttc_cipv)):
                    assert out_sp.target_v <= 18.0 * 0.85

    bad = CipvResult(track=None, ttc_lead=None, aeb="unexpected")
    out_sp, out_cp, _ = apply_shield_to_plan(
        SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off"), bad,
        config=cfg, ego_speed_mps=16.0, hough_lane_x_m=0.5,
    )
    assert out_sp.target_v == 0.0 and out_sp.aeb == "brake"
    assert out_cp is not None and out_cp.aeb == "brake"

    # Disabled adapter still returns conflicting inputs unchanged.
    sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")
    cp = CipvResult(track=None, ttc_lead=1.0, aeb="brake")
    off_sp, off_cp, off_act = apply_shield_to_plan(sp, cp, config=ShieldConfig())
    assert off_sp is sp and off_cp is cp and off_act is None


def test_enabled_requires_literal_true() -> None:
    """Only boolean True enables the shield; other truthy values warn once."""
    import io
    import json
    import logging
    from types import SimpleNamespace

    from python.planning import shield_adapter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger(shield_adapter.__name__)
    old_propagate = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    shield_adapter._invalid_enabled_logged = False
    try:
        sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")
        cp = CipvResult(track=None, ttc_lead=None, aeb="off")
        bad_values = ["true", "yes", 1, 1.0, [True], {"on": True}]
        for bad in bad_values:
            for _ in range(3):
                loaded = load_shield_config({"p11_shield": {"enabled": bad}})
                assert loaded.enabled is False, f"config enabled for {bad!r}"
                direct = ShieldConfig(enabled=bad)
                a, b, act = apply_shield_to_plan(sp, cp, config=direct, hough_lane_x_m=0.0)
                assert a is sp and b is cp and act is None, f"adapter enabled for {bad!r}"
                cli = shield_config_from_args(SimpleNamespace(enable_p11_shield=bad))
                assert cli.enabled is False, f"CLI enabled for {bad!r}"
                normalized = shield_config_from_args(SimpleNamespace(enable_p11_shield=False), direct)
                assert normalized.enabled is False

        with tempfile.TemporaryDirectory() as td:
            for name, body, expected in [
                ("a%d.yaml" % i, chr(10).join(["p11_shield:", "  enabled: " + t, ""]), e)
                for i, (t, e) in enumerate((("true", True), ("false", False), ('"true"', False), ("1", False)))
            ] + [("on.json", json.dumps({"p11_shield": {"enabled": True}}), True)]:
                path = Path(td) / name
                path.write_text(body, encoding="utf-8")
                assert load_shield_config(path).enabled is expected, name

        with_pyyaml = sys.modules.get("yaml")
        try:
            sys.modules["yaml"] = None
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "fallback.yaml"
                for text, expected in (("true", True), ('"true"', False), ("1", False)):
                    path.write_text(chr(10).join(["p11_shield:", "  enabled: " + text, ""]), encoding="utf-8")
                    assert load_shield_config(path).enabled is expected
        finally:
            if with_pyyaml is None:
                sys.modules.pop("yaml", None)
            else:
                sys.modules["yaml"] = with_pyyaml

        lines = stream.getvalue().splitlines()
        assert len(lines) == 1, lines
        assert lines[0].isascii() and "p11" in lines[0].lower(), lines
        lines[0].encode("cp1252")

        on = load_shield_config({"p11_shield": {"enabled": True}})
        assert on.enabled is True
        out, _, act = apply_shield_to_plan(sp, cp, config=on, hough_lane_x_m=0.0)
        assert act is not None and out.target_v is not None and out.target_v <= 18.0
    finally:
        logger.removeHandler(handler)
        logger.propagate = old_propagate


def test_missing_uncertainty_is_unknown() -> None:
    """Omitted, None, NaN and infinite uncertainty inputs use the UNKNOWN mild cap."""
    cfg = ShieldConfig(enabled=True)
    fields = ("sigma_lane", "q_lane", "ood_score", "sigma_ttc", "q_ttc")
    valid = dict(sigma_lane=0.0, q_lane=0.0, ood_score=0.0, sigma_ttc=0.0, q_ttc=0.0)
    sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")

    def run(plan, inputs, hough=0.5):
        out, _, act = apply_shield_to_plan(plan, None, config=cfg, ego_speed_mps=16.0,
                                           hough_lane_x_m=hough, **inputs)
        assert act is not None
        return out, act

    _, unknown = run(sp, valid, hough=0.0)
    assert unknown.target_v == 18.0 * 0.85

    def check(plan, inputs):
        out, act = run(plan, inputs)
        assert out.target_v is not None and math.isfinite(out.target_v), inputs
        assert 0.0 <= out.target_v <= plan.target_v, (inputs, out)
        assert act.lane_status == LANE_STATUS_UNKNOWN, (inputs, act)
        expected = min(plan.target_v, max(4.0, plan.target_v * 0.85))
        assert math.isclose(out.target_v, expected, rel_tol=1e-9), (inputs, out.target_v, expected)

    for base in (18.0, 2.0, 0.0):
        plan = SpeedPlan(target_v=base, ttc_lead=None, aeb="off")
        check(plan, {})
        for field in fields:
            omitted = {k: v for k, v in valid.items() if k != field}
            check(plan, omitted)
            for bad in (None, float("nan"), float("inf"), float("-inf")):
                check(plan, dict(valid, **{field: bad}))

                direct = apply_conformal_shield(
                    base_target_v=base, base_margin_m=0.4, base_aeb="off",
                    ego_speed_mps=16.0, ttc_pred=None, hough_lane_x_m=0.5,
                    **dict(valid, **{field: bad}),
                )
                assert direct == run(plan, dict(valid, **{field: bad}))[1]

    # Missing OOD must not discard a stricter cap from a known uncertain lane.
    out, _ = run(sp, dict(valid, sigma_lane=1.5, q_lane=1.0, ood_score=None))
    assert out.target_v == 18.0 * 0.72

    brake = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="brake")
    assert run(brake, {})[0].target_v == 0.0


def test_yaml_enable_spellings_agree() -> None:
    """PyYAML and the stdlib fallback enable only on a plain literal true."""
    import io
    import logging
    from contextlib import contextmanager

    from python.planning import shield_adapter

    @contextmanager
    def logs():
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger(shield_adapter.__name__)
        old = logger.propagate
        logger.addHandler(handler)
        logger.propagate = False
        shield_adapter._invalid_enabled_logged = False
        try:
            yield stream
        finally:
            logger.removeHandler(handler)
            logger.propagate = old

    table = (
        ("true", True), ("True", False), ("TRUE", False), ("tRuE", False),
        ("yes", False), ("on", False), ("1", False), ('"true"', False),
        ("'true'", False), ("!!bool true", False), ("!!str true", False),
        ("false", False), ("no", False), ("off", False),
    )
    have_yaml = True
    try:
        import yaml  # noqa: F401
    except ImportError:
        have_yaml = False

    mismatches = []
    results = {}
    previous = sys.modules.get("yaml")
    try:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shield.yaml"
            for mode in (("pyyaml", "fallback") if have_yaml else ("fallback",)):
                if mode == "fallback":
                    sys.modules["yaml"] = None
                else:
                    sys.modules["yaml"] = yaml
                for spelling, expected in table:
                    for nested in (True, False):
                        lines = ["p11_shield:", "  enabled: " + spelling] if nested else ["enabled: " + spelling]
                        path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
                        with logs() as stream:
                            first = load_shield_config(path).enabled
                            second = load_shield_config(path).enabled
                        got_logs = stream.getvalue().splitlines()
                        want_logs = 0 if spelling in ("true", "false") else 1
                        if first is not expected or second is not expected or len(got_logs) != want_logs:
                            mismatches.append((mode, spelling, nested, first, len(got_logs)))
                        results.setdefault((spelling, nested), {})[mode] = (first, len(got_logs))
                        assert all(line.isascii() for line in got_logs)

                # The shipped default and trailing comments.
                path.write_text(chr(10).join(["p11_shield:", "  enabled: true  # enable", ""]), encoding="utf-8")
                assert load_shield_config(path).enabled is True
    finally:
        if previous is None:
            sys.modules.pop("yaml", None)
        else:
            sys.modules["yaml"] = previous
    for (spelling, nested), by_mode in results.items():
        if have_yaml:
            assert by_mode["pyyaml"] == by_mode["fallback"], (spelling, nested, by_mode)
    for spelling, _ in table:
        cols = []
        for mode in ("pyyaml", "fallback"):
            got = results.get((spelling, True), {}).get(mode)
            cols.append(mode + "=" + ("n/a" if got is None else "enabled:" + str(got[0]) + ",logs:" + str(got[1])))
        print("YAML " + spelling + " " + " ".join(cols))
    assert not mismatches, mismatches

    # PyYAML-only syntax must follow the same raw-text rule.
    if have_yaml:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "flow.yaml"
            for body, expected in (
                ("p11_shield: {enabled: true}", True),
                ("p11_shield: {enabled: yes}", False),
                ('p11_shield: {enabled: "true"}', False),
                (chr(10).join(["base: &b {enabled: yes}", "p11_shield:", "  <<: *b"]), False),
                (chr(10).join(["base: &b {enabled: 'true'}", "p11_shield:", "  enabled: true"]), True),
            ):
                path.write_text(body + chr(10), encoding="utf-8")
                with logs():
                    assert load_shield_config(path).enabled is expected, body

    cfg_text = (ROOT / "config" / "p11_shield.yaml").read_text(encoding="utf-8")
    assert "exact lowercase" in cfg_text
    assert 'exact unquoted, untagged plain scalar "true" (lowercase)' in (shield_adapter.__doc__ or "")


def _r3_shield(**kw: Any) -> ShieldAction:
    args: dict[str, Any] = dict(
        base_target_v=18.0, base_margin_m=0.4, base_aeb="off", ego_speed_mps=16.0,
        ttc_pred=None, sigma_ttc=0.0, q_ttc=0.0, sigma_lane=0.0, q_lane=1.0,
        ood_score=0.0, hough_lane_x_m=0.5,
    )
    args.update(kw)
    return apply_conformal_shield(**args)


def test_bool_uncertainty_is_unknown() -> None:
    """Boolean uncertainty and OOD inputs are invalid, not 0 or 1."""
    for field in ("sigma_lane", "q_lane", "ood_score", "sigma_ttc", "q_ttc"):
        for value in (False, True):
            act = _r3_shield(**{field: value})
            assert act.lane_status == LANE_STATUS_UNKNOWN, (field, value, act)
            assert math.isclose(act.target_v, 15.3, rel_tol=1e-9), (field, value, act)
            sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")
            inputs: dict[str, Any] = dict(sigma_ttc=0.0, q_ttc=0.0, sigma_lane=0.0, q_lane=1.0, ood_score=0.0)
            inputs[field] = value
            out, _, adapted = apply_shield_to_plan(
                sp, None, config=ShieldConfig(enabled=True), ego_speed_mps=16.0,
                hough_lane_x_m=0.5, **inputs,
            )
            assert adapted is not None and adapted.lane_status == LANE_STATUS_UNKNOWN
            assert math.isclose(out.target_v, 15.3, rel_tol=1e-9)
    assert math.isclose(_r3_shield(sigma_lane=False).target_v, 15.3, rel_tol=1e-9)


def test_split_conformal_exact_values() -> None:
    """Hand-computed finite-sample order statistics: k = ceil((n + 1) * (1 - alpha))."""
    inf = float("inf")
    # n=0: no calibration data.
    assert split_conformal_quantile([], 0.10) == inf
    assert split_conformal_quantile([float("nan"), -1.0], 0.10) == inf

    # n=1: ceil(2 * 0.5) = 1 -> only score. ceil(2 * 0.9) = 2 > 1 -> +inf.
    assert split_conformal_quantile([0.7], 0.5) == 0.7
    assert split_conformal_quantile([0.7], 0.1) == inf

    # n=9: ceil(10 * 0.9) = 9 -> largest. n=8: ceil(9 * 0.9) = 9 -> +inf.
    nine = [9.0, 1.0, 5.0, 3.0, 8.0, 2.0, 7.0, 4.0, 6.0]
    assert split_conformal_quantile(nine, 0.1) == 9.0
    assert split_conformal_quantile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 0.1) == inf

    # n=19, alpha=0.25: k=ceil(20 * 0.75)=15 -> 15th value.
    scores = [float(x) for x in range(19, 0, -1)]
    assert split_conformal_quantile(scores, 0.25) == 15.0

    ten = [7.0, 3.0, 10.0, 1.0, 6.0, 9.0, 2.0, 8.0, 5.0, 4.0]
    # n=10, alpha=0.5: k=ceil(11 * 0.5)=ceil(5.5)=6 -> 6.0.
    # Without the finite-sample correction: ceil(10 * 0.5)=5 -> 5.0.
    assert split_conformal_quantile(ten, 0.5) == 6.0
    # n=10, alpha=0.2: k=ceil(11 * 0.8)=ceil(8.8)=9 -> 9.0.
    # Without correction: ceil(8.0)=8 -> 8.0. Using alpha: ceil(2.2)=3 -> 3.0.
    assert split_conformal_quantile(ten, 0.2) == 9.0
    # n=10, alpha=0.4: k=ceil(11 * 0.6)=ceil(6.6)=7 -> 7.0.
    assert split_conformal_quantile(ten, 0.4) == 7.0

    # Ties: [1, 2, 2, 2, 5, 5, 9], n=7.
    ties = [5.0, 2.0, 9.0, 1.0, 2.0, 5.0, 2.0]
    # alpha=0.5 -> k=ceil(4)=4 -> 2.0
    assert split_conformal_quantile(ties, 0.5) == 2.0
    # alpha=0.25 -> k=ceil(6)=6 -> 5.0
    assert split_conformal_quantile(ties, 0.25) == 5.0
    # alpha=0.125 -> k=ceil(7)=7 -> 9.0
    assert split_conformal_quantile(ties, 0.125) == 9.0


def test_weighted_quantile_exact_boundary() -> None:
    """Cumulative weight exactly on q selects the current score (left side)."""
    # Equal weights: total = 1+1+1 + test weight 1 = 4. CDF = .25, .50, .75.
    scores = [30.0, 10.0, 20.0]
    weights = [1.0, 1.0, 1.0]
    assert weighted_quantile(scores, weights, 0.25) == 10.0
    assert weighted_quantile(scores, weights, 0.50) == 20.0
    assert weighted_quantile(scores, weights, 0.75) == 30.0
    assert weighted_quantile(scores, weights, 0.51) == 30.0
    # Weights [1, 1, 2], median test weight 1, total 5 -> .2, .4, .8.
    assert weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 2.0], 0.4) == 2.0


def test_tier_margins_widen() -> None:
    """T2 and T3 strictly widen the base margin."""
    t2 = _r3_shield(sigma_lane=2.0, q_lane=1.0)
    assert t2.tier == 2
    assert t2.margin_m > 0.4
    assert math.isclose(t2.margin_m, 1.4, rel_tol=1e-9)

    t3 = _r3_shield(sigma_lane=1.5, q_lane=1.0, ood_score=4.0)
    assert t3.tier == 3
    assert t3.margin_m > 0.4
    assert math.isclose(t3.margin_m, 1.3, rel_tol=1e-9)

    t3_unknown = _r3_shield(hough_lane_x_m=0.0, ood_score=4.0)
    assert t3_unknown.tier == 3 and t3_unknown.margin_m > 0.4
    t2_ood = _r3_shield(hough_lane_x_m=0.0, ood_score=2.3)
    assert t2_ood.tier == 2 and t2_ood.margin_m > 0.4


def test_insufficient_calibration_fails_safe() -> None:
    """Too few calibration scores give +inf, which the shield treats as UNKNOWN."""
    inf = float("inf")
    assert weighted_quantile([0.1, 0.2], [1.0, 1.0], 0.9) == inf
    for mode in ("sc", "wcp", "aci_pid", "hybrid_wcp_aci"):
        for scores in ([], [0.1], [0.1] * 8):
            cal = OnlineConformalCalibrator(scores, [0.0] * len(scores), alpha=0.10, mode=mode)
            q = cal.predict_quantile(0.0)
            assert q == inf, (mode, scores, q)

            act = _r3_shield(sigma_lane=0.1, q_lane=q)
            assert act.lane_status == LANE_STATUS_UNKNOWN, (mode, scores, act)
            assert math.isclose(act.target_v, 15.3, rel_tol=1e-9)

            sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")
            out, _, adapted = apply_shield_to_plan(
                sp, None, config=ShieldConfig(enabled=True), ego_speed_mps=16.0,
                hough_lane_x_m=0.5, sigma_lane=0.1, q_lane=q,
                sigma_ttc=0.0, q_ttc=0.0, ood_score=0.0,
            )
            assert adapted is not None and adapted.lane_status == LANE_STATUS_UNKNOWN
            assert out.target_v is not None and math.isfinite(out.target_v)
            assert math.isclose(out.target_v, 15.3, rel_tol=1e-9)

        enough = OnlineConformalCalibrator([0.1] * 9, [0.0] * 9, alpha=0.10, mode=mode)
        assert math.isfinite(enough.predict_quantile(0.0))

    # Insufficient TTC calibration also takes the mild cap.
    act = _r3_shield(ttc_pred=10.0, sigma_ttc=0.5, q_ttc=inf)
    assert act.lane_status == LANE_STATUS_UNKNOWN
    assert math.isclose(act.target_v, 15.3, rel_tol=1e-9)
    # Stricter applicable caps remain in force.
    strict = _r3_shield(sigma_lane=0.1, q_lane=inf, ood_score=2.5)
    assert math.isclose(strict.target_v, 18.0 * 0.72, rel_tol=1e-9)


def test_yaml_hash_without_space_stays_off() -> None:
    """A '#' starts a YAML comment only after whitespace; both parsers enforce this."""
    import logging

    from python.planning import shield_adapter

    logger = logging.getLogger(shield_adapter.__name__)
    was_disabled = logger.disabled
    logger.disabled = True
    had_yaml = "yaml" in sys.modules
    previous = sys.modules.get("yaml")
    yaml_mod = None
    try:
        import yaml as yaml_mod  # type: ignore[no-redef]
    except ImportError:
        pass
    try:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shield.yaml"
            modes = ("pyyaml", "fallback") if yaml_mod is not None else ("fallback",)
            for value in ("true#x", "true# comment"):
                for nested in (True, False):
                    lines = ["p11_shield:", "  enabled: " + value, ""] if nested else ["enabled: " + value, ""]
                    path.write_text(chr(10).join(lines), encoding="utf-8")
                    got = {}
                    for mode in modes:
                        sys.modules["yaml"] = yaml_mod if mode == "pyyaml" else None
                        cfg = load_shield_config(path)
                        got[mode] = cfg.enabled
                        assert cfg.enabled is False, (mode, value, nested, cfg.enabled)
                        sp = SpeedPlan(target_v=18.0, ttc_lead=None, aeb="off")
                        out, _, act = apply_shield_to_plan(sp, None, config=cfg, hough_lane_x_m=0.0)
                        assert out is sp and act is None
                    assert len(set(got.values())) == 1, (value, nested, got)

            # A '#' preceded by a space is an ordinary YAML comment in both parsers.
            for nested in (True, False):
                value = "true #x"
                lines = ["p11_shield:", "  enabled: " + value, ""] if nested else ["enabled: " + value, ""]
                path.write_text(chr(10).join(lines), encoding="utf-8")
                for mode in modes:
                    sys.modules["yaml"] = yaml_mod if mode == "pyyaml" else None
                    assert load_shield_config(path).enabled is True, (mode, value, nested)
    finally:
        if had_yaml:
            sys.modules["yaml"] = previous
        else:
            sys.modules.pop("yaml", None)
        logger.disabled = was_disabled


def test_weighted_quantile_without_valid_scores() -> None:
    """No usable calibration data gives +inf, never a finite default."""
    inf = float("inf")
    nan = float("nan")
    assert weighted_quantile([], [], 0.9) == inf
    cases = (
        ([nan, nan], [1.0, 1.0]),
        ([inf, -inf], [1.0, 1.0]),
        ([nan, inf, -inf, -1.0], [1.0, 2.0, 3.0, 4.0]),
        ([nan, inf], [0.0, 0.0]),
        ([nan, -inf], [-1.0, -2.0]),
        ([1.0, 2.0], [0.0, 0.0]),
        ([1.0, 2.0], [-1.0, -2.0]),
        ([1.0], []),
        ([], [1.0]),
    )
    for scores, weights in cases:
        q = weighted_quantile(scores, weights, 0.9)
        assert q == inf, (scores, weights, q)
        act = _r3_shield(sigma_lane=0.1, q_lane=q)
        assert act.lane_status == LANE_STATUS_UNKNOWN
        assert math.isclose(act.target_v, 15.3, rel_tol=1e-9)


def test_ast_isolation() -> None:
    """New shield modules must not import or reference safety-path or rv_diffuse modules."""
    for rel in ("python/planning/conformal_shield.py", "python/planning/shield_adapter.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == "gvd" or alias.name.startswith("gvd.")), f"{rel} imports {alias.name}"
                    for bad in _FORBIDDEN_SAFETY_NAMES:
                        assert bad not in alias.name, f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not (node.module == "gvd" or node.module.startswith("gvd.")), f"{rel} imports {node.module}"
                for bad in _FORBIDDEN_SAFETY_NAMES:
                    assert bad not in node.module, f"{rel} imports {node.module}"
            elif isinstance(node, ast.Name):
                assert node.id not in _FORBIDDEN_SAFETY_NAMES, f"{rel} references {node.id}"


def main() -> int:
    tests = [
        test_default_off_and_parity,
        test_hough_zero_is_unknown_mild_cap,
        test_t1_t2_no_multiplicative_compounding,
        test_invalid_inputs_fail_safe,
        test_calibrator_modes_and_robustness,
        test_fuzz_invariants,
        test_adapter_enabled_behavior,
        test_adapter_most_severe_aeb_and_ttc,
        test_enabled_requires_literal_true,
        test_missing_uncertainty_is_unknown,
        test_yaml_enable_spellings_agree,
        test_bool_uncertainty_is_unknown,
        test_split_conformal_exact_values,
        test_weighted_quantile_exact_boundary,
        test_tier_margins_widen,
        test_insufficient_calibration_fails_safe,
        test_yaml_hash_without_space_stays_off,
        test_weighted_quantile_without_valid_scores,
        test_ast_isolation,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} P11 SHIELD OPT-IN TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
