#!/usr/bin/env python3
# gvd-ci: requires torch
"""Adversarial property, fuzz, and budget test suite for GVD RL contracts.

Attacks three core contracts under extreme/corrupted inputs:
  1. python/train/plan_labels.py (#381)
  2. python/train/scene_net.py (--plan-head + --sector-tokens + --laplace-uncert
     + --lead-forecast) & python/viz/cam_warp.py (--canonical-warp)
  3. python/data/rv_support_mask.py (#385)

Plus end-to-end verification on real BeamNG clip015 + gt_eval_only depth when
present on disk, and VRAM <= 4.0 GB / peak RSS <= 12.0 GB budget invariants.

Run:
    python scripts/test_rl_contract_fuzz.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

try:
    import resource  # POSIX only (absent on Windows)
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


def _peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (POSIX, macOS, Windows)."""
    if resource is not None:
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux/BSD report KiB.
        return ru / float(1024 ** 3) if sys.platform == "darwin" else ru / float(1024 * 1024)
    if sys.platform == "win32":  # pragma: no cover - Windows
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = getattr(k32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
    try:  # pragma: no cover - last-resort fallback
        import psutil  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("cannot measure RSS: no resource, Win32 API, or psutil") from exc
    return float(psutil.Process().memory_info().rss) / float(1024 ** 3)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings, strategies as st
    from hypothesis.extra import numpy as hnp

    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

import torch  # noqa: E402

from python.data import rv_support_mask as rv  # noqa: E402
from python.data.strip_writer import STRIP_ORDER, compose_strip  # noqa: E402
from python.train import plan_labels as pl  # noqa: E402
from python.train.scene_net import (  # noqa: E402
    RESIDUAL_S,
    RESIDUAL_TOKENS,
    SceneNet,
)
from python.viz import cam_warp as cw  # noqa: E402

CLIP015_DIR = Path("/workspace/rv-preview/v2src/clip015")
GT_EVAL_DIR = Path("/workspace/rv-preview/v2src/gt_eval_only")

VRAM_BUDGET_GB = 4.0
RSS_BUDGET_GB = 12.0


def _ci_requires_hypothesis() -> bool:
    return bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))


def _require_hypothesis_or_skip(name: str) -> bool:
    if _HAS_HYPOTHESIS:
        return True
    if _ci_requires_hypothesis():
        raise AssertionError(
            f"FAIL {name}: hypothesis is not installed under CI "
            "(CI must install requirements.txt which pins hypothesis)."
        )
    skip_check(name, "hypothesis not installed (dev-only dep; CI installs it)")
    return False


# ============================================================================
# 1. plan_labels.py (#381) invariants & adversarial fuzzing
# ============================================================================

def test_plan_labels_wrap_yaw_properties() -> None:
    # Scalar vs numpy parity on special values (Bug 4 regression: inf scalar)
    for special in (float("nan"), float("inf"), float("-inf")):
        out_s = pl.wrap_yaw(special)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_a = pl.wrap_yaw(np.array([special], dtype=np.float64))
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not rt_warns, (
            f"wrap_yaw(array([{special!r}])) emitted RuntimeWarning(s): "
            f"{[str(w.message) for w in rt_warns]}"
        )
        assert math.isnan(float(out_s)), f"wrap_yaw({special!r}) expected nan, got {out_s!r}"
        assert bool(np.isnan(out_a[0])), f"wrap_yaw(array([{special!r}])) expected nan, got {out_a!r}"

    # Multi-element special array must also stay warning-free (M05: errstate removal)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_mix = pl.wrap_yaw(np.array([np.inf, -np.inf, np.nan, 0.0], dtype=np.float64))
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"wrap_yaw(array([inf, -inf, nan, 0])) emitted: {[str(w.message) for w in rt_warns]}"
    assert bool(np.isnan(out_mix[:3]).all()) and abs(float(out_mix[3])) < 1e-12

    # Boundary values: -pi wraps to +pi
    assert abs(pl.wrap_yaw(-math.pi) - math.pi) < 1e-12
    assert abs(pl.wrap_yaw(math.pi) - math.pi) < 1e-12
    assert abs(pl.wrap_yaw(0.0)) < 1e-12

    if not _require_hypothesis_or_skip("plan_labels_wrap_yaw_hyp"):
        return

    @settings(max_examples=80, derandomize=True, deadline=None)
    @given(
        a=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        k=st.integers(min_value=-50, max_value=50),
    )
    def _prop(a: float, k: int) -> None:
        w = float(pl.wrap_yaw(a))
        assert -math.pi < w <= math.pi + 1e-12, f"out of (-pi, pi]: {w}"
        # Idempotence
        w2 = float(pl.wrap_yaw(w))
        assert abs(w2 - w) < 1e-12
        # 2*pi periodicity
        w_shift = float(pl.wrap_yaw(a + 2.0 * math.pi * k))
        diff = abs(float(pl.wrap_yaw(w_shift - w)))
        assert diff < 1e-6 or abs(diff - 2.0 * math.pi) < 1e-6
        # Scalar vs array parity
        w_arr = float(pl.wrap_yaw(np.array([a], dtype=np.float64))[0])
        assert abs(w_arr - w) < 1e-12

    _prop()


def test_plan_labels_curvature_guards_and_roundtrip() -> None:
    # Bug 2 regression: min_speed_mps must reject <= 0, nan, and inf
    for bad_ms in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        raised = False
        try:
            pl.lat_accel_to_curvature(1.0, 5.0, min_speed_mps=bad_ms)
        except ValueError:
            raised = True
        assert raised, f"lat_accel_to_curvature accepted invalid min_speed_mps={bad_ms!r}"

    # Zero-speed safety
    assert math.isfinite(pl.lat_accel_to_curvature(2.5, 0.0, min_speed_mps=1.0))
    assert pl.lat_accel_to_curvature(2.5, 0.0, min_speed_mps=1.0) == 2.5

    if not _require_hypothesis_or_skip("plan_labels_curvature_hyp"):
        return

    @settings(max_examples=80, derandomize=True, deadline=None)
    @given(
        a_lat=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        v=st.floats(min_value=-150.0, max_value=150.0, allow_nan=False, allow_infinity=False),
        ms=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def _prop(a_lat: float, v: float, ms: float) -> None:
        kappa = float(pl.lat_accel_to_curvature(a_lat, v, min_speed_mps=ms))
        assert math.isfinite(kappa)
        if abs(v) >= ms:
            a_back = float(pl.curvature_to_lat_accel(kappa, v))
            assert math.isclose(a_back, a_lat, rel_tol=1e-6, abs_tol=1e-6)
        # Torch autograd parity
        t_a = torch.tensor(a_lat, dtype=torch.float32, requires_grad=True)
        t_v = torch.tensor(v, dtype=torch.float32)
        t_k = pl.lat_accel_to_curvature(t_a, t_v, min_speed_mps=ms)
        assert bool(torch.isfinite(t_k))
        t_k.backward()
        assert t_a.grad is not None and bool(torch.isfinite(t_a.grad))

    _prop()


def test_plan_labels_ego_frame_invariance() -> None:
    if not _require_hypothesis_or_skip("plan_labels_invariance_hyp"):
        return

    @settings(max_examples=40, derandomize=True, deadline=None)
    @given(
        tx=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        ty=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        dtheta=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
        speed0=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
        yaw_rate=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    )
    def _prop(tx: float, ty: float, dtheta: float, speed0: float, yaw_rate: float) -> None:
        dt = 0.2
        n = 60  # 12 seconds (> 10s horizon)
        sim_t = np.arange(n, dtype=np.float64) * dt
        yaw = np.array([pl.wrap_yaw(yaw_rate * t) for t in sim_t], dtype=np.float64)
        speed = np.full(n, speed0, dtype=np.float64)
        pos = np.zeros((n, 2), dtype=np.float64)
        for i in range(1, n):
            pos[i, 0] = pos[i - 1, 0] + speed0 * math.cos(yaw[i - 1]) * dt
            pos[i, 1] = pos[i - 1, 1] + speed0 * math.sin(yaw[i - 1]) * dt

        p1, m1 = pl.extract_plan_labels_from_arrays(sim_t=sim_t, pos=pos, yaw=yaw, speed=speed)

        # Apply rigid SE(2) transform (rotate by dtheta, translate by (tx, ty))
        c, s = math.cos(dtheta), math.sin(dtheta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        pos_tf = pos @ rot.T + np.array([tx, ty], dtype=np.float64)
        yaw_tf = pl.wrap_yaw(yaw + dtheta)

        p2, m2 = pl.extract_plan_labels_from_arrays(sim_t=sim_t, pos=pos_tf, yaw=yaw_tf, speed=speed)
        assert np.array_equal(m1, m2)
        valid = m1 > 0.5
        if valid.any():
            assert np.allclose(p1[valid, :2], p2[valid, :2], atol=1e-2, rtol=1e-3)
            # Yaw wrap-aware comparison
            dy = pl.wrap_yaw(p1[valid, 2].astype(np.float64) - p2[valid, 2].astype(np.float64))
            assert np.all(np.abs(dy) < 1e-3)
            assert np.allclose(p1[valid, 3], p2[valid, 3], atol=1e-4, rtol=1e-5)

    _prop()


def test_plan_labels_float32_overflow_regression() -> None:
    """Bug 1 regression: finite float64 pos/speed/vel > float32 max must never leak Inf with mask=1."""
    cases = [
        dict(
            sim_t=[0.0, 0.5, 1.0],
            pos=[[0.0, 0.0], [1e39, 0.0], [2e39, 0.0]],
            yaw=[0.0, 0.0, 0.0],
            speed=[10.0, 10.0, 10.0],
        ),
        dict(
            sim_t=[0.0, 0.5, 1.0],
            pos=[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]],
            yaw=[0.0, 0.0, 0.0],
            speed=[1e39, 1e39, 1e39],
        ),
        dict(
            sim_t=[0.0, 0.5],
            pos=[[0.0, 0.0], [1.0, 0.0]],
            yaw=[0.0, 0.0],
            vel=[[1e308, 1e308], [1e308, 1e308]],
        ),
    ]
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        for kw in cases:
            plan, mask = pl.extract_plan_labels_from_arrays(**kw)
            assert plan.dtype == np.float32 and mask.dtype == np.float32
            assert bool(np.isfinite(plan).all()), f"non-finite plan in {kw}: {plan}"
            assert bool(np.isfinite(mask).all()), f"non-finite mask in {kw}"
            masked = mask < 0.5
            if masked.any():
                assert bool((plan[masked] == 0.0).all()), "masked entries must be 0.0"
    ov_warns = [w for w in ws if "overflow" in str(w.message).lower()]
    assert not ov_warns, f"unexpected overflow warnings: {[str(w.message) for w in ov_warns]}"


def test_plan_labels_adversarial_rows_and_fuzz() -> None:
    # Empty, 1-row, 2-row, corrupted dicts, non-dict entries, backwards/dup/huge timestamps
    for rows in [
        [],
        [{"ego": {"sim_t": 0.0, "pos": [0.0, 0.0], "yaw": 0.0, "speed": 0.0}}],
        [
            {"ego": {"sim_t": 0.0, "pos": [0.0, 0.0], "yaw": 0.0, "speed": 1e-9}},
            {"ego": {"sim_t": 0.5, "pos": [5.0, 0.0], "yaw": 0.1, "speed": 150.0}},
        ],
        [
            "not-a-dict",
            None,
            {},
            {"ego": {"sim_t": float("nan"), "pos": [float("inf"), 0.0], "yaw": float("nan"), "speed": -5.0}},
            {"ego": {"sim_t": 10.0, "pos": [0.0, 0.0], "dir": [0.0, 0.0], "speed": 0.0}},
            {"ego": {"sim_t": 10.0, "pos": [0.0, 0.0], "yaw": 0.0, "speed": 10.0}},  # dup t
            {"ego": {"sim_t": 9.5, "pos": [1.0, 0.0], "yaw": 0.0, "speed": 10.0}},   # backwards t
            {"ego": {"sim_t": 100.0, "pos": [2.0, 0.0], "yaw": 0.0, "speed": 10.0}}, # huge jump
            {"ego": {"sim_t": 100.5, "pos": [7.0, 0.0], "yaw": 0.0, "speed": 10.0}},
        ],
    ]:
        plan, mask = pl.extract_plan_labels(rows)
        assert plan.shape == (len(rows), pl.PLAN_STEPS, pl.PLAN_FEAT)
        assert mask.shape == (len(rows), pl.PLAN_STEPS)
        assert plan.dtype == np.float32 and mask.dtype == np.float32
        assert bool(np.isfinite(plan).all())
        assert bool(np.isfinite(mask).all())
        assert bool(((mask == 0.0) | (mask == 1.0)).all())
        if (mask < 0.5).any():
            assert bool((plan[mask < 0.5] == 0.0).all())

    # 15 s boundary / segment split / 10 s horizon truncation
    dt = 0.5
    n = 40  # 20 s total
    sim_t = np.arange(n, dtype=np.float64) * dt
    pos = np.column_stack([sim_t * 10.0, np.zeros(n)])
    yaw = np.zeros(n)
    speed = np.full(n, 10.0)
    # Segment changes at 15.0 s (index 30)
    segs = ["segA" if i < 30 else "segB" for i in range(n)]
    plan, mask = pl.extract_plan_labels_from_arrays(
        sim_t=sim_t, pos=pos, yaw=yaw, speed=speed, segment=segs
    )
    # At index 29 (t=14.5s, last frame of segA), only t_idx==0.0 can be valid (no bleed into segB!)
    assert mask[29, 0] == 1.0 and float(mask[29, 1:].sum()) == 0.0
    # At index 0 (t=0.0s), full 10.0s horizon fits inside segA (ends at 14.5s)
    assert float(mask[0].sum()) == float(pl.PLAN_STEPS)
    # At t_idx==0, x==0, y==0, yaw==0
    v0 = mask[:, 0] > 0.5
    assert bool(np.all(plan[v0, 0, :3] == 0.0))

    # attach_plan_targets with empty/mismatched/corrupted inputs
    res_empty = pl.attach_plan_targets([], [])
    assert res_empty == {"rows": 0, "attached": 0, "valid_steps": 0}
    target_rows: list[Any] = [{"i": 0, "sim_t": 0.0}, "bad-row"]
    res_unmatched = pl.attach_plan_targets([], target_rows)
    assert res_unmatched["attached"] == 0
    assert target_rows[0]["plan_mask"].shape == (pl.PLAN_STEPS,)
    assert float(target_rows[0]["plan_mask"].sum()) == 0.0

    if not _require_hypothesis_or_skip("plan_labels_arrays_hyp"):
        return

    val_st = st.one_of(
        st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
        st.sampled_from([0.0, -0.0, 1e-9, -150.0, 150.0, 1e40, -1e40, float("nan"), float("inf"), float("-inf")]),
    )

    @settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        n=st.integers(min_value=0, max_value=15),
        data=st.data(),
    )
    def _prop(n: int, data: Any) -> None:
        sim_t_l = data.draw(st.lists(val_st, min_size=n, max_size=n))
        pos_l = data.draw(st.lists(st.tuples(val_st, val_st), min_size=n, max_size=n))
        yaw_l = data.draw(st.lists(val_st, min_size=n, max_size=n))
        spd_l = data.draw(st.lists(val_st, min_size=n, max_size=n))
        pos_arr = np.asarray(pos_l, dtype=np.float64).reshape(n, 2)
        plan_h, mask_h = pl.extract_plan_labels_from_arrays(
            sim_t=np.asarray(sim_t_l, dtype=np.float64),
            pos=pos_arr,
            yaw=np.asarray(yaw_l, dtype=np.float64),
            speed=np.asarray(spd_l, dtype=np.float64),
        )
        assert plan_h.shape == (n, pl.PLAN_STEPS, pl.PLAN_FEAT)
        assert mask_h.shape == (n, pl.PLAN_STEPS)
        assert bool(np.isfinite(plan_h).all()), "non-finite plan from fuzzed arrays"
        assert bool(np.isfinite(mask_h).all()), "non-finite mask from fuzzed arrays"
        if (mask_h < 0.5).any():
            assert bool((plan_h[mask_h < 0.5] == 0.0).all())
        if (mask_h > 0.5).any():
            yaws = plan_h[mask_h > 0.5, 2]
            assert bool(np.all((yaws >= -math.pi - 1e-5) & (yaws <= math.pi + 1e-5)))

    _prop()


def test_plan_labels_lookahead_action_regression_and_fuzz() -> None:
    # Bug 3a regression: extreme finite plan values must not leak inf/nan with valid=1.0
    p_ov = np.zeros((pl.PLAN_STEPS, 4), dtype=np.float64)
    p_ov[5, 2] = 0.0
    p_ov[6, 2] = 1.0
    p_ov[5, 3] = 1e308
    p_ov[6, 3] = 1e308
    p_ov[7, 3] = -1e308
    p_ov[8, 3] = 1e308
    act = pl.extract_lookahead_action(p_ov, np.ones(pl.PLAN_STEPS))
    for k, v in act.items():
        assert math.isfinite(v), f"lookahead overflow leaked non-finite {k}={v!r}: {act}"
    assert act["valid_lat"] == 0.0 and act["valid_lon"] == 0.0
    assert act["a_lat"] == 0.0 and act["a_lon"] == 0.0 and act["curvature"] == 0.0

    # Bug 3b regression: malformed t_idxs must raise ValueError
    for bad_grid in (
        [0.0, 2.0, 0.2, 1.0],      # unsorted
        [0.0, 0.5, 0.5, 1.0],      # duplicate
        [-0.1, 0.5, 1.0, 2.0],     # negative
        [0.0, float("nan"), 1.0],  # non-finite
    ):
        raised = False
        try:
            pl.extract_lookahead_action(np.zeros((len(bad_grid), 4)), np.ones(len(bad_grid)), t_idxs=bad_grid)
        except ValueError:
            raised = True
        assert raised, f"extract_lookahead_action accepted bad t_idxs={bad_grid!r}"

    if not _require_hypothesis_or_skip("plan_labels_lookahead_hyp"):
        return

    @settings(max_examples=60, derandomize=True, deadline=None)
    @given(
        plan_arr=hnp.arrays(
            dtype=np.float64,
            shape=(pl.PLAN_STEPS, 4),
            elements=st.one_of(
                st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
                st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e308, -1e308]),
            ),
        ),
        mask_arr=hnp.arrays(
            dtype=np.float64,
            shape=(pl.PLAN_STEPS,),
            elements=st.sampled_from([0.0, 1.0, float("nan"), -1.0]),
        ),
        steer_la=st.one_of(
            st.floats(min_value=-1.0, max_value=15.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
        accel_la=st.one_of(
            st.floats(min_value=-1.0, max_value=15.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
    )
    def _prop(plan_arr: np.ndarray, mask_arr: np.ndarray, steer_la: float, accel_la: float) -> None:
        out = pl.extract_lookahead_action(
            plan_arr, mask_arr, steer_lookahead_s=steer_la, accel_lookahead_s=accel_la
        )
        for k, v in out.items():
            assert math.isfinite(v), f"non-finite {k}={v!r}"
        if out["valid_lat"] < 0.5:
            assert out["a_lat"] == 0.0 and out["curvature"] == 0.0
        if out["valid_lon"] < 0.5:
            assert out["a_lon"] == 0.0

    _prop()


# ============================================================================
# 2. SceneNet (all-heads) + cam_warp.py contracts & budget invariants
# ============================================================================

def test_cam_warp_pose_and_lut_invariants() -> None:
    # Invalid CamPose rejected
    for bad in (
        dict(yaw_deg=float("nan"), pitch_deg=0.0),
        dict(yaw_deg=0.0, pitch_deg=float("inf")),
        dict(yaw_deg=0.0, pitch_deg=0.0, fov_v_deg=0.0),
        dict(yaw_deg=0.0, pitch_deg=0.0, fov_v_deg=180.0),
        dict(yaw_deg=0.0, pitch_deg=0.0, fov_v_deg=-10.0),
    ):
        raised = False
        try:
            cw.CamPose(**bad)
        except ValueError:
            raised = True
        assert raised, f"CamPose accepted invalid {bad!r}"

    if not _require_hypothesis_or_skip("cam_warp_hyp"):
        return

    @settings(max_examples=50, derandomize=True, deadline=None)
    @given(
        yaw=st.floats(min_value=-360.0, max_value=360.0, allow_nan=False, allow_infinity=False),
        pitch=st.floats(min_value=-89.0, max_value=89.0, allow_nan=False, allow_infinity=False),
        roll=st.floats(min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False),
        fov=st.floats(min_value=1.0, max_value=175.0, allow_nan=False, allow_infinity=False),
    )
    def _prop(yaw: float, pitch: float, roll: float, fov: float) -> None:
        R = cw.camera_rotation_cam_to_veh(yaw, pitch, roll)
        assert R.shape == (3, 3) and bool(np.isfinite(R).all())
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-9
        K = cw.intrinsics_matrix(64, 48, fov)
        assert K.shape == (3, 3) and bool(np.isfinite(K).all()) and K[0, 0] > 0.0
        lut = cw.build_warp_lut(cw.CamPose(yaw, pitch, roll, fov), cw.CANONICAL_POSES["main"], 32, 24, 32, 24)
        assert lut.map1.shape == (24, 32, 2) and lut.map1.dtype == np.int16
        out = cw.warp_frame(np.full((24, 32, 3), 180, dtype=np.uint8), lut)
        assert out.shape == (24, 32, 3) and out.dtype == np.uint8

    _prop()


def test_cam_warp_corrupted_frames_and_channels() -> None:
    """Bug 5 regression: NaN float frames emit zero warnings; (H,W,1) expands to BGR (H,W,3); invalid ch rejected."""
    lut = cw.default_canonical_rig().get_lut("main", 64, 48, 64, 48)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        for img in (
            np.full((48, 64, 3), np.nan, dtype=np.float32),
            np.full((48, 64, 3), np.inf, dtype=np.float32),
            np.full((48, 64, 3), -np.inf, dtype=np.float32),
            np.zeros((48, 64), dtype=np.uint8),
            np.full((48, 64, 1), 128, dtype=np.uint8),
            np.full((48, 64, 4), 200, dtype=np.uint8),
            np.full((48, 64, 3), 255, dtype=np.uint8),
        ):
            out = cw.warp_frame(img, lut)
            assert out.shape == (48, 64, 3), f"expected (48, 64, 3), got {out.shape} for input {img.shape}"
            assert out.dtype == np.uint8
    cast_warns = [w for w in ws if "invalid value" in str(w.message).lower() or "cast" in str(w.message).lower()]
    assert not cast_warns, f"unexpected cast warnings: {[str(w.message) for w in cast_warns]}"

    # NaN frame must map deterministically to all zeros
    out_nan = cw.warp_frame(np.full((48, 64, 3), np.nan, dtype=np.float32), lut)
    assert int(out_nan.max()) == 0

    # +Inf float frame saturates to white (255), -Inf maps to black (0) (M16: posinf=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct_inf = cw._as_bgr_u8(np.array([[[np.inf, -np.inf, np.nan]]], dtype=np.float32))
        out_posinf = cw.warp_frame(np.full((48, 64, 3), np.inf, dtype=np.float32), lut)
        out_neginf = cw.warp_frame(np.full((48, 64, 3), -np.inf, dtype=np.float32), lut)
    assert direct_inf.tolist() == [[[255, 0, 0]]], f"_as_bgr_u8([+inf, -inf, nan]) = {direct_inf.tolist()}"
    assert int(out_posinf.max()) == 255, f"+Inf frame max = {int(out_posinf.max())}, expected 255"
    # Interior patch is fully in-bounds for the canonical main LUT, so it must be exactly 255
    interior_posinf = out_posinf[20:28, 28:36]
    assert int(interior_posinf.min()) == 255, f"+Inf interior patch min = {int(interior_posinf.min())}, expected 255"
    assert int(out_neginf.max()) == 0, f"-Inf frame max = {int(out_neginf.max())}, expected 0"

    # Invalid channel count or spatial mismatch must raise ValueError
    for bad_img in (
        np.zeros((48, 64, 2), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.zeros((48,), dtype=np.uint8),
    ):
        raised = False
        try:
            cw.warp_frame(bad_img, lut)
        except ValueError:
            raised = True
        assert raised, f"warp_frame accepted invalid shape {bad_img.shape}"


def _all_pred_finite(pred: Any) -> bool:
    for k, v in vars(pred).items():
        if v is not None and torch.is_tensor(v):
            if not bool(torch.isfinite(v).all()):
                return False
    return True


def test_scenenet_all_heads_dropped_and_extreme_cameras() -> None:
    torch.manual_seed(42)
    net = SceneNet(
        scale=0.25,
        sector_tokens="4x2",
        plan_head=True,
        laplace_uncert=True,
        lead_forecast=True,
        stem_channels=(8, 16, 32, 64),
        gru_hidden=64,
    )
    net.eval()
    st0 = net.initial_state(batch=1)
    warp_rig = cw.default_canonical_rig()

    camera_cases = [
        ("all_dropped_empty", {}),
        ("all_none", {c: None for c in STRIP_ORDER}),
        ("single_main_black", {"main": np.zeros((480, 640, 3), dtype=np.uint8)}),
        ("single_main_sat", {"main": np.full((480, 640, 3), 255, dtype=np.uint8)}),
        ("odd_sizes", {
            "main": np.full((17, 31, 3), 80, dtype=np.uint8),
            "wide": np.full((5, 7, 3), 200, dtype=np.uint8),
            "rear": np.full((13, 19, 3), 42, dtype=np.uint8),
        }),
    ]
    import cv2

    for name, frames in camera_cases:
        strip_full = compose_strip(frames, warp_rig=warp_rig)
        assert strip_full.dtype == np.uint8 and strip_full.ndim == 3 and strip_full.shape[2] == 3
        strip = cv2.resize(strip_full, (net.canvas_w, net.canvas_h), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            pred, st1 = net(strip, 0.1, st0)
        assert _all_pred_finite(pred), f"non-finite SceneNet output on {name}"
        assert bool(torch.isfinite(st1.h).all()), f"non-finite GRU hidden on {name}"
        assert pred.plan_traj is not None and tuple(pred.plan_traj.shape) == (pl.PLAN_STEPS, pl.PLAN_FEAT)
        assert pred.plan_action is not None and tuple(pred.plan_action.shape) == (2,)
        assert pred.lanes_scale is not None and pred.lead_prob is not None

    # Float32 [0, 1] batch=2 input
    strip_f32 = torch.full((2, 3, net.canvas_h, net.canvas_w), 0.5, dtype=torch.float32)
    st_b2 = net.initial_state(batch=2)
    with torch.no_grad():
        pred_b2, st_b2_next = net.forward_batch(strip_f32, torch.tensor([0.1, 0.2]), st_b2)
    assert _all_pred_finite(pred_b2)
    assert tuple(pred_b2.plan_traj.shape) == (2, pl.PLAN_STEPS, pl.PLAN_FEAT)
    assert bool(torch.isfinite(st_b2_next.h).all())


def test_scenenet_15s_temporal_window_and_state_reset() -> None:
    torch.manual_seed(7)
    # Use compact stem at scale=0.25 for fast CPU stepping across 15s+ boundary & ring wrap-around
    net = SceneNet(
        scale=0.25,
        sector_tokens="2x2",
        plan_head=True,
        laplace_uncert=True,
        lead_forecast=True,
        stem_channels=(8, 16, 32, 64),
        gru_hidden=64,
    )
    net.eval()
    h, w = net.canvas_h, net.canvas_w
    rng = np.random.default_rng(123)
    ticks = 6  # 6 * 3.0s = 18s > 15s temporal boundary (crosses RESIDUAL_S)
    dts = [3.0] * ticks
    strips_np = rng.integers(0, 256, size=(1, ticks, h, w, 3), dtype=np.uint8)

    # Sequential stepping via forward_batch
    st_seq = net.initial_state(batch=1)
    seq_plans = []
    with torch.no_grad():
        for t in range(ticks):
            p, st_seq = net.forward_batch(strips_np[:, t], [dts[t]], st_seq)
            assert _all_pred_finite(p)
            seq_plans.append(p.plan_traj)
    seq_plan_all = torch.cat(seq_plans, dim=0)

    # Windowed forward_window must match sequential forward_batch in eval mode
    st_win0 = net.initial_state(batch=1)
    with torch.no_grad():
        p_win, st_win_end, _ = net.forward_window(strips_np, [dts], st_win0)
    assert _all_pred_finite(p_win)
    assert torch.allclose(seq_plan_all, p_win.plan_traj, atol=1e-4, rtol=1e-4)
    assert torch.allclose(st_seq.h, st_win_end.h, atol=1e-4, rtol=1e-4)
    assert torch.allclose(st_seq.mask, st_win_end.mask, atol=1e-5)

    # State reset reproduces exact initial output
    with torch.no_grad():
        p_a, _ = net(strips_np[0, 0], 0.1, net.initial_state(batch=1))
        p_b, _ = net(strips_np[0, 0], 0.1, net.initial_state(batch=1))
    assert torch.equal(p_a.plan_traj, p_b.plan_traj)

    # Extreme dt: 0.0 and > RESIDUAL_S (residual ring expires old tokens)
    with torch.no_grad():
        p_zero, st_z = net(strips_np[0, 0], 0.0, st_seq)
        p_big, st_big = net(strips_np[0, 0], float(RESIDUAL_S) + 20.0, st_seq)
    assert _all_pred_finite(p_zero) and _all_pred_finite(p_big)
    assert float(st_big.mask[0, -1]) == 0.0
    assert bool((st_big.mask[0, :-1] > float(RESIDUAL_S)).all())


def test_scenenet_default_off_parity() -> None:
    net = SceneNet(scale=0.25, stem_channels=(8, 16, 32, 64), gru_hidden=64)
    assert not net.sector_tokens
    assert not net.plan_head
    assert not net.laplace_uncert
    assert not net.lead_forecast
    st0 = net.initial_state(batch=1)
    strip = np.zeros((net.canvas_h, net.canvas_w, 3), dtype=np.uint8)
    with torch.no_grad():
        pred, _ = net(strip, 0.1, st0)
    assert pred.plan_traj is None
    assert pred.plan_action is None
    assert pred.plan_curvature is None
    assert pred.lanes_scale is None
    assert pred.lead_prob is None
    assert _all_pred_finite(pred)


def test_scenenet_vram_and_rss_budget() -> None:
    """Estimate FP32 live VRAM (weights + activations + grads) <= 4.0 GB and peak RSS <= 12.0 GB."""
    net = SceneNet(
        sector_tokens="4x2",
        plan_head=True,
        laplace_uncert=True,
        lead_forecast=True,
    )
    net.eval()
    param_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in net.buffers())

    act_bytes = [0]
    hooks = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        if torch.is_tensor(out):
            act_bytes[0] += out.numel() * out.element_size()
        elif isinstance(out, (tuple, list)):
            for o in out:
                if torch.is_tensor(o):
                    act_bytes[0] += o.numel() * o.element_size()

    for m in net.modules():
        hooks.append(m.register_forward_hook(_hook))
    try:
        strip = torch.zeros((1, 3, net.canvas_h, net.canvas_w), dtype=torch.float32)
        with torch.no_grad():
            pred, _ = net.forward_batch(strip, torch.tensor([0.1]), net.initial_state(batch=1))
        assert _all_pred_finite(pred)
    finally:
        for h in hooks:
            h.remove()

    # Conservative live fp32 estimate: weights + buffers + 2x activations (fwd+bwd) + optimizer slack
    est_vram_gb = (param_bytes * 4 + buf_bytes + act_bytes[0] * 2) / float(1024 ** 3)
    rss_gb = _peak_rss_gb()
    print(
        f"[budget] params={param_bytes / 1e6:.2f}MB acts={act_bytes[0] / 1e6:.2f}MB "
        f"est_vram={est_vram_gb:.3f}GB (limit {VRAM_BUDGET_GB:.1f}GB) "
        f"peak_rss={rss_gb:.3f}GB (limit {RSS_BUDGET_GB:.1f}GB)"
    )
    assert est_vram_gb <= VRAM_BUDGET_GB, f"est VRAM {est_vram_gb:.3f}GB > {VRAM_BUDGET_GB}GB"
    assert rss_gb <= RSS_BUDGET_GB, f"peak RSS {rss_gb:.3f}GB > {RSS_BUDGET_GB}GB"


# ============================================================================
# 3. rv_support_mask.py (#385) invariants & adversarial fuzzing
# ============================================================================

def test_rv_support_mask_edge_cases_and_contracts() -> None:
    # Empty, all-NaN, all-Inf, all-negative, uint16 zero, uint16 saturated
    for name, arr, expect_empty in [
        ("empty_0x0", np.zeros((0, 0), dtype=np.float32), True),
        ("empty_0x8", np.zeros((0, 8), dtype=np.float32), True),
        ("all_nan", np.full((16, 16), np.nan, dtype=np.float32), True),
        ("all_pos_inf", np.full((16, 16), np.inf, dtype=np.float32), True),
        ("all_neg_inf", np.full((16, 16), -np.inf, dtype=np.float32), True),
        ("all_neg", np.full((16, 16), -3.5, dtype=np.float32), True),
        ("uint16_zero", np.zeros((16, 16), dtype=np.uint16), True),
        ("uint16_sat", np.full((16, 16), 65535, dtype=np.uint16), False),
    ]:
        fv = rv.frame_validity(arr)
        sm = rv.depth_support(arr)
        assert sm.confidence.dtype == np.float32
        assert bool(np.isfinite(sm.confidence).all()), f"non-finite confidence on {name}"
        if sm.confidence.size:
            assert float(sm.confidence.min()) >= 0.0 and float(sm.confidence.max()) <= 1.0
        assert fv.flags["empty_depth"] is expect_empty, f"{name}: {fv.flags}"
        if expect_empty:
            assert not fv.is_valid
        else:
            assert fv.is_valid
        # JSON round-trip
        parsed = json.loads(fv.to_json())
        assert set(parsed["flags"].keys()) == set(rv.VALIDITY_FLAGS)

    # SPECTRA no_depth (255) fallback contract + monotonic filled decay
    d = np.full((20, 20), 10.0, dtype=np.float32)
    sup = np.full((20, 20), rv.SUPPORT_NO_DEPTH, dtype=np.uint8)
    sup[10, 10] = rv.SUPPORT_MEASURED
    sup[10, 11] = 1
    sup[10, 12] = 10
    sup[10, 13] = rv.SUPPORT_FILLED_MAX
    sm = rv.depth_support(d, support=sup)
    assert sm.observed_mask[10, 10] and not sm.filled_mask[10, 10]
    assert sm.filled_mask[10, 11] and sm.filled_mask[10, 12] and sm.filled_mask[10, 13]
    assert not sm.valid_mask[0, 0] and sm.confidence[0, 0] == 0.0
    assert sm.confidence[10, 10] > sm.confidence[10, 11] > sm.confidence[10, 12] > sm.confidence[10, 13] > 0.0
    assert sm.confidence[10, 11] <= rv.FILLED_CONF_MAX + 1e-6

    # Both support and sparse -> ValueError; shape mismatch -> ValueError; non-2D -> ValueError
    for fn in (
        lambda: rv.depth_support(d, support=sup, sparse=d),
        lambda: rv.depth_support(d, support=np.zeros((4, 4), dtype=np.uint8)),
        lambda: rv.depth_support(np.ones((4, 4, 3), dtype=np.float32)),
        lambda: rv.dilate_mask(np.ones((4, 4), dtype=bool), -1),
    ):
        raised = False
        try:
            fn()
        except ValueError:
            raised = True
        assert raised

    # Sparse all-invalid fallback: every valid depth pixel becomes filled with finite >0 confidence
    sm_sp = rv.depth_support(d, sparse=np.zeros_like(d))
    assert int(sm_sp.observed_mask.sum()) == 0
    assert int(sm_sp.filled_mask.sum()) == d.size
    assert bool(np.isfinite(sm_sp.confidence).all()) and float(sm_sp.confidence.min()) > 0.0


def test_rv_support_mask_hypothesis_fuzz() -> None:
    if not _require_hypothesis_or_skip("rv_support_mask_hyp"):
        return

    @settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        h=st.integers(min_value=1, max_value=16),
        w=st.integers(min_value=1, max_value=16),
        border_px=st.integers(min_value=0, max_value=6),
        zero_inv=st.booleans(),
        dilate_px=st.integers(min_value=0, max_value=3),
        data=st.data(),
    )
    def _prop(h: int, w: int, border_px: int, zero_inv: bool, dilate_px: int, data: Any) -> None:
        depth = data.draw(
            hnp.arrays(
                dtype=np.float32,
                shape=(h, w),
                elements=st.one_of(
                    st.floats(min_value=-10.0, max_value=100.0, allow_nan=False, allow_infinity=False),
                    st.sampled_from([0.0, -0.0, 1.0, 65535.0, float("nan"), float("inf"), float("-inf")]),
                ),
            )
        )
        sup = data.draw(
            hnp.arrays(
                dtype=np.uint8,
                shape=(h, w),
                elements=st.sampled_from([0, 1, 5, 50, 254, 255]),
            )
        )
        sm1 = rv.depth_support(depth, support=sup, zero_is_invalid=zero_inv, border_px=border_px)
        sm2 = rv.depth_support(depth, support=sup, zero_is_invalid=zero_inv, border_px=border_px)
        # Determinism
        assert np.array_equal(sm1.confidence, sm2.confidence)
        assert np.array_equal(sm1.valid_mask, sm2.valid_mask)
        # Mask algebra & range invariants
        assert sm1.confidence.dtype == np.float32
        assert bool(np.isfinite(sm1.confidence).all())
        assert float(sm1.confidence.min()) >= 0.0 and float(sm1.confidence.max()) <= 1.0
        assert not bool((sm1.observed_mask & sm1.filled_mask).any())
        assert np.array_equal(sm1.valid_mask, sm1.observed_mask | sm1.filled_mask)
        assert bool((sm1.confidence[~sm1.valid_mask] == 0.0).all())
        if sm1.valid_mask.any():
            assert bool((sm1.confidence[sm1.valid_mask] > 0.0).all())
        assert bool((sm1.fill_distance_px[sm1.observed_mask] == 0.0).all())
        assert bool(np.isinf(sm1.fill_distance_px[~sm1.valid_mask]).all())
        assert not bool((sm1.valid_mask & (sup == rv.SUPPORT_NO_DEPTH)).any())

        # Static/moving split & static_keep_mask invariants
        boxes = [[float("nan"), 0.0, 5.0, 5.0], [-1e6, -1e6, 1.0, 1.0], [w + 5.0, h + 5.0, 2.0, 2.0]]
        sp = rv.static_moving_split(
            depth, boxes=boxes, dilate_px=dilate_px, valid=sm1.valid_mask, zero_is_invalid=zero_inv
        )
        assert not bool((sp.static_mask & sp.moving_mask).any())
        assert bool((sp.static_mask <= sp.valid_mask).all())
        keep0, diag = rv.static_keep_mask(
            depth, support=sup, boxes=boxes, moving_dilate_px=dilate_px, min_support=0.0,
            zero_is_invalid=zero_inv, border_px=border_px,
        )
        keep_hi, _ = rv.static_keep_mask(
            depth, support=sup, boxes=boxes, moving_dilate_px=dilate_px, min_support=0.6,
            zero_is_invalid=zero_inv, border_px=border_px,
        )
        assert bool((keep_hi <= keep0).all())
        assert bool((keep0 <= sm1.valid_mask).all())
        assert isinstance(diag.to_dict()["is_valid"], bool)

    _prop()


# ============================================================================
# 4. Real BeamNG clip015 + gt_eval_only verification
# ============================================================================

def test_real_clip015_and_gt_eval_only() -> None:
    if not CLIP015_DIR.is_dir():
        skip_check("real_clip015", f"{CLIP015_DIR} not present on this host")
        return

    import cv2

    # 4a. Real state.jsonl -> plan_labels + lookahead actions
    state_path = CLIP015_DIR / "state.jsonl"
    rows = [json.loads(line) for line in state_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) > 20, f"expected >20 rows in clip015/state.jsonl, got {len(rows)}"
    plan, mask = pl.extract_plan_labels(rows)
    assert plan.shape == (len(rows), pl.PLAN_STEPS, pl.PLAN_FEAT)
    assert bool(np.isfinite(plan).all()) and bool(np.isfinite(mask).all())
    valid_steps = int((mask > 0.5).sum())
    assert valid_steps > 1000, f"expected >1000 valid plan steps on clip015, got {valid_steps}"
    act0 = pl.extract_lookahead_action(plan[0], mask[0])
    assert all(math.isfinite(v) for v in act0.values())
    assert act0["valid_lat"] == 1.0 and act0["valid_lon"] == 1.0

    # 4b. Real 8-camera PNGs -> CanonicalWarpRig -> compose_strip -> SceneNet all-heads
    frames: dict[str, np.ndarray] = {}
    for cid in STRIP_ORDER:
        cam_dir = CLIP015_DIR / "raw" / cid / "000"
        pngs = sorted(cam_dir.glob("*.png")) if cam_dir.is_dir() else []
        if pngs:
            img = cv2.imread(str(pngs[0]), cv2.IMREAD_COLOR)
            if img is not None:
                frames[cid] = img
    assert len(frames) == len(STRIP_ORDER), f"expected 8 cams in clip015/raw, got {len(frames)}"
    warp_rig = cw.default_canonical_rig()
    strip = compose_strip(frames, warp_rig=warp_rig)
    net = SceneNet(sector_tokens="4x2", plan_head=True, laplace_uncert=True, lead_forecast=True)
    net.eval()
    with torch.no_grad():
        pred, st1 = net(strip, 0.05, net.initial_state(batch=1))
    assert _all_pred_finite(pred) and bool(torch.isfinite(st1.h).all())

    # 4c. Real gt_eval_only depth PNGs -> rv_support_mask (+ corrupted copy)
    depth_checked = 0
    if GT_EVAL_DIR.is_dir():
        d_files = sorted((GT_EVAL_DIR / "main_depth" / "000").glob("*.png"))[:5]
        for df in d_files:
            d_u16 = cv2.imread(str(df), cv2.IMREAD_UNCHANGED)
            assert d_u16 is not None and d_u16.ndim == 2
            fv = rv.frame_validity(d_u16)
            assert fv.is_valid and fv.valid_frac > 0.5
            # Corrupt half the frame with NaN / no-depth
            d_corrupt = d_u16.astype(np.float32)
            d_corrupt[: d_corrupt.shape[0] // 2, :] = np.nan
            sm_c = rv.depth_support(d_corrupt)
            assert bool(np.isfinite(sm_c.confidence).all())
            assert not bool(sm_c.valid_mask[: d_corrupt.shape[0] // 2, :].any())
            depth_checked += 1
    else:
        skip_check("real_gt_eval_only", f"{GT_EVAL_DIR} not present on this host")

    print(
        f"[clip015] rows={len(rows)} valid_plan_steps={valid_steps} "
        f"cams={len(frames)} depth_checked={depth_checked} "
        f"a_lat0={act0['a_lat']:.3f} a_lon0={act0['a_lon']:.3f}"
    )


def main() -> None:
    t0 = time.monotonic()
    tests = [
        test_plan_labels_wrap_yaw_properties,
        test_plan_labels_curvature_guards_and_roundtrip,
        test_plan_labels_ego_frame_invariance,
        test_plan_labels_float32_overflow_regression,
        test_plan_labels_adversarial_rows_and_fuzz,
        test_plan_labels_lookahead_action_regression_and_fuzz,
        test_cam_warp_pose_and_lut_invariants,
        test_cam_warp_corrupted_frames_and_channels,
        test_scenenet_all_heads_dropped_and_extreme_cameras,
        test_scenenet_15s_temporal_window_and_state_reset,
        test_scenenet_default_off_parity,
        test_scenenet_vram_and_rss_budget,
        test_rv_support_mask_edge_cases_and_contracts,
        test_rv_support_mask_hypothesis_fuzz,
        test_real_clip015_and_gt_eval_only,
    ]
    for fn in tests:
        fn()
    elapsed = time.monotonic() - t0
    print(f"test_rl_contract_fuzz: {len(tests)}/{len(tests)} OK ({elapsed:.2f}s)")


if __name__ == "__main__":
    main()
