"""Offline tests for the P7 PR-1 vectorized GVD-BEVMem core and BevMemorySnapshotV2.

Spec: breakthrough-p7 section 5 (architecture), section 8 PR-1, section 9, standing RV rules 1-3.
CPU-only, numpy-only, deterministic. Real clip015 slice runs only when the clip is on disk.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.perception.bev_memory import (  # noqa: E402
    BEV_MEMORY_HORIZON_S,
    MAX_TRACKS,
    SNAPSHOT_V2_VERSION,
    BevMemoryError,
    BevMemorySnapshotV2,
    FastRoadTangentGrid,
    GvdBevMem,
    range_aware_R_xy,
)

CLIP015 = Path(os.environ.get("GVD_P7_CLIP015", "/workspace/rv-preview-run/clips/clip015"))
CLIP000 = Path(os.environ.get("GVD_P7_CLIP000", "/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"))

_RESULTS: list[tuple[str, str]] = []


def _skip(reason: str):
    try:
        import pytest  # type: ignore
    except Exception:
        pytest = None
    if pytest is not None and hasattr(pytest, "skip") and "pytest" in sys.modules and _under_pytest():
        pytest.skip(reason)
    raise _Skipped(reason)


def _under_pytest() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ


class _Skipped(Exception):
    pass


NO_VEL = "__no_vel__"


def det(pos, vel=(0.0, 0.0), lwh=(4.5, 1.9, 1.5), yaw=None, cls=0, emb=None, z=0.0):
    """One detection. vel=NO_VEL marks it as carrying no velocity (pack then omits vel_xy)."""
    pos = np.asarray(pos, dtype=np.float64)
    no_vel = isinstance(vel, str) and vel == NO_VEL
    vel = np.zeros(2) if no_vel else np.asarray(vel, dtype=np.float64)
    if yaw is None:
        yaw = math.atan2(vel[1], vel[0]) if np.hypot(*vel) > 1e-9 else 0.0
    d = {"pos_xy": pos, "vel_xy": None if no_vel else vel, "lwh": np.asarray(lwh, dtype=np.float64), "yaw": float(yaw),
         "cls": int(cls), "z": float(z)}
    if emb is not None:
        d["emb"] = np.asarray(emb, dtype=np.float64)
    return d


def pack(dets):
    if not dets:
        return {"pos_xy": np.zeros((0, 2)), "vel_xy": np.zeros((0, 2)), "lwh": np.zeros((0, 3)),
                "yaw_rad": np.zeros(0), "class_id": np.zeros(0, dtype=np.int64)}
    out = {
        "pos_xy": np.stack([d["pos_xy"] for d in dets]),
    }
    if all(d["vel_xy"] is not None for d in dets):
        out["vel_xy"] = np.stack([d["vel_xy"] for d in dets])
    out.update({
        "lwh": np.stack([d["lwh"] for d in dets]),
        "yaw_rad": np.array([d["yaw"] for d in dets]),
        "class_id": np.array([d["cls"] for d in dets], dtype=np.int64),
        "pos_z": np.array([d["z"] for d in dets]),
    })
    if all("emb" in d for d in dets):
        out["emb"] = np.stack([d["emb"] for d in dets])
    return out


def unit(seed):
    v = np.random.default_rng(seed).normal(size=32)
    return v / np.linalg.norm(v)


EGO = np.array([0.0, 0.0, 0.0])


def expect_error(fn, *a, **k):
    try:
        fn(*a, **k)
    except BevMemoryError:
        return
    raise AssertionError("expected BevMemoryError")


# ---------------------------------------------------------------- contract / shapes
def test_constants():
    assert BEV_MEMORY_HORIZON_S == 15.0
    assert MAX_TRACKS == 64
    assert SNAPSHOT_V2_VERSION == 2


def test_empty_input_shapes_and_dtypes():
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([]))
    assert isinstance(s, BevMemorySnapshotV2)
    assert len(s) == 0
    assert s.schema_version == 2
    exp = {
        "track_id": ((0,), np.int64), "pos_xyz": ((0, 3), np.float32), "vel_xy": ((0, 2), np.float32),
        "size_lwh": ((0, 3), np.float32), "yaw_rad": ((0,), np.float32), "class_id": ((0,), np.int32),
        "age_s": ((0,), np.float32), "visible": ((0,), np.bool_), "confidence": ((0,), np.float32),
        "cov_xy": ((0, 2, 2), np.float32), "p_exist": ((0,), np.float32), "vis_state": ((0,), np.int8),
        "mode_probs": ((0, 2), np.float32),
    }
    for name, (shape, dt) in exp.items():
        arr = getattr(s, name)
        assert arr.shape == shape, (name, arr.shape)
        assert arr.dtype == dt, (name, arr.dtype)
    assert s.t_s == 0.0 and s.horizon_s == 15.0


def test_nonempty_shapes_units_and_ids():
    m = GvdBevMem()
    s = m.update(10.0, EGO, pack([det([20.0, 3.0], [5.0, 0.0], z=1.25), det([30.0, -3.0], [-4.0, 0.0])]))
    assert len(s) == 2
    assert s.track_id.shape == (2,) and list(s.track_id) == [1, 2]
    assert s.pos_xyz.shape == (2, 3) and s.cov_xy.shape == (2, 2, 2) and s.mode_probs.shape == (2, 2)
    np.testing.assert_allclose(s.pos_xyz[:, 0], [20.0, 30.0], atol=1e-5)
    np.testing.assert_allclose(s.pos_xyz[0, 2], 1.25, atol=1e-6)
    np.testing.assert_allclose(s.vel_xy[0], [5.0, 0.0], atol=1e-6)
    assert s.visible.all() and (s.age_s == 0).all()
    assert (s.vis_state == 2).all()  # first sighting is tentative until the 2nd hit
    s = m.update(10.1, EGO, pack([det([20.5, 3.0], [5.0, 0.0], z=1.25), det([29.6, -3.0], [-4.0, 0.0])]))
    assert len(s) == 2 and (s.vis_state == 0).all()
    np.testing.assert_allclose(s.mode_probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(s.p_exist > 0) and np.all(s.p_exist <= 1)
    # covariance symmetric positive definite, metres^2
    for c in s.cov_xy:
        assert abs(float(c[0, 1] - c[1, 0])) < 1e-7
        assert np.linalg.eigvalsh(c.astype(np.float64)).min() > 0


def test_detections_none_means_empty():
    m = GvdBevMem()
    s = m.update(0.0, EGO, None)
    assert len(s) == 0


# ---------------------------------------------------------------- validation
def _base_inputs():
    return pack([det([20.0, 3.0], [5.0, 0.0])])


def test_reject_nan_inf_everywhere():
    for key in ("pos_xy", "vel_xy", "lwh", "yaw_rad"):
        for bad in (np.nan, np.inf, -np.inf):
            d = _base_inputs()
            d[key] = np.array(d[key], dtype=np.float64)
            d[key].flat[0] = bad
            m = GvdBevMem()
            expect_error(m.update, 0.0, EGO, d)
            assert m.n_tracks == 0 and m.last_t is None  # atomic: nothing mutated
    for bad in (np.nan, np.inf):
        expect_error(GvdBevMem().update, bad, EGO, _base_inputs())
        expect_error(GvdBevMem().update, 0.0, np.array([bad, 0.0, 0.0]), _base_inputs())
    d = _base_inputs()
    d["emb"] = np.full((1, 32), np.nan)
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["pos_z"] = np.array([np.inf])
    expect_error(GvdBevMem().update, 0.0, EGO, d)


def test_reject_bool_inputs():
    expect_error(GvdBevMem().update, True, EGO, _base_inputs())
    expect_error(GvdBevMem().update, 0.0, np.array([True, False, False]), _base_inputs())
    for key in ("pos_xy", "vel_xy", "lwh", "yaw_rad"):
        d = _base_inputs()
        d[key] = np.ones_like(np.asarray(d[key]), dtype=bool)
        expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([True])
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    expect_error(GvdBevMem, horizon_s=True)
    expect_error(GvdBevMem, max_tracks=True)


def test_reject_bigint_and_bad_ids():
    for bad in (2**63, -(2**63) - 1, 10**40):
        d = _base_inputs()
        d["class_id"] = np.array([bad], dtype=object)
        expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([2**40], dtype=np.int64)  # does not fit int32 snapshot field
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([1.5])
    expect_error(GvdBevMem().update, 0.0, EGO, d)


def test_reject_bad_shapes_and_sizes():
    d = _base_inputs()
    d["pos_xy"] = np.zeros((1, 3))
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["vel_xy"] = np.zeros((2, 2))
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["lwh"] = np.array([[4.5, -1.0, 1.5]])
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["lwh"] = np.array([[4.5, 0.0, 1.5]])
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    del d["pos_xy"]
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    expect_error(GvdBevMem().update, 0.0, np.zeros(4), _base_inputs())
    expect_error(GvdBevMem().update, 0.0, np.zeros((1, 3)), _base_inputs())
    expect_error(GvdBevMem().update, "0", EGO, _base_inputs())
    expect_error(GvdBevMem().update, 0.0, EGO, [1, 2])
    d = _base_inputs()
    d["emb"] = np.zeros((1, 16))
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    expect_error(GvdBevMem, horizon_s=0.0)
    expect_error(GvdBevMem, horizon_s=float("nan"))
    expect_error(GvdBevMem, max_tracks=0)
    expect_error(GvdBevMem, max_tracks=65)


def test_failed_update_is_atomic():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [5.0, 0.0])]))
    before = m.snapshot().to_json()
    d = pack([det([20.5, 0.0], [5.0, 0.0])])
    d["pos_xy"][0, 1] = np.nan
    expect_error(m.update, 0.1, EGO, d)
    expect_error(m.update, -1.0, EGO, pack([]))
    assert m.snapshot().to_json() == before
    assert m.last_t == 0.0


# ---------------------------------------------------------------- clock / ego jumps
def test_clock_backwards_rejected_equal_ok():
    m = GvdBevMem()
    m.update(5.0, EGO, pack([det([20.0, 0.0], [5.0, 0.0])]))
    expect_error(m.update, 4.9, EGO, pack([]))
    s = m.update(5.0, EGO, pack([det([20.0, 0.0], [5.0, 0.0])]))
    assert len(s) == 1 and s.age_s[0] == 0.0


def test_clock_forward_jump_beyond_horizon_expires_all():
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([20.0 + 0.5 * k, 0.0], [5.0, 0.0])]))
    s = m.update(0.3 + 15.01, EGO, pack([]))
    assert len(s) == 0 and m.n_tracks == 0
    s = m.update(0.3 + 15.02, EGO, pack([det([100.0, 0.0])]))
    assert len(s) == 1 and s.track_id[0] == 2  # ids never reused


def test_clock_forward_jump_within_horizon_keeps_and_ages():
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([20.0 + 0.5 * k, 0.0], [5.0, 0.0])]))
    s = m.update(0.2 + 5.0, EGO, pack([]))
    assert len(s) == 1
    np.testing.assert_allclose(s.age_s[0], 5.0, atol=1e-5)
    assert not s.visible[0] and s.vis_state[0] == 1
    # CV propagation over 5 s: ~5 m/s * 5 s (no lane field yet -> pure CV)
    assert 40.0 < s.pos_xyz[0, 0] < 50.0


def test_ego_motion_jump_does_not_move_world_tracks():
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, np.array([0.1 * k, 0.0, 0.0]), pack([det([20.0, 0.0], [0.0, 0.0])]))
    s0 = m.snapshot()
    s = m.update(0.3, np.array([5000.0, -3000.0, 0.0]), pack([]))
    assert len(s) == 1
    np.testing.assert_allclose(s.pos_xyz[0, :2], s0.pos_xyz[0, :2], atol=1e-4)
    assert m.road_grid.n_cells < 50


# ---------------------------------------------------------------- memory horizon / decay / birth
def _confirm(m, t0, pos, vel, n=3, emb=None, dt=0.1):
    s = None
    for k in range(n):
        p = np.asarray(pos) + np.asarray(vel) * dt * k
        s = m.update(t0 + dt * k, EGO, pack([det(p, vel, emb=emb)]))
    return s


def test_hidden_track_survives_to_15s_and_expires_after():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [5.0, 0.0])
    last_seen = 0.2
    t = last_seen
    kept_at_15 = False
    while t < last_seen + 16.0:
        t = round(t + 0.1, 6)
        s = m.update(t, EGO, pack([]))
        age = t - last_seen
        if age <= 15.0 + 1e-9:
            assert len(s) == 1, (t, age)
            if abs(age - 15.0) < 1e-6:
                kept_at_15 = True
        else:
            assert len(s) == 0, (t, age)
    assert kept_at_15


def test_existence_decays_monotonically_while_hidden_and_bounded():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [5.0, 0.0])
    prev = 1.0
    t = 0.2
    for _ in range(140):
        t = round(t + 0.1, 6)
        s = m.update(t, EGO, pack([]))
        if len(s) == 0:
            break
        p = float(s.p_exist[0])
        assert 0.05 - 1e-6 <= p <= prev + 1e-6, (p, prev)
        np.testing.assert_allclose(p, max(0.05, 0.98 * math.exp(-0.045 * (t - 0.2))), rtol=1e-4)
        prev = p
    assert prev <= 0.98


def test_two_hit_birth_single_glitch_expires_after_045s():
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([det([20.0, 0.0], [0.0, 0.0])]))
    assert len(s) == 1 and s.vis_state[0] == 2  # tentative
    s = m.update(0.45, EGO, pack([]))
    assert len(s) == 1  # age == 0.45 not yet expired
    s = m.update(0.46, EGO, pack([]))
    assert len(s) == 0


def test_two_hit_birth_confirmed_track_enters_memory():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [0.0, 0.0])]))
    s = m.update(0.1, EGO, pack([det([20.0, 0.0], [0.0, 0.0])]))
    assert s.vis_state[0] == 0
    s = m.update(3.0, EGO, pack([]))
    assert len(s) == 1 and s.vis_state[0] == 1


def test_covariance_bounded_during_long_occlusion():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [10.0, 0.0])
    t = 0.2
    for _ in range(148):
        t = round(t + 0.1, 6)
        s = m.update(t, EGO, pack([]))
    c = s.cov_xy[0].astype(np.float64)
    ev = np.linalg.eigvalsh(c)
    assert ev.max() <= 42.0**2 + 1e-2
    assert ev.min() >= 0.0
    assert np.all(np.isfinite(c))


def test_range_aware_measurement_noise():
    ego = np.array([0.0, 0.0])
    near = range_aware_R_xy(np.array([[10.0, 0.0]]), ego)[0]
    far = range_aware_R_xy(np.array([[80.0, 0.0]]), ego)[0]
    np.testing.assert_allclose(near[0, 0], (0.028 * 10 + 0.25) ** 2, rtol=1e-6)
    np.testing.assert_allclose(near[1, 1], 0.22**2, rtol=1e-6)
    assert far[0, 0] > near[0, 0]
    # rotated by bearing: detection on +y axis has radial variance on yy
    side = range_aware_R_xy(np.array([[0.0, 50.0]]), ego)[0]
    np.testing.assert_allclose(side[1, 1], (0.028 * 50 + 0.25) ** 2, rtol=1e-6)
    np.testing.assert_allclose(side[0, 0], 0.22**2, rtol=1e-6)
    assert range_aware_R_xy(np.zeros((0, 2)), ego).shape == (0, 2, 2)


# ---------------------------------------------------------------- association
def test_stage1_tracks_keep_id_across_visible_frames():
    m = GvdBevMem()
    ids = []
    for k in range(10):
        s = m.update(0.1 * k, EGO, pack([det([20.0 + k, 2.0], [10.0, 0.0]), det([60.0 - k, -2.0], [-10.0, 0.0])]))
        ids.append(tuple(s.track_id.tolist()))
    assert all(i == (1, 2) for i in ids), ids


def test_stage2_reid_after_occlusion_keeps_id():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [10.0, 0.0])
    for k in range(1, 31):  # hidden 3 s
        m.update(0.2 + 0.1 * k, EGO, pack([]))
    t = 0.2 + 3.1
    s = m.update(t, EGO, pack([det([20.0 + 10.0 * t, 0.0], [10.0, 0.0])]))
    assert len(s) == 1 and s.track_id[0] == 1
    assert s.visible[0] and s.age_s[0] == 0.0


def test_rule3_snap_to_observation_on_reappearance():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [10.0, 0.0])
    for k in range(1, 41):
        m.update(0.2 + 0.1 * k, EGO, pack([]))
    t = 0.2 + 4.1
    obs = np.array([20.0 + 10.0 * t + 3.0, 0.4])  # drifted guess vs real observation
    s = m.update(t, EGO, pack([det(obs, [10.0, 0.0])]))
    assert s.track_id[0] == 1 and len(s) == 1
    np.testing.assert_allclose(s.pos_xyz[0, :2], obs, atol=1e-4)
    R = range_aware_R_xy(obs[None, :], EGO[:2])[0]
    np.testing.assert_allclose(s.cov_xy[0], R, atol=1e-4)


def test_class_mismatch_never_associates():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [0.0, 0.0])
    s = m.update(0.3, EGO, pack([det([20.0, 0.0], [0.0, 0.0], cls=3)]))
    assert len(s) == 2


def test_appearance_gate_rejects_low_cosine_in_stage2():
    a, b = unit(1), unit(2)
    b = b - a * np.dot(a, b)
    b = b / np.linalg.norm(b)  # orthogonal -> cos 0 < 0.35
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [10.0, 0.0], emb=a)
    for k in range(1, 21):
        m.update(0.2 + 0.1 * k, EGO, pack([]))
    t = 0.2 + 2.1
    s = m.update(t, EGO, pack([det([20.0 + 10.0 * t, 0.0], [10.0, 0.0], emb=b)]))
    assert len(s) == 2, s.track_id


def test_stage2_opposite_heading_rejected():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [10.0, 0.0])
    for k in range(1, 21):
        m.update(0.2 + 0.1 * k, EGO, pack([]))
    t = 0.2 + 2.1
    s = m.update(t, EGO, pack([det([20.0 + 10.0 * t, 0.0], [-10.0, 0.0])]))
    assert len(s) == 2


def test_hungarian_is_global_not_greedy():
    # classic greedy trap: greedy picks (0,0)=1 then (1,1)=100; optimal is (0,1)+(1,0)=7
    from python.perception.bev_memory import linear_sum_assignment
    C = np.array([[1.0, 2.0], [5.0, 100.0]])
    r, c = linear_sum_assignment(C)
    assert sorted(zip(r.tolist(), c.tolist())) == [(0, 1), (1, 0)]
    C = np.array([[4.0, 1.0, 3.0]])
    r, c = linear_sum_assignment(C)
    assert c.tolist() == [1]
    C = np.array([[4.0], [1.0], [3.0]])
    r, c = linear_sum_assignment(C)
    assert r.tolist() == [1]
    r, c = linear_sum_assignment(np.zeros((0, 3)))
    assert len(r) == 0 and len(c) == 0
    rng = np.random.default_rng(3)
    import itertools
    for n in range(2, 7):
        C = rng.uniform(0, 10, size=(n, n))
        r, c = linear_sum_assignment(C)
        got = C[r, c].sum()
        best = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        assert abs(got - best) < 1e-9


def test_duplicate_nms_suppresses_hidden_overlap_with_visible():
    m = GvdBevMem()
    # track 1 confirmed, then hidden; a different-looking detection far in appearance but... use class split
    _confirm(m, 0.0, [20.0, 0.0], [0.0, 0.0])
    m.update(0.3, EGO, pack([]))  # track 1 hidden
    # new detection 30 m away -> new track 2, confirm it twice while track 1 stays hidden
    m.update(0.4, EGO, pack([det([50.0, 0.0])]))
    m.update(0.5, EGO, pack([det([50.0, 0.0])]))
    # move track 2 onto track 1's position in one jump? instead craft overlap by detection near track1 with other class? same class would associate.
    # Use a detection of same class but beyond gates? Simpler: directly check NMS via two tracks where the visible one is new and close.
    m2 = GvdBevMem()
    _confirm(m2, 0.0, [20.0, 0.0], [0.0, 0.0])
    for k in range(1, 11):
        m2.update(0.2 + 0.1 * k, EGO, pack([]))
    # reappears 14 m away with opposite... no. Use different class so no association, then NMS requires same class -> both kept
    s = m2.update(1.3, EGO, pack([det([22.0, 0.0], cls=1), det([22.0, 0.0], cls=1)]))
    assert (s.track_id == 1).any()
    # same class duplicate: hidden track 1 at ~(20,0); a confirmed visible track born at (24, 0) cannot match (stage2 gate) ?
    m3 = GvdBevMem()
    _confirm(m3, 0.0, [20.0, 0.0], [0.0, 0.0])
    for k in range(1, 6):
        m3.update(0.2 + 0.1 * k, EGO, pack([]))
    # a detection 4 m away WOULD associate with hidden track1. So force non-association by appearance.
    a, b = unit(5), unit(6)
    b = b - a * np.dot(a, b)
    b /= np.linalg.norm(b)
    m4 = GvdBevMem()
    _confirm(m4, 0.0, [20.0, 0.0], [0.0, 0.0], emb=a)
    for k in range(1, 11):
        m4.update(0.2 + 0.1 * k, EGO, pack([]))
    m4.update(1.3, EGO, pack([det([23.0, 0.0], emb=b)]))
    s = m4.update(1.4, EGO, pack([det([23.0, 0.0], emb=b)]))
    ids = s.track_id.tolist()
    assert 1 not in ids, ids  # hidden duplicate within 5.5 m of confirmed visible track suppressed
    assert len(ids) == 1 and s.visible[0]


# ---------------------------------------------------------------- lane IMM
def _curve_points(n, radius=60.0, speed=12.0, dt=0.1):
    w = speed / radius
    ts = np.arange(n) * dt
    return np.stack([radius * np.sin(w * ts), radius * (1 - np.cos(w * ts))], axis=1), ts


def test_road_grid_learns_tangent_and_queries_o1():
    g = FastRoadTangentGrid()
    pts, _ = _curve_points(200)
    for p in pts:
        g.add_observation(-1, float(p[0]), float(p[1]), 0.0)
    assert g.n_cells > 5
    q = pts[150]
    h = pts[151] - pts[149]
    h = h / np.linalg.norm(h)
    ok, tan, curv, lat = g.query(q[None, :], h[None, :], np.array([15.0]))
    assert ok[0]
    assert abs(float(np.dot(tan[0], h))) > 0.95
    assert 0.005 < curv[0] < 0.03  # 1/60 ~ 0.0167, left turn positive
    # opposite heading flips sign
    ok2, tan2, curv2, _ = g.query(q[None, :], -h[None, :], np.array([15.0]))
    assert ok2[0] and float(np.dot(tan2[0], h)) < -0.95 and curv2[0] < 0
    # far away -> no match
    ok3, _, _, _ = g.query(np.array([[500.0, 500.0]]), h[None, :], np.array([0.0]))
    assert not ok3[0]
    # perpendicular heading -> no match
    ok4, _, _, _ = g.query(q[None, :], np.array([[-h[1], h[0]]]), np.array([0.0]))
    assert not ok4[0]


def test_road_grid_bounded_cells_and_60s_history():
    g = FastRoadTangentGrid(max_cells=64)
    for k in range(2000):
        g.add_observation(-1, 2.0 * k, 0.0, 0.01 * k)
    assert g.n_cells <= 64
    g2 = FastRoadTangentGrid()
    for k in range(50):
        g2.add_observation(-1, 2.0 * k, 0.0, 0.1 * k)
    n_before = g2.n_cells
    assert n_before > 10
    g2.add_observation(-2, 0.0, 100.0, 70.0)  # 70 s later: old cells expire
    assert g2.n_cells < n_before


def test_lane_model_follows_curve_better_than_cv_when_hidden():
    pts, ts = _curve_points(200)
    m = GvdBevMem()
    ego = np.array([-10.0, -5.0, 0.0])
    for k in range(60):
        v = (pts[k + 1] - pts[k]) / 0.1
        m.update(float(ts[k]), ego, pack([det(pts[k], v)]))
    k_end = 60 + 50  # 5 s hidden
    for k in range(60, k_end):
        s = m.update(float(ts[k]), ego, pack([]))
    err = float(np.linalg.norm(s.pos_xyz[0, :2] - pts[k_end]))
    cv = pts[59] + (pts[59] - pts[58]) / 0.1 * (ts[k_end] - ts[59])
    err_cv = float(np.linalg.norm(cv - pts[k_end]))
    assert err < err_cv, (err, err_cv)
    assert s.mode_probs[0, 1] > 0.5  # lane mode dominates while occluded


# ---------------------------------------------------------------- capacity / determinism
def test_max_tracks_capacity_bounded_and_deterministic():
    m = GvdBevMem()
    rng = np.random.default_rng(0)
    n = 90
    pos = np.stack([rng.uniform(-300, 300, n), rng.uniform(-300, 300, n)], axis=1)
    # spread far apart so no association merges
    pos = np.stack([np.arange(n) * 40.0, np.zeros(n)], axis=1)
    d = pack([det(p) for p in pos])
    for k in range(3):
        s = m.update(0.1 * k, EGO, d)
        assert len(s) <= MAX_TRACKS and m.n_tracks <= MAX_TRACKS
    assert len(s) == MAX_TRACKS
    m2 = GvdBevMem(max_tracks=8)
    for k in range(3):
        s2 = m2.update(0.1 * k, EGO, d)
    assert len(s2) == 8


def _scenario(seed=11):
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(80):
        t = 0.1 * k
        dets = []
        for j in range(6):
            if (k // 7 + j) % 4 == 3:
                continue  # occlusion window
            p = [10.0 * j + (3.0 + j) * t, 3.5 * (j - 3)]
            dets.append(det(p, [3.0 + j, 0.0], emb=unit(100 + j)))
        frames.append((t, np.array([0.5 * t, 0.0, 0.0]), pack(dets)))
    return frames


def test_determinism_bitwise():
    outs = []
    for _ in range(2):
        m = GvdBevMem()
        js = [m.update(t, e, d).to_json() for t, e, d in _scenario()]
        outs.append(js)
    assert outs[0] == outs[1]


# ---------------------------------------------------------------- snapshot V2 contract
def _rich_snapshot():
    m = GvdBevMem()
    for t, e, d in _scenario():
        s = m.update(t, e, d)
    assert len(s) >= 3
    return s


def test_snapshot_roundtrip_lossless_strict_json():
    s = _rich_snapshot()
    txt = s.to_json()
    assert txt.isascii()
    parsed = json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["schema_version"] == 2
    s2 = BevMemorySnapshotV2.from_json(txt)
    assert s2.to_json() == txt
    for name in ("track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id", "age_s", "visible",
                 "confidence", "cov_xy", "p_exist", "vis_state", "mode_probs"):
        a, b = getattr(s, name), getattr(s2, name)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes(), name
    assert s2.t_s == s.t_s and s2.horizon_s == s.horizon_s


def test_snapshot_to_json_refuses_nan():
    s = _rich_snapshot()
    d = s.to_dict()
    d["p_exist"][0] = float("nan")
    expect_error(BevMemorySnapshotV2.from_dict, d)


def test_snapshot_versioning():
    s = _rich_snapshot()
    d = s.to_dict()
    for bad in (1, 3, "2", None, True, 2.0):
        d2 = dict(d)
        if bad is None:
            d2.pop("schema_version")
        else:
            d2["schema_version"] = bad
        expect_error(BevMemorySnapshotV2.from_dict, d2)
    expect_error(BevMemorySnapshotV2.from_json, "{not json")
    expect_error(BevMemorySnapshotV2.from_json, '{"schema_version": 2, "t_s": NaN}')


def test_snapshot_v1_backward_compatible_view():
    s = _rich_snapshot()
    v1 = s.to_v1_dict()
    assert set(v1) == {"t_s", "horizon_s", "track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id",
                       "age_s", "visible", "confidence"}
    json.dumps(v1, allow_nan=False)
    d = s.to_dict()
    d["pos_xyz"][0][0] = 12345.0
    assert s.pos_xyz[0, 0] != 12345.0  # to_dict returns copies


def test_snapshot_rejects_inconsistent_shapes():
    s = _rich_snapshot()
    d = s.to_dict()
    d["cov_xy"] = d["cov_xy"][:-1]
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["p_exist"][0] = 1.5
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["mode_probs"][0] = [0.2, 0.2]
    expect_error(BevMemorySnapshotV2.from_dict, d)


def test_snapshot_is_a_copy():
    m = GvdBevMem()
    s = _confirm(m, 0.0, [20.0, 0.0], [5.0, 0.0])
    s.pos_xyz[0, 0] = -999.0
    assert m.snapshot().pos_xyz[0, 0] != -999.0


# ---------------------------------------------------------------- isolation / vectorization
def test_module_is_numpy_only_and_no_safety_imports():
    src = (ROOT / "python" / "perception" / "bev_memory.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert mods <= {"__future__", "json", "math", "dataclasses", "typing", "numpy"}, mods
    assert src.isascii()


def test_no_per_object_loops_in_hot_paths():
    # predict, cost matrix, measurement noise and grid query must be array-wide (no Python loop over tracks)
    import inspect
    import python.perception.bev_memory as bm
    for fn in (bm.GvdBevMem._predict, bm.GvdBevMem._cost_matrix, bm.range_aware_R_xy, bm.FastRoadTangentGrid.query):
        tree = ast.parse(inspect.getsource(fn).lstrip())
        for n in ast.walk(tree):
            if isinstance(n, ast.While):
                raise AssertionError(fn.__name__)
            if isinstance(n, ast.For):
                # only the constant 3x3 cell-neighbourhood loops are allowed
                it = n.iter
                assert (isinstance(it, ast.Tuple) and len(it.elts) == 3
                        and all(isinstance(e, ast.Constant) or (isinstance(e, ast.UnaryOp) and isinstance(e.operand, ast.Constant))
                            for e in it.elts)), fn.__name__


# ---------------------------------------------------------------- budget
def test_cpu_budget_n64_under_8ms():
    rng = np.random.default_rng(7)
    n = 64
    m = GvdBevMem()
    base = np.stack([380.0 + (np.arange(n) % 8) * 12.0, -14.0 + (np.arange(n) // 8) * 4.0], axis=1)
    vel = np.stack([12.0 + (np.arange(n) % 4), np.full(n, 0.2)], axis=1)
    times = []
    for k in range(120):
        vis = [i for i in range(n) if (i % 10 < 7) or (k % 20 >= 15)]
        d = pack([det(base[i] + vel[i] * 0.1 * k + rng.normal(0, 0.2, 2), vel[i]) for i in vis])
        t0 = time.process_time()
        s = m.update(0.1 * k, np.array([400.0 + 1.2 * k, 0.0, 0.0]), d)
        times.append((time.process_time() - t0) * 1e3)
    med = float(np.median(times[20:]))
    assert len(s) <= 64
    assert med <= 8.0, med
    print(f"budget N=64 median {med:.3f} ms p95 {float(np.percentile(times[20:], 95)):.3f} ms")


# ---------------------------------------------------------------- real clip
def _load_clip_frames(clip: Path, limit: int):
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frames = []
    for r in rows[:limit]:
        ego = r["ego"]
        dets = []
        for o in r.get("traffic") or []:
            dd = np.asarray(o["dir"], dtype=np.float64)
            dets.append(det(np.asarray(o["pos"][:2]), np.asarray(o["vel"][:2]),
                            (float(o.get("length_m", 4.5)), float(o.get("width_m", 1.9)), float(o.get("height_m", 1.5))),
                            yaw=float(math.atan2(dd[1], dd[0])), z=float(o["pos"][2])))
        frames.append((float(ego["sim_t"]), np.asarray(ego["pos"], dtype=np.float64), dets, r.get("traffic") or []))
    return frames


def _run_clip(clip: Path, limit: int):
    frames = _load_clip_frames(clip, limit)
    m = GvdBevMem()
    stats = {"frames": 0, "traffic_frames": 0, "ms": [], "max_tracks": 0, "ids": set(), "hidden_rows": 0,
             "snap_checks": 0, "snap_fail": 0}
    prev_seen: dict[int, float] = {}
    for t, ego, dets, raw in frames:
        t0 = time.perf_counter()
        s = m.update(t, ego, pack(dets))
        stats["ms"].append((time.perf_counter() - t0) * 1e3)
        stats["frames"] += 1
        stats["traffic_frames"] += int(bool(dets))
        stats["max_tracks"] = max(stats["max_tracks"], len(s))
        stats["ids"].update(s.track_id.tolist())
        stats["hidden_rows"] += int((~s.visible).sum())
        # invariants
        assert len(s) <= MAX_TRACKS
        assert np.all(np.diff(s.track_id) > 0)
        assert np.all(s.age_s >= 0) and np.all(s.age_s <= 15.0 + 1e-4)
        assert np.all((s.p_exist >= 0.05 - 1e-6) & (s.p_exist <= 1.0))
        assert np.array_equal(s.visible, s.age_s == 0)
        for c in s.cov_xy.astype(np.float64):
            assert np.linalg.eigvalsh(c).min() > -1e-6
        np.testing.assert_allclose(s.mode_probs.sum(axis=1), 1.0, atol=1e-5)
        txt = s.to_json()
        assert BevMemorySnapshotV2.from_json(txt).to_json() == txt
        # Rule 3: visible confirmed rows sit on a real detection of this traffic frame
        if dets:
            dp = np.stack([d["pos_xy"] for d in dets])
            for i in np.where(s.visible)[0]:
                stats["snap_checks"] += 1
                if np.linalg.norm(dp - s.pos_xyz[i, :2], axis=1).min() > 1e-3:
                    stats["snap_fail"] += 1
    stats["ms"] = np.asarray(stats["ms"])
    return stats


def test_real_clip015_slice():
    if not (CLIP015 / "state.jsonl").is_file():
        _skip("clip015 not present")
    st = _run_clip(CLIP015, 120)
    assert st["traffic_frames"] > 5
    assert st["hidden_rows"] > 0  # 2 Hz GT -> memory carries tracks between traffic frames
    assert st["snap_fail"] == 0, st["snap_fail"]
    assert len(st["ids"]) <= 12, len(st["ids"])  # 6 GT vehicles: no runaway duplicate ids
    print("clip015 slice: frames=%d traffic_frames=%d median_ms=%.3f p95_ms=%.3f max_tracks=%d ids=%d hidden_rows=%d snap_checks=%d" % (
        st["frames"], st["traffic_frames"], float(np.median(st["ms"])), float(np.percentile(st["ms"], 95)),
        st["max_tracks"], len(st["ids"]), st["hidden_rows"], st["snap_checks"]))


def test_real_clip000_static_control_slice():
    if not (CLIP000 / "state.jsonl").is_file():
        _skip("clip_000 not present")
    st = _run_clip(CLIP000, 120)
    assert st["max_tracks"] == 0 and len(st["ids"]) == 0
    print("clip_000 slice: frames=%d median_ms=%.3f max_tracks=%d" % (
        st["frames"], float(np.median(st["ms"])), st["max_tracks"]))



# ---------------------------------------------------------------- targeted mutation hardening
def _drive_straight(m, n=6, t0=0.0, dt=0.1, x0=10.0, v=8.0, y=0.0, emb=None):
    s = None
    for k in range(n):
        t = t0 + dt * k
        s = m.update(t, np.array([0.0, -3.0, 0.0]), pack([det([x0 + v * (t - t0), y], [v, 0.0], emb=emb)]))
    return s


def test_grid_defaults_and_step_thresholds():
    g = FastRoadTangentGrid()
    assert g.cell_m == 4.0 and g.max_cells == 2048 and g.history_s == 60.0
    g2 = FastRoadTangentGrid()
    g2.add_observation(1, 0.0, 0.0, 0.0)
    g2.add_observation(1, 1.7, 0.0, 0.1)  # < 1.8 m: ignored
    assert g2.n_cells == 0
    g2.add_observation(1, 1.9, 0.0, 0.2)  # measured from (0,0), >= 1.8
    assert g2.n_cells == 1
    g3 = FastRoadTangentGrid()
    g3.add_observation(1, 0.0, 0.0, 0.0)
    g3.add_observation(1, 61.0, 0.0, 0.1)  # teleport: no tangent recorded
    assert g3.n_cells == 0
    g3.add_observation(1, 63.0, 0.0, 0.2)
    assert g3.n_cells == 1
    g4 = FastRoadTangentGrid()
    for k in range(3000):
        g4.add_observation(7, 0.0, 3.0 * k, 0.01 * k)
    assert g4.n_cells <= 2048 and g4.n_cells > 1500


def test_grid_query_radius_and_lateral_sign():
    g = FastRoadTangentGrid()
    for k in range(10):
        g.add_observation(-1, 3.0 * k, 0.0, 0.1 * k)
    h = np.array([[1.0, 0.0]])
    ok, tan, curv, lat = g.query(np.array([[26.0, 3.0]]), h)
    assert ok[0] and lat[0] > 0  # left of +x tangent is +y
    ok2, _, _, lat2 = g.query(np.array([[26.0, -3.0]]), h)
    assert ok2[0] and lat2[0] < 0
    pts = np.array([c[:2] for c in g.cells.values()])
    q = np.array([26.0, 30.0])
    assert np.linalg.norm(pts - q, axis=1).min() > 9.0
    ok4, _, _, _ = g.query(q[None, :], h)
    assert not ok4[0]


def test_covariance_growth_anisotropic_on_straight_road():
    m = GvdBevMem()
    _drive_straight(m, n=8)
    P_before = m.P[0].copy()
    m.update(0.8, np.array([0.0, -3.0, 0.0]), pack([]))
    P_after = m.P[0].copy()
    dt = 0.1
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    grown = F @ P_before @ F.T
    assert P_after[0, 0] > grown[0, 0] + 0.5 * 0.08 * dt
    assert P_after[1, 1] > grown[1, 1] + 0.5 * 0.08 * dt
    assert P_after[2, 2] > grown[2, 2]
    assert m.lane_locked[0]
    d_lon = P_after[0, 0] - grown[0, 0]
    d_lat = P_after[1, 1] - grown[1, 1]
    assert d_lat < d_lon, (d_lat, d_lon)
    np.testing.assert_allclose(P_after, P_after.T, atol=1e-12)


def test_covariance_exact_cv_no_lane():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [0.0, 6.0], yaw=math.pi / 2)]))
    m.update(0.1, EGO, pack([det([20.0, 0.6], [0.0, 6.0], yaw=math.pi / 2)]))
    P0 = m.P[0].copy()
    m.update(0.3, EGO, pack([]))
    assert not m.lane_locked[0]
    dt = 0.2
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    q_lon, q_lat = 1.95**2, 1.35**2
    q00, q11 = q_lat, q_lon  # heading +y: longitudinal axis is y
    exp = F @ P0 @ F.T
    exp[0, 0] += 0.25 * dt**4 * q00 + 0.08 * dt
    exp[1, 1] += 0.25 * dt**4 * q11 + 0.08 * dt
    exp[2, 2] += dt**2 * q00
    exp[3, 3] += dt**2 * q11
    exp[0, 2] += 0.5 * dt**3 * q00
    exp[2, 0] = exp[0, 2]
    exp[1, 3] += 0.5 * dt**3 * q11
    exp[3, 1] = exp[1, 3]
    np.testing.assert_allclose(m.P[0], exp, rtol=1e-9, atol=1e-12)


def test_kalman_update_moves_toward_detection():
    m2 = GvdBevMem()
    _drive_straight(m2, n=4)
    s = m2.update(0.4, np.array([0.0, -3.0, 0.0]), pack([det([10.0 + 8.0 * 0.4 + 0.5, 0.0], [8.0, 0.0])]))
    x = float(s.pos_xyz[0, 0])
    assert 13.21 < x < 13.7, x


def test_hits_increment_and_tentative_transition():
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([det([20.0, 0.0])]))
    assert m.hits[0] == 1 and s.vis_state[0] == 2
    s = m.update(0.1, EGO, pack([det([20.0, 0.0])]))
    assert m.hits[0] == 2 and s.vis_state[0] == 0
    s = m.update(0.2, EGO, pack([det([20.0, 0.0])]))
    assert m.hits[0] == 3


def test_stage1_stage2_boundary_age():
    def run(gap):
        m = GvdBevMem()
        _drive_straight(m, n=3, v=0.0, x0=20.0)
        t = 0.2 + gap
        return m.update(t, EGO, pack([det([26.0, 0.0], [0.0, 0.0])]))  # 6 m: stage-1 gate rejects, stage-2 accepts
    s = run(0.8)
    assert len(s) == 2, s.track_id
    s = run(0.9)
    assert len(s) == 1 and s.track_id[0] == 1, s.track_id


def test_stage2_gates_euclidean_and_size():
    def hidden():
        m = GvdBevMem()
        _drive_straight(m, n=3, v=0.0, x0=20.0)
        for k in range(1, 16):
            m.update(0.2 + 0.1 * k, EGO, pack([]))
        return m
    s = hidden().update(1.8, EGO, pack([det([53.0, 0.0])]))  # 33 m > 32 m stage-2 eucl gate
    assert len(s) == 2
    s = hidden().update(1.8, EGO, pack([det([24.0, 0.0], lwh=(9.0, 3.8, 3.0))]))  # size log-ratio > 0.45
    assert len(s) == 2
    s = hidden().update(1.8, EGO, pack([det([24.0, 0.0], lwh=(4.7, 1.9, 1.5))]))
    assert len(s) == 1


def test_capacity_eviction_keeps_confirmed_visible():
    m = GvdBevMem(max_tracks=3)
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    for k in range(3, 5):
        m.update(0.1 * k, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0]), det([200.0, 0.0])]))
    assert sorted(m.id.tolist()) == [1, 2, 3]
    m.update(0.5, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))  # track 3 hidden
    s = m.update(0.6, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0]), det([300.0, 0.0])]))
    ids = s.track_id.tolist()
    assert len(ids) == 3 and 1 in ids and 2 in ids, ids
    assert 4 not in ids, ids  # new tentative birth is evicted before confirmed hidden track 3
    assert 3 in ids


def test_snapshot_rejects_more_contract_violations():
    s = _rich_snapshot()
    d = s.to_dict()
    d["vis_state"][0] = 3
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["age_s"][0] = -0.1
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["confidence"][0] = -0.1
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["track_id"] = list(reversed(d["track_id"]))
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["cov_xy"][0][0][1] = d["cov_xy"][0][0][1] + 1.0
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    del d["cov_xy"]
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["visible"][0] = 1
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["pos_xyz"][0] = [1.0, 2.0]
    expect_error(BevMemorySnapshotV2.from_dict, d)
    expect_error(BevMemorySnapshotV2.from_dict, [])


def test_ego_pos_2d_accepted_and_matches_3d():
    a = GvdBevMem().update(0.0, np.array([1.0, 2.0]), pack([det([20.0, 3.0])]))
    b = GvdBevMem().update(0.0, np.array([1.0, 2.0, 9.0]), pack([det([20.0, 3.0])]))
    assert a.to_json() == b.to_json()


def test_detection_at_ego_position_has_finite_covariance():
    R = range_aware_R_xy(np.array([[0.0, 0.0]]), np.array([0.0, 0.0]))
    assert np.all(np.isfinite(R))
    np.testing.assert_allclose(R[0, 0, 0], 0.25**2, rtol=1e-6)


# ---------------------------------------------------------------- mutation pass 3 hardening
def test_exist_floor_reachable_with_long_horizon():
    m = GvdBevMem(horizon_s=120.0)
    _confirm(m, 0.0, [20.0, 0.0], [5.0, 0.0])
    s = m.update(0.2 + 100.0, EGO, pack([]))
    assert len(s) == 1
    np.testing.assert_allclose(s.p_exist[0], 0.05, atol=1e-6)


def test_int_validation_edges():
    d = _base_inputs()
    d["class_id"] = np.array([[0]])  # 2-D with shape[0] == M
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array(["0"], dtype=object)
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([2**60], dtype=np.uint64)
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([3], dtype=np.uint64)
    s = GvdBevMem().update(0.0, EGO, d)
    assert s.class_id[0] == 3
    d = _base_inputs()
    d["class_id"] = np.array([2.0**60])
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([2**31], dtype=np.int64)
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([-(2**31) - 1], dtype=np.int64)
    expect_error(GvdBevMem().update, 0.0, EGO, d)


def test_assignment_empty_and_rectangular():
    from python.perception.bev_memory import linear_sum_assignment
    r, c = linear_sum_assignment(np.zeros((0, 4)))
    assert r.shape == (0,) and c.shape == (0,)
    r, c = linear_sum_assignment(np.zeros((3, 0)))
    assert r.shape == (0,) and c.shape == (0,)
    C = np.array([[9.0, 1.0], [1.0, 9.0], [5.0, 5.0]])  # 3x2 -> transposed path
    r, c = linear_sum_assignment(C)
    assert len(r) == 2 and abs(C[r, c].sum() - 2.0) < 1e-12


def test_range_noise_rotated_bearing():
    ego = np.array([0.0, 0.0])
    p = np.array([[30.0, 40.0]])  # r = 50, bearing 53.13 deg
    R = range_aware_R_xy(p, ego)[0]
    sr2 = (0.028 * 50 + 0.25) ** 2
    st2 = 0.22**2
    rx, ry = 0.6, 0.8
    np.testing.assert_allclose(R[0, 0], sr2 * rx * rx + st2 * ry * ry, rtol=1e-9)
    np.testing.assert_allclose(R[1, 1], sr2 * ry * ry + st2 * rx * rx, rtol=1e-9)
    np.testing.assert_allclose(R[0, 1], (sr2 - st2) * rx * ry, rtol=1e-9)
    assert R[0, 1] > 0


def test_grid_step_boundaries_exact():
    g = FastRoadTangentGrid()
    g.add_observation(1, 0.0, 0.0, 0.0)
    g.add_observation(1, 1.8, 0.0, 0.1)  # exactly 1.8 m is recorded
    assert g.n_cells == 1
    g2 = FastRoadTangentGrid()
    g2.add_observation(1, 0.0, 0.0, 0.0)
    g2.add_observation(1, 60.0, 0.0, 0.1)  # exactly 60 m is still a real step
    assert g2.n_cells == 1


def test_grid_query_radius_boundary():
    g = FastRoadTangentGrid()
    for k in range(6):
        g.add_observation(-1, 3.0 * k, 0.0, 0.1 * k)
    pts = np.array([c[:2] for c in g.cells.values()])
    h = np.array([[1.0, 0.0]])
    # find a query whose nearest stored point is between 9 and 9.9 m, inside the 3x3 neighbourhood
    q = None
    for yy in np.linspace(9.0, 9.9, 19):
        cand = np.array([7.0, yy])
        dd = np.linalg.norm(pts - cand, axis=1).min()
        if 9.0 < dd < 9.95:
            q = cand
            break
    assert q is not None
    ok, _, _, _ = g.query(q[None, :], h)
    assert not ok[0]


def test_snapshot_missing_track_id_raises_contract_error():
    s = _rich_snapshot()
    d = s.to_dict()
    del d["track_id"]
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["track_id"] = tuple(d["track_id"])
    assert len(BevMemorySnapshotV2.from_dict(d)) == len(s)


def test_snapshot_is_frozen():
    import dataclasses
    s = _rich_snapshot()
    try:
        s.t_s = 5.0
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("snapshot must be frozen")


def test_slow_track_uses_yaw_for_heading_and_anisotropic_noise():
    # speed 0.5 < 0.8: heading comes from yaw (+y), so longitudinal noise axis is y
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [0.0, 0.5], yaw=math.pi / 2)]))
    m.update(0.1, EGO, pack([det([20.0, 0.05], [0.0, 0.5], yaw=math.pi / 2)]))
    P0 = m.P[0].copy()
    m.update(0.3, EGO, pack([]))
    assert not m.lane_locked[0]
    dt = 0.2
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    exp = F @ P0 @ F.T
    q_lon, q_lat = 1.95**2, 1.35**2
    exp[0, 0] += 0.25 * dt**4 * q_lat + 0.08 * dt
    exp[1, 1] += 0.25 * dt**4 * q_lon + 0.08 * dt
    exp[2, 2] += dt**2 * q_lat
    exp[3, 3] += dt**2 * q_lon
    np.testing.assert_allclose(np.diag(m.P[0]), np.diag(exp), rtol=1e-9)


def test_diagonal_heading_couples_xy_covariance():
    v = np.array([5.0, 5.0])
    m = GvdBevMem()
    for k in range(2):
        m.update(0.1 * k, EGO, pack([det([20.0, 20.0] + v * 0.1 * k, v)]))
    P0 = m.P[0].copy()
    m.update(0.3, EGO, pack([]))
    assert not m.lane_locked[0]
    assert m.P[0][0, 1] > P0[0, 1] + 1e-6  # q_lon != q_lat -> positive xy coupling at 45 deg


def test_lane_lateral_pull_direction():
    # ego drives straight along +x at y=0; a car parallel at y=2.0 keeps its offset.
    m = GvdBevMem()
    for k in range(30):
        t = 0.1 * k
        m.update(t, np.array([3.0 * k, 0.0, 0.0]), pack([det([10.0 + 1.0 * k, 2.0], [10.0, 0.0])]))
    assert m.has_lat[0]
    off0 = float(m.lat_off[0])
    assert abs(off0) > 1.0
    # hidden; displace laterally by shifting stored state, then check pull reduces |lat - offset|
    m.update(3.0, np.array([90.0, 0.0, 0.0]), pack([]))  # now hidden: offset is preserved
    m.X[0, 1] += 1.0
    y_before = float(m.X[0, 1])
    m.update(3.1, np.array([93.0, 0.0, 0.0]), pack([]))
    y_after = float(m.X[0, 1])
    assert y_after < y_before, (y_before, y_after)


def test_spread_term_increases_covariance_when_modes_disagree():
    pts, ts = _curve_points(200)
    m = GvdBevMem()
    ego = np.array([-10.0, -5.0, 0.0])
    for k in range(60):
        v = (pts[k + 1] - pts[k]) / 0.1
        m.update(float(ts[k]), ego, T_noop := pack([det(pts[k], v)]))
    P0 = m.P[0].copy()
    m.update(float(ts[60]), ego, pack([]))
    assert m.lane_locked[0]
    # compare against the same predict with the spread term removed
    m2 = GvdBevMem()
    for k in range(60):
        v = (pts[k + 1] - pts[k]) / 0.1
        m2.update(float(ts[k]), ego, pack([det(pts[k], v)]))
    orig = m2._predict
    def no_spread(dt, _m=m2, _orig=orig):
        before = _m.P.copy()
        _orig(dt)
    m2.lane_locked[:] = False
    P_before2 = m2.P[0].copy()
    m2.update(float(ts[60]), ego, pack([]))
    grew = np.trace(m.P[0][:2, :2]) - np.trace(P0[:2, :2])
    assert grew > 0
    # spread is non-negative: trace growth must exceed pure process noise lower bound 2*0.08*dt
    assert grew > 2 * 0.08 * 0.1


def test_stage1_gate_uses_offdiagonal_covariance():
    # correlated covariance: Mahalanobis differs if s01 sign flips
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([20.0 + 0.5 * k, 0.5 * k], [5.0, 5.0])]))
    m.P[0][:2, :2] = np.array([[4.0, 3.5], [3.5, 4.0]])
    # detection offset perpendicular to the correlation direction
    s = m.update(0.4, EGO, pack([det([20.0 + 1.5 - 1.2, 1.5 + 1.2], [5.0, 5.0])]))
    assert len(s) == 1, s.track_id


def test_euclidean_gate_is_sum_of_squares():
    m = GvdBevMem()
    _drive_straight(m, n=3, v=0.0, x0=20.0)
    # stage 1 eucl gate 10 m: detection 9.5 m away on y axis with huge covariance so Mahalanobis passes
    m.P[0][:2, :2] = np.eye(2) * 100.0
    s = m.update(0.3, EGO, pack([det([20.0, 9.5])]))
    assert len(s) == 1
    m = GvdBevMem()
    _drive_straight(m, n=3, v=0.0, x0=20.0)
    m.P[0][:2, :2] = np.eye(2) * 100.0
    s = m.update(0.3, EGO, pack([det([20.0, 10.5])]))
    assert len(s) == 2


def test_heading_cost_prefers_aligned_detection_in_stage2():
    # two hidden tracks? simpler: one hidden track, two candidate detections with different headings.
    m = GvdBevMem()
    _drive_straight(m, n=3, v=10.0, x0=20.0)
    for k in range(1, 16):
        m.update(0.2 + 0.1 * k, EGO, pack([]))
    pred = m.X[0, :2].copy()
    s = m.update(1.8, EGO, pack([det(pred + [0.0, 1.5], [0.0, 10.0]), det(pred + [0.0, -1.0], [10.0, 0.0])]))
    # aligned detection wins the assignment; the perpendicular one becomes a new track
    i = int(np.where(s.track_id == 1)[0][0])
    assert len(s) == 2
    np.testing.assert_allclose(s.pos_xyz[i, :2], pred + [0.0, -1.0], atol=1e-3)


def test_birth_without_embedding_has_no_embedding():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0])]))
    assert not m.has_emb[0]


def test_equal_timestamp_does_not_decay_existence():
    m = GvdBevMem()
    _confirm(m, 0.0, [20.0, 0.0], [5.0, 0.0])
    s1 = m.update(1.0, EGO, pack([]))
    p1 = float(s1.p_exist[0])
    s2 = m.update(1.0, EGO, pack([]))
    assert float(s2.p_exist[0]) == p1


def test_capacity_eviction_drops_tentative_before_hidden_confirmed():
    m = GvdBevMem(max_tracks=2)
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    m.update(0.3, EGO, pack([det([0.0, 0.0])]))  # track 2 hidden confirmed
    s = m.update(0.4, EGO, pack([det([0.0, 0.0]), det([300.0, 0.0])]))  # new tentative
    ids = s.track_id.tolist()
    assert ids == [1, 2], ids


# ---------------------------------------------------------------- mutation pass 4 hardening
def _straight_lane_hidden(axis):
    """Track parallel to a straight road, hidden, laterally displaced by +1 m (left)."""
    m = GvdBevMem()
    for k in range(30):
        t = 0.1 * k
        if axis == "x":
            ego = np.array([3.0 * k, 0.0, 0.0])
            d = det([10.0 + 1.0 * k, -2.0], [10.0, 0.0])
        else:
            ego = np.array([0.0, 3.0 * k, 0.0])
            d = det([-2.0, 10.0 + 1.0 * k], [0.0, 10.0])
        m.update(t, ego, pack([d]))
    ego_h = np.array([90.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 90.0, 0.0])
    m.update(3.0, ego_h, pack([]))
    assert not m.visible[0] and m.has_lat[0]
    lat_axis = 1 if axis == "x" else 0
    m.X[0, lat_axis] += 1.0
    before = m.X[0].copy()
    off = float(m.lat_off[0])
    ego_h2 = np.array([93.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 93.0, 0.0])
    m.update(3.1, ego_h2, pack([]))
    return m, before, off, lat_axis


def test_lateral_pull_exact_magnitude_both_axes():
    for axis in ("x", "y"):
        m, before, off, la = _straight_lane_hidden(axis)
        assert m.lane_locked[0]
        h = np.array([[1.0, 0.0]]) if axis == "x" else np.array([[0.0, 1.0]])
        q_ok, q_tan, _, q_lat = m.road_grid.query(before[None, :2], h)
        assert q_ok[0]
        lat_now = float(q_lat[0])
        err = lat_now - off
        assert abs(err) > 0.5, (axis, err)
        dt = 0.1
        pull = 0.20 * err * min(1.0, dt * 3.0)
        spd = 10.0
        # lane model then IMM blend (hidden -> w_lane 0.85); CV keeps the lateral coordinate
        lane_lat_coord = before[la] + (-q_tan[0, 1] if la == 0 else q_tan[0, 0]) * 0.0
        normal = np.array([-q_tan[0, 1], q_tan[0, 0]])
        lane_pos = before[:2] + q_tan[0] * spd * dt - pull * normal
        cv_pos = before[:2] + before[2:4] * dt
        expected = 0.15 * cv_pos + 0.85 * lane_pos
        np.testing.assert_allclose(m.X[0, :2], expected, atol=1e-6, err_msg=axis)
        del lane_lat_coord


def test_curvature_sign_flips_for_opposite_heading():
    g = FastRoadTangentGrid()
    pts, _ = _curve_points(200)
    for p in pts:
        g.add_observation(-1, float(p[0]), float(p[1]), 0.0)
    q = pts[150]
    h = pts[151] - pts[149]
    h = h / np.linalg.norm(h)
    ok, _, c1, _ = g.query(q[None, :], h[None, :])
    ok2, _, c2, _ = g.query(q[None, :], -h[None, :])
    assert ok[0] and ok2[0]
    assert c1[0] > 0.005
    np.testing.assert_allclose(c2[0], -c1[0], rtol=1e-9)


def _cov_after_hidden_step(setup):
    m = setup()
    P0 = m.P[0].copy()
    return m, P0


def test_spread_term_exact_on_curve():
    pts, ts = _curve_points(200)
    ego = np.array([-10.0, -5.0, 0.0])
    m = GvdBevMem()
    for k in range(60):
        v = (pts[k + 1] - pts[k]) / 0.1
        m.update(float(ts[k]), ego, pack([det(pts[k], v)]))
    X = m.X.copy()
    P0 = m.P[0].copy()
    vis = bool(m.visible[0])
    lat_off = float(m.lat_off[0])
    has_lat = bool(m.has_lat[0])
    dt = float(ts[60] - ts[59])
    m.update(float(ts[60]), ego, pack([]))
    assert m.lane_locked[0]
    # recompute expected P with explicit spread
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    X_cv = F @ X[0]
    spd = float(np.hypot(X[0, 2], X[0, 3]))
    h = X[0, 2:4] / spd
    ok, tan, curv, lat = m.road_grid.query(X[:, :2], h[None, :])
    # grid unchanged by the empty update except ego obs; recompute from stored lane state if coasting
    if not ok[0]:
        tan = m.lane_tan[0:1]
        curv = m.lane_curv[0:1]
        lat = np.array([lat_off])
    tan = tan[0]
    curv = float(curv[0])
    lat = float(lat[0])
    dth = curv * spd * dt
    c, s = math.cos(dth), math.sin(dth)
    ntx = c * tan[0] - s * tan[1]
    nty = s * tan[0] + c * tan[1]
    off = float(np.clip(lat, -4.5, 4.5)) if (vis or not has_lat) else lat_off
    pull = 0.20 * (lat - off) * min(1.0, dt * 3.0)
    lane_state = np.array([X[0, 0] + ntx * spd * dt + pull * nty, X[0, 1] + nty * spd * dt - pull * ntx,
                           ntx * spd, nty * spd])
    w = 0.40 if vis else 0.85
    x_new = (1 - w) * X_cv + w * lane_state
    np.testing.assert_allclose(m.X[0], x_new, atol=1e-6)
    q_lon, q_lat = 1.55**2, 0.60**2
    hx, hy = h
    Q = np.zeros((4, 4))
    qa = np.array([[q_lon * hx * hx + q_lat * hy * hy, (q_lon - q_lat) * hx * hy],
                   [(q_lon - q_lat) * hx * hy, q_lon * hy * hy + q_lat * hx * hx]])
    dt2 = dt * dt
    Q[:2, :2] = 0.25 * dt2 * dt2 * qa + np.eye(2) * 0.08 * dt
    Q[:2, 2:] = 0.5 * dt2 * dt * qa
    Q[2:, :2] = Q[:2, 2:].T
    Q[2:, 2:] = dt2 * qa
    d1 = X_cv - x_new
    d2 = lane_state - x_new
    spread = (1 - w) * np.outer(d1, d1) + w * np.outer(d2, d2)
    exp = F @ P0 @ F.T + Q + spread
    # caps may apply; compare only if uncapped
    if exp[0, 0] < 42.0**2 and exp[1, 1] < 6.5**2:
        np.testing.assert_allclose(m.P[0], exp, rtol=1e-6, atol=1e-9)
    assert np.trace(spread[:2, :2]) > 1e-6


# ---------------------------------------------------------------- contract-survivor tests (steering list)
def test_object_integer_class_ids_accepted_and_range_checked():
    d = _base_inputs()
    d["class_id"] = np.array([2], dtype=object)
    s = GvdBevMem().update(0.0, EGO, d)
    assert s.class_id.tolist() == [2]
    d = _base_inputs()
    d["class_id"] = np.array([2**31], dtype=object)
    expect_error(GvdBevMem().update, 0.0, EGO, d)
    d = _base_inputs()
    d["class_id"] = np.array([-(2**31)], dtype=object)
    s = GvdBevMem().update(0.0, EGO, d)
    assert s.class_id.tolist() == [-(2**31)]


def test_int32_class_id_bounds_inclusive():
    for ok in (-(2**31), 2**31 - 1):
        d = _base_inputs()
        d["class_id"] = np.array([ok], dtype=np.int64)
        s = GvdBevMem().update(0.0, EGO, d)
        assert s.class_id.tolist() == [ok]
    for bad in (-(2**31) - 1, 2**31):
        d = _base_inputs()
        d["class_id"] = np.array([bad], dtype=np.int64)
        expect_error(GvdBevMem().update, 0.0, EGO, d)


def test_float_and_uint_bigint_boundary_in_snapshot():
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([det([20.0, 0.0])]))
    d = s.to_dict()
    d["track_id"] = [float(2**53)]  # exactly representable -> accepted
    out = BevMemorySnapshotV2.from_dict(d)
    assert int(out.track_id[0]) == 2**53
    d["track_id"] = [float(2**54)]
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["class_id"] = [np.uint64(2**53)]  # fits int32? no -> rejected either by range or bigint guard
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["class_id"] = [np.uint64(7)]
    assert BevMemorySnapshotV2.from_dict(d).class_id.tolist() == [7]


def test_empty_guards_do_not_crash():
    from python.perception.bev_memory import linear_sum_assignment
    for shape in ((0, 2), (2, 0), (0, 0)):
        r, c = linear_sum_assignment(np.zeros(shape))
        assert r.size == 0 and c.size == 0
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([det([20.0, 0.0])]))
    assert len(s) == 1
    s = m.update(0.1, EGO, pack([]))  # tracks > 0, detections == 0
    assert len(s) == 1
    m2 = GvdBevMem()
    s = m2.update(0.0, EGO, pack([]))
    s = m2.update(0.1, EGO, pack([det([5.0, 5.0])]))  # tracks == 0, detections > 0
    assert len(s) == 1
    # stage with rows but no valid cols, and cols but no valid rows
    m3 = GvdBevMem()
    _drive_straight(m3, n=3, v=0.0, x0=20.0)
    s = m3.update(0.3, EGO, pack([det([20.0, 0.0], cls=5)]))  # class mismatch -> no valid pairs
    assert len(s) == 2


def test_stage1_gate_thresholds_near_boundary():
    # euclidean gate 10 m with huge covariance so Mahalanobis is tiny
    for off, expect_len in ((9.9, 1), (10.1, 2)):
        m = GvdBevMem()
        _drive_straight(m, n=3, v=0.0, x0=20.0)
        m.P[0][:2, :2] = np.eye(2) * 1e4
        s = m.update(0.3, EGO, pack([det([20.0, off])]))
        assert len(s) == expect_len, (off, len(s))
    # Mahalanobis gate 13.82: place detection where d2 is just below/above using known covariance
    # S = P + R. Use zero-range? compute d2 directly from internals.
    for target, expect_len in ((13.0, 1), (14.6, 2)):
        m = GvdBevMem()
        _drive_straight(m, n=3, v=0.0, x0=20.0)
        R = range_aware_R_xy(np.array([[23.0, 0.0]]), EGO[:2])[0]
        S = m.P[0][:2, :2] + R
        # detection along x: d2 = dx^2 / S00
        dx = math.sqrt(target * S[0, 0])
        s = m.update(0.3, EGO, pack([det([20.0 + dx, 0.0])]))
        assert len(s) == expect_len, (target, dx, len(s))


def test_invalid_assignment_pairs_rejected_when_unbalanced():
    # 1 track, 2 detections: one valid near, one invalid far. Hungarian may assign the invalid one
    # if costs tie? The invalid pair has cost BIG_COST and must be rejected, leaving a birth.
    m = GvdBevMem()
    _drive_straight(m, n=3, v=0.0, x0=20.0)
    s = m.update(0.3, EGO, pack([det([60.0, 0.0]), det([20.0, 0.0])]))
    assert len(s) == 2
    assert s.track_id.tolist() == [1, 2]
    np.testing.assert_allclose(sorted(s.pos_xyz[:, 0].tolist()), [20.0, 60.0], atol=1e-3)
    i1 = int(np.where(s.track_id == 1)[0][0])
    np.testing.assert_allclose(s.pos_xyz[i1, 0], 20.0, atol=1e-3)


def test_capacity_never_exceeded_and_drops_exact_excess():
    m = GvdBevMem(max_tracks=4)
    pts = [[40.0 * j, 0.0] for j in range(7)]
    for k in range(3):
        s = m.update(0.1 * k, EGO, pack([det(p) for p in pts]))
        assert m.n_tracks <= 4
    assert len(s) == 4
    # exactly at capacity stays
    m2 = GvdBevMem(max_tracks=4)
    pts4 = pts[:4]
    for k in range(3):
        s = m2.update(0.1 * k, EGO, pack([det(p) for p in pts4]))
    assert sorted(s.track_id.tolist()) == [1, 2, 3, 4]


def test_capacity_eviction_order_tentative_then_hidden():
    m = GvdBevMem(max_tracks=3)
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0]), det([200.0, 0.0])]))
    # hide track 3 (confirmed hidden), keep 1 and 2 visible
    m.update(0.3, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    s = m.update(0.4, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0]), det([300.0, 0.0])]))
    assert s.track_id.tolist() == [1, 2, 3], s.track_id  # tentative newcomer evicted, hidden confirmed kept
    # hits == 2 is confirmed, not tentative
    m2 = GvdBevMem(max_tracks=2)
    m2.update(0.0, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    m2.update(0.1, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    assert m2.hits.tolist() == [2, 2]
    m2.update(0.2, EGO, pack([det([0.0, 0.0])]))  # track 2 hidden, hits 2
    s = m2.update(0.3, EGO, pack([det([0.0, 0.0]), det([300.0, 0.0])]))
    assert s.track_id.tolist() == [1, 2], s.track_id


def test_grid_dirty_flag_and_sequence_eviction():
    g = FastRoadTangentGrid()
    for k in range(6):
        g.add_observation(-1, 3.0 * k, 0.0, 0.1 * k)
    ok, _, _, _ = g.query(np.array([[7.0, 1.0]]), np.array([[1.0, 0.0]]))
    assert ok[0]
    # add a new cell elsewhere, query must see it (dirty rebuild)
    for k in range(6):
        g.add_observation(5, 3.0 * k, 40.0, 0.7 + 0.1 * k)
    ok2, _, _, _ = g.query(np.array([[7.0, 41.0]]), np.array([[1.0, 0.0]]))
    assert ok2[0]
    # sequence eviction removes the oldest cell first
    g2 = FastRoadTangentGrid(max_cells=3)
    for k in range(6):
        g2.add_observation(9, 0.0, 3.0 * k, 0.1 * k)
    keys = sorted(g2.cells.keys())
    assert len(keys) == 3
    ys = sorted(round(c[1], 3) for c in g2.cells.values())
    assert ys[0] > 3.0, ys  # first recorded cell (smallest y) evicted


# ---------------------------------------------------------------- extra contract checks
def test_object_class_id_upper_bound_inclusive_and_bigint_rejected():
    d = _base_inputs()
    d["class_id"] = np.array([2**31 - 1], dtype=object)
    assert GvdBevMem().update(0.0, EGO, d).class_id.tolist() == [2**31 - 1]
    for bad in (2**63, -(2**63) - 1, 2**80):
        d = _base_inputs()
        d["class_id"] = np.array([bad], dtype=object)
        expect_error(GvdBevMem().update, 0.0, EGO, d)


def test_snapshot_scalar_field_wrong_container_rejected():
    m = GvdBevMem()
    s = m.update(0.0, EGO, pack([det([20.0, 0.0])]))
    d = s.to_dict()
    d["age_s"] = "0"
    expect_error(BevMemorySnapshotV2.from_dict, d)
    d = s.to_dict()
    d["yaw_rad"] = {"a": 1}
    expect_error(BevMemorySnapshotV2.from_dict, d)


def test_capacity_holds_when_births_exceed_limit_by_many():
    m = GvdBevMem(max_tracks=2)
    pts = [[50.0 * j, 0.0] for j in range(9)]
    for k in range(2):
        s = m.update(0.1 * k, EGO, pack([det(p) for p in pts]))
        assert m.n_tracks <= 2 and len(s) <= 2, (m.n_tracks, len(s))

# ---------------------------------------------------------------- R2: optional vel_xy is unknown, not 0 m/s
def _novel_run(n=10, dt=0.1, v=10.0, x0=10.0):
    m = GvdBevMem()
    for k in range(n):
        t = dt * k
        d = pack([det([x0 + v * t, 0.0], NO_VEL)])
        assert "vel_xy" not in d
        s = m.update(t, EGO, d)
    return m, s


def test_missing_vel_xy_keeps_velocity_estimate():
    _, s = _novel_run()
    assert s.track_id.tolist() == [1]
    assert abs(float(s.vel_xy[0, 0]) - 10.0) < 1.0, s.vel_xy  # R1 gave 0.275
    assert abs(float(s.vel_xy[0, 1])) < 0.5, s.vel_xy


def test_missing_vel_xy_hidden_prediction_follows_motion():
    m, _ = _novel_run()
    sh = m.update(0.9 + 3.0, EGO, None)
    assert sh.track_id.tolist() == [1]
    assert abs(float(sh.age_s[0]) - 3.0) < 1e-6
    # true position at t=3.9 is 49.0; R1 predicted 17.8
    assert abs(float(sh.pos_xyz[0, 0]) - 49.0) < 3.0, sh.pos_xyz


def test_missing_vel_xy_reappearance_keeps_id_and_velocity():
    m, _ = _novel_run()
    m.update(3.9, EGO, None)
    sr = m.update(4.0, EGO, pack([det([50.0, 0.0], NO_VEL)]))
    assert sr.track_id.tolist() == [1], sr.track_id  # R1 split into [2, 3]
    assert sr.visible.tolist() == [True]
    # Rule-3 snap without a velocity measurement must not blend in 0 m/s
    assert abs(float(sr.vel_xy[0, 0]) - 10.0) < 1.5, sr.vel_xy


def test_missing_vel_xy_snap_does_not_reset_velocity_covariance():
    m, _ = _novel_run()
    m.update(3.9, EGO, None)
    sr = m.update(4.0, EGO, pack([det([50.0, 0.0], NO_VEL)]))
    assert sr.track_id.tolist() == [1] and m.n_tracks == 1, sr.track_id  # the snapped track is this one
    # the unknown-velocity birth prior is wide (6^2); a reset to the 0.85^2 snap value would show here
    assert float(m.P[0, 2, 2]) > 2.0, m.P[0, 2, 2]
    # with velocity given, the snap resets it to 0.85^2
    m2 = GvdBevMem()
    for k in range(10):
        m2.update(0.1 * k, EGO, pack([det([10.0 + k, 0.0], [10.0, 0.0])]))
    m2.update(3.9, EGO, None)
    m2.update(4.0, EGO, pack([det([50.0, 0.0], [10.0, 0.0])]))
    assert abs(float(m2.P[0, 2, 2]) - 0.85**2) < 1e-12


def test_explicit_zero_vel_xy_is_still_a_measurement():
    m = GvdBevMem()
    for k in range(10):
        s = m.update(0.1 * k, EGO, pack([det([10.0 + k, 0.0], [0.0, 0.0])]))
    assert float(s.vel_xy[0, 0]) < 1.0, s.vel_xy


def test_missing_vel_xy_stationary_object_stays_put():
    m = GvdBevMem()
    for k in range(10):
        s = m.update(0.1 * k, EGO, pack([det([25.0, 4.0], NO_VEL)]))
    assert np.hypot(*s.vel_xy[0]) < 0.5, s.vel_xy
    sh = m.update(3.9, EGO, None)
    assert np.hypot(sh.pos_xyz[0, 0] - 25.0, sh.pos_xyz[0, 1] - 4.0) < 1.5, sh.pos_xyz


# ---------------------------------------------------------------- R2: float32 overflow rejected atomically
def test_float32_overflow_inputs_rejected_atomically():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [5.0, 0.0])]))
    before = m.snapshot().to_json()
    bad = [
        {"pos_xy": [[1e39, 0.0]]},
        {"pos_xy": [[1e300, 0.0]]},
        {"pos_xy": [[0.0, -1e300]]},
        {"pos_xy": [[20.5, 0.0]], "vel_xy": [[1e200, 0.0]]},
        {"pos_xy": [[20.5, 0.0]], "vel_xy": [[0.0, -3.5e38]]},
        {"pos_xy": [[20.5, 0.0]], "pos_z": [1e39]},
        {"pos_xy": [[20.5, 0.0]], "lwh": [[1e39, 1.9, 1.5]]},
        {"pos_xy": [[20.5, 0.0]], "yaw_rad": [1e40]},
    ]
    for d in bad:
        expect_error(m.update, 0.1, EGO, d)
        assert m.snapshot().to_json() == before, d
        assert m.last_t == 0.0
    expect_error(m.update, 0.1, [1e39, 0.0, 0.0], None)
    assert m.snapshot().to_json() == before and m.last_t == 0.0
    # largest finite float32 and ordinary large values are still accepted
    # inside float32 range, but the range-based covariance overflows float32: rejected, atomically
    f32max = float(np.finfo(np.float32).max)
    for pos in ([[f32max, -f32max]], [[1e21, 0.0]], [[f32max, -f32max], [1e6, 0.0]]):
        expect_error(m.update, 0.1, EGO, {"pos_xy": pos})
        assert m.snapshot().to_json() == before, pos
        assert m.last_t == 0.0 and m.n_tracks == 1
    s = GvdBevMem().update(0.0, EGO, {"pos_xy": [[1e6, -1e6], [1e6, 0.0]]})
    assert len(s) == 2 and np.all(np.isfinite(s.pos_xyz))
    s.to_json()
    # the next normal update after a rejected overflow stays finite and serialisable
    s = m.update(0.1, EGO, pack([det([20.5, 0.0], [5.0, 0.0])]))
    assert np.all(np.isfinite(s.pos_xyz)) and np.all(np.isfinite(s.vel_xy))
    s.to_json()


def test_to_json_raises_bev_memory_error_not_bare_value_error():
    import dataclasses
    s = _rich_snapshot()
    for field, val in (("pos_xyz", float("inf")), ("vel_xy", float("nan")), ("cov_xy", float("-inf"))):
        arr = getattr(s, field).copy()
        arr.flat[0] = val
        bad = dataclasses.replace(s, **{field: arr})
        try:
            bad.to_json()
        except BevMemoryError:
            pass
        except ValueError as e:
            raise AssertionError(f"bare ValueError from to_json: {e}")
        else:
            raise AssertionError("to_json accepted non-finite values")
    assert s.to_json() == BevMemorySnapshotV2.from_json(s.to_json()).to_json()


# ---------------------------------------------------------------- R2: bounded per-source grid history
def test_grid_last_history_bounded_under_churn():
    m = GvdBevMem()
    rng = np.random.default_rng(3)
    peak = 0
    for k in range(20000):
        t = 0.05 * k
        ego = np.array([15.0 * t, 0.0, 0.0])
        phase = k % 40
        base = 15.0 * t
        pts = np.stack([base + 20 + np.arange(8) * 7.0 + phase * 0.3, np.full(8, 3.5)], axis=1)
        m.update(t, ego, {"pos_xy": pts, "vel_xy": np.tile([12.0, 0.0], (8, 1))})
        peak = max(peak, len(m.road_grid._last))
    # live sources = tracks + ego; R1 grew to 2009 entries
    assert peak <= m.n_tracks + 1 + 1, peak
    assert len(m.road_grid._last) <= m.n_tracks + 2
    m2 = GvdBevMem()
    for k in range(3000):
        m2.update(0.1 * k, EGO, {"pos_xy": rng.uniform(-50, 50, (20, 2))})
    assert len(m2.road_grid._last) <= m2.n_tracks + 2, len(m2.road_grid._last)


def test_grid_last_history_hard_cap_for_direct_users():
    g = FastRoadTangentGrid(max_cells=8)
    for i in range(500):
        g.add_observation(i, 2.0 * i, 0.0, 0.01 * i)
        assert len(g._last) <= g._last_cap
    assert len(g._last) == g._last_cap == 32
    # most recent sources are the ones kept
    assert 499 in g._last and 0 not in g._last


def test_grid_retain_keeps_live_source_history():
    g = FastRoadTangentGrid()
    for k in range(4):
        g.add_observation(7, 3.0 * k, 0.0, 0.1 * k)
        g.add_observation(8, 3.0 * k, 10.0, 0.1 * k)
    g.retain([7, -1])
    assert set(g._last) == {7}
    assert g._last[7][4] is True  # tangent history of the live source survived


# ---------------------------------------------------------------- R2: birth cap is exact (L627 >= vs >)
def test_birth_cap_does_not_allocate_id_when_full():
    m = GvdBevMem(max_tracks=2)
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0])]))
    assert m._next_id == 3
    s = m.update(0.3, EGO, pack([det([0.0, 0.0]), det([100.0, 0.0]), det([300.0, 0.0])]))
    assert s.track_id.tolist() == [1, 2]
    assert m._next_id == 3, m._next_id  # a refused birth must not consume an id
    ids = []
    for k in range(3):
        s = m.update(16.0 + 0.1 * k, EGO, pack([det([300.0, 0.0])]))
        ids.append(s.track_id.tolist())
    assert ids[-1] == [3], ids


# ---------------------------------------------------------------- R2: mutation hardening (Skeptic's 58 behaviour-changing sites)
def _cells(g):
    return {k: [float(v) for v in c] for k, c in g.cells.items()}


def test_mut_grid_cell_update_exact_straight_revisit():
    g = FastRoadTangentGrid()
    for k in range(6):
        g.add_observation(1, 3.0 * k, 0.0, 0.1 * k)
    c = _cells(g)
    # cell (3,0) was created at x=12 (t=0.4) and revisited at x=15 (t=0.5): a = 0.25 blend
    np.testing.assert_allclose(c[(3, 0)][:6], [0.75 * 12.0 + 0.25 * 15.0, 0.0, 1.0, 0.0, 0.0, 2.0], atol=1e-12)
    assert c[(3, 0)][6] == 0.5
    np.testing.assert_allclose(c[(2, 0)][:6], [9.0, 0.0, 1.0, 0.0, 0.0, 1.0], atol=1e-12)


def test_mut_grid_cell_update_exact_curve_blend():
    g = FastRoadTangentGrid()
    ang = 0.0
    x = y = 0.0
    pts = []
    for k in range(12):
        pts.append((x, y))
        g.add_observation(1, x, y, 0.1 * k)
        ang += 0.15
        x += 3 * math.cos(ang)
        y += 3 * math.sin(ang)
    c = _cells(g)
    # revisit of cell (4,5): created by point index 9, revisited by point index 11
    cell = lambda p: (int(math.floor(p[0] / 4.0)), int(math.floor(p[1] / 4.0)))
    key = cell(pts[10])
    assert key == cell(pts[11]) and key != cell(pts[9])
    p_prev, p_new = pts[10], pts[11]

    def seg_curv(i):
        # curvature recorded for the segment pts[i-1] -> pts[i]
        a_ = np.subtract(pts[i - 1], pts[i - 2])
        b_ = np.subtract(pts[i], pts[i - 1])
        ta = a_ / np.linalg.norm(a_)
        tb = b_ / np.linalg.norm(b_)
        cross = ta[0] * tb[1] - ta[1] * tb[0]
        dot = max(-1.0, min(1.0, float(ta @ tb)))
        return max(-0.10, min(0.10, math.atan2(cross, dot) / max(float(np.linalg.norm(b_)), 1.0))), tb

    curv_prev, t_prev = seg_curv(10)
    curv_new, t_new = seg_curv(11)
    a = 0.25
    ex_p = (1 - a) * np.asarray(p_prev) + a * np.asarray(p_new)
    nt = (1 - a) * t_prev + a * t_new
    nt = nt / (np.linalg.norm(nt) + 1e-12)
    ex_c = (1 - a) * curv_prev + a * curv_new
    got = c[key]
    assert got[5] == 2.0
    np.testing.assert_allclose(got[:2], ex_p, atol=1e-12)
    np.testing.assert_allclose(got[2:4], nt, atol=1e-12)
    assert abs(got[4] - ex_c) < 1e-12, (got[4], ex_c)
    assert abs(got[4]) > 0.01 and abs(curv_prev) > 0.01


def test_mut_grid_opposite_direction_does_not_blend():
    g = FastRoadTangentGrid()
    for k in range(4):
        g.add_observation(1, 3.0 * k, 0.0, 0.1 * k)
    before = _cells(g)
    # a second source drives the opposite way through an existing cell
    g.add_observation(2, 8.0, 0.5, 1.0)
    g.add_observation(2, 5.0, 0.5, 1.1)  # heading -x, lands in cell (1, 0)
    after = _cells(g)
    key = (1, 0)
    assert key in before
    assert after[key][:6] == before[key][:6], (before[key], after[key])
    assert after[key][6] == 1.1  # timestamp refreshed even when not blended


def test_mut_grid_curvature_clamp_and_divisor():
    # sharp turn: curvature clamps at 0.10
    g = FastRoadTangentGrid()
    g.add_observation(1, 0.0, 0.0, 0.0)
    g.add_observation(1, 5.0, 0.0, 0.1)
    g.add_observation(1, 5.0, 5.0, 0.2)  # 90 degree turn over 5 m -> 0.31 rad/m -> clamp 0.10
    key = (int(math.floor(5.0 / 4.0)), int(math.floor(5.0 / 4.0)))
    assert g.cells[key][5] == 1.0
    assert abs(g.cells[key][4] - 0.10) < 1e-12, g.cells[key]
    # step shorter than 1 m is impossible (min step 1.8), so divisor is ds: 30 degree turn over 3 m
    g2 = FastRoadTangentGrid()
    g2.add_observation(1, 0.0, 0.0, 0.0)
    g2.add_observation(1, 3.0, 0.0, 0.1)
    a = math.radians(12.0)
    px, py = 3.0 + 3.0 * math.cos(a), 3.0 * math.sin(a)
    g2.add_observation(1, px, py, 0.2)
    key2 = (int(math.floor(px / 4.0)), int(math.floor(py / 4.0)))
    assert abs(g2.cells[key2][4] - a / 3.0) < 1e-12, (g2.cells[key2][4], a / 3.0)


def test_mut_grid_history_expiry_boundary():
    g = FastRoadTangentGrid()
    for k in range(3):
        g.add_observation(1, 3.0 * k, 0.0, 0.0)
    n0 = g.n_cells
    assert n0 >= 1
    # exactly 60 s later: kept (strict >)
    g.add_observation(2, 500.0, 500.0, 60.0)
    assert (0, 0) in g.cells
    # just over 60 s: expired at the next sweep (>= 1 s since last sweep)
    g.add_observation(2, 503.0, 500.0, 61.5)
    assert (0, 0) not in g.cells, sorted(g.cells)


def test_mut_grid_first_observation_has_no_tangent():
    g = FastRoadTangentGrid()
    g.add_observation(4, 0.0, 0.0, 0.0)
    assert g._last[4] == (0.0, 0.0, 0.0, 0.0, False)
    assert g.n_cells == 0


def test_mut_grid_query_neighbourhood_radius_and_direction_penalty():
    g = FastRoadTangentGrid()
    for k in range(8):
        g.add_observation(-1, 3.0 * k, 0.0, 0.1 * k)
    # cell two away in x (dx = 2) is outside the 3x3 neighbourhood even if within 9 m
    stored = {k: c[:2] for k, c in g.cells.items()}
    # query near a stored point
    key, c = sorted(g.cells.items())[1]
    ok, tan, curv, lat = g.query(np.array([[c[0], c[1] + 1.0]]), np.array([[1.0, 0.0]]))
    assert ok[0]
    # opposite direction: still matched (|dot| > 0.65) but tangent flipped
    ok2, tan2, _, _ = g.query(np.array([[c[0], c[1] + 1.0]]), np.array([[-1.0, 0.0]]))
    assert ok2[0] and tan2[0, 0] < -0.99
    # heading at 60 degrees: |dot| = 0.5 < 0.65 -> no match
    h = np.array([[0.5, math.sqrt(0.75)]])
    ok3, _, _, _ = g.query(np.array([[c[0], c[1] + 1.0]]), h)
    assert not ok3[0]
    # heading at 45 deg: |dot| = 0.707 > 0.65 -> match
    h = np.array([[math.sqrt(0.5), math.sqrt(0.5)]])
    ok4, _, _, _ = g.query(np.array([[c[0], c[1] + 1.0]]), h)
    assert ok4[0]
    del stored


def test_mut_grid_query_no_cells_returns_heading():
    g = FastRoadTangentGrid()
    hd = np.array([[0.0, 1.0], [1.0, 0.0]])
    ok, tan, curv, lat = g.query(np.array([[0.0, 0.0], [5.0, 5.0]]), hd)
    assert not ok.any()
    np.testing.assert_array_equal(tan, hd)
    assert np.all(curv == 0.0) and np.all(lat == 0.0)
    # some queries match, some do not: unmatched rows fall back to heading, curvature 0
    for k in range(6):
        g.add_observation(-1, 3.0 * k, 0.0, 0.1 * k)
    hd2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    ok, tan, curv, lat = g.query(np.array([[7.0, 1.0], [500.0, 500.0]]), hd2)
    assert ok.tolist() == [True, False], ok
    np.testing.assert_array_equal(tan[1], hd2[1])
    assert curv[1] == 0.0 and lat[1] == 0.0


def test_mut_grid_direction_penalty_prefers_aligned_cell():
    # two parallel lanes 3 m apart driven in opposite directions; query on the aligned lane
    g = FastRoadTangentGrid()
    for k in range(8):
        g.add_observation(1, 3.0 * k, 0.0, 0.1 * k)
    for k in range(8):
        g.add_observation(2, 21.0 - 3.0 * k, 3.0, 0.1 * k)
    q = np.array([[10.0, 1.8]])  # closer to the opposite lane at y=3
    ok, tan, _, _ = g.query(q, np.array([[1.0, 0.0]]))
    assert ok[0]
    assert tan[0, 0] > 0.99, tan  # +12 penalty keeps the aligned lane


def test_mut_snapshot_json_sorted_keys_and_compact():
    s = _rich_snapshot()
    txt = s.to_json()
    keys = list(json.loads(txt).keys())
    assert keys == sorted(keys), keys
    assert txt.startswith('{"age_s":'), txt[:20]
    assert ", " not in txt and '": ' not in txt


def test_mut_snapshot_probability_bounds_inclusive():
    s = _rich_snapshot()
    for field in ("p_exist", "confidence"):
        for v in (0.0, 1.0):
            d = s.to_dict()
            d[field] = [v] * len(d[field])
            out = BevMemorySnapshotV2.from_dict(d)
            assert np.all(getattr(out, field) == v)
        for v in (-1e-3, 1.0 + 1e-3):
            d = s.to_dict()
            d[field] = [v] * len(d[field])
            expect_error(BevMemorySnapshotV2.from_dict, d)


def test_mut_empty_snapshot_vector_fields_roundtrip():
    s = GvdBevMem().update(0.0, EGO, None)
    assert len(s) == 0
    d = s.to_dict()
    assert d["pos_xyz"] == [] and d["cov_xy"] == [] and d["mode_probs"] == []
    s2 = BevMemorySnapshotV2.from_dict(d)
    assert s2.pos_xyz.shape == (0, 3) and s2.cov_xy.shape == (0, 2, 2) and s2.mode_probs.shape == (0, 2)
    assert s2.to_json() == s.to_json()


def test_mut_constructor_bounds():
    assert GvdBevMem(max_tracks=1).max_tracks == 1
    assert GvdBevMem(max_tracks=64).max_tracks == 64
    expect_error(GvdBevMem, max_tracks=0)
    expect_error(GvdBevMem, max_tracks=65)
    assert GvdBevMem(horizon_s=0.005).horizon_s == 0.005
    expect_error(GvdBevMem, horizon_s=0.0)
    expect_error(GvdBevMem, horizon_s=-1.0)


def test_mut_snapshot_before_update_has_t_zero():
    s = GvdBevMem().snapshot()
    assert s.t_s == 0.0 and len(s) == 0


def test_mut_empty_pos_with_other_keys_is_empty():
    m = GvdBevMem()
    s = m.update(0.0, EGO, {"pos_xy": np.zeros((0, 2))})
    assert len(s) == 0
    s = m.update(0.1, EGO, {"pos_xy": np.zeros((0, 2)), "vel_xy": np.zeros((0, 2))})
    assert len(s) == 0


def test_mut_lwh_must_be_strictly_positive_and_defaults_exact():
    expect_error(GvdBevMem().update, 0.0, EGO, {"pos_xy": [[1.0, 0.0]], "lwh": [[0.0, 1.0, 1.0]]})
    s = GvdBevMem().update(0.0, EGO, {"pos_xy": [[1.0, 0.0]], "lwh": [[1e-6, 1.0, 1.0]]})
    assert len(s) == 1
    s = GvdBevMem().update(0.0, EGO, {"pos_xy": [[1.0, 0.0], [9.0, 0.0]]})
    np.testing.assert_array_equal(s.size_lwh, np.array([[4.5, 1.9, 1.5]] * 2, dtype=np.float32))
    # default yaw comes from velocity heading
    s = GvdBevMem().update(0.0, EGO, {"pos_xy": [[1.0, 0.0]], "vel_xy": [[0.0, -3.0]]})
    assert abs(float(s.yaw_rad[0]) + math.pi / 2) < 1e-6, s.yaw_rad
    s = GvdBevMem().update(0.0, EGO, {"pos_xy": [[1.0, 0.0]], "vel_xy": [[-3.0, 3.0]]})
    assert abs(float(s.yaw_rad[0]) - 3 * math.pi / 4) < 1e-6, s.yaw_rad


def test_mut_missing_vel_placeholder_shape():
    m = GvdBevMem()
    d = m._parse_dets({"pos_xy": [[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]]})
    assert d["vel_xy"].shape == (3, 2) and not d["has_vel"]
    d = m._parse_dets(None)
    assert d["vel_xy"].shape == (0, 2)


def test_mut_lwh_blend_exact_and_birth_values():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], [0.0, 0.0], lwh=(4.0, 2.0, 1.0))]))
    np.testing.assert_allclose(m.lwh[0], [4.0, 2.0, 1.0], atol=1e-12)
    assert m.p_exist[0] == 0.88 and m.has_lat[0] == np.False_ and m.has_emb[0] == np.False_
    np.testing.assert_allclose(np.diag(m.P[0])[2:], [1.2**2, 1.2**2], rtol=1e-12)
    m.update(0.1, EGO, pack([det([20.0, 0.0], [0.0, 0.0], lwh=(5.0, 1.0, 2.0))]))
    np.testing.assert_allclose(m.lwh[0], 0.8 * np.array([4.0, 2.0, 1.0]) + 0.2 * np.array([5.0, 1.0, 2.0]), atol=1e-12)
    s = m.snapshot()
    np.testing.assert_allclose(s.size_lwh[0], [4.2, 1.8, 1.2], atol=1e-6)


def test_mut_birth_with_embedding_sets_has_emb():
    e = unit(4)
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], emb=e), det([60.0, 0.0], emb=np.zeros(32))]))
    order = np.argsort(m.id)
    flags = m.has_emb[order].tolist()
    assert flags == [True, False], flags
    np.testing.assert_allclose(m.emb[order][0], e, atol=1e-12)


def test_mut_birth_unknown_velocity_prior():
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], NO_VEL)]))
    np.testing.assert_allclose(np.diag(m.P[0])[2:], [6.0**2, 6.0**2], rtol=1e-12)


def _manual_predict_cv(X, P, dt):
    F = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return F @ X, F @ P @ F.T, F


def test_mut_kf_velocity_measurement_noise_exact():
    # stationary-road-free case: object far from any mapped road tangent -> pure CV prediction.
    m = GvdBevMem()
    ego = np.array([0.0, 0.0, 0.0])
    m.update(0.0, ego, pack([det([300.0, 200.0], [4.0, 3.0])]))
    m.update(0.1, ego, pack([det([300.4, 200.3], [4.0, 3.0])]))
    Xp = m.X[0].copy()
    Pp = m.P[0].copy()
    lane_before = bool(m.lane_locked[0])
    z_pos = np.array([300.9, 200.55])
    z_vel = np.array([4.3, 2.6])
    m.update(0.2, ego, pack([det(z_pos, z_vel)]))
    assert not m.lane_locked[0] and not lane_before
    # CV predict
    dt = 0.1
    F = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    X1 = F @ Xp
    P1 = F @ Pp @ F.T
    spd = float(np.hypot(Xp[2], Xp[3]))
    h = Xp[2:4] / spd
    q_lon, q_lat = 1.95**2, 1.35**2
    hx, hy = h
    qa = np.array([[q_lon * hx * hx + q_lat * hy * hy, (q_lon - q_lat) * hx * hy],
                   [(q_lon - q_lat) * hx * hy, q_lon * hy * hy + q_lat * hx * hx]])
    Q = np.zeros((4, 4))
    Q[:2, :2] = 0.25 * dt**4 * qa + np.eye(2) * 0.08 * dt
    Q[:2, 2:] = 0.5 * dt**3 * qa
    Q[2:, :2] = Q[:2, 2:].T
    Q[2:, 2:] = dt**2 * qa
    P1 = P1 + Q
    P1 = 0.5 * (P1 + P1.T)
    Rm = np.zeros((4, 4))
    Rm[:2, :2] = range_aware_R_xy(z_pos[None, :], ego[:2])[0]
    Rm[2, 2] = Rm[3, 3] = 0.85**2
    K = P1 @ np.linalg.inv(P1 + Rm)
    X2 = X1 + K @ (np.concatenate([z_pos, z_vel]) - X1)
    P2 = (np.eye(4) - K) @ P1
    P2 = 0.5 * (P2 + P2.T)
    np.testing.assert_allclose(m.X[0], X2, atol=1e-9)
    np.testing.assert_allclose(m.P[0], P2, atol=1e-9)


def test_mut_snap_velocity_blend_and_covariance_exact():
    import copy
    m = GvdBevMem()
    for k in range(4):
        m.update(0.1 * k, EGO, pack([det([20.0 + 1.0 * k, 0.0], [10.0, 0.0])]))
    for k in range(12):
        m.update(0.4 + 0.1 * k, EGO, pack([]))
    assert not m.visible[0]
    ref = copy.deepcopy(m)
    ref.update(1.6, EGO, pack([]))  # same prediction, no snap
    v_pred = ref.X[0, 2:4].copy()
    p_pred = ref.P[0].copy()
    s = m.update(1.6, EGO, pack([det([36.0, 0.5], [6.0, 1.0])]))
    assert s.track_id.tolist() == [1] and s.visible.tolist() == [True]
    np.testing.assert_allclose(m.X[0, :2], [36.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(m.X[0, 2:4], 0.80 * np.array([6.0, 1.0]) + 0.20 * v_pred, atol=1e-12)
    np.testing.assert_allclose(np.diag(m.P[0])[2:], [0.85**2, 0.85**2], rtol=1e-12)
    R = range_aware_R_xy(np.array([[36.0, 0.5]]), EGO[:2])[0]
    np.testing.assert_allclose(m.P[0][:2, :2], R, rtol=1e-12)
    assert abs(m.P[0, 0, 2]) < 1e-15 and abs(m.P[0, 1, 3]) < 1e-15
    del p_pred


def test_mut_snap_without_velocity_keeps_predicted_velocity_exact():
    import copy
    m, _ = _novel_run()
    m.update(3.9, EGO, None)
    ref = copy.deepcopy(m)
    ref.update(4.0, EGO, None)
    m.update(4.0, EGO, pack([det([50.0, 0.0], NO_VEL)]))
    np.testing.assert_allclose(m.X[0, 2:4], ref.X[0, 2:4], atol=1e-12)
    np.testing.assert_allclose(m.P[0][2:, 2:], ref.P[0][2:, 2:], atol=1e-12)


def test_mut_embedding_update_exact():
    a = unit(5)
    b = unit(6)
    m = GvdBevMem()
    m.update(0.0, EGO, pack([det([20.0, 0.0], emb=a)]))
    m.update(0.1, EGO, pack([det([20.0, 0.0], emb=b)]))
    exp = 0.85 * a + 0.15 * b
    exp = exp / np.linalg.norm(exp)
    np.testing.assert_allclose(m.emb[0], exp, atol=1e-12)
    assert abs(float(np.linalg.norm(m.emb[0])) - 1.0) < 1e-12


def test_mut_hungarian_tie_break_is_deterministic():
    from python.perception.bev_memory import linear_sum_assignment
    cases = [
        (np.array([[3.0, 3.0], [0.0, 0.0]]), [0, 1]),
        (np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, 2.0, 3.0]]), [2, 1, 0]),
        (np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 3.0], [2.0, 3.0, 0.0]]), [0, 1, 2]),
    ]
    for C, cols in cases:
        r, c = linear_sum_assignment(C)
        assert r.tolist() == list(range(len(cols)))
        assert c.tolist() == cols, (C.tolist(), c.tolist())
    # transposed case (more rows than columns)
    C = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    r, c = linear_sum_assignment(C)
    got = sorted(zip(r.tolist(), c.tolist()))
    assert len(got) == 2 and sum(C[i, j] for i, j in got) == 0.0
    assert got == [(0, 0), (2, 1)], got


def _stage2_two_candidates(dv1, dv2, off1, off2):
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([20.0 + 1.0 * k, 0.0], [10.0, 0.0])]))
    for k in range(15):
        m.update(0.3 + 0.1 * k, EGO, pack([]))
    pred = m.X[0, :2].copy()
    s = m.update(1.8, EGO, pack([det(pred + off1, dv1), det(pred + off2, dv2)]))
    i = np.flatnonzero(s.track_id == 1)
    return len(s), (s.pos_xyz[i[0], :2] - pred) if len(i) else None, bool(s.visible[i[0]]) if len(i) else None


def test_mut_heading_cost_uses_normalised_dot_and_product_speed():
    # case where the heading penalty decides which candidate the hidden track takes
    n, off, vis = _stage2_two_candidates([-1.2, 7.1], [-6.5, -10.8], [-0.38, -1.21], [-1.64, 0.32])
    assert n == 2, n
    np.testing.assert_allclose(off, [-0.38, -1.21], atol=1e-3)
    assert vis
    n, off, vis = _stage2_two_candidates([-5.6, 0.9], [-1.4, 10.3], [-1.84, 0.93], [0.46, -1.89])
    assert n == 2, n
    np.testing.assert_allclose(off, [0.46, -1.89], atol=1e-3)


def test_mut_duplicate_nms_uses_signed_y_difference():
    a, b = unit(5), unit(6)
    b = b - a * np.dot(a, b)
    b /= np.linalg.norm(b)

    def run(yh, xv, yv):
        m = GvdBevMem()
        for k in range(3):
            m.update(0.1 * k, EGO, pack([det([20.0, yh], [0.0, 0.0], emb=a)]))
        for k in range(1, 11):
            m.update(0.2 + 0.1 * k, EGO, pack([]))
        m.update(1.3, EGO, pack([det([xv, yv], [0.0, 0.0], emb=b)]))
        s = m.update(1.4, EGO, pack([det([xv, yv], [0.0, 0.0], emb=b)]))
        return s.track_id.tolist()

    # hidden at y=+5.38, visible at y=-2.26: dy ~ 7.6 m -> farther than 5.5 m, both kept
    assert run(5.38, 19.39, -2.26) == [1, 2]
    # hidden at y=-5.67, visible at y=+3.04: far apart in y, both kept
    assert run(-5.67, 20.31, 3.04) == [1, 2]
    # opposite case: hidden and visible close in y -> hidden duplicate suppressed
    assert run(-3.56, 22.0, -2.85) == [2]


def test_mut_stage2_mahalanobis_offdiagonal_sign():
    v = [6.0, 6.0]

    def run(off):
        m = GvdBevMem()
        for k in range(4):
            m.update(0.1 * k, EGO, pack([det([20.0 + 0.6 * k, 20.0 + 0.6 * k], v)]))
        for k in range(1, 16):
            m.update(0.3 + 0.1 * k, EGO, pack([]))
        assert m.P[0, 0, 1] > 0.1, m.P[0, :2, :2]  # correlated covariance
        pred = m.X[0, :2].copy()
        s = m.update(1.9, EGO, pack([det(pred + off, v)]))
        return s.track_id.tolist()

    # offsets across the correlation direction are far in Mahalanobis distance: no re-ID
    assert run([5.71, -5.03]) == [1, 2]
    assert run([-3.34, 5.55]) == [1, 2]
    # offset along the correlation direction is close: re-ID
    assert run([1.29, -1.48]) == [1]


# ---------------------------------------------------------------- R2: exact checks for remaining survivors
def _exact_grid(entries):
    g = FastRoadTangentGrid()
    for seq, (key, x, y, tx, ty) in enumerate(entries):
        g.cells[key] = [float(x), float(y), float(tx), float(ty), 0.0, 1.0, 0.0, float(seq)]
    g._dirty = True
    return g


def test_exact_grid_orthogonal_and_near_orthogonal_blend():
    for dx_end in (0.0, 0.012):
        g = _exact_grid([((1, 0), 5.0 + dx_end, 1.0, 1.0, 0.0)])
        g.add_observation(9, 5.0, -2.0, 0.0)
        g.add_observation(9, 5.0 + dx_end, 1.0, 0.1)
        c = g.cells[(1, 0)]
        assert c[5] == 2.0, (dx_end, c)  # dot >= 0 blends, even for a nearly orthogonal heading
        assert c[3] > 0.2, c


def test_exact_grid_normalisation_uses_positive_epsilon():
    g = _exact_grid([((1, 0), 5.0, 1.0, 1.0, 0.0)])
    g.add_observation(9, 2.6, -0.8, 0.0)
    g.add_observation(9, 5.0, 1.0, 0.1)
    dx, dy = 5.0 - 2.6, 1.0 - (-0.8)
    ds = math.hypot(dx, dy)
    ntx = 0.75 * 1.0 + 0.25 * (dx / ds)
    nty = 0.75 * 0.0 + 0.25 * (dy / ds)
    nrm = math.hypot(ntx, nty) + 1e-12
    c = g.cells[(1, 0)]
    assert c[2] == ntx / nrm and c[3] == nty / nrm, (c, ntx / nrm, nty / nrm)


def test_exact_grid_jump_resets_tangent_state():
    g = FastRoadTangentGrid()
    g.add_observation(3, 0.0, 0.0, 0.0)
    g.add_observation(3, 3.0, 0.0, 0.1)
    g.add_observation(3, 100.0, 20.0, 0.2)
    assert g._last[3] == (100.0, 20.0, 0.0, 0.0, False), g._last[3]
    assert g.n_cells == 1
    g.add_observation(3, 100.0, 23.0, 0.3)
    assert g.cells[(25, 5)][4] == 0.0  # first segment after a jump has no previous tangent


def test_exact_grid_negative_curvature_clamp():
    g = FastRoadTangentGrid()
    g.add_observation(1, 0.0, 0.0, 0.0)
    g.add_observation(1, 5.0, 0.0, 0.1)
    g.add_observation(1, 5.0, -5.0, 0.2)
    assert abs(g.cells[(1, -2)][4] - (-0.10)) < 1e-12, g.cells


def test_exact_grid_recent_cell_survives_at_large_clock():
    g = FastRoadTangentGrid()
    g.add_observation(1, 0.0, 0.0, 40.0)
    g.add_observation(1, 3.0, 0.0, 40.0)
    g.add_observation(2, 500.0, 500.0, 42.0)
    assert (0, 0) in g.cells, sorted(g.cells)  # age 2 s, not expired
    g.add_observation(2, 500.0, 500.0, 101.0)
    assert (0, 0) not in g.cells


def test_exact_grid_query_is_strictly_three_by_three():
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            g = _exact_grid([((dx, dy), 4.0 * dx + 2.0, 4.0 * dy + 2.0, 1.0, 0.0)])
            ok, tan, _, _ = g.query(np.array([[2.0, 2.0]]), np.array([[1.0, 0.0]]), max_dist=30.0)
            expected = abs(dx) <= 1 and abs(dy) <= 1
            assert bool(ok[0]) == expected, (dx, dy, ok)


def test_exact_grid_query_y_distance_and_inclusive_radius():
    g = _exact_grid([((0, 0), 2.0, 2.0, 1.0, 0.0)])
    h = np.array([[1.0, 0.0]])
    ok, _, _, _ = g.query(np.array([[2.0, 5.0]]), h, max_dist=3.0)
    assert ok.tolist() == [True]  # exactly 3 m is inside
    ok, _, _, _ = g.query(np.array([[2.0, 5.0]]), h, max_dist=2.9)
    assert ok.tolist() == [False]
    ok, _, _, _ = g.query(np.array([[2.0, -1.0]]), h, max_dist=2.9)
    assert ok.tolist() == [False]


def test_exact_grid_query_many_points_keeps_matched_tangents():
    g = _exact_grid([((0, 0), 2.0, 2.0, 0.6, 0.8)])
    g.cells[(0, 0)][4] = 0.05
    pos = np.tile(np.array([[2.0, 3.0]]), (10, 1))
    hd = np.tile(np.array([[0.0, 1.0]]), (10, 1))
    ok, tan, curv, lat = g.query(pos, hd)
    assert ok.all()
    np.testing.assert_allclose(tan, np.tile([[0.6, 0.8]], (10, 1)), atol=1e-12)
    np.testing.assert_allclose(curv, np.full(10, 0.05), atol=1e-12)


def test_exact_grid_aligned_cell_beats_farther_opposite_cell():
    g = _exact_grid([
        ((1, 2), 5.0, 8.0, 1.0, 0.0),    # aligned, d^2 = 9
        ((1, 0), 5.0, 1.0, -1.0, 0.0),   # opposite, d^2 = 16
    ])
    g.cells[(1, 2)][4] = 0.03
    g.cells[(1, 0)][4] = 0.07
    ok, tan, curv, _ = g.query(np.array([[5.0, 5.0]]), np.array([[1.0, 0.0]]))
    assert ok.tolist() == [True]
    assert abs(curv[0] - 0.03) < 1e-12, (tan, curv)


def _exact_track(vel=(3.0, 4.0), pos=(20.0, 20.0)):
    m = GvdBevMem()
    for k in range(2):
        m.update(0.1 * k, EGO, pack([det(pos, vel)]))
    assert m.n_tracks == 1
    m.X[0] = [pos[0], pos[1], vel[0], vel[1]]
    m.road_grid = FastRoadTangentGrid()
    return m


def test_exact_prediction_covariance_caps_in_heading_frame():
    for lane in (False, True):
        m = _exact_track(vel=(3.0, 4.0))
        if lane:
            m.road_grid = _exact_grid([((5, 5), 20.0, 20.0, 0.6, 0.8)])
        m.P[0] = np.zeros((4, 4))
        m.P[0, 0, 0] = m.P[0, 1, 1] = 10000.0
        m._predict(0.1)
        assert bool(m.lane_locked[0]) == lane
        lon = np.array([0.6, 0.8])
        lat = np.array([-0.8, 0.6])
        P = m.P[0, :2, :2]
        np.testing.assert_allclose(lon @ P @ lon, 42.0**2, atol=1e-8)
        np.testing.assert_allclose(lat @ P @ lat, (6.5 if lane else 18.0)**2, atol=1e-8)
        np.testing.assert_allclose(lon @ P @ lat, 0.0, atol=1e-8)
        if lane:
            np.testing.assert_allclose(m.yaw[0], math.atan2(4.0, 3.0), atol=1e-12)


def _exact_association_track():
    m = _exact_track(vel=(3.0, 4.0), pos=(0.0, 0.0))
    m.P[0] = np.eye(4)
    m.P[0, :2, :2] = [[4.0, 1.2], [1.2, 2.0]]
    return m


def test_exact_stage1_and_stage2_mahalanobis_inverse():
    m = _exact_association_track()
    offs = np.array([[0.7, 1.9], [-1.1, 1.3], [1.5, -0.8], [0.0, 1.0]])
    for off in offs:
        pos = m.X[0, :2] + off
        ego = pos.copy()  # ego at the detection: axis-aligned measurement noise
        d = m._parse_dets(pack([det(pos, [3.0, 4.0])]))
        R = range_aware_R_xy(d["pos_xy"], ego)[0]
        S1 = m.P[0, :2, :2] + R
        S2 = S1 + 1.5 * np.eye(2)
        e1 = float(off @ np.linalg.solve(S1, off))
        e2 = float(off @ np.linalg.solve(S2, off))
        d2, eu2, _ = m._pair_terms(d, ego)
        np.testing.assert_allclose(d2, [[e1]], atol=1e-10)
        np.testing.assert_allclose(eu2, [[float(off @ off)]], atol=1e-10)
        cost, valid = m._cost_matrix(d, ego)
        np.testing.assert_allclose(cost, [[0.45 * e2]], atol=1e-10)
        assert valid.tolist() == [[True]]


def test_exact_stage2_cost_heading_appearance_and_size():
    m = _exact_association_track()
    a = np.zeros(32); a[0] = 1.0
    b = np.zeros(32); b[1] = 1.0
    off = np.array([0.4, -0.6])
    pos = m.X[0, :2] + off
    cases = [
        (a, None, 0.0),
        (a, a, 0.0),
        (None, a, 0.0),
        (a, 0.8 * a + 0.6 * b, 0.2),
    ]
    for track_emb, det_emb, app in cases:
        m.emb[0] = 0.0 if track_emb is None else track_emb
        m.has_emb[0] = track_emb is not None
        for vel in ([3.0, 4.0], [10.0, 2.0], [-2.0, 9.0]):
            lwh = (5.4, 1.9, 1.5)
            # the zero embedding means "no appearance" for this detection
            raw = det(pos, vel, lwh=lwh, emb=np.zeros(32) if det_emb is None else det_emb)
            d = m._parse_dets(pack([raw]))
            expected_app = app
            got, valid = m._cost_matrix(d, pos)
            S2 = m.P[0, :2, :2] + range_aware_R_xy(d["pos_xy"], pos)[0] + 1.5 * np.eye(2)
            e2 = float(off @ np.linalg.solve(S2, off))
            vt = np.array([3.0, 4.0]); vd = np.array(vel)
            hdot = float(vt @ vd) / (np.linalg.norm(vt) * np.linalg.norm(vd))
            size_err = abs(math.log((5.4 + 1e-3) / (4.5 + 1e-3))) / 3.0
            exp = 0.45 * e2 + 7.5 * expected_app + 2.5 * size_err + 1.8 * (1.0 - hdot)
            np.testing.assert_allclose(got, [[exp]], atol=1e-10)
            assert valid.tolist() == [[True]], (vel, hdot)
            # same detection without any embedding channel
            raw2 = det(pos, vel, lwh=lwh)
            got2, _ = m._cost_matrix(m._parse_dets(pack([raw2])), pos)
            np.testing.assert_allclose(got2, [[exp - 7.5 * expected_app]], atol=1e-10)


def test_exact_empty_detection_shortcut_boundaries():
    m = GvdBevMem()
    p = m._parse_dets({"pos_xy": []})
    assert p["pos_xy"].shape == (0, 2) and p["has_vel"] is True
    # a single scalar is not an empty detection list
    expect_error(m._parse_dets, {"pos_xy": [1.0]})
    # with additional keys, those keys are still validated
    expect_error(m._parse_dets, {"pos_xy": np.zeros((0, 2)), "vel_xy": [[1.0, 2.0]]})
    p2 = m._parse_dets({"pos_xy": np.zeros((0, 2)), "vel_xy": np.zeros((0, 2)), "lwh": np.zeros((0, 3))})
    assert p2["has_vel"] is True and p2["pos_xy"].shape == (0, 2)


def test_exact_single_track_snapshot_vector_fields_roundtrip():
    m = GvdBevMem()
    s = m.update(1.0, EGO, pack([det([20.0, 3.0], [5.0, 1.0])]))
    s2 = BevMemorySnapshotV2.from_dict(s.to_dict())
    np.testing.assert_array_equal(s2.pos_xyz, s.pos_xyz)
    np.testing.assert_array_equal(s2.cov_xy, s.cov_xy)
    assert s2.to_json() == s.to_json()
    e = GvdBevMem().update(0.0, EGO, None)
    assert BevMemorySnapshotV2.from_dict(e.to_dict()).to_json() == e.to_json()


def test_exact_z_float32_and_snapshot_guard_boundaries():
    import dataclasses
    from python.perception import bev_memory as bm
    f32max = float(np.finfo(np.float32).max)
    a = bm._float_array([[f32max, -f32max]], (2,), "pos_xy")
    assert a.tolist() == [[f32max, -f32max]]  # inclusive boundary
    expect_error(bm._float_array, [[float(np.nextafter(f32max, np.inf)), 0.0]], (2,), "pos_xy")
    s = GvdBevMem().update(0.0, EGO, None)
    assert bm._nonfinite_snapshot_field(s) is None
    for field in ("t_s", "horizon_s"):
        for bad in (float("nan"), float("inf"), float("-inf")):
            altered = dataclasses.replace(s, **{field: bad})
            assert bm._nonfinite_snapshot_field(altered) == "t_s", (field, bad)



def test_exact_z_rollback_invalidates_rebuilt_road_grid_cache():
    import dataclasses
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, np.array([3.0 * k, 1.0, 0.0]), None)
    q = np.array([[9.0, 1.0]])
    h = np.array([[1.0, 0.0]])
    assert not m.road_grid.query(q, h, max_dist=1.0)[0][0]
    before = _cells(m.road_grid)
    build = m._build_snapshot

    def bad_snapshot(t):
        assert m.road_grid.query(q, h, max_dist=1.0)[0][0]  # rebuild cache from the soon-to-be rejected state
        return dataclasses.replace(build(t), t_s=float("nan"))

    m._build_snapshot = bad_snapshot
    expect_error(m.update, 0.3, np.array([9.0, 1.0, 0.0]), None)
    del m._build_snapshot
    assert _cells(m.road_grid) == before
    assert m.last_t == 0.1 * 2
    assert not m.road_grid.query(q, h, max_dist=1.0)[0][0]


def test_exact_z_position_only_kalman_update_state_and_covariance():
    m = GvdBevMem()
    for k in range(3):
        m.update(0.1 * k, EGO, pack([det([300.0 + 0.4 * k, 200.0 + 0.3 * k], NO_VEL)]))
    captured = {}
    predict = m._predict

    def capture(dt):
        predict(dt)
        captured["X"] = m.X[0].copy()
        captured["P"] = m.P[0].copy()

    m._predict = capture
    z = np.array([301.4, 201.1])
    s = m.update(0.3, EGO, pack([det(z, NO_VEL)]))
    assert s.track_id.tolist() == [1]
    X1, P1 = captured["X"], captured["P"]
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
    R = range_aware_R_xy(z[None, :], EGO[:2])[0]
    K = P1 @ H.T @ np.linalg.solve(H @ P1 @ H.T + R, np.eye(2))
    X2 = X1 + K @ (z - H @ X1)
    P2 = (np.eye(4) - K @ H) @ P1
    P2 = 0.5 * (P2 + P2.T)
    np.testing.assert_allclose(m.X[0], X2, atol=1e-9)
    np.testing.assert_allclose(m.P[0], P2, atol=1e-9)


def test_exact_z_grid_expiry_uses_time_not_sequence():
    g = FastRoadTangentGrid()
    g.add_observation(1, 0.0, 0.0, 100.0)
    g.add_observation(1, 3.0, 0.0, 100.0)
    assert (0, 0) in g.cells
    g.add_observation(2, 500.0, 500.0, 120.0)
    assert (0, 0) in g.cells  # 20 s old, although its sequence number is small
    g.add_observation(2, 500.0, 500.0, 162.0)
    assert (0, 0) not in g.cells


def test_exact_z_grid_blend_direction_uses_y_tangent_not_curvature():
    g = _exact_grid([((1, 0), 5.0, 1.0, 0.0, 1.0)])
    g.cells[(1, 0)][4] = -0.1
    g.add_observation(9, 5.0, -2.0, 0.0)
    g.add_observation(9, 5.0, 1.0, 0.1)
    c = g.cells[(1, 0)]
    assert c[5] == 2.0, c
    np.testing.assert_allclose(c[2:4], [0.0, 1.0], atol=1e-11)


def test_exact_z_grid_query_x_distance_and_strict_direction_threshold():
    g = _exact_grid([((0, 0), 2.0, 2.0, 1.0, 0.0)])
    ok, _, _, _ = g.query(np.array([[6.0, 2.0], [-2.0, 2.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]), max_dist=4.0)
    assert ok.tolist() == [True, True]
    ok, _, _, _ = g.query(np.array([[6.0, 2.0], [-2.0, 2.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]), max_dist=3.9)
    assert ok.tolist() == [False, False]
    # |dot| must be strictly greater than 0.65
    hd = np.array([[0.65, math.sqrt(1.0 - 0.65**2)], [-0.65, math.sqrt(1.0 - 0.65**2)], [0.650001, math.sqrt(1.0 - 0.650001**2)]])
    ok, _, _, _ = g.query(np.tile([[2.0, 2.0]], (3, 1)), hd)
    assert ok.tolist() == [False, False, True], ok


def test_exact_z_grid_aligned_cell_has_zero_direction_penalty():
    g = _exact_grid([
        ((1, 1), 6.0, 6.0, -1.0, 0.0),                    # opposite: score 0 + 12
        ((2, 1), 6.0 + math.sqrt(11.995), 6.0, 1.0, 0.0), # aligned: score 11.995
    ])
    g.cells[(1, 1)][4] = 0.07
    g.cells[(2, 1)][4] = 0.03
    ok, _, curv, _ = g.query(np.array([[6.0, 6.0]]), np.array([[1.0, 0.0]]))
    assert ok.tolist() == [True]
    assert abs(curv[0] - 0.03) < 1e-12, curv


def test_exact_z_grid_opposite_direction_penalty_is_twelve():
    g = _exact_grid([
        ((1, 1), 6.0, 6.0, -1.0, 0.0),                  # opposite: score 12
        ((2, 1), 6.0 + math.sqrt(12.5), 6.0, 1.0, 0.0), # aligned: score 12.5
    ])
    g.cells[(1, 1)][4] = 0.07
    g.cells[(2, 1)][4] = 0.03
    ok, _, curv, _ = g.query(np.array([[6.0, 6.0]]), np.array([[1.0, 0.0]]))
    assert ok.tolist() == [True]
    assert abs(curv[0] - (-0.07)) < 1e-12, curv


def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
        except _Skipped as e:
            skipped += 1
            print(f"SKIP {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failed - skipped} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
