#!/usr/bin/env python3
"""P11A calibrated epistemic head: invariant, property and fuzz tests.

Modules: python/perception/epistemic_heads.py, python/train/fit_epistemic_cal.py.

Invariants:
I1  Finite outputs: p_consistent, p_raw, epistemic_std never NaN/inf, for any
    input (including NaN, inf, huge, wrong shape, non-numeric).
I2  Probabilities in [0, 1]; epistemic_std >= 0.
I3  Calibration map monotone non-decreasing; calibrated output is monotone
    non-decreasing in the raw probability.
I4  Shapes/dtypes: outputs FP32 of length n for (n, F) input; valid is bool.
I5  Deterministic: same fit data -> identical parameters and outputs.
I6  fit -> save -> load round trip is lossless (bit-identical outputs).
I7  Degenerate inputs handled explicitly: empty batch -> empty output;
    invalid rows -> valid=False, p=0.5, epistemic_std = fit max; empty fit
    set / NaN fit data / non-binary labels -> EpistemicInputError; all-one-
    class, single sample, constant features fit without error.
I8  No control output; no import of safety-path modules.
I9  Labels are ego-path consistency (future ego poses), named as such.

Real clips (optional, skipped visibly when absent):
  clip015      /workspace/rv-preview-run/clips/clip015
  clip000_ctrl /workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa

hypothesis is dev-only; without it the property checks skip visibly.

    py -3 scripts/test_epistemic_heads.py
"""
from __future__ import annotations

import ast
import json
import math
import os
import unittest
import sys
import contextlib
import io
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.perception import epistemic_heads as eh  # noqa: E402
from python.train import fit_epistemic_cal as fc  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dependency
    given = None

F = eh.N_FEATURES
REAL = {
    "clip015": Path("/workspace/rv-preview-run/clips/clip015"),
    "clip000_ctrl": Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"),
}


def _data(n: int = 80, seed: int = 0, sep: float = 1.5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, F)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 3] + rng.normal(scale=0.5, size=n) > 0).astype(np.float64)
    x[:, 1] += sep * y.astype(np.float32)
    return x, y


def _head(n: int = 80, seed: int = 0):
    x, y = _data(n, seed)
    return eh.fit_head(x, y), x, y


def _check_output(o, n: int) -> None:
    for a in (o.p_consistent, o.p_raw, o.epistemic_std):
        assert a.dtype == np.float32, a.dtype
        assert a.shape == (n,), (a.shape, n)
        assert np.all(np.isfinite(a)), a
    assert o.valid.dtype == bool and o.valid.shape == (n,)
    assert np.all((o.p_consistent >= 0.0) & (o.p_consistent <= 1.0))
    assert np.all((o.p_raw >= 0.0) & (o.p_raw <= 1.0))
    assert np.all(o.epistemic_std >= 0.0)
    assert o.label_kind == "ego_path_consistency"


# ---- example checks -----------------------------------------------------

def check_basic_fit_and_outputs() -> None:
    h, x, y = _head()
    o = h.predict(x)
    _check_output(o, len(x))
    assert o.valid.all()
    assert eh.auroc(y, o.p_consistent) > 0.8
    assert h.iso.is_monotone()
    o1 = h.predict(x[0])
    _check_output(o1, 1)
    assert o1.p_consistent[0] == o.p_consistent[0]


def check_feature_vector() -> None:
    sig = dict(lane_conf=0.5, path_conf=0.7, path_drivable=True, n_lane_polys=2, lane_curv=1.0,
               max_det_conf=0.3, n_veh_dets=10, ego_speed=10.0, ego_yaw_rate=-5.0,
               luma_mean=0.4, bright_frac=0.1, luma_std=0.2)
    v = eh.feature_vector(sig)
    assert v.dtype == np.float32 and v.shape == (F,)
    assert v[4] == 3.0 and v[8] == -3.0  # clipped
    assert v[6] == 2.0 and abs(v[7] - 0.5) < 1e-6
    for bad in (float("nan"), float("inf"), None, "x", [1.0], 10 ** 400):
        s = dict(sig)
        s["lane_conf"] = bad
        try:
            eh.feature_vector(s)
        except eh.EpistemicInputError:
            pass
        else:
            raise AssertionError("accepted bad signal %r" % (bad,))
    s = dict(sig)
    del s["luma_std"]
    try:
        eh.feature_vector(s)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("missing key accepted")
    try:
        eh.feature_vector([1, 2])
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("non-dict accepted")


def check_invalid_inputs_marked() -> None:
    h, x, _ = _head()
    bad = x.copy()
    bad[3, 2] = np.nan
    bad[5, 7] = np.inf
    bad[6, 1] = -np.inf
    o = h.predict(bad)
    _check_output(o, len(bad))
    assert list(np.flatnonzero(~o.valid)) == [3, 5, 6]
    for i in (3, 5, 6):
        assert o.p_consistent[i] == 0.5 and o.p_raw[i] == 0.5
        assert o.epistemic_std[i] == np.float32(h.max_epi_std)
    good = h.predict(x)
    ok = o.valid
    assert np.array_equal(o.p_consistent[ok], good.p_consistent[ok])
    for weird in ("abc", None, [["a"] * F], np.zeros((2, F + 1)), np.zeros((2, 3, F)),
                  np.zeros(F + 2), 3.5, {"x": 1}):
        ow = h.predict(weird)
        assert not ow.valid.any(), weird
        _check_output(ow, len(ow))
        assert np.all(ow.p_consistent == 0.5)
    e = h.predict(np.zeros((0, F), np.float32))
    _check_output(e, 0)
    e2 = h.predict(np.zeros(0))
    _check_output(e2, 0)
    big = np.full((3, F), 1e300)
    ob = h.predict(big)
    _check_output(ob, 3)
    ints = np.ones((2, F), dtype=np.int64) * 10 ** 18
    _check_output(h.predict(ints), 2)


def check_degenerate_fits() -> None:
    x, y = _data(30, 1)
    for yy in (np.zeros(30), np.ones(30)):
        h = eh.fit_head(x, yy)
        o = h.predict(x)
        _check_output(o, 30)
        target = float(yy[0])
        assert np.all(np.abs(o.p_consistent - target) < 0.2), (target, o.p_consistent)
    h1 = eh.fit_head(x[:1], y[:1])
    _check_output(h1.predict(x), 30)
    hc = eh.fit_head(np.ones((10, F)), np.array([0, 1] * 5, dtype=float))
    _check_output(hc.predict(np.ones((4, F))), 4)
    hcs = eh.fit_head(x, y)
    oc = hcs.predict(np.tile(x[:1], (5, 1)))
    assert np.all(oc.p_consistent == oc.p_consistent[0])

    def rejects(xx, yy, **kw):
        try:
            eh.fit_head(xx, yy, **kw)
        except eh.EpistemicInputError:
            return
        raise AssertionError("fit accepted bad input")

    rejects(np.zeros((0, F)), np.zeros(0))
    xn = x.copy()
    xn[2, 2] = np.nan
    rejects(xn, y)
    xi = x.copy()
    xi[2, 2] = np.inf
    rejects(xi, y)
    rejects(x, np.full(len(y), np.nan))
    rejects(x, np.full(len(y), 0.5))
    rejects(x, y[:-1])
    rejects(x[:, :3], y)
    rejects(x, y, l2=0.0)
    rejects(x, y, l2=float("nan"))
    rejects([["a"] * F], [1])
    rejects(np.zeros(F - 1), [1])


def check_roundtrip(tmp: Path) -> None:
    h, x, _ = _head(60, 3)
    p = tmp / "head.json"
    fc.save_head(h, p)
    raw = p.read_bytes()
    assert all(b < 128 for b in raw)
    h2 = fc.load_head(p)
    probe = np.concatenate([x, np.random.default_rng(9).normal(scale=5, size=(50, F)).astype(np.float32),
                            np.full((2, F), np.nan, np.float32)])
    a, b = h.predict(probe), h2.predict(probe)
    for k in ("p_consistent", "p_raw", "epistemic_std", "valid"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert h.to_dict() == h2.to_dict()
    d = json.loads(raw.decode("ascii"))
    for mutate in (
        lambda d: d.update(schema="other"),
        lambda d: d.update(label_kind="lane_accuracy"),
        lambda d: d.update(feature_names=list(reversed(d["feature_names"]))),
        lambda d: d.update(iso_y=list(reversed(sorted(d["iso_y"], key=float.fromhex))) if len(set(d["iso_y"])) > 1 else d.update(scale=["0x0.0p+0"] * F)),
        lambda d: d.update(scale=["0x0.0p+0"] * F),
        lambda d: d.update(precision=["0x0.0p+0"] * ((F + 1) ** 2)),
        lambda d: d.update(bias="nan"),
        lambda d: d.update(weights=d["weights"][:-1]),
        lambda d: d.update(iso_x=d["iso_x"][:-1]),
        lambda d: d.update(max_epi_std=float(-1.0).hex()),
    ):
        dd = json.loads(raw.decode("ascii"))
        mutate(dd)
        try:
            eh.EpistemicFusedHead.from_dict(dd)
        except eh.EpistemicInputError:
            continue
        raise AssertionError("corrupt head file accepted: %r" % (dd.get("schema"),))


def check_determinism() -> None:
    x, y = _data(70, 4)
    a = eh.fit_head(x, y)
    b = eh.fit_head(x.copy(), y.copy())
    assert a.to_dict() == b.to_dict()


def check_metrics() -> None:
    lo, hi = eh.wilson_ci(38, 41)
    # reference values computed independently from the Wilson formula
    assert abs(lo - 0.8057255) < 1e-6 and abs(hi - 0.9748022) < 1e-6, (lo, hi)
    lo, hi = eh.wilson_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 0.5
    lo, hi = eh.wilson_ci(10, 10)
    assert hi == 1.0 and 0.5 < lo < 1.0
    assert all(math.isnan(v) for v in eh.wilson_ci(0, 0))
    try:
        eh.wilson_ci(5, 4)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("wilson accepted k > n")
    assert eh.auroc([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2]) == 1.0
    assert eh.auroc([1, 0], [0.1, 0.9]) == 0.0
    assert eh.auroc([1, 0], [0.5, 0.5]) == 0.5
    assert math.isnan(eh.auroc([1, 1], [0.5, 0.2]))
    assert eh.binary_ece([0.2, 0.2], [0, 0]) > 0.19
    assert eh.brier([1.0, 0.0], [1, 0]) == 0.0
    assert math.isnan(eh.brier([], []))
    # PAVA: known example
    fit = eh.pava(np.array([1.0, 0.0, 1.0]), np.ones(3))
    assert np.allclose(fit, [0.5, 0.5, 1.0]), fit


def check_future_ego_reference() -> None:
    # straight line along +y: lateral offset 0
    rows = [{"ego": {"pos": [0.0, float(i), 0.0], "dir": [0.0, 1.0, 0.0]}} for i in range(30)]
    assert abs(fc.future_ego_x_at(rows, 0)) < 1e-12
    # heading +x (east): forward is +x, right is -y? right = (fwd_y, -fwd_x) = (0, -1)
    rows = [{"ego": {"pos": [float(i), 0.0, 0.0], "dir": [1.0, 0.0, 0.0]}} for i in range(30)]
    assert abs(fc.future_ego_x_at(rows, 0)) < 1e-12
    # drift right: heading +y, path moves to +x
    rows = [{"ego": {"pos": [0.1 * i, float(i), 0.0], "dir": [0.0, 1.0, 0.0]}} for i in range(30)]
    assert abs(fc.future_ego_x_at(rows, 0) - 1.0) < 1e-9
    # too short
    assert fc.future_ego_x_at(rows, 25) is None
    assert fc.future_ego_x_at([{"ego": {}}], 0) is None
    recs = [{"frame": 0, "x_path_10m": 0.0, "x_future_ego_10m": 0.5, **_sig()}]
    _, y, _ = fc.records_to_xy(recs)
    assert y.tolist() == [1.0]
    recs[0]["x_future_ego_10m"] = 1.5
    _, y, _ = fc.records_to_xy(recs)
    assert y.tolist() == [0.0]
    recs[0]["x_future_ego_10m"] = None
    x, y, _ = fc.records_to_xy(recs)
    assert len(y) == 0 and x.shape == (0, F)
    assert eh.LABEL_KIND == "ego_path_consistency"


def _sig() -> dict:
    return dict(lane_conf=0.5, path_conf=0.7, path_drivable=True, n_lane_polys=2, lane_curv=0.0,
                max_det_conf=0.3, n_veh_dets=1, ego_speed=10.0, ego_yaw_rate=0.0,
                luma_mean=0.4, bright_frac=0.1, luma_std=0.2)


def check_progress_and_detection_audit() -> None:
    recs = [{"ego_speed": v} for v in (0.0, 0.4, 0.5, 3.0)]
    p = fc.progress_evaluator(recs)
    assert p["moving_frames"] == 2 and p["n_frames"] == 4
    d = fc.detection_audit([])
    assert d["n_scored"] == 0
    rec = {"traffic_logged": True, "traffic_ego": [{"x": 0.0, "y": 20.0, "id": 1}],
           "veh_dets": [[0.0, 21.0, 0.6]]}
    d = fc.detection_audit([rec])
    assert d["hits"] == 1 and d["n_scored"] == 1
    rec2 = dict(rec, veh_dets=[[0.0, 45.0, 0.9]])
    d = fc.detection_audit([rec2])
    assert d["hits"] == 0
    d = fc.detection_audit([dict(rec, veh_dets=[])])
    assert d["n_lead_frames_no_vehicle_det"] == 1 and d["n_scored"] == 0


def check_no_control_or_safety_refs() -> None:
    banned_mods = ("control", "actuate", "engage", "heartbeat", "run_vision", "cipv", "speed")
    banned_ids = ("heartbeat", "engage", "aeb", "actuate", "brake", "steer", "throttle")
    for rel in ("python/perception/epistemic_heads.py", "python/train/fit_epistemic_cal.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert all(ord(c) < 128 for c in src), rel + " not ASCII"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                names = []
            for nm in names:
                assert not any(b in nm.lower() for b in banned_mods), (rel, nm)
            if isinstance(node, ast.Name):
                assert node.id.lower() not in banned_ids, (rel, node.id)
            if isinstance(node, ast.Attribute):
                assert node.attr.lower() not in banned_ids, (rel, node.attr)
    h, x, _ = _head()
    o = h.predict(x)
    fields = set(vars(o))
    assert fields == {"p_consistent", "p_raw", "epistemic_std", "valid", "label_kind"}, fields


def check_seeded_fuzz() -> None:
    """Seeded fuzz over weird inputs: invariants I1, I2, I4, I7 must hold."""
    rng = np.random.default_rng(20261229)
    h, x, _ = _head()
    specials = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1e300, -1e300, 1e-45, 3.4e38]
    for it in range(400):
        n = int(rng.integers(0, 12))
        dt = rng.choice([np.float32, np.float64])
        with np.errstate(over="ignore"):
            m = rng.normal(scale=float(rng.choice([1.0, 1e3, 1e30])), size=(n, F)).astype(dt)
            for _ in range(int(rng.integers(0, 4))):
                if n:
                    m[int(rng.integers(0, n)), int(rng.integers(0, F))] = specials[int(rng.integers(0, len(specials)))]
        o = h.predict(m)
        _check_output(o, n)
        finite_rows = np.all(np.isfinite(m.astype(np.float64)), axis=1)
        assert np.array_equal(o.valid, finite_rows), (it, m)
        if n:
            lst = m.tolist()
            o2 = h.predict(lst)
            assert np.array_equal(o2.p_consistent, o.p_consistent)
    # degenerate fit sets
    for it in range(60):
        n = int(rng.integers(1, 25))
        xx = rng.normal(size=(n, F))
        if it % 3 == 0:
            xx[:] = rng.normal()
        mode = it % 4
        yy = np.zeros(n) if mode == 0 else np.ones(n) if mode == 1 else rng.integers(0, 2, n).astype(float)
        hh = eh.fit_head(xx, yy)
        assert hh.iso.is_monotone()
        _check_output(hh.predict(rng.normal(size=(7, F))), 7)
        grid = np.linspace(0, 1, 101)
        cv = hh.iso(grid)
        assert np.all(np.diff(cv) >= -1e-12), "calibration map not monotone"



def check_golden_fit_reference() -> None:
    """Pin the fitted parameters and outputs of a fixed seeded fit (regression
    guard for the Newton logistic solve, default L2, Laplace precision and
    the logit sign). Reference values recorded from the reviewed implementation."""
    rng = np.random.default_rng(123)
    n = 60
    x = rng.normal(size=(n, F))
    y = (x[:, 0] + 0.3 * x[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(float)
    h = eh.fit_head(x, y)
    w_ref = np.array([2.8708687907742507, 0.45528985662979526, -0.0545344701529625,
                      0.4951985523398719, -0.35528148060879766, -0.08923270637287742,
                      -0.07520787561975678, 0.00392145261060956, 0.5504557553117136,
                      -0.01408122999215223, 0.05498768219324576, 0.2750976799257213])
    assert np.allclose(h.weights, w_ref, rtol=0, atol=1e-9), h.weights
    assert abs(h.bias - 0.32151015559717666) < 1e-9, h.bias
    probe = rng.normal(size=(5, F))
    o = h.predict(probe)
    assert np.allclose(o.p_raw, [0.9670828, 0.5086559, 0.0070395316, 0.33140877, 0.4059191],
                       rtol=0, atol=2e-6), o.p_raw
    assert np.allclose(o.p_consistent, [1.0, 0.6, 0.0, 0.0, 0.6], rtol=0, atol=2e-6), o.p_consistent
    assert np.allclose(o.epistemic_std, [1.569252, 1.2853426, 1.7463578, 1.1960407, 1.3420898],
                       rtol=0, atol=2e-6), o.epistemic_std
    # explicit l2 equals the default
    assert eh.fit_head(x, y, l2=1.0).to_dict() == h.to_dict()
    # Newton solve reaches the optimum: gradient of the penalized loss ~ 0
    mean, scale = h.mean, h.scale
    z = (x - mean) / scale
    phi = np.concatenate([z, np.ones((n, 1))], axis=1)
    theta = np.concatenate([h.weights, [h.bias]])
    pr = eh.sigmoid(phi @ theta)
    reg = np.ones(F + 1)
    reg[-1] = 0.0
    g = phi.T @ (pr - y) + reg * theta
    assert float(np.max(np.abs(g))) < 1e-8, g


def check_small_contract_details() -> None:
    assert eh.SCHEMA == "gvd.epistemic_heads.v1"
    h, x, _ = _head()
    assert len(h.predict(None)) == 0
    assert len(h.predict("abc")) == 1
    # list inputs to the numeric helpers
    assert np.allclose(eh.sigmoid([0, 1, 2]), [0.5, 0.7310585786300049, 0.8807970779778823])
    assert np.allclose(eh.pava([1, 0, 1], [1, 1, 1]), [0.5, 0.5, 1.0])
    iso = eh.fit_isotonic([0, 1, 1, 0], [0, 1, 0, 1])
    assert np.allclose(iso.x, [0.0, 1.0]) and np.allclose(iso.y, [0.5, 0.5]), (iso.x, iso.y)
    iso2 = eh.fit_isotonic([[0.1], [0.9]], [[0], [1]])
    assert np.allclose(iso2.y, [0.0, 1.0])
    # near-constant column (0 < std <= 1e-6) is treated as constant: scale 1
    xx, yy = _data(60, 5)
    xx = xx.astype(np.float64)
    xx[:, 5] = 1.0 + np.random.default_rng(1).normal(scale=3e-7, size=60)
    assert 0.0 < xx[:, 5].std() <= 1e-6
    hh = eh.fit_head(xx, yy)
    assert hh.scale[5] == 1.0, hh.scale[5]
    xx[:, 6] = 1.0
    # std just above 1e-6 is NOT treated as constant
    xx[:, 7] = 1.0 + np.random.default_rng(2).normal(scale=1.5e-6, size=60)
    assert 1e-6 < xx[:, 7].std() < 2e-6, xx[:, 7].std()
    hh = eh.fit_head(xx, yy)
    assert abs(hh.scale[7] - xx[:, 7].std()) < 1e-18, hh.scale[7]
    # pava accepts plain lists
    assert np.allclose(eh.pava([3.0, 1.0, 2.0], [1.0, 1.0, 1.0]), [2.0, 2.0, 2.0])
    hh = eh.fit_head(xx, yy)
    assert hh.scale[6] == 1.0


def check_contract_pins_and_metrics() -> None:
    """Pin documented constants, invalid-input output lengths, and metric values."""
    assert eh.FEATURE_NAMES == (
        "lane_conf", "path_conf", "path_drivable", "n_lane_polys_div4",
        "lane_curv_x20_clipped", "max_det_conf", "n_veh_dets_div5", "ego_speed_div20",
        "ego_yaw_rate_x3_clipped", "luma_mean", "bright_frac", "luma_std")
    assert eh.LABEL_KIND == "ego_path_consistency"
    assert eh.CONSISTENCY_TOL_M == 1.0 and eh.LOOKAHEAD_M == 10.0
    h, x, y = _head()
    # invalid shapes: one output row per input row
    assert len(h.predict(None)) == 0
    assert len(h.predict("abc")) == 1
    assert len(h.predict([[0.0] * (F + 1)] * 3)) == 3
    assert len(h.predict(np.zeros((4, F + 2)))) == 4
    assert len(h.predict([["a"] * F, ["b"] * F])) == 2
    assert len(h.predict(np.zeros((2, 3, F)))) == 2
    bad_obj = np.empty(3, dtype=object)
    for i in range(3):
        bad_obj[i] = [0.0] * F
    assert len(h.predict(bad_obj)) == 3
    assert len(h.predict([])) == 0, len(h.predict([]))
    # flat lists / 1-D arrays of scalars are one bad row
    assert len(h.predict([1.0, 2.0, 3.0])) == 1
    assert len(h.predict(["a", "b"])) == 1
    assert len(h.predict(np.array(["a", "b"], dtype=object))) == 1
    assert len(h.predict(np.zeros(3))) == 1
    assert len(h.predict(np.zeros((0, F + 1)))) == 0
    # default ECE bin count is 10 (seeded sample; 11 bins gives 0.2447)
    pe = [0.40455184, 0.19851304, 0.09075305, 0.58033239, 0.29869613,
          0.67199488, 0.19951544, 0.94211311, 0.36511017, 0.10549528,
          0.62910815, 0.92715455, 0.44037715, 0.95459049, 0.49989581,
          0.42522862, 0.62021345, 0.99509651, 0.94894367, 0.46004514,
          0.75772885, 0.4974227, 0.52931216, 0.7857857, 0.41465585,
          0.73448357, 0.71114288, 0.93205969, 0.11493263, 0.72901512]
    ye = [0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 0., 1., 1., 0., 1.,
          1., 1., 0., 1., 1., 0., 1., 0., 1., 0., 1., 0., 1.]
    assert abs(eh.binary_ece(pe, ye) - 0.17556346466666667) < 1e-12, eh.binary_ece(pe, ye)
    # corrupt saved heads: iso values outside [0, 1] on either side rejected
    d0 = h.to_dict()
    for bad in (1.5, -0.5):
        dd = json.loads(json.dumps(d0))
        dd["iso_y"] = list(dd["iso_y"])
        dd["iso_y"][-1] = float(bad).hex()
        dd["iso_y"] = sorted(dd["iso_y"], key=float.fromhex)
        try:
            eh.EpistemicFusedHead.from_dict(dd)
        except eh.EpistemicInputError:
            pass
        else:
            raise AssertionError("iso value %r accepted" % bad)
    # column-vector inputs are flattened like 1-D inputs
    col_p = np.array([[0.1], [0.9], [0.5]])
    col_y = np.array([[0.0], [1.0], [1.0]])
    a = eh.fit_isotonic(col_p, col_y)
    b = eh.fit_isotonic(col_p.ravel(), col_y.ravel())
    assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)
    assert eh.brier(col_p, col_y) == eh.brier(col_p.ravel(), col_y.ravel())
    assert eh.binary_ece(col_p, col_y) == eh.binary_ece(col_p.ravel(), col_y.ravel())
    zc = np.random.default_rng(3).normal(size=(20, F))
    yc = (zc[:, 0] > 0).astype(float)
    w_a, b_a = eh.fit_logistic(zc, yc.reshape(-1, 1))
    w_b, b_b = eh.fit_logistic(zc, yc)
    assert np.allclose(w_a, w_b) and abs(b_a - b_b) < 1e-12
    # single-sample isotonic map is constant at that label
    one = eh.fit_isotonic([0.3], [1.0])
    assert len(one.x) == 1 and np.allclose(one([0.0, 0.3, 1.0]), [1.0, 1.0, 1.0]), (one.x, one.y)
    one0 = eh.fit_isotonic([0.7], [0.0])
    assert np.allclose(one0([0.2, 0.9]), [0.0, 0.0])
    # a single 1-D feature row is a valid fit set
    h1d = eh.fit_head([0.1] * F, [1.0])
    assert h1d.n_fit == 1
    h1d = eh.fit_head(np.zeros(F), [0.0])
    assert h1d.n_fit == 1
    # 1-D fit input must have exactly N_FEATURES entries
    for bad_x in (np.zeros(F - 1), np.zeros(F + 1), np.zeros(0)):
        try:
            eh.fit_head(bad_x, [1.0])
        except eh.EpistemicInputError:
            pass
        else:
            raise AssertionError("1-D fit input accepted")
    # column input (F, 1) is not a valid (n, F) matrix unless n == F
    try:
        eh.fit_head(np.zeros((F, 1)), [1.0] * F)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("column fit input accepted")
    # metrics with known values
    assert abs(eh.binary_ece([0.05, 0.15, 0.95, 0.85], [0, 1, 1, 1]) - 0.275) < 1e-12, eh.binary_ece([0.05, 0.15, 0.95, 0.85], [0, 1, 1, 1])
    assert abs(eh.binary_ece([1.0, 0.0], [1, 0])) < 1e-12
    assert abs(eh.binary_ece([0.0, 1.0], [1, 0]) - 1.0) < 1e-12
    assert abs(eh.binary_ece([0.3, 0.3, 0.3], [1, 0, 0]) - abs(0.3 - 1.0 / 3.0)) < 1e-12
    assert math.isnan(eh.binary_ece([], []))
    assert abs(eh.brier([0.5, 0.5], [1, 0]) - 0.25) < 1e-12
    assert abs(eh.auroc([1, 0, 1, 0], [0.5, 0.5, 0.7, 0.1]) - 0.875) < 1e-12
    assert eh.auroc([1, 1, 0], [0.2, 0.3, 0.1]) == 1.0
    lo, hi = eh.wilson_ci(1, 2)
    assert abs(lo - 0.0945312) < 1e-6 and abs(hi - 0.9054688) < 1e-6, (lo, hi)
    lo, hi = eh.wilson_ci(np.int64(3), np.int64(10))
    assert 0.0 < lo < 0.3 < hi < 0.7
    # empty isotonic map is identity
    iso = eh.fit_isotonic([], [])
    assert len(iso.x) == 0 and np.allclose(iso([0.2, 0.8]), [0.2, 0.8])
    # list inputs to fit helpers
    z = np.random.default_rng(3).normal(size=(20, F))
    yy = (z[:, 0] > 0).astype(float)
    w1, b1 = eh.fit_logistic(z, yy)
    w2, b2 = eh.fit_logistic(z.tolist(), yy.tolist())
    assert np.allclose(w1, w2) and abs(b1 - b2) < 1e-12
    assert np.allclose(eh.laplace_precision(z, w1, b1), eh.laplace_precision(z.tolist(), w1, b1))
    # FP32 reporting: calibrated output is a function of the reported FP32 raw value
    rows = [[0.0] * F, [0.0] * F, [0.0] * F]
    rows[2][10] = 1.1920928955078125e-07
    hh = eh.fit_head(np.array(rows), np.array([0.0, 1.0, 0.0]))
    oo = hh.predict(np.array(rows))
    for i in range(3):
        for j in range(3):
            if oo.p_raw[i] == oo.p_raw[j]:
                assert oo.p_consistent[i] == oo.p_consistent[j]
    # huge finite input: epistemic std saturates finite in FP32
    for v in (3.4e38, 1e39, 1e100):
        big = np.zeros((1, F))
        big[0, [0, 1, 4, 11]] = v
        with np.errstate(all="ignore"):
            ob = h.predict(big)
        assert np.all(np.isfinite(ob.epistemic_std)), (v, ob.epistemic_std)
        assert ob.epistemic_std[0] > 1e30, (v, ob.epistemic_std)
    # invalid rows report the fit-time maximum epistemic std, which is > 0
    assert h.max_epi_std > 1e-3, h.max_epi_std
    oi = h.predict(np.full((2, F), np.nan))
    assert np.all(oi.epistemic_std == np.float32(h.max_epi_std)) and np.all(oi.epistemic_std > 0)


def check_feature_vector_exact_and_invalid_praw() -> None:
    base = dict(lane_conf=0.5, path_conf=0.7, path_drivable=True, n_lane_polys=2, lane_curv=0.1,
                max_det_conf=0.3, n_veh_dets=10, ego_speed=10.0, ego_yaw_rate=0.5,
                luma_mean=0.4, bright_frac=0.1, luma_std=0.2)
    v = eh.feature_vector(base)
    exp = np.array([0.5, 0.7, 1.0, 0.5, 2.0, 0.3, 2.0, 0.5, 1.5, 0.4, 0.1, 0.2], dtype=np.float32)
    assert np.allclose(v, exp, rtol=0, atol=1e-6), v
    v0 = eh.feature_vector(dict(base, path_drivable=False))
    assert v0[2] == 0.0
    vn = eh.feature_vector(dict(base, lane_curv=-0.1, ego_yaw_rate=-0.5))
    assert abs(vn[4] + 2.0) < 1e-6 and abs(vn[8] + 1.5) < 1e-6, vn
    vc = eh.feature_vector(dict(base, lane_curv=-1.0, ego_yaw_rate=-5.0))
    assert vc[4] == -3.0 and vc[8] == -3.0, vc
    vp = eh.feature_vector(dict(base, lane_curv=1.0, ego_yaw_rate=5.0))
    assert vp[4] == 3.0 and vp[8] == 3.0, vp
    h, x, _ = _head()
    for weird in ("abc", [[0.0] * (F + 1)] * 2, np.zeros((3, F + 1))):
        ow = h.predict(weird)
        assert not ow.valid.any()
        assert np.all(ow.p_consistent == 0.5) and np.all(ow.p_raw == 0.5), (ow.p_consistent, ow.p_raw)
        assert np.all(ow.epistemic_std == np.float32(h.max_epi_std))
    # two-knot isotonic map interpolates
    iso = eh.fit_isotonic([0.2, 0.8], [0.0, 1.0])
    assert len(iso.x) == 2
    assert np.allclose(iso([0.2, 0.5, 0.8]), [0.0, 0.5, 1.0]), iso([0.2, 0.5, 0.8])
    # weighted PAVA with unequal weights: [1, 0] with weights 3 and 1 -> 0.75
    assert np.allclose(eh.pava([1.0, 0.0], [3.0, 1.0]), [0.75, 0.75]), eh.pava([1.0, 0.0], [3.0, 1.0])
    # isotonic tie pooling uses means: score 0.5 twice with labels 1 and 0 -> 0.5
    t = eh.fit_isotonic([0.5, 0.5, 0.9], [1.0, 0.0, 1.0])
    assert np.allclose(t.y, [0.5, 1.0]), t.y

# ---- hypothesis properties ----------------------------------------------

finite_f = None
if given is not None:
    finite_f = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False, width=32)
    any_f = st.one_of(finite_f, st.sampled_from([float("nan"), float("inf"), float("-inf"),
                                                 1e300, -1e300, 3.4e38]))
    row_finite = st.lists(finite_f, min_size=F, max_size=F)
    row_any = st.lists(any_f, min_size=F, max_size=F)

    _H, _X, _Y = _head(90, 7)

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(rows=st.lists(row_any, max_size=20))
    def prop_outputs_finite_bounded(rows):
        m = np.array(rows, dtype=np.float64).reshape(len(rows), F)
        o = _H.predict(m)
        _check_output(o, len(rows))
        exp = np.all(np.isfinite(m), axis=1) if len(rows) else np.zeros(0, bool)
        assert np.array_equal(o.valid, exp)
        for i in np.flatnonzero(~exp):
            assert o.p_consistent[i] == 0.5

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(rows=st.lists(row_finite, min_size=1, max_size=12), dtype=st.sampled_from([np.float32, np.float64]))
    def prop_batch_equals_rows_and_dtype_agnostic(rows, dtype):
        m = np.array(rows, dtype=np.float64)
        a = _H.predict(m.astype(dtype))
        b = [_H.predict(r).p_consistent[0] for r in m]
        assert np.array_equal(a.p_consistent, np.array(b, dtype=np.float32))
        c = _H.predict(m.astype(np.float32))
        d = _H.predict(m.astype(np.float64))
        assert np.array_equal(c.p_consistent, d.p_consistent)

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(data=st.data())
    def prop_calibration_monotone(data):
        n = data.draw(st.integers(1, 60))
        xs = data.draw(st.lists(st.floats(0, 1), min_size=n, max_size=n))
        ys = data.draw(st.lists(st.sampled_from([0.0, 1.0]), min_size=n, max_size=n))
        iso = eh.fit_isotonic(np.array(xs), np.array(ys))
        assert iso.is_monotone()
        grid = np.linspace(-0.5, 1.5, 401)
        v = iso(grid)
        assert np.all(np.diff(v) >= -1e-12)
        assert np.all((v >= 0) & (v <= 1))
        # permutation invariance (ties pooled)
        perm = data.draw(st.permutations(list(range(n))))
        iso2 = eh.fit_isotonic(np.array(xs)[perm], np.array(ys)[perm])
        assert np.allclose(iso(grid), iso2(grid))

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(rows=st.lists(row_finite, min_size=1, max_size=40),
           labels=st.lists(st.sampled_from([0.0, 1.0]), min_size=1, max_size=40))
    def prop_fit_degenerate_ok_and_monotone(rows, labels):
        n = min(len(rows), len(labels))
        m = np.array(rows[:n], dtype=np.float64)
        y = np.array(labels[:n], dtype=np.float64)
        h = eh.fit_head(m, y)
        assert h.iso.is_monotone()
        o = h.predict(m)
        _check_output(o, n)
        # calibrated probability is a non-decreasing function of raw probability
        order = np.argsort(o.p_raw, kind="mergesort")
        assert np.all(np.diff(o.p_consistent[order].astype(np.float64)) >= -1e-7)
        h2 = eh.fit_head(m, y)
        assert h.to_dict() == h2.to_dict()
        d = json.loads(json.dumps(h.to_dict()))
        h3 = eh.EpistemicFusedHead.from_dict(d)
        assert np.array_equal(h3.predict(m).p_consistent, o.p_consistent)
        assert np.array_equal(h3.predict(m).epistemic_std, o.epistemic_std)

    @settings(max_examples=100, deadline=None)
    @given(n=st.integers(1, 500), frac=st.floats(0, 1))
    def prop_wilson(n, frac):
        k = int(round(frac * n))
        lo, hi = eh.wilson_ci(k, n)
        assert 0.0 <= lo <= k / n + 1e-12 and k / n - 1e-12 <= hi <= 1.0
        lo2, hi2 = eh.wilson_ci(n - k, n)
        assert abs((1 - hi) - lo2) < 1e-9 and abs((1 - lo) - hi2) < 1e-9

    PROPS = [prop_outputs_finite_bounded, prop_batch_equals_rows_and_dtype_agnostic,
             prop_calibration_monotone, prop_fit_degenerate_ok_and_monotone, prop_wilson]
else:
    PROPS = []


# ---- real clips -----------------------------------------------------------

def check_real_clips_cross_validation(tmp: Path) -> None:
    if os.environ.get("GVD_EPISTEMIC_SKIP_REAL") == "1":
        skip_check("real_clip_cross_validation", "GVD_EPISTEMIC_SKIP_REAL=1 (mutation runs)")
        return
    missing = [k for k, p in REAL.items() if not (p / "state.jsonl").is_file()]
    if missing:
        skip_check("real_clip_cross_validation", "clips absent: " + ", ".join(missing))
        return
    try:
        import cv2  # noqa: F401
        from python.perception.detect import make_detector
        det, miss = make_detector(allow_synthetic=False)
    except Exception as exc:  # pragma: no cover
        skip_check("real_clip_cross_validation", "detector unavailable: %r" % (exc,))
        return
    if type(det).__name__ != "OnnxYoloxDetector":
        skip_check("real_clip_cross_validation", "YOLOX-Nano not available: %r" % (miss,))
        return
    clips = {k: fc.extract_clip(p, k, det) for k, p in REAL.items()}
    rep = fc.cross_validate(clips, model_dir=tmp)
    assert rep["label_kind"] == "ego_path_consistency"
    assert len(rep["directions"]) == 2
    for d in rep["directions"]:
        assert d["fit_clip"] != d["eval_clip"]
        assert d["save_load_roundtrip_identical"] is True
        e = d["eval"]
        assert e["all_finite"] and e["dtypes"]["p_consistent"] == "float32"
        assert e["n_valid"] == e["n_eval"] > 0
        lo, hi = e["eval_base_rate_wilson95"]
        assert lo <= e["eval_base_rate"] <= hi
        print("real %s -> %s: n=%d ECE_cal=%.4f Brier_cal=%.4f AUROC=%.4f" % (
            d["fit_clip"], d["eval_clip"], e["n_eval"], e["ece_calibrated"],
            e["brier_calibrated"], e["auroc_calibrated"]))


def check_survivor_pins() -> None:
    """Pin defaults, exact Laplace precision, metric bin edges and error types
    that mutation survivors showed were unguarded."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(70, F))
    y = (x[:, 1] + 0.2 * x[:, 0] > 0).astype(float)
    # public defaults of fit_logistic / laplace_precision are l2=1.0
    w_def, b_def = eh.fit_logistic(x, y)
    w_one, b_one = eh.fit_logistic(x, y, l2=1.0)
    assert np.array_equal(w_def, w_one) and b_def == b_one
    w_two, b_two = eh.fit_logistic(x, y, l2=2.0)
    assert not np.allclose(w_def, w_two, rtol=0, atol=1e-6), "default l2 must be 1"
    p_def = eh.laplace_precision(x, w_def, b_def)
    p_one = eh.laplace_precision(x, w_def, b_def, l2=1.0)
    assert np.array_equal(p_def, p_one)
    p_two = eh.laplace_precision(x, w_def, b_def, l2=2.0)
    assert not np.allclose(p_def, p_two, rtol=0, atol=1e-6)
    # exact GGN precision: intercept prior 1e-6 and jitter 1e-10
    z = x  # already roughly standardized; formula does not require it
    phi = np.concatenate([z, np.ones((len(z), 1))], axis=1)
    pr = eh.sigmoid(phi @ np.concatenate([w_def, [b_def]]))
    s = pr * (1.0 - pr)
    reg = np.ones(F + 1)
    reg[-1] = 1e-6
    ref = (phi * s[:, None]).T @ phi + np.diag(reg) + 1e-10 * np.eye(F + 1)
    assert np.allclose(p_def, ref, rtol=0, atol=1e-12), np.max(np.abs(p_def - ref))
    # ECE bin edges: a shift of the bin index changes this value
    e1 = eh.binary_ece([0.05, 0.95], [1.0, 0.0])
    assert abs(e1 - 0.95) < 1e-12, e1
    e2 = eh.binary_ece([0.0, 0.1, 0.2, 0.9, 1.0], [0.0, 1.0, 0.0, 1.0, 1.0])
    assert abs(e2 - 0.24) < 1e-12, e2
    e3 = eh.binary_ece([0.19, 0.21, 0.81, 0.99], [1.0, 0.0, 0.0, 1.0])
    # bins: 0.19 -> bin 1, 0.21 -> bin 2, 0.81 -> bin 8, 0.99 -> bin 9
    exp3 = (abs(0.19 - 1.0) + abs(0.21 - 0.0) + abs(0.81 - 0.0) + abs(0.99 - 1.0)) / 4.0
    assert abs(e3 - exp3) < 1e-12, (e3, exp3)
    # error paths raise EpistemicInputError, not TypeError
    h = eh.fit_head(x, y, fit_clips=("clipA", "clipB"))
    d = h.to_dict()
    for bad in (dict(d, mean="zz"), dict(d, mean=["zz"] * F), dict(d, bias="nope"),
                dict(d, scale=["zz"] * F)):
        try:
            eh.EpistemicFusedHead.from_dict(bad)
        except eh.EpistemicInputError:
            pass
        else:
            raise AssertionError("corrupt field accepted")
    dd = dict(d)
    dd["bias"] = float("inf").hex()
    try:
        eh.EpistemicFusedHead.from_dict(dd)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("inf bias accepted")
    back = eh.EpistemicFusedHead.from_dict(d)
    assert tuple(back.fit_clips) == ("clipA", "clipB"), back.fit_clips
    dd = dict(d)
    dd.pop("n_fit")
    assert eh.EpistemicFusedHead.from_dict(dd).n_fit == 0
    # predict never raises when array conversion fails
    class Bad:
        def __array__(self, *a, **k):
            raise RuntimeError("no array")
    o = h.predict(Bad())
    assert len(o) == 1 and not bool(o.valid[0]) and float(o.p_raw[0]) == 0.5
    # weighted PAVA with small positive weights uses the weighted mean
    got = eh.pava([1.0, 0.0], [0.5, 0.25])
    assert np.allclose(got, [2.0 / 3.0, 2.0 / 3.0]), got
    got0 = eh.pava([1.0, 0.0], [0.0, 0.0])
    assert np.allclose(got0, [0.5, 0.5]), got0
    # symmetry tolerance is absolute 1e-9
    P = np.array(h.precision, dtype=np.float64, copy=True)
    Q = P.copy()
    Q[0, 1] = P[0, 1] + 5e-10
    dd = dict(d)
    dd["precision"] = [float(v).hex() for v in Q.reshape(-1)]
    eh.EpistemicFusedHead.from_dict(dd)  # within atol: accepted
    Q[0, 1] = P[0, 1] + 1e-6
    dd["precision"] = [float(v).hex() for v in Q.reshape(-1)]
    try:
        eh.EpistemicFusedHead.from_dict(dd)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("asymmetric precision accepted")


def check_survivor_pins_2() -> None:
    """Newton solve on near-separable data, non-finite load errors, and
    predict() on length-1 object arrays must keep the documented behavior."""
    rng = np.random.default_rng(5)
    xs = rng.normal(size=(40, F))
    ys = (xs[:, 0] > 0).astype(float)
    w, b = eh.fit_logistic(xs, ys, l2=1e-8)
    ref_w = np.array([43.34759804, -6.3757618, -0.52942128])
    assert np.allclose(w[:3], ref_w, rtol=0, atol=5e-9), w[:3]
    assert abs(b - (-8.145640156322786)) < 5e-9, b
    h = eh.fit_head(xs, ys)
    d = h.to_dict()
    dd = dict(d)
    dd["mean"] = [float("nan").hex()] + list(d["mean"][1:])
    try:
        eh.EpistemicFusedHead.from_dict(dd)
    except eh.EpistemicInputError:
        pass
    else:
        raise AssertionError("nan mean accepted")
    a1 = np.empty(1, dtype=object)
    a1[0] = [0.0] * F
    for a in (a1, np.array(["x"], dtype=object), np.array(["x", "y"], dtype=object)):
        o = h.predict(a)
        assert len(o) == 1 and not bool(o.valid[0]), (len(o), o.valid)
        assert float(o.p_raw[0]) == 0.5 and float(o.p_consistent[0]) == 0.5


def _sig2(**kw):
    d = dict(lane_conf=0.5, path_conf=0.7, path_drivable=True, n_lane_polys=2, lane_curv=0.0,
             max_det_conf=0.3, n_veh_dets=1, ego_speed=10.0, ego_yaw_rate=0.0,
             luma_mean=0.4, bright_frac=0.1, luma_std=0.2)
    d.update(kw)
    return d


def _recs(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        lc = float(rng.uniform(0, 1))
        fut = float(rng.normal(scale=1.2)) + shift
        xp = 0.0 if rng.uniform() < 0.7 else float(rng.normal())
        out.append(dict(_sig2(lane_conf=lc, ego_speed=float(rng.uniform(0, 15)),
                              n_lane_polys=int(rng.integers(0, 4))),
                        frame=i, x_path_10m=xp, x_future_ego_10m=fut,
                        traffic_logged=False, traffic_ego=[], veh_dets=[]))
    return out


def check_fitter_geometry_and_labels() -> None:
    # ego frame: heading +y, point ahead and to the right (+x)
    x, y = fc.world_to_ego_xy([0.0, 0.0], [0.0, 1.0], [2.0, 5.0])
    assert abs(x - 2.0) < 1e-12 and abs(y - 5.0) < 1e-12, (x, y)
    # heading +x: right is -y
    x, y = fc.world_to_ego_xy([1.0, 1.0], [1.0, 0.0], [4.0, -1.0])
    assert abs(x - 2.0) < 1e-12 and abs(y - 3.0) < 1e-12, (x, y)
    # heading -y: right is -x
    x, y = fc.world_to_ego_xy([0.0, 0.0], [0.0, -2.0], [-1.5, -4.0])
    assert abs(x - 1.5) < 1e-12 and abs(y - 4.0) < 1e-12, (x, y)
    # degenerate heading falls back to +y
    x, y = fc.world_to_ego_xy([0.0, 0.0], [0.0, 0.0], [1.0, 3.0])
    assert abs(x - 1.0) < 1e-12 and abs(y - 3.0) < 1e-12, (x, y)
    x, y = fc.world_to_ego_xy([0.0, 0.0], [1e-7, 0.0], [1.0, 3.0])
    assert abs(x - 1.0) < 1e-12 and abs(y - 3.0) < 1e-12, (x, y)

    # interpolation between y=8 (x=0.8) and y=12 (x=1.2): crossing at 10 -> 1.0
    rows = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
            {"ego": {"pos": [0.8, 8.0, 0.0]}},
            {"ego": {}},
            {"ego": {"pos": [1.2, 12.0, 0.0]}}]
    v = fc.future_ego_x_at(rows, 0)
    assert abs(v - 1.0) < 1e-12, v
    # exactly at lookahead returns that x
    rows = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
            {"ego": {"pos": [0.3, 4.0, 0.0]}},
            {"ego": {"pos": [-0.7, 10.0, 0.0]}}]
    assert abs(fc.future_ego_x_at(rows, 0) - (-0.7)) < 1e-12
    # current frame itself is not a future pose
    rows = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
            {"ego": {"pos": [0.0, 3.0, 0.0]}}]
    assert fc.future_ego_x_at(rows, 0) is None
    # missing start pose / dir
    assert fc.future_ego_x_at([{"ego": {"pos": [0, 0, 0]}}], 0) is None
    assert fc.future_ego_x_at([{}], 0) is None
    # max_ahead limits the search
    rows = [{"ego": {"pos": [0.0, float(i), 0.0], "dir": [0.0, 1.0, 0.0]}} for i in range(30)]
    assert fc.future_ego_x_at(rows, 0, max_ahead=5) is None
    assert abs(fc.future_ego_x_at(rows, 0, max_ahead=12)) < 1e-12
    # near-duplicate forward positions (dy <= 1e-3) return the crossing x directly
    rows = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
            {"ego": {"pos": [0.5, 9.9995, 0.0]}},
            {"ego": {"pos": [0.9, 10.0002, 0.0]}}]
    assert abs(fc.future_ego_x_at(rows, 0) - 0.9) < 1e-12, fc.future_ego_x_at(rows, 0)

    # label boundary: residual exactly tol is consistent; frames and order kept
    recs = [dict(_sig2(), frame=7, x_path_10m=0.0, x_future_ego_10m=1.0),
            dict(_sig2(), frame=8, x_path_10m=0.0, x_future_ego_10m=-1.0001),
            dict(_sig2(), frame=9, x_path_10m=2.0, x_future_ego_10m=None),
            dict(_sig2(), frame=10, x_path_10m=3.0, x_future_ego_10m=2.0)]
    x, y, fr = fc.records_to_xy(recs)
    assert y.tolist() == [1.0, 0.0, 1.0], y
    assert fr.tolist() == [7, 8, 10], fr
    assert x.shape == (3, eh.N_FEATURES) and x.dtype == np.float32
    _, y2, _ = fc.records_to_xy(recs, tol_m=0.5)
    assert y2.tolist() == [0.0, 0.0, 0.0], y2
    # a dropped frame in the middle does not stop the scan
    recs2 = [dict(_sig2(), frame=0, x_path_10m=0.0, x_future_ego_10m=None),
             dict(_sig2(), frame=1, x_path_10m=0.0, x_future_ego_10m=0.2)]
    _, y3, fr3 = fc.records_to_xy(recs2)
    assert y3.tolist() == [1.0] and fr3.tolist() == [1]


def check_fitter_read_state_and_io(tmp: Path) -> None:
    d = tmp / "clipx"
    d.mkdir()
    (d / "state.jsonl").write_text('{"a": 1}\n\n   \n{"a": 2}\n', encoding="utf-8")
    rows = fc.read_state(d)
    assert rows == [{"a": 1}, {"a": 2}], rows
    x, y = _data_small()
    h = eh.fit_head(x, y, fit_clips=("c",))
    p = tmp / "head.json"
    fc.save_head(h, p)
    assert not (tmp / "head.json.tmp").exists()
    h2 = fc.load_head(p)
    assert h2.to_dict() == h.to_dict()
    raw = p.read_text(encoding="ascii")
    assert raw.endswith("\n}") or raw.endswith("}")


def _data_small():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, eh.N_FEATURES)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.float64)
    return x, y


def check_fitter_metrics_report() -> None:
    # reliability bins: known layout
    p = np.array([0.05, 0.05, 0.15, 0.95, 1.0])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    bins = fc.reliability_bins(p, y)
    assert [b["n"] for b in bins] == [2, 1, 2], bins
    assert abs(bins[0]["obs_rate"] - 0.5) < 1e-12
    assert abs(bins[0]["mean_p"] - 0.05) < 1e-12
    assert bins[0]["bin"] == [0.0, 0.1], bins[0]["bin"]
    assert bins[2]["bin"] == [0.9, 1.0], bins[2]["bin"]
    assert bins[0]["obs_wilson95"] == list(eh.wilson_ci(1, 2))
    b5 = fc.reliability_bins(p, y, n_bins=5)
    assert [b["n"] for b in b5] == [3, 2] and b5[0]["bin"] == [0.0, 0.2], b5

    recs_a = _recs(60, 1)
    recs_b = _recs(50, 2, shift=0.8)
    xa, ya, _ = fc.records_to_xy(recs_a)
    xb, yb, _ = fc.records_to_xy(recs_b)
    h = eh.fit_head(xa, ya, fit_clips=("A",))
    ev = fc.evaluate(h, xb, yb)
    o = h.predict(xb)
    pc = o.p_consistent.astype(np.float64)
    n = len(yb)
    assert ev["n_eval"] == n and ev["n_valid"] == n
    assert ev["label_kind"] == "ego_path_consistency"
    assert abs(ev["eval_base_rate"] - yb.mean()) < 1e-12
    assert ev["eval_base_rate_wilson95"] == list(eh.wilson_ci(int(yb.sum()), n))
    assert abs(ev["ece_calibrated"] - eh.binary_ece(pc, yb)) < 1e-12
    assert abs(ev["ece_raw"] - eh.binary_ece(o.p_raw.astype(np.float64), yb)) < 1e-12
    assert abs(ev["ece_fit_base_rate"] - eh.binary_ece(np.full(n, h.base_rate), yb)) < 1e-12
    assert abs(ev["brier_calibrated"] - eh.brier(pc, yb)) < 1e-12
    assert abs(ev["brier_raw"] - eh.brier(o.p_raw.astype(np.float64), yb)) < 1e-12
    assert abs(ev["brier_fit_base_rate"] - eh.brier(np.full(n, h.base_rate), yb)) < 1e-12
    assert abs(ev["auroc_calibrated"] - eh.auroc(yb, pc)) < 1e-12
    assert abs(ev["auroc_inconsistency_vs_epistemic_std"] -
               eh.auroc(1.0 - yb, o.epistemic_std.astype(np.float64))) < 1e-12
    acc = float(np.mean((pc >= 0.5) == (yb == 1.0)))
    assert abs(ev["accuracy_at_0p5"] - acc) < 1e-12, (ev["accuracy_at_0p5"], acc)
    assert ev["accuracy_at_0p5_wilson95"] == list(eh.wilson_ci(int(round(acc * n)), n))
    assert abs(ev["mean_p_calibrated"] - pc.mean()) < 1e-12
    assert ev["reliability_bins"] == fc.reliability_bins(pc, yb)
    assert ev["dtypes"] == {"p_consistent": "float32", "epistemic_std": "float32"}
    assert ev["all_finite"] is True
    ev0 = fc.evaluate(h, np.zeros((0, eh.N_FEATURES)), np.zeros(0))
    assert ev0["n_eval"] == 0 and math.isnan(ev0["eval_base_rate"])

    bl = fc.baseline_lane_conf(recs_b, yb)
    lc = np.array([r["lane_conf"] for r in recs_b])
    assert abs(bl["auroc_lane_conf"] - eh.auroc(yb, lc)) < 1e-12
    assert abs(bl["ece_lane_conf_as_prob"] - eh.binary_ece(lc, yb)) < 1e-12
    assert bl["frac_lane_conf_zero"] == float(np.mean(lc == 0.0))
    rb = [dict(r) for r in recs_b]
    rb[0]["lane_conf"] = 0.0
    rb.append(dict(rb[1], x_future_ego_10m=None, lane_conf=0.0))
    bl2 = fc.baseline_lane_conf(rb, yb)
    assert abs(bl2["frac_lane_conf_zero"] - 1.0 / len(recs_b)) < 1e-12, bl2

    pr = fc.progress_evaluator([{"ego_speed": v} for v in (0.0, 0.4, 0.5, 3.0, float("nan"))])
    assert pr["n_frames"] == 4 and pr["moving_frames"] == 2, pr
    assert abs(pr["mean_speed_mps"] - (0.0 + 0.4 + 0.5 + 3.0) / 4) < 1e-12
    assert abs(pr["moving_fraction"] - 0.5) < 1e-12
    assert pr["moving_fraction_wilson95"] == list(eh.wilson_ci(2, 4))
    assert pr["moving_threshold_mps"] == 0.5
    pe = fc.progress_evaluator([])
    assert pe["n_frames"] == 0 and math.isnan(pe["moving_fraction"])


def check_fitter_detection_audit_and_spearman() -> None:
    def rec(traffic, dets, logged=True):
        return {"traffic_logged": logged, "traffic_ego": traffic, "veh_dets": dets}
    recs = [
        rec([], [], logged=False),                                   # not logged: ignored
        rec([{"x": 0.0, "y": 3.0}], [[0.0, 3.0, 0.5]]),               # lead too close (<4)
        rec([{"x": 0.0, "y": 130.0}], [[0.0, 130.0, 0.5]]),           # lead too far (>120)
        rec([{"x": 3.0, "y": 20.0}], [[3.0, 20.0, 0.5]]),             # lateral > 2.2
        rec([{"x": 0.0, "y": 20.0}], []),                             # lead, no detection
        rec([{"x": 0.0, "y": 10.0}, {"x": 0.5, "y": 30.0}],
            [[0.0, 12.0, 0.4], [0.0, 40.0, 0.9]]),                    # hit, closest conf 0.4
        rec([{"x": 0.0, "y": 40.0}], [[0.0, 60.0, 0.8]]),             # miss: dist 20 > 14
        rec([{"x": 2.2, "y": 4.0}], [[2.2, 9.0, 0.7]]),               # boundary lead; dist 5 < 6 hit
        rec([{"x": -2.2, "y": 120.0}], [[-2.2, 150.0, 0.6]]),         # boundary; dist 30 < 42 hit
    ]
    d = fc.detection_audit(recs)
    assert d["n_lead_frames"] == 5, d
    assert d["n_lead_frames_no_vehicle_det"] == 1, d
    assert d["n_scored"] == 4 and d["hits"] == 3, d
    assert d["hit_rate_wilson95"] == list(eh.wilson_ci(3, 4))
    assert abs(d["mean_closest_conf_hit"] - (0.4 + 0.7 + 0.6) / 3) < 1e-12, d
    assert abs(d["mean_closest_conf_miss"] - 0.8) < 1e-12, d
    assert abs(d["median_range_err_hit_m"] - 5.0) < 1e-12, d
    assert abs(d["median_range_err_miss_m"] - 20.0) < 1e-12, d
    assert abs(d["auroc_closest_det_conf_for_hit"] - eh.auroc([1, 0, 1, 1], [0.4, 0.8, 0.7, 0.6])) < 1e-12
    assert abs(d["auroc_max_det_conf_for_hit"] - eh.auroc([1, 0, 1, 1], [0.9, 0.8, 0.7, 0.6])) < 1e-12
    # unlogged frame with a lead is ignored even if traffic present
    d2 = fc.detection_audit([rec([{"x": 0.0, "y": 20.0}], [[0.0, 20.0, 0.5]], logged=False)])
    assert d2["n_lead_frames"] == 0
    # all hits -> miss stats nan; all misses -> hit stats nan
    da = fc.detection_audit([rec([{"x": 0.0, "y": 20.0}], [[0.0, 21.0, 0.6]])])
    assert da["hits"] == 1 and math.isnan(da["mean_closest_conf_miss"]) and math.isnan(da["median_range_err_miss_m"])
    dm = fc.detection_audit([rec([{"x": 0.0, "y": 40.0}], [[0.0, 60.0, 0.8]])])
    assert dm["hits"] == 0 and math.isnan(dm["mean_closest_conf_hit"]) and math.isnan(dm["median_range_err_hit_m"])
    # a skipped frame between leads does not stop the scan
    ds = fc.detection_audit([rec([], [], logged=False), rec([{"x": 0.0, "y": 20.0}], [[0.0, 21.0, 0.6]])])
    assert ds["n_lead_frames"] == 1
    # 0.35 * lead_y threshold: lead at 40 m, dist 13 -> hit (0.35*40=14); dist 15 -> miss
    assert fc.detection_audit([rec([{"x": 0.0, "y": 40.0}], [[0.0, 53.0, 0.5]])])["hits"] == 1
    assert fc.detection_audit([rec([{"x": 0.0, "y": 40.0}], [[0.0, 55.0, 0.5]])])["hits"] == 0
    # closest detection chosen by distance, not order
    dc = fc.detection_audit([rec([{"x": 0.0, "y": 20.0}], [[5.0, 20.0, 0.1], [0.0, 22.0, 0.9]])])
    assert abs(dc["mean_closest_conf_hit"] - 0.9) < 1e-12, dc

    # spearman
    assert math.isnan(fc._spearman(np.array([1.0]), np.array([2.0])))
    assert math.isnan(fc._spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])))
    assert math.isnan(fc._spearman(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])))
    assert abs(fc._spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 35.0, 40.0])) - 1.0) < 1e-12
    assert abs(fc._spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([4.0, 3.0, 2.0, 1.0])) + 1.0) < 1e-12
    s = fc._spearman(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0, 4.0]))
    assert abs(s - 0.9486832980505138) < 1e-9, s
    assert fc._rank(np.array([5.0, 1.0, 5.0])).tolist() == [1.5, 0.0, 1.5]


def check_fitter_cross_validate_and_json(tmp: Path) -> None:
    clips = {"A": _recs(60, 1), "B": _recs(50, 2, shift=0.8), "C": _recs(40, 3)}
    md = tmp / "models"
    md.mkdir()
    rep = fc.cross_validate(clips, model_dir=md)
    pairs = [(d["fit_clip"], d["eval_clip"]) for d in rep["directions"]]
    assert pairs == [("A", "B"), ("A", "C"), ("B", "A"), ("B", "C"), ("C", "A"), ("C", "B")], pairs
    assert rep["label_kind"] == "ego_path_consistency"
    assert "NOT lane accuracy" in rep["label_note"]
    assert rep["tol_m"] == eh.CONSISTENCY_TOL_M
    for c, n in (("A", 60), ("B", 50), ("C", 40)):
        info = rep["clips"][c]
        assert info["frames_extracted"] == n and info["frames_labeled"] == n
        _, yy, _ = fc.records_to_xy(clips[c])
        assert info["ego_path_consistent"] == int(yy.sum())
        assert info["progress"] == fc.progress_evaluator(clips[c])
        assert info["detection_audit"]["n_lead_frames"] == 0
    for d in rep["directions"]:
        assert d["save_load_roundtrip_identical"] is True
        assert (md / ("epistemic_head_fit_" + d["fit_clip"] + ".json")).is_file()
        _, yb, _ = fc.records_to_xy(clips[d["eval_clip"]])
        assert d["n_fit"] == len(fc.records_to_xy(clips[d["fit_clip"]])[1])
        assert d["eval"]["n_eval"] == len(yb)
        assert "auroc_lane_conf" in d["eval"]
    rep2 = fc.cross_validate({"A": clips["A"], "B": clips["B"]})
    assert all(d["save_load_roundtrip_identical"] is None for d in rep2["directions"])
    # tol changes labels
    rep3 = fc.cross_validate({"A": clips["A"], "B": clips["B"]}, tol_m=0.1)
    assert rep3["tol_m"] == 0.1
    assert rep3["clips"]["A"]["ego_path_consistent"] <= rep2["clips"]["A"]["ego_path_consistent"]

    safe = fc._json_safe({"a": float("nan"), "b": [np.float64("inf"), np.int64(3), (1.5, -np.inf)],
                          "c": np.float32(2.5), "d": "x", "e": None})
    assert safe == {"a": None, "b": [None, 3, [1.5, None]], "c": 2.5, "d": "x", "e": None}, safe
    assert isinstance(safe["b"][1], int) and not isinstance(safe["b"][1], np.integer)
    json.dumps(safe)


def _fake_extract_env(monkey: dict):
    """Install fake cv2 / lanes / path / detector modules for extract_clip."""
    import sys
    saved = {}

    def put(name, mod):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    return saved, put


def check_fitter_extract_clip(tmp: Path) -> None:
    import sys
    clip = tmp / "clipf"
    (clip / "raw" / "main").mkdir(parents=True)
    import cv2
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., :] = 128
    img[0, 0, :] = 255
    cv2.imwrite(str(clip / "raw" / "main" / "000.png"), img)
    cv2.imwrite(str(clip / "raw" / "main" / "002.png"), img)
    rows = [
        {"cams": {"main": {"file": "raw/main/000.png"}},
         "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 7.5, "yaw_rate": 0.2},
         "traffic": [{"pos": [1.0, 20.0, 0.0], "id": 5}, {"id": 6}]},
        {"cams": {"main": {"file": "raw/main/001_missing.png"}}, "ego": {}},
        {"cams": {"main": {"file": "raw/main/002.png"}},
         "ego": {"pos": [0.5, 12.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
        {"ego": {"pos": [0.5, 30.0, 0.0]}},
    ]
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    lanes_mod = sys.modules.get("python.perception.lanes")
    path_mod = sys.modules.get("python.planning.path_predictor")
    det_mod = sys.modules.get("python.perception.detect")
    import python.perception.lanes as lanes_real
    import python.planning.path_predictor as path_real
    import python.perception.detect as det_real
    lanes_mod, path_mod, det_mod = lanes_real, path_real, det_real

    class LR:
        conf = 0.6
        lanes_bev = [[], [], []]
        curvature = 0.05

    class PP:
        path_ego = [{"x": 9.0, "y": 2.0}, {"x": -1.25, "y": 10.5}, {"x": 4.0, "y": 30.0}]
        path_conf = 0.8
        drivable = True

    class D:
        def __init__(self, cls, x, y, conf):
            self.cls, self.x, self.y, self.conf = cls, x, y, conf

    class Det:
        def detect(self, bgr):
            return [D("vehicle", 0.5, 15.0, 0.7), D("stop_sign", 1.0, 9.0, 0.99), D("vehicle", 2.0, 25.0, 0.4)]

    calls = {"lanes": 0, "path": []}
    orig = (lanes_mod.estimate_lanes, path_mod.predict_path)

    def fake_lanes(bgr):
        calls["lanes"] += 1
        return LR()

    def fake_path(**kw):
        calls["path"].append(kw)
        return PP()

    lanes_mod.estimate_lanes = fake_lanes
    path_mod.predict_path = fake_path
    try:
        out = fc.extract_clip(clip, "clipf", Det())
    finally:
        lanes_mod.estimate_lanes, path_mod.predict_path = orig
    assert [r["frame"] for r in out] == [0, 2], [r["frame"] for r in out]
    r0 = out[0]
    assert r0["clip"] == "clipf"
    assert r0["lane_conf"] == 0.6 and r0["path_conf"] == 0.8 and r0["path_drivable"] is True
    assert r0["n_lane_polys"] == 3 and abs(r0["lane_curv"] - 0.05) < 1e-12
    assert r0["x_path_10m"] == -1.25, r0["x_path_10m"]
    assert r0["max_det_conf"] == 0.7 and r0["n_veh_dets"] == 2, r0
    assert r0["veh_dets"] == [[0.5, 15.0, 0.7], [2.0, 25.0, 0.4]], r0["veh_dets"]
    assert r0["ego_speed"] == 7.5 and abs(r0["ego_yaw_rate"] - 0.2) < 1e-12
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    assert abs(r0["luma_mean"] - float(g.mean())) < 1e-6
    assert abs(r0["bright_frac"] - float((g > 0.9).mean())) < 1e-6 and r0["bright_frac"] > 0
    assert abs(r0["luma_std"] - float(g.std())) < 1e-6
    assert abs(r0["x_future_ego_10m"] - (0.5 * (10.0 / 12.0))) < 1e-9, r0["x_future_ego_10m"]
    assert r0["traffic_logged"] is True
    assert r0["traffic_ego"] == [{"x": 1.0, "y": 20.0, "id": 5}], r0["traffic_ego"]
    kw = calls["path"][0]
    assert kw["ego_speed_mps"] == 7.5 and kw["lane_conf"] == 0.6 and kw["tracks"] == []
    r2 = out[1]
    assert r2["ego_speed"] == 0.0 and r2["ego_yaw_rate"] == 0.0
    assert r2["traffic_logged"] is False and r2["traffic_ego"] == []
    # feature vector builds from extracted record
    eh.feature_vector(r0)


def check_fitter_cli(tmp: Path) -> None:
    a = tmp / "A.json"
    b = tmp / "B.json"
    a.write_text(json.dumps(_recs(60, 1)), encoding="utf-8")
    b.write_text(json.dumps(_recs(50, 2, shift=0.8)), encoding="utf-8")
    out = tmp / "rep.json"
    md = tmp / "md"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fc.main(["--records", "A=" + str(a), "--records", "B=" + str(b),
                      "--model-dir", str(md), "--out", str(out)])
    assert rc == 0, rc
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["sources"] == {"A": str(a), "B": str(b)}, rep["sources"]
    assert len(rep["directions"]) == 2
    assert all(d["save_load_roundtrip_identical"] is True for d in rep["directions"])
    lines = [l for l in buf.getvalue().splitlines() if l.startswith("fit=")]
    assert len(lines) == 2 and "ECE_cal=" in lines[0], buf.getvalue()
    # dump records round trip
    dump = tmp / "dump.json"
    out2 = tmp / "rep2.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = fc.main(["--records", "A=" + str(a), "--records", "B=" + str(b),
                      "--dump-records", str(dump), "--out", str(out2)])
    assert rc == 0 and dump.is_file()
    assert set(json.loads(dump.read_text(encoding="utf-8"))) == {"A", "B"}



def check_fitter_survivor_pins(tmp: Path) -> None:
    """Boundary and CLI cases that fitter mutants survived without."""
    # accuracy at 0.5 must differ from its complement
    xa, ya = _data(120, 11)
    xb, yb = _data(90, 12)
    h = eh.fit_head(xa, ya)
    ev = fc.evaluate(h, xb, yb)
    pc = h.predict(xb).p_consistent.astype(np.float64)
    acc = float(np.mean((pc >= 0.5) == (yb == 1.0)))
    comp = float(np.mean((pc < 0.5) == (yb == 1.0)))
    assert abs(acc - comp) > 1e-9, (acc, comp)
    assert abs(ev["accuracy_at_0p5"] - acc) < 1e-12, (ev["accuracy_at_0p5"], acc)

    # progress: moving count must not equal the non-moving count
    pr = fc.progress_evaluator([{"ego_speed": v} for v in (0.0, 1.0, 2.0, 3.0)])
    assert pr["moving_frames"] == 3, pr

    # nonzero ego origin
    x, y = fc.world_to_ego_xy([3.0, 1.0], [0.0, 1.0], [5.0, 4.0])
    assert abs(x - 2.0) < 1e-12 and abs(y - 3.0) < 1e-12, (x, y)
    # heading norm between 1e-6 and 2e-6 is still a valid heading (+x)
    x, y = fc.world_to_ego_xy([0.0, 0.0], [1.5e-6, 0.0], [4.0, -1.0])
    assert abs(x - 1.0) < 1e-9 and abs(y - 4.0) < 1e-9, (x, y)
    # exactly one of pos/dir missing -> None
    assert fc.future_ego_x_at([{"ego": {"pos": [0.0, 0.0, 0.0]}}], 0) is None
    assert fc.future_ego_x_at([{"ego": {"dir": [0.0, 1.0, 0.0]}}], 0) is None
    # forward gap in (1e-3, 2e-3] still interpolates
    rows = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}},
            {"ego": {"pos": [0.2, 9.999, 0.0]}},
            {"ego": {"pos": [0.8, 10.0005, 0.0]}}]
    v = fc.future_ego_x_at(rows, 0)
    assert abs(v - 0.6) < 1e-9, v
    # default max_ahead of 60 frames: crossing at frame 60 is found, frame 61 is not
    base = [{"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}}]
    slow = base + [{"ego": {"pos": [0.0, 0.1 * j, 0.0]}} for j in range(1, 59)]
    got = fc.future_ego_x_at(slow + [{"ego": {"pos": [0.4, 11.0, 0.0]}}], 0)
    assert got is not None, got
    far = base + [{"ego": {"pos": [0.0, 0.1 * j, 0.0]}} for j in range(1, 60)]
    assert fc.future_ego_x_at(far + [{"ego": {"pos": [0.4, 11.0, 0.0]}}], 0) is None
    # the current frame is never used as its own future pose (lookahead 0)
    assert fc.future_ego_x_at(base, 0, lookahead_m=0.0) is None

    # empty label set keeps an empty frame-id array
    _, _, fr = fc.records_to_xy([])
    assert fr.shape == (0,), fr.shape

    # detection audit with nothing scored reports zero hits and 2 nan bounds
    d = fc.detection_audit([])
    assert d["hits"] == 0 and len(d["hit_rate_wilson95"]) == 2, d
    # lead at 10 m: hit radius is 6 m, so a 9 m miss is a miss
    rec = {"traffic_logged": True, "traffic_ego": [{"x": 0.0, "y": 10.0}],
           "veh_dets": [[0.0, 19.0, 0.5]]}
    assert fc.detection_audit([rec])["hits"] == 0
    # closest detection uses lateral offset relative to the lead
    rec = {"traffic_logged": True, "traffic_ego": [{"x": 1.5, "y": 20.0}],
           "veh_dets": [[-1.0, 20.0, 0.2], [1.5, 21.0, 0.9]]}
    dd = fc.detection_audit([rec])
    assert dd["hits"] == 1 and abs(dd["mean_closest_conf_hit"] - 0.9) < 1e-12, dd

    # spearman on exactly two points is defined
    assert abs(fc._spearman(np.array([1.0, 2.0]), np.array([2.0, 1.0])) + 1.0) < 1e-12
    assert math.isnan(fc._spearman(np.array([1.0]), np.array([1.0])))

    # extraction with an empty predicted path reports x_path_10m = 0
    import sys
    import python.perception.lanes as lanes_mod
    import python.planning.path_predictor as path_mod
    import python.perception.detect as det_mod
    import cv2
    clip = tmp / "clipe"
    (clip / "raw").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(clip / "raw" / "a.png"), np.full((4, 4, 3), 100, dtype=np.uint8))
    (clip / "state.jsonl").write_text(json.dumps(
        {"cams": {"main": {"file": "raw/a.png"}},
         "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}}) + "\n", encoding="utf-8")

    class LR:
        conf = 0.5
        lanes_bev: list = []
        curvature = 0.0

    class PP:
        path_ego: list = []
        path_conf = 0.3
        drivable = False

    class Det:
        def detect(self, bgr):
            return []

    made = {"n": 0, "synthetic": None}

    def fake_make(allow_synthetic=False):
        made["n"] += 1
        made["synthetic"] = allow_synthetic
        return Det(), None

    orig = (lanes_mod.estimate_lanes, path_mod.predict_path, det_mod.make_detector)
    lanes_mod.estimate_lanes = lambda bgr: LR()
    path_mod.predict_path = lambda **kw: PP()
    det_mod.make_detector = fake_make
    try:
        out = fc.extract_clip(clip, "clipe")
        assert made["n"] == 1 and made["synthetic"] is False, made
        assert len(out) == 1 and out[0]["x_path_10m"] == 0.0, out
        assert out[0]["path_drivable"] is False and out[0]["n_veh_dets"] == 0

        # CLI --clip path with '=' inside the directory name
        made["n"] = 0
        outp = tmp / "cli_clip.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fc.main(["--clip", "clipe=" + str(clip), "--out", str(outp)])
        assert rc == 0 and made["n"] == 1, (rc, made)
        rep = json.loads(outp.read_text(encoding="utf-8"))
        assert rep["sources"] == {"clipe": str(clip)}, rep.get("sources")
        assert rep["clips"]["clipe"]["frames_extracted"] == 1

        # CLI with no arguments uses the two default clips
        seen = []
        orig_extract = fc.extract_clip

        def fake_extract(path, name, det=None):
            seen.append((name, str(path)))
            return _recs(30, 4 if name == "clip015" else 5)
        fc.extract_clip = fake_extract
        try:
            outd = tmp / "cli_default.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = fc.main(["--out", str(outd)])
        finally:
            fc.extract_clip = orig_extract
        assert rc == 0
        assert seen == [("clip015", fc.DEFAULT_CLIPS["clip015"]),
                        ("clip000_ctrl", fc.DEFAULT_CLIPS["clip000_ctrl"])], seen
        assert fc.DEFAULT_CLIPS["clip015"] == "/workspace/rv-preview-run/clips/clip015"
        assert fc.DEFAULT_CLIPS["clip000_ctrl"].endswith("clip_000_cut_in_west_coast_usa")
    finally:
        lanes_mod.estimate_lanes, path_mod.predict_path, det_mod.make_detector = orig

    # nested model dir is created; --out is required
    a = tmp / "A2.json"
    b = tmp / "B2.json"
    a.write_text(json.dumps(_recs(40, 6)), encoding="utf-8")
    b.write_text(json.dumps(_recs(40, 7, shift=0.5)), encoding="utf-8")
    md = tmp / "nested" / "models"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = fc.main(["--records", "A=" + str(a), "--records", "B=" + str(b),
                      "--model-dir", str(md), "--out", str(tmp / "r3.json")])
    assert rc == 0 and md.is_dir()
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            fc.main(["--records", "A=" + str(a)])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("--out should be required")


def check_rework_survivors(tmp: Path) -> None:
    """Distinguish each survivor that the previous mutation review left unclassified."""
    import contextlib
    import io
    from types import SimpleNamespace
    import python.perception.detect as det_mod

    # F0_455: one-knot isotonic map is constant; a two-knot map interpolates.
    one = eh.IsotonicMap(x=np.array([0.4]), y=np.array([0.8]))
    assert np.array_equal(one(np.array([0.0, 0.4, 1.0])), np.array([0.8, 0.8, 0.8]))
    # A directly constructed one-knot map returns its knot value exactly.
    raw_one = eh.IsotonicMap(x=np.array([0.4]), y=np.array([1.5]))
    assert np.array_equal(raw_one(np.array([0.1, np.nan])), np.array([1.5, 1.5]))
    two = eh.IsotonicMap(x=np.array([0.2, 0.6]), y=np.array([0.1, 0.9]))
    assert np.allclose(two(np.array([0.4])), [0.5])

    # F0_715: default isotonic y is empty, like default x.
    empty = eh.IsotonicMap()
    assert empty.x.shape == (0,) and empty.y.shape == (0,)
    assert empty.y.dtype == np.float64
    assert empty.is_monotone()

    x, y = _data(60, 21)
    h = eh.fit_head(x, y)
    d = h.to_dict()

    # F0_735: symmetry tolerance is 1e-9; an asymmetry of 1.5e-9 is rejected.
    P = np.array(h.precision, dtype=np.float64, copy=True)
    P[0, 1] += 1.5e-9
    dd = dict(d)
    dd["precision"] = [float(v).hex() for v in P.reshape(-1)]
    try:
        eh.EpistemicFusedHead.from_dict(dd)
    except eh.EpistemicInputError as exc:
        assert str(exc) == "precision not symmetric", exc
    else:
        raise AssertionError("precision asymmetry of 1.5e-9 was accepted")

    # F1_107: missing position or direction gives no reference, even with future poses.
    future = {"ego": {"pos": [0.0, 20.0, 0.0], "dir": [0.0, 1.0, 0.0]}}
    assert fc.future_ego_x_at([{"ego": {"pos": [0.0, 0.0, 0.0]}}, future], 0) is None
    assert fc.future_ego_x_at([{"ego": {"dir": [0.0, 1.0, 0.0]}}, future], 0) is None

    # F1_250
    pr = fc.progress_evaluator([{"ego_speed": 2.0}])
    assert pr["source"] == "recorded ego speed_mps (independent of the head)", pr

    # F1_274: empty inputs return nan without warnings.
    assert math.isnan(fc._spearman(np.array([], dtype=float), np.array([], dtype=float)))

    # F1_357: all_finite requires both probability and epistemic std to be finite.
    class FakeHead:
        base_rate = 0.5

        def predict(self, xx):
            return eh.EpistemicOutput(
                p_consistent=np.array([0.2, 0.8], dtype=np.float32),
                p_raw=np.array([0.2, 0.8], dtype=np.float32),
                epistemic_std=np.array([0.1, float("inf")], dtype=np.float32),
                valid=np.array([True, True]))
    assert fc.evaluate(FakeHead(), np.zeros((2, F)), np.array([0.0, 1.0]))["all_finite"] is False

    # F1_463: lane confidence above 1 is clipped to 1 before computing ECE.
    yb = np.array([1.0, 0.0])
    bl = fc.baseline_lane_conf(
        [{"lane_conf": 1.8, "x_future_ego_10m": 0.0}, {"lane_conf": 0.5, "x_future_ego_10m": 3.0}], yb)
    # bins: 1.0 matches, 0.5 matches partially with label 0 -> (0 + 0.5) / 2
    assert abs(bl["ece_lane_conf_as_prob"] - 0.25) < 1e-12, bl

    # F1_465
    assert math.isnan(fc.baseline_lane_conf([], np.zeros(0))["frac_lane_conf_zero"])

    # F1_488
    aud = fc.detection_audit([
        {"traffic_logged": True, "traffic_ego": [{"x": 0.0, "y": 20.0}], "veh_dets": [[0.0, 20.0 + i, 0.2 + 0.2 * i]]}
        for i in range(3)])
    assert abs(aud["spearman_closest_conf_vs_range_err"] - 1.0) < 1e-12, aud

    # F1_293, F1_550, F1_618, F1_619
    A = _recs(40, 31)
    B = _recs(35, 32, shift=0.6)
    rep = fc.cross_validate({"A": A, "B": B})
    assert rep["protocol"] == "fit on one clip, evaluate on the other, both directions; two-clip result = cross-validation only"
    for direction in rep["directions"]:
        _, yy, _ = fc.records_to_xy(A if direction["fit_clip"] == "A" else B)
        assert abs(direction["fit_base_rate"] - float(yy.mean())) < 1e-12, direction["fit_base_rate"]
    assert rep["clips"]["A"]["frames_labeled"] == 40
    assert rep["clips"]["B"]["frames_labeled"] == 35

    # F1_617: report fit_base_rate nan for an evaluation-only stub fit on an empty set.
    orig_fit = eh.fit_head
    eh.fit_head = lambda *args, **kw: h
    try:
        r_empty = fc.cross_validate({"empty": [], "B": B})
    finally:
        eh.fit_head = orig_fit
    assert r_empty["directions"][0]["fit_clip"] == "empty"
    assert math.isnan(r_empty["directions"][0]["fit_base_rate"])
    assert r_empty["directions"][1]["fit_base_rate"] == float(fc.records_to_xy(B)[1].mean())

    # F1_546: any mismatch after loading makes the round-trip check false.
    orig_load = fc.load_head
    md = tmp / "rework_models"
    md.mkdir(exist_ok=True)
    try:
        for field_name in ("p_consistent", "epistemic_std", "p_raw"):
            def changed_load(path, field_name=field_name):
                loaded = orig_load(path)
                orig_predict = loaded.predict

                def predict(xx, orig_predict=orig_predict):
                    o = orig_predict(xx)
                    arr = getattr(o, field_name).copy()
                    arr[0] += np.float32(0.125)
                    setattr(o, field_name, arr)
                    return o
                loaded.predict = predict
                return loaded
            fc.load_head = changed_load
            rm = fc.cross_validate({"A": A, "B": B}, model_dir=md)
            assert all(v["save_load_roundtrip_identical"] is False for v in rm["directions"]), field_name
    finally:
        fc.load_head = orig_load

    # CLI: F1_395, F1_503 (= inside paths), F1_507 (reuse existing model dir).
    pa = tmp / "records=A.json"
    pb = tmp / "records=B.json"
    pa.write_text(json.dumps(A), encoding="utf-8")
    pb.write_text(json.dumps(B), encoding="utf-8")
    out = tmp / "rework_report.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = fc.main(["--records", "A=" + str(pa), "--records", "B=" + str(pb),
                      "--model-dir", str(md), "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["sources"] == {"A": str(pa), "B": str(pb)}

    # F1_499: CLI help shows the first line of the module docstring.
    help_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(help_buf):
            fc.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("--help did not exit")
    assert "P11A offline fitter: calibrated epistemic head" in help_buf.getvalue(), help_buf.getvalue()

    # CLI --clip: F1_307, F1_397, F1_398, F1_599, F1_503.
    made = []
    seen = []
    orig_make, orig_extract = det_mod.make_detector, fc.extract_clip

    def fake_make(allow_synthetic=False):
        det = SimpleNamespace(index=len(made))
        made.append((det, allow_synthetic))
        return det, None

    def fake_extract(path, name, detector=None):
        seen.append((path, name, detector))
        return A if name == "A" else B

    det_mod.make_detector = fake_make
    fc.extract_clip = fake_extract
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fc.main(["--clip", "A=/clips/a=1", "--clip", "B=/clips/b=2", "--out", str(out)])
    finally:
        det_mod.make_detector, fc.extract_clip = orig_make, orig_extract
    assert rc == 0
    assert len(made) == 1 and made[0][1] is False, made
    assert [(p, n) for p, n, _ in seen] == [("/clips/a=1", "A"), ("/clips/b=2", "B")], seen
    assert all(det is made[0][0] for _, _, det in seen), seen



def check_rework2(tmp: Path) -> None:
    """Atomic strict JSON outputs, subprocess CLI, and previously surviving mutants."""
    import contextlib
    import io
    import subprocess
    import sys
    from unittest import mock

    d = tmp / "rework2"
    d.mkdir(exist_ok=True)
    h, x, _ = _head()

    # Overflowing finite input falls back to the fit-time maximum uncertainty.
    big = np.zeros((1, F), dtype=np.float64)
    big[0, 0] = 1e200
    assert not np.isfinite(h.epistemic_std_logit(big)[0])
    o = h.predict(big)
    assert bool(o.valid[0])
    assert float(o.epistemic_std[0]) == float(np.float32(h.max_epi_std)) > 0.0, o.epistemic_std

    # Loaded isotonic knots must be strictly increasing.
    base = h.to_dict()
    for knots in ([0.8, 0.2], [0.4, 0.4], [0.1, 0.6, 0.5]):
        dd = dict(base)
        dd["iso_x"] = [float(v).hex() for v in knots]
        dd["iso_y"] = [float(v).hex() for v in np.linspace(0.2, 0.8, len(knots))]
        try:
            eh.EpistemicFusedHead.from_dict(dd)
        except eh.EpistemicInputError as exc:
            assert str(exc) == "calibration map is not monotone", exc
        else:
            raise AssertionError("accepted non-increasing knots: %r" % (knots,))
    dd = dict(base)
    dd["iso_x"] = [float(0.2).hex(), float(0.8).hex()]
    dd["iso_y"] = [float(0.2).hex(), float(0.8).hex()]
    eh.EpistemicFusedHead.from_dict(dd)

    # Single-class fits: pin the saved bias and epistemic uncertainty.
    sx, _ = _data(40, 4)
    refs = {
        0.0: ("-0x1.eb82492b9ab3ep+4",
              [999.955322265625, 999.9573974609375, 999.955078125, 999.9517211914062, 999.9539794921875],
              999.9602209052993),
        1.0: ("0x1.eb82e7f2ecc9ep+4",
              [999.955322265625, 999.9573974609375, 999.955078125, 999.9517211914062, 999.9539794921875],
              999.96022212159),
    }
    for label, (bias_hex, std_ref, max_ref) in refs.items():
        single = eh.fit_head(sx, np.full(len(sx), label))
        mp = d / ("single_%d.json" % int(label))
        fc.save_head(single, mp)
        saved = json.loads(mp.read_text(encoding="ascii"))
        assert abs(float.fromhex(saved["bias"]) - float.fromhex(bias_hex)) < 1e-6, (label, float.fromhex(saved["bias"]))
        loaded = fc.load_head(mp)
        so = loaded.predict(sx[:5])
        assert np.allclose(so.epistemic_std, std_ref, rtol=0, atol=6e-5), (label, so.epistemic_std)
        assert abs(loaded.max_epi_std - max_ref) < 6e-5, (label, loaded.max_epi_std)

    A = _recs(30, 41)
    B = _recs(30, 42, shift=0.5)
    pa, pb = d / "A.json", d / "B.json"
    pa.write_text(json.dumps(A), encoding="utf-8")
    pb.write_text(json.dumps(B), encoding="utf-8")
    args = ["--records", "A=" + str(pa), "--records", "B=" + str(pb)]

    rep = fc.cross_validate({"A": A, "B": B})
    assert rep["label_kind"] == "ego_path_consistency"
    assert rep["label_note"].startswith("ego-path consistency: lane-path x at 10 m"), rep["label_note"]
    assert "NOT lane accuracy" in rep["label_note"]
    assert "0.4024" in rep["calibration_note"] and "0.1923" in rep["calibration_note"]
    assert "Advisory only" in rep["calibration_note"]

    # The documented module entry point actually writes a report and dump.
    out, dump = d / "cli_report.json", d / "cli_dump.json"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    cp = subprocess.run([sys.executable, "-B", "-m", "python.train.fit_epistemic_cal",
                         *args, "--dump-records", str(dump), "--out", str(out)],
                        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, (cp.returncode, cp.stdout, cp.stderr)
    assert out.is_file() and dump.is_file(), (cp.stdout, cp.stderr)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [(v["fit_clip"], v["eval_clip"]) for v in report["directions"]] == [("A", "B"), ("B", "A")]
    assert json.loads(dump.read_text(encoding="utf-8")) == json.loads(json.dumps({"A": A, "B": B}))
    assert cp.stdout.count("fit=") == 2, cp.stdout

    direct = d / "direct_report.json"
    cp2 = subprocess.run([sys.executable, "-B", str(ROOT / "python/train/fit_epistemic_cal.py"),
                          *args, "--out", str(direct)],
                         cwd=str(d), env=env, capture_output=True, text=True, timeout=120)
    assert cp2.returncode == 0, (cp2.returncode, cp2.stdout, cp2.stderr)
    assert direct.is_file() and len(json.loads(direct.read_text(encoding="utf-8"))["directions"]) == 2

    # Successful writes fsync a temp file in the destination directory before replacing it.
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def track_fsync(fd):
        events.append(("fsync", None))
        return real_fsync(fd)

    def track_replace(src, dst):
        events.append(("replace", (Path(src), Path(dst))))
        return real_replace(src, dst)

    with mock.patch.object(fc.os, "fsync", track_fsync), mock.patch.object(fc.os, "replace", track_replace):
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fc.main([*args, "--dump-records", str(dump), "--out", str(out)])
    assert rc == 0
    assert [e[0] for e in events] == ["fsync", "replace", "fsync", "replace"], events
    assert [e[1][1] for e in events if e[0] == "replace"] == [dump, out]
    for e in events:
        if e[0] == "replace":
            src, dst = e[1]
            assert src.parent == dst.parent and src != dst

    # An interrupted write keeps the previous file and removes the temporary file.
    real_dump = json.dump

    def interrupted(obj, fh, **kw):
        fh.write('{"partial":')
        fh.flush()
        raise OSError("simulated interrupted write")

    for target, extra in ((out, []), (dump, ["--dump-records", str(dump)])):
        prev_out, prev_dump = out.read_bytes(), dump.read_bytes()
        before = sorted(p.name for p in d.iterdir())

        def fail_target(obj, fh, _extra=extra, **kw):
            is_dump = isinstance(obj, dict) and set(obj) == {"A", "B"}
            if bool(_extra) == is_dump:
                return interrupted(obj, fh, **kw)
            return real_dump(obj, fh, **kw)

        with mock.patch.object(fc.json, "dump", fail_target):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    fc.main([*args, *extra, "--out", str(out)])
            except OSError as exc:
                assert "simulated interrupted write" in str(exc)
            else:
                raise AssertionError("interrupted write did not raise for %s" % target.name)
        assert out.read_bytes() == prev_out
        if target == dump:
            assert dump.read_bytes() == prev_dump
        assert sorted(p.name for p in d.iterdir()) == before, sorted(p.name for p in d.iterdir())

    # Non-finite records are rejected, leave the previous dump intact, and give a clear error.
    for bad in (float("nan"), float("inf"), float("-inf")):
        bad_recs = [dict(r) for r in A]
        unlabeled = dict(A[0])
        unlabeled["x_future_ego_10m"] = None
        unlabeled["ego_speed"] = bad
        bad_recs.append(unlabeled)
        pa.write_text(json.dumps(bad_recs), encoding="utf-8")
        prev_out, prev_dump = out.read_bytes(), dump.read_bytes()
        before = sorted(p.name for p in d.iterdir())
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = fc.main([*args, "--dump-records", str(dump), "--out", str(out)])
        assert rc != 0, bad
        assert "--dump-records" in err.getvalue() and "non-finite" in err.getvalue(), err.getvalue()
        assert str(dump) in err.getvalue(), err.getvalue()
        assert dump.read_bytes() == prev_dump and out.read_bytes() == prev_out
        assert sorted(p.name for p in d.iterdir()) == before



def check_rework3(tmp: Path) -> None:
    """Safe model saves, flush ordering, unique temp names, and preserved permissions."""
    import contextlib
    import io
    from unittest import mock

    root = tmp / "rework3"
    root.mkdir(exist_ok=True)
    h, _, _ = _head()
    A = _recs(30, 41)
    B = _recs(30, 42, shift=0.5)
    pa, pb = root / "A.json", root / "B.json"
    pa.write_text(json.dumps(A), encoding="utf-8")
    pb.write_text(json.dumps(B), encoding="utf-8")
    args = ["--records", "A=" + str(pa), "--records", "B=" + str(pb)]

    def folder(name: str) -> Path:
        p = root / name
        p.mkdir()
        return p

    def names(d: Path) -> list:
        # Include dangling symlinks.
        return sorted(os.listdir(d))

    def run_cli(extra: list) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fc.main([*args, *extra])
        assert rc == 0, rc

    # Each writer writes to an arbitrary destination through its public entry point.
    def save(p: Path) -> None:
        fc.save_head(h, p)

    def report(p: Path) -> None:
        run_cli(["--out", str(p)])

    def dump(p: Path) -> None:
        run_cli(["--dump-records", str(p), "--out", str(root / "separate_report.json")])

    writers = [("save_head", save), ("out", report), ("dump_records", dump)]
    expected_model = json.dumps(h.to_dict(), indent=1, sort_keys=True)

    def content_ok(kind: str, p: Path, previous: bytes = b"previous") -> None:
        assert p.read_bytes() != previous, kind
        got = json.loads(p.read_text(encoding="utf-8"))
        if kind == "save_head":
            assert fc.load_head(p).to_dict() == h.to_dict()
            assert p.read_text(encoding="ascii") == expected_model
        elif kind == "out":
            assert len(got["directions"]) == 2
        else:
            assert set(got) == {"A", "B"}

    # --model-dir leaves an unrelated pre-existing <model>.tmp file untouched.
    d = folder("unrelated")
    models = d / "models"
    models.mkdir()
    for a in ("A", "B"):
        (models / ("epistemic_head_fit_" + a + ".json.tmp")).write_bytes(b"UNRELATED " + a.encode())
    run_cli(["--model-dir", str(models), "--out", str(d / "report.json")])
    for a in ("A", "B"):
        m = models / ("epistemic_head_fit_" + a + ".json")
        assert (models / (m.name + ".tmp")).exists(), "pre-existing temp-named file was consumed"
        assert (models / (m.name + ".tmp")).read_bytes() == b"UNRELATED " + a.encode()
        fc.load_head(m)
    assert len(names(models)) == 4, names(models)

    for i, (kind, write) in enumerate(writers):
        d = folder("symlink_%d" % i)
        dest = d / "target.json"
        other = d / "target.json.tmp"
        victim = d / "victim.txt"
        victim.write_bytes(b"VICTIM")
        dest.write_bytes(b"previous")
        try:
            other.symlink_to(victim)
        except (OSError, NotImplementedError) as exc:
            if os.name == "nt":
                skip_check("rework3_symlinks", "symlinks unavailable on this Windows host: %s" % exc)
            else:
                raise
        else:
            write(dest)
            assert victim.read_bytes() == b"VICTIM", "%s wrote through a symlink at the temp name" % kind
            assert other.is_symlink() and other.read_bytes() == b"VICTIM"
            content_ok(kind, dest)
            assert names(d) == ["target.json", "target.json.tmp", "victim.txt"], names(d)

            # A symlink at the destination is replaced; its target is not written through.
            dest.unlink()
            dest.symlink_to(victim)
            write(dest)
            assert victim.read_bytes() == b"VICTIM", "%s wrote through a symlink at the destination" % kind
            assert not dest.is_symlink() and dest.is_file()
            content_ok(kind, dest)
            assert names(d) == ["target.json", "target.json.tmp", "victim.txt"], names(d)

    # Failures during serialization, fsync, and replacement clean up and preserve the model.
    def bad_dump(obj, fh, **kw):
        fh.write('{"partial":')
        raise OSError("simulated failure")

    def bad_io(*a, **kw):
        raise OSError("simulated failure")

    for stage, owner, attr, fail in (
        ("dump", fc.json, "dump", bad_dump),
        ("fsync", fc.os, "fsync", bad_io),
        ("replace", fc.os, "replace", bad_io),
    ):
        for existing in (True, False):
            d = folder("fail_%s_%d" % (stage, int(existing)))
            m = d / "head.json"
            if existing:
                m.write_bytes(b"previous")
            other = d / "head.json.tmp"
            other.write_bytes(b"UNRELATED")
            with mock.patch.object(owner, attr, fail):
                try:
                    fc.save_head(h, m)
                except OSError as exc:
                    assert str(exc) == "simulated failure", exc
                else:
                    raise AssertionError("save_head ignored %s failure" % stage)
            expected = ["head.json", "head.json.tmp"] if existing else ["head.json.tmp"]
            assert names(d) == expected, (stage, names(d))
            assert other.read_bytes() == b"UNRELATED"
            if existing:
                assert m.read_bytes() == b"previous"

    # Flush must happen before fsync, and fsync must happen before close and replace.
    for i, (kind, write) in enumerate(writers):
        d = folder("flush_%d" % i)
        dest = d / "target.json"
        events = []
        real_fdopen, real_fsync, real_replace = os.fdopen, os.fsync, os.replace

        class Wrapped:
            def __init__(self, fh):
                self._fh = fh

            def __enter__(self):
                self._fh.__enter__()
                return self

            def __exit__(self, *exc):
                events.append(("close", None, None))
                return self._fh.__exit__(*exc)

            def write(self, s):
                return self._fh.write(s)

            def flush(self):
                self._fh.flush()
                events.append(("flush", None, None))

            def fileno(self):
                return self._fh.fileno()

            def __getattr__(self, name):
                return getattr(self._fh, name)

        def fdopen(fd, *a, **kw):
            return Wrapped(real_fdopen(fd, *a, **kw))

        def fsync(fd):
            data = None
            st = os.fstat(fd)
            for p in list(d.iterdir()) + list(root.iterdir()):
                ps = p.stat()
                if p.is_file() and (ps.st_dev, ps.st_ino) == (st.st_dev, st.st_ino):
                    data = p.read_bytes()
                    break
            events.append(("fsync", None, data))
            return real_fsync(fd)

        def replace(src, dst):
            events.append(("replace", str(dst), None))
            return real_replace(src, dst)

        with mock.patch.object(fc.os, "fdopen", fdopen), mock.patch.object(fc.os, "fsync", fsync), \
                mock.patch.object(fc.os, "replace", replace):
            write(dest)

        seq = [e[0] for e in events]
        writes = 2 if kind == "dump_records" else 1
        assert seq == ["flush", "fsync", "close", "replace"] * writes, (kind, "flush must precede fsync", seq)
        outputs = [dest] + ([root / "separate_report.json"] if kind == "dump_records" else [])
        for j, output in enumerate(outputs):
            synced = events[4 * j + 1][2]
            assert synced == output.read_bytes() and synced, (kind, "fsync occurred before buffered data was flushed")

    # Stale temp-looking files neither block the write nor get consumed or removed.
    for i, (kind, write) in enumerate(writers):
        d = folder("stale_%d" % i)
        dest = d / "r.json"
        stale = [
            d / "r.json.tmp",
            d / ".r.json.fixed.tmp",
            d / ".r.json.tmp",
            d / ".r.json.0.tmp",
            d / (".r.json." + "0" * 32 + ".tmp"),
        ]
        for j, p in enumerate(stale):
            p.write_bytes(("stale %d" % j).encode("ascii"))
        dest.write_bytes(b"previous")
        real_open = os.open
        attempts = []

        def bounded_open(path, flags, *a, **kw):
            if flags & os.O_CREAT:
                attempts.append(str(path))
                if len(attempts) > 20:
                    raise AssertionError("temp-file creation did not finish within 20 attempts: %r" % attempts[:3])
            return real_open(path, flags, *a, **kw)

        with mock.patch.object(fc.os, "open", bounded_open):
            write(dest)
        assert 1 <= len(attempts) <= 20, (kind, attempts)
        content_ok(kind, dest)
        for j, p in enumerate(stale):
            assert p.is_file() and p.read_bytes() == ("stale %d" % j).encode("ascii"), (kind, p.name)
        assert names(d) == sorted(["r.json"] + [p.name for p in stale]), names(d)

    # Windows chmod semantics differ (only the read-only flag), so check POSIX modes elsewhere.
    if sys.platform == "win32":
        skip_check("rework3_file_mode", "Windows chmod semantics differ from POSIX")
    else:
        for i, (kind, write) in enumerate(writers):
            d = folder("mode_%d" % i)
            dest = d / "private.json"
            dest.write_bytes(b"previous")
            os.chmod(dest, 0o600)
            write(dest)
            content_ok(kind, dest)
            assert (dest.stat().st_mode & 0o777) == 0o600, (kind, oct(dest.stat().st_mode & 0o777))



def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        checks = [
            check_basic_fit_and_outputs,
            check_feature_vector,
            check_invalid_inputs_marked,
            check_degenerate_fits,
            lambda: check_roundtrip(tmp),
            check_determinism,
            check_golden_fit_reference,
            check_small_contract_details,
            check_contract_pins_and_metrics,
            check_feature_vector_exact_and_invalid_praw,
            check_survivor_pins,
            check_survivor_pins_2,
            check_fitter_geometry_and_labels,
            lambda: check_fitter_read_state_and_io(tmp),
            check_fitter_metrics_report,
            check_fitter_detection_audit_and_spearman,
            lambda: check_fitter_cross_validate_and_json(tmp),
            lambda: check_fitter_extract_clip(tmp),
            lambda: check_fitter_cli(tmp),
            lambda: check_fitter_survivor_pins(tmp),
            lambda: check_rework_survivors(tmp),
            lambda: check_rework2(tmp),
            lambda: check_rework3(tmp),
            check_metrics,
            check_future_ego_reference,
            check_progress_and_detection_audit,
            check_no_control_or_safety_refs,
            check_seeded_fuzz,
        ]
        for c in checks:
            c()
            print(getattr(c, "__name__", "check_roundtrip") + ": OK")
        if given is None:
            skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep)")
        for prop in PROPS:
            prop()
            print(prop.__name__ + ": holds OK")
        check_real_clips_cross_validation(tmp)
    print("test_epistemic_heads: OK")


class EpistemicHeadsTest(unittest.TestCase):
    """unittest entry point (python -m unittest scripts.test_epistemic_heads)."""

    def test_epistemic_heads(self) -> None:
        main()


if __name__ == "__main__":
    main()
