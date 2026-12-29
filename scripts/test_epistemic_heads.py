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
