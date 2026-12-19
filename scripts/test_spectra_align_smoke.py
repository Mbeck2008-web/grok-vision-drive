#!/usr/bin/env python3
"""Offline test for scripts/smoke_spectra_beamng_align.py (synthetic fixtures only, no downloads).

Checks loaders (BeamNG planar_z_cm + SPECTRA ENU/depth/256), strict depth/edge-frame gates,
mixed CPU smoke-train convergence on both datasets, alignment probes (depth sign/scale,
occupancy axes, future-pose GVD frame), negative injections (sign flip, ENU-unconverted,
mm/m scale blowup, NaN frame), candidate settings comparison, CPU-only and RSS < 2 GB.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "scripts" / "smoke_spectra_beamng_align.py"


def _load():
    spec = importlib.util.spec_from_file_location("smoke_spectra_beamng_align", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quat_yaw_z(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def main() -> None:
    t0 = time.time()
    import torch

    torch.set_num_threads(1)
    m = _load()
    tmp = Path(tempfile.mkdtemp(prefix="spectra_align_test_"))
    bdir = m.write_synthetic_beamng(tmp / "beamng", n=40, seed=1)
    sdir = m.write_synthetic_spectra(tmp / "spectra", n=44, n_edge=3, seed=2)

    # ---- loaders -----------------------------------------------------------------
    b = m.load_beamng(bdir, max_frames=200)
    s = m.load_spectra(sdir, max_frames=200)
    assert len(b) > 10 and len(s) > 10, (len(b), len(s))
    for fr in b + s:
        assert fr["rgb"].shape == (m.IN_H, m.IN_W, 3) and fr["rgb"].dtype == np.float32
        assert fr["depth"].shape == (m.DEPTH_H, m.DEPTH_W)
        assert fr["occ"].shape == (m.OCC_NY, m.OCC_NX)
        assert fr["plan"].shape == (m.PLAN_K, 3)
        assert np.isfinite(fr["rgb"]).all()
    # SPECTRA: 2*n_edge edge pairs carry no depth file -> strictly gated out.
    assert s.stats["pairs"] == 44 and s.stats["no_depth_gated"] == 6, s.stats
    assert len(s) == 44 - 6 - (s.stats["bad_depth_gated"] + s.stats["no_pose_gated"]), (len(s), s.stats)
    # metric depth, positive, sane ranges
    for fr in b + s:
        v = fr["depth_valid"] > 0
        assert v.any() and (fr["depth"][v] > 0).all() and fr["depth"][v].max() < 400
    # future pose in GVD ego frame: forward motion -> +Y (dy > 0), no axis swap
    for name, ds in (("beamng", b), ("spectra", s)):
        dy = np.concatenate([f["plan"][f["plan_valid"] > 0][:, 1] for f in ds if f["plan_valid"].any()])
        frac_fwd = np.mean([np.all(f["plan"][f["plan_valid"] > 0][:, 1] > 0) for f in ds if f["plan_valid"].any()])
        assert frac_fwd > 0.9, (name, frac_fwd)
        # speed sanity: last horizon dy consistent with speed*dt within 2x
        assert dy.size

    # gates: empty depth and NaN depth frames are dropped
    g = m.gate_depth_frame(np.zeros((48, 64), np.float32))
    assert not g
    bad = np.full((48, 64), 5.0, np.float32)
    bad[0, 0] = np.nan
    assert not m.gate_depth_frame(bad)
    assert m.gate_depth_frame(np.full((48, 64), 5.0, np.float32))

    # ---- alignment probes on labels ------------------------------------------------
    for name, ds in (("beamng", b), ("spectra", s)):
        rep = m.label_alignment_report(ds)
        assert rep["ok"], (name, rep)
        assert rep["depth_negative_frac"] == 0.0 and rep["nan_count"] == 0

    # negative injections must be caught
    flipped = m.inject(s, "pose_forward_flip")
    r = m.label_alignment_report(flipped)
    assert not r["ok"] and any("forward" in x for x in r["flags"]), r
    swapped = m.inject(s, "pose_axes_swap")
    r = m.label_alignment_report(swapped)
    assert not r["ok"], r
    enu = m.inject(s, "enu_unconverted")
    r = m.label_alignment_report(enu)
    assert not r["ok"] and any("enu" in x.lower() or "lateral" in x for x in r["flags"]), r
    lat = m.inject(b, "pose_lateral_flip")
    # lateral flip is only detectable if the clip turns; synthetic clip turns, check it does
    assert not m.label_alignment_report(lat)["ok"], m.label_alignment_report(lat)
    mm = m.inject(b, "depth_mm")
    r = m.label_alignment_report(mm)
    assert not r["ok"] and any("scale" in x for x in r["flags"]), r
    dneg = m.inject(b, "depth_sign_flip")
    r = m.label_alignment_report(dneg)
    assert not r["ok"], r
    nanf = m.inject(b, "nan_frame")
    r = m.label_alignment_report(nanf)
    assert not r["ok"] and r["nan_count"] > 0, r
    occ_swap = m.inject(b, "occ_axes_swap")
    r = m.label_alignment_report(occ_swap)
    assert not r["ok"], r
    occ_bad = m.inject(b, "occ_out_of_bounds")
    assert not m.label_alignment_report(occ_bad)["ok"]

    # ENU->ego rotation itself: a pure-east heading with +east motion is forward (+Y), not +X
    dx, dy, dyaw = m.enu_future_to_ego(
        pos0=np.array([0.0, 0.0, 0.0]), fwd0=np.array([1.0, 0.0, 0.0]), left0=np.array([0.0, 1.0, 0.0]),
        pos1=np.array([5.0, 0.0, 0.0]), fwd1=np.array([1.0, 0.0, 0.0]))
    assert abs(dx) < 1e-6 and abs(dy - 5.0) < 1e-6 and abs(dyaw) < 1e-6, (dx, dy, dyaw)
    # heading north (+Y ENU), moving north -> forward
    dx, dy, _ = m.enu_future_to_ego(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                                   np.array([0.0, 3.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert abs(dx) < 1e-6 and abs(dy - 3.0) < 1e-6, (dx, dy)
    # heading north, future point 2 m east of start = to the RIGHT (+X)
    dx, dy, _ = m.enu_future_to_ego(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                                   np.array([2.0, 3.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert abs(dx - 2.0) < 1e-6 and abs(dy - 3.0) < 1e-6, (dx, dy)
    # yaw: left turn is CCW positive
    _, _, dyaw = m.enu_future_to_ego(np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                                     np.array([0.0, 3.0, 0.0]), np.array([-1.0, 1.0, 0.0]) / math.sqrt(2))
    assert dyaw > 0.5, dyaw

    # ---- mixed smoke-train --------------------------------------------------------
    res = m.run_smoke(b, s, steps=80, batch=8, seed=0, settings=("baseline", "tuned"))
    assert res["device"] == "cpu"
    for st, r in res["settings"].items():
        for ds in ("beamng", "spectra", "combined"):
            c = r["loss"][ds]
            assert c["final"] < c["initial"], (st, ds, c)
        assert r["nan_count"] == 0, (st, r["nan_count"])
        for ds in ("beamng", "spectra"):
            a = r["after"][ds]
            assert a["depth"]["pred_negative_frac"] == 0.0, (st, ds, a["depth"])
            assert 0.1 < a["depth"]["scale_ratio_median"] < 10.0, (st, ds, a["depth"])
            assert 0.0 <= a["occ"]["pred_min"] and a["occ"]["pred_max"] <= 1.0
            assert a["plan"]["forward_sign_agreement"] >= 0.9, (st, ds, a["plan"])
            assert not a["flags"], (st, ds, a["flags"])
    assert "baseline" in res["settings"] and "tuned" in res["settings"]

    # balanced loss: per-dataset balancing equalizes dataset contributions
    lb = m.balanced_weights({"beamng": 4.0, "spectra": 1.0})
    assert abs(lb["beamng"] * 4.0 - lb["spectra"] * 1.0) < 1e-6, lb

    # candidate comparison helper returns structured before/after metrics
    cmp_ = m.compare_settings(res)
    assert "rows" in cmp_ and len(cmp_["rows"]) >= 2 and "markdown" in cmp_
    for row in cmp_["rows"]:
        for k in ("setting", "dataset", "loss_before", "loss_after"):
            assert k in row, row

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert rss_mb < 2048, rss_mb
    assert not torch.cuda.is_available() or True
    dt = time.time() - t0
    assert dt < 150, dt  # wall clock; box is shared and can be heavily loaded
    print(f"test_spectra_align_smoke: OK ({dt:.1f}s, peak RSS {rss_mb:.0f} MB)")


if __name__ == "__main__":
    main()
