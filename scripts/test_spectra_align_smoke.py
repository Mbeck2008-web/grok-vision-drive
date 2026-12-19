#!/usr/bin/env python3
"""Offline test for scripts/smoke_spectra_beamng_align.py (synthetic fixtures only, no downloads).

Checks loaders (BeamNG planar_z_cm + SPECTRA ENU/depth/256), strict depth/edge-frame gates,
mixed CPU smoke-train convergence on both datasets, alignment probes (depth sign/scale,
occupancy axes, future-pose GVD frame), negative injections (sign flip, ENU-unconverted,
mm/m scale blowup, NaN frame), candidate settings comparison, CPU-only and RSS < 2 GB.
"""
from __future__ import annotations

import importlib.util
import math
import resource
import os
import shutil
import subprocess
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


def _tmpdir_snapshot() -> set:
    import glob
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "spectra_align_*")))


def _run_cli(args: list[str], tmpdir: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "TMPDIR": tmpdir, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True,
                          timeout=240, env=env)


def main() -> None:
    t0 = time.time()
    import torch

    torch.set_num_threads(1)
    m = _load()
    tmp_before = _tmpdir_snapshot()
    tmp = Path(tempfile.mkdtemp(prefix="spectra_align_test_"))
    try:
        _run_checks(m, torch, tmp, t0, tmp_before)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not tmp.exists(), tmp
    leaked = _tmpdir_snapshot() - tmp_before
    assert not leaked, leaked   # no spectra_align_* temp dirs left behind by test or CLI runs


def _run_checks(m, torch, tmp: Path, t0: float, tmp_before: set) -> None:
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
    # speed sanity (BeamNG records speed): last-horizon forward displacement ~ speed * horizon, within 2x
    kl = m.PLAN_K - 1
    checked = 0
    for f in b:
        if f["plan_valid"][kl] > 0 and np.isfinite(f["speed"]) and f["speed"] > 0.5:
            expect = f["speed"] * m.PLAN_T[kl]
            assert 0.5 * expect <= f["plan"][kl, 1] <= 2.0 * expect, (f["plan"][kl, 1], expect)
            checked += 1
    assert checked > 10, checked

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

    # ---- Round 2: exact metric depth decoding (kills wrong depth divisors) ----------
    # Synthetic BeamNG obstacle patch is exactly 9.0 m (uint16 planar_z_cm = 900);
    # synthetic SPECTRA obstacle patch is exactly 7.0 m (uint16 = 7*256 = 1792).
    for name, ds, gt in (("beamng", b, 9.0), ("spectra", s, 7.0)):
        for i, fr in enumerate(ds):
            v = fr["depth_valid"] > 0
            n_hit = int(np.sum(np.abs(fr["depth"][v] - gt) <= 0.05))
            assert n_hit >= 20, (name, i, "obstacle depth", gt, "cells within 0.05 m:", n_hit)
    bmed = float(np.median(np.concatenate([f["depth"][f["depth_valid"] > 0] for f in b])))
    assert abs(bmed - 9.0) <= 0.05, ("beamng median depth", bmed)
    # SPECTRA: decoded obstacle cells must equal the raw uint16 / 256 exactly
    import cv2
    raw_s = sorted((Path(sdir) / "depth" / "dense").glob("*.png"))
    assert raw_s
    raw = cv2.imread(str(raw_s[len(raw_s) // 2]), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16 and np.any(raw == 7 * 256), np.unique(raw)[:5]

    # ---- Round 2: depth_target valid-weighted mean on a partially valid patch --------
    H2, W2 = 2 * m.DEPTH_H, 2 * m.DEPTH_W   # 2x2 input pixels per output cell
    dpt = np.full((H2, W2), 12.0, np.float32)
    vpt = np.ones((H2, W2), np.float32)
    vpt[1::2, :] = 0.0                        # every other row invalid -> den == 0.5 per cell
    dpt[vpt == 0] = 0.0
    out_dt, ok_dt = m.depth_target(dpt, vpt)
    assert ok_dt.all(), ok_dt.sum()
    assert np.allclose(out_dt, 12.0, atol=1e-4), (float(out_dt.min()), float(out_dt.max()))
    # 75% valid variant
    vpt2 = np.ones((H2, W2), np.float32)
    vpt2[1::2, 1::2] = 0.0
    dpt2 = np.where(vpt2 > 0, 12.0, 0.0).astype(np.float32)
    out2, ok2 = m.depth_target(dpt2, vpt2)
    assert ok2.all() and np.allclose(out2, 12.0, atol=1e-4), (float(out2.min()), float(out2.max()))
    # fully invalid -> no valid cells, zeros
    out3, ok3 = m.depth_target(np.zeros((H2, W2), np.float32), np.zeros((H2, W2), np.float32))
    assert not ok3.any() and not out3.any()

    # ---- Round 2: BEV occupancy axis order (row = forward iy, col = lateral ix) ------
    x_pt, y_pt = 3.5, 10.5
    ix = int(np.floor((x_pt - m.OCC_X[0]) / (m.OCC_X[1] - m.OCC_X[0]) * m.OCC_NX))
    iy = int(np.floor((y_pt - m.OCC_Y[0]) / (m.OCC_Y[1] - m.OCC_Y[0]) * m.OCC_NY))
    assert ix != iy and ix < m.OCC_NY and iy < m.OCC_NX, (ix, iy)
    occ_a, obs_a = m.bev_occupancy(np.array([[x_pt, y_pt, 1.0]]), ground_z=0.0)
    assert occ_a[iy, ix] == 1.0 and occ_a[ix, iy] == 0.0 and occ_a.sum() == 1.0, (np.argwhere(occ_a > 0), ix, iy)
    assert obs_a[iy, ix] == 1.0 and obs_a[ix, iy] == 0.0 and obs_a.sum() == 1.0, (np.argwhere(obs_a > 0), ix, iy)
    # left-side obstacle (x < 0) lands in the left columns, far obstacle in later rows
    occ_l, _ = m.bev_occupancy(np.array([[-8.5, 30.5, 1.0]]), ground_z=0.0)
    assert occ_l[30, 3] == 1.0 and occ_l.sum() == 1.0, np.argwhere(occ_l > 0)

    # ---- Round 2: empty frame list in inject() ---------------------------------------
    for kind in ("nan_frame", "pose_forward_flip", "depth_mm", "occ_axes_swap"):
        e = m.inject(m.FrameList([], {"kept": 0}), kind)
        assert len(e) == 0 and isinstance(e, m.FrameList), (kind, e)
    assert len(m.inject([], "nan_frame")) == 0
    # non-empty nan_frame still injects a NaN
    assert not np.isfinite(m.inject(b, "nan_frame")[len(b) // 2]["depth"]).all()

    # ---- Round 2: non-integer SPECTRA stems ------------------------------------------
    def _rename_stems(src: Path, dst: Path, with_frames_csv: bool) -> dict:
        shutil.copytree(src, dst)
        rows = list(__import__("csv").DictReader(open(dst / "pairs.csv")))
        mapping = {}
        for j, r in enumerate(rows):
            old = r["stem"]
            new = f"frame_{j:03d}"
            mapping[old] = new
            r["stem"] = new
            for key, sub in (("left_file", "rgb/left"),):
                (dst / sub / (old + ".png")).rename(dst / sub / (new + ".png"))
                r[key] = new + ".png"
            dp = dst / "depth" / "dense" / (old + ".png")
            if dp.exists():
                dp.rename(dst / "depth" / "dense" / (new + ".png"))
        import csv as _csv
        with open(dst / "pairs.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        if with_frames_csv:
            with open(dst / "depth" / "frames.csv", "w") as f:
                f.write("stem,status,t_pose_s\n")
                for old, new in mapping.items():
                    f.write(f"{new},ok,{int(old) / 1e9:.6f}\n")
        return mapping

    sp = m.load_spectra(sdir, max_frames=200)
    sd_in = tmp / "spectra_stem_in"
    _rename_stems(Path(sdir), sd_in, with_frames_csv=True)
    s_in = m.load_spectra(sd_in, max_frames=200)   # non-integer stem present in pose_t
    assert len(s_in) == len(sp) and len(s_in) > 10, (len(s_in), len(sp), s_in.stats)
    assert np.allclose(sorted(f["t"] for f in s_in), sorted(f["t"] for f in sp), atol=1e-6)
    sd_out = tmp / "spectra_stem_out"
    _rename_stems(Path(sdir), sd_out, with_frames_csv=False)
    s_out = m.load_spectra(sd_out, max_frames=200)   # non-integer stem absent from pose_t -> gated, no crash
    assert len(s_out) == 0 and s_out.stats["no_pose_gated"] == len(sp), (len(s_out), s_out.stats)

    # ---- Round 2: CLI handles 0 valid SPECTRA frames + cleans synthetic temp dirs ----
    cli_tmp = tmp / "cli_tmp"
    cli_tmp.mkdir()
    r_syn = _run_cli(["--synthetic", "--steps", "2", "--threads", "1"], str(cli_tmp))
    assert r_syn.returncode == 0, (r_syn.returncode, r_syn.stderr[-800:])
    assert not list(cli_tmp.glob("spectra_align_*")), list(cli_tmp.iterdir())
    bdir_cli = m.write_synthetic_beamng(tmp / "beamng_cli", n=12, seed=3)
    r_empty = _run_cli(["--spectra-dir", str(sd_out), "--beamng-dir", str(bdir_cli), "--steps", "2",
                        "--threads", "1", "--max-frames", "20"], str(cli_tmp))
    assert r_empty.returncode == 2, (r_empty.returncode, r_empty.stderr[-800:])
    assert "no valid SPECTRA frames" in r_empty.stderr, r_empty.stderr[-800:]
    assert "IndexError" not in r_empty.stderr and "Traceback" not in r_empty.stderr, r_empty.stderr[-800:]
    assert not list(cli_tmp.glob("spectra_align_*")), list(cli_tmp.iterdir())

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert rss_mb < 2048, rss_mb
    # CPU-only: freshly built model parameters and a forward pass stay on CPU
    mdl = m.build_model(0)
    assert all(p.device.type == "cpu" for p in mdl.parameters())
    with torch.no_grad():
        outs = mdl(torch.zeros(1, 3, m.IN_H, m.IN_W))
    assert all(o.device.type == "cpu" for o in outs)
    assert res["device"] == "cpu"
    dt = time.time() - t0
    assert dt < 150, dt  # wall clock; box is shared and can be heavily loaded
    print(f"test_spectra_align_smoke: OK ({dt:.1f}s, peak RSS {rss_mb:.0f} MB)")


if __name__ == "__main__":
    main()
