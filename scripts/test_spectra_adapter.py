#!/usr/bin/env python3
"""Opt-in SPECTRA adapter (python/data/spectra_adapter.py): offline tests on tiny synthetic fixtures.

* calib.yaml parsing (intrinsics, distortion, rectified K/P/R, extrinsics) and clear errors when malformed.
* rectify_rgb: identity calibration is a no-op; a distorted synthetic image is rectified back to the
  pinhole rendering (round trip), shape preserved.
* depth decode (uint16 / 256, 0 -> NaN, GVD uint16 cm), support decode (0 / 1..254 / 255, weight),
  moving mask and static/moving separation.
* gating: missing-depth edge pairs, empty depth, frames.csv status != ok, missing pose,
  include_invalid diagnostics, require_complete_plan.
* ENU -> GVD ego plan targets (#381 contract: 33 horizons 10*(i/32)^2, plan (K,4) x,y,yaw,speed,
  plan_mask, masked = 0): straight East / North / diagonal -> +y forward; left turn -> -x and yaw > 0;
  right turn -> +x and yaw < 0; tail horizons and timestamp gaps masked.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.data import spectra_adapter as sa  # noqa: E402

W, H = 64, 48
T_BASE_NS = 1_729_750_520_000_000_000

# lidar body (x fwd, y left, z up) -> raw left cam (x right, y down, z fwd)
R_CAM_LIDAR = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def _calib_text(dist=(0.0, 0.0, 0.0, 0.0), k_rect=None, drop_rect=False) -> str:
    fx = 50.0
    kr = k_rect or (fx, fx, W / 2, H / 2)
    T = np.eye(4)
    T[:3, :3] = R_CAM_LIDAR
    rows = "\n".join("  - [" + ", ".join(f"{v:.6f}" for v in r) + "]" for r in T)
    rect = "" if drop_rect else f"""stereo_rectification:
  image_size_wh: [{W}, {H}]
  R_rect_left:
  - [1.0, 0.0, 0.0]
  - [0.0, 1.0, 0.0]
  - [0.0, 0.0, 1.0]
  P_rect_left:
  - [{kr[0]}, 0.0, {kr[2]}, 0.0]
  - [0.0, {kr[1]}, {kr[3]}, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  R_rect_right:
  - [1.0, 0.0, 0.0]
  - [0.0, 1.0, 0.0]
  - [0.0, 0.0, 1.0]
  P_rect_right:
  - [{kr[0]}, 0.0, {kr[2]}, -23.25]
  - [0.0, {kr[1]}, {kr[3]}, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  baseline_m: 0.465
"""
    return f"""sequence: synthetic
cameras:
  rgb_left:
    model: pinhole-radtan
    resolution: [{W}, {H}]
    intrinsics_fu_fv_cu_cv: [50.0, 50.0, {W / 2}, {H / 2}]
    distortion: [{", ".join(str(d) for d in dist)}]
  rgb_right:
    model: pinhole-radtan
    resolution: [{W}, {H}]
    intrinsics_fu_fv_cu_cv: [50.0, 50.0, {W / 2}, {H / 2}]
    distortion: [0, 0, 0, 0]
extrinsics:
  T_rgb_left_trajectory:
{rows}
{rect}"""


def _yaw_quat(psi: float) -> tuple[float, float, float, float]:
    """Lidar body -> ENU for heading psi (CCW from East), level."""
    return (0.0, 0.0, math.sin(psi / 2), math.cos(psi / 2))


def _save(path: Path, arr: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), arr), path


def make_sequence(
    root: Path,
    *,
    n_pairs: int = 12,
    dt: float = 0.5,
    motion: str = "east",
    turn_rate: float = 0.0,
    speed: float = 4.0,
    edge_pairs: int = 2,
    pose_gap: tuple[float, float] | None = None,
    traj_duration: float | None = None,
    empty_depth_idx: int | None = None,
    bad_status_idx: int | None = None,
    moving_box: bool = True,
    calib_text: str | None = None,
) -> Path:
    """Tiny synthetic SPECTRA sequence. Pairs every dt s; first edge_pairs have no depth."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "calib.yaml").write_text(calib_text or _calib_text(), encoding="utf-8")
    t0 = T_BASE_NS / 1e9
    stems = [T_BASE_NS + int(round(i * dt * 1e9)) for i in range(n_pairs)]
    with (root / "pairs.csv").open("w", encoding="utf-8") as fh:
        fh.write("stem,left_file,right_file,t_left_ns,t_right_ns,dt_ms,residual_ms\n")
        for s in stems:
            fh.write(f"{s},{s}.png,{s - 1000}.png,{s},{s - 1000},-0.001,0.0\n")
    rng = np.random.default_rng(0)
    for s in stems:
        _save(root / "rgb" / "left" / f"{s}.png", rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    fr = ["stem,status,t_pose_s"]
    for i, s in enumerate(stems):
        if i < edge_pairs:
            continue
        dense = np.full((H, W), 10 * 256, np.uint16)
        dense[: H // 4] = 0  # sky: no depth
        sparse = np.zeros((H, W), np.uint16)
        sparse[H // 2 :: 4, :: 4] = 12 * 256
        support = np.full((H, W), 3, np.uint8)
        support[H // 2 :: 4, :: 4] = 0
        support[: H // 4] = 255
        moving = np.zeros((H, W), np.uint8)
        if moving_box:
            moving[H // 2 : H // 2 + 4, 10:20] = 255
        if empty_depth_idx == i:
            dense[:] = 0
            support[:] = 255
        for layer, arr in (("dense", dense), ("sparse", sparse), ("support", support), ("moving", moving)):
            _save(root / "depth" / layer / f"{s}.png", arr)
        status = "unsure" if bad_status_idx == i else "ok"
        fr.append(f"{s},{status},{s / 1e9:.6f}")
    (root / "depth").mkdir(exist_ok=True)
    (root / "depth" / "frames.csv").write_text("\n".join(fr) + "\n", encoding="utf-8")

    # trajectory: starts at first depth frame, 20 Hz
    t_start = stems[edge_pairs] / 1e9
    dur = traj_duration if traj_duration is not None else (stems[-1] / 1e9 - t_start)
    ts = np.arange(0.0, dur + 1e-9, 0.05)
    if pose_gap is not None:
        ts = ts[(ts < pose_gap[0]) | (ts > pose_gap[1])]
    base = {"east": 0.0, "north": math.pi / 2, "diag": math.pi / 4}[motion]
    lines = ["# synthetic traj", "# timestamp x y z q_x q_y q_z q_w"]
    x = y = 0.0
    prev = 0.0
    for k, tt in enumerate(ts):
        psi_mid = base + turn_rate * (tt + prev) / 2
        if k > 0:
            x += speed * (tt - prev) * math.cos(psi_mid)
            y += speed * (tt - prev) * math.sin(psi_mid)
        prev = tt
        q = _yaw_quat(base + turn_rate * tt)
        lines.append(f"{t_start + tt:.6f} {x:.6f} {y:.6f} 0.0 " + " ".join(f"{v:.9f}" for v in q))
    (root / "lidar_ins").mkdir(exist_ok=True)
    (root / "lidar_ins" / "traj.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert t0
    return root


def _expect_error(fn, needle: str) -> None:
    try:
        fn()
    except sa.SpectraFormatError as exc:
        assert needle in str(exc), (needle, str(exc))
    else:
        raise AssertionError(f"expected SpectraFormatError containing {needle!r}")


def check_calib(tmp: Path) -> None:
    p = tmp / "calib_ok"
    p.mkdir()
    (p / "calib.yaml").write_text(_calib_text(dist=(-0.2, 0.1, 0.0, 0.0)), encoding="utf-8")
    c = sa.load_calib(p)
    assert c.sequence == "synthetic"
    assert c.cameras["rgb_left"].K[0, 0] == 50.0 and c.cameras["rgb_left"].distortion[0] == -0.2
    assert c.rect_intrinsics == {"fx": 50.0, "fy": 50.0, "cx": W / 2, "cy": H / 2}
    assert c.K_rect.shape == (3, 3) and np.allclose(c.R_rect_left, np.eye(3))
    assert abs(c.baseline_m - 0.465) < 1e-9 and c.image_size_wh == (W, H)
    assert np.allclose(c.extrinsics["T_rgb_left_trajectory"][:3, :3], R_CAM_LIDAR)
    # ego frame == lidar body for this synthetic extrinsic
    # lidar x fwd -> ego y fwd, lidar y left -> ego -x
    assert np.allclose(c.R_lidar_ego() @ [0, 1, 0], [1, 0, 0], atol=1e-9)
    assert np.allclose(c.R_lidar_ego() @ [1, 0, 0], [0, -1, 0], atol=1e-9)
    (p / "bad.yaml").write_text("cameras: [", encoding="utf-8")
    _expect_error(lambda: sa.load_calib(p / "bad.yaml"), "cannot parse")
    (p / "norect.yaml").write_text(_calib_text(drop_rect=True), encoding="utf-8")
    _expect_error(lambda: sa.load_calib(p / "norect.yaml"), "stereo_rectification")
    _expect_error(lambda: sa.load_calib(p / "missing.yaml"), "missing calibration")
    print("calib: intrinsics/distortion/rectified K,R,P/extrinsics parsed; malformed -> SpectraFormatError OK")


def check_rectify(tmp: Path) -> None:
    import cv2

    p = tmp / "rect"
    p.mkdir()
    (p / "calib.yaml").write_text(_calib_text(), encoding="utf-8")
    ident = sa.load_calib(p)
    img = np.random.default_rng(1).integers(0, 255, (H, W, 3), dtype=np.uint8)
    out = sa.rectify_rgb(img, ident)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert np.array_equal(out, img), "identity calibration must be a no-op"
    # distorted: render a checker on the pinhole grid, distort it into the raw image, rectify back
    k1 = -0.25
    (p / "calib.yaml").write_text(_calib_text(dist=(k1, 0.0, 0.0, 0.0)), encoding="utf-8")
    dist_c = sa.load_calib(p)
    yy, xx = np.mgrid[0:H, 0:W]
    pinhole = (127 + 100 * np.sin(xx / 5.0) + 50 * np.cos(yy / 4.0)).astype(np.uint8)  # smooth: bilinear resampling stays faithful
    # raw pixel (u_d) samples the pinhole image at the distorted location: build raw by inverse map
    K = dist_c.cameras["rgb_left"].K
    xn = (xx - K[0, 2]) / K[0, 0]
    yn = (yy - K[1, 2]) / K[1, 1]
    # find undistorted -> distorted: iterate
    xd, yd = xn.copy(), yn.copy()
    for _ in range(20):
        r2 = xd * xd + yd * yd
        xd = xn / (1 + k1 * r2)
        yd = yn / (1 + k1 * r2)
    map_x = (xd * K[0, 0] + K[0, 2]).astype(np.float32)
    map_y = (yd * K[1, 1] + K[1, 2]).astype(np.float32)
    raw = cv2.remap(pinhole, map_x, map_y, cv2.INTER_CUBIC)
    rec = sa.rectify_rgb(raw, dist_c, interpolation=cv2.INTER_CUBIC)
    inner = (slice(8, H - 8), slice(8, W - 8))
    err_raw = float(np.mean(np.abs(raw[inner].astype(float) - pinhole[inner].astype(float))))
    err_rec = float(np.mean(np.abs(rec[inner].astype(float) - pinhole[inner].astype(float))))
    assert rec.shape == pinhole.shape
    assert err_rec < 0.35 * err_raw, (err_rec, err_raw)
    print(f"rectify: identity no-op; distorted round trip mean abs err raw {err_raw:.2f} -> rectified {err_rec:.2f} OK")


def check_labels(tmp: Path) -> None:
    d = sa.decode_depth(np.array([[0, 256, 2560, 12800]], np.uint16))
    assert np.isnan(d[0, 0]) and np.allclose(d[0, 1:], [1.0, 10.0, 50.0])
    cm = sa.depth_m_to_gvd_cm(d)
    assert cm.dtype == np.uint16 and cm.tolist() == [[0, 100, 1000, 5000]]
    s = sa.decode_support(np.array([[0, 1, 4, 8, 255]], np.uint8))
    assert s["measured_mask"].tolist() == [[True, False, False, False, False]]
    assert s["support_valid_mask"].tolist() == [[True, True, True, True, False]]
    w = s["support_weight"][0]
    assert w[0] == 1.0 and w[4] == 0.0 and np.all(np.diff(w[:4]) < 0) and np.all((w >= 0) & (w <= 1))
    m = sa.decode_moving(np.array([[0, 255]], np.uint8))
    assert m.tolist() == [[False, True]]
    _expect_error(lambda: sa.decode_depth(np.zeros((2, 2), np.uint8)), "uint16")

    seq = sa.SpectraSequence(make_sequence(tmp / "labels"))
    f = next(iter(seq))
    assert f["depth"].shape == (H, W) and f["depth"].dtype == np.float32
    assert np.isnan(f["depth"][: H // 4]).all() and np.allclose(f["depth"][H // 4 :], 10.0)
    assert np.nanmax(f["depth_sparse"]) == 12.0
    assert f["rgb"].shape == (H, W, 3) and f["rgb_rectified"]
    vd = f["valid_depth_mask"]
    assert not vd[: H // 4].any() and vd[H // 4 :].all()
    assert (f["depth_cm"][~vd] == 0).all() and (f["depth_cm"][vd] == 1000).all()
    mv = f["moving_mask"]
    assert mv.sum() == 40
    assert np.array_equal(f["static_mask"], vd & ~mv) and not f["static_mask"][mv].any()
    assert f["static_mask"].sum() + (vd & mv).sum() == vd.sum()
    print("labels: depth /256 + 0->NaN, GVD cm, support 0/1..254/255 + weight, moving/static split OK")


def check_gating(tmp: Path) -> None:
    root = make_sequence(tmp / "gate", empty_depth_idx=5, bad_status_idx=6)
    seq = sa.SpectraSequence(root)
    s = seq.summary()
    assert s["pairs"] == 12, s
    assert s["reasons"].get("missing_depth") == 2, s
    assert s["reasons"].get("empty_depth") == 1 and s["reasons"].get("depth_status_not_ok") == 1, s
    assert s["valid"] == 8 and len(seq) == 8, s
    assert len(list(seq)) == 8
    allseq = sa.SpectraSequence(root, include_invalid=True)
    assert len(allseq) == 12
    frames = list(allseq)
    bad = [f for f in frames if not f["valid"]]
    assert len(bad) == 4
    edge = [f for f in frames[:2]]
    assert all("missing_depth" in f["invalid_reasons"] and f["depth"] is None for f in edge)
    assert any("empty_depth" in f["invalid_reasons"] for f in bad)
    assert any("depth_status_not_ok" in f["invalid_reasons"] for f in bad)
    # missing pose: trajectory ends well before the last frames
    root2 = make_sequence(tmp / "nopose", traj_duration=2.0)
    s2 = sa.SpectraSequence(root2, include_invalid=True)
    miss = [r for r in s2.records if "missing_pose" in r.invalid_reasons]
    assert len(miss) >= 2, [r.invalid_reasons for r in s2.records]
    # incomplete plan gate is opt-in
    assert sa.SpectraSequence(root).summary()["plan_complete"] == 0
    s3 = sa.SpectraSequence(root, require_complete_plan=True).summary()
    posed = sum("missing_pose" not in r.invalid_reasons for r in sa.SpectraSequence(root, include_invalid=True).records)
    assert s3["valid"] == 0 and s3["reasons"].get("incomplete_future_plan") == posed, (s3, posed)
    print(f"gating: {s}; missing_pose {len(miss)} frames; require_complete_plan gates OK")


def _first_plan(root: Path, **kw):
    seq = sa.SpectraSequence(root, **kw)
    return next(iter(seq))


def check_plan_geometry(tmp: Path) -> None:
    assert sa.PLAN_STEPS == 33 and len(sa.PLAN_T_IDXS) == 33
    assert sa.PLAN_T_IDXS[0] == 0.0 and abs(sa.PLAN_T_IDXS[-1] - 10.0) < 1e-12
    assert all(b > a for a, b in zip(sa.PLAN_T_IDXS, sa.PLAN_T_IDXS[1:]))
    hs = np.array(sa.PLAN_T_IDXS)
    for motion in ("east", "north", "diag"):
        f = _first_plan(make_sequence(tmp / f"straight_{motion}", n_pairs=30, motion=motion))
        plan, mask = f["plan"], f["plan_mask"]
        assert plan.shape == (33, 4) and plan.dtype == np.float32 and mask.shape == (33,)
        assert np.array_equal(plan[0], np.array([0, 0, 0, plan[0, 3]], np.float32)) and mask[0] == 1.0
        ok = mask >= 0.5
        assert ok.sum() >= 10, (motion, ok.sum())
        assert np.all(plan[ok, 1] >= -1e-4), (motion, plan[ok, 1])
        assert np.max(np.abs(plan[ok, 0])) < 1e-3, (motion, plan[ok, 0])
        assert np.max(np.abs(plan[ok, 2])) < 1e-4
        # forward distance ~ speed * horizon
        exp = 4.0 * hs[ok]
        assert np.allclose(plan[ok, 1], exp, atol=0.05), (motion, plan[ok, 1], exp)
        assert np.allclose(plan[ok, 3], 4.0, atol=0.05)
        # tail masked and zero
        assert np.all(mask[~ok] == 0.0) and np.all(plan[~ok] == 0.0) and np.all(f["plan_xyz"][~ok] == 0.0)
        assert np.all(np.isfinite(plan)) and np.isfinite(f["plan_xyz"]).all()
        k_last = int(np.max(np.nonzero(ok)))
        assert hs[k_last] <= 30 * 0.5 - 2 * 0.5 + 0.1
    # left turn (CCW, +0.3 rad/s): future points to the left (-x), yaw > 0
    fl = _first_plan(make_sequence(tmp / "left", n_pairs=30, turn_rate=0.3))
    ok = fl["plan_mask"] >= 0.5
    idx = np.nonzero(ok)[0]
    far = idx[idx > 5]
    assert np.all(fl["plan"][far, 0] < 0), fl["plan"][far, 0]
    assert np.all(fl["plan"][far, 2] > 0), fl["plan"][far, 2]
    fr = _first_plan(make_sequence(tmp / "right", n_pairs=30, turn_rate=-0.3))
    ok = fr["plan_mask"] >= 0.5
    idx = np.nonzero(ok)[0]
    far = idx[idx > 5]
    assert np.all(fr["plan"][far, 0] > 0), fr["plan"][far, 0]
    assert np.all(fr["plan"][far, 2] < 0), fr["plan"][far, 2]
    # arc radius check: left turn R = v / w = 4 / 0.3
    k = far[-1]
    dt = hs[k]
    psi = 0.3 * dt
    R = 4.0 / 0.3
    assert abs(fl["plan"][k, 0] - (-R * (1 - math.cos(psi)))) < 0.05, (fl["plan"][k], -R * (1 - math.cos(psi)))
    assert abs(fl["plan"][k, 1] - R * math.sin(psi)) < 0.05
    assert abs(fl["plan"][k, 2] - psi) < 1e-3
    print("plan geometry: E/N/diag straight -> +y fwd, x~0; left -> -x & yaw>0; right -> +x & yaw<0; tail masked 0 OK")


def check_gap_mask(tmp: Path) -> None:
    # 2 s hole in the trajectory starting 1.0 s after its start
    root = make_sequence(tmp / "gap", n_pairs=30, pose_gap=(1.0, 3.0))
    f = _first_plan(root)
    hs = np.array(sa.PLAN_T_IDXS)
    t_rel0 = 0.0
    ok = f["plan_mask"] >= 0.5
    # horizons that land before the gap stay valid, horizons past the gap start are masked
    before = (hs > 0.0) & (hs <= 0.95 + 1e-9)  # last pose before the hole is at 0.95 s
    after = hs > 1.0
    assert ok[before].all(), (hs[before], ok[before])
    assert not ok[after].any(), (hs[after], ok[after])
    assert np.all(f["plan"][~ok] == 0.0)
    # custom horizons
    seq = sa.SpectraSequence(root, horizons_s=(0.0, 0.5, 1.0, 2.0))
    g = next(iter(seq))
    assert g["plan"].shape == (4, 4) and g["plan_mask"].tolist() == [1.0, 1.0, 0.0, 0.0]
    print("gap mask: horizons crossing a >1 s pose gap masked, custom horizons OK")


def check_matches_381() -> None:
    try:
        from python.train import plan_labels as pl  # type: ignore
    except Exception:
        print("#381 plan_labels not on this checkout: constants checked against documented values only")
        return
    assert tuple(pl.PLAN_T_IDXS) == sa.PLAN_T_IDXS and pl.PLAN_STEPS == sa.PLAN_STEPS
    assert tuple(pl.PLAN_FIELDS) == sa.PLAN_FIELDS and pl.DEFAULT_MAX_GAP_S == sa.DEFAULT_MAX_GAP_S
    print("#381 plan_labels constants identical (PLAN_T_IDXS, PLAN_STEPS, PLAN_FIELDS, max gap) OK")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        check_calib(tmp)
        check_rectify(tmp)
        check_labels(tmp)
        check_gating(tmp)
        check_plan_geometry(tmp)
        check_gap_mask(tmp)
        check_matches_381()
    print("test_spectra_adapter: all OK")


if __name__ == "__main__":
    main()
