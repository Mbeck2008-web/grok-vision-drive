#!/usr/bin/env python3
"""Offline CPU checks for the Reality View far-chase visualizer (python/viz/rv_far_view.py).

Spec/AC: /workspace/shared-cache/gvd-rv-far-visualizer-spec.md (copied into the PR body).

AC1 Preset pose math: ``far`` = (0, -14, 7) m, pitch -11 deg, vfov 50, orthonormal basis;
    ``near`` (pose A) and ``default`` presets keep their poses.
AC2 Ego in the lower third: ego bbox centre at v in [2/3 H, 0.85 H], centred in u; the whole
    ego bbox is in frame; the horizon sits at v in [0.15 H, 0.45 H] (far road visible).
AC3 Ribbon on the road: on a synthetic flat road the ribbon pixels lie on observed road
    pixels and the ribbon depth matches the road depth; ribbon geometry sits on the track z.
AC4 No NaN: renders are finite; NaN / inf / negative depth never splats; a NaN track sample
    breaks the ribbon instead of bridging it.
AC5 Default-off contract: Reality View flag still defaults OFF, the live placeholder is
    unchanged, rv_far_view imports no safety / supervisor / GT modules.
AC6 No distance limit (Michael 2026-12-07 7:16 PM): points at 150 / 400 / 650 m are kept and
    rendered, preset far planes are far beyond any scene depth, the recorded-depth decoder only
    drops the sensor's no-return sentinel, and the point budget downsample is per pixel, never by
    distance (far-point share unchanged).
AC7 Determinism: identical inputs give byte-identical output.
"""
from __future__ import annotations

import ast
import hashlib
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import reality_view_c as C  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.rv_ego_model import BOX_H, BOX_HALF_W, BOX_Y0, BOX_Y1, BOX_Y_CENTER  # noqa: E402

W, H = 320, 180


def _road_view(width: int = 160, height: int = 120, *, cam_id: str = "main") -> F.SourceFrame:
    """Main-like camera at (0, 1.2, 1.26), pitch -6, vfov 34 over a flat z=0 road; sky = NaN."""
    cam = C.camera_from_angles(cam_id, (0.0, 1.2, 1.26), 0.0, -6.0, 34.0, width, height,
                               near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    xc = (xs + 0.5 - cam.cx) / cam.fx
    yc = -(ys + 0.5 - cam.cy) / cam.fy
    rot = cam.rotation_matrix()  # rows right, up, fwd
    dz = xc * rot[0, 2] + yc * rot[1, 2] + rot[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-9, -cam.pos[2] / dz, np.nan)
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[..., 0] = 90 + (xs.astype(np.int64) % 7) * 10
    rgb[..., 1] = 90
    rgb[..., 2] = 80 + (ys.astype(np.int64) % 5) * 10
    return F.SourceFrame(cam=cam, rgb=rgb, depth_m=t.astype(np.float32))


def _project(cam: C.CameraPose, p) -> tuple[float, float, float]:
    rel = np.asarray(p, np.float64) - np.asarray(cam.pos, np.float64)
    c = cam.rotation_matrix() @ rel
    return cam.cx + cam.fx * c[0] / c[2], cam.cy - cam.fy * c[1] / c[2], float(c[2])


# ------------------------------------------------------------------ AC1
def check_preset_pose_math() -> None:
    far = C.chase_pose_preset("far", W, H)
    assert far.pos == (0.0, -14.0, 7.0), far.pos
    assert C.FAR_CHASE_POS_M == (0.0, -14.0, 7.0)
    assert C.FAR_CHASE_PITCH_DEG == -11.0 and C.FAR_CHASE_FOV_V_DEG == 50.0
    rot = far.rotation_matrix()
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert math.isclose(math.degrees(math.asin(far.fwd[2])), -11.0, abs_tol=1e-9)
    assert abs(far.fwd[0]) < 1e-12 and far.fwd[1] > 0 and far.up[2] > 0 and far.right[0] > 0.999
    assert math.isclose(far.fy, (H / 2) / math.tan(math.radians(25.0)), rel_tol=1e-12)
    near = C.chase_pose_preset("near", W, H)
    assert near.pos == (0.0, -4.0, 2.6) and math.isclose(math.degrees(math.asin(near.fwd[2])), -12.0, abs_tol=1e-9)
    dflt = C.chase_pose_preset("default", W, H)
    old = C.chase_pose_default(W, H)
    assert dflt.pos == old.pos and np.allclose(dflt.rotation_matrix(), old.rotation_matrix()) and dflt.fy == old.fy
    assert set(C.RV_CHASE_PRESETS) == {"near", "default", "far"}
    try:
        C.chase_pose_preset("nope", W, H)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown preset must raise")
    # Old default chase pose untouched (existing pins depend on it).
    assert C.DEFAULT_CHASE_POS_M == (0.0, -8.0, 4.0) and C.DEFAULT_CHASE_FAR_M == 100.0


# ------------------------------------------------------------------ AC2
def check_ego_lower_third() -> None:
    for w, h in ((W, H), (960, 540), (1280, 720)):
        cam = C.chase_pose_preset("far", w, h)
        u, v, z = _project(cam, (0.0, BOX_Y_CENTER, BOX_H / 2))
        assert z > 0
        assert 2.0 / 3.0 * h <= v <= 0.85 * h, (w, h, v / h)
        assert abs(u - w / 2) <= 2.0, u
        for x in (-BOX_HALF_W, BOX_HALF_W):
            for y in (BOX_Y0, BOX_Y1):
                for zz in (0.0, BOX_H):
                    cu, cv, cz = _project(cam, (x, y, zz))
                    assert cz > 0 and 0 <= cu < w and 0 <= cv < h, (x, y, zz, cu, cv)
        hv = F.horizon_v(cam)
        assert 0.15 * h <= hv <= 0.45 * h, hv / h
    # The near preset is the close-up one: the ego is bigger there.
    nr = C.chase_pose_preset("near", W, H)
    fr = C.chase_pose_preset("far", W, H)
    span = lambda cam: abs(_project(cam, (BOX_HALF_W, BOX_Y1, 0))[0] - _project(cam, (-BOX_HALF_W, BOX_Y1, 0))[0])
    assert span(fr) < 0.5 * span(nr)


# ------------------------------------------------------------------ AC3
def check_ribbon_on_road() -> None:
    cam = C.chase_pose_preset("far", W, H)
    view = _road_view()
    pts, cols, foot = F.unproject_unbounded(view)
    scene = F.render_splats(pts, cols, foot, cam)
    # The synthetic front camera first sees the road ~4.2 m ahead, so the on-road check starts at 4.5 m.
    track = np.stack([np.zeros(200), np.linspace(4.5, 80.0, 200), np.zeros(200)], axis=1)
    geo = F.ribbon_samples(track)
    assert geo.shape[1] == 3 and geo.shape[0] > 100
    assert np.all(np.abs(geo[:, 2] - F.RIBBON_LIFT_M) < 1e-9)
    assert F.RIBBON_LIFT_M <= 0.05 and np.all(np.abs(geo[:, 0]) <= F.RIBBON_WIDTH_M / 2 + 1e-9)
    rgb, alpha, rdepth = F.render_ribbon_layer(track, cam, scene.depth_m, scene.observed)
    on = alpha > 0
    assert on.sum() > 200, on.sum()
    frac_on_road = float((scene.observed & on).sum()) / float(on.sum())
    assert frac_on_road >= 0.98, frac_on_road
    both = on & scene.observed
    rel = np.abs(rdepth[both] - scene.depth_m[both]) / scene.depth_m[both]
    assert float(np.median(rel)) <= 0.02, float(np.median(rel))
    assert np.all(rgb[on].astype(int).sum(axis=1) > 0)
    # From the nose (2.4 m) the ribbon still draws over ground no camera saw (not occluded by a hole).
    nose = np.stack([np.zeros(20), np.linspace(2.4, 4.4, 20), np.zeros(20)], axis=1)
    _, alpha_n, _ = F.render_ribbon_layer(nose, cam, scene.depth_m, scene.observed)
    assert (alpha_n > 0).sum() > 20
    # Coarse road splats at the ribbon's own height must not cut the ribbon into bands (the
    # far-road "ladder"): on an open flat road with the height buffer, >= 99% of the ribbon shows.
    big = C.chase_pose_preset("far", 960, 540)
    for res in ((160, 120), (64, 48)):
        rv = _road_view(*res)
        rp, rc, rf = F.unproject_unbounded(rv)
        rs = F.render_splats(rp, rc, rf, big)
        long_track = np.stack([np.zeros(200), np.linspace(4.5, 120.0, 200), np.zeros(200)], axis=1)
        geo_l = F.ribbon_samples(long_track)
        raw = F.render_splats(geo_l, np.zeros((geo_l.shape[0], 3), np.uint8), np.full(geo_l.shape[0], F.RIBBON_STEP_M * 1.5), big)
        _, a_h, _ = F.render_ribbon_layer(long_track, big, rs.depth_m, rs.observed, scene_height_m=rs.height_m)
        shown = float((a_h > 0).sum()) / float(raw.observed.sum())
        assert shown >= 0.99, (res, shown)
    # A tall occluder (2 m high, nearer) still hides the ribbon when heights are given.
    tall_h = np.full(scene.depth_m.shape, 2.0, np.float32)
    _, alpha3, _ = F.render_ribbon_layer(track, cam, np.full(scene.depth_m.shape, 5.0, np.float32),
                                         np.ones(scene.depth_m.shape, bool), scene_height_m=tall_h)
    assert alpha3.sum() == 0
    # Lifted-in-the-air ribbon must not pass as "on the road": a wall in front occludes it.
    wall = scene.depth_m.copy()
    obs = scene.observed.copy()
    wall[:, :] = 5.0
    obs[:, :] = True
    _, alpha2, _ = F.render_ribbon_layer(track, cam, wall, obs)
    assert alpha2.sum() == 0, "ribbon must be depth-tested against nearer scene"


# ------------------------------------------------------------------ AC4
def check_no_nan() -> None:
    cam = C.chase_pose_preset("far", W, H)
    view = _road_view(64, 48)
    d = view.depth_m.copy()
    d[0:5, :] = np.nan
    d[5:8, :] = np.inf
    d[8:10, :] = -3.0
    d[10:12, :] = 0.0
    bad = F.SourceFrame(cam=view.cam, rgb=view.rgb, depth_m=d)
    pts, cols, foot = F.unproject_unbounded(bad)
    assert np.all(np.isfinite(pts)) and np.all(np.isfinite(foot))
    good_count = int((np.isfinite(d) & (d > 0)).sum())
    assert pts.shape[0] == good_count, (pts.shape, good_count)
    r = F.render_splats(pts, cols, foot, cam)
    assert np.all(np.isfinite(r.depth_m)) and r.rgb.dtype == np.uint8
    assert np.all(r.depth_m[~r.observed] == 0.0)
    allbad = F.SourceFrame(cam=view.cam, rgb=view.rgb, depth_m=np.full_like(d, np.nan))
    p2, c2, f2 = F.unproject_unbounded(allbad)
    assert p2.shape == (0, 3)
    r2 = F.render_splats(p2, c2, f2, cam)
    assert not r2.observed.any() and np.all(np.isfinite(r2.depth_m))
    # NaN in the track breaks the ribbon: nothing generated across the gap.
    track = np.stack([np.zeros(41), np.linspace(5, 45, 41), np.zeros(41)], axis=1)
    track[20] = np.nan
    geo = F.ribbon_samples(track)
    assert np.all(np.isfinite(geo))
    assert not np.any((geo[:, 1] > 24.0 + 1e-6) & (geo[:, 1] < 26.0 - 1e-6)), "ribbon bridged a NaN gap"
    rgb, alpha, rd = F.render_ribbon_layer(track, cam, r.depth_m, r.observed)
    assert np.all(np.isfinite(alpha)) and np.all(np.isfinite(rd))


# ------------------------------------------------------------------ AC5
def check_default_off_contract() -> None:
    assert C.REALITY_VIEW_ENABLED_DEFAULT is False
    assert C.is_reality_view_enabled(None) is False
    assert C.is_reality_view_enabled({"viz": {}}) is False
    assert F.RV_FAR_LIVE_ENABLED is False
    code = (
        "import sys, hashlib; sys.path.insert(0, %r)\n"
        "%s"
        "from python.viz.view_select import render_reality_placeholder\n"
        "print(hashlib.sha256(render_reality_placeholder({}, 640, 360).tobytes()).hexdigest())\n"
    )
    outs = []
    for pre in ("", "import python.viz.rv_far_view\n"):
        p = subprocess.run([sys.executable, "-c", code % (str(ROOT), pre)], capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stderr
        outs.append(p.stdout.strip())
    assert outs[0] == outs[1] and len(outs[0]) == 64, outs
    src = (ROOT / "python" / "viz" / "rv_far_view.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    allowed = {"__future__", "math", "dataclasses", "typing", "numpy", "python.viz.reality_view_c"}
    assert mods <= allowed, mods - allowed
    low = src.lower()
    for word in ("supervisor", "heartbeat", "aeb", "engage", "frame_gate", "gt.jsonl", "_sem", "_depth/"):
        assert word not in low, word
    # Live/supervisor modules do not import the far view.
    for rel in ("python/viz/view_select.py", "python/viz/rv_contract.py"):
        assert "rv_far_view" not in (ROOT / rel).read_text(encoding="utf-8"), rel


# ------------------------------------------------------------------ AC6
def check_no_distance_limit() -> None:
    for name in C.RV_CHASE_PRESETS:
        assert C.chase_pose_preset(name, W, H).far_m >= 1e5, name
    assert F.RV_FAR_UNBOUNDED_M >= 1e5
    # Source pixels at 150 / 400 / 650 m straight ahead (narrow-like camera) are kept.
    cam = C.camera_from_angles("narrow", (0.0, 1.2, 1.28), 0.0, 0.0, 21.4, 64, 48,
                               near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
    depth = np.full((48, 64), np.nan, np.float32)
    depth[20:24, 10:14] = 150.0
    depth[20:24, 30:34] = 400.0
    depth[20:24, 50:54] = 650.0
    rgb = np.full((48, 64, 3), 200, np.uint8)
    pts, cols, foot = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth))
    assert pts.shape[0] == 48
    dist = pts[:, 1]
    for want in (150.0, 400.0, 650.0):
        assert int(np.sum(np.abs(dist - (want + 1.2)) < 1.0)) == 16, want
    chase = C.chase_pose_preset("far", W, H)
    r = F.render_splats(pts, cols, foot, chase)
    rendered = r.depth_m[r.observed]
    for want in (150.0, 400.0, 650.0):
        assert np.any(np.abs(rendered - (want + 1.2 + 14.0) * math.cos(math.radians(11.0))) < 15.0), want
    # A point 5 km away is still drawn (no hidden far clip anywhere in the path).
    r_far = F.render_splats(np.array([[0.0, 5000.0, 0.0]]), np.array([[255, 255, 255]], np.uint8), np.array([50.0]), chase)
    assert r_far.observed.sum() >= 1
    # Recorded depth decoding drops only the sensor no-return sentinel, never by distance.
    cm = np.array([[15000, 29990, 30000, 30005, 65535, 0]], np.uint16)
    m = F.recorded_depth_to_m(cm, sensor_far_m=300.0)
    assert m[0, 0] == 150.0 and math.isclose(float(m[0, 1]), 299.9, rel_tol=1e-6)
    assert np.isnan(m[0, 2]) and np.isnan(m[0, 3]) and np.isnan(m[0, 4]) and np.isnan(m[0, 5])
    m800 = F.recorded_depth_to_m(np.array([[65000, 65535]], np.uint16), sensor_far_m=800.0)
    assert m800[0, 0] == 650.0 and np.isnan(m800[0, 1])
    # Budget downsample is per point (uniform), never by distance: far-point share unchanged.
    rng = np.random.default_rng(0)
    n = 100_000
    big = np.zeros((n, 3))
    big[:, 1] = np.where(np.arange(n) % 2 == 0, rng.uniform(1, 50, n), rng.uniform(150, 600, n))
    idx = F.budget_indices(n, 20_000)
    assert idx.size == 20_000 and np.all(np.diff(idx) > 0)
    share = float(np.mean(big[idx, 1] > 150.0))
    assert abs(share - 0.5) <= 0.02, share
    assert F.budget_indices(10, 20).size == 10


# ------------------------------------------------------------------ AC7
def check_deterministic() -> None:
    cam = C.chase_pose_preset("far", W, H)
    view = _road_view(80, 60)
    outs = []
    for _ in range(2):
        pts, cols, foot = F.unproject_unbounded(view)
        r = F.render_splats(pts, cols, foot, cam)
        track = np.stack([np.zeros(50), np.linspace(2.4, 60, 50), np.zeros(50)], axis=1)
        rgb, a, _ = F.render_ribbon_layer(track, cam, r.depth_m, r.observed)
        img = F.composite_ribbon(r.rgb.copy(), rgb, a)
        outs.append(hashlib.sha256(img.tobytes() + r.depth_m.tobytes()).hexdigest())
    assert outs[0] == outs[1]


def check_ego_cut_and_motion_comp() -> None:
    pts = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 0.0], [3.0, 0.0, 0.8], [0.0, 10.0, 1.0]])
    keep = F.outside_ego_body(pts)
    assert keep.tolist() == [False, True, True, True]
    # Rigid transform round trip (stale-camera motion compensation).
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([5.0, -2.0, 0.5])
    out = F.rigid(pts, rot, t)
    assert np.allclose(out, pts @ rot.T + t)


def main() -> None:
    check_preset_pose_math()
    check_ego_lower_third()
    check_ribbon_on_road()
    check_no_nan()
    check_default_off_contract()
    check_no_distance_limit()
    check_deterministic()
    check_ego_cut_and_motion_comp()
    print("test_rv_far_view: OK")


if __name__ == "__main__":
    main()


def test_preset_pose_math() -> None:
    check_preset_pose_math()


def test_ego_lower_third() -> None:
    check_ego_lower_third()


def test_ribbon_on_road() -> None:
    check_ribbon_on_road()


def test_no_nan() -> None:
    check_no_nan()


def test_default_off_contract() -> None:
    check_default_off_contract()


def test_no_distance_limit() -> None:
    check_no_distance_limit()


def test_deterministic() -> None:
    check_deterministic()


def test_ego_cut_and_motion_comp() -> None:
    check_ego_cut_and_motion_comp()
