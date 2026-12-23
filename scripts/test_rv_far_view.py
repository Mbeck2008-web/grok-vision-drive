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
AC8 Photo style default, ribbon restyled to the ansr42 planner-ribbon look (solid glowing green
    band, fading with distance, never hidden); ice-blue stays selectable (``style="ice"``).
AC9 All 8 rig cameras are merged and rendered (``merge_cameras``), uniform budget only, stale
    cameras are motion-compensated by a rigid transform (``stale_transform``).
AC10 Pins for painter order, keep-mask / label alignment, boundary constants, ribbon colours.
AC11 Sky fill (Michael 10:12 PM): unobserved pixels above the horizon / open to the top get the cameras'
    own sky colour along the ray (smooth gradient fallback, never black); sky never overwrites geometry.
AC12 World-anchored memory: fills only pixels no current frame observes; fresh observations always win;
    vehicles (GT labels) are never stored, so a moved car leaves no ghost; entries age out; pixels no
    frame ever saw stay unfilled (plain soft shadow fallback only near the ego, never invented).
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
    rgb, alpha, rdepth = F.render_ribbon_layer(track, cam, scene.depth_m, scene.observed, style=F.RIBBON_ICE)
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
    _, alpha_n, _ = F.render_ribbon_layer(nose, cam, scene.depth_m, scene.observed, style=F.RIBBON_ICE)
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
        _, a_h, _ = F.render_ribbon_layer(long_track, big, rs.depth_m, rs.observed, scene_height_m=rs.height_m, style=F.RIBBON_ICE)
        shown = float((a_h > 0).sum()) / float(raw.observed.sum())
        assert shown >= 0.99, (res, shown)
    # A tall occluder (2 m high, nearer) still hides the ribbon when heights are given.
    tall_h = np.full(scene.depth_m.shape, 2.0, np.float32)
    _, alpha3, _ = F.render_ribbon_layer(track, cam, np.full(scene.depth_m.shape, 5.0, np.float32),
                                         np.ones(scene.depth_m.shape, bool), scene_height_m=tall_h, style=F.RIBBON_ICE)
    assert alpha3.sum() == 0
    # Lifted-in-the-air ribbon must not pass as "on the road": a wall in front occludes it.
    wall = scene.depth_m.copy()
    obs = scene.observed.copy()
    wall[:, :] = 5.0
    obs[:, :] = True
    _, alpha2, _ = F.render_ribbon_layer(track, cam, wall, obs, style=F.RIBBON_ICE)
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


# ------------------------------------------------------------------ AC8-AC10 (Skeptic 723a440 + restyle)
def _ray_pt(cam: C.CameraPose, dist: float) -> np.ndarray:
    return np.asarray(cam.pos, np.float64) + np.asarray(cam.fwd, np.float64) * dist


def check_painter_nearest_wins() -> None:
    cam = C.chase_pose_preset("far", 64, 48)
    near, far = _ray_pt(cam, 20.0), _ray_pt(cam, 40.0)
    red, blue = np.array([255, 0, 0], np.uint8), np.array([0, 0, 255], np.uint8)
    for order in ((0, 1), (1, 0)):
        pts = np.stack([[near, far][k] for k in order])
        cols = np.stack([[red, blue][k] for k in order])
        r = F.render_splats(pts, cols, np.array([0.01, 0.01]), cam)
        u, v = int(cam.cx), int(cam.cy)
        assert r.observed[v, u] and tuple(r.rgb[v, u]) == (255, 0, 0), (order, r.rgb[v, u])
        assert math.isclose(float(r.depth_m[v, u]), 20.0, rel_tol=1e-3)


def check_keep_mask_and_label_alignment() -> None:
    cam = C.camera_from_angles("main", (0.0, 1.2, 1.26), 0.0, -6.0, 34.0, 40, 30, near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
    h, w = 30, 40
    depth = np.full((h, w), 50.0, np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    labels = (ys * 1000 + xs).astype(np.int32)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = xs
    rgb[..., 1] = ys
    keep = np.zeros((h, w), bool)
    keep[5:25, 8:30] = True
    keep[10:12, :] = False
    for stride in (1, 2, 3):
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=stride, labels=labels)
        pts, cols, foot = F.unproject_unbounded(view)
        lab = F.unproject_labels(view)
        grid = np.zeros((h, w), bool)
        grid[::stride, ::stride] = True
        want = keep & grid
        assert pts.shape[0] == int(want.sum()) == lab.shape[0], (stride, pts.shape, want.sum())
        # label (row, col) and colour (col, row) written per pixel must agree with the point's own pixel
        assert np.all(lab // 1000 == cols[:, 1]) and np.all(lab % 1000 == cols[:, 0])
        rel = (pts - np.asarray(cam.pos)) @ cam.rotation_matrix().T
        u = np.floor(cam.cx + cam.fx * rel[:, 0] / rel[:, 2]).astype(int)
        v = np.floor(cam.cy - cam.fy * rel[:, 1] / rel[:, 2]).astype(int)
        assert np.all(u == lab % 1000) and np.all(v == lab // 1000)
        assert not np.any(want.reshape(-1)[:0])  # shape sanity
        assert not np.any(np.isin(lab // 1000, [10, 11])), "keep_mask hole leaked"
    n_full = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth))[0].shape[0]
    assert n_full == h * w
    n_s2 = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=2))[0].shape[0]
    assert n_s2 == math.ceil(h / 2) * math.ceil(w / 2)


def check_no_minimum_range() -> None:
    cam = C.camera_from_angles("main", (0.0, 1.2, 1.26), 0.0, 0.0, 34.0, 8, 6, near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
    depth = np.full((6, 8), np.nan, np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2], depth[0, 3] = 0.3, 1.0, 1.9, 2.1
    rgb = np.full((6, 8, 3), 90, np.uint8)
    pts, _, _ = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth))
    assert pts.shape[0] == 4, "close returns (< 2 m) must be kept: no range limit at either end"


def check_ego_cut_boundaries() -> None:
    e = 0.02
    inside = [
        (F.EGO_CUT_HALF_W - e, 0.0, 0.8), (-(F.EGO_CUT_HALF_W - e), 0.0, 0.8),
        (0.0, F.EGO_CUT_Y0 + e, 0.8), (0.0, F.EGO_CUT_Y1 - e, 0.8),
        (0.0, 0.0, F.EGO_CUT_Z0 + e), (0.0, 0.0, F.EGO_CUT_Z1 - e),
    ]
    outside = [
        (F.EGO_CUT_HALF_W + e, 0.0, 0.8), (-(F.EGO_CUT_HALF_W + e), 0.0, 0.8),
        (0.0, F.EGO_CUT_Y0 - e, 0.8), (0.0, F.EGO_CUT_Y1 + e, 0.8),
        (0.0, 0.0, F.EGO_CUT_Z0 - e), (0.0, 0.0, F.EGO_CUT_Z1 + e),
    ]
    assert not F.outside_ego_body(np.array(inside)).any()
    assert F.outside_ego_body(np.array(outside)).all()
    # The cut stays on the car: pinned numbers (rv_ego_model box is 0.95 half width, -2.35..2.3, 1.45 high).
    assert (F.EGO_CUT_HALF_W, F.EGO_CUT_Y0, F.EGO_CUT_Y1, F.EGO_CUT_Z0, F.EGO_CUT_Z1) == (1.05, -2.45, 2.4, 0.15, 1.6)
    assert F.EGO_CUT_HALF_W < 1.5 and F.EGO_CUT_Y1 < 3.0


def _flat_ribbon_scene(cam, track):
    geo = F.ribbon_samples(track)
    raw = F.render_splats(geo, np.zeros((geo.shape[0], 3), np.uint8), np.full(geo.shape[0], F.RIBBON_STEP_M * 1.5), cam)
    return raw


def check_ribbon_occlusion_boundaries() -> None:
    cam = C.chase_pose_preset("far", W, H)
    track = np.stack([np.zeros(100), np.linspace(4.5, 60.0, 100), np.zeros(100)], axis=1)
    raw = _flat_ribbon_scene(cam, track)
    obs = np.ones(raw.depth_m.shape, bool)
    base = raw.observed.sum()
    # depth tolerance: a scene only 1% nearer is the same surface, 20% nearer is in front.
    for scale, hidden in ((0.99, False), (0.80, True)):
        sd = np.where(raw.observed, raw.depth_m * scale, 50.0).astype(np.float32)
        _, a, d = F.render_ribbon_layer(track, cam, sd, obs, style=F.RIBBON_ICE)
        shown = int((a > 0).sum())
        assert (shown < 0.05 * base) == hidden, (scale, shown, base)
    # occluder height: 0.3 m above the ribbon is road texture, 0.6 m above is an object.
    near_sd = np.where(raw.observed, raw.depth_m * 0.5, 50.0).astype(np.float32)
    for dh, hidden in ((0.3, False), (0.6, True)):
        hgt = np.where(raw.observed, raw.height_m + dh, 0.0).astype(np.float32)
        _, a, d = F.render_ribbon_layer(track, cam, near_sd, obs, scene_height_m=hgt, style=F.RIBBON_ICE)
        assert ((a > 0).sum() < 0.05 * base) == hidden, (dh, int((a > 0).sum()), base)
    assert F.RIBBON_OCCLUDER_MIN_HEIGHT_M == 0.4 and F.RIBBON_DEPTH_TOL_REL == 0.03 and F.RIBBON_DEPTH_TOL_ABS_M == 0.3


def check_ribbon_ice_colours_and_composite() -> None:
    cam = C.chase_pose_preset("far", W, H)
    track = np.stack([np.zeros(100), np.linspace(4.5, 60.0, 100), np.zeros(100)], axis=1)
    raw = _flat_ribbon_scene(cam, track)
    zeros_d = np.zeros(raw.depth_m.shape, np.float32)
    rgb, a, d = F.render_ribbon_layer(track, cam, zeros_d, np.zeros(zeros_d.shape, bool), style=F.RIBBON_ICE)
    on = a > 0
    fill = on & (a == np.float32(F.RIBBON_FILL_ALPHA))
    edge = on & (a == np.float32(F.RIBBON_EDGE_ALPHA))
    assert fill.sum() > 50 and edge.sum() > 50 and (fill | edge).sum() == on.sum()
    assert np.all(rgb[fill] == np.array(F.ICE_FILL_RGB, np.uint8)) and np.all(rgb[edge] == np.array(F.ICE_EDGE_RGB, np.uint8))
    assert F.ICE_FILL_RGB[2] > F.ICE_FILL_RGB[0] and F.ICE_EDGE_RGB[2] >= F.ICE_EDGE_RGB[1] >= F.ICE_EDGE_RGB[0]
    # composite: 50% blend of 200 over 100 is 150; alpha 0 leaves the base; in place.
    base = np.full((4, 4, 3), 100, np.uint8)
    layer = np.full((4, 4, 3), 200, np.uint8)
    alpha = np.zeros((4, 4), np.float32)
    alpha[1, 1] = 0.5
    alpha[2, 2] = 1.0
    out = F.composite_ribbon(base, layer, alpha)
    assert out is base and base[1, 1, 0] == 150 and base[2, 2, 0] == 200 and base[0, 0, 0] == 100


def check_ribbon_green_glow_fade() -> None:
    assert F.DEFAULT_RIBBON_STYLE == F.RIBBON_GREEN == "green" and F.RIBBON_ICE == "ice"
    assert set(F.RIBBON_STYLES) == {"green", "ice"}
    g, i = F.RIBBON_STYLES["green"], F.RIBBON_STYLES["ice"]
    fr, fg, fb = g["fill"]
    assert fg > fr + 40 and fg > fb + 40, "ansr42 planner ribbon is green"
    assert all(abs(a - b) <= 30 for a, b in zip(g["fill"], (104, 172, 90))), "sampled from the ansr42 panel (102,171,91)"
    assert g["width"] > i["width"] >= 1.5 and g["glow"] > 0 and i["glow"] == 0 and g["fade"] and not i["fade"]
    cam = C.chase_pose_preset("far", 960, 540)
    track = np.stack([np.zeros(300), np.linspace(2.4, 110.0, 300), np.zeros(300)], axis=1)
    raw = _flat_ribbon_scene(cam, track)
    sd = np.zeros(raw.depth_m.shape, np.float32)
    ob = np.zeros(sd.shape, bool)
    rgb, a, d = F.render_ribbon_layer(track, cam, sd, ob)  # default style
    core = d > 0
    glow_only = (a > 0) & ~core
    assert core.sum() > 500 and glow_only.sum() > 100, (core.sum(), glow_only.sum())
    assert float(a[core].max()) >= 0.8 and float(a[glow_only].max()) < float(a[core].max())
    # fades with distance, never to nothing (no cap)
    rows = np.nonzero(core.any(axis=1))[0]
    near_row, far_row = rows.max(), rows.min()
    a_near = float(a[near_row][core[near_row]].mean())
    a_far = float(a[far_row][core[far_row]].mean())
    assert 0.05 < a_far < 0.7 * a_near, (a_near, a_far)
    assert d[core].max() > 90.0, "ribbon reaches the far end of the track"
    # solid green band, brighter edge, lane-ish width: wider than the ice ribbon at the same depth
    cr = rgb[core].astype(int)
    assert np.all(cr[:, 1] > cr[:, 0]) and np.all(cr[:, 1] > cr[:, 2])
    rgb_i, a_i, d_i = F.render_ribbon_layer(track, cam, sd, ob, style="ice")
    assert (d > 0).sum() > (d_i > 0).sum()
    assert not ((a_i > 0) & ~(d_i > 0)).any(), "ice style has no glow"
    # core on the road with a real scene (AC3 for the default style) and nothing when fully occluded
    view = _road_view(160, 120)
    pts, cols, foot = F.unproject_unbounded(view)
    scene = F.render_splats(pts, cols, foot, C.chase_pose_preset("far", W, H))
    tr2 = np.stack([np.zeros(200), np.linspace(4.5, 80.0, 200), np.zeros(200)], axis=1)
    _, a2, d2 = F.render_ribbon_layer(tr2, C.chase_pose_preset("far", W, H), scene.depth_m, scene.observed,
                                      scene_height_m=scene.height_m)
    on = d2 > 0
    assert on.sum() > 200 and float((scene.observed & on).sum()) / float(on.sum()) >= 0.98
    wall = np.full(scene.depth_m.shape, 5.0, np.float32)
    _, a3, d3 = F.render_ribbon_layer(tr2, C.chase_pose_preset("far", W, H), wall, np.ones(wall.shape, bool))
    assert a3.sum() == 0 and d3.sum() == 0, "glow must not outlive an occluded ribbon"
    try:
        F.render_ribbon_layer(tr2, C.chase_pose_preset("far", W, H), wall, np.ones(wall.shape, bool), style="neon")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown ribbon style must raise")


def _rig_items(n_far: int = 6):
    rng = np.random.default_rng(3)
    items = []
    for k, cid in enumerate(F.RV_FAR_RIG):
        cam = C.camera_from_angles(cid, (0.3 * k - 1.0, 1.0, 1.2), 0.0, -5.0, 40.0, 32, 24,
                                   near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
        depth = np.full((24, 32), np.nan, np.float32)
        depth[2, :n_far] = 160.0 + 60.0 * k  # beyond 150 m on every camera
        depth[10, :4] = 25.0 + k  # near points
        rgb = rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)
        items.append((cid, F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, labels=np.full((24, 32), k, np.int32)), None))
    return items


def check_all_eight_cams_in_render_path() -> None:
    from python.viz.rv_contract import RV_RIG_CAMERAS
    assert tuple(F.RV_FAR_RIG) == tuple(RV_RIG_CAMERAS) and len(F.RV_FAR_RIG) == 8
    items = _rig_items()
    cloud = F.merge_cameras(items, budget=1_000_000)
    assert cloud.used_cams == F.RV_FAR_RIG
    assert sorted(set(cloud.cam_index.tolist())) == list(range(8))
    for k in range(8):
        assert int((cloud.cam_index == k).sum()) == 6 + 4, k
    assert cloud.pts.shape[0] == 80 and cloud.cols.shape == (80, 3) and cloud.foot.shape == (80,) and cloud.labels.shape == (80,)
    dist = np.linalg.norm(cloud.pts[:, :2] - np.array([0.0, 0.0]), axis=1)
    for k in range(8):
        assert int(((cloud.cam_index == k) & (dist > 150.0)).sum()) == 6, "far points of every camera kept (no distance limit)"
    # the render path draws every camera: label = camera index, all 8 appear in the chase render
    chase = C.chase_pose_preset("far", 960, 540)
    r = F.render_splats(cloud.pts, cloud.cols, cloud.foot, chase, labels=cloud.cam_index.astype(np.int32))
    assert sorted(set(r.label[r.observed].tolist())) == list(range(8)), sorted(set(r.label[r.observed].tolist()))
    # a missing camera is reported, never silently replaced; an unknown id is an error
    c7 = F.merge_cameras([it for it in items if it[0] != "rear"], budget=1_000_000)
    assert "rear" not in c7.used_cams and len(c7.used_cams) == 7 and sorted(set(c7.cam_index.tolist())) == list(range(7))
    try:
        F.merge_cameras([("gt_depth", items[0][1], None)], budget=10)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown camera id must raise")
    # budget: under the cap nothing is dropped; over it the cut is uniform (every camera keeps its share)
    assert F.merge_cameras(items, budget=80).pts.shape[0] == 80
    small = F.merge_cameras(items, budget=40)
    assert small.pts.shape[0] == 40
    counts = np.bincount(small.cam_index, minlength=8)
    assert counts.min() >= 3 and counts.max() <= 7, counts
    far_share = float((np.linalg.norm(small.pts[:, :2], axis=1) > 150).mean())
    assert abs(far_share - 48.0 / 80.0) <= 0.15, far_share


def check_stale_transform() -> None:
    rng = np.random.default_rng(5)

    def rot(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        # rows: right, forward, up of the ego in world
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T @ np.eye(3)

    ref = np.array([0.33, 0.92, 0.14])
    for _ in range(5):
        ri, rj = rot(rng.uniform(-3, 3)), rot(rng.uniform(-3, 3))
        pi, pj = rng.uniform(-50, 50, 3), rng.uniform(-50, 50, 3)
        pts = rng.uniform(-300, 300, (40, 3))
        R, t = F.stale_transform(ri, pi, rj, pj, ref)
        world = (pts - ref) @ rj + pj
        want = (world - pi) @ ri.T + ref
        assert np.allclose(F.rigid(pts, R, t), want, atol=1e-9)
    R, t = F.stale_transform(rot(0.4), np.array([1.0, 2.0, 3.0]), rot(0.4), np.array([1.0, 2.0, 3.0]), ref)
    assert np.allclose(R, np.eye(3), atol=1e-12) and np.allclose(t, 0.0, atol=1e-12)
    # merge_cameras applies the per-camera transform
    items = _rig_items()
    shift = (np.eye(3), np.array([0.0, -5.0, 0.0]))
    moved = [(cid, fr, shift if cid == "rear" else None) for cid, fr, _ in items]
    a = F.merge_cameras(items, budget=1_000_000)
    b = F.merge_cameras(moved, budget=1_000_000)
    k = F.RV_FAR_RIG.index("rear")
    assert np.allclose(b.pts[b.cam_index == k], a.pts[a.cam_index == k] + np.array([0.0, -5.0, 0.0]))
    assert np.allclose(b.pts[b.cam_index != k], a.pts[a.cam_index != k])



def _sky_samples(n_az: int = 72, n_el: int = 40, colour=None):
    az = np.radians(np.linspace(-180.0, 180.0, n_az, endpoint=False))
    el = np.radians(np.linspace(-20.0, 85.0, n_el))
    a, e = np.meshgrid(az, el)
    dirs = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], axis=-1).reshape(-1, 3)
    return dirs, np.stack([colour(d) for d in dirs]).astype(np.uint8)


def check_sky_fill_never_overwrites_geometry() -> None:
    chase = C.chase_pose_preset("far", 160, 90)
    # camera sky: blue ahead (+y), red behind; brighter with elevation
    def col(d):
        base = np.array([30.0, 60.0, 200.0]) if d[1] > 0 else np.array([200.0, 60.0, 30.0])
        return np.clip(base + 40.0 * d[2], 0, 255)

    dirs, cols = _sky_samples(colour=col)
    model = F.SkyModel.from_samples(dirs, cols)
    assert model.source == "camera"
    h, w = chase.height, chase.width
    hz = int(F.horizon_v(chase))
    rng = np.random.default_rng(3)
    img = rng.integers(30, 200, (h, w, 3), dtype=np.uint8)
    obs = np.zeros((h, w), bool)
    obs[hz + 8:, :] = True                       # ground below the horizon
    obs[hz - 20:hz - 5, 60:100] = True           # a building above the horizon
    obs[hz + 20:hz + 26, 20:40] = False          # an enclosed hole in the ground (geometry above it)
    out, mask = F.sky_fill(img, obs, chase, model)
    assert np.array_equal(out[obs], img[obs]), "sky must never overwrite a pixel that has geometry"
    assert not (mask & obs).any() and mask.any()
    assert not mask[hz + 20:hz + 26, 20:40].any(), "an enclosed hole under geometry is not sky"
    assert mask[:hz - 25, :].all(), "everything open to the top above the horizon is sky"
    assert (out[mask].astype(int).sum(axis=1) > 0).all() and tuple(out[0, 80]) != tuple(F.UNKNOWN_RGB)
    assert float(out[mask][:, 2].mean()) > float(out[mask][:, 0].mean()), "forward rays take the forward (blue) sky"
    # colour follows the ray elevation, smoothly (no flat fill)
    top, near_h = out[2, 20].astype(int), out[hz - 1, 20].astype(int)
    assert not np.array_equal(top, near_h)
    # the open top of the picture below the horizon (nothing observed above it) is sky; so is a pixel above the
    # horizon that sits under a building (rule: at/above the horizon OR open to the top)
    assert mask[hz + 2:hz + 7, :60].all() and mask[hz + 2:hz + 7, 100:].all(), "unobserved rows open to the top are sky even just below the horizon"
    assert mask[hz - 2, 80], "above the horizon counts as sky even with geometry higher up the column"
    # colour follows the ray azimuth too: green sky to the left, blue to the right of the view
    dirs2, cols2 = _sky_samples(colour=lambda d: np.array([40.0, 200.0, 60.0]) if d[0] < 0 else np.array([40.0, 60.0, 200.0]))
    out_az, m_az = F.sky_fill(img, obs, chase, F.SkyModel.from_samples(dirs2, cols2))
    left, right = out_az[:hz - 25 + 12, :20][m_az[:hz - 25 + 12, :20]], out_az[:hz - 25 + 12, -20:][m_az[:hz - 25 + 12, -20:]]
    assert left[:, 1].mean() > left[:, 2].mean() and right[:, 2].mean() > right[:, 1].mean(), "sky follows the ray azimuth"
    # fallback gradient when the cameras saw no sky at all: smooth, never black
    fb = F.SkyModel.from_samples(np.empty((0, 3)), np.empty((0, 3), np.uint8))
    assert fb.source == "fallback_gradient"
    out2, m2 = F.sky_fill(img, obs, chase, fb)
    assert np.array_equal(out2[obs], img[obs]) and (out2[m2].astype(int).sum(axis=1) > 60).all()
    assert not np.array_equal(out2[2, 80], out2[hz - 26 if hz > 30 else 20, 80])
    # nothing unobserved -> nothing changes
    full = np.ones((h, w), bool)
    o3, m3 = F.sky_fill(img, full, chase, model)
    assert np.array_equal(o3, img) and not m3.any()


def _mem_ground(x0=-3.0, x1=3.0, y0=0.0, y1=20.0, step=0.2, colour=(90, 140, 70)):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    p = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    return p, np.tile(np.asarray(colour, np.uint8), (p.shape[0], 1))


def _car_pts(cx, cy, colour=(255, 0, 0)):
    xs, ys, zs = np.meshgrid(np.arange(-1.0, 1.01, 0.2), np.arange(-2.0, 2.01, 0.2), np.arange(0.2, 1.5, 0.2))
    p = np.stack([xs.ravel() + cx, ys.ravel() + cy, zs.ravel()], axis=1)
    return p, np.tile(np.asarray(colour, np.uint8), (p.shape[0], 1))


def check_world_memory_excludes_vehicles_and_ages() -> None:
    mem = F.WorldMemory(voxel_m=0.1, max_age_s=5.0, max_voxels=100_000, veh_margin_m=1.5)
    g, gc = _mem_ground()
    car, cc = _car_pts(4.0, 10.0)
    pts = np.concatenate([g, car])
    cols = np.concatenate([gc, cc])
    is_car = np.r_[np.zeros(len(g), bool), np.ones(len(car), bool)]
    foot = np.full(len(pts), 0.2)
    mem.add(pts, cols, foot, 0.0, vehicle=is_car)
    pos, rgb, _, t = mem.points()
    assert len(mem) == len(pos) > 0 and not (rgb == np.array([255, 0, 0], np.uint8)).all(axis=1).any(), "a car is never memory"
    d = np.linalg.norm(pos[:, None, :2] - car[None, ::7, :2], axis=2).min(axis=1)
    assert d.min() >= 1.5 - 1e-6, "points within the vehicle margin are not stored either"
    # the car drives away; the ground where it stood is real and now stored; it is still not in memory anywhere
    car2, cc2 = _car_pts(-5.0, 12.0)
    g2, gc2 = _mem_ground(x0=3.2, x1=6.0, y0=8.0, y1=12.0)
    pts2 = np.concatenate([g, g2, car2])
    cols2 = np.concatenate([gc, gc2, cc2])
    is_car2 = np.r_[np.zeros(len(g) + len(g2), bool), np.ones(len(car2), bool)]
    mem.add(pts2, cols2, np.full(len(pts2), 0.2), 1.0, vehicle=is_car2)
    pos, rgb, _, t = mem.points()
    assert not (rgb == np.array([255, 0, 0], np.uint8)).all(axis=1).any(), "a moved car leaves no ghost"
    in_old = (np.abs(pos[:, 0] - 4.0) < 1.0) & (np.abs(pos[:, 1] - 10.0) < 2.0) & (pos[:, 2] > 0.1)
    in_new = (np.abs(pos[:, 0] + 5.0) < 1.0) & (np.abs(pos[:, 1] - 12.0) < 2.0) & (pos[:, 2] > 0.1)
    assert not in_old.any() and not in_new.any()
    assert ((np.abs(pos[:, 0] - 4.0) < 1.5) & (np.abs(pos[:, 1] - 10.0) < 1.5) & (pos[:, 2] < 0.1)).any(), \
        "ground a car no longer covers is stored from the fresh frame"
    # latest observation wins per voxel, age follows it
    assert float(t.max()) == 1.0 and (t == 1.0).sum() >= len(g) * 0.9
    assert F.WorldMemory.age_s(t, 3.0).max() <= 3.0
    n = len(mem)
    assert len(mem.points(3.0)[0]) == n and len(mem.points(7.0)[0]) == 0, "points(t_now) hides entries past max_age_s"
    mem.prune(5.5)
    assert 0 < len(mem) <= n and mem.points()[3].min() >= 0.5 - 1e-9, "ages beyond max_age_s are dropped"
    mem.prune(7.0)
    assert len(mem) == 0
    # non-finite and absurd coordinates are dropped, never raise
    bad = np.array([[np.nan, 0, 0], [0, np.inf, 0], [1e12, 0, 0], [1.0, 1.0, 0.0]])
    assert mem.add(bad, np.zeros((4, 3), np.uint8), np.full(4, 0.1), 8.0) == 1
    # RAM cap keeps the newest
    small = F.WorldMemory(voxel_m=0.1, max_age_s=100.0, max_voxels=500)
    for k in range(4):
        gg, cg = _mem_ground(x0=k * 10.0, x1=k * 10.0 + 5.0, y0=0.0, y1=5.0, step=0.1)
        small.add(gg, cg, np.full(len(gg), 0.1), float(k))
    assert len(small) <= 500 and small.points()[3].min() >= 2.0


def check_memory_fills_only_unobserved() -> None:
    chase = C.chase_pose_preset("far", 160, 90)
    h, w = chase.height, chase.width
    g, gc = _mem_ground(x0=-6.0, x1=6.0, y0=0.0, y1=40.0, step=0.1, colour=(10, 220, 30))
    foot = np.full(len(g), 0.01)  # real source-pixel scale (cm), not a 0.25 m footprint that hides the voxel gaps
    age = np.full(len(g), 2.5)
    obs = np.zeros((h, w), bool)
    obs[:, : w // 2] = True                                  # the left half is fresh geometry
    img = np.zeros((h, w, 3), np.uint8)
    img[obs] = (200, 40, 40)
    layer = F.render_memory(g, gc, foot, age, chase, obs)
    out, filled = F.fill_unobserved(img, obs, layer)
    assert np.array_equal(out[obs], img[obs]), "memory never overwrites a currently observed pixel"
    assert not (filled & obs).any() and filled.any()
    assert (out[filled] == np.array([10, 220, 30], np.uint8)).all()
    assert (layer.label[filled] == 2500).all(), "per-pixel memory age (ms) is carried"
    unseen = ~obs & ~layer.observed
    assert unseen.any() and np.array_equal(out[unseen], img[unseen]), "pixels no frame ever saw are not invented"
    assert not filled[unseen].any()
    # fully observed frame: memory contributes nothing
    full = np.ones((h, w), bool)
    l2 = F.render_memory(g, gc, foot, age, chase, full)
    o2, f2 = F.fill_unobserved(img, full, l2)
    assert l2.point_count == 0 and not f2.any() and np.array_equal(o2, img)
    # empty memory
    l3 = F.render_memory(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0), np.empty(0), chase, obs)
    assert l3.point_count == 0 and not F.fill_unobserved(img, obs, l3)[1].any()


def _ground_hit_xy(chase) -> np.ndarray:
    """Ground-plane (z = 0) hit point (x, y) of every chase pixel; NaN where the ray misses the ground."""
    dirs = F.chase_ray_dirs(chase)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, (0.0 - chase.pos[2]) / dz, np.nan)
    return np.stack([chase.pos[0] + t * dirs[..., 0], chase.pos[1] + t * dirs[..., 1]], axis=-1)


# Spill upper bound (metres past the stored patch edge). Scope: checked on the LATERAL (left/right) sides only,
# within ground y in [-2, 6] m. The far and near edges are deliberately not checked: near the horizon one chase
# pixel spans many ground metres, so a pixel-level 0.2 m bound there is not measurable. The near edge is not
# checked for the mirror-image reason: the ground just behind the chase camera (14 m back, 7 m up) is seen at a
# steep angle close to the bottom of the frame, where a splat's screen footprint and the ground-distance-per-pixel
# vary strongly with depth, so a fixed 0.2 m ground bound is not a stable pixel test there either.
# No test bounds spill on the far or near edge. The exact-footprint pin below
# (memory_render_footprint([0.01]) == 2.0 * MEMORY_VOXEL_M) only checks the FLOOR: memory_render_footprint is an
# np.maximum, so a splat is at least 2 voxel pitches wide, with no upper cap. Any spill bound on those edges is
# untested here.
SPILL_LIMIT_M = 0.2


def check_memory_footprint_covers_voxel_pitch_under_ego() -> None:
    """Skeptic Minor (PR #323 @97b6201): memory stores one point per 0.1 m voxel but kept the source pixel's
    cm-scale footprint, so voxel-pitch gaps were painted as the "never seen" shadow (dotted shadow under the ego).
    A stored ground patch must render solid at the output size, and a never-stored strip must stay unfilled."""
    chase = C.chase_pose_preset("far", 960, 540)
    h, w = chase.height, chase.width
    xy = _ground_hit_xy(chase)

    def region(x0, x1, y0, y1):
        return (xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)

    rng = np.random.default_rng(7)
    for jitter in (False, True):
        stored, _ = _mem_ground(x0=-5.0, x1=5.0, y0=-4.0, y1=10.0, step=0.1, colour=(90, 140, 70))
        if jitter:  # a stored point sits anywhere inside its voxel
            stored[:, :2] += rng.uniform(-0.049, 0.049, stored[:, :2].shape)
        never, _ = _mem_ground(x0=6.0, x1=9.0, y0=-4.0, y1=10.0, step=0.05)  # 1 m away, never stored
        mem = F.WorldMemory()
        mem.add(stored, np.tile(np.array([90, 140, 70], np.uint8), (len(stored), 1)), np.full(len(stored), 0.01), 1.0)
        pos, rgb, foot, t_seen = mem.points(1.0)
        assert len(pos) > 1000 and float(np.max(foot)) <= 0.011, "the stored footprint is the cm-scale source footprint"
        obs = np.zeros((h, w), bool)
        layer = F.render_memory(pos, rgb, foot, np.full(len(pos), 2.0), chase, obs)
        img = np.zeros((h, w, 3), np.uint8)
        img, filled = F.fill_unobserved(img, obs, layer)
        _, shadow = F.shadow_fill(img, filled, chase, (90, 140, 70))
        under_ego = region(-4.0, 4.0, -3.0, 9.0)          # the ground under and around the ego, inside the patch
        assert under_ego.sum() > 1000
        holes = under_ego & ~filled
        assert not holes.any(), (f"memory gaps under the ego at voxel pitch: {int(holes.sum())} px "
                                 f"(jitter={jitter})")
        assert not (under_ego & shadow).any(), "no 'never seen' shadow inside stored memory"
        strip = region(6.4, 8.6, -3.0, 9.0)               # inside the never-stored strip, away from its edges
        assert strip.sum() > 200
        assert (strip & filled).sum() <= 0.001 * strip.sum(), "memory must not spill into a never-seen strip"
        # Upper bound (Skeptic Minor @56f7ff4): the memory footprint must not grow past 2 voxel pitches. On the lateral
        # sides of the stored patch, away from the near edge and the horizon, no memory pixel may lie more than
        # SPILL_LIMIT_M past the patch's lateral edge (edge points are stored along the whole side).
        lateral_edge = max(float(pos[:, 0].max()), -float(pos[:, 0].min()))
        beyond = np.abs(xy[..., 0]) - lateral_edge
        lateral = ((xy[..., 0] > 5.0) | (xy[..., 0] < -5.0)) & (xy[..., 1] >= -2.0) & (xy[..., 1] <= 6.0)
        spill = lateral & filled & (beyond > SPILL_LIMIT_M)
        assert not spill.any(), (f"memory spills {int(spill.sum())} px more than {SPILL_LIMIT_M} m past the stored "
                                 f"patch edge (jitter={jitter})")
    fp = F.memory_render_footprint(np.array([0.01]))
    assert fp.shape == (1,) and abs(float(fp[0]) - 2.0 * F.MEMORY_VOXEL_M) < 1e-9, (
        "a cm-scale stored footprint renders at exactly 2 voxel pitches", fp)


def check_shadow_fallback_is_plain_and_local() -> None:
    chase = C.chase_pose_preset("far", 160, 90)
    h, w = chase.height, chase.width
    img = np.zeros((h, w, 3), np.uint8)
    taken = np.zeros((h, w), bool)
    taken[:4, :] = True
    taken[:, :10] = True
    img[taken] = (9, 9, 9)
    out, mask = F.shadow_fill(img, taken, chase, (100, 100, 100))
    assert np.array_equal(out[taken], img[taken]) and not (mask & taken).any()
    assert mask.any() and (out[mask].max(axis=1) <= 56).all(), "a darkened road colour, never brighter than the road"
    assert (out[mask].min(axis=1) > 0).all()
    hz = int(F.horizon_v(chase))
    assert not mask[:hz, :].any(), "no ground shadow above the horizon"
    rest = ~taken & ~mask
    assert rest.any() and np.array_equal(out[rest], img[rest]), "beyond the shadow radius pixels stay unfilled"
    # soft: strongest near the ego, fading outward
    dirs = F.chase_ray_dirs(chase)
    t = (0.0 - chase.pos[2]) / np.where(dirs[..., 2] < -1e-6, dirs[..., 2], np.nan)
    r = np.hypot(chase.pos[0] + t * dirs[..., 0], chase.pos[1] + t * dirs[..., 1])
    assert float(out[mask & (r < 4)].mean()) > float(out[mask & (r > 0.8 * F.SHADOW_RADIUS_M)].mean())


def check_default_merge_keeps_every_valid_pixel() -> None:
    """Skeptic Major (PR #323): no default budget; H x W valid points per camera on every frame, even above 2M."""
    rig = {  # id: (pos, yaw, pitch, fov_v, W, H) at the real recorded sizes
        "narrow": ((0.03, 1.2, 1.28), 0.0, -4.0, 21.4, 640, 480), "main": ((0.0, 1.2, 1.26), 0.0, -6.0, 34.0, 640, 480),
        "wide": ((-0.03, 1.2, 1.24), 0.0, -8.0, 88.7, 640, 360), "pillarL": ((-0.88, 0.4, 1.18), -78.0, -6.0, 65.3, 640, 480),
        "pillarR": ((0.88, 0.4, 1.18), 78.0, -6.0, 65.3, 640, 480), "repeatL": ((-1.1, 0.0, 0.9), -150.0, -8.0, 55.4, 640, 480),
        "repeatR": ((1.1, 0.0, 0.9), 150.0, -8.0, 55.4, 640, 480), "rear": ((0.0, -2.25, 0.78), 180.0, -10.0, 80.0, 640, 360),
    }
    items, expect = [], 0
    for cid, (pos, yaw, pitch, fov, w, h) in rig.items():
        cam = C.camera_from_angles(cid, pos, yaw, pitch, fov, w, h, near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)
        fr = F.SourceFrame(cam=cam, rgb=np.full((h, w, 3), 90, np.uint8), depth_m=np.full((h, w), 60.0))
        p, _, _ = F.unproject_unbounded(fr)
        assert p.shape[0] == w * h, "every valid pixel unprojects"
        expect += int(F.outside_ego_body(p).sum())
        items.append((cid, fr, None))
    total_px = sum(w * h for *_, w, h in rig.values())
    assert total_px > 2_000_000 and expect > 2_000_000, "the frame is above the old 2M budget"
    cloud = F.merge_cameras(items)  # defaults: no budget
    assert cloud.pts.shape[0] == expect, (cloud.pts.shape[0], expect)
    for k in range(8):
        assert int((cloud.cam_index == k).sum()) > 0.97 * (list(rig.values())[k][4] * list(rig.values())[k][5]), k
    # a level-of-detail cut exists only as an explicit opt-in, and is uniform (never by distance)
    lod = F.merge_cameras(items, budget=1_000_000)
    assert 0 < lod.pts.shape[0] <= 1_000_000
    assert F.merge_cameras(items, budget=None).pts.shape[0] == expect



def check_memory_default_max_age_is_15s() -> None:
    """Mutant N06 (MEMORY_MAX_AGE_S 15 -> 100): the default memory max age is 15 s (spec AC12; Michael 2026-12-15:
    RV memory horizon 10 -> 15 s, rv_memory_15s_hidden_assign.md AC1)."""
    assert F.MEMORY_MAX_AGE_S == 15.0, F.MEMORY_MAX_AGE_S
    mem = F.WorldMemory()                                   # default-constructed: must use the 15 s default
    assert mem.max_age_s == 15.0, mem.max_age_s
    g, gc = _mem_ground()
    mem.add(g, gc, np.full(len(g), 0.1), 0.0)
    n = len(mem)
    assert n > 0
    assert len(mem.points(14.0)[0]) == n, "a 14 s old point is kept under the 15 s default"
    assert len(mem.points(16.0)[0]) == 0, "a 16 s old point is dropped under the 15 s default"


def check_shadow_radius_is_25m() -> None:
    """Mutant N12 (SHADOW_RADIUS_M 25 -> 250): the plain shadow fallback reaches at most 25 m from the ego (AC12);
    never-seen ground at 30 m gets no shadow, ground at 10 m does."""
    assert F.SHADOW_RADIUS_M == 25.0, F.SHADOW_RADIUS_M
    chase = C.chase_pose_preset("far", 960, 540)
    xy = _ground_hit_xy(chase)
    r = np.hypot(xy[..., 0], xy[..., 1])
    img = np.full((chase.height, chase.width, 3), 120, np.uint8)
    _, mask = F.shadow_fill(img, np.zeros((chase.height, chase.width), bool), chase, (100, 100, 100))
    at10 = np.isfinite(r) & (np.abs(r - 10.0) < 0.5)
    at30 = np.isfinite(r) & (np.abs(r - 30.0) < 0.5)
    assert at10.sum() > 100 and at30.sum() > 100
    assert mask[at10].all(), "ground 10 m from the ego gets the shadow"
    assert not mask[at30].any(), "ground 30 m from the ego gets no shadow (radius 25 m)"


def check_memory_splat_centred_on_observed_pixel_fills_adjacent_unobserved() -> None:
    """Mutant N16 (MEMORY_DILATE_PX 8 -> 0): a memory point whose centre pixel is observed must still be splatted
    when its splat (at least 0.2 m) covers an adjacent unobserved pixel."""
    W, H = 960, 540
    chase = C.chase_pose_preset("far", W, H)
    rot = np.asarray(chase.rotation_matrix(), np.float64)
    p = np.array([[0.0, -2.0, 0.0]])
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ rot.T
    u = int(np.floor(chase.cx + chase.fx * c[0, 0] / c[0, 2]))
    v = int(np.floor(chase.cy - chase.fy * c[0, 1] / c[0, 2]))
    obs = np.ones((H, W), bool)
    obs[v, u + 3] = False                                   # the only unobserved pixel, 3 px from the point centre
    assert obs[v, u]
    layer = F.render_memory(p, np.array([[10, 220, 30]], np.uint8), np.array([0.01]), np.array([1.0]), chase, obs)
    assert layer.point_count == 1, "the memory point is kept by the prefilter"
    img, filled = F.fill_unobserved(np.zeros((H, W, 3), np.uint8), obs, layer)
    assert filled[v, u + 3], "the adjacent unobserved pixel is filled from the memory splat"

def main() -> None:
    check_preset_pose_math()
    check_ego_lower_third()
    check_ribbon_on_road()
    check_no_nan()
    check_default_off_contract()
    check_no_distance_limit()
    check_deterministic()
    check_ego_cut_and_motion_comp()
    check_painter_nearest_wins()
    check_keep_mask_and_label_alignment()
    check_no_minimum_range()
    check_ego_cut_boundaries()
    check_ribbon_occlusion_boundaries()
    check_ribbon_ice_colours_and_composite()
    check_ribbon_green_glow_fade()
    check_all_eight_cams_in_render_path()
    check_stale_transform()
    check_sky_fill_never_overwrites_geometry()
    check_world_memory_excludes_vehicles_and_ages()
    check_memory_fills_only_unobserved()
    check_memory_footprint_covers_voxel_pitch_under_ego()
    check_shadow_fallback_is_plain_and_local()
    check_default_merge_keeps_every_valid_pixel()
    check_memory_default_max_age_is_15s()
    check_shadow_radius_is_25m()
    check_memory_splat_centred_on_observed_pixel_fills_adjacent_unobserved()
    test_ego_body_mask_drops_hood_keeps_road_and_external()
    test_world_memory_carve_dynamic_evicts_ghosts_keeps_road_and_walls()
    test_ego_body_mask_bounds_pixel_centres_and_closed_edges()
    test_carve_dynamic_candidates_range_corridor_and_frames()
    test_carve_dynamic_projection_pitched_offaxis_edges_and_depth()
    test_carve_dynamic_margins_exact_hit_and_infinite_depth()
    print("test_rv_far_view: OK")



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


def test_painter_nearest_wins() -> None:
    check_painter_nearest_wins()


def test_keep_mask_and_label_alignment() -> None:
    check_keep_mask_and_label_alignment()


def test_no_minimum_range() -> None:
    check_no_minimum_range()


def test_ego_cut_boundaries() -> None:
    check_ego_cut_boundaries()


def test_ribbon_occlusion_boundaries() -> None:
    check_ribbon_occlusion_boundaries()


def test_ribbon_ice_colours_and_composite() -> None:
    check_ribbon_ice_colours_and_composite()


def test_ribbon_green_glow_fade() -> None:
    check_ribbon_green_glow_fade()


def test_all_eight_cams_in_render_path() -> None:
    check_all_eight_cams_in_render_path()


def test_stale_transform() -> None:
    check_stale_transform()


def test_sky_fill_never_overwrites_geometry() -> None:
    check_sky_fill_never_overwrites_geometry()


def test_world_memory_excludes_vehicles_and_ages() -> None:
    check_world_memory_excludes_vehicles_and_ages()


def test_memory_fills_only_unobserved() -> None:
    check_memory_fills_only_unobserved()
    check_memory_footprint_covers_voxel_pitch_under_ego()


def test_shadow_fallback_is_plain_and_local() -> None:
    check_shadow_fallback_is_plain_and_local()


def test_default_merge_keeps_every_valid_pixel() -> None:
    check_default_merge_keeps_every_valid_pixel()


def test_ego_body_mask_drops_hood_keeps_road_and_external():
    cam = F.CameraPose(
        cam_id="wide", pos=(0.0, 1.2, 1.26), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
        fwd=(0.0, 1.0, 0.0), width=5, height=5, fx=10.0, fy=10.0, cx=2.5, cy=2.5,
        near_m=0.05, far_m=300.0,
    )
    # Center pixel (2,2) looks straight along +y at z=1.26:
    # d=1.0 -> y=2.2, z=1.26 (inside ego body!)
    # d=8.0 -> y=9.2, z=1.26 (external car, outside ego!)
    depth = np.full((5, 5), np.nan, np.float64)
    depth[2, 2] = 1.0
    depth[2, 3] = 8.0
    depth[4, 2] = 1.0  # bottom-centre pixel: z = 1.06 m, still inside the ego body
    m = F.ego_body_mask(cam, depth)
    assert bool(m[2, 2]) is True
    assert bool(m[2, 3]) is False
    # Road pixel at z=0.0 inside ego xy should NOT be masked (z_min=0.12)
    cam_low = F.CameraPose(
        cam_id="low", pos=(0.0, 0.0, 0.05), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
        fwd=(0.0, 1.0, 0.0), width=3, height=3, fx=10.0, fy=10.0, cx=1.5, cy=1.5,
        near_m=0.05, far_m=300.0,
    )
    d_road = np.full((3, 3), 1.0, np.float64)
    m_low = F.ego_body_mask(cam_low, d_road)
    assert not m_low[1:, :].any()  # road rows (z <= 0.05 m) kept
    assert bool(m_low[0, 1]) is True  # row 0 (z = 0.15 m >= 0.12 m) masked


def test_world_memory_carve_dynamic_evicts_ghosts_keeps_road_and_walls():
    mem = F.WorldMemory(voxel_m=0.1, max_age_s=15.0)
    pts = np.array([
        [0.0, 0.0, 0.0],    # static road under ego -> KEEP
        [0.0, 0.5, 0.8],    # moved car inside ego corridor -> EVICT
        [0.0, 10.0, 0.8],   # moved car ahead on ray (camera now sees road at 25m) -> EVICT
        [0.0, 25.0, 0.8],   # static wall at camera depth 25m -> KEEP
    ], np.float64)
    cols = np.full((4, 3), 120, np.uint8)
    foot = np.full(4, 0.1, np.float64)
    mem.add(pts, cols, foot, t_s=1.0)
    cam = F.CameraPose(
        cam_id="main", pos=(0.0, 0.0, 0.8), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
        fwd=(0.0, 1.0, 0.0), width=11, height=11, fx=50.0, fy=50.0, cx=5.5, cy=5.5,
        near_m=0.05, far_m=300.0,
    )
    depth = np.full((11, 11), 25.0, np.float64)
    dropped = mem.carve_dynamic(lambda p: p, [(cam, depth)])
    assert dropped == 2
    rem, _, _, _ = mem.points(1.5)
    assert rem.shape[0] == 2
    ys = sorted(rem[:, 1].tolist())
    assert abs(ys[0] - 0.0) < 1e-4 and abs(ys[1] - 25.0) < 1e-4


def _level_cam(pos=(0.0, 0.0, 1.0), w=9, h=9, f=4.0, **axes):
    ax = dict(right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fwd=(0.0, 1.0, 0.0))
    ax.update(axes)
    return F.CameraPose(cam_id="t", pos=pos, width=w, height=h, fx=f, fy=f, cx=w / 2.0, cy=h / 2.0,
                        near_m=0.05, far_m=300.0, **ax)


def test_ego_body_mask_bounds_pixel_centres_and_closed_edges():
    """Pins EGO_BODY_BOUNDS_M edges (closed), the +0.5 pixel-centre convention."""
    cam = _level_cam()  # ex = ax*d, ey = d, ez = 1 + ay*d; centre pixel (4, 4)
    d = np.full((9, 9), np.nan)
    d[4, 8] = 1.15   # ex = +1.15 exactly (x hi edge)
    d[4, 0] = 1.15   # ex = -1.15 exactly (x lo edge)
    d[4, 7] = 1.15 / 0.75 + 0.01  # ex > 1.15: outside
    m = F.ego_body_mask(cam, d)
    assert bool(m[4, 8]) and bool(m[4, 0]), "points exactly on the x edges are inside (closed bounds)"
    assert not bool(m[4, 7])
    # z_min edge: camera at z = 0.12, centre ray -> ez = 0.12 exactly
    cam_z = _level_cam(pos=(0.0, 0.0, 0.12))
    dz = np.full((9, 9), np.nan)
    dz[4, 4] = 1.0
    dz[5, 4] = 1.0  # ay = -0.25 -> ez = -0.13: below the road-keeping z_min
    mz = F.ego_body_mask(cam_z, dz)
    assert bool(mz[4, 4]), "ez exactly z_min = 0.12 is inside"
    assert not bool(mz[5, 4])
    # z_max = 2.00: ez = 1.8 is body (roof), ez = 2.05 is not
    dt = np.full((9, 9), np.nan)
    dt[0, 4] = 0.8   # ay = 1 -> ez = 1.8
    dt[0, 3] = 1.05  # ay = 1 -> ez = 2.05
    mt = F.ego_body_mask(cam, dt)
    assert bool(mt[0, 4]) and not bool(mt[0, 3])
    # y bounds +/-2.65: ey = d
    dy = np.full((9, 9), np.nan)
    dy[4, 4] = 2.5    # inside 2.65, outside the old 2.4 cut
    dy[3, 4] = 2.65   # exactly hi edge
    dy[2, 4] = 2.70   # beyond
    my = F.ego_body_mask(cam, dy)
    assert bool(my[4, 4]) and bool(my[3, 4]) and not bool(my[2, 4])
    cam_r = _level_cam(fwd=(0.0, -1.0, 0.0), right=(-1.0, 0.0, 0.0))
    dr = np.full((9, 9), np.nan)
    dr[4, 4] = 2.5
    dr[3, 4] = 2.7
    mr = F.ego_body_mask(cam_r, dr)
    assert bool(mr[4, 4]) and not bool(mr[3, 4]), "rear y edge -2.65"
    # pixel centres: top-centre pixel (0, 4), d = 0.9 -> ez = 1.9 (inside); without +0.5 ez = 2.0125 (outside)
    dp = np.full((9, 9), np.nan)
    dp[0, 4] = 0.9
    assert bool(F.ego_body_mask(cam, dp)[0, 4])


def _mem(pts):
    mem = F.WorldMemory(voxel_m=0.01, max_age_s=15.0)
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    mem.add(pts, np.full((len(pts), 3), 100, np.uint8), np.full(len(pts), 0.1), 1.0)
    return mem


def _left_cam():
    """Side camera at (-2.2, 0, 0.8) looking toward -x."""
    return F.CameraPose(cam_id="s", pos=(-2.2, 0.0, 0.8), right=(0.0, 1.0, 0.0), up=(0.0, 0.0, 1.0),
                        fwd=(-1.0, 0.0, 0.0), width=65, height=65, fx=32.0, fy=32.0, cx=32.5, cy=32.5,
                        near_m=0.05, far_m=300.0)


def _remaining_origin(mem):
    return [tuple(np.round(p, 3)) for p in mem._pos.astype(np.float64)]


def test_carve_dynamic_candidates_range_corridor_and_frames():
    cam = _level_cam(pos=(0.0, 0.0, 0.8), w=65, h=65, f=32.0)
    far = np.full((65, 65), 200.0)
    # C03: static low point (z = 0.05 < 0.15) in free space is not carvable
    mem = _mem([[0.0, 10.0, 0.05], [0.0, 10.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 25.0))]) == 1
    assert _remaining_origin(mem) == [(0.0, 10.0, 0.05)]
    # C04: horizontal range limit 55 m; off-axis point rh = 60.8 > 55 but camera depth zc = 10 < 55
    wide_r = _level_cam(pos=(0.0, 0.0, 0.8), w=241, h=241, f=2.0)
    mem = _mem([[60.0, 10.0, 0.8], [0.0, 50.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(wide_r, np.full((241, 241), 200.0))]) == 1
    assert _remaining_origin(mem) == [(60.0, 10.0, 0.8)]
    # C05: range is horizontal, not 3D: rh = 54.98 <= 55 < r3d = 55.09
    wide = _level_cam(pos=(0.0, 0.0, 0.8), w=241, h=241, f=2.0)
    p = [54.9, 3.0, 3.4]
    assert np.hypot(p[0], p[1]) <= 55.0 < np.linalg.norm(p)
    mem = _mem([p])
    assert mem.carve_dynamic(lambda p_: p_, [(wide, np.full((241, 241), 200.0))]) == 1
    # C19: corridor x is +/-1.6 (closed), y +/-3.5
    mem = _mem([[-2.5, 0.0, 0.8], [2.5, 0.0, 0.8], [-1.6, 0.0, 0.8], [1.6, 0.0, 0.8], [-1.61, 0.0, 0.8],
                [0.0, 0.0, 0.8]])
    assert mem.carve_dynamic(lambda p_: p_, []) == 1  # only the origin voxel; +/-1.6 is not float32-exact
    kept = sorted(_remaining_origin(mem))
    assert kept == sorted([(-2.5, 0.0, 0.8), (2.5, 0.0, 0.8), (-1.6, 0.0, 0.8), (1.6, 0.0, 0.8),
                           (-1.61, 0.0, 0.8)]), kept


def test_carve_dynamic_projection_pitched_offaxis_edges_and_depth():
    cam = _level_cam(pos=(0.0, 0.0, 0.8), w=65, h=65, f=32.0)
    # C06: pitched + yawed real-rig-like camera; rotation must be transposed (world -> camera)
    pc = C.camera_from_angles("p", (-0.88, 0.4, 1.18), -78.0, -6.0, 65.3, 65, 65, near_m=0.05, far_m=300.0)
    assert np.abs(pc.rotation_matrix() - pc.rotation_matrix().T).max() > 0.5
    mem = _mem([[-10.0, 0.4, 0.8], [-10.0, 3.0, 1.0], [-8.0, -2.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(pc, np.full((65, 65), 40.0))]) == 3
    # C07: a point 0.3 m in front of a side camera (zc <= 0.5) is too close to carve
    mem = _mem([[-2.5, 0.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(_left_cam(), np.full((65, 65), 25.0))]) == 0
    mem = _mem([[-3.0, 0.0, 0.8]])  # zc = 0.8 > 0.5: carved
    assert mem.carve_dynamic(lambda p: p, [(_left_cam(), np.full((65, 65), 25.0))]) == 1
    # C08: v grows downward; point above the axis (v = 25) sees the top-half depth 25 -> carved
    depth = np.full((65, 65), 5.0)
    depth[:32, :] = 25.0
    mem = _mem([[0.0, 10.0, 3.0]])
    assert mem.carve_dynamic(lambda p: p, [(cam, depth)]) == 1
    # C09: pixel centre. Point x = 0.1, y = 10 projects to u = 32 with -0.5 (depth 25), 33 without (depth 5)
    d9 = np.full((65, 65), 25.0)
    d9[:, 33] = 5.0
    mem = _mem([[0.1, 10.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(cam, d9)]) == 1
    # C10: u == width is outside the image: kept, no IndexError
    mem = _mem([[20.32, 20.0, 0.8]])
    assert mem.carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 200.0))]) == 0
    assert len(mem) == 1


def test_carve_dynamic_margins_exact_hit_and_infinite_depth():
    cam = _level_cam(pos=(0.0, 0.0, 0.8), w=65, h=65, f=32.0)
    # C11 / C13: near range uses the absolute margin 0.55 m (zc = 4, gap 0.3 -> kept; gap 0.6 -> carved)
    assert _mem([[0.0, 4.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 4.3))]) == 0
    # gap 0.45 m: above the relative margin 0.32 m but below the absolute 0.55 m -> kept
    assert _mem([[0.0, 4.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 4.45))]) == 0
    assert _mem([[0.0, 4.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 4.6))]) == 1
    # C12: far range uses the relative margin 0.08 * z (zc = 20, margin 1.6, gap 1.0 -> kept)
    assert _mem([[0.0, 20.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 21.0))]) == 0
    assert _mem([[0.0, 20.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 21.7))]) == 1
    # C14: hit test is strict: zc exactly d_obs - margin (10.8 - 0.8) is kept
    assert _mem([[0.0, 10.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 10.8))]) == 0
    assert _mem([[0.0, 10.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), 10.81))]) == 1
    # C16: +/-inf observed depth is not a surface -> never carves
    assert _mem([[0.0, 10.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), np.inf))]) == 0
    assert _mem([[0.0, 10.0, 0.8]]).carve_dynamic(lambda p: p, [(cam, np.full((65, 65), -np.inf))]) == 0


if __name__ == "__main__":
    main()
