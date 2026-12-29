#!/usr/bin/env python3
"""Opt-in Reality View seam, remembered near-ground, and sky-boundary checks."""
from __future__ import annotations

import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rv_far_preview as P  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
import test_rv_far_preview as TP  # noqa: E402


H, W = 300, 400


def seam_step(img, src, observed, wide_index=2):
    """Mean RGB step across adjacent observed pixels where wide-camera ownership changes."""
    vals = []
    for axis in (0, 1):
        a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        m = ((src[a] == wide_index) != (src[b] == wide_index)) & observed[a] & observed[b]
        d = np.abs(img[a].astype(np.float32) - img[b].astype(np.float32)).mean(axis=2)
        vals.append(d[m])
    v = np.concatenate(vals)
    assert v.size, "no wide-camera seam pixels"
    return float(v.mean())


def stair_energy(img, mask):
    """High-frequency second-difference energy on the selected near-ground pixels."""
    g = np.asarray(img, np.float32).mean(axis=2)
    dx = np.abs(g[1:-1, :-2] - 2 * g[1:-1, 1:-1] + g[1:-1, 2:])
    dy = np.abs(g[:-2, 1:-1] - 2 * g[1:-1, 1:-1] + g[2:, 1:-1])
    m = np.asarray(mask, bool)[1:-1, 1:-1]
    assert m.any(), "no near-ground pixels"
    return float((dx[m] + dy[m]).mean())


def sky_gradient(img, sky):
    vals = []
    for axis in (0, 1):
        a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        m = sky[a] != sky[b]
        d = np.abs(img[a].astype(np.float32) - img[b].astype(np.float32)).mean(axis=2)
        vals.append(d[m])
    v = np.concatenate(vals)
    assert v.size, "no sky boundary"
    return float(v.mean())


def road_rms(height, road):
    y, x = np.nonzero(road)
    z = np.asarray(height, np.float64)[road]
    ok = np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    assert z.size >= 3
    if z.size > 50000:
        k = np.linspace(0, z.size - 1, 50000).astype(int)
        x, y, z = x[k], y[k], z[k]
    a = np.stack([x / 1000.0, y / 1000.0, np.ones_like(z)], axis=1)
    coef = np.linalg.lstsq(a, z, rcond=None)[0]
    return float(100.0 * np.sqrt(np.mean((z - a @ coef) ** 2)))


def _scene(enabled=False, mode="legacy"):
    yy, xx = np.mgrid[0:H, 0:W]
    sky = yy < 80 + (xx // 8) * 2
    boundary = 215 + ((xx // 12) % 3) * 4
    blind = yy >= boundary
    src = np.where(xx < 200, 2, 3).astype(np.int8)
    obs = ~sky & ~blind
    img = np.zeros((H, W, 3), np.uint8)
    img[obs & (xx < 200)] = 130
    img[obs & (xx >= 200)] = 90
    # A road patch away from the seam, and a large real edge that must remain.
    mem_img = np.zeros((H, W, 3), np.uint8)
    blocks = ((xx // 6 + yy // 5) % 2) * 24 + 95
    mem_img[blind] = np.repeat(blocks[..., None], 3, axis=2)[blind]
    gaps = blind & (xx >= 100) & (xx < 103) & (yy >= 235) & (yy < 238)
    mem = blind & ~gaps
    height = np.where(obs, 0.01 * np.sin(xx / 20.0), 0.0).astype(np.float32)
    depth = np.where(obs, 12.0, 0.0).astype(np.float32)
    live = F.SplatRender(img, depth, obs, np.full((H, W), 2, np.int32), int(obs.sum()), height)
    memory = F.SplatRender(mem_img, np.where(mem, 10.0, 0.0).astype(np.float32), mem,
                           np.zeros((H, W), np.int32), int(mem.sum()), np.zeros((H, W), np.float32))
    cloud = F.MergedCloud(np.zeros((1, 3)), np.full((1, 3), 100, np.uint8), np.ones(1),
                          np.array([2]), np.array([2]), tuple(P.RIG))
    captured = []

    def retex(clip, i, chase, d, o, hgt, cache):
        vs, us = np.nonzero(o)
        return vs, us, img[vs, us].astype(np.float32), src[vs, us].copy()

    def skyfill(image, taken, chase, model):
        out = image.copy()
        s = sky & ~taken
        out[s] = (190, 215, 240)
        return out, s

    with tempfile.TemporaryDirectory(prefix="rv_seam_") as td, ExitStack() as st:
        clip = P.Clip(TP.build_clip(Path(td)))
        kwargs = {"smooth_seams": True} if enabled else {}
        enh = P.make_enhance(clip, **kwargs)
        clock = clip.sim_t if enabled and hasattr(clip, "sim_t") else clip.t
        enh.memory.add(np.array([[0.0, 10.0, 0.0]]), np.full((1, 3), 100, np.uint8),
                       np.ones(1), float(clock[2]))
        patches = [
            (P, "gather", lambda *a, **k: (cloud, {})),
            (F, "render_splats", lambda *a, **k: live),
            (P, "retexture", retex),
            (F, "render_memory", lambda *a, **k: memory),
            (P.EWA, "render_memory_clean", lambda *a, **k: memory),
            (F, "sky_fill", skyfill),
            (P.F, "composite_ribbon", lambda *a, **k: None),
            (P, "hud", lambda image, *a, **k: captured.append(image.copy())),
            (P, "update_memory", lambda *a, **k: None),
        ]
        for obj, name, fn in patches:
            st.enter_context(mock.patch.object(obj, name, fn))
        if mode == "ewa":
            for obj, name, fn in [
                (P, "gather_ewa", lambda *a, **k: (cloud, {})),
                (P.EWA, "regularize_ground_plane", lambda c: (c, None)),
                (P.EWA, "render_ewa_surfels", lambda *a, **k: live),
                (P.EWA, "project_porous_mask", lambda *a, **k: None),
                (P.EWA, "bg_occlusion_fill", lambda image, taken, o, d: (image, np.zeros_like(o))),
            ]:
                st.enter_context(mock.patch.object(obj, name, fn))
        P.render_tick(clip, 3, P.make_chase(W, H), None, "all", {2}, "green", 1.0, enh, surfel_mode=mode)
        layers = enh.last
    return captured[0], layers, dict(src=src, obs=obs, blind=blind, sky=sky, gaps=gaps, height=height)


_PAIR = {}


def pair(mode="legacy"):
    if mode not in _PAIR:
        _PAIR[mode] = (_scene(False, mode), _scene(True, mode))
    return _PAIR[mode]


def test_wide_seam_step_decreases():
    for mode in ("legacy", "ewa"):
        (b, _, s), (a, _, _) = pair(mode)
        roi = np.zeros((H, W), bool)
        roi[155:205, 180:220] = True
        m = s["obs"] & roi
        before, after = seam_step(b, s["src"], m), seam_step(a, s["src"], m)
        assert after < 0.5 * before, (mode, before, after)


def test_near_car_memory_stairs_decrease():
    (b, lb, s), (a, la, _) = pair()
    roi = np.zeros((H, W), bool)
    roi[230:245, 20:380] = True
    before, after = stair_energy(b, roi), stair_energy(a, roi)
    assert after < 0.75 * before, (before, after)
    gap = s["gaps"]
    assert not lb["memory"][gap].any()
    assert la["memory"][gap].all(), "small blind-zone holes should be filled from remembered ground"
    assert a[gap].min() > 70


def test_memory_boundary_stairs_decrease():
    (b, _, s), (a, _, _) = pair()
    # The two sides differ in tone; measure the jagged transition itself.
    vals = []
    for im in (b, a):
        dy = np.abs(np.diff(im.astype(np.float32), axis=0)).mean(axis=2)
        cross = s["blind"][1:] & s["obs"][:-1]
        vals.append(float(dy[cross].mean()))
    assert vals[1] < vals[0] * 0.8, vals


def test_sky_boundary_gradient_decreases():
    (b, lb, _), (a, la, _) = pair()
    sky = lb["sky"].copy()
    assert np.array_equal(lb["sky"], la["sky"])
    # Compare only the visible band outside the HUD.
    before = sky_gradient(b[50:H - 55], sky[50:H - 55])
    after = sky_gradient(a[50:H - 55], sky[50:H - 55])
    assert after < 0.85 * before, (before, after)
    dist = cv2.distanceTransform(sky.astype(np.uint8), cv2.DIST_L2, 3)
    interior = dist[50:H - 55] > 3
    assert np.array_equal(a[50:H - 55][interior], b[50:H - 55][interior])


def test_no_new_black_pixels_and_small_memory_gaps():
    for mode in ("legacy", "ewa"):
        (b, _, _), (a, _, _) = pair(mode)
        new_black = np.all(a == 0, axis=2) & ~np.all(b == 0, axis=2)
        assert not new_black.any(), (mode, int(new_black.sum()))
    img = np.full((100, 100, 3), 160, np.uint8)
    mem = np.zeros((100, 100), bool)
    mem[55:90, 30:60] = True
    filled = np.zeros((100, 100), bool)
    filled[mem] = True
    img[~filled] = 0
    out = P.smooth_memory_ground(img, mem, filled)
    assert out[mem].min() > 100
    assert np.array_equal(out[~mem], img[~mem])


def test_road_rms_not_worse():
    (b, lb, s), (a, la, _) = pair()
    road = s["obs"].copy()
    road[:150] = False
    before = road_rms(s["height"], road & lb["observed"])
    after = road_rms(s["height"], road & la["observed"])
    assert np.array_equal(lb["observed"], la["observed"])
    assert after <= before + 1e-6, (before, after)
    # Far from camera and memory boundaries, live road colour is untouched.
    assert np.array_equal(a[175:200, 20:150], b[175:200, 20:150])


def test_large_visual_edges_are_preserved():
    img = np.full((200, 200, 3), 30, np.uint8)
    img[:, 100:] = 220
    obs = np.ones((200, 200), bool)
    src = np.where(np.arange(200)[None, :] < 100, 2, 3).repeat(200, axis=0)
    out = P.level_wide_seam(img, src, obs, wide_index=2)
    assert np.array_equal(out, img)


def test_near_ground_stairs_and_protected_pixels():
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w]
    edge = 60 + (xx // 8) * 4
    img = np.where((yy < edge)[..., None], 70, 170).astype(np.uint8).repeat(3, axis=2)
    obs = np.ones((h, w), bool)
    height = np.zeros((h, w), np.float32)
    height[150:170, 20:40] = 2.0
    boundary = obs.copy()
    stairs_memory = yy < edge
    out = P.smooth_near_ground_stairs(img, obs & ~stairs_memory, height, memory=stairs_memory)
    roi = np.zeros((h, w), bool)
    roi[145:185, 50:250] = True
    assert stair_energy(out, roi) < 0.7 * stair_energy(img, roi)
    assert np.array_equal(out[:80], img[:80])
    assert np.array_equal(out[150:170, 20:40], img[150:170, 20:40])


def test_fifteen_second_memory_is_opt_in():
    with tempfile.TemporaryDirectory(prefix="rv_seam_mem_") as td:
        clip = P.Clip(TP.build_clip(Path(td)))
        default = P.make_enhance(clip)
        assert not default.smooth_seams
        assert default.memory.max_age_s == 10.0
        enh = P.make_enhance(clip, smooth_seams=True)
        assert enh.smooth_seams and enh.memory.max_age_s == 15.0
        for k, age in enumerate((14.0, 15.0, 15.1)):
            enh.memory.add(np.array([[float(k), 0.0, 0.0]]), np.full((1, 3), 100, np.uint8),
                           np.ones(1), 20.0 - age)
        pts = enh.memory.points(20.0)[0]
        assert sorted(pts[:, 0].tolist()) == [0.0, 1.0]
        assert not P.parse_args(["--clip", "c", "--out", "o", "--start", "0"]).smooth_seams
        assert P.parse_args(["--clip", "c", "--out", "o", "--start", "0", "--smooth-seams"]).smooth_seams

        cloud = F.MergedCloud(np.zeros((1, 3)), np.full((1, 3), 100, np.uint8), np.ones(1),
                              np.array([2]), np.array([2]), tuple(P.RIG))
        clip.sim_t = np.arange(len(clip.rows), dtype=np.float64) * 2.0
        P.update_memory(default, clip, 3, cloud)
        P.update_memory(enh, clip, 3, cloud)
        assert float(clip.t[3]) in default.memory.points()[3]
        assert 6.0 in enh.memory.points()[3]


def test_warmup_covers_fifteen_seconds():
    with tempfile.TemporaryDirectory(prefix="rv_seam_warm_") as td:
        clip = P.Clip(TP.build_clip(Path(td)))
        clip.sim_t = np.arange(len(clip.rows), dtype=np.float64) * 2.0
        enh = P.make_enhance(clip, smooth_seams=True)
        assert P.seam_memory_warmup_ticks(clip, enh, 11) == 7
        assert P.seam_memory_warmup_ticks(clip, enh, 3) == 3


def test_extended_warmup_stores_older_ground_only():
    with tempfile.TemporaryDirectory(prefix="rv_seam_ground_") as td:
        clip = P.Clip(TP.build_clip(Path(td)))
        pts = np.array([[0.0, 10.0, 0.0], [3.0, 10.0, 3.0], [6.0, 10.0, 0.0], [6.0, 10.0, 1.0]])
        # clip rows cover ticks 0..11; extend the fixture to cover more than the recent warmup.
        model_row = clip.rows[-1]
        for k in range(len(clip.rows), 16):
            clip.rows.append(dict(model_row, i=k))
        clip.pos = np.concatenate([clip.pos, np.repeat(clip.pos[-1:], 4, axis=0)])
        clip.rot = np.concatenate([clip.rot, np.repeat(clip.rot[-1:], 4, axis=0)])
        clip.t = np.concatenate([clip.t, clip.t[-1] + 0.5 * np.arange(1, 5)])
        clip.sim_t = clip.t.copy()
        cloud = F.MergedCloud(pts, np.full((4, 3), 100, np.uint8), np.ones(4),
                              np.array([2, 12, 2, 5]), np.full(4, 2), tuple(P.RIG))
        enh = P.make_enhance(clip, smooth_seams=True)
        enh.vehicle_ids = frozenset({5})
        calls = []
        real = P.update_memory

        def spy(e, c, k, cl, **kw):
            calls.append((k, kw.get("ground_only", False)))
            real(e, c, k, cl, **kw)

        with mock.patch.object(P, "gather", lambda *a, **k: (cloud, {})), \
                mock.patch.object(P, "update_memory", spy):
            P.update_memory(enh, clip, 0, cloud)
            assert len(enh.memory) == 2  # ground and elevated point; vehicle and its margin excluded
            enh.memory = F.WorldMemory(max_age_s=15.0)
            calls.clear()
            P.warm_memory(clip, enh, 0, 13, "all", {2}, extended=True)
        assert calls == [(k, k == 0) for k in range(13)]
        enh.memory = F.WorldMemory(max_age_s=15.0)
        P.update_memory(enh, clip, 0, cloud, ground_only=True)
        stored = clip.to_origin(enh.memory.points()[0], 0)
        assert len(stored) == 1 and abs(stored[0, 2]) < 1e-5

        # At render time, memory between 10 and 15 s is used only for ground.
        clip.sim_t[15] = clip.sim_t[0] + 12.0
        P.update_memory(enh, clip, 0, cloud)
        rendered = P.memory_render_points(enh, clip, 15)
        assert len(rendered[0]) == 1 and rendered[0][0, 2] < 0.6
        assert abs(rendered[3][0] - 12.0) < 1e-5


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
