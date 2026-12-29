#!/usr/bin/env python3
"""Opt-in Reality View seam, remembered near-ground, and sky-boundary checks."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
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




def _seam_image(h=200, w=240, split=120, left=80, right=140):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :split] = left
    img[:, split:] = right
    obs = np.ones((h, w), bool)
    src = np.full((h, w), 4, np.int8)
    src[:, :split] = 2
    return img, obs, src


def test_level_strength_radius_row_gate_and_cross_blur():
    img, obs, src = _seam_image()
    out = P.level_wide_seam(img, src, obs, wide_index=2)
    # Halfway tone levelling: each side moves halfway toward the other, not all the way.
    # Near the boundary, falloff is close to 1, so a 60-level step becomes about 30 before the cross blur.
    step_before = abs(int(img[160, 116, 0]) - int(img[160, 124, 0]))
    step_after = abs(int(out[160, 116, 0]) - int(out[160, 124, 0]))
    assert step_after < step_before * 0.75, (step_before, step_after)
    assert step_after > step_before * 0.15, (step_before, step_after)
    # Radius 18 reaches about 10 px from the seam; radius 6 would not.
    assert not np.array_equal(out[160, 108], img[160, 108]), (out[160, 108], img[160, 108])
    # Halfway strength moves this pixel to about 91; full strength moves it to about 102.
    assert int(out[160, 108, 0]) <= 96, int(out[160, 108, 0])
    # Upper rows are outside the near-field gate.
    assert np.array_equal(out[:80], img[:80])
    # Cross-seam blur changes the boundary pixel relative to tone levelling alone.
    # A pure tone shift keeps the two sides' textures; the cross blur mixes them.
    assert int(out[160, 119, 0]) != int(img[160, 119, 0])
    assert abs(int(out[160, 119, 0]) - int(out[160, 120, 0])) < abs(int(img[160, 119, 0]) - int(img[160, 120, 0]))
    # Cross-seam blur is visible where the row gate is still rising (row 108), not on the flat lower rows.
    assert int(out[108, 119, 0]) >= 98, int(out[108, 119, 0])


def test_level_uses_wide_camera_index_not_another_camera():
    img, obs, src = _seam_image()
    right = P.level_wide_seam(img, src, obs, wide_index=2)
    wrong = P.level_wide_seam(img, src, obs, wide_index=3)
    assert not np.array_equal(right, img)
    assert np.array_equal(wrong, img)


def test_gap_fill_support_and_upper_half():
    h, w = 200, 160
    img = np.zeros((h, w, 3), np.uint8)
    mem = np.zeros((h, w), bool)
    mem[120:180, 40:100] = True
    # Strongly supported small gap: a hole inside remembered ground.
    gap = np.zeros((h, w), bool)
    gap[148:151, 68:71] = True
    mem[gap] = False
    img[mem] = 150
    taken = mem.copy()
    out, filled = P.fill_near_memory_gaps(img, taken, mem)
    assert filled[gap].all(), int(filled[gap].sum())
    assert out[gap].min() > 100

    # Sparse remembered dots: closing connects them, but support stays below 0.35.
    sparse = np.zeros((h, w), bool)
    for y in range(130, 180, 6):
        for x in range(30, 130, 6):
            sparse[y, x] = True
    sparse_img = np.zeros((h, w, 3), np.uint8)
    sparse_img[sparse] = 150
    _, sparse_filled = P.fill_near_memory_gaps(sparse_img, sparse, sparse)
    assert not sparse_filled.any(), int(sparse_filled.sum())

    # Upper-half gaps are not filled.
    img2 = np.zeros((h, w, 3), np.uint8)
    mem2 = np.zeros((h, w), bool)
    mem2[20:70, 40:100] = True
    gap2 = np.zeros((h, w), bool)
    gap2[40:43, 68:71] = True
    mem2[gap2] = False
    img2[mem2] = 150
    out2, filled2 = P.fill_near_memory_gaps(img2, mem2, mem2)
    assert not filled2[gap2].any()
    assert np.array_equal(out2[gap2], img2[gap2])


def test_memory_smoothing_mix_weights():
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 120, np.uint8)
    img[(yy + xx) % 2 == 0] = 180
    mem = np.zeros((h, w), bool)
    mem[100:140, 40:120] = True
    out = P.smooth_memory_ground(img, mem, np.ones((h, w), bool))
    med = cv2.medianBlur(img, 5)
    avg, _ = P._masked_blur(med, np.ones((h, w), bool), 1.6)
    expect = P._rgb8(0.35 * med.astype(np.float32) + 0.65 * avg)
    swapped = P._rgb8(0.65 * med.astype(np.float32) + 0.35 * avg)
    assert np.array_equal(out[mem], expect[mem])
    assert not np.array_equal(expect[mem], swapped[mem])


def test_stairs_protect_yellow_and_elevated():
    h, w = 200, 240
    img = np.full((h, w, 3), 90, np.uint8)
    obs = np.zeros((h, w), bool)
    mem = np.zeros((h, w), bool)
    obs[120:180, 20:110] = True
    mem[120:180, 110:200] = True
    img[obs] = 70
    img[mem] = 160
    height = np.zeros((h, w), np.float32)
    yellow = np.zeros((h, w), bool)
    yellow[140:150, 104:116] = True
    img[yellow] = (200, 180, 40)
    elevated = np.zeros((h, w), bool)
    elevated[150:170, 100:110] = True
    height[elevated] = 2.0
    out = P.smooth_near_ground_stairs(img, obs, height, memory=mem)
    assert np.array_equal(out[yellow], img[yellow])
    assert np.array_equal(out[elevated], img[elevated])
    band = np.zeros((h, w), bool)
    band[130:175, 100:120] = True
    band &= ~yellow
    assert not np.array_equal(out[band], img[band])


def test_sky_feather_hud_bands_width_and_valid():
    h, w = 220, 260
    yy, _xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    sky = np.zeros((h, w), bool)
    sky[:70] = True
    img[sky] = (190, 215, 240)
    img[~sky] = (40, 70, 40)
    out = P.feather_sky_boundary(img, sky)
    assert np.array_equal(out[:45], img[:45])
    assert np.array_equal(out[h - 50:], img[h - 50:])
    # Boundary itself changes.
    assert not np.array_equal(out[68:72, 20:240], img[68:72, 20:240])

    # HUD bands: a sky boundary inside the top 45 rows or the bottom 50 rows is left alone.
    for boundary, band in ((20, slice(0, 45)), (190, slice(h - 50, h))):
        band_img = np.zeros((h, w, 3), np.uint8)
        band_sky = np.zeros((h, w), bool)
        band_sky[:boundary] = True
        band_img[band_sky] = (190, 215, 240)
        band_img[~band_sky] = (40, 70, 40)
        band_out = P.feather_sky_boundary(band_img, band_sky)
        assert np.array_equal(band_out[band], band_img[band]), boundary
        assert np.array_equal(band_out, band_img), boundary

    # Textured boundary: the feather stays within about 2 px. A wider band changes row 71.
    tex = img.copy()
    tex[yy % 2 == 0] = np.clip(tex[yy % 2 == 0].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    tex_out = P.feather_sky_boundary(tex, sky)
    assert not np.array_equal(tex_out[68:71], tex[68:71])
    assert np.array_equal(tex_out[71], tex[71])
    assert np.array_equal(tex_out[64:67], tex[64:67])

    # Unfilled black geometry must not donate when valid excludes it.
    img2 = img.copy()
    valid = np.ones((h, w), bool)
    img2[70:74, 30:80] = 0
    valid[70:74, 30:80] = False
    kept = P.feather_sky_boundary(img2, sky, valid=valid)
    ignored = P.feather_sky_boundary(img2, sky, valid=None)
    assert not np.array_equal(kept[68:72, 30:80], ignored[68:72, 30:80])


def _long_clip(root: Path, rows: int = 40) -> Path:
    clip = TP.build_clip(root)
    state = [json.loads(line) for line in (clip / "state.jsonl").read_text().splitlines()]
    base = state[-1]
    extra = []
    for i in range(len(state), rows):
        row = json.loads(json.dumps(base))
        row["i"] = i
        row["t"] = 100.0 + 0.5 * i
        row["ego"]["pos"] = [0.0, float(i), 0.0]
        cams = {}
        for key, ent in base["cams"].items():
            src = clip / (ent["file"] if isinstance(ent, dict) else ent)
            rel = f"raw/{key}/000/{i:06d}.png"
            dst = clip / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            cams[key] = {"file": rel}
        row["cams"] = cams
        extra.append(row)
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in state + extra) + "\n")
    return clip


def test_cli_smooth_seams_wiring_and_warmup():
    with tempfile.TemporaryDirectory(prefix="rv_seam_cli_") as td:
        clip = _long_clip(Path(td), 40)
        calls = []
        real_warm = P.warm_memory
        real_make = P.make_enhance
        made = []

        def spy_warm(clip_, enh_, first, count, *a, **k):
            calls.append({"first": first, "count": count, "extended": k.get("extended", False),
                           "smooth": bool(enh_.smooth_seams)})
            return real_warm(clip_, enh_, first, count, *a, **k)

        def spy_make(*a, **k):
            enh = real_make(*a, **k)
            made.append(bool(enh.smooth_seams))
            return enh

        common = ["--clip", str(clip), "--start", "30", "--frames", "1", "--stills", "0",
                  "--width", "160", "--height", "90", "--target-fps", "1", "--fps", "1"]
        with mock.patch.object(P, "warm_memory", spy_warm), mock.patch.object(P, "make_enhance", spy_make):
            P.main(common + ["--out", str(Path(td) / "off")])
            off_calls = list(calls)
            calls.clear()
            P.main(common + ["--out", str(Path(td) / "on"), "--smooth-seams"])
            on_calls = list(calls)
            calls.clear()
            P.main(common + ["--out", str(Path(td) / "explicit"), "--smooth-seams", "--memory-warmup", "12"])
            explicit_calls = list(calls)
        assert made[0] is False and made[1] is True and made[2] is True, made
        assert off_calls and off_calls[0]["count"] == 12 and off_calls[0]["extended"] is False, off_calls
        assert on_calls and on_calls[0]["extended"] is True, on_calls
        assert on_calls[0]["count"] > 12, on_calls
        assert explicit_calls and explicit_calls[0]["count"] == 12, explicit_calls
        assert explicit_calls[0]["extended"] is True, explicit_calls


def test_render_call_sites_wide_index_ground_and_stairs():
    seen = {}
    real_level = P.level_wide_seam
    real_stairs = P.smooth_near_ground_stairs

    def spy_level(img, src, observed, **kw):
        seen["wide_index"] = kw.get("wide_index")
        seen["level_mask"] = np.asarray(observed).copy()
        return real_level(img, src, observed, **kw)

    def spy_stairs(img, obs, height, **kw):
        seen["stairs"] = True
        seen["stairs_memory"] = np.asarray(kw.get("memory")).copy()
        return real_stairs(img, obs, height, **kw)

    with mock.patch.object(P, "level_wide_seam", spy_level), \
            mock.patch.object(P, "smooth_near_ground_stairs", spy_stairs):
        _scene(True, "legacy")
    assert seen.get("wide_index") == P.RIG.index("wide")
    assert seen.get("stairs") is True
    mask = seen.get("level_mask")
    assert mask is not None
    # The synthetic scene height is near zero, so the ground mask equals the observed mask there.
    assert mask.any()


def test_recent_elevated_memory_is_kept():
    with tempfile.TemporaryDirectory(prefix="rv_seam_age_") as td:
        clip = P.Clip(TP.build_clip(Path(td)))
        clip.sim_t = clip.t.copy()
        enh = P.make_enhance(clip, smooth_seams=True)
        pts = np.array([[0.0, 8.0, 0.0], [2.0, 8.0, 2.5]])
        cloud = F.MergedCloud(pts, np.full((2, 3), 120, np.uint8), np.ones(2),
                              np.array([2, 12]), np.array([2, 2]), tuple(P.RIG))
        P.update_memory(enh, clip, 2, cloud)
        rendered = P.memory_render_points(enh, clip, 4)
        z = rendered[0][:, 2]
        assert len(z) == 2, z
        assert (z > 1.0).any() and (z < 0.6).any()


def _raise_height(render, box, value=2.0):
    if render.height_m is None:
        return
    y0, y1, x0, x1 = box
    render.height_m[y0:y1, x0:x1] = value


def test_level_call_site_uses_ground_only():
    seen = {}
    real_level = P.level_wide_seam
    real_ctor = F.SplatRender

    def ctor(*a, **k):
        obj = real_ctor(*a, **k)
        _raise_height(obj, (160, 200, 150, 190))
        return obj

    def spy_level(img, src, observed, **kw):
        seen["mask"] = np.asarray(observed).copy()
        return real_level(img, src, observed, **kw)

    with mock.patch.object(F, "SplatRender", ctor), mock.patch.object(P, "level_wide_seam", spy_level):
        _scene(True, "legacy")
    mask = seen["mask"]
    assert not mask[170:190, 160:180].any(), int(mask[170:190, 160:180].sum())
    assert mask[170:190, 40:80].any()


def test_memory_ground_height_filter_at_call_site():
    seen = []
    real = P.smooth_memory_ground
    real_ctor = F.SplatRender
    made = {"n": 0}

    def ctor(*a, **k):
        obj = real_ctor(*a, **k)
        made["n"] += 1
        # Second splat render in the synthetic scene is the memory layer.
        if made["n"] == 2:
            _raise_height(obj, (230, 260, 40, 90))
        return obj

    def spy(img, memory, filled=None):
        seen.append(np.asarray(memory).copy())
        return real(img, memory, filled)

    with mock.patch.object(F, "SplatRender", ctor), mock.patch.object(P, "smooth_memory_ground", spy):
        _, layers, info = _scene(True, "legacy")
    assert seen, "memory smoothing was not called"
    mem = seen[0]
    elevated = np.zeros_like(mem)
    elevated[236:254, 48:82] = True
    elevated &= np.asarray(layers["memory"], bool)
    assert elevated.any(), "elevated memory patch did not land on remembered pixels"
    assert not mem[elevated].any(), int(mem[elevated].sum())
    assert mem[np.asarray(layers["memory"], bool) & ~elevated].any()



def _cli_layers(clip: Path, start: int, out: Path, extra: list[str]):
    rec = {}
    real = P.render_tick

    def wrapped(*a, **k):
        result = real(*a, **k)
        enh = k.get("enh", a[8] if len(a) > 8 else None)
        if enh is not None and getattr(enh, "last", None):
            for key, value in enh.last.items():
                if isinstance(value, np.ndarray):
                    rec[key] = value.copy()
        return result

    args = ["--clip", str(clip), "--out", str(out), "--start", str(start), "--frames", "1",
            "--stills", "0", "--surfel-mode", "ewa", *extra]
    with mock.patch.object(P, "render_tick", wrapped):
        P.main(args)
    assert "sky" in rec, "CLI render did not record layer masks"
    return rec


def test_sky_mask_identical_with_smooth_seams_on_real_clips():
    """With --smooth-seams, memory and bg_fill must not take pixels the default sky fill owns."""
    if os.environ.get("RV_SKIP_REAL_CLIPS") == "1":
        print("SKIP real-clip sky mask test")
        return
    clips = [
        ("clip015", Path("/workspace/rv-preview-run/clips/clip015"), 100),
        ("clip_000", Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"), 120),
    ]
    missing = [name for name, path, _ in clips if not (path / "state.jsonl").is_file()]
    if missing:
        print("SKIP real-clip sky mask test; missing", ",".join(missing))
        return
    with tempfile.TemporaryDirectory(prefix="rv_seam_sky_") as td:
        for name, path, start in clips:
            off = _cli_layers(path, start, Path(td) / f"{name}_off", [])
            on = _cli_layers(path, start, Path(td) / f"{name}_on", ["--smooth-seams"])
            assert np.array_equal(off["sky"], on["sky"]), (
                name,
                int(off["sky"].sum()),
                int(on["sky"].sum()),
                int((off["sky"] & ~on["sky"]).sum()),
            )
            lost = off["sky"] & ~on["sky"]
            assert not (lost & on["memory"]).any(), name
            assert not (lost & on["bg_fill"]).any(), name



def test_cli_extended_memory_preserves_default_sky():
    """Old remembered ground must not take pixels that the default render fills with sky."""
    import contextlib
    import io
    import json

    w, h, start = 160, 120, 20
    chase = P.make_chase(w, h)
    dirs = F.chase_ray_dirs(chase)
    pos = np.asarray(chase.pos, np.float64)

    def ground_patch(v, u):
        pts = []
        for row in range(v, v + 5):
            for col in range(u, u + 5):
                d = dirs[row, col]
                assert d[2] < 0
                pts.append(pos + d * ((0.0 - pos[2]) / d[2]))
        return np.asarray(pts, np.float64)

    # The left and right columns are open from the top; the middle column has a live object above.
    old_open = ground_patch(85, 25)
    old_shaded = ground_patch(85, 78)
    recent_shaded = ground_patch(100, 130)
    live_pts = []
    for col in list(range(70, 91)) + list(range(122, 143)):
        d = dirs[20, col]
        live_pts.append(pos + d * 80.0)
    live_pts = np.asarray(live_pts, np.float64)

    results = {}
    with tempfile.TemporaryDirectory(prefix="rv_seam_sky_fixture_") as td:
        clip_dir = TP.build_clip(Path(td))
        template = json.loads((clip_dir / "state.jsonl").read_text().splitlines()[-1])
        rows = []
        for i in range(start + 1):
            row = json.loads(json.dumps(template))
            row["i"] = i
            row["t"] = 100.0 + 0.4 * i
            row["ego"]["pos"] = [0.0, 0.0, 0.0]
            row["ego"]["sim_t"] = 10.0 + 0.4 * i
            rows.append(row)
        (clip_dir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        def gather(clip, i, *a, **k):
            if i == start:
                pts = live_pts
            elif i == start - 13:
                # Older than the default 12-tick warmup, but younger than 10 seconds.
                pts = np.concatenate([old_open, old_shaded])
            elif i == start - 1:
                pts = recent_shaded
            else:
                pts = np.zeros((0, 3), np.float64)
            n = len(pts)
            cloud = F.MergedCloud(pts, np.full((n, 3), (170, 130, 80), np.uint8), np.full(n, 0.2),
                                  np.full(n, 2, np.int32), np.full(n, 2, np.int32), tuple(P.RIG))
            return cloud, {}

        for mode, extra in (("off", []), ("on", ["--smooth-seams"])):
            rec = {}
            real = P.render_tick

            def wrapped(*a, **k):
                out = real(*a, **k)
                enh = k.get("enh", a[8] if len(a) > 8 else None)
                rec.update({name: value.copy() for name, value in enh.last.items()})
                return out

            args = ["--clip", str(clip_dir), "--out", str(Path(td) / mode), "--start", str(start),
                    "--frames", "1", "--stills", "0", "--width", str(w), "--height", str(h),
                    "--no-retex", "--no-shadow", "--surfel-mode", "legacy", *extra]
            with mock.patch.object(P, "gather", gather), mock.patch.object(P, "render_tick", wrapped), \
                    contextlib.redirect_stdout(io.StringIO()):
                P.main(args)
            results[mode] = rec

    off, on = results["off"], results["on"]
    lost = off["sky"] & ~on["sky"]
    print(f"sky fixture: off={int(off['sky'].sum())} on={int(on['sky'].sum())} "
          f"lost={int(lost.sum())} to_memory={int((lost & on['memory']).sum())} "
          f"to_bg_fill={int((lost & on['bg_fill']).sum())}")
    assert off["sky"][85:90, 25:30].any(), "fixture must contain default sky below the horizon"
    assert np.array_equal(off["sky"], on["sky"]), (
        f"sky leak: --smooth-seams replaced {int(lost.sum())} default sky pixels "
        f"({int((lost & on['memory']).sum())} memory, {int((lost & on['bg_fill']).sum())} bg_fill); "
        f"sky pixels {int(off['sky'].sum())} -> {int(on['sky'].sum())}"
    )
    assert off["memory"][98:107, 127:138].any(), "recent memory must remain"
    assert on["memory"][98:107, 127:138].any(), "recent memory must remain with --smooth-seams"
    # The old ground below an observed object is not sky, so the extended memory should still fill it.
    assert not off["memory"][84:91, 77:84].any()
    assert on["memory"][84:91, 77:84].any(), "extended memory should still fill non-sky ground"


_MEMORY_SKY_EGO = {}


@contextmanager
def _memory_sky_fixture():
    """Small deterministic clip; each tick supplies either remembered or live points."""
    w, h = 160, 120
    chase = P.make_chase(w, h)
    dirs = F.chase_ray_dirs(chase)
    pos = np.asarray(chase.pos, np.float64)
    horizon = int(np.argmin(np.abs(dirs[:, 80, 2])))
    below = max(horizon + 20, 80)
    above = max(5, horizon - 18)

    def patch(v, u, ground=True):
        pts = []
        for row in range(v, v + 5):
            for col in range(u, u + 5):
                d = dirs[row, col]
                pts.append(pos + d * ((0.0 - pos[2]) / d[2] if ground else 20.0))
        return np.asarray(pts, np.float64)

    def region(v, u):
        return (slice(v - 2, v + 7), slice(u - 2, u + 7))

    with tempfile.TemporaryDirectory(prefix="rv_seam_memory_sky_") as td:
        root = Path(td)
        clip_dir = TP.build_clip(root)
        template = json.loads((clip_dir / "state.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        count = 0

        def render(start, memories, *, enabled=True, clocks=None, live=None, extra=(),
                   frames=1, mode="legacy", direct=False):
            nonlocal count
            rows = []
            for i in range(start + frames):
                row = json.loads(json.dumps(template))
                row["i"] = i
                wall, sim = (100.0 + 0.4 * i, 10.0 + 0.4 * i) if clocks is None else clocks(i)
                row["t"] = float(wall)
                row["ego"]["sim_t"] = float(sim)
                row["ego"]["pos"] = [0.0, 0.0, 0.0]
                rows.append(row)
            (clip_dir / "state.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            def gather(c, i, *a, **k):
                p = live if i >= start else memories.get(i)
                p = np.zeros((0, 3), np.float64) if p is None else np.asarray(p, np.float64).reshape(-1, 3)
                n = len(p)
                cloud = F.MergedCloud(p, np.full((n, 3), (170, 130, 80), np.uint8), np.full(n, 0.2),
                                      np.full(n, 2, np.int32), np.full(n, 2, np.int32), tuple(P.RIG))
                return cloud, {}

            rec = []
            real = P.render_tick

            def wrapped(*a, **k):
                out = real(*a, **k)
                enh = k["enh"]
                rec.append({"image": out[0].copy(),
                            **{name: value.copy() for name, value in enh.last.items()}})
                return out

            real_ego = P.render_ego_layer

            def ego_layer(mesh, camera):
                # The chase camera is the same for every render in these fixtures.
                key = (w, h)
                if key not in _MEMORY_SKY_EGO:
                    _MEMORY_SKY_EGO[key] = real_ego(mesh, camera)
                return _MEMORY_SKY_EGO[key]

            real_which = P.shutil.which

            def which(name, *a, **k):
                # These tests inspect rendered arrays and layers, not the encoded video.
                return None if name == "ffmpeg" else real_which(name, *a, **k)

            with ExitStack() as st, contextlib.redirect_stdout(io.StringIO()):
                st.enter_context(mock.patch.object(P, "render_ego_layer", ego_layer))
                st.enter_context(mock.patch.object(P, "shutil", SimpleNamespace(which=which)))
                st.enter_context(mock.patch.object(P, "gather", gather))
                st.enter_context(mock.patch.object(P, "gather_ewa", gather))
                if direct:
                    c = P.Clip(clip_dir)
                    enh = P.make_enhance(c, retex=False, shadow=False, smooth_seams=enabled)
                    assert enh.default_memory_first is None
                    for i in sorted(memories):
                        P.update_memory(enh, c, i, gather(c, i)[0])
                    wrapped(c, start, chase, None, "all", P.road_classes(c.sem), F.DEFAULT_RIBBON_STYLE,
                            1.0, enh=enh, surfel_mode=mode)
                else:
                    st.enter_context(mock.patch.object(P, "render_tick", wrapped))
                    args = ["--clip", str(clip_dir), "--out", str(root / f"out{count}"),
                            "--start", str(start), "--frames", str(frames),
                            "--stills", ",".join(str(j) for j in range(frames)), "--width", str(w), "--height", str(h),
                            "--no-retex", "--no-shadow", "--surfel-mode", mode, *extra]
                    count += 1
                    if enabled:
                        args.append("--smooth-seams")
                    P.main(args)
            assert len(rec) == frames, (len(rec), frames)
            return rec

        yield SimpleNamespace(render=render, patch=patch, region=region, below=below, above=above,
                              pos=pos, dirs=dirs)


def _assert_same_sky(off, on, label):
    assert len(off) == len(on)
    for j, (a, b) in enumerate(zip(off, on)):
        assert a["sky"].any(), label
        diff = a["sky"] ^ b["sky"]
        assert not diff.any(), (
            f"{label}, frame {j}: sky differs at {int(diff.sum())} pixels "
            f"({int(a['sky'].sum())} off -> {int(b['sky'].sum())} on)"
        )
        assert not (b["memory"] & b["sky"]).any(), label
        assert not (b["bg_fill"] & b["sky"]).any(), label


def _live_bar(f, row, first, last):
    return np.concatenate([f.pos + f.dirs[row, col].reshape(1, 3) * 80.0 for col in range(first, last)])


def test_no_sky_keeps_extended_memory():
    with _memory_sky_fixture() as f:
        old = np.concatenate([f.patch(f.below, 25), f.patch(f.below, 78)])
        memories = {7: old, 19: f.patch(f.below + 12, 130)}
        live = _live_bar(f, 20, 60, 135)
        out = f.render(20, memories, live=live, extra=("--no-sky",))[0]
        sky_on = f.render(20, memories, live=live)[0]
    open_patch = f.region(f.below, 25)
    assert not out["sky"].any()
    assert out["memory"][open_patch].sum() >= 20, "--no-sky must keep extended memory in open columns"
    assert out["memory"][f.region(f.below, 78)].any()
    assert out["image"][open_patch][out["memory"][open_patch]].max() > 0
    assert not sky_on["memory"][open_patch].any()
    assert sky_on["sky"][open_patch].all()


def test_recent_memory_in_open_columns_stays():
    with _memory_sky_fixture() as f:
        memories = {19: np.concatenate([f.patch(f.below, 25), f.patch(f.below + 12, 78)])}
        for mode in ("legacy", "ewa"):
            off = f.render(20, memories, enabled=False, mode=mode)
            on = f.render(20, memories, mode=mode)
            for v, u in ((f.below, 25), (f.below + 12, 78)):
                r = f.region(v, u)
                assert off[0]["memory"][r].any(), (mode, v, u)
                np.testing.assert_array_equal(on[0]["memory"][r], off[0]["memory"][r],
                                              err_msg=f"{mode}: recent remembered ground was removed")
            if mode == "ewa":
                assert off[0]["bg_fill"].any(), "EWA fixture must exercise background fill"
                np.testing.assert_array_equal(on[0]["bg_fill"], off[0]["bg_fill"])
            _assert_same_sky(off, on, f"recent memory {mode}")


def test_default_window_stays_fixed_across_frames():
    with _memory_sky_fixture() as f:
        # Tick 8 is exactly the first tick of the initial 12-tick default warmup.
        memories = {8: f.patch(f.below, 25), 19: f.patch(f.below + 12, 100)}
        off = f.render(20, memories, enabled=False, frames=3)
        on = f.render(20, memories, frames=3)
    r = f.region(f.below, 25)
    for j in range(3):
        assert off[j]["memory"][r].any(), j
        np.testing.assert_array_equal(on[j]["memory"][r], off[j]["memory"][r],
                                      err_msg=f"frame {j}: initial default window was not preserved")
    _assert_same_sky(off, on, "successive frames")


def test_explicit_warmup_extends_default_sky_reference():
    with _memory_sky_fixture() as f:
        memories = {14: f.patch(f.below, 25), 29: f.patch(f.below + 12, 100)}
        extra = ("--memory-warmup", "18")
        off = f.render(30, memories, enabled=False, extra=extra)
        on = f.render(30, memories, extra=extra)
    r = f.region(f.below, 25)
    assert off[0]["memory"][r].any()
    np.testing.assert_array_equal(on[0]["memory"][r], off[0]["memory"][r])
    _assert_same_sky(off, on, "explicit warmup")


def test_default_sky_reference_uses_inclusive_wall_clock_limit():
    # At tick 30 the older point was recorded at tick 10. Wall age decides whether the
    # default renderer would still draw it, even when simulation time is younger.
    cases = (
        ("just under", 9.5, lambda i: (100.0 + (i - 10) * 0.475, 10.0 + (i - 10) * 0.4)),
        ("exactly 10 s", 10.0, lambda i: (100.0 + (i - 10) * 0.5, 10.0 + (i - 10) * 0.5)),
        ("just over", 10.5, lambda i: (100.0 + (i - 10) * 0.525, 10.0 + (i - 10) * 0.4)),
        ("overlapping clocks", 11.0, lambda i: (100.0 + (i - 10) * 0.55, 102.0 + (i - 10) * 0.4)),
    )
    with _memory_sky_fixture() as f:
        memories = {10: f.patch(f.below, 25), 29: f.patch(f.below + 12, 100)}
        r = f.region(f.below, 25)
        for label, wall_age, clocks in cases:
            off = f.render(30, memories, enabled=False, clocks=clocks, extra=("--memory-warmup", "25"))
            on = f.render(30, memories, clocks=clocks, extra=("--memory-warmup", "25"))
            if wall_age <= 10.0:
                assert off[0]["memory"][r].any(), label
                np.testing.assert_array_equal(on[0]["memory"][r], off[0]["memory"][r], err_msg=label)
            else:
                assert off[0]["sky"][r].all(), label
                assert not on[0]["memory"][r].any(), f"{label}: expired memory replaced default sky"
            recent = f.region(f.below + 12, 100)
            assert off[0]["memory"][recent].any(), label
            np.testing.assert_array_equal(on[0]["memory"][recent], off[0]["memory"][recent], err_msg=label)
            _assert_same_sky(off, on, label)


def test_memory_above_horizon_below_live_object_yields_to_sky():
    def clocks(i):
        if i <= 19:
            return (100.0 + (i - 19) * 0.1, 10.0 + (i - 19) * 0.1)
        # 11 s of wall time but only 5 s of simulation time.
        return (100.0 + (i - 19) * 1.0, 10.0 + (i - 19) * 5.0 / 11.0)

    with _memory_sky_fixture() as f:
        memories = {19: f.patch(f.above, 78, ground=False)}
        live = _live_bar(f, max(1, f.above - 5), 60, 100)
        off = f.render(30, memories, enabled=False, clocks=clocks, live=live)
        on = f.render(30, memories, clocks=clocks, live=live)
        no_sky = f.render(30, memories, clocks=clocks, live=live, extra=("--no-sky",))
        r = f.region(f.above, 78)
        assert (f.dirs[r][..., 2] >= 0.0).all()
    assert off[0]["observed"][:f.above, 78:83].any(), "a live object must cut the column off from the top"
    assert no_sky[0]["memory"][r].any(), "fixture must draw the elevated memory when sky is disabled"
    assert not on[0]["memory"][r].any(), "memory above the horizon must yield to default sky"
    assert on[0]["sky"][r].any()
    _assert_same_sky(off, on, "above horizon")


def test_recent_memory_above_horizon_is_preserved():
    with _memory_sky_fixture() as f:
        memories = {29: f.patch(f.above, 78, ground=False)}
        off = f.render(30, memories, enabled=False)
        on = f.render(30, memories)
        r = f.region(f.above, 78)
        assert (f.dirs[r][..., 2] >= 0.0).all()
    assert off[0]["memory"][r].any()
    np.testing.assert_array_equal(on[0]["memory"][r], off[0]["memory"][r])
    _assert_same_sky(off, on, "recent above horizon")


def test_direct_render_uses_default_twelve_tick_window():
    with _memory_sky_fixture() as f:
        # Ticks 7 and 8 straddle the fallback boundary for tick 20.
        memories = {7: f.patch(f.below, 25), 8: f.patch(f.below, 55),
                    19: f.patch(f.below + 12, 100)}
        on = f.render(20, memories, direct=True)[0]
    older, boundary = f.region(f.below, 25), f.region(f.below, 55)
    assert not on["memory"][older].any(), "memory before the fallback window must yield to sky"
    assert on["sky"][older].all()
    assert on["memory"][boundary].any(), "the first tick of the fallback window must remain"


def test_live_memory_seam_preserves_default_sky():
    with _memory_sky_fixture() as f:
        # A live road patch next to older remembered ground, plus an open column.
        live_ground = np.concatenate([f.patch(f.below, 60 + 5 * k) for k in range(3)])
        live = np.concatenate([live_ground, _live_bar(f, 20, 55, 100)])
        memories = {7: np.concatenate([f.patch(f.below, 25), f.patch(f.below, 75)]),
                    19: f.patch(f.below + 12, 120)}
        off = f.render(20, memories, enabled=False, live=live)
        on = f.render(20, memories, live=live)
        seam = f.region(f.below, 75)
        assert on[0]["observed"][f.region(f.below, 65)].any()
        assert on[0]["memory"][seam].any(), "remembered ground beside live road was lost"
        assert on[0]["sky"][f.region(f.below, 25)].all()
        _assert_same_sky(off, on, "near-car seam")


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
