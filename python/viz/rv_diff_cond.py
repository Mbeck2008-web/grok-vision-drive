"""Reality View diffusion conditioning export: per-pixel fused depth + a BEV crop aligned to a pair's target camera.

Consumer contract (read-only, origin/gvd/rv-diff-lora @ 5e10cb6, gvd/rv_diffuse/geometry.py + data.py): pair keys
  depth  HxW float, metres (<= 0 / non-finite = no fused point)
  bev    HxWx4 float, [height m above the ego ground (NaN = unknown), r, g, b 0..255]
and geo_planes(depth, bev) -> HxWx7 (the zero-init conv_in channels of the #368 LoRA). This module writes depth + bev under
those names (fp16) and the 7 planes as geo (formula vendored below, same math as 5e10cb6).

Per pair (prereg docs/rv_diff_cond_prereg.md, D1-D6):
- the target camera is removed from rv_far_preview.RIG and any read of one of its files raises (held_out), then gather() builds
  the fused cloud from the other cameras at the pair row (the same inputs the pair's rv was rendered from);
- rv_bev_densify.densify() bins it in the world-frame BEV and adds the small ground-hole fills;
- depth = planar camera z of the nearest point (camera cloud + fills), z-buffered with render_splats' square-splat footprint rule
  directly on the output grid (the target intrinsics cropped by the pair's crop and scaled to the pair size);
- bev = the cell under each pixel: at the pixel's fused point, else at its ray's hit on the ego ground plane (origin z = 0);
  height = the cell top in the ego origin frame, rgb = the cell mean colour.
Stateless (no world memory). Review / Reality-View only: never a driving-model input; no safety-path imports.
"""
from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np

from python.viz import rv_bev_densify as DZ
from python.viz import rv_far_view as F
from python.viz.reality_view_c import CameraPose

# 5e10cb6 gvd/rv_diffuse/geometry.py GEO_CONFIG (consumer constants; do not tune here)
DEPTH_MIN = 0.5
DEPTH_MAX = 200.0
BEV_HEIGHT_RANGE = 4.0
GEO_CHANNELS = 7
GROUND_Z_M = 0.0  # ego origin frame ground plane (pixels with no fused point look the BEV up at this plane)
DEPTH_KIND = "planar_z"
_EXPAND_BUDGET = 1 << 22  # splat-expanded elements per z-buffer batch (bounded memory)


class HoldoutLeak(RuntimeError):
    """A held-out (target) camera file was requested while exporting its own conditioning."""


def crop_camera(cam: CameraPose, crop, size: int) -> CameraPose:
    """The camera whose pixel grid is the pair's crop [y0, x0, h, w] of cam scaled to size x size."""
    y0, x0, hh, ww = (int(v) for v in crop)
    if hh <= 0 or ww <= 0 or int(size) <= 0:
        raise ValueError(f"bad crop {crop} / size {size}")
    kx, ky = int(size) / ww, int(size) / hh
    return replace(cam, width=int(size), height=int(size), fx=cam.fx * kx, fy=cam.fy * ky, cx=(cam.cx - x0) * kx,
                   cy=(cam.cy - y0) * ky)


def zbuffer_depth(pts, foot, cam: CameraPose, *, max_radius_px: int = F.RV_FAR_MAX_SPLAT_RADIUS_PX,
                  chunk: int = 1 << 18) -> np.ndarray:
    """HxW float32 planar depth of the nearest splat (0 = none); same projection / footprint rule as render_splats."""
    h, w = int(cam.height), int(cam.width)
    zbuf = np.full(h * w, np.inf)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    f = np.asarray(foot, np.float64).reshape(-1)
    if f.shape[0] != p.shape[0]:
        raise ValueError(f"foot {f.shape} / pts {p.shape} mismatch")
    pos = np.asarray(cam.pos, np.float64)[None, :]
    rot = cam.rotation_matrix().T
    chunk = max(1, int(chunk))
    for s in range(0, p.shape[0], chunk):
        c = (p[s:s + chunk] - pos) @ rot
        fc = f[s:s + chunk]
        zc = c[:, 2]
        with np.errstate(invalid="ignore"):
            ok = np.all(np.isfinite(c), axis=1) & np.isfinite(fc) & (zc > cam.near_m) & (zc <= cam.far_m)
        c, fc = c[ok], fc[ok]
        zc = c[:, 2]
        u = np.floor(cam.cx + cam.fx * c[:, 0] / zc).astype(np.int64)
        v = np.floor(cam.cy - cam.fy * c[:, 1] / zc).astype(np.int64)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, zc, fc = u[inside], v[inside], zc[inside], fc[inside]
        if zc.size == 0:
            continue
        size = cam.fy * fc / zc
        rad = np.clip(np.floor(size * 0.5 + 0.25), 0, int(max_radius_px)).astype(np.int64)
        for r in np.unique(rad):
            sel_all = np.nonzero(rad == r)[0]
            offs = np.arange(-r, r + 1, dtype=np.int64)
            dy, dx = np.meshgrid(offs, offs, indexing="ij")
            dy, dx = dy.reshape(-1), dx.reshape(-1)
            step = max(1, _EXPAND_BUDGET // dy.size)
            for b in range(0, sel_all.size, step):
                sel = sel_all[b:b + step]
                ys = (v[sel, None] + dy[None, :]).reshape(-1)
                xs = (u[sel, None] + dx[None, :]).reshape(-1)
                zs = np.repeat(zc[sel], dy.size)
                keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                np.minimum.at(zbuf, ys[keep] * w + xs[keep], zs[keep])
    return np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32).reshape(h, w)


def pixel_rays(cam: CameraPose) -> np.ndarray:
    """HxWx3 ego-frame ray per pixel centre, scaled so its forward component is 1 (point = pos + planar_z * ray)."""
    vv, uu = np.mgrid[0:int(cam.height), 0:int(cam.width)].astype(np.float64)
    xn = (uu + 0.5 - cam.cx) / cam.fx
    yn = -(vv + 0.5 - cam.cy) / cam.fy
    r, u, f = (np.asarray(a, np.float64) for a in (cam.right, cam.up, cam.fwd))
    return xn[..., None] * r + yn[..., None] * u + f


def pixel_points(depth, cam: CameraPose, ground_z: float = GROUND_Z_M) -> np.ndarray:
    """HxWx3 ego-frame point per pixel: back-projected at its depth when > 0, else its ray's hit on z = ground_z when the hit
    is in front with planar z <= DEPTH_MAX, else NaN."""
    rays = pixel_rays(cam)
    d = np.asarray(depth, np.float64)
    has = np.isfinite(d) & (d > 0)
    pos = np.asarray(cam.pos, np.float64)
    dz = rays[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = (float(ground_z) - pos[2]) / dz
    hit = ~has & (dz < 0) & np.isfinite(tg) & (tg > 0) & (tg <= DEPTH_MAX)
    t = np.where(has, d, np.where(hit, tg, np.nan))
    return pos + t[..., None] * rays


def bev_table(res: DZ.DensifyResult):
    """(sorted cell keys, cell top z (world), cell rgb) over the camera-seen cells + the fill cells."""
    g, fc = res.grid, res.fill
    seen = g.seen & np.isfinite(g.z_max)
    keys = np.concatenate([g.keys[seen], np.asarray(fc.keys, np.int64)])
    top = np.concatenate([g.z_max[seen], np.asarray(fc.z, np.float64)])
    rgb = np.concatenate([g.rgb[seen], np.asarray(fc.rgb, np.uint8).reshape(-1, 3)])
    o = np.argsort(keys, kind="stable")
    return keys[o], top[o], rgb[o]


def sample_bev(depth, cam: CameraPose, table, cell_m: float, *, to_world, to_origin) -> np.ndarray:
    """HxWx4 float32 [height above ego ground (NaN unknown), r, g, b] of the BEV cell under each pixel."""
    keys, top, rgb = table
    h, w = int(cam.height), int(cam.width)
    out = np.zeros((h, w, 4), np.float32)
    out[..., 0] = np.nan
    pp = pixel_points(depth, cam).reshape(-1, 3)
    fin = np.isfinite(pp).all(1)
    if keys.size == 0 or not fin.any():
        return out
    pw = np.asarray(to_world(pp[fin]), np.float64).reshape(-1, 3)
    inb = (np.abs(pw[:, 0]) <= DZ.BEV_MAX_ABS_M) & (np.abs(pw[:, 1]) <= DZ.BEV_MAX_ABS_M)
    q = DZ.cell_keys(np.floor(np.where(inb, pw[:, 0], 0.0) / cell_m).astype(np.int64),
                     np.floor(np.where(inb, pw[:, 1], 0.0) / cell_m).astype(np.int64))
    k = np.minimum(np.searchsorted(keys, q), keys.size - 1)
    found = inb & (keys[k] == q)
    idx = np.nonzero(fin)[0][found]
    kk = k[found]
    tw = np.stack([pw[found, 0], pw[found, 1], top[kk]], 1)
    hz = np.asarray(to_origin(tw), np.float64).reshape(-1, 3)[:, 2]
    flat = out.reshape(-1, 4)
    flat[idx, 0] = hz
    flat[idx, 1:4] = rgb[kk]
    return out


def conditioning_from_cloud(pts, cols, foot, labels, source, cam: CameraPose, *, to_world, to_origin, ground_ids, dynamic_ids,
                            cell_m: float = DZ.BEV_CELL_M, stats: dict | None = None):
    """(depth HxW float32, bev HxWx4 float32) for cam from an ego-frame cloud that must not contain the target camera."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    world = np.asarray(to_world(p), np.float64).reshape(-1, 3) if p.shape[0] else p
    res = DZ.densify(world, cols, foot, labels, source, ground_ids=ground_ids, dynamic_ids=dynamic_ids, memory_pts=None,
                     cell_m=cell_m, agreement=False)
    fill_o = np.asarray(to_origin(res.fill_pts), np.float64).reshape(-1, 3) if res.fill_pts.shape[0] else np.empty((0, 3))
    allp = np.concatenate([p[res.keep], fill_o])
    allf = np.concatenate([np.asarray(res.foot, np.float64), np.asarray(res.fill_foot, np.float64)])
    depth = zbuffer_depth(allp, allf, cam)
    bev = sample_bev(depth, cam, bev_table(res), cell_m, to_world=to_world, to_origin=to_origin)
    if stats is not None:
        stats.update({"n_points": int(p.shape[0]), "n_fills": int(res.fill_pts.shape[0]), "n_cells": int(res.grid.keys.size)})
    return depth, bev


def geo_planes(depth, bev) -> np.ndarray:
    """HxWx7 float32 condition planes; same math as 5e10cb6 gvd/rv_diffuse/geometry.geo_planes (consumer contract)."""
    d = np.asarray(depth, np.float32)
    b = np.asarray(bev, np.float32)
    h, w = d.shape
    if b.shape != (h, w, 4):
        raise ValueError(f"bev must be {(h, w, 4)}, got {b.shape}")
    out = np.zeros((h, w, GEO_CHANNELS), np.float32)
    ok = np.isfinite(d) & (d > 0)
    dd = np.where(ok, d, DEPTH_MIN)
    ld = np.log(np.maximum(dd, 1e-12) / DEPTH_MIN) / np.log(DEPTH_MAX / DEPTH_MIN)
    out[..., 0] = np.where(ok, np.clip(ld, 0.0, 1.0), 0.0)
    out[..., 1] = ok
    okb = np.isfinite(b).all(-1)
    out[..., 2] = np.where(okb, np.clip(np.nan_to_num(b[..., 0]) / BEV_HEIGHT_RANGE, -1.0, 1.0), 0.0)
    rgb = np.clip(np.nan_to_num(b[..., 1:4]), 0.0, 255.0) / 127.5 - 1.0
    out[..., 3:6] = np.where(okb[..., None], rgb, 0.0)
    out[..., 6] = okb
    return out


def pack(depth, bev) -> dict:
    """fp16 cache arrays: depth in {0} U [0.5, 200], bev height clipped to +-4 m (NaN = unknown, rgb 0 there), geo planes."""
    d = np.asarray(depth, np.float64)
    ok = np.isfinite(d) & (d > 0)
    d16 = np.where(ok, np.clip(np.nan_to_num(d), DEPTH_MIN, DEPTH_MAX), 0.0).astype(np.float16)
    b = np.asarray(bev, np.float64)
    okb = np.isfinite(b).all(-1)
    b16 = np.zeros(b.shape, np.float16)
    b16[..., 0] = np.where(okb, np.clip(np.nan_to_num(b[..., 0]), -BEV_HEIGHT_RANGE, BEV_HEIGHT_RANGE), np.nan)
    b16[..., 1:4] = np.where(okb[..., None], np.clip(np.nan_to_num(b[..., 1:4]), 0.0, 255.0), 0.0)
    geo = geo_planes(d16.astype(np.float32), b16.astype(np.float32)).astype(np.float16)
    return {"depth": d16, "bev": b16, "geo": geo}


@contextlib.contextmanager
def held_out(P, cam: str):
    """Remove cam from rv_far_preview's RIG and make any read of one of its files raise; restores both."""
    orig_rig, orig_ff = P.RIG, P.Clip.frame_file

    def guarded(self, cid, j, kind=""):
        if cid == cam:
            raise HoldoutLeak(f"held-out cam {cam!r} file {cid}{kind} row {j} requested")
        return orig_ff(self, cid, j, kind)

    P.RIG = tuple(c for c in orig_rig if c != cam)
    P.Clip.frame_file = guarded
    try:
        yield
    finally:
        P.RIG, P.Clip.frame_file = orig_rig, orig_ff


def export_pair(P, clip, row: int, cam: str, crop, size: int):
    """(packed fp16 arrays, info) for one pair: the conditioning of cam at row from every OTHER camera."""
    i = int(row)
    tcam = crop_camera(clip.source_pose(cam), crop, size)
    road = P.road_classes(clip.sem)
    with held_out(P, cam):
        cloud, used = P.gather(clip, i, "all", road)
    if cam in used or cam in tuple(cloud.used_cams):
        raise HoldoutLeak(f"target cam {cam} in the fused cloud")
    ground = set(road) | {clip.sem[n] for n in P.BEV_TERRAIN_CLASSES if n in clip.sem}
    dynamic = {clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem}
    st: dict = {}
    depth, bev = conditioning_from_cloud(cloud.pts, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, tcam,
                                         to_world=lambda q: clip.to_world(q, i), to_origin=lambda q: clip.to_origin(q, i),
                                         ground_ids=ground, dynamic_ids=dynamic, stats=st)
    st["source_cams"] = sorted(used)
    return pack(depth, bev), st
