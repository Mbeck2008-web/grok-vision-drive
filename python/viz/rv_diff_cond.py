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
Stateless by default (no world memory). Opt-in memory fill (prereg amendment 1, docs/rv_diff_cond_prereg_amend1.md): export_pair(...,
memory_ticks=W>0) ingests the W earlier ticks (target camera held out at each) into #369's rv_bev_densify.BevMemory and densify() draws
the static remembered cells no camera sees now, camera-first (amend2: memory only where no live depth); depth stays planar z, dynamic cells never come from memory (#369 rule). Default off =
byte-identical to before. Opt-in hidden-object memory (rv-bev-objmem, docs/rv_bev_objmem_prereg.md): fuse_conditioning(...,
object_memory=True) feeds a rv_obj_memory.ObjectMemory the same held-out warm-up ticks + the live tick and appends 3 planes to bev only
(occupancy x confidence, vx, vy); depth / bev[..., :4] / memory are unchanged by it, pack() keeps bev / geo and adds "bev_obj". Default off =
byte-identical. Review / Reality-View only: never a driving-model input; no safety-path imports.
"""
from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np

from python.viz import rv_bev_densify as DZ
from python.viz import rv_far_view as F
from python.viz import rv_obj_memory as OM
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


def memory_cells(res: DZ.DensifyResult, cell_m: float):
    """(keys, top z (world), mean rgb) of the cells drawn from memory: top = max z of the drawn points, rgb = their rounded mean."""
    mp = np.asarray(res.mem_pts, np.float64).reshape(-1, 3)
    if mp.shape[0] == 0:
        return np.empty(0, np.int64), np.empty(0), np.empty((0, 3), np.uint8)
    k = DZ.cell_keys(np.floor(mp[:, 0] / cell_m).astype(np.int64), np.floor(mp[:, 1] / cell_m).astype(np.int64))
    uk, inv = np.unique(k, return_inverse=True)
    inv = inv.reshape(-1)
    top = np.full(uk.size, -np.inf)
    np.maximum.at(top, inv, mp[:, 2])
    n = np.bincount(inv, minlength=uk.size).astype(np.float64)
    c = np.asarray(res.mem_cols, np.float64).reshape(-1, 3)
    rgb = np.stack([np.bincount(inv, weights=c[:, j], minlength=uk.size) / n for j in range(3)], 1)
    return uk, top, np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def bev_table(res: DZ.DensifyResult, cell_m: float | None = None):
    """(sorted cell keys, cell top z (world), cell rgb) over the camera-seen cells + the fill cells (+ the memory-drawn cells when
    cell_m is given; a cell already in the table keeps its camera / fill entry)."""
    g, fc = res.grid, res.fill
    seen = g.seen & np.isfinite(g.z_max)
    keys = np.concatenate([g.keys[seen], np.asarray(fc.keys, np.int64)])
    top = np.concatenate([g.z_max[seen], np.asarray(fc.z, np.float64)])
    rgb = np.concatenate([g.rgb[seen], np.asarray(fc.rgb, np.uint8).reshape(-1, 3)])
    if cell_m is not None:
        mk, mt, mr = memory_cells(res, cell_m)
        new = ~np.isin(mk, keys)
        keys, top, rgb = np.concatenate([keys, mk[new]]), np.concatenate([top, mt[new]]), np.concatenate([rgb, mr[new]])
    o = np.argsort(keys, kind="stable")
    return keys[o], top[o], rgb[o]


def nearest_depth(*zs):
    """(depth, src) of the nearest positive depth among HxW layers; src = index into zs of the winner (first on a tie), -1 = none."""
    st = np.stack([np.where(z > 0, z, np.inf) for z in zs])
    i = np.argmin(st, axis=0)
    m = np.take_along_axis(st, i[None], 0)[0]
    ok = np.isfinite(m)
    return np.where(ok, m, 0.0).astype(np.float32), np.where(ok, i, -1)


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
                            cell_m: float = DZ.BEV_CELL_M, stats: dict | None = None, memory=None, t_now=None, objects=None):
    """(depth HxW float32, bev HxWx4 float32) for cam from an ego-frame cloud that must not contain the target camera.

    memory (a DZ.BevMemory holding earlier ticks, target camera never in it) + t_now (s) = opt-in memory fill; None = as before.
    held_out_source is deliberately NOT passed: the target camera is absent from the cloud and from the (reduced) RIG, so a RIG index
    would name a different camera.
    objects (OM.ObjBoxes at the tick time, opt-in) appends object_planes() as bev[..., 4:7]; depth and bev[..., :4] do not depend on it."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    world = np.asarray(to_world(p), np.float64).reshape(-1, 3) if p.shape[0] else p
    res = DZ.densify(world, cols, foot, labels, source, ground_ids=ground_ids, dynamic_ids=dynamic_ids, memory=memory, t_now=t_now,
                     cell_m=cell_m, agreement=False)
    fill_o = np.asarray(to_origin(res.fill_pts), np.float64).reshape(-1, 3) if res.fill_pts.shape[0] else np.empty((0, 3))
    cam_f = np.asarray(res.foot, np.float64)
    fill_f = np.asarray(res.fill_foot, np.float64)
    extra = {}
    if memory is None:
        depth = zbuffer_depth(np.concatenate([p[res.keep], fill_o]), np.concatenate([cam_f, fill_f]), cam)
        table = bev_table(res)
    else:
        mem_o = np.asarray(to_origin(res.mem_pts), np.float64).reshape(-1, 3) if res.mem_pts.shape[0] else np.empty((0, 3))
        zc = zbuffer_depth(p[res.keep], cam_f, cam)
        zf = zbuffer_depth(fill_o, fill_f, cam)
        zm = zbuffer_depth(mem_o, np.asarray(res.mem_foot, np.float64), cam)
        # camera-first (prereg amend2 A2-D1): live camera / fill depth always wins; memory only fills pixels with none (a nearer stale
        # remembered point never overrides a live pixel)
        dcf, scf = nearest_depth(zf, zc)  # dcf = the nearer of fill and camera. On an exact tie the first layer (fill) is named in scf; that only
        # decides the diagnostic counters px_fill / px_cam, the depth is the same either way. The flag-off path (above) is one combined
        # z-buffer of camera + fill points with no attribution, so there is no tie order to match
        mem_only = (dcf == 0) & (zm > 0)
        depth = np.where(mem_only, zm, dcf).astype(np.float32)
        table = bev_table(res, cell_m)
        blocked = DZ._dyn_blocked_keys(res.grid.keys[res.grid.dynamic])
        mk = DZ.cell_keys(np.floor(res.mem_pts[:, 0] / cell_m).astype(np.int64), np.floor(res.mem_pts[:, 1] / cell_m).astype(np.int64))
        dyn = np.asarray(sorted(dynamic_ids), np.int64)
        extra = {"px_mem": int(mem_only.sum()), "px_fill": int((scf == 0).sum()), "px_cam": int((scf == 1).sum()),
                 "px_none": int(((dcf == 0) & (zm == 0)).sum()),
                 "px_mem_shadowed": int(((dcf > 0) & (zm > 0) & (zm < dcf)).sum()),  # live px a nearer memory point would have overwritten
                 "mem_points": int(res.mem_pts.shape[0]), "mem_voxels": int(len(memory)),
                 "mem_cells_drawn": int(np.unique(mk).size),
                 "mem_voxels_dynamic": int(np.isin(memory._lab, dyn).sum()),  # M4: must be 0 (car voxels are never stored)
                 "mem_dynamic_label_pts": int(np.isin(res.mem_labels, dyn).sum()),  # M4: must be 0
                 "mem_in_dynamic_3x3_pts": int(np.isin(mk, blocked).sum())}  # M4: must be 0
    bev = sample_bev(depth, cam, table, cell_m, to_world=to_world, to_origin=to_origin)
    if objects is not None:
        op = object_planes(cam, objects, to_world=to_world, to_origin=to_origin)
        bev = np.concatenate([bev, op], axis=-1)
        extra = {**extra, "obj_tracked": int(len(objects.ids)), "obj_px": int((op[..., 0] > 0).sum())}
    if stats is not None:
        stats.update({"n_points": int(p.shape[0]), "n_fills": int(res.fill_pts.shape[0]), "n_cells": int(res.grid.keys.size), **extra})
    return depth, bev


OBJ_PLANES = 3  # rv-bev-objmem: [occupancy x confidence 0..1, vx, vy (m/s, ego origin frame)]


def object_planes(cam: CameraPose, boxes, *, to_world, to_origin) -> np.ndarray:
    """HxWx3 float32 [max confidence over the object boxes the pixel's ray crosses (planar z 0..DEPTH_MAX, behind occluders included),
    vx, vy of that box in the ego origin frame]; 0 where no box. Ties: the lower object id (boxes are sorted by id)."""
    h, w = int(cam.height), int(cam.width)
    out = np.zeros((h, w, OBJ_PLANES), np.float32)
    n = len(boxes.ids)
    if n == 0:
        return out
    pos = np.asarray(cam.pos, np.float64)
    rays = pixel_rays(cam).reshape(-1, 3)
    o_w = np.asarray(to_world(pos[None]), np.float64).reshape(3)
    d_w = np.asarray(to_world(pos[None] + rays), np.float64).reshape(-1, 3) - o_w  # forward component 1: t = planar z
    best = np.zeros(h * w)
    flat = out.reshape(-1, OBJ_PLANES)
    for k in sorted(range(n), key=lambda j: (-float(boxes.conf[j]), int(boxes.ids[j]))):
        cf = float(boxes.conf[k])
        if cf <= 0:
            continue
        c, s = np.cos(boxes.yaw[k]), np.sin(boxes.yaw[k])
        rx, ry, rz = o_w[0] - boxes.centre[k, 0], o_w[1] - boxes.centre[k, 1], o_w[2]
        lo_o = np.array([c * rx + s * ry, -s * rx + c * ry, rz])
        ld = np.stack([c * d_w[:, 0] + s * d_w[:, 1], -s * d_w[:, 0] + c * d_w[:, 1], d_w[:, 2]], 1)
        lo = np.array([-boxes.half[k, 0], -boxes.half[k, 1], boxes.z0[k]])
        hi = np.array([boxes.half[k, 0], boxes.half[k, 1], boxes.z1[k]])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - lo_o) / ld
            t2 = (hi - lo_o) / ld
        par = ld == 0  # parallel to a slab: inside it for every t, or never
        inside = (lo_o >= lo) & (lo_o <= hi)
        tmin = np.where(par, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
        tmax = np.where(par, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
        t_in = np.maximum(tmin.max(1), 0.0)
        t_out = np.minimum(tmax.min(1), DEPTH_MAX)
        hit = (t_in <= t_out) & (cf > best)
        if not hit.any():
            continue
        cw = np.array([boxes.centre[k, 0], boxes.centre[k, 1], 0.0])
        vw = np.array([boxes.vel[k, 0], boxes.vel[k, 1], 0.0])
        ve = (np.asarray(to_origin((cw + vw)[None]), np.float64) - np.asarray(to_origin(cw[None]), np.float64)).reshape(3)
        best[hit] = cf
        flat[hit, 0] = cf
        flat[hit, 1] = ve[0]
        flat[hit, 2] = ve[1]
    return out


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
    """fp16 cache arrays: depth in {0} U [0.5, 200], bev height clipped to +-4 m (NaN = unknown, rgb 0 there), geo planes.
    A 7-channel bev (object_memory on) keeps bev / geo on its first 4 channels and adds "bev_obj" (fp16 HxWx3)."""
    d = np.asarray(depth, np.float64)
    full = np.asarray(bev, np.float64)
    obj = None
    if full.ndim == 3 and full.shape[-1] == 4 + OBJ_PLANES:
        bev, obj = full[..., :4], full[..., 4:]
    ok = np.isfinite(d) & (d > 0)
    d16 = np.where(ok, np.clip(np.nan_to_num(d), DEPTH_MIN, DEPTH_MAX), 0.0).astype(np.float16)
    b = np.asarray(bev, np.float64)
    okb = np.isfinite(b).all(-1)
    b16 = np.zeros(b.shape, np.float16)
    b16[..., 0] = np.where(okb, np.clip(np.nan_to_num(b[..., 0]), -BEV_HEIGHT_RANGE, BEV_HEIGHT_RANGE), np.nan)
    b16[..., 1:4] = np.where(okb[..., None], np.clip(np.nan_to_num(b[..., 1:4]), 0.0, 255.0), 0.0)
    geo = geo_planes(d16.astype(np.float32), b16.astype(np.float32)).astype(np.float16)
    if obj is None:
        return {"depth": d16, "bev": b16, "geo": geo}
    return {"depth": d16, "bev": b16, "geo": geo, "bev_obj": obj.astype(np.float16)}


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


MEMORY_WARMUP_TICKS = 12  # == rv_far_preview.MEMORY_WARMUP_TICKS (the preview default); prereg amendment 1 M-D2


def warm_memory(P, clip, cam: str, row: int, ticks: int, road, dynamic, cache: dict | None = None, objects=None):
    """Fresh DZ.BevMemory ingesting ticks max(0, row - ticks) .. row - 1 ascending, the target cam held out at each (never tick row).

    cache (optional, caller-owned) holds each tick's world-frame ingest inputs under (clip.dir, cam, tick); it is pruned to the window
    and to this (clip, cam), so a run over ascending rows gathers each tick once. Same inputs as without it (a pure speed-up).
    objects (an OM.ObjectMemory, opt-in) ingests the same held-out ticks; the BevMemory is unchanged by it."""
    mem = DZ.BevMemory()
    lo = max(0, int(row) - int(ticks))
    if cache is not None:
        for key in [k for k in cache if k[:2] != (clip.dir, cam) or not (lo <= k[2] < int(row))]:
            del cache[key]
    n_ing = 0
    for k in range(lo, int(row)):
        ent = None if cache is None else cache.get((clip.dir, cam, k))
        if ent is None:
            with held_out(P, cam):
                cl, used = P.gather(clip, k, "all", road)
            if cam in used or cam in tuple(cl.used_cams):
                raise HoldoutLeak(f"target cam {cam} in the warm-up cloud of tick {k}")
            w = np.asarray(clip.to_world(cl.pts, k), np.float64).reshape(-1, 3) if cl.pts.shape[0] else None
            ent = None if w is None else (w, np.asarray(cl.cols), np.asarray(cl.labels), np.asarray(cl.cam_index), float(clip.t[k]))
            if cache is not None:
                cache[(clip.dir, cam, k)] = ent
        if ent is None:
            continue
        mem.ingest(ent[0], ent[1], ent[2], ent[3], ent[4], dynamic_ids=dynamic)  # no held_out_source: the cam is not in the cloud
        if objects is not None:
            objects.ingest(ent[0], ent[2], ent[3], ent[4], vehicle_ids=dynamic)
        n_ing += 1
    return mem, n_ing


def fuse_conditioning(clip, row: int, cam: str, crop, size: int, *, memory_ticks: int = 0, gather_cache: dict | None = None, P=None,
                      object_memory: bool = False):
    """PUBLIC: the fused multi-camera 3-D conditioning of one target camera view -> (depth, bev, info). The ONE fusion path (the export
    script, export_pair() and #368's AC item 1 all call this; nothing else fuses).

    Import:  from python.viz.rv_diff_cond import fuse_conditioning   (repo root on sys.path; scripts/ is added for rv_far_preview if P is None)

    Inputs
      clip          rv_far_preview.Clip of the recorded clip (its cams, poses, sem classes, tick times).
      row           tick index into the clip (the pair's row); depth / BEV are as seen at that tick.
      cam           target (held-out) camera id, e.g. "pillarL". Removed from the rig, and any read of its files raises HoldoutLeak.
      crop, size    pair crop [y0, x0, h, w] in the target camera's full-resolution pixels, resampled to size x size.
      memory_ticks  0 (default, OPT-IN off) = stateless: only the cameras at tick row (+ small ground-hole fills).
                    W > 0 = also draw static remembered cells from the W earlier ticks (rows row-W .. row-1) through #369's
                    rv_bev_densify.BevMemory (age <= 10 s, dynamic cells never; the target cam is never remembered).
      gather_cache  optional caller-owned dict that only speeds up repeated calls over ascending rows (same output).
      P             the rv_far_preview module (default: imported from scripts/).
    Outputs
      depth  float32 [size, size], METRES, PLANAR camera z (distance along the optical axis, NOT the ray length) of the nearest fused
             point (camera points, ground fills, memory points; z-buffered with render_splats' footprint rule); 0 = no point.
             Priority (camera-first): live camera / fill depth wins; memory depth only on pixels with none.
             Raw range (0.5, 200] up to far plane; pack() clips to {0} U [0.5, 200].
      bev    float32 [size, size, 4] = [height m of the BEV cell top above the ego ground plane (NaN = unknown), r, g, b 0..255]; the
             cell under each pixel's fused point, else under its ray's hit on the ego ground plane. pack() clips height to +-4 m.
      info   dict: source_cams (sorted ids that contributed; never cam), n_points, n_fills, n_cells and, with memory_ticks > 0,
             mem_ticks_ingested, px_cam / px_fill / px_mem / px_none (where each pixel's depth came from), px_mem_shadowed (live px with a nearer memory point, kept live), mem_points, mem_voxels and the
             M4 audit counters (all must be 0).
    Use pack(depth, bev) for the fp16 cache arrays {depth, bev, geo}; geo_planes(depth, bev) gives the 7 conv_in planes.
    Constants (DEPTH_MIN/MAX, BEV_HEIGHT_RANGE, DZ.BEV_CELL_M 0.2 m) are module-level."""
    if P is None:
        import rv_far_preview as P  # noqa: PLC0415 (scripts/ must be importable; the callers add it)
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
    mem, t_now, om, boxes = None, None, None, None
    if object_memory:  # opt-in: hidden-object memory for the BEV planes only (same held-out ticks as the BevMemory + the live tick)
        om = OM.ObjectMemory()
    if int(memory_ticks) > 0:
        mem, st["mem_ticks_ingested"] = warm_memory(P, clip, cam, i, int(memory_ticks), road, dynamic, gather_cache, objects=om)
        t_now = float(clip.t[i])
    if om is not None:
        if cloud.pts.shape[0]:
            om.ingest(np.asarray(clip.to_world(cloud.pts, i), np.float64).reshape(-1, 3), cloud.labels, cloud.cam_index, float(clip.t[i]),
                      vehicle_ids=dynamic)
        st["obj_ticks_ingested"] = int(st.get("mem_ticks_ingested", 0)) + int(cloud.pts.shape[0] > 0)
        boxes = om.query(float(clip.t[i]))
    depth, bev = conditioning_from_cloud(cloud.pts, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, tcam,
                                         to_world=lambda q: clip.to_world(q, i), to_origin=lambda q: clip.to_origin(q, i),
                                         ground_ids=ground, dynamic_ids=dynamic, stats=st, memory=mem, t_now=t_now, objects=boxes)
    st["source_cams"] = sorted(used)
    return depth, bev, st


def export_pair(P, clip, row: int, cam: str, crop, size: int, *, memory_ticks: int = 0, gather_cache: dict | None = None,
                object_memory: bool = False):
    """(packed fp16 arrays {depth, bev, geo[, bev_obj]}, info) for one pair: pack(fuse_conditioning(...)); no fusion logic of its own."""
    kw = {"object_memory": True} if object_memory else {}  # flag off: the exact pre-objmem call
    depth, bev, st = fuse_conditioning(clip, row, cam, crop, size, memory_ticks=memory_ticks, gather_cache=gather_cache, P=P, **kw)
    return pack(depth, bev), st
