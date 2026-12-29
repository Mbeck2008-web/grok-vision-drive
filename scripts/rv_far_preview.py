#!/usr/bin/env python3
"""Offline far-chase Reality View preview from a recorded box clip (GT DEPTH PREVIEW, not live).

Reads all 8 cameras (RGB + the recorder's sim planar depth + sim sem) of a ``collect_scene_lanes``
clip and unprojects EVERY returned pixel (stride 1; no distance limit: only the sensor's no-return
sentinel, sky class and the ego body are skipped). Slower cameras use their latest frame and are
motion-compensated into the current ego frame with the recorded state pose. The ``far`` chase preset
is rendered with the ego mesh and a ribbon along the recorded future ego track (next 10 s; a
recording, not a planner). The ribbon is the ansr42 planner-ribbon look (solid glowing green band that
fades with distance) by default; ``--ribbon ice`` selects GVD ice-blue.

Pass A (research, no AI): every observed chase pixel is re-textured from the real camera pixel with
the smallest footprint (visibility-tested against that camera's own depth) and only holes <= 9 px are
closed. Pixels still unobserved are then filled, in this order and only where nothing above observed
them: world-anchored MEMORY of earlier frames (never a vehicle), SKY from the cameras' own sky pixels,
and a plain soft road shadow near the ego. Pixels no frame ever saw stay unfilled.

Style is ``photo`` (camera pixel colours). Sim depth and sem are ground truth: this tool is offline
only, labels every frame "GT DEPTH PREVIEW", and is not part of any live path. Live RV stays the
placeholder until a depth head is exported (docs/specs/reality_view_3dgs.md step 0).

  python3 scripts/rv_far_preview.py --clip <clip dir> --out <dir> --start 600 --frames 100 \
      --stills 0,50,99 --mask all --target-fps 2 [--ribbon green|ice] [--ribbon-check]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.debug.vehicle_origin import ego_model_from_collect, ref_in_origin_frame_m  # noqa: E402
from python.viz import rv_ewa_surfel as EWA  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import (  # noqa: E402
    FAR_CHASE_FOV_V_DEG,
    FAR_CHASE_PITCH_DEG,
    FAR_CHASE_POS_M,
    CameraPose,
    chase_pose_preset,
)
from python.viz.rv_ego_model import composite, load_ego_mesh, render_ego_layer  # noqa: E402

RIG = F.RV_FAR_RIG
STYLE = "photo"
RIBBON_HORIZON_S = 10.0
MAX_STALE_S = 3.0
VEHICLE_CLASSES = ("CAR", "TRUCK", "TRUCK_TRAILERS")
# rv-3d-densify (#369/#370): ground = road classes + these terrain classes; dynamic = VEHICLE_CLASSES (read by python.viz.rv_diff_cond)
BEV_TERRAIN_CLASSES = ("GRASS", "MUD", "SAND", "SIDEWALK")
NOSE_Y_M = 2.4
STRIDE = 1  # every pixel; a stride would drop pixels while the budget below is unused
# No default point budget: every valid pixel of every camera, every tick (Skeptic Major on PR #323: a 2M budget thinned
# real pixels on frames above 2M points). ``--point-budget N`` is an explicit opt-in level-of-detail cut (uniform, never by distance).
POINT_BUDGET: int | None = None
MEMORY_WARMUP_TICKS = 12
HOLE_FILL_PX = 9
DEFAULT_TARGET_FPS = 2.0  # output frames per RECORDED second (Michael 11:18 PM: 1-2 fps is enough, spend on quality)
MIN_OUTPUT_FPS = 1.0  # floor: never fewer than 1 output frame per recorded second


def sem_ids(clip: Path) -> dict[str, int]:
    classes = json.loads((clip / "sem_classes.json").read_text())["classes"]
    return {name: int(k) for k, name in classes.items()}


def ego_rot(d, u) -> np.ndarray:
    fwd = np.asarray(d, np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(u, np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.stack([right, fwd, up])  # rows: ego axes in world


class Clip:
    def __init__(self, clip: Path):
        self.dir = Path(clip)
        clip = self.dir
        with (clip / "state.jsonl").open() as fh:
            self.rows = [json.loads(line) for line in fh]
        if [r["i"] for r in self.rows] != list(range(len(self.rows))):
            raise ValueError("state.jsonl rows are not 0..N-1 in order")
        self.cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text())["cameras"]}
        model = ego_model_from_collect(json.loads((clip / "collect.json").read_text()))
        jb = ROOT / "tests" / "fixtures" / "vehicles" / f"{model}_refnodes.jbeam"
        self.ref, self.ref_src = ref_in_origin_frame_m(model, jbeam=jb)
        self.ref = np.asarray(self.ref, np.float64)
        self.t = np.array([r["t"] for r in self.rows])
        # Simulation time avoids wall-clock jitter for the opt-in extended memory window.
        sim = [r.get("ego", {}).get("sim_t") for r in self.rows]
        if all(v is not None and np.isfinite(float(v)) for v in sim):
            self.sim_t = np.array([float(v) for v in sim], np.float64)
        else:
            self.sim_t = self.t.astype(np.float64)
        self.pos = np.array([r["ego"]["pos"] for r in self.rows], np.float64)
        self.rot = np.stack([ego_rot(r["ego"]["dir"], r["ego"]["up"]) for r in self.rows])
        self.avail = {c: [] for c in RIG}
        for r in self.rows:
            for c in RIG:
                if c in (r.get("cams") or {}) and f"{c}_depth" in r["cams"]:
                    self.avail[c].append(r["i"])
        self.sem = sem_ids(clip)

    # origin frame of tick i <-> world
    def to_world(self, pts, i):
        return (pts - self.ref) @ self.rot[i] + self.pos[i]

    def to_origin(self, pts, i):
        return (pts - self.pos[i]) @ self.rot[i].T + self.ref

    def source_pose(self, cid: str) -> CameraPose:
        c = self.cams[cid]
        fwd = np.asarray(c["direction"], np.float64)
        up = np.asarray(c["up"], np.float64)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        k = c["intrinsics"]
        return CameraPose(
            cam_id=cid, pos=tuple(c["pos_m"]), right=tuple(right), up=tuple(up / np.linalg.norm(up)),
            fwd=tuple(fwd / np.linalg.norm(fwd)), width=int(c["resolution"][0]), height=int(c["resolution"][1]),
            fx=float(k["fx"]), fy=float(k["fy"]), cx=float(k["cx"]), cy=float(k["cy"]),
            near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M,
        )

    def frame_file(self, cid: str, j: int, kind: str = "") -> Path:
        ent = self.rows[j]["cams"][cid + kind]
        return self.dir / (ent["file"] if isinstance(ent, dict) else ent)


def road_classes(sem: dict[str, int]) -> set[int]:
    names = ("ASPHALT", "COBBLESTONE", "DASHED_LINE", "DRIVING_INSTRUCTIONS", "RESTRICTED_STREET",
             "SOLID_LINE", "SPEED_BUMP", "STREET", "ZEBRA_CROSSING")
    return {sem[n] for n in names if n in sem}


def make_chase(width: int, height: int) -> CameraPose:
    """The far chase preset ((0,-14,7), pitch -11, vfov 50; far plane 1e6 m)."""
    return chase_pose_preset("far", width, height)


def _sky_rays(cam: CameraPose, sample: np.ndarray, tf) -> np.ndarray:
    """Ego-frame ray directions (current tick) through the pixels where ``sample`` is True."""
    ys, xs = np.nonzero(sample)
    xc = (xs + 0.5 - cam.cx) / cam.fx
    yc = -(ys + 0.5 - cam.cy) / cam.fy
    rot = np.asarray(cam.rotation_matrix(), np.float64)
    d = xc[:, None] * rot[0] + yc[:, None] * rot[1] + rot[2]
    if tf is not None:
        d = d @ np.asarray(tf[0], np.float64).T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


SKY_SAMPLE_STEP = 3  # every 3rd pixel in x and y is enough to colour a smooth sky


def gather(clip: Clip, i: int, mask_mode: str, road: set[int], stride: int | None = None,
           budget: int | None = None, cache: dict | None = None, sky_out: list | None = None,
           stats: dict | None = None):
    """All 8 cameras (latest frame <= tick i) -> (MergedCloud, {cam: lag in ticks}).

    ``cache`` receives ``{cam: (frame tick, RGB, planar depth m)}`` for re-texturing; ``sky_out`` receives
    ``(ray dirs, RGB)`` of the cameras' own sky pixels (sky class or sensor no-return).
    """
    sky = clip.sem.get("SKY", -999)
    stride = STRIDE if stride is None else int(stride)
    items, used = [], {}
    for cid in RIG:
        js = [j for j in clip.avail[cid] if j <= i]
        if not js:
            continue
        j = js[-1]
        if clip.t[i] - clip.t[j] > MAX_STALE_S:
            continue
        bgr = cv2.imread(str(clip.frame_file(cid, j)), cv2.IMREAD_COLOR)
        dcm = cv2.imread(str(clip.frame_file(cid, j, "_depth")), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(clip.frame_file(cid, j, "_sem")), cv2.IMREAD_UNCHANGED)
        if bgr is None or dcm is None or sem is None:
            continue
        depth = F.recorded_depth_to_m(dcm, clip.cams[cid]["far_m"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cam = clip.source_pose(cid)
        keep = (sem != sky) & ~F.ego_body_mask(cam, depth)
        if mask_mode == "road":
            keep &= np.isin(sem, list(road))
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=stride, labels=sem)
        tf = None if j == i else F.stale_transform(clip.rot[i], clip.pos[i], clip.rot[j], clip.pos[j], clip.ref)
        items.append((cid, view, tf))
        used[cid] = int(i - j)
        if cache is not None:
            cache[cid] = (j, rgb, depth)
        if stats is not None:  # planar camera depth (z along the optical axis) of the pixels that become points
            ok = keep & np.isfinite(depth) & (depth > 0)
            stats[cid] = float(depth[ok].max()) if ok.any() else 0.0
        if sky_out is not None:
            grid = np.zeros(sem.shape, bool)
            grid[::SKY_SAMPLE_STEP, ::SKY_SAMPLE_STEP] = True
            pick = grid & ((sem == sky) | ~np.isfinite(depth))
            if pick.any():
                sky_out.append((_sky_rays(cam, pick, tf), rgb[pick]))
    return F.merge_cameras(items, POINT_BUDGET if budget is None else int(budget)), used


def small_hole_fill(rgb: np.ndarray, obs: np.ndarray, k: int = HOLE_FILL_PX):
    """Close holes <= k px only (morphological closing), by normalised convolution of observed pixels.

    Returns (image, hole mask). Large unseen areas are not closed and never invented.
    """
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(obs.astype(np.uint8), cv2.MORPH_CLOSE, ker).astype(bool)
    hole = closed & ~obs
    out = rgb.astype(np.float32).copy()
    w = obs.astype(np.float32)
    cur = out.copy()
    for sg in (1.5, 3.0, 6.0):
        num = cv2.GaussianBlur(cur * w[..., None], (0, 0), sg)
        den = cv2.GaussianBlur(w, (0, 0), sg)
        todo = hole & (den > 1e-3)
        out[todo] = num[todo] / den[todo, None]
        cur = out.copy()
        w = w.copy()
        w[todo] = 1.0
        hole = hole & ~todo
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), closed & ~obs


def retexture(clip: Clip, i: int, chase: CameraPose, depth: np.ndarray, obs: np.ndarray, hgt, cache: dict):
    """Pass A: real camera colour for every observed chase pixel.

    Back-project the (median-smoothed) chase depth, plus the ray's hit on the splat's own height plane
    for road-like surfaces, reproject into each cached source camera (motion-compensated to its frame
    tick), keep a candidate only if that camera's own depth agrees (visibility test), and take the
    bilinear camera pixel of the smallest footprint. Returns (rows, cols, rgb float32, source cam index
    or -1 where the splat colour is kept).
    """
    d = np.where(obs, depth, 0.0).astype(np.float32)
    dm = cv2.medianBlur(d, 5)
    dm = np.where(obs & (dm > 0), dm, d)
    vs, us = np.nonzero(obs)
    z = dm[vs, us].astype(np.float64)
    x = (us + 0.5 - chase.cx) / chase.fx * z
    y = -(vs + 0.5 - chase.cy) / chase.fy * z
    rot = np.asarray(chase.rotation_matrix(), np.float64)
    p_depth = np.asarray(chase.pos) + np.stack([x, y, z], 1) @ rot
    best = np.full(z.shape, np.inf)
    col = np.zeros((z.size, 3), np.float32)
    src = np.full(z.shape, -1, np.int8)
    cands = [p_depth]
    if hgt is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            dirs = np.stack([x / z, y / z, np.ones_like(z)], 1) @ rot
            hz = np.asarray(hgt)[vs, us].astype(np.float64)
            t = (hz - chase.pos[2]) / dirs[:, 2]
            t = np.where((dirs[:, 2] < -1e-6) & (t > 0) & (np.abs(t - z) < 0.25 * z + 1.0), t, np.nan)
        cands.append(np.asarray(chase.pos) + dirs * t[:, None])
    for p_i in cands:
        _retex_sample(clip, i, p_i, cache, best, col, src)
    return vs, us, col, src


def _retex_sample(clip, i, p_i, cache, best, col, src) -> None:
    ok0 = np.all(np.isfinite(p_i), 1)
    pw = clip.to_world(np.where(ok0[:, None], p_i, 0.0), i)
    for k, cid in enumerate(RIG):
        if cid not in cache:
            continue
        j, rgb, sd = cache[cid]
        cam = clip.source_pose(cid)
        pj = clip.to_origin(pw, j) if j != i else p_i
        c = (pj - np.asarray(cam.pos)) @ cam.rotation_matrix().T
        zc = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = cam.cx + cam.fx * c[:, 0] / zc - 0.5
            v = cam.cy - cam.fy * c[:, 1] / zc - 0.5
            ok = ok0 & (zc > 0.05) & (u >= 0) & (u <= cam.width - 1) & (v >= 0) & (v <= cam.height - 1)
        ii = np.nonzero(ok)[0]
        if ii.size == 0:
            continue
        un, vn = np.rint(u[ii]).astype(int), np.rint(v[ii]).astype(int)
        ds = sd[vn, un]
        vis = np.isfinite(ds) & (np.abs(ds - zc[ii]) < 0.05 * zc[ii] + 0.3)
        ii = ii[vis]
        if ii.size == 0:
            continue
        score = zc[ii] / cam.fx + 0.02 * (i - j)  # footprint (m/px) + staleness
        better = score < best[ii]
        ii, score = ii[better], score[better]
        if ii.size == 0:
            continue
        best[ii] = score
        n, wd = ii.size, 8192
        pad = (-n) % wd
        mx = np.pad(u[ii].astype(np.float32), (0, pad)).reshape(-1, wd)
        my = np.pad(v[ii].astype(np.float32), (0, pad)).reshape(-1, wd)
        samp = cv2.remap(np.ascontiguousarray(rgb), mx, my, cv2.INTER_LINEAR).reshape(-1, 3)[:n]
        col[ii] = samp
        src[ii] = k


@dataclass
class Enhance:
    """Optional layers over the splat render (pass A, memory, sky, shadow) and the memory state."""

    retex: bool = True
    sky: bool = True
    shadow: bool = True
    memory: F.WorldMemory | None = None
    vehicle_ids: frozenset = frozenset()
    last: dict = field(default_factory=dict)
    smooth_seams: bool = False
    # First tick the flag-OFF renderer would have stored. Set by main() before warmup.
    default_memory_first: int | None = None


def make_enhance(clip: Clip, *, retex: bool = True, memory: bool = True, sky: bool = True,
                 shadow: bool = True, smooth_seams: bool = False) -> Enhance:
    veh = frozenset(clip.sem[n] for n in VEHICLE_CLASSES if n in clip.sem)
    mem = None
    if memory:
        mem = F.WorldMemory(max_age_s=15.0) if smooth_seams else F.WorldMemory()
    return Enhance(retex=retex, sky=sky, shadow=shadow, memory=mem, vehicle_ids=veh, smooth_seams=smooth_seams)


def _masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float):
    """Average only valid pixels so unfilled black areas cannot darken their neighbours."""
    w = np.asarray(mask, np.float32)
    den = cv2.GaussianBlur(w, (0, 0), float(sigma))
    num = cv2.GaussianBlur(np.asarray(img, np.float32) * w[..., None], (0, 0), float(sigma))
    return num / np.maximum(den, 1e-5)[..., None], den


def _rgb8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def feather_sky_boundary(img_rgb: np.ndarray, sky: np.ndarray, *, valid: np.ndarray | None = None) -> np.ndarray:
    """Basic narrow anti-aliasing of the sky boundary; the sky mask is unchanged.

    Interim colour-only pass, to be replaced by the later sky-first coverage compositor.
    """
    sky_b = np.asarray(sky, bool)
    if not sky_b.any() or sky_b.all():
        return np.asarray(img_rgb, np.uint8)
    imgf = np.asarray(img_rgb, np.float32)
    geo = ~sky_b if valid is None else (~sky_b & np.asarray(valid, bool))
    alpha = cv2.GaussianBlur(sky_b.astype(np.float32), (0, 0), 0.8)
    skycol, den = _masked_blur(imgf, sky_b, 1.0)
    geocol, deng = _masked_blur(imgf, geo, 1.0)
    mixed = alpha[..., None] * skycol + (1.0 - alpha[..., None]) * geocol
    dist_out = cv2.distanceTransform((~sky_b).astype(np.uint8), cv2.DIST_L2, 3)
    dist_in = cv2.distanceTransform(sky_b.astype(np.uint8), cv2.DIST_L2, 3)
    near = (sky_b & (dist_in <= 2.0)) | (geo & (dist_out <= 1.0))
    near[:45] = False
    near[max(0, sky_b.shape[0] - 50):] = False
    near &= (den > 0.02) & (deng > 0.02)
    out = np.array(img_rgb, dtype=np.uint8, copy=True)
    out[near] = _rgb8(mixed[near])
    return out


def level_wide_seam(img_rgb: np.ndarray, src: np.ndarray, observed: np.ndarray, *,
                    wide_index: int = 2, radius_px: float = 18.0,
                    min_row_frac: float = 0.50, max_step: float = 180.0) -> np.ndarray:
    """Soften the near-ground cut where the wide camera's retexture ownership ends."""
    obs = np.asarray(observed, bool)
    wide = (np.asarray(src) == int(wide_index)) & obs
    other = obs & ~wide
    if not wide.any() or not other.any():
        return np.asarray(img_rgb, np.uint8)
    imgf = np.asarray(img_rgb, np.float32)
    dw = cv2.distanceTransform((~wide).astype(np.uint8), cv2.DIST_L2, 5)
    do = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 5)
    dist = np.where(wide, do, dw) - 0.5
    cw, _ = _masked_blur(imgf, wide, 5.0)
    co, _ = _masked_blur(imgf, other, 5.0)
    diff = cw - co
    step = np.linalg.norm(diff, axis=2)
    h = obs.shape[0]
    radius = max(float(radius_px), 1.0)
    gate = np.ones((h, 1), np.float32)
    if min_row_frac > 0:
        gate = np.clip((np.arange(h)[:, None] - h * float(min_row_frac)) / max(1.0, h * 0.08), 0.0, 1.0)
    gate = gate * np.clip((float(max_step) - step) / 40.0, 0.0, 1.0)
    use = obs & (dist < radius) & (gate > 0)
    fall = np.clip(1.0 - dist / radius, 0.0, 1.0)
    sign = np.where(wide, -1.0, 1.0).astype(np.float32)
    levelled = imgf + (sign * 0.5 * fall * gate)[..., None] * diff
    cross, _ = _masked_blur(levelled, obs, 1.5)
    bw = (np.clip(1.0 - dist / 6.0, 0.0, 1.0) * gate)[..., None]
    blended = levelled * (1.0 - bw) + cross * bw
    out = np.array(img_rgb, dtype=np.uint8, copy=True)
    out[use] = _rgb8(blended[use])
    return out


def fill_near_memory_gaps(img_rgb: np.ndarray, taken: np.ndarray, memory: np.ndarray):
    """Fill small gaps in the near blind zone from surrounding remembered ground only."""
    mem = np.asarray(memory, bool)
    out = np.array(img_rgb, dtype=np.uint8, copy=True)
    if not mem.any():
        return out, mem.copy()
    col, support = _masked_blur(out, mem, 2.5)
    closed = cv2.morphologyEx(mem.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    gap = closed & ~np.asarray(taken, bool) & ~mem & (support >= 0.35)
    gap[: int(mem.shape[0] * 0.52)] = False
    out[gap] = _rgb8(col[gap])
    return out, gap


def smooth_memory_ground(img_rgb: np.ndarray, memory: np.ndarray, filled: np.ndarray | None = None) -> np.ndarray:
    """Smooth voxel stair-steps in remembered near ground, excluding unfilled pixels as donors."""
    mem = np.asarray(memory, bool).copy()
    mem[: int(mem.shape[0] * 0.52)] = False
    src = np.asarray(img_rgb, np.uint8)
    if not mem.any():
        return src
    valid = np.ones_like(mem) if filled is None else (np.asarray(filled, bool) | mem)
    prepared = src.copy()
    if not valid.all():
        fill, den = _masked_blur(src, valid, 2.5)
        missing = ~valid & (den > 1e-4)
        prepared[missing] = _rgb8(fill[missing])
    med = cv2.medianBlur(prepared, 5)
    avg, den = _masked_blur(med, valid, 1.6)
    mixed = 0.35 * med.astype(np.float32) + 0.65 * avg
    out = src.copy()
    use = mem & (den > 1e-4)
    out[use] = _rgb8(mixed[use])
    return out


def smooth_near_ground_stairs(img_rgb: np.ndarray, observed: np.ndarray, height_m: np.ndarray, *,
                             memory: np.ndarray, min_row_frac: float = 0.52,
                             max_height_m: float = 0.6) -> np.ndarray:
    """Anti-alias a narrow band between live near ground and remembered ground."""
    obs = np.asarray(observed, bool)
    mem = np.asarray(memory, bool)
    img = np.asarray(img_rgb, np.uint8)
    if not mem.any() or not obs.any():
        return img
    ht = np.asarray(height_m)
    ground = (obs & (ht < float(max_height_m)) & (ht > -1.0)) | mem
    ground[: int(obs.shape[0] * float(min_row_frac))] = False
    dm = cv2.distanceTransform((~mem).astype(np.uint8), cv2.DIST_L2, 5)
    dl = cv2.distanceTransform((~obs).astype(np.uint8), cv2.DIST_L2, 5)
    dist = np.where(mem, dl, dm)
    weight = np.clip(1.0 - (dist - 0.5) / 8.0, 0.0, 1.0)
    rgb = img.astype(np.int16)
    yellow = (rgb[..., 0] > 150) & (rgb[..., 1] > 120) & (rgb[..., 2] < 120) & (rgb[..., 0] > rgb[..., 2] + 40)
    use = ground & ~yellow & (weight > 0)
    if not use.any():
        return img
    smooth, den = _masked_blur(img, ground, 2.2)
    weight *= den > 1e-4
    blended = img.astype(np.float32) * (1.0 - weight[..., None]) + smooth * weight[..., None]
    out = img.copy()
    out[use] = _rgb8(blended[use])
    return out


def memory_clock(enh: Enhance | None, clip: Clip) -> np.ndarray:
    """Simulation time for the extended memory window; default keeps the original clock."""
    return clip.sim_t if enh is not None and enh.smooth_seams else clip.t


def seam_memory_warmup_ticks(clip: Clip, enh: Enhance, start: int) -> int:
    """Number of earlier recorded ticks covering the memory window before start."""
    if enh.memory is None or start <= 0:
        return 0
    start = min(int(start), len(clip.rows) - 1)
    clock = memory_clock(enh, clip)
    first = start
    while first > 0 and float(clock[start] - clock[first - 1]) <= enh.memory.max_age_s:
        first -= 1
    return start - first


def sky_owned_mask(taken: np.ndarray, chase: CameraPose) -> np.ndarray:
    """Pixels ``sky_fill`` would claim given ``taken`` (same rule, no colours written)."""
    obs = np.asarray(taken, bool)
    dirs = F.chase_ray_dirs(chase)
    open_top = np.cumsum(obs, axis=0) == 0
    return ~obs & ((dirs[..., 2] >= 0.0) | open_top)


def default_window_memory_points(enh: Enhance, clip: Clip, i: int):
    """Memory points the flag-OFF renderer would use: wall-clock age <= MEMORY_MAX_AGE_S.

    With ``smooth_seams`` the store keeps timestamps on the simulation clock, so each stored
    time is mapped back to the recorded wall clock before the default age limit is applied.
    """
    pos_w, rgb, foot, mt = enh.memory.points(None)
    if len(mt) == 0:
        return clip.to_origin(pos_w, i), rgb, foot, np.zeros(0)
    if enh.smooth_seams:
        idx = np.searchsorted(clip.sim_t, mt)
        idx = np.clip(idx, 0, len(clip.sim_t) - 1)
        left = np.clip(idx - 1, 0, len(clip.sim_t) - 1)
        use_left = np.abs(clip.sim_t[left] - mt) < np.abs(clip.sim_t[idx] - mt)
        idx = np.where(use_left, left, idx)
        wall = clip.t[idx]
    else:
        idx = np.searchsorted(clip.t, mt)
        idx = np.clip(idx, 0, len(clip.t) - 1)
        wall = mt
    age = float(clip.t[i]) - wall
    keep = age <= F.MEMORY_MAX_AGE_S
    # Default warmup is 12 ticks (or an explicit --memory-warmup), which can be shorter
    # than the 10 s age limit. Points stored only by the 15 s extension are before that tick.
    first = enh.default_memory_first
    if first is None:
        first = max(0, int(i) - MEMORY_WARMUP_TICKS)
    keep &= idx >= int(first)
    return clip.to_origin(pos_w[keep], i), rgb[keep], foot[keep], age[keep]


def update_memory(enh: Enhance, clip: Clip, i: int, cloud: F.MergedCloud, *, ground_only: bool = False) -> None:
    """Store this tick's points in world coordinates; GT vehicle-labelled points (and their margin) are not."""
    if enh.memory is None or cloud.pts.shape[0] == 0:
        return
    pts, cols, foot = cloud.pts, cloud.cols, cloud.foot
    veh = np.isin(cloud.labels, list(enh.vehicle_ids)) if enh.vehicle_ids else None
    if ground_only:
        # Retain vehicle points in the input so WorldMemory still excludes their surrounding margin.
        keep = (pts[:, 2] > -1.0) & (pts[:, 2] < 0.6)
        if veh is not None:
            keep |= veh
            veh = veh[keep]
        pts, cols, foot = pts[keep], cols[keep], foot[keep]
    enh.memory.add(clip.to_world(pts, i), cols, foot, float(memory_clock(enh, clip)[i]), vehicle=veh)


def memory_render_points(enh: Enhance, clip: Clip, i: int):
    """Ego-frame memory for rendering. Only ground uses the extension from 10 to 15 seconds."""
    now = float(memory_clock(enh, clip)[i])
    pos_w, rgb, foot, mt = enh.memory.points(now)
    age = now - mt
    pts = clip.to_origin(pos_w, i)
    if enh.smooth_seams and len(pts):
        ground = (pts[:, 2] > -1.0) & (pts[:, 2] < 0.6)
        keep = ground | (age <= F.MEMORY_MAX_AGE_S)
        pts, rgb, foot, age = pts[keep], rgb[keep], foot[keep], age[keep]
    return pts, rgb, foot, age


def gather_ewa(clip: Clip, i: int, mask_mode: str, road: set[int], stride: int | None = None,
               cache: dict | None = None, sky_out: list | None = None,
               stats: dict | None = None):
    """All 8 cameras (latest frame <= tick i) -> (SurfelCloud, {cam: lag in ticks}).

    cache receives {cam: (frame tick, RGB, planar depth m, sky_mask, far_m)} for re-texturing
    and true-SKY free-space carving.
    """
    sky = clip.sem.get("SKY", -999)
    stride = STRIDE if stride is None else int(stride)
    items, used = [], {}
    for cid in RIG:
        js = [j for j in clip.avail[cid] if j <= i]
        if not js:
            continue
        j = js[-1]
        if clip.t[i] - clip.t[j] > MAX_STALE_S:
            continue
        bgr = cv2.imread(str(clip.frame_file(cid, j)), cv2.IMREAD_COLOR)
        dcm = cv2.imread(str(clip.frame_file(cid, j, "_depth")), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(clip.frame_file(cid, j, "_sem")), cv2.IMREAD_UNCHANGED)
        if bgr is None or dcm is None or sem is None:
            continue
        far_m = float(clip.cams[cid]["far_m"])
        depth = F.recorded_depth_to_m(dcm, far_m)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cam = clip.source_pose(cid)
        keep = (sem != sky) & ~F.ego_body_mask(cam, depth)
        if mask_mode == "road":
            keep &= np.isin(sem, list(road))
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=stride, labels=sem)
        tf = None if j == i else F.stale_transform(clip.rot[i], clip.pos[i], clip.rot[j], clip.pos[j], clip.ref)
        sc = EWA.unproject_surfels(view, drop_flying_pixels=True)
        items.append((cid, sc, tf))
        used[cid] = int(i - j)
        if cache is not None:
            cache[cid] = (j, rgb, depth, sem == sky, far_m)
        if stats is not None:
            ok = keep & np.isfinite(depth) & (depth > 0)
            stats[cid] = float(depth[ok].max()) if ok.any() else 0.0
        if sky_out is not None:
            grid = np.zeros(sem.shape, bool)
            grid[::SKY_SAMPLE_STEP, ::SKY_SAMPLE_STEP] = True
            pick = grid & ((sem == sky) | ~np.isfinite(depth))
            if pick.any():
                sky_out.append((_sky_rays(cam, pick, tf), rgb[pick]))
    return EWA.merge_surfel_clouds(items), used


def warm_memory(clip: Clip, enh: Enhance, first: int, count: int, mask_mode: str, road: set[int],
                surfel_mode: str = "legacy", *, extended: bool = False) -> None:
    """Prime the memory with ticks first..first+count-1 (earlier frames, nothing rendered)."""
    if enh.memory is None:
        return
    end = first + count
    for k in range(max(0, first), min(len(clip.rows), end)):
        if surfel_mode == "ewa":
            cloud, _ = gather_ewa(clip, k, mask_mode, road)
        else:
            cloud, _ = gather(clip, k, mask_mode, road)
        if extended and k < end - MEMORY_WARMUP_TICKS:
            update_memory(enh, clip, k, cloud, ground_only=True)
        else:
            update_memory(enh, clip, k, cloud)


def future_track(clip: Clip, i: int) -> np.ndarray:
    ks = [k for k in range(i, len(clip.rows)) if clip.t[k] - clip.t[i] <= RIBBON_HORIZON_S]
    ground = np.array([0.0, 0.0, 0.0])  # car centreline on the ground (origin frame z = 0, wheels)
    w = np.stack([clip.to_world(ground[None, :], k)[0] for k in ks])
    tr = clip.to_origin(w, i)
    ahead = np.nonzero(tr[:, 1] >= NOSE_Y_M)[0]
    if ahead.size == 0:
        return np.empty((0, 3))
    first = ahead[0]
    # Start exactly at the nose: interpolate between the last behind-the-nose sample and the first ahead.
    if first > 0:
        a, b = tr[first - 1], tr[first]
        s = (NOSE_Y_M - a[1]) / max(b[1] - a[1], 1e-9)
        tr = np.vstack([a + s * (b - a), tr[first:]])
    else:
        tr = tr[first:]
    return tr


def project_ribbon(cam: CameraPose, track: np.ndarray, style: str, depth_m: np.ndarray | None = None):
    """Ribbon ground samples in the source camera image: (u, v, in-image mask, hidden mask).

    With the camera's own planar depth, a sample is *hidden* when something nearer stands in front of
    it in that view (a wall, a car): it is on the ground path but not visible there, so it is not
    scored against sem.
    """
    geo = F.ribbon_samples(track, width_m=float(F.RIBBON_STYLES[style]["width"]))
    if geo.shape[0] == 0:
        e = np.empty(0, int)
        return e, e, np.empty(0, bool), np.empty(0, bool)
    c = (geo - np.asarray(cam.pos)) @ cam.rotation_matrix().T
    ok = c[:, 2] > 0.1
    z = np.where(ok, c[:, 2], 1.0)
    u = np.floor(cam.cx + cam.fx * c[:, 0] / z).astype(int)
    v = np.floor(cam.cy - cam.fy * c[:, 1] / z).astype(int)
    ok &= (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    hidden = np.zeros(ok.shape, bool)
    if depth_m is not None:
        d = np.asarray(depth_m, np.float64)
        uu = np.clip(u, 0, cam.width - 1)
        # A pixel at a grazing angle spans many metres of ground, so compare against the farthest depth
        # in a +-2 row window: only a surface that is nearer over the whole window hides a sample.
        win = np.stack([d[np.clip(v + k, 0, cam.height - 1), uu] for k in range(-2, 3)])
        with np.errstate(invalid="ignore"):
            dd = np.where(np.isfinite(win).any(axis=0), np.nanmax(np.where(np.isfinite(win), win, -np.inf), axis=0), np.nan)
            hidden = ok & np.isfinite(dd) & (z > dd * 1.05 + 0.5)
    return u, v, ok, hidden


def ribbon_road_fraction(cam: CameraPose, track: np.ndarray, sem: np.ndarray, road: set[int], style: str = "green",
                         depth_m: np.ndarray | None = None):
    """(visible ribbon samples in the image, fraction on road-class sem pixels, samples hidden behind nearer surfaces)."""
    u, v, ok, hidden = project_ribbon(cam, track, style, depth_m)
    vis = ok & ~hidden
    n = int(vis.sum())
    if n == 0:
        return 0, float("nan"), int(hidden.sum())
    return n, float(np.isin(np.asarray(sem)[v[vis], u[vis]], list(road)).mean()), int(hidden.sum())


def draw_ribbon_overlay(img_rgb: np.ndarray, cam: CameraPose, track: np.ndarray, style: str = "green",
                        depth_m: np.ndarray | None = None) -> np.ndarray:
    """Paint the visible ribbon (opaque dots, blended 75%) into a source-camera RGB image, in place."""
    u, v, ok, hidden = project_ribbon(cam, track, style, depth_m)
    vis = ok & ~hidden
    layer = np.zeros(img_rgb.shape[:2], np.uint8)
    for uu, vv in zip(u[vis], v[vis]):
        cv2.circle(layer, (int(uu), int(vv)), 4, 255, -1)
    m = layer > 0
    color = np.asarray(F.RIBBON_STYLES[style]["fill"], np.float32)
    img_rgb[m] = np.clip(img_rgb[m].astype(np.float32) * 0.25 + color * 0.75, 0, 255).astype(np.uint8)
    return img_rgb


def hud(img: np.ndarray, lines_tl, line_tr, lines_bl) -> None:
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for y0, y1 in ((0, 14 + 22 * len(lines_tl)), (h - 22 - 20 * len(lines_bl), h)):
        band = img[y0:y1]
        band[:] = (band.astype(np.float32) * 0.35).astype(np.uint8)
    for k, t in enumerate(lines_tl):
        cv2.putText(img, t, (14, 26 + 22 * k), font, 0.55, (214, 238, 248), 1, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(line_tr, font, 0.6, 2)
    cv2.rectangle(img, (w - tw - 24, 8), (w - 8, 8 + th + 16), (60, 40, 20), -1)
    cv2.putText(img, line_tr, (w - tw - 16, 8 + th + 8), font, 0.6, (255, 210, 120), 2, cv2.LINE_AA)
    for k, t in enumerate(lines_bl):
        cv2.putText(img, t, (14, h - 14 - 20 * (len(lines_bl) - 1 - k)), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)  # Linux: KiB


def render_tick(clip: Clip, i: int, chase: CameraPose, ego_layer, mask_mode: str, road: set[int],
                ribbon_style: str, playback: float, enh: Enhance | None = None,
                stride: int | None = None, budget: int | None = None,
                surfel_mode: str = "legacy", smoother=None):
    """One preview frame: (RGB uint8 image, metrics dict). ``enh`` adds pass A, memory, sky and shadow.

    ``smoother`` (default None = exactly the old code path) is a gvd.rv_diffuse.hook.SmoothHook: it gets the final scene
    (before ribbon/ego/HUD overlays) and the observed/memory/unknown mask; on any failure it returns the raw frame."""
    t0 = time.time()
    stage_t = F.RENDER_STAGE_TIMER  # rv-render-speed: per-stage render_splats seconds of this tick (opt-in, report only)
    if stage_t is not None:
        stage_t.reset()
    use_ewa = surfel_mode == "ewa"
    # Depth cache feeds retexture AND free-space carving, so --no-retex must still fill it while memory is on.
    cache = {} if enh is not None and (enh.retex or enh.memory is not None) else None
    sky_out: list | None = [] if enh is not None and enh.sky else None
    pstats: dict = {}
    if use_ewa:
        cloud, used = gather_ewa(clip, i, mask_mode, road, stride=stride, cache=cache, sky_out=sky_out, stats=pstats)
        cloud, _ = EWA.regularize_ground_plane(cloud)
        pts = cloud.pts
        sc = EWA.render_ewa_surfels(cloud, chase)
        is_por_obs = EWA.project_porous_mask(cloud, chase)
    else:
        cloud, used = gather(clip, i, mask_mode, road, stride=stride, budget=budget, cache=cache, sky_out=sky_out, stats=pstats)
        pts = cloud.pts
        sc = F.render_splats(pts, cloud.cols, cloud.foot, chase, labels=cloud.labels)
        is_por_obs = None
    img = sc.rgb.copy()
    h, w = sc.observed.shape
    layers: dict = {}
    if enh is not None:
        obs = sc.observed
        n_retex = 0
        hole = np.zeros_like(obs)
        if enh.retex and obs.any():
            retex_cache = {cid: (v[0], v[1], v[2]) for cid, v in (cache or {}).items()} if use_ewa else cache
            vs, us, col, src = retexture(clip, i, chase, sc.depth_m, obs, sc.height_m, retex_cache)
            got = src >= 0
            if use_ewa and is_por_obs is not None:
                por_at = is_por_obs[vs, us]
                solid = got & (~por_at)
                img[vs[solid], us[solid]] = np.clip(np.rint(col[solid]), 0, 255).astype(np.uint8)
                pf = got & por_at
                if pf.any():
                    img[vs[pf], us[pf]] = np.clip(
                        np.rint(0.65 * img[vs[pf], us[pf]].astype(np.float32) + 0.35 * col[pf]), 0, 255
                    ).astype(np.uint8)
            else:
                img[vs[got], us[got]] = np.clip(np.rint(col[got]), 0, 255).astype(np.uint8)
            n_retex = int(got.sum())
            if enh.smooth_seams:
                src_map = np.full(obs.shape, -1, np.int8)
                src_map[vs, us] = src
                ground = obs & (sc.height_m < 0.6) & (sc.height_m > -1.0)
                img = level_wide_seam(img, src_map, ground, wide_index=RIG.index("wide"))
            img, hole = small_hole_fill(img, obs)
        taken = obs | hole
        taken_before_memory = taken.copy()
        pre_memory_img = img.copy()
        mem = np.zeros_like(obs)
        ages = np.empty(0)
        if enh.memory is not None and len(enh.memory) > 0:
            if use_ewa:
                fresh_cams = [
                    (clip.source_pose(cid), sd, sk, fm)
                    for cid, (j, _, sd, sk, fm) in (cache or {}).items()
                    if j == i
                ]
                EWA.carve_memory_strict_v2(enh.memory, lambda p: clip.to_origin(p, i), fresh_cams)
                mem_pts, mrgb, mfoot, age = memory_render_points(enh, clip, i)
                layer = EWA.render_memory_clean(
                    mem_pts, mrgb, mfoot, age, chase, taken, sc.depth_m
                )
            else:
                fresh_cams = [(clip.source_pose(cid), sd) for cid, (j, _, sd) in (cache or {}).items() if j == i]
                enh.memory.carve_dynamic(lambda p: clip.to_origin(p, i), fresh_cams)
                mem_pts, mrgb, mfoot, age = memory_render_points(enh, clip, i)
                layer = F.render_memory(mem_pts, mrgb, mfoot, age, chase, taken)
            img, mem = F.fill_unobserved(img, taken, layer)
            if mem.any():
                sm = cv2.bilateralFilter(img, d=9, sigmaColor=40, sigmaSpace=9)
                img[mem] = sm[mem]
                dist = cv2.distanceTransform((~taken).astype(np.uint8), cv2.DIST_L2, 3)
                seam = mem & (dist > 0) & (dist <= 6.0)
                if seam.any():
                    blur = cv2.GaussianBlur(img, (9, 9), 2.5)
                    blend_w = np.clip(1.0 - dist[seam] / 6.0, 0.0, 1.0) * 0.65
                    img[seam] = np.clip(np.rint(img[seam] * (1.0 - blend_w[:, None]) + blur[seam] * blend_w[:, None]), 0, 255).astype(np.uint8)
            ages = layer.label[mem].astype(np.float64) / 1000.0
            if enh.smooth_seams and mem.any():
                mem_ground = mem.copy()
                if layer.height_m is not None:
                    mem_ground &= (layer.height_m < 0.6) & (layer.height_m > -1.0)
                img, gaps = fill_near_memory_gaps(img, taken, mem_ground)
                mem = mem | gaps
                mem_ground |= gaps
                img = smooth_memory_ground(img, mem_ground, taken | mem_ground)
                img = smooth_near_ground_stairs(img, obs, sc.height_m, memory=mem_ground)
        if enh.smooth_seams and enh.sky:
            # Sky ownership follows the default (flag-OFF) memory, so the 15 s extension,
            # gap fill, and later bg_fill cannot replace pixels the default sky fill owns.
            mem_default = np.zeros_like(obs)
            if enh.memory is not None and len(enh.memory) > 0:
                d_pts, d_rgb, d_foot, d_age = default_window_memory_points(enh, clip, i)
                if use_ewa:
                    d_layer = EWA.render_memory_clean(
                        d_pts, d_rgb, d_foot, d_age, chase, taken_before_memory, sc.depth_m
                    )
                else:
                    d_layer = F.render_memory(d_pts, d_rgb, d_foot, d_age, chase, taken_before_memory)
                _, mem_default = F.fill_unobserved(pre_memory_img, taken_before_memory, d_layer)
            sky_ref = sky_owned_mask(taken_before_memory | mem_default, chase)
            steal = mem & sky_ref
            if steal.any():
                img[steal] = pre_memory_img[steal]
                mem = mem & ~steal
        taken = taken | mem
        skym = np.zeros_like(obs)
        sky_source = "off"
        if enh.sky:
            if sky_out:
                model = F.SkyModel.from_samples(np.concatenate([a for a, _ in sky_out]),
                                                np.concatenate([c for _, c in sky_out]))
            else:
                model = F.SkyModel.from_samples(np.empty((0, 3)), np.empty((0, 3), np.uint8))
            sky_source = model.source
            img, skym = F.sky_fill(img, taken, chase, model)
        taken = taken | skym
        bgf = np.zeros_like(obs)
        if use_ewa:
            img, bgf = EWA.bg_occlusion_fill(img, taken, obs, sc.depth_m)
            taken = taken | bgf
        shm = np.zeros_like(obs)
        if enh.shadow:
            g = obs & (sc.height_m < 0.3) & (sc.depth_m > 0) & (sc.depth_m < 40.0)
            ground = np.median(sc.rgb[g], axis=0) if g.sum() > 20 else np.array([70, 70, 72])
            img, shm = F.shadow_fill(img, taken, chase, ground)
        if enh.smooth_seams and skym.any():
            img = feather_sky_boundary(img, skym, valid=taken | shm)
        layers = {"observed": obs.copy(), "hole": hole, "memory": mem, "sky": skym, "bg_fill": bgf, "shadow": shm}
        enh.last = layers
        update_memory(enh, clip, i, cloud)  # after rendering: memory only ever holds earlier frames
    smooth_m = None
    if smoother is not None:
        from gvd.rv_diffuse.data import tri_from_masks  # lazy: viz-only; #361's mask path: observed VALID, memory and sky MEMORY (= tri_from_pair)

        tri = tri_from_masks(layers["observed"] if layers else sc.observed, layers["memory"] if layers else None, layers["sky"] if layers else None)
        # lock = layers {1 observed, 3 memory, 4 sky} (GVD ruling 9:24 AM CT); hole fill (2) and shadow (5) stay free for the model
        from gvd.rv_diffuse.lock import drawn_mask

        drawn = drawn_mask(layers=layers) if layers else np.asarray(sc.observed, bool)
        img = smoother.apply(img, tri, elapsed_s=time.time() - t0, lock=drawn)
        smooth_m = dict(smoother.last)
    tr = future_track(clip, i)
    rrgb, ralpha, rdepth = F.render_ribbon_layer(tr, chase, sc.depth_m, sc.observed, scene_height_m=sc.height_m,
                                                 style=ribbon_style)
    F.composite_ribbon(img, rrgb, ralpha)
    if ego_layer is not None:
        composite(img, ego_layer)
    core = rdepth > 0
    on_obs = core & sc.observed
    on_road = on_obs & np.isin(sc.label, list(road))
    dist = np.linalg.norm(pts[:, :2], axis=1) if pts.shape[0] else np.zeros(1)  # ground-plane xy distance from the ego
    ray = np.linalg.norm(pts, axis=1) if pts.shape[0] else np.zeros(1)  # 3D ray distance from the ego origin
    spd = float(clip.rows[i]["ego"]["speed_mps"])
    n_core = int(core.sum())
    m = {
        "i": i, "t_s": round(float(clip.t[i] - clip.t[0]), 3), "points": int(pts.shape[0]),
        "rendered_points": sc.point_count, "max_point_dist_m": round(float(dist.max()), 1),
        "max_point_dist_xy_m": round(float(dist.max()), 1), "max_ray_dist_m": round(float(ray.max()), 1),
        "max_planar_depth_m": round(max(pstats.values()) if pstats else 0.0, 2),
        "points_over_150m": int((dist > 150).sum()), "points_over_300m": int((dist > 300).sum()),
        "cams": used, "ribbon_core_px": n_core, "ribbon_on_observed_px": int(on_obs.sum()),
        "ribbon_unobserved_frac": round(1.0 - float(on_obs.sum()) / max(n_core, 1), 4) if n_core else 0.0,
        "ribbon_on_road_frac_of_observed": round(float(on_road.sum()) / max(int(on_obs.sum()), 1), 4),
        "ribbon_len_m": round(float(np.sum(np.linalg.norm(np.diff(tr[:, :2], axis=0), axis=1))) if len(tr) > 1 else 0.0, 1),
        "rgb_finite": bool(np.isfinite(sc.depth_m).all()), "speed_mps": round(spd, 2),
        "style": STYLE, "ribbon_style": ribbon_style, **({"surfel_mode": surfel_mode} if surfel_mode != "legacy" else {}), "render_s": None,
    }
    fill_line = ""
    if enh is not None:
        touched = layers["hole"] | layers["memory"] | layers["sky"] | layers["bg_fill"] | layers["shadow"]
        n_obs = int(layers["observed"].sum())
        n_mem = int(layers["memory"].sum())
        m.update({
            "px_total": h * w, "px_observed": n_obs, "px_retex": n_retex, "px_hole": int(layers["hole"].sum()),
            "px_memory": n_mem, "px_sky": int(layers["sky"].sum()), **({"px_bg_fill": int(layers["bg_fill"].sum())} if surfel_mode != "legacy" else {}), "px_shadow": int(layers["shadow"].sum()),
            "px_unfilled": int((~(layers["observed"] | touched)).sum()),
            "memory_pct_of_pixels": round(100.0 * n_mem / (h * w), 3),
            "memory_pct_of_unobserved": round(100.0 * n_mem / max(h * w - n_obs, 1), 3),
            "memory_age_max_s": round(float(ages.max()), 3) if ages.size else 0.0,
            "memory_age_median_s": round(float(np.median(ages)), 3) if ages.size else 0.0,
            "memory_voxels": len(enh.memory) if enh.memory is not None else 0,
            "sky_source": sky_source, "peak_rss_mb": _peak_rss_mb(),
            "box_load_1min": round(os.getloadavg()[0], 2),
        })
        fill_line = (f"   fill: memory {m['memory_pct_of_pixels']:.1f}% (max age {m['memory_age_max_s']:.1f} s)"
                     f"  sky {100.0 * m['px_sky'] / (h * w):.1f}%  shadow {100.0 * m['px_shadow'] / (h * w):.1f}%")
    if smooth_m is not None:
        m["rv_smooth"] = smooth_m
    hud(
        img,
        [f"REALITY VIEW  far chase {FAR_CHASE_POS_M} m  pitch {FAR_CHASE_PITCH_DEG:g}  vfov {FAR_CHASE_FOV_V_DEG:g}",
         f"{spd * 2.23694:4.0f} mph   {clip.dir.name}  tick {i}"],
        "GT DEPTH PREVIEW (sim depth) - offline, not live",
        [f"{len(used)} cams  {pts.shape[0]:,} pts  farthest {m['max_ray_dist_m']:.0f} m ray / {m['max_planar_depth_m']:.0f} m planar  >150 m: {m['points_over_150m']:,}  no distance limit  mask: {'road only' if mask_mode == 'road' else 'all but sky'}",
         f"ribbon = recorded future ego path (next {RIBBON_HORIZON_S:g} s), not a planner   playback x{playback:.1f}{fill_line}"],
    )
    m["render_s"] = round(time.time() - t0, 2)
    if stage_t is not None:
        m["render_stage_s"] = {k: round(v, 4) for k, v in stage_t.stages.items()}
    return img, m


def ribbon_check_image(clip: Clip, i: int, road: set[int], style: str):
    """Ribbon painted into the fresh windshield cams + per-cam road-class fraction (vs sim sem)."""
    tr = future_track(clip, i)
    panels, fr = [], {}
    for cid in ("narrow", "main", "wide"):
        if i not in clip.avail[cid]:
            continue
        cam = clip.source_pose(cid)
        sem = cv2.imread(str(clip.frame_file(cid, i, "_sem")), cv2.IMREAD_UNCHANGED)
        depth = F.recorded_depth_to_m(cv2.imread(str(clip.frame_file(cid, i, "_depth")), cv2.IMREAD_UNCHANGED),
                                      clip.cams[cid]["far_m"])
        n, frac, n_hid = ribbon_road_fraction(cam, tr, sem, road, style, depth)
        fr[cid] = {"visible_samples": n, "hidden_behind_nearer_surface": n_hid,
                   "on_road_frac_of_visible": None if n == 0 else round(frac, 4)}
        rgb = cv2.cvtColor(cv2.imread(str(clip.frame_file(cid, i)), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        draw_ribbon_overlay(rgb, cam, tr, style, depth)
        cv2.putText(rgb, f"{cid} tick {i}: visible ribbon on road {fr[cid]['on_road_frac_of_visible']} (n={n}, hidden {n_hid})",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(rgb)
    if not panels:
        return None, fr
    hmax = max(p.shape[0] for p in panels)
    panels = [np.pad(p, ((0, hmax - p.shape[0]), (0, 0), (0, 0))) for p in panels]
    return np.hstack(panels), fr


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--stills", default="0", help="recorded-tick offsets from --start that are always rendered and saved as stills")
    ap.add_argument("--mask", choices=("all", "road"), default="all")
    ap.add_argument("--ribbon", choices=tuple(F.RIBBON_STYLES), default=F.DEFAULT_RIBBON_STYLE)
    ap.add_argument("--ribbon-check", action="store_true", help="write ribbon-in-source-cam overlays for the stills")
    ap.add_argument("--fps", type=float, default=None,
                    help="MP4 playback rate in video frames per second (default: --target-fps). The rate is in RECORDED "
                         "time, not wall time, and is not real time: with --target-fps 2 the selected ticks average about "
                         "2.9 output frames per recorded second, so on this box the MP4 plays at about x0.69 (clip_026) / "
                         "x0.76 (clip_015) of recorded speed (metrics.json playback_x)")
    ap.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS,
                    help="output frames per RECORDED second (renders every Nth recorded frame; the memory ingests all; "
                         f"never below {MIN_OUTPUT_FPS:g})")
    ap.add_argument("--width", type=int, default=960, help="output frame width (not the input density)")
    ap.add_argument("--height", type=int, default=540, help="output frame height")
    ap.add_argument("--stride", type=int, default=STRIDE, help="input pixel stride per camera (1 = every pixel)")
    ap.add_argument("--point-budget", type=int, default=POINT_BUDGET,
                    help="OPT-IN level-of-detail cut: uniform per-point thinning above this many merged points "
                         "(never by distance). Default: off, every valid pixel is kept")
    ap.add_argument("--memory-warmup", type=int, default=MEMORY_WARMUP_TICKS,
                    help="earlier ticks that prime the world memory before --start (default: 12, or the previous "
                         "15 s with --smooth-seams)")
    ap.add_argument("--smooth-seams", action="store_true",
                    help="OPT-IN: soften near-car wide-camera, 15 s memory, and sky boundaries")
    ap.add_argument("--no-retex", action="store_true", help="skip pass A (re-texture + <= 9 px hole fill)")
    ap.add_argument("--no-memory", action="store_true", help="skip the world-anchored memory fill")
    ap.add_argument("--no-sky", action="store_true", help="skip the sky fill")
    ap.add_argument("--no-shadow", action="store_true", help="skip the plain shadow fallback")
    ap.add_argument("--legacy", action="store_true", help="plain splats only (the 723a440-era look), for before/after")
    ap.add_argument("--surfel-mode", choices=("legacy", "ewa"), default="legacy", help="splat/surfel pipeline: legacy (default) or ewa (anisotropic 2D Gaussian surfels)")
    ap.add_argument("--rv-smooth", choices=("off", "sdxs", "lcm"), default="off",
                    help="diffusion smoother on the RV scene before the overlays (default off = byte-identical output). sdxs = "
                         "sdxs-512-dreamshaper, lcm = sd15-inpaint-lcm fallback; needs the optional diffusers extra and weights "
                         "already on disk (never downloads); any failure falls back to the raw frame with one log line")
    ap.add_argument("--rv-smooth-steps", type=int, default=1, choices=(1, 2, 3, 4), help="denoise steps per frame (default 1)")
    ap.add_argument("--rv-smooth-budget-s", type=float, default=0.0,
                    help="per-frame time budget in s: skip smoothing when elapsed + predicted cost exceeds it (0 = no budget)")
    ap.add_argument("--rv-smooth-weights", default=None,
                    help="weights root (default: gvd-data/rv_diffuse/weights via GVD_RV_DIFFUSE_WEIGHTS / the model default)")
    a = ap.parse_args(argv)
    raw = sys.argv[1:] if argv is None else list(argv)
    # argparse accepts unambiguous long-option prefixes.
    a.memory_warmup_explicit = any(
        len(x.split("=", 1)[0]) >= len("--memory-w") and "--memory-warmup".startswith(x.split("=", 1)[0])
        for x in raw
    )
    return a


def select_ticks(t, start: int, end: int, target_fps: float = DEFAULT_TARGET_FPS,
                 floor_fps: float = MIN_OUTPUT_FPS, force=()) -> list[int]:
    """Recorded ticks to render, in [start, end): every Nth frame so that output runs at ``target_fps``.

    Cadence is in recorded time, not wall time. The output rate is >= ``target_fps`` (every Nth recorded frame, N the
    largest that keeps the gap within the interval). A target below ``floor_fps`` is clamped to it, so the output keeps
    at least one frame per recorded second (provided the recording itself has a tick at least that often).
    ``force`` ticks are always rendered. The memory ingests every tick regardless (see ``main``).
    """
    if not (target_fps > 0 and floor_fps > 0):
        raise ValueError("target_fps and floor_fps must be positive")
    interval = min(1.0 / target_fps, 1.0 / floor_fps)
    forced = {int(k) for k in force}
    sel = [start]
    last = start
    for k in range(start + 1, end):
        # take the LAST tick that is still within the interval of the previous output frame, so the output
        # rate is >= the target (every Nth recorded frame with N = floor(tick rate / target))
        due = t[k] - t[last] >= interval - 1e-9
        late = k + 1 < end and t[k + 1] - t[last] > interval + 1e-9
        if due or late or k in forced:
            sel.append(k)
            last = k
    return sel


def recorded_span_s(t, start: int, end: int) -> float:
    """Recorded seconds covered by the ticks [start, end): last minus first tick. A single-tick window (a still, e.g.
    the legacy before render) has no span of its own, so it covers one recorded tick interval (to the next tick, or
    from the previous one at the end of the clip) instead of 0, which made the HUD read "playback x0.0"."""
    t = np.asarray(t, np.float64)
    if end - start >= 2:
        return float(t[end - 1] - t[start])
    if start + 1 < t.shape[0]:
        return float(t[start + 1] - t[start])
    if start - 1 >= 0:
        return float(t[start] - t[start - 1])
    return 0.0


def output_fps(t, sel: list[int]) -> float:
    """Worst-case output rate in frames per recorded second (1 / the longest gap between output frames)."""
    if len(sel) < 2:
        return float("inf")
    return float(1.0 / max(np.diff(np.asarray(t, np.float64)[sel])))


def _median(xs):
    return float(np.median(xs)) if len(xs) else 0.0


def summarize(a, clip: Clip, metrics: list[dict], load_start: float, load_end: float, enh: Enhance | None,
              cadence: dict | None = None) -> dict:
    """Per-run summary.json: points, density, layer tags (count and %), memory age, RSS, timing with box load."""
    f = metrics
    s = {
        "clip": clip.dir.name, "frames": len(f), "start": a.start, "width": a.width, "height": a.height,
        "stride": a.stride, "point_budget": a.point_budget, "style": STYLE, "ribbon_style": a.ribbon,
        "points_median": int(_median([m["points"] for m in f])), "points_max": max(m["points"] for m in f),
        "farthest_ray_dist_m": max(m["max_ray_dist_m"] for m in f),
        "farthest_planar_depth_m": max(m["max_planar_depth_m"] for m in f),
        "farthest_xy_dist_m": max(m["max_point_dist_xy_m"] for m in f),
        "distance_labels": "ray = 3D distance from the ego origin; planar = camera depth along the optical axis; xy = ground-plane distance",
        "over150_median": int(_median([m["points_over_150m"] for m in f])),
        "min_cams": min(len(m["cams"]) for m in f),
        "render_s_median": _median([m["render_s"] for m in f]),
        "timing_note": "box timing is contaminated when load is high; see box_load",
        "box_load_1min_start": round(load_start, 2), "box_load_1min_end": round(load_end, 2),
        "box_load_1min_median_per_frame": _median([m.get("box_load_1min", 0.0) for m in f]),
        "peak_rss_mb": _peak_rss_mb(),
    }
    if cadence is not None:
        s.update(cadence)
        wall = [m["wall_s"] for m in f if "wall_s" in m]
        s["wall_s_per_frame_median"] = _median(wall)
        s["achieved_fps_wall"] = round(len(f) / max(cadence["wall_total_s"], 1e-9), 4)
        s["realtime_factor_wall"] = round((clip.t[f[-1]["i"]] - clip.t[f[0]["i"]]) / max(cadence["wall_total_s"], 1e-9), 4)
        s["fps_note"] = ("cadence is per RECORDED second; achieved_fps_wall is measured on this box CPU at the stated load, "
                         "so it is contaminated when the load is high")
    if enh is not None and "px_total" in f[0]:
        tot = f[0]["px_total"]
        for key in ("observed", "retex", "hole", "memory", "sky", "shadow", "unfilled"):
            v = [m[f"px_{key}"] for m in f]
            s[f"{key}_px_total"] = int(sum(v))
            s[f"{key}_px_median"] = int(_median(v))
            s[f"{key}_pct_of_pixels_median"] = round(100.0 * _median(v) / tot, 3)
        s["memory_filled_px_total"] = s["memory_px_total"]
        s["memory_pct_of_pixels_median"] = round(_median([m["memory_pct_of_pixels"] for m in f]), 3)
        s["memory_pct_of_pixels_max"] = max(m["memory_pct_of_pixels"] for m in f)
        s["memory_pct_of_unobserved_median"] = round(_median([m["memory_pct_of_unobserved"] for m in f]), 3)
        s["memory_age_max_s"] = max(m["memory_age_max_s"] for m in f)
        s["memory_age_median_s"] = round(_median([m["memory_age_median_s"] for m in f if m["px_memory"]]), 3)
        s["memory_max_age_allowed_s"] = enh.memory.max_age_s if enh.memory is not None else None
        s["memory_voxels_max"] = max(m["memory_voxels"] for m in f)
        s["sky_source"] = sorted({m["sky_source"] for m in f})
        s["layer_order"] = "fresh splats > pass A re-texture > <=9 px hole fill > memory > sky > shadow; unfilled stays unfilled"
    return s


def main(argv=None) -> None:
    a = parse_args(argv)
    clip = Clip(Path(a.clip))
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    chase = make_chase(a.width, a.height)
    mesh = load_ego_mesh()
    ego_layer = render_ego_layer(mesh, chase) if mesh is not None else None
    road = road_classes(clip.sem)
    enh = None if a.legacy else make_enhance(clip, retex=not a.no_retex, memory=not a.no_memory, sky=not a.no_sky,
                                             shadow=not a.no_shadow, smooth_seams=a.smooth_seams)
    if enh is not None and enh.smooth_seams:
        ref_warmup = int(a.memory_warmup)
        enh.default_memory_first = max(0, int(a.start) - ref_warmup)
    if enh is not None and enh.smooth_seams and enh.memory is not None and not a.memory_warmup_explicit:
        a.memory_warmup = seam_memory_warmup_ticks(clip, enh, a.start)
    smoother = None
    if a.rv_smooth != "off":
        from gvd.rv_diffuse.hook import make_hook  # lazy: only when the flag is on

        smoother = make_hook(a.rv_smooth, steps=a.rv_smooth_steps, budget_s=a.rv_smooth_budget_s, weights_root=a.rv_smooth_weights)
        smoother.warm()  # loads now; a failure is logged once and every frame is then raw
    load_start = os.getloadavg()[0]
    if enh is not None and enh.memory is not None:
        warm_memory(clip, enh, a.start - a.memory_warmup, a.memory_warmup, a.mask, road, surfel_mode=a.surfel_mode,
                    extended=enh.smooth_seams)
    if a.fps is None:
        a.fps = a.target_fps
    stills = {int(s) for s in a.stills.split(",") if s.strip()}
    end = min(len(clip.rows), a.start + a.frames)
    drive_s = recorded_span_s(clip.t, a.start, end)
    still_ticks = {a.start + k for k in stills}
    sel = select_ticks(clip.t, a.start, end, a.target_fps, force=still_ticks)
    selset = set(sel)
    playback = drive_s / max(len(sel) / a.fps, 1e-9)
    metrics, checks = [], {}
    ingested = 0
    pending_ingest_s = 0.0
    wall0 = time.time()
    for i in range(a.start, end):
        if i not in selset:
            # not rendered, but the world memory still ingests this recorded frame
            if enh is not None and enh.memory is not None:
                t_in = time.time()
                cloud, _ = gather_ewa(clip, i, a.mask, road, stride=a.stride) if a.surfel_mode == "ewa" else gather(clip, i, a.mask, road, stride=a.stride, budget=a.point_budget)
                update_memory(enh, clip, i, cloud)
                pending_ingest_s += time.time() - t_in
                ingested += 1
            continue
        n = len(metrics)
        t_f = time.time()
        img, m = render_tick(clip, i, chase, ego_layer, a.mask, road, a.ribbon, playback, enh=enh,
                             stride=a.stride, budget=a.point_budget, surfel_mode=a.surfel_mode, smoother=smoother)
        if enh is not None and enh.memory is not None:
            ingested += 1
        m["ingest_s_before"] = round(pending_ingest_s, 2)
        m["wall_s"] = round(time.time() - t_f + pending_ingest_s, 2)
        pending_ingest_s = 0.0
        cv2.imwrite(str(out / "frames" / f"{n:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if (i - a.start) in stills:
            cv2.imwrite(str(out / f"still_tick{i:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if a.ribbon_check:
                panel, fr = ribbon_check_image(clip, i, road, a.ribbon)
                if panel is not None:
                    cv2.imwrite(str(out / f"ribbon_check_tick{i:05d}.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                checks[str(i)] = fr
        metrics.append(m)
        print(json.dumps(m), flush=True)
    cadence = {
        "target_fps": a.target_fps, "min_output_fps_floor": MIN_OUTPUT_FPS, "recorded_ticks_in_window": end - a.start,
        "output_frames": len(sel), "ticks_ingested_into_memory": ingested,
        "min_output_fps_recorded": round(output_fps(clip.t, sel), 4),
        "max_gap_recorded_s": round(float(np.diff(clip.t[sel]).max()), 4) if len(sel) > 1 else 0.0,
        "wall_total_s": round(time.time() - wall0, 2),
    }
    extra = {} if smoother is None else {"rv_smooth": {"mode": smoother.mode, "steps": smoother.steps, "budget_s": smoother.budget_s,
                                                       "weights": smoother.weights_root, **smoother.stats}}
    (out / "metrics.json").write_text(json.dumps({**extra,
        "clip": str(clip.dir), "start": a.start, "end": end - 1, "mask": a.mask, "style": STYLE,
        "ribbon_style": a.ribbon, "fps": a.fps, "target_fps": a.target_fps, "cadence": cadence, "stride": a.stride, "point_budget": a.point_budget,
        "width": a.width, "height": a.height, "legacy": bool(a.legacy), **({"surfel_mode": a.surfel_mode} if a.surfel_mode != "legacy" else {}),
        "layers": None if enh is None else {"retex": enh.retex, "memory": enh.memory is not None, "sky": enh.sky,
                                            "shadow": enh.shadow, "memory_warmup_ticks": a.memory_warmup},
        "drive_s": round(float(drive_s), 2), "playback_x": round(playback, 2), "ref_in_origin_m": clip.ref.tolist(),
        "ref_source": clip.ref_src, "chase": {"pos": FAR_CHASE_POS_M, "pitch": FAR_CHASE_PITCH_DEG, "vfov": FAR_CHASE_FOV_V_DEG,
                                              "far_m": chase.far_m},
        "ribbon_vs_sem_in_source_cams": checks, "frames": metrics}, indent=1))
    (out / "summary.json").write_text(json.dumps(summarize(a, clip, metrics, load_start, os.getloadavg()[0], enh, cadence), indent=1))
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(out / "frames" / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "rv_far.mp4")], check=True)
        print("wrote", out / "rv_far.mp4")
    else:
        print("ffmpeg not found: MP4 skipped (frames/*.png and metrics are written)")


if __name__ == "__main__":
    main()
