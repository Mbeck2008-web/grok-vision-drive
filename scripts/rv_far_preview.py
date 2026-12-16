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
import functools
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
from python.viz import rv_bev_densify as DZ  # noqa: E402
from python.viz import rv_far_depth as RFD  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz import rv_smear as RS  # noqa: E402
from python.viz import rv_smear_c as RSC  # noqa: E402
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
MAX_CAP_AGE_S = 2.0  # rv-splats (cap_pose only): a frame captured more than this long before the tick is dropped (not drawn torn)
VEHICLE_CLASSES = ("CAR", "TRUCK", "TRUCK_TRAILERS")
# rv-3d-densify (--bev-densify, opt-in): ground = road classes + these terrain classes; dynamic = VEHICLE_CLASSES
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
    def __init__(self, clip: Path, far_at_cap: bool = False):
        self.dir = Path(clip)
        # opt-in (--far-at-cap): a NON-sky pixel at the sensor's no-return value is drawn at the sensor far range
        # (rv_far_depth.depth_cap_m) instead of being dropped; default OFF = output identical to main
        self.far_at_cap = bool(far_at_cap)
        self.held_out = None  # rv-3d-densify: --held-out CAM: that camera is skipped in gather(), so no render, memory, warm-up, retexture or sky sample ever sees it
        self.bev_memory = None  # rv-3d-densify: DZ.BevMemory, created on first use when bev_densify is on
        self.bev_densify = False  # rv-3d-densify: --bev-densify (opt-in); off = output byte-identical to before
        self.smear_cap_px = None  # rv-smear A': --smear-cap-px N, off-ground splats at most N px wide (default off = unchanged)
        self.smear_edge = None  # rv-smear B: --smear-edge shrink, depth-edge points drawn as 1 px dots (default off = unchanged)
        self.smear_ellipse = False  # rv-smear C1: --smear-ellipse, normal-oriented elliptical splats (default off = unchanged)
        self.smear_softz = False  # rv-smear C2': --smear-softz (flag name kept from the prereg), nearest-plane-wins colour blend, no rejection (default off = unchanged)
        self.splat_px = None  # rv-splats: --splat-px (far path only): round splats of this minimum diameter instead of dots / rectangles
        clip = self.dir
        self.rows = [json.loads(line) for line in (clip / "state.jsonl").open()]
        if [r["i"] for r in self.rows] != list(range(len(self.rows))):
            raise ValueError("state.jsonl rows are not 0..N-1 in order")
        self.cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text())["cameras"]}
        model = ego_model_from_collect(json.loads((clip / "collect.json").read_text()))
        jb = ROOT / "tests" / "fixtures" / "vehicles" / f"{model}_refnodes.jbeam"
        self.ref, self.ref_src = ref_in_origin_frame_m(model, jbeam=jb)
        self.ref = np.asarray(self.ref, np.float64)
        self.t = np.array([r["t"] for r in self.rows])
        self.pos = np.array([r["ego"]["pos"] for r in self.rows], np.float64)
        self.rot = np.stack([ego_rot(r["ego"]["dir"], r["ego"]["up"]) for r in self.rows])
        self.avail = {c: [] for c in RIG}
        for r in self.rows:
            for c in RIG:
                if c in (r.get("cams") or {}) and f"{c}_depth" in r["cams"]:
                    self.avail[c].append(r["i"])
        self.sem = sem_ids(clip)
        # rv-splats: a ``cap_how == "repeat"`` frame (repeaters, rear) stored at row j was captured 0.5 - 1.3 s BEFORE row j; its pixels are old but
        # row j's ego pose was used for them. With cap_pose the frame is unprojected with the pose interpolated at row j's time minus its lag
        # behind the front cams of that row (see cap_lag_s).
        self.dirs = np.array([r["ego"]["dir"] for r in self.rows], np.float64)
        self.ups = np.array([r["ego"]["up"] for r in self.rows], np.float64)
        try:
            self.pcs = np.array([0.5 * (r["ego"]["pc_before"] + r["ego"]["pc_after"]) for r in self.rows], np.float64)
        except (KeyError, TypeError):
            self.pcs = None
        self.cap_pose = bool(far_at_cap) and self.pcs is not None and bool((np.diff(self.pcs) > 0).all())

    # origin frame of tick i <-> world
    def to_world(self, pts, i):
        return (pts - self.ref) @ self.rot[i] + self.pos[i]

    def to_origin(self, pts, i):
        return (pts - self.pos[i]) @ self.rot[i].T + self.ref

    def cap_lag_s(self, cid: str, j: int):
        """How much older the frame stored at row j is than the front cams stored in the same row (``cap_est`` difference), or None.
        0 for a frame captured with them; 0.5 - 0.9 s for a ``cap_how == "repeat"`` frame (repeaters, rear). Only this DIFFERENCE is used:
        ``cap_est`` is on the perf clock and sits a variable 0.1 - 0.25 s before the row's pose time, so putting a frame at its raw
        ``cap_est`` mis-places even the frames captured with the front cams (measured: pillarR-wide seam 1 % -> 6 % at c017 t240)."""
        rows = self.rows[j].get("cams", {})
        e = rows.get(cid)
        ref = next((rows[c] for c in ("main", "narrow", "wide") if isinstance(rows.get(c), dict) and isinstance(rows[c].get("cap_est"), (int, float))), None)
        if not isinstance(e, dict) or ref is None or not isinstance(e.get("cap_est"), (int, float)):
            return None
        lag = float(ref["cap_est"]) - float(e["cap_est"])
        return lag if np.isfinite(lag) else None

    def pose_at_pc(self, pc: float):
        """Ego (rot, pos) interpolated at pose-clock time ``pc`` (ego pc_before / pc_after mean; clamped to the recording)."""
        t = self.pcs
        k = int(np.clip(np.searchsorted(t, pc) - 1, 0, len(t) - 2))
        a = float(np.clip((pc - t[k]) / (t[k + 1] - t[k]), 0.0, 1.0))
        d = (1 - a) * self.dirs[k] + a * self.dirs[k + 1]
        u = (1 - a) * self.ups[k] + a * self.ups[k + 1]
        return ego_rot(d, u), (1 - a) * self.pos[k] + a * self.pos[k + 1]

    def cam_pose(self, cid: str, j: int):
        """Ego (rot, pos) at which the frame stored at row j was captured: row j's pose minus the frame's lag behind the front cams
        (``cap_pose`` only; otherwise, or without cap_est, row j's pose)."""
        lag = self.cap_lag_s(cid, j) if self.cap_pose else None
        return (self.rot[j], self.pos[j]) if lag is None else self.pose_at_pc(float(self.pcs[j]) - lag)

    def cap_age_s(self, cid: str, i: int, j: int) -> float | None:
        """Age of the frame stored at row j at tick i (pose clock), or None."""
        lag = self.cap_lag_s(cid, j) if self.cap_pose else None
        return None if lag is None else float(self.pcs[i] - self.pcs[j]) + lag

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
           stats: dict | None = None, nbr_out: list | None = None, edge_out: list | None = None,
           normal_out: list | None = None):
    """All 8 cameras (latest frame <= tick i) -> (MergedCloud, {cam: lag in ticks}).

    ``cache`` receives ``{cam: (frame tick, RGB, planar depth m)}`` for re-texturing; ``sky_out`` receives
    ``(ray dirs, RGB)`` of the cameras' own sky pixels (sky class or sensor no-return).
    rv-smear: ``edge_out`` receives the (N,) depth-edge mask of the returned cloud (rv_smear.depth_edge_mask on the source-grid neighbours).
    rv-smear C: ``normal_out`` receives (normals (N, 3), ok (N,)) of the returned cloud (rv_smear_c.grid_normals, same centres / neighbours).
    """
    sky = clip.sem.get("SKY", -999)
    stride = STRIDE if stride is None else int(stride)
    items, used = [], {}
    for cid in RIG:
        if cid == getattr(clip, "held_out", None):
            continue  # held out: never fused, never remembered (gather feeds the render, update_memory and warm_memory alike)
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
        if clip.far_at_cap:
            cam_far = clip.cams[cid]["far_m"]
            no_return = (dcm >= min(65535, int(round(float(cam_far) * 100.0)))) & (dcm > 0)
            depth, _ = RFD.far_to_cap(depth, no_return, sem == sky, RFD.depth_cap_m(cam_far),
                                      RFD.ground_range_cap(clip.source_pose(cid)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        keep = sem != sky
        if mask_mode == "road":
            keep &= np.isin(sem, list(road))
        cam = clip.source_pose(cid)
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=stride, labels=sem)
        age = clip.cap_age_s(cid, i, j)
        if age is not None and age > MAX_CAP_AGE_S:
            continue  # rv-splats: too old to place by its capture-time pose: dropped, never drawn torn
        rj, pj = clip.cam_pose(cid, j)
        tf = None if (j == i and not clip.cap_pose) else F.stale_transform(clip.rot[i], clip.pos[i], rj, pj, clip.ref)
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
    cloud = F.merge_cameras(items, POINT_BUDGET if budget is None else int(budget))
    if edge_out is not None:  # rv-smear B (opt-in): source-grid depth edges of the merged cloud
        if (POINT_BUDGET if budget is None else budget) is not None:
            raise ValueError("rv-smear depth edges need the unthinned cloud (no --point-budget)")
        order = {c: k for k, c in enumerate(F.RV_FAR_RIG)}
        centres = {order[cid]: (np.asarray(view.cam.pos, np.float64) if tf is None else F.rigid(np.asarray(view.cam.pos, np.float64)[None, :], *tf)[0])
                   for cid, view, tf in items}
        nb = RFD.merged_neighbours(items) if cloud.pts.shape[0] else np.empty((0, 4), np.int32)
        edge_out.append(RS.depth_edge_mask(cloud.pts, cloud.cam_index, nb, centres))
    if normal_out is not None:  # rv-smear C (opt-in): source-grid surface normals of the merged cloud
        if (POINT_BUDGET if budget is None else budget) is not None:
            raise ValueError("rv-smear C normals need the unthinned cloud (no --point-budget)")
        order = {c: k for k, c in enumerate(F.RV_FAR_RIG)}
        centres = {order[cid]: (np.asarray(view.cam.pos, np.float64) if tf is None else F.rigid(np.asarray(view.cam.pos, np.float64)[None, :], *tf)[0])
                   for cid, view, tf in items}
        nb = RFD.merged_neighbours(items) if cloud.pts.shape[0] else np.empty((0, 4), np.int32)
        normal_out.append(RSC.grid_normals(cloud.pts, nb, cloud.cam_index, centres))
    if nbr_out is not None and clip.far_at_cap and (POINT_BUDGET if budget is None else budget) is None and cloud.pts.shape[0]:
        nb = RFD.merged_neighbours(items)  # v5: source-grid neighbours of the merged cloud (only when nothing was thinned)
        if nb.shape[0] == cloud.pts.shape[0]:
            nbr_out.append(nb)
    return cloud, used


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
        if clip.cap_pose:
            rj, pos_j = clip.cam_pose(cid, j)
            pj = (pw - pos_j) @ rj.T + clip.ref
        else:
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


def make_enhance(clip: Clip, *, retex: bool = True, memory: bool = True, sky: bool = True,
                 shadow: bool = True) -> Enhance:
    veh = frozenset(clip.sem[n] for n in VEHICLE_CLASSES if n in clip.sem)
    return Enhance(retex=retex, sky=sky, shadow=shadow, memory=F.WorldMemory() if memory else None, vehicle_ids=veh)


def bev_ingest_tick(clip: Clip, i: int, mask_mode: str, road: set[int], stride=None, budget=None) -> None:
    """BEV memory ingest of recorded tick i, independent of the image-space memory (so --no-memory / --legacy do not starve it)."""
    cloud, _ = gather(clip, i, mask_mode, road, stride=stride, budget=budget)
    bev_ingest(clip, i, cloud)


def update_memory(enh: Enhance, clip: Clip, i: int, cloud: F.MergedCloud) -> None:
    """Store this tick's points in world coordinates; GT vehicle-labelled points (and their margin) are not."""
    if getattr(clip, "bev_densify", False):
        bev_ingest(clip, i, cloud)  # every ingested tick, warm-up included, goes through gather(): held-out cam absent
    if enh.memory is None or cloud.pts.shape[0] == 0:
        return
    veh = np.isin(cloud.labels, list(enh.vehicle_ids)) if enh.vehicle_ids else None
    enh.memory.add(clip.to_world(cloud.pts, i), cloud.cols, cloud.foot, float(clip.t[i]), vehicle=veh)


def warm_memory(clip: Clip, enh: Enhance, first: int, count: int, mask_mode: str, road: set[int]) -> None:
    """Prime the memory with ticks first..first+count-1 (earlier frames, nothing rendered)."""
    if enh.memory is None and not getattr(clip, "bev_densify", False):
        return
    for k in range(max(0, first), min(len(clip.rows), first + count)):
        cloud, _ = gather(clip, k, mask_mode, road)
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


def bev_ids(clip: Clip) -> tuple[set, set]:
    """(ground ids, dynamic ids) of the clip's sem classes for the BEV (prereg addendum 1 s3)."""
    ground = road_classes(clip.sem) | {clip.sem[n] for n in BEV_TERRAIN_CLASSES if n in clip.sem}
    dynamic = {clip.sem[n] for n in VEHICLE_CLASSES if n in clip.sem}
    return ground, dynamic


def world_of(clip: Clip, pts: np.ndarray, i: int) -> np.ndarray:
    """clip.to_world(pts, i), computed once per (tick, point values): the same tick's densify and BEV-memory ingest share it.
    A hit needs the very same values (np.array_equal against a private copy), so an array edited in place or a different cloud never
    returns a stale result; the arithmetic is the unchanged clip.to_world, so the output is byte-identical to recomputing."""
    c = getattr(clip, "_world_cache", None)
    if c is not None and c[0] == i and c[1].shape == pts.shape and np.array_equal(c[1], pts):
        return c[2]
    w = clip.to_world(pts, i)
    clip._world_cache = (i, np.array(pts, copy=True), w)
    return w


def bev_ingest(clip: Clip, i: int, cloud: F.MergedCloud) -> None:
    """Remember this tick's camera points (static only) in the BEV memory; the held-out cam is already absent from the cloud."""
    if clip.bev_memory is None:
        clip.bev_memory = DZ.BevMemory()
    if cloud.pts.shape[0] == 0:
        return
    _g, dynamic = bev_ids(clip)
    ho = None if clip.held_out is None else RIG.index(clip.held_out)
    clip.bev_memory.ingest(world_of(clip, cloud.pts, i), cloud.cols, cloud.labels, cloud.cam_index, float(clip.t[i]),
                           dynamic_ids=dynamic, held_out_source=ho)


def bev_densify_cloud(clip: Clip, i: int, cloud: F.MergedCloud, nbr: np.ndarray | None):
    """rv-3d-densify: fuse this tick's cameras in a world-frame BEV, draw cells no camera sees now from the static BEV memory, then
    append small ground-hole fills (invented, ground only).

    Original points are returned exactly as gathered (never round-tripped); fill and memory points are mapped back to the origin
    frame and appended. The far-path neighbour table gets -1 rows ("no neighbour"). Agreement stats are not computed here."""
    t0 = time.time()
    ground, dynamic = bev_ids(clip)
    if clip.bev_memory is None:
        clip.bev_memory = DZ.BevMemory()
    ho = None if clip.held_out is None else RIG.index(clip.held_out)
    world = world_of(clip, cloud.pts, i) if cloud.pts.shape[0] else cloud.pts
    res = DZ.densify(world, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=ground, dynamic_ids=dynamic,
                     memory=clip.bev_memory, t_now=float(clip.t[i]), held_out_source=ho, agreement=False)
    new_w = np.concatenate([res.mem_pts, res.fill_pts])
    new_o = clip.to_origin(new_w, i) if new_w.shape[0] else np.empty((0, 3))
    out = F.MergedCloud(np.concatenate([cloud.pts, new_o]), np.concatenate([cloud.cols, res.mem_cols, res.fill_cols]),
                        np.concatenate([res.foot, res.mem_foot, res.fill_foot]),
                        np.concatenate([cloud.labels, res.mem_labels, res.fill_labels]).astype(cloud.labels.dtype),
                        np.concatenate([cloud.cam_index, res.mem_source, res.fill_source]), cloud.used_cams)
    if nbr is not None:
        nbr = np.concatenate([nbr, np.full((new_w.shape[0], nbr.shape[1]), -1, nbr.dtype)])
    stats = dict(res.stats)
    stats["densify_s"] = round(time.time() - t0, 3)
    return out, stats, nbr


def render_tick(clip: Clip, i: int, chase: CameraPose, ego_layer, mask_mode: str, road: set[int],
                ribbon_style: str, playback: float, enh: Enhance | None = None,
                stride: int | None = None, budget: int | None = None):
    """One preview frame: (RGB uint8 image, metrics dict). ``enh`` adds pass A, memory, sky and shadow."""
    t0 = time.time()
    cache = {} if enh is not None and enh.retex else None
    sky_out: list | None = [] if enh is not None and enh.sky else None
    pstats: dict = {}
    nbr_out: list = []
    smear_cap, smear_edge = getattr(clip, "smear_cap_px", None), getattr(clip, "smear_edge", None)  # Clip stand-ins (tests) are off
    edge_out: list | None = [] if smear_edge else None
    c_el, c_sz = bool(getattr(clip, "smear_ellipse", False)), bool(getattr(clip, "smear_softz", False))  # rv-smear C (stand-ins: off)
    normal_out: list | None = [] if (c_el or c_sz) else None
    cloud, used = gather(clip, i, mask_mode, road, stride=stride, budget=budget, cache=cache, sky_out=sky_out, stats=pstats, nbr_out=nbr_out,
                         **({} if edge_out is None else {"edge_out": edge_out}),
                         **({} if normal_out is None else {"normal_out": normal_out}))
    pts = cloud.pts
    rc, bev = cloud, None  # rc: the cloud that is drawn (== cloud unless --bev-densify); memory always ingests the gathered cloud
    if getattr(clip, "bev_densify", False):  # Clip stand-ins built without __init__ (tests) are off
        rc, bev, nb = bev_densify_cloud(clip, i, cloud, nbr_out[0] if nbr_out else None)
        if nb is not None:
            nbr_out[0] = nb
        pts = rc.pts
    # L5: the renderer breaks an exact depth tie by point index (later index wins). Memory / fill points are appended AFTER the
    # camera points, so they would win ties. Draw them FIRST (camera points last) so an equal-depth camera point keeps its pixel;
    # strictly nearer points still win by depth. The returned cloud keeps camera points first.
    d_pts, d_cols, d_foot, d_lab, d_nbr = pts, rc.cols, rc.foot, rc.labels, (nbr_out[0] if nbr_out else None)
    n_cam = cloud.pts.shape[0]
    order = None
    if bev is not None and pts.shape[0] > n_cam:
        order = np.concatenate([np.arange(n_cam, pts.shape[0]), np.arange(n_cam)])
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        d_pts, d_cols, d_foot, d_lab = pts[order], rc.cols[order], rc.foot[order], rc.labels[order]
        if d_nbr is not None:
            nb2 = d_nbr[order]
            d_nbr = np.where(nb2 >= 0, inv[np.where(nb2 >= 0, nb2, 0)], -1).astype(d_nbr.dtype)
    smear_s = None
    smear_far = None
    if smear_cap is not None or smear_edge:  # rv-smear (opt-in): shrink footprints only; positions / colours / draw order untouched
        t_sm = time.time()
        e = None
        if smear_edge:  # appended memory / fill points have no source-grid neighbours: never edges
            e = np.concatenate([edge_out[0], np.zeros(pts.shape[0] - n_cam, bool)])
            e = e if order is None else e[order]
        ground = bev_ids(clip)[0] if smear_cap is not None else ()
        adj = RS.adjust_foot(d_pts, d_foot, d_lab, chase, cap_px=smear_cap, ground_ids=ground, edge=e)
        if clip.far_at_cap:  # far path: render_far applies adj to its square splats and the cap / dot masks to its gap rectangles
            capm = None if smear_cap is None else ~np.isin(np.asarray(d_lab).reshape(-1), np.asarray(sorted(ground), np.int64))
            smear_far = (adj, None if smear_cap is None else RS.cap_radius(smear_cap), capm, e)
        else:
            d_foot = adj
        smear_s = round(time.time() - t_sm, 3)
    smear_c = None
    if normal_out is not None:  # rv-smear C (opt-in): appended memory / fill points have no source grid -> no normal -> square
        c_n = np.concatenate([normal_out[0][0], np.zeros((pts.shape[0] - n_cam, 3))])
        smear_c = (c_n if order is None else c_n[order], c_el, c_sz)
    if clip.far_at_cap:  # opt-in far path: far splats are dots, occluders on the camera -> ego line of sight fade
        sc = RFD.render_far(d_pts, d_cols, d_foot, chase, labels=d_lab, neighbours=d_nbr,
                            **({} if clip.splat_px is None else {"splat_px": clip.splat_px}),
                            **({} if smear_far is None else {"smear": smear_far}),
                            **({} if smear_c is None else {"smear_c": smear_c}))
    elif smear_c is not None:
        sc = RSC.render_splats_c(d_pts, d_cols, d_foot, chase, labels=d_lab, normals=smear_c[0], ellipse=c_el, c2prime=c_sz)
    else:
        sc = F.render_splats(d_pts, d_cols, d_foot, chase, labels=d_lab)
    img = sc.rgb.copy()
    h, w = sc.observed.shape
    layers: dict = {}
    if enh is not None:
        obs = sc.observed
        n_retex = 0
        hole = np.zeros_like(obs)
        if enh.retex and obs.any():
            vs, us, col, src = retexture(clip, i, chase, sc.depth_m, obs, sc.height_m, cache)
            got = src >= 0
            img[vs[got], us[got]] = np.clip(np.rint(col[got]), 0, 255).astype(np.uint8)
            n_retex = int(got.sum())
            img, hole = small_hole_fill(img, obs)
        taken = obs | hole
        mem = np.zeros_like(obs)
        ages = np.empty(0)
        if enh.memory is not None and len(enh.memory) > 0:
            pos_w, mrgb, mfoot, mt = enh.memory.points(float(clip.t[i]))
            age = float(clip.t[i]) - mt
            mem_r = None if clip.splat_px is None else functools.partial(RFD.render_round_splats, size_px=clip.splat_px)  # same round splats as the live points
            # merge #344 v7 + #351: the far path fades its memory layer (render_memory_far, occluder_alpha) AND draws it with the round splats (renderer=)
            layer = (RFD.render_memory_far if clip.far_at_cap else F.render_memory)(clip.to_origin(pos_w, i), mrgb, mfoot, age, chase, taken, renderer=mem_r)
            img, mem = F.fill_unobserved(img, taken, layer)
            ages = layer.label[mem].astype(np.float64) / 1000.0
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
            img, skym = F.sky_fill(img, taken, chase, model, up=clip.rot[i][:, 2])  # world up in the ego frame (ego pitch / roll)
        taken = taken | skym
        shm = np.zeros_like(obs)
        if enh.shadow:
            g = obs & (sc.height_m < 0.3) & (sc.depth_m > 0) & (sc.depth_m < 40.0)
            ground = np.median(sc.rgb[g], axis=0) if g.sum() > 20 else np.array([70, 70, 72])
            img, shm = F.shadow_fill(img, taken, chase, ground,
                                     blockers=obs & (sc.height_m >= RFD.ELEV_GROUND_Z_M))  # never the area a car / wall hides
        layers = {"observed": obs.copy(), "hole": hole, "memory": mem, "sky": skym, "shadow": shm}
        enh.last = layers
        update_memory(enh, clip, i, cloud)  # after rendering: memory only ever holds earlier frames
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
        "style": STYLE, "ribbon_style": ribbon_style, "render_s": None,
    }
    if bev is not None:
        m["bev"] = bev
    if smear_s is not None:
        m["smear"] = {"cap_px": smear_cap, "edge": smear_edge, "smear_s": smear_s}
    if smear_c is not None:
        m["smear_c"] = {"ellipse": c_el, "c2prime": c_sz, "normals_ok": int(normal_out[0][1].sum())}
    fill_line = ""
    if enh is not None:
        touched = layers["hole"] | layers["memory"] | layers["sky"] | layers["shadow"]
        n_obs = int(layers["observed"].sum())
        n_mem = int(layers["memory"].sum())
        m.update({
            "px_total": h * w, "px_observed": n_obs, "px_retex": n_retex, "px_hole": int(layers["hole"].sum()),
            "px_memory": n_mem, "px_sky": int(layers["sky"].sum()), "px_shadow": int(layers["shadow"].sum()),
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
    hud(
        img,
        [f"REALITY VIEW  far chase {FAR_CHASE_POS_M} m  pitch {FAR_CHASE_PITCH_DEG:g}  vfov {FAR_CHASE_FOV_V_DEG:g}",
         f"{spd * 2.23694:4.0f} mph   {clip.dir.name}  tick {i}"],
        "GT DEPTH PREVIEW (sim depth) - offline, not live",
        [f"{len(used)} cams  {pts.shape[0]:,} pts  farthest {m['max_ray_dist_m']:.0f} m ray / {m['max_planar_depth_m']:.0f} m planar  >150 m: {m['points_over_150m']:,}  no distance limit  mask: {'road only' if mask_mode == 'road' else 'all but sky'}",
         f"ribbon = recorded future ego path (next {RIBBON_HORIZON_S:g} s), not a planner   playback x{playback:.1f}{fill_line}"],
    )
    m["render_s"] = round(time.time() - t0, 2)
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
                    help="earlier ticks that prime the world memory before --start")
    ap.add_argument("--no-retex", action="store_true", help="skip pass A (re-texture + <= 9 px hole fill)")
    ap.add_argument("--no-memory", action="store_true", help="skip the world-anchored memory fill")
    ap.add_argument("--no-sky", action="store_true", help="skip the sky fill")
    ap.add_argument("--no-shadow", action="store_true", help="skip the plain shadow fallback")
    ap.add_argument("--far-at-cap", action="store_true",
                    help="draw non-sky pixels at the sensor's no-return value at the sensor far range (rv_far_depth); default off")
    ap.add_argument("--splat-px", type=float, default=None,
                    help="with --far-at-cap: draw points (and the memory layer) as round soft splats of at least this diameter in px "
                         "(default off = dots / rectangles / square memory tiles; 0 = off; opt-in: stripes the t160 hillside, no gap rects / bridge)")
    ap.add_argument("--bev-densify", action="store_true",
                    help="rv-3d-densify: fuse the cameras in a world BEV and fill small ground holes before rendering (off = unchanged)")
    ap.add_argument("--held-out", choices=RIG, default=None,
                    help="rv-3d-densify: this camera is never fused and never remembered (held out for a review render from its own pose)")
    ap.add_argument("--smear-cap-px", type=int, default=None,
                    help="rv-smear A' (opt-in, default off): off-ground splats at most this many px wide; ground splats keep their size")
    ap.add_argument("--smear-ellipse", action="store_true",
                    help="rv-smear C1 (opt-in, default off): square splats clipped to the image of a surface-normal-oriented disk")
    ap.add_argument("--smear-softz", action="store_true",
                    help="rv-smear C2' (opt-in, default off): nearest-plane-wins colour blend, no rejection, on each splat pixel's tangent-plane depth")
    ap.add_argument("--smear-edge", choices=("shrink",), default=None,
                    help="rv-smear B (opt-in, default off): points on a source-grid depth edge (> 20%% range jump) drawn as 1 px dots")
    ap.add_argument("--legacy", action="store_true", help="plain splats only (the 723a440-era look), for before/after")
    return ap.parse_args(argv)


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


def splat_px_from_args(a):
    """--splat-px (far path only): None = dots (default: the round splats skip #344's gap rects + disocclusion bridge and stripe the
    t160 hillside, stripe_frac 0.093 vs 0.007), N > 0 = round splats of at least N px, 0 = dots."""
    return float(a.splat_px) if a.far_at_cap and a.splat_px is not None and a.splat_px > 0 else None


def main(argv=None) -> None:
    a = parse_args(argv)
    clip = Clip(Path(a.clip), far_at_cap=a.far_at_cap)
    if a.splat_px is not None and not a.far_at_cap:
        raise SystemExit("--splat-px needs --far-at-cap")
    clip.splat_px = splat_px_from_args(a)
    if clip.splat_px is not None and (a.smear_cap_px is not None or a.smear_edge):
        raise SystemExit("rv-smear flags (--smear-cap-px / --smear-edge) cannot be combined with --splat-px: round splats use "
                         "diameter max(splat_px, footprint), so the A'/B footprint limits do not bound the drawn splat")
    if a.smear_cap_px is not None:
        RS.cap_radius(a.smear_cap_px)  # >= 1, integer
    clip.smear_cap_px = a.smear_cap_px
    clip.smear_edge = a.smear_edge
    if clip.splat_px is not None and (a.smear_ellipse or a.smear_softz):
        raise SystemExit("rv-smear C flags (--smear-ellipse / --smear-softz) cannot be combined with --splat-px")
    clip.smear_ellipse, clip.smear_softz = bool(a.smear_ellipse), bool(a.smear_softz)
    clip.bev_densify = bool(a.bev_densify)
    clip.held_out = a.held_out
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    chase = make_chase(a.width, a.height)
    mesh = load_ego_mesh()
    ego_layer = render_ego_layer(mesh, chase) if mesh is not None else None
    road = road_classes(clip.sem)
    enh = None if a.legacy else make_enhance(clip, retex=not a.no_retex, memory=not a.no_memory, sky=not a.no_sky,
                                             shadow=not a.no_shadow)
    load_start = os.getloadavg()[0]
    if enh is not None and enh.memory is not None:
        warm_memory(clip, enh, a.start - a.memory_warmup, a.memory_warmup, a.mask, road)
    elif a.bev_densify:  # --no-memory / --legacy: the image-space memory is off, the BEV memory is still warmed
        warm_clip = clip
        for k in range(max(0, a.start - a.memory_warmup), a.start):
            bev_ingest_tick(warm_clip, k, a.mask, road, a.stride, a.point_budget)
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
                cloud, _ = gather(clip, i, a.mask, road, stride=a.stride, budget=a.point_budget)
                update_memory(enh, clip, i, cloud)
                pending_ingest_s += time.time() - t_in
                ingested += 1
            elif a.bev_densify:
                bev_ingest_tick(clip, i, a.mask, road, a.stride, a.point_budget)
            continue
        n = len(metrics)
        t_f = time.time()
        img, m = render_tick(clip, i, chase, ego_layer, a.mask, road, a.ribbon, playback, enh=enh,
                             stride=a.stride, budget=a.point_budget)
        if enh is not None and enh.memory is not None:
            ingested += 1
        elif a.bev_densify and enh is None:  # --legacy: render_tick never calls update_memory, ingest the rendered tick here
            bev_ingest_tick(clip, i, a.mask, road, a.stride, a.point_budget)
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
    (out / "metrics.json").write_text(json.dumps({
        "clip": str(clip.dir), "start": a.start, "end": end - 1, "mask": a.mask, "style": STYLE,
        "ribbon_style": a.ribbon, "fps": a.fps, "target_fps": a.target_fps, "cadence": cadence, "stride": a.stride, "point_budget": a.point_budget,
        "width": a.width, "height": a.height, "legacy": bool(a.legacy), "far_at_cap": bool(a.far_at_cap),
        **({"bev_densify": True} if a.bev_densify else {}),
        **({"held_out": clip.held_out} if clip.held_out else {}),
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
