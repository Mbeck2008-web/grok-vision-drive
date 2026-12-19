#!/usr/bin/env python3
"""Tiny CPU mixed-alignment smoke-train: SPECTRA + BeamNG forward-cam depth / BEV occupancy / future-pose plan.

Offline, opt-in, standalone. Does not touch the 8-cam control heads (steer/throttle/brake),
SceneNet, or any safety path (heartbeat / AEB / engage). No data is bundled or downloaded.

Frames are GVD ego frame: +X right, +Y forward, +Z up, metres.
  BeamNG : raw/main RGB, raw/main_depth uint16 planar_z_cm (0 invalid, far plane = sky),
           state.jsonl ego pos/dir/up (world, Z up).
  SPECTRA: rgb/left raw (rectified here with calib.yaml so pixels match depth/),
           depth/dense uint16, metres = value/256, 0 invalid; lidar_ins/traj.txt LiDAR-body
           pose in local ENU -> rectified-left camera pose via T_rgb_left_trajectory and R_rect_left.
           Stereo pairs without a depth file (sequence edges) are gated out.
Plan targets: future (dx, dy, dyaw) at horizons compatible with #381's quadratic 10 s grid
(10*(i/32)^2), indices 7, 10, 13, 16, 18, 20 (~0.48 .. 3.9 s) so a ~4 s SPECTRA sample still
has labels; dyaw CCW positive (left turn > 0).

Usage:
  python scripts/smoke_spectra_beamng_align.py                  # real data where present
  python scripts/smoke_spectra_beamng_align.py --synthetic      # synthetic fixtures only
  python scripts/smoke_spectra_beamng_align.py --out-json x.json --out-md x.md
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IN_H, IN_W = 48, 64            # encoder input
DEPTH_H, DEPTH_W = 48, 64      # metric depth head output
OCC_X = (-12.0, 12.0)          # BEV lateral range (m), +X right
OCC_Y = (0.0, 36.0)            # BEV forward range (m), +Y forward
OCC_NX, OCC_NY = 24, 36
PLAN_IDXS = (7, 10, 13, 16, 18, 20)
PLAN_T = tuple(10.0 * (i / 32.0) ** 2 for i in PLAN_IDXS)
PLAN_K = len(PLAN_T)
MIN_VALID_FRAC = 0.05
PLAN_HEADING_MAX_DEG = 30.0
OCC_MIN_OBSERVED = 0.02
GROUND_NEAR_M = 30.0  # ground height estimated from near-field points only
BEAMNG_FAR_M = 300.0 * 0.995
DEFAULT_SPECTRA = "/workspace/shared-cache/spectra-sample/2024-10-24-08-15-20"
DEFAULT_BEAMNG = "/workspace/gvd-data"


class FrameList(list):
    def __init__(self, frames=(), stats: dict | None = None):
        super().__init__(frames)
        self.stats = dict(stats or {})


# ----------------------------------------------------------------------------- geometry helpers
def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def quat_to_R(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(a) for a in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def enu_future_to_ego(pos0, fwd0, left0, pos1, fwd1) -> tuple[float, float, float]:
    """Future pose -> current GVD ego frame (dx right, dy forward, dyaw CCW+).

    pos*/fwd*/left* are in any common world frame (ENU or BeamNG world, Z up). Horizontal
    projection: right = forward x up.
    """
    f0 = np.asarray(fwd0, np.float64).copy(); f0[2] = 0.0; f0 = _unit(f0)
    right = _unit(np.cross(f0, [0.0, 0.0, 1.0]))
    d = np.asarray(pos1, np.float64) - np.asarray(pos0, np.float64)
    dx = float(d @ right)
    dy = float(d @ f0)
    f1 = np.asarray(fwd1, np.float64).copy(); f1[2] = 0.0; f1 = _unit(f1)
    dyaw = float(math.atan2(-(f1 @ right), f1 @ f0))
    return dx, dy, dyaw


def _interp_pose(times: np.ndarray, pos: np.ndarray, fwd: np.ndarray, left: np.ndarray, t: float):
    if t < times[0] - 1e-6 or t > times[-1] + 1e-6:
        return None
    j = int(np.searchsorted(times, t))
    if j <= 0:
        return pos[0], fwd[0], left[0]
    if j >= len(times):
        return pos[-1], fwd[-1], left[-1]
    a = (t - times[j - 1]) / max(times[j] - times[j - 1], 1e-9)
    p = pos[j - 1] * (1 - a) + pos[j] * a
    f = _unit(fwd[j - 1] * (1 - a) + fwd[j] * a)
    l = _unit(left[j - 1] * (1 - a) + left[j] * a)
    return p, f, l


def plan_targets(times, pos, fwd, left, t0) -> tuple[np.ndarray, np.ndarray]:
    cur = _interp_pose(times, pos, fwd, left, t0)
    plan = np.zeros((PLAN_K, 3), np.float32)
    valid = np.zeros((PLAN_K,), np.float32)
    if cur is None:
        return plan, valid
    for k, dt in enumerate(PLAN_T):
        fut = _interp_pose(times, pos, fwd, left, t0 + dt)
        if fut is None:
            continue
        dx, dy, dyaw = enu_future_to_ego(cur[0], cur[1], cur[2], fut[0], fut[1])
        plan[k] = (dx, dy, dyaw)
        valid[k] = 1.0
    return plan, valid


def gate_depth_frame(depth_m: np.ndarray, valid: np.ndarray | None = None) -> bool:
    """True if the depth frame is usable: finite and >= MIN_VALID_FRAC valid pixels."""
    d = np.asarray(depth_m)
    if d.size == 0 or not np.isfinite(d).all():
        return False
    v = (d > 0) if valid is None else (valid > 0)
    return bool(v.mean() >= MIN_VALID_FRAC)


def _rgb_input(bgr: np.ndarray) -> np.ndarray:
    import cv2
    small = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return (small[:, :, ::-1].astype(np.float32) / 255.0).copy()


def depth_target(depth_m: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Downsample metric depth with a valid-weighted mean (invalid pixels never bleed in)."""
    import cv2
    v = valid.astype(np.float32)
    num = cv2.resize(np.where(v > 0, depth_m, 0.0).astype(np.float32), (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_AREA)
    den = cv2.resize(v, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_AREA)
    ok = den >= 0.5
    out = np.where(ok, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    return out, ok.astype(np.float32)


def bev_occupancy(pts_ego: np.ndarray, ground_z: float) -> tuple[np.ndarray, np.ndarray]:
    """Ego-frame points -> BEV occupancy (non-ground obstacle) + observed mask, (OCC_NY, OCC_NX).

    Row 0 is the nearest forward row (y = OCC_Y[0]); column 0 is the leftmost (x = OCC_X[0]).
    """
    occ = np.zeros((OCC_NY, OCC_NX), np.float32)
    obs = np.zeros((OCC_NY, OCC_NX), np.float32)
    if len(pts_ego) == 0:
        return occ, obs
    x, y, z = pts_ego[:, 0], pts_ego[:, 1], pts_ego[:, 2]
    ix = np.floor((x - OCC_X[0]) / (OCC_X[1] - OCC_X[0]) * OCC_NX).astype(np.int64)
    iy = np.floor((y - OCC_Y[0]) / (OCC_Y[1] - OCC_Y[0]) * OCC_NY).astype(np.int64)
    inb = (ix >= 0) & (ix < OCC_NX) & (iy >= 0) & (iy < OCC_NY)
    h = z - ground_z
    seen = inb & (h < 3.0)
    obs[iy[seen], ix[seen]] = 1.0
    hit = inb & (h > 0.4) & (h < 3.0)
    occ[iy[hit], ix[hit]] = 1.0
    return occ, obs


def _backproject(depth_m, valid, fx, fy, cx, cy, stride=4):
    H, W = depth_m.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth_m[::stride, ::stride]
    ok = valid[::stride, ::stride] > 0
    xc = (us - cx) / fx * z
    yc = (vs - cy) / fy * z
    return np.stack([xc[ok], yc[ok], z[ok]], axis=1)


# ----------------------------------------------------------------------------- BeamNG loader
def find_beamng_clips(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    out, seen = [], set()
    for sj in sorted(root.rglob("state.jsonl")):
        c = sj.parent
        if not ((c / "cameras.json").exists() and (c / "raw" / "main").exists() and (c / "raw" / "main_depth").exists()):
            continue
        key = ((c / "state.jsonl").resolve(), (c / "raw" / "main_depth").resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def load_beamng(root: str | Path, max_frames: int = 200) -> FrameList:
    import cv2
    clips = find_beamng_clips(root)
    stats = {"clips": [str(c) for c in clips], "rows": 0, "no_depth_gated": 0, "bad_depth_gated": 0}
    frames: list[dict] = []
    for clip in clips:
        rows = [json.loads(l) for l in open(clip / "state.jsonl") if l.strip()]
        cams = json.load(open(clip / "cameras.json"))
        cam = [c for c in cams["cameras"] if c["id"] == "main"][0]
        K = cam["intrinsics"]
        fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
        cpos = np.asarray(cam["pos_m"], np.float64)
        cdir = _unit(cam["direction"])
        cup = _unit(cam["up"])
        cright = _unit(np.cross(cdir, cup))
        times = np.array([r["t"] for r in rows], np.float64)
        pos = np.array([r["ego"]["pos"] for r in rows], np.float64)
        fwd = np.array([r["ego"]["dir"] for r in rows], np.float64)
        up = np.array([r["ego"].get("up", [0, 0, 1]) for r in rows], np.float64)
        left = np.cross(up, fwd)
        per_clip = max(1, max_frames // max(1, len(clips)))
        idx = np.unique(np.linspace(0, len(rows) - 1, min(per_clip, len(rows))).round().astype(int))
        for i in idx:
            stats["rows"] += 1
            r = rows[int(i)]
            mc = r.get("cams", {}).get("main", {})
            md = r.get("cams", {}).get("main_depth", {})
            f_rgb = clip / mc.get("file", "raw/main/000/%06d.png" % i)
            f_dep = clip / md.get("file", "raw/main_depth/000/%06d.png" % i)
            if not f_dep.exists() or not f_rgb.exists():
                stats["no_depth_gated"] += 1
                continue
            dep = cv2.imread(str(f_dep), cv2.IMREAD_UNCHANGED)
            rgb = cv2.imread(str(f_rgb), cv2.IMREAD_COLOR)
            if dep is None or rgb is None or dep.ndim != 2:
                stats["bad_depth_gated"] += 1
                continue
            dm = dep.astype(np.float32) / 100.0  # planar_z_cm -> m
            valid = ((dm > 0) & (dm < BEAMNG_FAR_M)).astype(np.float32)
            if not gate_depth_frame(dm, valid):
                stats["bad_depth_gated"] += 1
                continue
            pc = _backproject(dm, valid, fx, fy, cx, cy)
            pe = cpos + pc[:, 0:1] * cright - pc[:, 1:2] * cup + pc[:, 2:3] * cdir
            near = pe[pe[:, 1] < GROUND_NEAR_M] if len(pe) else pe
            ground = float(np.percentile((near if len(near) >= 20 else pe)[:, 2], 10)) if len(pe) else 0.0
            occ, obs = bev_occupancy(pe, ground)
            dt_, dv = depth_target(dm, valid)
            plan, pv = plan_targets(times, pos, fwd, left, float(r["t"]))
            frames.append({
                "dataset": "beamng", "clip": clip.name, "t": float(r["t"]),
                "rgb": _rgb_input(rgb), "depth": dt_, "depth_valid": dv,
                "occ": occ, "occ_obs": obs, "plan": plan, "plan_valid": pv,
                "speed": float(r["ego"].get("speed_mps", 0.0)),
            })
            if len(frames) >= max_frames:
                break
    stats["kept"] = len(frames)
    return FrameList(frames, stats)


# ----------------------------------------------------------------------------- SPECTRA loader
def _find_spectra_seq(root: Path) -> Path | None:
    root = Path(root)
    if not root.exists():
        return None
    for c in (root, root / "sequences"):
        if (c / "calib.yaml").exists():
            return c
    for p in sorted(root.rglob("calib.yaml")):
        return p.parent
    return None


def load_spectra(root: str | Path, max_frames: int = 200) -> FrameList:
    import cv2
    import yaml
    seq = _find_spectra_seq(Path(root))
    stats = {"seq": str(seq) if seq else None, "pairs": 0, "no_depth_gated": 0, "bad_depth_gated": 0,
             "no_pose_gated": 0}
    if seq is None:
        return FrameList([], stats)
    cal = yaml.safe_load(open(seq / "calib.yaml"))
    cam = cal["cameras"]["rgb_left"]
    fu, fv, cu, cv_ = cam["intrinsics_fu_fv_cu_cv"]
    K_raw = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], np.float64)
    dist = np.array(cam["distortion"], np.float64)
    sr = cal["stereo_rectification"]
    R1 = np.array(sr["R_rect_left"], np.float64)
    P1 = np.array(sr["P_rect_left"], np.float64)
    wh = tuple(int(v) for v in sr["image_size_wh"])
    map1, map2 = cv2.initUndistortRectifyMap(K_raw, dist, R1, P1[:, :3], wh, cv2.CV_16SC2)
    fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
    T_left_traj = np.array(cal["extrinsics"]["T_rgb_left_trajectory"], np.float64)
    R1h = np.eye(4); R1h[:3, :3] = R1.T          # p_raw = R1^T p_rect
    T_traj_rect = np.linalg.inv(T_left_traj) @ R1h

    tr = np.loadtxt(seq / "lidar_ins" / "traj.txt")
    times = tr[:, 0]
    cpos, cfwd, cleft = [], [], []
    for r in tr:
        T = np.eye(4); T[:3, :3] = quat_to_R(r[4:8]); T[:3, 3] = r[1:4]
        C = T @ T_traj_rect
        cpos.append(C[:3, 3])
        cfwd.append(C[:3, 2])     # rectified camera z = forward
        cleft.append(-C[:3, 0])   # camera x = right -> left = -x
    cpos, cfwd, cleft = np.array(cpos), np.array(cfwd), np.array(cleft)

    pairs = list(csv.DictReader(open(seq / "pairs.csv")))
    stats["pairs"] = len(pairs)
    pose_t = {}
    fc = seq / "depth" / "frames.csv"
    if fc.exists():
        for r in csv.DictReader(open(fc)):
            try:
                pose_t[r["stem"]] = float(r["t_pose_s"])
            except (TypeError, ValueError):
                pass
    keep = []
    for p in pairs:
        if not (seq / "depth" / "dense" / (p["stem"] + ".png")).exists():
            stats["no_depth_gated"] += 1   # edge pairs without depth: strictly gated
            continue
        keep.append(p)
    if len(keep) > max_frames:
        sel = np.unique(np.linspace(0, len(keep) - 1, max_frames).round().astype(int))
        keep = [keep[i] for i in sel]
    frames = []
    for p in keep:
        stem = p["stem"]
        dep = cv2.imread(str(seq / "depth" / "dense" / (stem + ".png")), cv2.IMREAD_UNCHANGED)
        rgb_p = seq / "rgb" / "left" / p.get("left_file", stem + ".png")
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR) if rgb_p.exists() else None
        if dep is None or rgb is None or dep.ndim != 2:
            stats["bad_depth_gated"] += 1
            continue
        dm = dep.astype(np.float32) / 256.0
        valid = (dm > 0).astype(np.float32)
        if not gate_depth_frame(dm, valid):
            stats["bad_depth_gated"] += 1
            continue
        if stem in pose_t:
            t = pose_t[stem]
        else:
            try:
                t = int(stem) / 1e9   # nanosecond stem fallback
            except ValueError:
                stats["no_pose_gated"] += 1   # non-numeric stem without a frames.csv pose time
                continue
        if t < times[0] - 0.1 or t > times[-1] + 0.1:
            stats["no_pose_gated"] += 1
            continue
        t = float(min(max(t, times[0]), times[-1]))
        rgb_rect = cv2.remap(rgb, map1, map2, cv2.INTER_LINEAR)
        pc = _backproject(dm, valid, fx, fy, cx, cy)
        pe = np.stack([pc[:, 0], pc[:, 2], -pc[:, 1]], axis=1)   # cam (x right, y down, z fwd) -> GVD
        near = pe[pe[:, 1] < GROUND_NEAR_M] if len(pe) else pe
        ground = float(np.percentile((near if len(near) >= 20 else pe)[:, 2], 10)) if len(pe) else 0.0
        occ, obs = bev_occupancy(pe, ground)
        dt_, dv = depth_target(dm, valid)
        plan, pv = plan_targets(times, cpos, cfwd, cleft, t)
        frames.append({
            "dataset": "spectra", "clip": seq.name, "t": t,
            "rgb": _rgb_input(rgb_rect), "depth": dt_, "depth_valid": dv,
            "occ": occ, "occ_obs": obs, "plan": plan, "plan_valid": pv,
            "speed": float("nan"),
        })
    stats["kept"] = len(frames)
    return FrameList(frames, stats)


# ----------------------------------------------------------------------------- synthetic fixtures
def _scene_rgb(rng, depth_hint: float, lat: float, turn: float) -> np.ndarray:
    H, W = IN_H * 2, IN_W * 2
    img = np.zeros((H, W, 3), np.uint8)
    img[: H // 2] = (200, 160, 110)          # sky (BGR)
    img[H // 2:] = (70, 70, 70)              # road
    shade = int(np.clip(255 - depth_hint * 6, 20, 240))
    x = int(np.clip(W / 2 + lat * 20, 10, W - 10))
    img[H // 2 - 12: H // 2 + 20, max(0, x - 8): x + 8] = (shade, 40, 180)
    img[:, :, 1] = np.clip(img[:, :, 1].astype(int) + int(turn * 40), 0, 255)
    img = np.clip(img.astype(int) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    return img


def _scene_depth(h, w):
    vs = np.arange(h)[:, None] * np.ones((1, w))
    horizon = h * 0.5
    d = np.where(vs > horizon, 1.3 * 3.0 * (h - horizon) / np.maximum(vs - horizon, 1e-3), 120.0)
    return np.clip(d, 1.5, 120.0)


def write_synthetic_beamng(root: Path, n: int = 40, seed: int = 1) -> Path:
    import cv2
    rng = np.random.default_rng(seed)
    clip = Path(root) / "clip_syn"
    (clip / "raw" / "main" / "000").mkdir(parents=True, exist_ok=True)
    (clip / "raw" / "main_depth" / "000").mkdir(parents=True, exist_ok=True)
    cams = {"kind": "gvd_raw_cameras", "cameras": [{
        "id": "main", "pos_m": [0.0, 1.2, 1.26], "direction": [0.0, 0.9945218953682733, -0.10452846326765347],
        "up": [0.0, 0.10452846326765347, 0.9945218953682733], "far_m": 300.0,
        "intrinsics": {"fx": 196.25, "fy": 196.25, "cx": 80.0, "cy": 60.0}}]}
    json.dump(cams, open(clip / "cameras.json", "w"))
    dt, t0, v = 0.2, 1000.0, 8.0
    x, y, th = 0.0, 0.0, math.pi / 2  # heading north (+Y world)
    rows = []
    for i in range(n):
        yaw_rate = 0.25 * math.sin(2 * math.pi * i / n)
        rows.append({"i": i, "t": t0 + i * dt, "ego": {"pos": [x, y, 0.0], "dir": [math.cos(th), math.sin(th), 0.0],
                     "up": [0, 0, 1], "speed_mps": v}})
        x += v * dt * math.cos(th); y += v * dt * math.sin(th); th += yaw_rate * dt
    with open(clip / "state.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    H, W = 120, 160
    for i in range(n):
        base = 12.0 + 4.0 * math.sin(i / 5.0)
        dm = _scene_depth(H, W)
        col = int(W * (0.5 + 0.25 * math.sin(i / 4.0)))
        dm[int(H * 0.55): int(H * 0.75), max(0, col - 10): col + 10] = 9.0
        dep = np.clip(dm * 100.0, 0, 65535).astype(np.uint16)
        dep[: int(H * 0.45)] = 30000  # sky far plane
        cv2.imwrite(str(clip / "raw" / "main_depth" / "000" / ("%06d.png" % i)), dep)
        cv2.imwrite(str(clip / "raw" / "main" / "000" / ("%06d.png" % i)),
                    _scene_rgb(rng, base, math.sin(i / 4.0), math.sin(2 * math.pi * i / n)))
    return Path(root)


def write_synthetic_spectra(root: Path, n: int = 44, n_edge: int = 3, seed: int = 2) -> Path:
    """SPECTRA-format tiny sequence. Body = trajectory frame (x fwd, y left, z up)."""
    import cv2
    import yaml
    rng = np.random.default_rng(seed)
    seq = Path(root)
    for d in ("rgb/left", "depth/dense", "lidar_ins"):
        (seq / d).mkdir(parents=True, exist_ok=True)
    T_lt = np.array([[0, -1, 0, 0.0], [0, 0, -1, 0.0], [1, 0, 0, 0.0], [0, 0, 0, 1]], np.float64)
    cal = {
        "cameras": {"rgb_left": {"intrinsics_fu_fv_cu_cv": [220.0, 220.0, 80.0, 60.0], "distortion": [0, 0, 0, 0]}},
        "extrinsics": {"T_rgb_left_trajectory": T_lt.tolist()},
        "stereo_rectification": {"image_size_wh": [160, 120], "R_rect_left": np.eye(3).tolist(),
                                 "P_rect_left": [[220.0, 0, 80.0, 0], [0, 220.0, 60.0, 0], [0, 0, 1, 0]]},
    }
    yaml.safe_dump(cal, open(seq / "calib.yaml", "w"))
    dt, t0, v = 0.1, 5000.0, 4.0
    npose = int(n * dt / 0.05) + 90
    x, y, th = 0.0, 0.0, math.radians(40.0)   # heading north-east: ENU axes != ego axes
    lines = ["# synthetic traj", "# timestamp x y z q_x q_y q_z q_w"]
    for j in range(npose):
        yr = 0.3 * math.sin(2 * math.pi * j / npose)
        lines.append("%.6f %.6f %.6f 0.0 0.0 0.0 %.9f %.9f" % (t0 + j * 0.05, x, y, math.sin(th / 2), math.cos(th / 2)))
        x += v * 0.05 * math.cos(th); y += v * 0.05 * math.sin(th); th += yr * 0.05
    (seq / "lidar_ins" / "traj.txt").write_text("\n".join(lines) + "\n")
    H, W = 120, 160
    with open(seq / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "left_file", "right_file", "t_left_ns", "t_right_ns", "dt_ms", "residual_ms"])
        for i in range(n):
            t = t0 + 0.02 + i * dt
            stem = str(int(round(t * 1e9)))
            w.writerow([stem, stem + ".png", stem + ".png", stem, stem, 0, 0])
            cv2.imwrite(str(seq / "rgb" / "left" / (stem + ".png")),
                        _scene_rgb(rng, 10.0 + 3 * math.sin(i / 6.0), math.cos(i / 5.0), math.sin(i / 7.0)))
            if n_edge <= i < n - n_edge:
                dm = _scene_depth(H, W)
                col = int(W * (0.5 + 0.2 * math.cos(i / 5.0)))
                dm[int(H * 0.55): int(H * 0.75), max(0, col - 10): col + 10] = 7.0
                dep = np.clip(dm * 256.0, 0, 65535).astype(np.uint16)
                dep[: int(H * 0.45)] = 0  # sky: no depth
                cv2.imwrite(str(seq / "depth" / "dense" / (stem + ".png")), dep)
    return seq



# ----------------------------------------------------------------------------- alignment probes
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    if a.size < 2 or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def label_alignment_report(frames, ref=None) -> dict[str, Any]:
    """Runtime alignment diagnostics on a frame list (labels, and predictions if present).

    ref: optional reference frames of the same dataset (e.g. un-injected) for scale comparison.
    """
    flags: list[str] = []
    nan_count = 0
    depths, dvalid = [], []
    for f in frames:
        for k in ("rgb", "depth", "occ", "plan"):
            nan_count += int((~np.isfinite(np.asarray(f[k], np.float64))).sum())
        depths.append(f["depth"]); dvalid.append(f["depth_valid"] > 0)
    if not frames:
        return {"ok": False, "flags": ["no frames"], "nan_count": 0}
    D = np.stack(depths); V = np.stack(dvalid)
    vals = D[V]
    neg_frac = float((D[V] < 0).mean()) if vals.size else 1.0
    med = float(np.median(np.abs(vals))) if vals.size else 0.0
    rep: dict[str, Any] = {"n": len(frames), "nan_count": nan_count, "depth_negative_frac": neg_frac,
                           "depth_median_m": med}
    if nan_count:
        flags.append(f"nan/inf values present ({nan_count})")
    if neg_frac > 0:
        flags.append(f"depth sign flip: {neg_frac:.3f} negative valid depth")
    if vals.size == 0:
        flags.append("depth empty")
    elif med < 0.5 or med > 150.0:
        flags.append(f"depth scale out of metric range: median {med:.3f}")
    if ref is not None and len(ref):
        rv = np.concatenate([r["depth"][r["depth_valid"] > 0] for r in ref])
        rmed = float(np.median(np.abs(rv))) if rv.size else 0.0
        ratio = med / rmed if rmed > 0 else float("inf")
        rep["depth_scale_vs_ref"] = ratio
        if ratio > 10.0 or ratio < 0.1:
            flags.append(f"depth scale blowup vs reference: ratio {ratio:.2f}")
    occ = np.stack([f["occ"] for f in frames])
    obs = np.stack([f["occ_obs"] for f in frames])
    rep["occ_observed_rate"] = float((obs > 0.5).mean())
    rep["occ_min"], rep["occ_max"] = float(occ.min()), float(occ.max())
    if rep["occ_observed_rate"] < OCC_MIN_OBSERVED:
        flags.append(f"occupancy BEV nearly unobserved ({rep['occ_observed_rate']:.4f} < {OCC_MIN_OBSERVED}): "
                     "depth back-projection axes wrong?")
    if occ.min() < 0.0 or occ.max() > 1.0:
        flags.append(f"occupancy out of [0,1]: [{occ.min():.3f},{occ.max():.3f}]")
    if occ.shape[1:] != (OCC_NY, OCC_NX):
        flags.append(f"occupancy axes/shape mismatch: {occ.shape[1:]} != {(OCC_NY, OCC_NX)}")
    else:
        pos_rate = float((occ > 0.5).mean())
        rep["occ_positive_rate"] = pos_rate
        if pos_rate <= 0.0 or pos_rate >= 0.95:
            flags.append(f"occupancy degenerate positive rate {pos_rate:.4f}")
        # forward axis: occupied cells should start ahead of the ego (near rows), and the
        # row (forward) profile should differ from the column (lateral) profile pattern.
        row_prof = (occ > 0.5).mean(axis=(0, 2))
        rep["occ_near_rows_mass"] = float(row_prof[: OCC_NY // 3].sum() / max(row_prof.sum(), 1e-9))
    # pose
    P = np.stack([f["plan"] for f in frames]); PV = np.stack([f["plan_valid"] for f in frames]) > 0
    mv = PV & (np.abs(P[:, :, 1]) + np.abs(P[:, :, 0]) > 0.5)  # moving samples
    if mv.any():
        fwd_ok = float((P[:, :, 1][mv] > 0).mean())
        rep["pose_forward_positive_frac"] = fwd_ok
        if fwd_ok < 0.8:
            flags.append(f"pose forward sign: only {fwd_ok:.3f} of moving targets have dy > 0 (+Y forward)")
        # axis swap: lateral magnitude should not dominate forward on forward-driving clips
        adx = float(np.median(np.abs(P[:, :, 0][mv]))); ady = float(np.median(np.abs(P[:, :, 1][mv])))
        rep["pose_median_abs_dx"], rep["pose_median_abs_dy"] = adx, ady
        if adx > ady:
            flags.append(f"pose axes swapped or ENU-unconverted: median |dx| {adx:.2f} > median |dy| {ady:.2f}")
        # path heading in the stored frame: forward driving stays near 0 deg; an un-rotated ENU
        # offset (or swapped axes) pushes the median |atan2(dx, dy)| well past PLAN_HEADING_MAX_DEG.
        kk = P.shape[1] - 1
        selk = PV[:, kk] & (np.hypot(P[:, kk, 0], P[:, kk, 1]) > 0.5)
        if selk.sum() >= 3:
            head = float(np.median(np.abs(np.degrees(np.arctan2(P[selk, kk, 0], P[selk, kk, 1])))))
            rep["pose_path_heading_median_deg"] = head
            if head > PLAN_HEADING_MAX_DEG:
                flags.append(f"pose path heading off forward axis / ENU-unconverted: median {head:.1f} deg > {PLAN_HEADING_MAX_DEG}")
        # lateral sign vs yaw: left turn (dyaw > 0) curves to the left (dx < 0) -> negative correlation
        last = PLAN_K - 1
        sel = PV[:, last] & (np.abs(P[:, last, 2]) > 0.02)
        if sel.sum() >= 5:
            c = _corr(P[sel, last, 0], P[sel, last, 2])
            rep["pose_lateral_yaw_corr"] = c
            if c > 0.2:
                flags.append(f"pose lateral sign flip: corr(dx, dyaw) = {c:.3f} (expect < 0)")
        # scale: displacement vs horizon*speed-ish; compare to reference if given
        if ref is not None and len(ref):
            RP = np.stack([f["plan"] for f in ref]); RPV = np.stack([f["plan_valid"] for f in ref]) > 0
            a = float(np.median(np.abs(RP[:, :, 1][RPV]))) if RPV.any() else 0.0
            b = float(np.median(np.abs(P[:, :, 1][PV]))) if PV.any() else 0.0
            if a > 0 and (b / a > 10 or b / a < 0.1):
                flags.append(f"pose scale blowup vs reference: {b / a:.2f}")
    else:
        rep["pose_forward_positive_frac"] = None
    rep["flags"] = flags
    rep["ok"] = not flags
    return rep


def inject(frames, kind: str):
    out = FrameList([copy.deepcopy(dict(f)) for f in frames], getattr(frames, "stats", {}))
    if kind == "pose_forward_flip":
        for f in out:
            f["plan"][:, 1] *= -1
    elif kind == "pose_lateral_flip":
        for f in out:
            f["plan"][:, 0] *= -1
    elif kind == "pose_axes_swap":
        for f in out:
            f["plan"][:, [0, 1]] = f["plan"][:, [1, 0]]
    elif kind == "enu_unconverted":
        # pretend ENU deltas were stored as (east, north) without rotating into ego:
        # rotate ego (dx, dy) back by a fixed heading offset (~50 deg) -> mixes axes.
        a = math.radians(50.0)
        for f in out:
            dx, dy = f["plan"][:, 0].copy(), f["plan"][:, 1].copy()
            f["plan"][:, 0] = dx * math.cos(a) + dy * math.sin(a)
            f["plan"][:, 1] = -dx * math.sin(a) + dy * math.cos(a)
    elif kind == "depth_mm":
        for f in out:
            f["depth"] = f["depth"] * 1000.0
    elif kind == "depth_sign_flip":
        for f in out:
            f["depth"] = -f["depth"]
    elif kind == "nan_frame":
        if out:   # empty frame list: nothing to corrupt, return it unchanged
            out[len(out) // 2]["depth"][0, 0] = np.nan
    elif kind == "occ_axes_swap":
        for f in out:
            f["occ"] = np.ascontiguousarray(f["occ"].T)
    elif kind == "occ_out_of_bounds":
        for f in out:
            f["occ"] = f["occ"] * 2.0 - 0.5
    else:
        raise ValueError(kind)
    return out


# ----------------------------------------------------------------------------- model
def build_model(seed: int = 0):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class TinyAlignNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = 16
            self.enc = nn.Sequential(
                nn.Conv2d(3, c, 3, 2, 1), nn.ReLU(),        # 24x32
                nn.Conv2d(c, 2 * c, 3, 2, 1), nn.ReLU(),    # 12x16
                nn.Conv2d(2 * c, 4 * c, 3, 2, 1), nn.ReLU(),  # 6x8
                nn.Conv2d(4 * c, 4 * c, 3, 1, 1), nn.ReLU(),
            )
            self.depth_dec = nn.Sequential(
                nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), nn.ReLU(),  # 12x16
                nn.ConvTranspose2d(2 * c, c, 4, 2, 1), nn.ReLU(),      # 24x32
                nn.ConvTranspose2d(c, c, 4, 2, 1), nn.ReLU(),          # 48x64
                nn.Conv2d(c, 1, 3, 1, 1),
            )
            self.occ = nn.Sequential(nn.Linear(4 * c * 6 * 8, 256), nn.ReLU(), nn.Linear(256, OCC_NY * OCC_NX))
            self.plan = nn.Sequential(nn.Linear(4 * c * 6 * 8, 128), nn.ReLU(), nn.Linear(128, PLAN_K * 3))

        def forward(self, x):
            f = self.enc(x)
            d = self.depth_dec(f)[:, 0]
            g = f.flatten(1)
            return d, self.occ(g).view(-1, OCC_NY, OCC_NX), self.plan(g).view(-1, PLAN_K, 3)

    return TinyAlignNet()


def _stack(frames, device="cpu"):
    import torch
    t = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).float()
    return {
        "rgb": t([f["rgb"].transpose(2, 0, 1) for f in frames]),
        "depth": t([f["depth"] for f in frames]),
        "dvalid": t([f["depth_valid"] for f in frames]),
        "occ": t([f["occ"] for f in frames]),
        "oobs": t([f["occ_obs"] for f in frames]),
        "plan": t([f["plan"] for f in frames]),
        "pvalid": t([f["plan_valid"] for f in frames]),
        "ds": np.array([f["dataset"] for f in frames]),
    }


SETTINGS = {
    # baseline: raw L1 metric depth + unweighted sum, shuffled mixed batches, no grad clip
    "baseline": {"depth_loss": "l1", "balanced_sampling": False, "balanced_loss": False, "grad_clip": None,
                 "plan_scale": 1.0},
    # tuned candidate: log-depth (scale-balanced across near/far), per-dataset balanced sampling and
    # loss weighting, plan normalised by horizon scale, grad clip 1.0
    "tuned": {"depth_loss": "log_l1", "balanced_sampling": True, "balanced_loss": True, "grad_clip": 1.0,
              "plan_scale": "auto"},
}


def balanced_weights(scale_by_ds: dict[str, float]) -> dict[str, float]:
    """Inverse-scale weights normalised to mean 1 over datasets."""
    inv = {k: 1.0 / max(float(v), 1e-6) for k, v in scale_by_ds.items()}
    m = sum(inv.values()) / max(len(inv), 1)
    return {k: v / m for k, v in inv.items()}


def _depth_loss(pred, tgt, valid, kind):
    import torch
    if kind == "log_l1":
        p = torch.log(torch.clamp(pred, min=0.1))
        g = torch.log(torch.clamp(tgt, min=0.1))
    else:
        p, g = pred, tgt
    e = torch.abs(p - g) * valid
    return e.sum() / torch.clamp(valid.sum(), min=1.0)


def _occ_loss(logit, tgt, obs):
    import torch
    import torch.nn.functional as F
    w = torch.clamp(obs + tgt, max=1.0)  # supervise observed cells and occupied cells
    e = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * w
    return e.sum() / torch.clamp(w.sum(), min=1.0)


def _plan_loss(pred, tgt, valid, scale):
    import torch
    e = torch.abs(pred - tgt) / scale * valid[..., None]
    return e.sum() / torch.clamp(valid.sum() * 3.0, min=1.0)


def _predict(model, data, idx=None):
    import torch
    model.eval()
    with torch.no_grad():
        x = data["rgb"] if idx is None else data["rgb"][idx]
        d, o, p = model(x)
        d = torch.nn.functional.softplus(d) * 10.0
        o = torch.sigmoid(o)
    model.train()
    return d, o, p


def evaluate(model, data, depth_kind="l1") -> dict[str, Any]:
    import torch
    out: dict[str, Any] = {}
    nan_count = 0
    d, o, p = _predict(model, data)
    for tns in (d, o, p):
        nan_count += int((~torch.isfinite(tns)).sum())
    dn, on, pn = d.numpy(), o.numpy(), p.numpy()
    for name in ("beamng", "spectra", "combined"):
        sel = np.ones(len(data["ds"]), bool) if name == "combined" else data["ds"] == name
        if not sel.any():
            continue
        dd = data["depth"].numpy()[sel]; dv = data["dvalid"].numpy()[sel] > 0
        pd = dn[sel]
        v = dv & np.isfinite(dd)
        loss_d = float(np.abs((np.log(np.clip(pd[v], 0.1, None)) - np.log(np.clip(dd[v], 0.1, None))) if depth_kind == "log_l1"
                              else (pd[v] - dd[v])).mean()) if v.any() else float("nan")
        mae = float(np.abs(pd[v] - dd[v]).mean()) if v.any() else float("nan")
        absrel = float((np.abs(pd[v] - dd[v]) / np.maximum(dd[v], 0.1)).mean()) if v.any() else float("nan")
        ratio = pd[v] / np.maximum(dd[v], 1e-3) if v.any() else np.array([float("nan")])
        occ = data["occ"].numpy()[sel]; obs = data["oobs"].numpy()[sel]
        po = on[sel]
        w = np.clip(obs + occ, 0, 1)
        bce = float((-(occ * np.log(np.clip(po, 1e-6, 1)) + (1 - occ) * np.log(np.clip(1 - po, 1e-6, 1))) * w).sum() / max(w.sum(), 1))
        pb = po > 0.5; gb = occ > 0.5
        iou = float((pb & gb).sum() / max((pb | gb).sum(), 1))
        # forward-axis profile correlation (row = forward)
        fc = _corr((po > 0.5).mean(axis=(0, 2)), gb.mean(axis=(0, 2)))
        lc = _corr((po > 0.5).mean(axis=(0, 1)), gb.mean(axis=(0, 1)))
        pl = data["plan"].numpy()[sel]; pv = data["pvalid"].numpy()[sel] > 0
        pp = pn[sel]
        l1 = float(np.abs(pp - pl)[pv].mean()) if pv.any() else float("nan")
        ade = float(np.linalg.norm(pp[:, :, :2] - pl[:, :, :2], axis=-1)[pv].mean()) if pv.any() else float("nan")
        mv = pv & (pl[:, :, 1] > 0.5)
        fsign = float((pp[:, :, 1][mv] > 0).mean()) if mv.any() else float("nan")
        lat_sel = pv & (np.abs(pl[:, :, 0]) > 0.2)
        lsign = float((np.sign(pp[:, :, 0][lat_sel]) == np.sign(pl[:, :, 0][lat_sel])).mean()) if lat_sel.any() else float("nan")
        gscale = float(np.median(np.abs(pl[:, :, 1][pv]))) if pv.any() else float("nan")
        pscale = float(np.median(np.abs(pp[:, :, 1][pv]))) if pv.any() else float("nan")
        out[name] = {
            "n": int(sel.sum()),
            "depth": {"loss": loss_d, "mae_m": mae, "absrel": absrel,
                      "scale_ratio_median": float(np.median(ratio)), "scale_ratio_min": float(np.min(ratio)),
                      "scale_ratio_max": float(np.max(ratio)), "pred_negative_frac": float((pd < 0).mean()),
                      "gt_median_m": float(np.median(dd[v])) if v.any() else float("nan"),
                      "pred_median_m": float(np.median(pd[v])) if v.any() else float("nan")},
            "occ": {"bce": bce, "iou": iou, "gt_positive_rate": float(gb.mean()), "pred_positive_rate": float(pb.mean()),
                    "pred_min": float(po.min()), "pred_max": float(po.max()),
                    "forward_profile_corr": fc, "lateral_profile_corr": lc},
            "plan": {"l1": l1, "ade_m": ade, "forward_sign_agreement": fsign, "lateral_sign_consistency": lsign,
                     "scale_ratio": (pscale / gscale) if gscale and np.isfinite(gscale) and gscale > 0 else float("nan"),
                     "valid_frac": float(pv.mean())},
        }
        flags = []
        if out[name]["depth"]["pred_negative_frac"] > 0:
            flags.append("pred depth negative")
        sr = out[name]["depth"]["scale_ratio_median"]
        if not (0.1 < sr < 10.0):
            flags.append(f"pred depth scale ratio {sr:.3f}")
        if np.isfinite(fsign) and fsign < 0.9:
            flags.append(f"pred forward sign agreement {fsign:.3f}")
        out[name]["flags"] = flags
    out["nan_count"] = nan_count
    return out


def _total_loss_value(ev: dict, ds: str) -> float:
    e = ev[ds]
    return float(e["depth"]["loss"] + e["occ"]["bce"] + e["plan"]["l1"])


def train_setting(frames_b, frames_s, setting: str, steps: int, batch: int, seed: int, lr: float = 2e-3):
    import torch
    cfg = SETTINGS[setting]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(seed)
    allf = list(frames_b) + list(frames_s)
    data = _stack(allf)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    before = evaluate(model, data, cfg["depth_loss"])
    plan_scale = torch.ones(3)
    if cfg["plan_scale"] == "auto":
        pv = data["pvalid"] > 0
        sc = []
        for j in range(3):
            vals = torch.abs(data["plan"][..., j])[pv]
            sc.append(float(torch.median(vals)) if vals.numel() else 1.0)
        plan_scale = torch.tensor([max(s, 0.05 if j == 2 else 0.5) for j, s in enumerate(sc)])
    ib = np.where(data["ds"] == "beamng")[0]; is_ = np.where(data["ds"] == "spectra")[0]
    ds_w = {"beamng": 1.0, "spectra": 1.0}
    if cfg["balanced_loss"]:
        # per-dataset scale from the initial losses -> equal contribution
        ds_w = balanced_weights({k: max(_total_loss_value(before, k), 1e-3) for k in ("beamng", "spectra") if k in before})
    hist = []
    nan_count = 0
    half = max(1, batch // 2)
    model.train()
    for step in range(steps):
        if cfg["balanced_sampling"] and len(ib) and len(is_):
            idx = np.concatenate([rng.choice(ib, half), rng.choice(is_, batch - half)])
        else:
            idx = rng.choice(len(allf), min(batch, len(allf)), replace=False)
        x = data["rgb"][idx]
        d, o, p = model(x)
        d = torch.nn.functional.softplus(d) * 10.0
        loss = torch.zeros(())
        for name, ids in (("beamng", ib), ("spectra", is_)):
            m = np.isin(idx, ids)
            if not m.any():
                continue
            mt = torch.from_numpy(m)
            ii = torch.from_numpy(idx[m])
            ld = _depth_loss(d[mt], data["depth"][ii], data["dvalid"][ii], cfg["depth_loss"])
            lo = _occ_loss(o[mt], data["occ"][ii], data["oobs"][ii])
            lp = _plan_loss(p[mt], data["plan"][ii], data["pvalid"][ii], plan_scale)
            loss = loss + ds_w.get(name, 1.0) * (ld + lo + lp)
        if not torch.isfinite(loss):
            nan_count += 1
        opt.zero_grad()
        loss.backward()
        for prm in model.parameters():
            if prm.grad is not None:
                nan_count += int((~torch.isfinite(prm.grad)).sum())
        if cfg["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        hist.append(float(loss.detach()))
    after = evaluate(model, data, cfg["depth_loss"])
    nan_count += before["nan_count"] + after["nan_count"]
    res = {"config": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in cfg.items()},
           "plan_scale": [float(s) for s in plan_scale], "dataset_weights": ds_w,
           "before": {k: v for k, v in before.items() if k != "nan_count"},
           "after": {k: v for k, v in after.items() if k != "nan_count"},
           "nan_count": nan_count, "train_loss_first": hist[0] if hist else None, "train_loss_last": hist[-1] if hist else None,
           "loss": {}}
    for ds in ("beamng", "spectra", "combined"):
        if ds in before and ds in after:
            res["loss"][ds] = {"initial": _total_loss_value(before, ds), "final": _total_loss_value(after, ds)}
    return res


def run_smoke(frames_b, frames_s, steps: int = 300, batch: int = 16, seed: int = 0,
              settings=("baseline", "tuned")) -> dict[str, Any]:
    import torch
    t0 = time.time()
    out = {"device": "cpu", "torch": torch.__version__, "n_beamng": len(frames_b), "n_spectra": len(frames_s),
           "steps": steps, "batch": batch, "plan_horizons_s": list(PLAN_T), "settings": {}}
    for s in settings:
        out["settings"][s] = train_setting(frames_b, frames_s, s, steps, batch, seed)
    out["wall_s"] = time.time() - t0
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return out


def compare_settings(res: dict) -> dict[str, Any]:
    rows = []
    for st, r in res["settings"].items():
        for ds in ("beamng", "spectra", "combined"):
            if ds not in r["loss"]:
                continue
            b, a = r["before"][ds], r["after"][ds]
            rows.append({
                "setting": st, "dataset": ds,
                "loss_before": r["loss"][ds]["initial"], "loss_after": r["loss"][ds]["final"],
                "depth_mae_before": b["depth"]["mae_m"], "depth_mae_after": a["depth"]["mae_m"],
                "depth_absrel_before": b["depth"]["absrel"], "depth_absrel_after": a["depth"]["absrel"],
                "depth_scale_after": a["depth"]["scale_ratio_median"],
                "occ_iou_before": b["occ"]["iou"], "occ_iou_after": a["occ"]["iou"],
                "occ_bce_before": b["occ"]["bce"], "occ_bce_after": a["occ"]["bce"],
                "plan_ade_before": b["plan"]["ade_m"], "plan_ade_after": a["plan"]["ade_m"],
                "plan_fwd_sign_after": a["plan"]["forward_sign_agreement"],
                "plan_scale_after": a["plan"]["scale_ratio"],
            })
    keys = ["setting", "dataset", "loss_before", "loss_after", "depth_mae_before", "depth_mae_after",
            "depth_absrel_after", "depth_scale_after", "occ_iou_before", "occ_iou_after", "plan_ade_before",
            "plan_ade_after", "plan_fwd_sign_after", "plan_scale_after"]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for row in rows:
        md.append("| " + " | ".join(fmt(row[k]) for k in keys) + " |")
    return {"rows": rows, "markdown": "\n".join(md)}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra-dir", default=DEFAULT_SPECTRA)
    ap.add_argument("--beamng-dir", default=DEFAULT_BEAMNG)
    ap.add_argument("--synthetic", action="store_true", help="synthetic fixtures only (CI, no data)")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    try:
        t0 = time.time()
        labels = {}
        tmp = None
        if a.synthetic:
            tmp = tempfile.mkdtemp(prefix="spectra_align_syn_")
            b = load_beamng(write_synthetic_beamng(Path(tmp) / "beamng"), a.max_frames)
            s = load_spectra(write_synthetic_spectra(Path(tmp) / "spectra"), a.max_frames)
            labels = {"beamng": "synthetic", "spectra": "synthetic"}
        else:
            b = load_beamng(a.beamng_dir, a.max_frames)
            labels["beamng"] = f"real {a.beamng_dir}"
            if _find_spectra_seq(Path(a.spectra_dir)) is not None:
                s = load_spectra(a.spectra_dir, a.max_frames)
                labels["spectra"] = f"real {a.spectra_dir}"
            else:
                tmp = tempfile.mkdtemp(prefix="spectra_align_syn_")
                s = load_spectra(write_synthetic_spectra(Path(tmp) / "spectra"), a.max_frames)
                labels["spectra"] = "SYNTHETIC-SPECTRA (real sample not present)"
            if not len(b):
                tmp = tmp or tempfile.mkdtemp(prefix="spectra_align_syn_")
                b = load_beamng(write_synthetic_beamng(Path(tmp) / "beamng"), a.max_frames)
                labels["beamng"] = "SYNTHETIC-BEAMNG (no clips found)"
        if not len(s):
            # sequence found but every frame gated out (no depth / bad depth / no pose): clear diagnostic, no IndexError
            print(f"ERROR: no valid SPECTRA frames from {labels.get('spectra')} (stats={dict(s.stats)})", file=sys.stderr)
            raise SystemExit(2)
        if not len(b):
            print(f"ERROR: no valid BeamNG frames (stats={dict(b.stats)})", file=sys.stderr)
            raise SystemExit(2)
        res = run_smoke(b, s, steps=a.steps, batch=a.batch, seed=a.seed)
        res["sources"] = labels
        res["loader_stats"] = {"beamng": b.stats, "spectra": s.stats}
        res["label_alignment"] = {"beamng": label_alignment_report(b), "spectra": label_alignment_report(s)}
        res["negative_injections"] = {}
        for ds_name, ds in (("beamng", b), ("spectra", s)):
            res["negative_injections"][ds_name] = {
                k: {"caught": not (r := label_alignment_report(inject(ds, k), ref=ds))["ok"], "flags": r["flags"]}
                for k in ("pose_forward_flip", "pose_lateral_flip", "pose_axes_swap", "enu_unconverted", "depth_mm",
                          "depth_sign_flip", "nan_frame", "occ_axes_swap", "occ_out_of_bounds")}
        cmp_ = compare_settings(res)
        res["comparison"] = cmp_["rows"]
        res["wall_total_s"] = time.time() - t0
        res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        res["host"] = platform.node()
        js = json.dumps(_jsonable(res), indent=1)
        if a.out_json:
            Path(a.out_json).write_text(js)
        if a.out_md:
            Path(a.out_md).write_text(cmp_["markdown"] + "\n")
        print(js)
        print(cmp_["markdown"])

    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)   # synthetic fixture dir, never leaked

if __name__ == "__main__":
    main()
