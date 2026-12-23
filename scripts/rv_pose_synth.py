#!/usr/bin/env python3
"""Synthetic clip with a KNOWN per-camera capture lag, for rv-pose-at-capture (Tracer). Synthetic data only; numpy + cv2.

An analytic textured ground plane (z = 0) seen by a small rig; the ego drives a curve at ~15 m/s. A frame of camera X stored in row j was rendered at the pose of
sim time (row sim_t - lag[X]): lag > 0 = the frame is older than the row's pose. The row's own pose is the one at row sim_t, so the recorded pose is wrong by exactly lag[X]
for every lagged camera, and that is what the pose table has to find. Wall times are jittered 0.12-0.34 s per row (the real clip015 pathology); they are never a pose clock.

  write_clip(dir, lags, n_rows=46, seed=20261216) -> rows     (state.jsonl, cameras.json, collect.json, sem_classes.json, raw/<cam>/000/NNNNNN.png and <cam>_depth)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

W, H, FOV = 96, 72, 60.0
FX = (W / 2) / math.tan(math.radians(FOV / 2))
K = (FX, FX, W / 2, H / 2)
WALL_SEED = 20261216
SPEED_MPS = 30.0  # prereg 10.2: the ego speed of the synthetic scene (raised from 15 so uncorrected poses fail the warp precondition)
RIG = {  # id: (pos_m, direction, up) in the vehicle-origin frame (+X right, +Y forward, +Z up)
    "main": ((0.0, 1.2, 1.26), (0.0, 0.9945, -0.1045), (0.0, 0.1045, 0.9945)),
    "narrow": ((0.3, 1.2, 1.30), (0.08, 0.9903, -0.1130), (0.0, 0.1130, 0.9936)),
    "wide": ((-0.3, 1.2, 1.20), (-0.08, 0.9903, -0.1130), (0.0, 0.1130, 0.9936)),
    "narrowB": ((0.5, 1.2, 1.34), (0.10, 0.9899, -0.1100), (0.0, 0.1100, 0.9939)),
}
FRAMED = ("main", "narrow", "wide", "narrowB")


def pose_fn(s: float, speed: float = SPEED_MPS):
    """Analytic ego pose at sim time s: (pos, dir, up)."""
    pos = np.array([12.0 * math.sin(0.25 * s), speed * s, 0.0])
    d = np.array([3.0 * math.cos(0.25 * s), speed, 0.0])
    up = np.array([0.02 * math.sin(0.7 * s), 0.03 * math.cos(0.5 * s), 1.0])
    return pos, d / np.linalg.norm(d), up / np.linalg.norm(up)


def make_rows(n: int, sim_dt: float = 0.1, seed: int = WALL_SEED, speed: float = SPEED_MPS) -> list[dict]:
    rng = np.random.default_rng(seed)
    wall = 5000.0
    rows = []
    for j in range(n):
        s = 10.0 + sim_dt * j
        pos, d, up = pose_fn(s, speed)
        wall += float(rng.uniform(0.12, 0.34))
        rows.append({"i": j, "t": wall, "ego": {"pos": pos.tolist(), "dir": d.tolist(), "up": up.tolist(), "sim_t": s, "speed_mps": speed}, "cams": {}})
    return rows


def render(cam: str, s: float, ref, speed: float = SPEED_MPS, phase=(0.0, 0.0, 0.0)):
    """(uint8-range float image HxWx3, planar depth HxW m) of camera cam with the ego at sim time s."""
    from python.viz import rv_pose_time as PT
    pos, d, up = pose_fn(s, speed)
    rot = PT.ego_rot(d, up)
    cp, cd, cu = (np.asarray(x, float) for x in RIG[cam])
    org = (cp - np.asarray(ref, float)) @ rot + pos
    fwd = cd @ rot
    fwd /= np.linalg.norm(fwd)
    upw = cu @ rot
    right = np.cross(fwd, upw)
    right /= np.linalg.norm(right)
    upw = np.cross(right, fwd)
    ys, xs = np.mgrid[0:H, 0:W]
    ray = fwd[None, None] + ((xs + 0.5 - K[2]) / K[0])[..., None] * right - ((ys + 0.5 - K[3]) / K[1])[..., None] * upw
    ok = ray[..., 2] < -1e-3
    t = np.where(ok, -org[2] / np.where(ok, ray[..., 2], -1.0), np.nan)
    hit = org + t[..., None] * ray
    x, y = hit[..., 0], hit[..., 1]
    img = np.stack([128 + 50 * np.sin(0.9 * x + 0.35 * y) + 35 * np.sin(1.7 * x - 0.8 * y + 1.0) + 25 * np.sin(0.45 * y + 2.0 * x * 0.3 + p + ph) for p, ph in zip((0.0, 1.0, 2.0), phase)], -1)
    return np.where(ok[..., None], img, 0.0), np.where(ok, t, np.nan)


def write_clip(out: Path, lags: dict[str, float], n_rows: int = 46, seed: int = WALL_SEED, speed: float = SPEED_MPS) -> list[dict]:
    # prereg 12.2: a non-default seed also shifts the three texture phases (drawn from its own rng); the default seed keeps the phases exactly as before
    """Write the clip (frames of every camera in FRAMED, every row). lags: cam -> injected lag in s (missing = 0)."""
    import cv2
    import rv_far_preview as P
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cams = [{"id": cid, "pos_m": list(pos), "direction": list(d), "up": list(up), "far_m": 300.0, "resolution": [W, H],
             "intrinsics": {"model": "pinhole", "fx": K[0], "fy": K[1], "cx": K[2], "cy": K[3]}} for cid, (pos, d, up) in RIG.items()]
    (out / "cameras.json").write_text(json.dumps({"cameras": cams}))
    (out / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (out / "sem_classes.json").write_text(json.dumps({"classes": {"0": "unknown", "21": "SKY"}}))
    rows = make_rows(n_rows, seed=seed, speed=speed)
    (out / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    phase = (0.0, 0.0, 0.0) if seed == WALL_SEED else tuple(float(x) for x in np.random.default_rng(seed).uniform(0.0, 2.0 * math.pi, 3))
    ref = np.asarray(P.Clip(out).ref, float)  # the vehicle-origin node the loader derives; render with the same one
    for r in rows:
        j, s = r["i"], r["ego"]["sim_t"]
        for cid in FRAMED:
            img, dep = render(cid, s - float(lags.get(cid, 0.0)), ref, speed, phase)
            for kind, arr in (("", np.clip(img, 0, 255).astype(np.uint8)), ("_depth", np.where(np.isfinite(dep), np.clip(dep * 100.0, 0, 29999), 30000).astype(np.uint16))):
                rel = f"raw/{cid}{kind}/000/{j:06d}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(out / rel), arr)
                r["cams"][cid + kind] = {"file": rel}
    (out / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows
