#!/usr/bin/env python3
"""Offline far-chase Reality View preview from a recorded box clip (GT DEPTH PREVIEW, not live).

Reads all 8 cameras (RGB + the recorder's sim planar depth + sim sem) of a ``collect_scene_lanes``
clip, unprojects every returned pixel (no distance limit: only the sensor's no-return sentinel,
sky and the ego body are skipped), motion-compensates slower cameras into the current ego frame
with the recorded state pose, and renders the ``far`` chase preset with the ego mesh and an
ice-blue ribbon along the recorded future ego track (next 10 s; a recording, not a planner).

Sim depth and sem are ground truth: this tool is offline only, labels every frame
"GT DEPTH PREVIEW", and is not part of any live path. Live RV stays the placeholder until a
depth head is exported (docs/specs/reality_view_3dgs.md step 0).

  python3 scripts/rv_far_preview.py --clip <clip dir> --out <dir> --start 600 --frames 100 \
      --stills 0,50,99 --mask all --fps 10
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.debug.vehicle_origin import ego_model_from_collect, ref_in_origin_frame_m  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import (  # noqa: E402
    FAR_CHASE_FOV_V_DEG,
    FAR_CHASE_PITCH_DEG,
    FAR_CHASE_POS_M,
    CameraPose,
    chase_pose_preset,
)
from python.viz.rv_ego_model import load_ego_mesh, render_ego_layer, composite  # noqa: E402

RIG = ("narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")
RIBBON_HORIZON_S = 10.0
MAX_STALE_S = 3.0
NOSE_Y_M = 2.4
STRIDE = 2
POINT_BUDGET = 2_000_000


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
        self.dir = clip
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


def gather(clip: Clip, i: int, mask_mode: str, road: set[int]):
    pts_l, col_l, foot_l, lab_l, used = [], [], [], [], {}
    sky = clip.sem.get("SKY", -999)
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
        keep = sem != sky
        if mask_mode == "road":
            keep &= np.isin(sem, list(road))
        view = F.SourceFrame(cam=clip.source_pose(cid), rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth_m=depth,
                             keep_mask=keep, stride=STRIDE, labels=sem)
        p, c, f = F.unproject_unbounded(view)
        lab = F.unproject_labels(view)
        body = F.outside_ego_body(p)
        p, c, f, lab = p[body], c[body], f[body], lab[body]
        if j != i:
            p = clip.to_origin(clip.to_world(p, j), i)
        pts_l.append(p)
        col_l.append(c)
        foot_l.append(f)
        lab_l.append(lab)
        used[cid] = int(i - j)
    pts = np.concatenate(pts_l)
    cols = np.concatenate(col_l)
    foot = np.concatenate(foot_l)
    labs = np.concatenate(lab_l)
    keep = F.budget_indices(pts.shape[0], POINT_BUDGET)
    return pts[keep], cols[keep], foot[keep], labs[keep], used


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--stills", default="0")
    ap.add_argument("--mask", choices=("all", "road"), default="all")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()

    clip = Clip(Path(a.clip))
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    chase = chase_pose_preset("far", a.width, a.height)
    mesh = load_ego_mesh()
    ego_layer = render_ego_layer(mesh, chase) if mesh is not None else None
    road = road_classes(clip.sem)
    stills = {int(s) for s in a.stills.split(",") if s.strip()}
    end = min(len(clip.rows), a.start + a.frames)
    drive_s = clip.t[end - 1] - clip.t[a.start]
    playback = drive_s / max((end - a.start) / a.fps, 1e-9)
    metrics = []
    for n, i in enumerate(range(a.start, end)):
        t0 = time.time()
        pts, cols, foot, labs, used = gather(clip, i, a.mask, road)
        sc = F.render_splats(pts, cols, foot, chase, labels=labs)
        img = sc.rgb.copy()
        tr = future_track(clip, i)
        rrgb, ralpha, _ = F.render_ribbon_layer(tr, chase, sc.depth_m, sc.observed, scene_height_m=sc.height_m)
        F.composite_ribbon(img, rrgb, ralpha)
        if ego_layer is not None:
            composite(img, ego_layer)
        on = ralpha > 0
        on_obs = on & sc.observed
        on_road = on_obs & np.isin(sc.label, list(road))
        dist = np.linalg.norm(pts[:, :2], axis=1)
        spd = float(clip.rows[i]["ego"]["speed_mps"])
        m = {
            "i": i, "t_s": round(float(clip.t[i] - clip.t[0]), 3), "points": int(pts.shape[0]),
            "rendered_points": sc.point_count, "max_point_dist_m": round(float(dist.max()), 1),
            "points_over_150m": int((dist > 150).sum()), "points_over_300m": int((dist > 300).sum()),
            "cams": used, "ribbon_px": int(on.sum()), "ribbon_on_observed_px": int(on_obs.sum()),
            "ribbon_on_road_frac_of_observed": round(float(on_road.sum()) / max(int(on_obs.sum()), 1), 4),
            "ribbon_len_m": round(float(np.sum(np.linalg.norm(np.diff(tr[:, :2], axis=0), axis=1))) if len(tr) > 1 else 0.0, 1),
            "rgb_finite": bool(np.isfinite(sc.depth_m).all()), "speed_mps": round(spd, 2),
            "render_s": None,
        }
        hud(
            img,
            [f"REALITY VIEW  far chase {FAR_CHASE_POS_M} m  pitch {FAR_CHASE_PITCH_DEG:g}  vfov {FAR_CHASE_FOV_V_DEG:g}",
             f"{spd * 2.23694:4.0f} mph   {clip.dir.name}  tick {i}"],
            "GT DEPTH PREVIEW (sim depth) - offline, not live",
            [f"{len(used)} cams  {pts.shape[0]:,} pts  farthest {m['max_point_dist_m']:.0f} m  >150 m: {m['points_over_150m']:,}  no distance limit  mask: {'road only' if a.mask == 'road' else 'all but sky'}",
             f"ribbon = recorded future ego path (next {RIBBON_HORIZON_S:g} s), not a planner   playback x{playback:.1f}"],
        )
        cv2.imwrite(str(out / "frames" / f"{n:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if n in stills:
            cv2.imwrite(str(out / f"still_tick{i:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        m["render_s"] = round(time.time() - t0, 2)
        metrics.append(m)
        print(json.dumps(m), flush=True)
    (out / "metrics.json").write_text(json.dumps({
        "clip": str(clip.dir), "start": a.start, "end": end - 1, "mask": a.mask, "fps": a.fps,
        "drive_s": round(float(drive_s), 2), "playback_x": round(playback, 2), "ref_in_origin_m": clip.ref.tolist(),
        "ref_source": clip.ref_src, "chase": {"pos": FAR_CHASE_POS_M, "pitch": FAR_CHASE_PITCH_DEG, "vfov": FAR_CHASE_FOV_V_DEG,
                                              "far_m": chase.far_m}, "frames": metrics}, indent=1))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(out / "frames" / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "rv_far.mp4")], check=True)
    print("wrote", out / "rv_far.mp4")


if __name__ == "__main__":
    main()
