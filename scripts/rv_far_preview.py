#!/usr/bin/env python3
"""Offline far-chase Reality View preview from a recorded box clip (GT DEPTH PREVIEW, not live).

Reads all 8 cameras (RGB + the recorder's sim planar depth + sim sem) of a ``collect_scene_lanes``
clip and unprojects EVERY returned pixel (stride 1; no distance limit: only the sensor's no-return
sentinel, sky class and the ego body are skipped). Slower cameras use their latest frame and are
motion-compensated into the current ego frame with the recorded state pose. The ``far`` chase preset
is rendered with the ego mesh and a ribbon along the recorded future ego track (next 10 s; a
recording, not a planner). The ribbon is the ansr42 planner-ribbon look (solid glowing green band that
fades with distance) by default; ``--ribbon ice`` selects GVD ice-blue.

Style is ``photo`` (camera pixel colours). Sim depth and sem are ground truth: this tool is offline
only, labels every frame "GT DEPTH PREVIEW", and is not part of any live path. Live RV stays the
placeholder until a depth head is exported (docs/specs/reality_view_3dgs.md step 0).

  python3 scripts/rv_far_preview.py --clip <clip dir> --out <dir> --start 600 --frames 100 \
      --stills 0,50,99 --mask all --fps 10 [--ribbon green|ice] [--ribbon-check]
"""
from __future__ import annotations

import argparse
import json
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
from python.viz.rv_ego_model import composite, load_ego_mesh, render_ego_layer  # noqa: E402

RIG = F.RV_FAR_RIG
STYLE = "photo"
RIBBON_HORIZON_S = 10.0
MAX_STALE_S = 3.0
NOSE_Y_M = 2.4
STRIDE = 1  # every pixel; a stride would drop pixels while the budget below is unused
POINT_BUDGET = 2_000_000  # uniform per-point thinning only if the merged cloud exceeds this (never by distance)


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


def make_chase(width: int, height: int) -> CameraPose:
    """The far chase preset ((0,-14,7), pitch -11, vfov 50; far plane 1e6 m)."""
    return chase_pose_preset("far", width, height)


def gather(clip: Clip, i: int, mask_mode: str, road: set[int]):
    """All 8 cameras (latest frame <= tick i) -> (MergedCloud, {cam: lag in ticks})."""
    sky = clip.sem.get("SKY", -999)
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
        keep = sem != sky
        if mask_mode == "road":
            keep &= np.isin(sem, list(road))
        view = F.SourceFrame(cam=clip.source_pose(cid), rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth_m=depth,
                             keep_mask=keep, stride=STRIDE, labels=sem)
        tf = None if j == i else F.stale_transform(clip.rot[i], clip.pos[i], clip.rot[j], clip.pos[j], clip.ref)
        items.append((cid, view, tf))
        used[cid] = int(i - j)
    return F.merge_cameras(items, POINT_BUDGET), used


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


def render_tick(clip: Clip, i: int, chase: CameraPose, ego_layer, mask_mode: str, road: set[int],
                ribbon_style: str, playback: float):
    """One preview frame: (RGB uint8 image, metrics dict)."""
    t0 = time.time()
    cloud, used = gather(clip, i, mask_mode, road)
    pts = cloud.pts
    sc = F.render_splats(pts, cloud.cols, cloud.foot, chase, labels=cloud.labels)
    img = sc.rgb.copy()
    tr = future_track(clip, i)
    rrgb, ralpha, rdepth = F.render_ribbon_layer(tr, chase, sc.depth_m, sc.observed, scene_height_m=sc.height_m,
                                                 style=ribbon_style)
    F.composite_ribbon(img, rrgb, ralpha)
    if ego_layer is not None:
        composite(img, ego_layer)
    core = rdepth > 0
    on_obs = core & sc.observed
    on_road = on_obs & np.isin(sc.label, list(road))
    dist = np.linalg.norm(pts[:, :2], axis=1) if pts.shape[0] else np.zeros(1)
    spd = float(clip.rows[i]["ego"]["speed_mps"])
    n_core = int(core.sum())
    m = {
        "i": i, "t_s": round(float(clip.t[i] - clip.t[0]), 3), "points": int(pts.shape[0]),
        "rendered_points": sc.point_count, "max_point_dist_m": round(float(dist.max()), 1),
        "points_over_150m": int((dist > 150).sum()), "points_over_300m": int((dist > 300).sum()),
        "cams": used, "ribbon_core_px": n_core, "ribbon_on_observed_px": int(on_obs.sum()),
        "ribbon_unobserved_frac": round(1.0 - float(on_obs.sum()) / max(n_core, 1), 4) if n_core else 0.0,
        "ribbon_on_road_frac_of_observed": round(float(on_road.sum()) / max(int(on_obs.sum()), 1), 4),
        "ribbon_len_m": round(float(np.sum(np.linalg.norm(np.diff(tr[:, :2], axis=0), axis=1))) if len(tr) > 1 else 0.0, 1),
        "rgb_finite": bool(np.isfinite(sc.depth_m).all()), "speed_mps": round(spd, 2),
        "style": STYLE, "ribbon_style": ribbon_style, "render_s": None,
    }
    hud(
        img,
        [f"REALITY VIEW  far chase {FAR_CHASE_POS_M} m  pitch {FAR_CHASE_PITCH_DEG:g}  vfov {FAR_CHASE_FOV_V_DEG:g}",
         f"{spd * 2.23694:4.0f} mph   {clip.dir.name}  tick {i}"],
        "GT DEPTH PREVIEW (sim depth) - offline, not live",
        [f"{len(used)} cams  {pts.shape[0]:,} pts  farthest {m['max_point_dist_m']:.0f} m  >150 m: {m['points_over_150m']:,}  no distance limit  mask: {'road only' if mask_mode == 'road' else 'all but sky'}",
         f"ribbon = recorded future ego path (next {RIBBON_HORIZON_S:g} s), not a planner   playback x{playback:.1f}"],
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
    ap.add_argument("--stills", default="0")
    ap.add_argument("--mask", choices=("all", "road"), default="all")
    ap.add_argument("--ribbon", choices=tuple(F.RIBBON_STYLES), default=F.DEFAULT_RIBBON_STYLE)
    ap.add_argument("--ribbon-check", action="store_true", help="write ribbon-in-source-cam overlays for the stills")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    clip = Clip(Path(a.clip))
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    chase = make_chase(a.width, a.height)
    mesh = load_ego_mesh()
    ego_layer = render_ego_layer(mesh, chase) if mesh is not None else None
    road = road_classes(clip.sem)
    stills = {int(s) for s in a.stills.split(",") if s.strip()}
    end = min(len(clip.rows), a.start + a.frames)
    drive_s = clip.t[end - 1] - clip.t[a.start]
    playback = drive_s / max((end - a.start) / a.fps, 1e-9)
    metrics, checks = [], {}
    for n, i in enumerate(range(a.start, end)):
        img, m = render_tick(clip, i, chase, ego_layer, a.mask, road, a.ribbon, playback)
        cv2.imwrite(str(out / "frames" / f"{n:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if n in stills:
            cv2.imwrite(str(out / f"still_tick{i:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if a.ribbon_check:
                panel, fr = ribbon_check_image(clip, i, road, a.ribbon)
                if panel is not None:
                    cv2.imwrite(str(out / f"ribbon_check_tick{i:05d}.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                checks[str(i)] = fr
        metrics.append(m)
        print(json.dumps(m), flush=True)
    (out / "metrics.json").write_text(json.dumps({
        "clip": str(clip.dir), "start": a.start, "end": end - 1, "mask": a.mask, "style": STYLE,
        "ribbon_style": a.ribbon, "fps": a.fps, "stride": STRIDE, "point_budget": POINT_BUDGET,
        "drive_s": round(float(drive_s), 2), "playback_x": round(playback, 2), "ref_in_origin_m": clip.ref.tolist(),
        "ref_source": clip.ref_src, "chase": {"pos": FAR_CHASE_POS_M, "pitch": FAR_CHASE_PITCH_DEG, "vfov": FAR_CHASE_FOV_V_DEG,
                                              "far_m": chase.far_m},
        "ribbon_vs_sem_in_source_cams": checks, "frames": metrics}, indent=1))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(out / "frames" / "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "rv_far.mp4")], check=True)
    print("wrote", out / "rv_far.mp4")


if __name__ == "__main__":
    main()
