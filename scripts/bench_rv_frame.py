#!/usr/bin/env python3
"""Offline per-frame cost harness for the Reality View far-chase preview path (CPU only, JSON on stdout).

Replays N ticks of a deterministic synthetic 8-camera clip (same camera rig and file layout as
scripts/test_rv_far_preview.py, but a configurable size with a road/nature/sky/vehicle depth layout) through
``scripts/rv_far_preview.render_tick`` and reports, per frame: wall ms of the whole tick, stage-level ms
(inclusive and exclusive, median and p90 over the measured frames) via ``time.perf_counter`` wrappers around the
pipeline functions, and the process peak RSS (``resource.getrusage`` ru_maxrss). The wrappers only time; they never
change arguments or results. Stages that do not exist on the code version being measured are skipped, so the same
script runs unmodified on main and on the opt-in branches (--far-at-cap, --memory-mode world are passed only when
the version supports them).

  python3 scripts/bench_rv_frame.py --prepare --clip-dir /tmp/rvperf_clip          # build the synthetic clip once
  python3 scripts/bench_rv_frame.py --clip-dir /tmp/rvperf_clip --frames 8          # measure, JSON to stdout
  python3 scripts/bench_rv_frame.py --clip-dir /tmp/rvperf_clip --frames 3 --hash-frames   # + sha256 of each output frame

``--hash-frames`` adds the sha256 of every output RGB frame, for before/after output-equivalence checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

CAMS = {  # id: (pos, yaw, pitch, fov_v, every-n-ticks); same rig as test_rv_far_preview.CAMS
    "narrow": ((0.03, 1.2, 1.28), 0.0, -4.0, 21.4, 1),
    "main": ((0.0, 1.2, 1.26), 0.0, -6.0, 34.0, 1),
    "wide": ((-0.03, 1.2, 1.24), 0.0, -8.0, 88.7, 1),
    "pillarL": ((-0.88, 0.4, 1.18), -78.0, -6.0, 65.3, 2),
    "pillarR": ((0.88, 0.4, 1.18), 78.0, -6.0, 65.3, 2),
    "repeatL": ((-1.1, 0.0, 0.9), -150.0, -8.0, 55.4, 4),
    "repeatR": ((1.1, 0.0, 0.9), 150.0, -8.0, 55.4, 4),
    "rear": ((0.0, -2.25, 0.78), 180.0, -10.0, 80.0, 4),
}
SKY, NATURE, ASPHALT, CAR = 21, 12, 2, 7
FAR_M = 300.0
WARMUP = 12  # ticks that prime the memory before the first measured frame (main's --memory-warmup default)
TICK_DT_S = 0.5
STEP_M = 3.0  # ego advance per tick
TAIL = 4  # ticks after the last measured frame so the ribbon has a recorded future track


def build_clip(root: Path, width: int, height: int, ticks: int) -> Path:
    import cv2
    from python.viz.reality_view_c import camera_from_angles

    root.mkdir(parents=True, exist_ok=True)
    cams_json = []
    for cid, (pos, yaw, pitch, fov, _) in CAMS.items():
        p = camera_from_angles(cid, pos, yaw, pitch, fov, width, height)
        cams_json.append({
            "id": cid, "pos_m": list(pos), "yaw_deg": yaw, "pitch_deg": pitch, "fov_v": fov, "far_m": FAR_M,
            "resolution": [width, height], "direction": list(p.fwd), "up": list(p.up),
            "intrinsics": {"model": "pinhole", "fx": p.fx, "fy": p.fy, "cx": p.cx, "cy": p.cy},
        })
    (root / "cameras.json").write_text(json.dumps({"cameras": cams_json}))
    (root / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (root / "sem_classes.json").write_text(json.dumps(
        {"classes": {"0": "unknown", "2": "ASPHALT", "7": "CAR", "12": "NATURE", "21": "SKY"}}))
    v, u = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(0)
    rows = []
    for i in range(ticks):
        cams = {}
        for cid, (pos, _, pitch, fov, every) in CAMS.items():
            if i % every:
                continue
            hor = int(height * (0.5 - pitch / 180.0))  # horizon row
            fy = height / (2.0 * np.tan(np.radians(fov) / 2.0))
            depth = np.empty((height, width), np.uint16)
            sem = np.empty((height, width), np.uint8)
            sky_rows = max(hor - int(0.08 * height), 1)
            depth[:sky_rows] = int(FAR_M * 100)
            sem[:sky_rows] = SKY
            far = np.linspace(250.0, 80.0, max(hor - sky_rows, 1))
            depth[sky_rows:hor] = (far[:, None] * 100).astype(np.uint16)
            sem[sky_rows:hor] = NATURE
            vv = np.maximum(v[hor:] - hor + 1, 1).astype(np.float64)
            ground = np.clip(pos[2] * fy / vv, 3.0, 200.0)
            depth[hor:] = (ground * 100).astype(np.uint16)
            sem[hor:] = ASPHALT
            r0, r1 = hor + int(0.06 * height), hor + int(0.2 * height)  # a vehicle straight ahead, 18 m
            c0, c1 = int(0.42 * width), int(0.58 * width)
            depth[r0:r1, c0:c1] = 1800
            sem[r0:r1, c0:c1] = CAR
            base = (60 + 120 * (np.clip(depth.astype(np.float64) / 20000.0, 0, 1)))[..., None] * np.ones(3)
            base[..., 1] += (u[..., None][..., 0] * 40 // width + 5 * (i % 7))
            rgb = np.clip(base + rng.integers(0, 6, (height, width, 3)), 0, 255).astype(np.uint8)
            for kind, arr in (("", rgb), ("_depth", depth), ("_sem", sem)):
                rel = f"raw/{cid}{kind}/000/{i:06d}.png"
                f = root / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(f), arr)
                cams[cid + kind] = {"file": rel}
        rows.append({"i": i, "t": 100.0 + TICK_DT_S * i,
                     "ego": {"pos": [0.0, STEP_M * i, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
                             "speed_mps": STEP_M / TICK_DT_S}, "cams": cams})
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


class Timer:
    """Stack-based stage timer: inclusive and exclusive seconds per stage name, per frame."""

    def __init__(self):
        self.stack: list[list] = []  # [name, t0, child_time]
        self.incl: dict[str, float] = {}
        self.excl: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def wrap(self, name, fn):
        timer = self

        def timed(*a, **k):
            timer.stack.append([name, time.perf_counter(), 0.0])
            try:
                return fn(*a, **k)
            finally:
                _, t0, child = timer.stack.pop()
                dt = time.perf_counter() - t0
                timer.incl[name] = timer.incl.get(name, 0.0) + dt
                timer.excl[name] = timer.excl.get(name, 0.0) + dt - child
                timer.calls[name] = timer.calls.get(name, 0) + 1
                if timer.stack:
                    timer.stack[-1][2] += dt

        timed.__wrapped__ = fn
        return timed

    def reset(self):
        self.incl, self.excl, self.calls = {}, {}, {}


def install(timer: Timer, P, F, cv2, WM, RFD):
    """Wrap every known pipeline function that exists on this code version; return the stage names installed."""
    names = []

    def mod(m, attr, label):
        if m is not None and hasattr(m, attr):
            setattr(m, attr, timer.wrap(label, getattr(m, attr)))
            names.append(label)

    def meth(cls, attr, label):
        if cls is not None and attr in cls.__dict__:
            raw = cls.__dict__[attr]
            if isinstance(raw, classmethod):
                bound = getattr(cls, attr)
                setattr(cls, attr, staticmethod(timer.wrap(label, bound)))
            elif isinstance(raw, staticmethod):
                setattr(cls, attr, staticmethod(timer.wrap(label, raw.__func__)))
            else:
                setattr(cls, attr, timer.wrap(label, raw))
            names.append(label)

    mod(cv2, "imread", "io.imread")
    mod(P, "gather", "gather")
    mod(F, "unproject_unbounded", "gather.unproject")
    mod(F, "merge_cameras", "gather.merge_cameras")
    mod(P, "_sky_rays", "gather.sky_rays")
    mod(RFD, "far_to_cap", "gather.far_to_cap")
    mod(RFD, "merged_neighbours", "gather.merged_neighbours")
    mod(F, "render_splats", "render_splats")
    mod(P, "retexture", "retexture")
    mod(P, "small_hole_fill", "small_hole_fill")
    meth(getattr(F, "WorldMemory", None), "points", "memory.points")
    mod(F, "render_memory", "memory.render")
    mod(F, "fill_unobserved", "memory.fill_unobserved")
    meth(getattr(F, "SkyModel", None), "from_samples", "sky.model")
    mod(F, "sky_fill", "sky.fill")
    mod(F, "shadow_fill", "shadow.fill")
    mod(P, "update_memory", "memory.update")
    meth(getattr(F, "WorldMemory", None), "add", "memory.update.add")
    meth(getattr(WM, "WorldMap", None) if WM else None, "add", "memory.update.add")
    meth(getattr(WM, "WorldMap", None) if WM else None, "carve_views", "memory.update.carve")
    meth(getattr(WM, "WorldMap", None) if WM else None, "view_points", "memory.view_points")
    mod(P, "future_track", "ribbon.track")
    mod(F, "render_ribbon_layer", "ribbon.render")
    mod(F, "composite_ribbon", "ribbon.composite")
    mod(P, "composite", "ego.composite")
    mod(P, "hud", "hud")
    return names


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(xs):
    return {"median": round(statistics.median(xs) * 1000.0, 2), "p90": round(pct(xs, 0.9) * 1000.0, 2)}


def git_head() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"head": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": len([x for x in run("status", "--porcelain").splitlines() if x.strip()])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default="/tmp/rvperf_clip")
    ap.add_argument("--prepare", action="store_true", help="build the synthetic clip into --clip-dir and exit")
    ap.add_argument("--cam-size", default="320x240", help="per-camera input WxH of the synthetic clip")
    ap.add_argument("--frames", type=int, default=8, help="measured frames (every recorded tick, after the warmup)")
    ap.add_argument("--warmup-frames", type=int, default=1, help="unmeasured full render_tick calls before measuring")
    ap.add_argument("--out-size", default="480x270", help="chase output WxH")
    ap.add_argument("--far-at-cap", action="store_true", help="(#344 only) enable the opt-in far-at-cap path")
    ap.add_argument("--memory-mode", default=None, help="(#347 only) rolling|world")
    ap.add_argument("--hash-frames", action="store_true", help="add sha256 of every measured output frame")
    ap.add_argument("--dump-npz", default=None, help="write the measured frames (uint8) to this .npz for exact comparison")
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.cam_size.split("x"))
    clip_dir = Path(a.clip_dir)
    ticks = WARMUP + a.warmup_frames + a.frames + TAIL
    if a.prepare:
        build_clip(clip_dir, w, h, ticks)
        print(json.dumps({"prepared": str(clip_dir), "ticks": ticks, "cam_size": [w, h]}))
        return 0
    import cv2
    import inspect
    import rv_far_preview as P
    from python.viz import rv_far_view as F
    try:
        from python.viz import rv_world_memory as WM
    except ImportError:
        WM = None
    try:
        from python.viz import rv_far_depth as RFD
    except ImportError:
        RFD = None
    from python.viz.rv_ego_model import load_ego_mesh, render_ego_layer

    rss_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ck = {}
    if a.far_at_cap:
        if "far_at_cap" not in inspect.signature(P.Clip.__init__).parameters:
            raise SystemExit("this code version has no --far-at-cap")
        ck["far_at_cap"] = True
    ek = {}
    if a.memory_mode:
        if "memory_mode" not in inspect.signature(P.make_enhance).parameters:
            raise SystemExit("this code version has no --memory-mode")
        ek["memory_mode"] = a.memory_mode
    clip = P.Clip(clip_dir, **ck)
    ow, oh = (int(x) for x in a.out_size.split("x"))
    chase = P.make_chase(ow, oh)
    mesh = load_ego_mesh()
    ego_layer = render_ego_layer(mesh, chase) if mesh is not None else None
    road = P.road_classes(clip.sem)
    enh = P.make_enhance(clip, **ek)
    timer = Timer()
    stages = install(timer, P, F, cv2, WM, RFD)
    first = WARMUP
    if len(clip.rows) < first + a.warmup_frames + a.frames + TAIL:
        raise SystemExit(f"clip has {len(clip.rows)} ticks, need {first + a.warmup_frames + a.frames + TAIL}; rerun --prepare with matching --frames")
    load0 = os.getloadavg()
    P.warm_memory(clip, enh, 0, WARMUP, "all", road)
    per: list[dict] = []
    wall: list[float] = []
    hashes: list[str] = []
    points: list[int] = []
    frames_u8: list[np.ndarray] = []
    for k in range(a.warmup_frames + a.frames):
        i = first + k
        timer.reset()
        t0 = time.perf_counter()
        img, m = P.render_tick(clip, i, chase, ego_layer, "all", road, F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
        dt = time.perf_counter() - t0
        if k < a.warmup_frames:
            continue
        wall.append(dt)
        points.append(int(m["points"]))
        per.append({"incl": dict(timer.incl), "excl": dict(timer.excl), "calls": dict(timer.calls)})
        if a.hash_frames:
            hashes.append(hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest())
        if a.dump_npz:
            frames_u8.append(np.asarray(img).copy())
    load1 = os.getloadavg()
    if a.dump_npz:
        np.savez_compressed(a.dump_npz, frames=np.stack(frames_u8))
    seen = sorted({n for p in per for n in p["incl"]})
    stage_out = {}
    for n in seen:
        incl = [p["incl"].get(n, 0.0) for p in per]
        excl = [p["excl"].get(n, 0.0) for p in per]
        stage_out[n] = {"inclusive_ms": summarize(incl), "exclusive_ms": summarize(excl),
                        "calls_per_frame": round(statistics.mean(p["calls"].get(n, 0) for p in per), 2)}
    other = [max(wall[j] - sum(per[j]["excl"].values()), 0.0) for j in range(len(per))]  # exclusive times partition the frame
    out = {
        "version": git_head(), "python": sys.version.split()[0], "cv2": cv2.__version__, "numpy": np.__version__,
        "config": {"cam_size": [w, h], "out_size": [ow, oh], "frames": a.frames, "warmup_frames": a.warmup_frames,
                   "memory_warmup_ticks": WARMUP, "far_at_cap": bool(a.far_at_cap), "memory_mode": a.memory_mode or "default",
                   "points_per_frame_median": int(statistics.median(points))},
        "loadavg_start": [round(x, 2) for x in load0], "loadavg_end": [round(x, 2) for x in load1], "cpus": os.cpu_count(),
        "frame_ms": summarize(wall), "other_ms_unattributed": summarize(other),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "rss_mb_before_run": round(rss_start, 1),
        "stages": stage_out, "stages_wrapped": stages,
    }
    if a.hash_frames:
        out["frame_sha256"] = hashes
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
