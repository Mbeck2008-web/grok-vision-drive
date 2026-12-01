#!/usr/bin/env python3
"""Measure the render lag of the --stepped recorder: first read versus settled read, in metres.

Live (Desktop-IQU45, BeamNG.tech running, same connect args as the recorder)::

    python scripts/stepped_lag_probe.py --host localhost --port 25252 --out E:/GVD_data/logs/stepped_probe

It loads wcusa with an etk800, drives the AI at ~10 m/s, pauses (set_deterministic 60 + pause), places a
few white pillars beside the road at known world positions, then for ``--ticks`` (24) ticks does
``step(6, wait=True)`` and saves BOTH the first camera read and the settled read (the recorder's own
``settle_frames`` rule), with the pose read after the settle while paused (State.time, one clock).
Each set is scored by reprojecting the pillars' known positions into the picture. It prints
``p95_worst_m`` first-read versus settled, the lag in metres (fitted shift of the first set relative to
the settled set) and in reads, and passes when settled ``p95_worst_m <= 0.25`` (lateral, the
stamp_reproj_check signal_lamp metric) and ``p95_along_m <= 0.25`` (the along-track shift of the ego pose that
explains each pillar on its own; a lag shows up here at full size, in ``p95_worst_m`` only as x/depth of it).

``--stub`` runs the same measurement code against a simulated world (no BeamNG), for offline checks.
The stub renders pillars with the same projection the scorer uses, so it proves the plumbing and the
arithmetic, not BeamNG. Only the live run measures BeamNG.

stamp_reproj_check: NOT imported and NOT vendored. It is on the unpushed stamp branch
(gvd/recorder-capture-stamp), not on main, and needs hand-picked pixels per clip. This probe scores
the same quantity as its ``signal_lamp`` type (pixel error x depth / focal = metres at the landmark)
with an automatic landmark: white pillars found in the picture. Frame conventions follow
stamp_reproj_check (ego x right, y forward, z up; world right = (dir_y, -dir_x)). ``p95_worst_m`` is
named as there; with a paused read the bracket is a point, so worst == the one pose.

Exit: 0 pass, 1 fail, 3 unproven (too few pillar detections; check the saved PNGs).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.collect.stepped import Stepper, settle_frames, signature_fn  # noqa: E402

PASS_M = 0.25
MIN_OBS = 20
# (distance ahead m, lateral m, + right). The main camera is a narrow 34 deg lens: keep them near the axis.
PILLARS = ((22.0, 5.5), (30.0, -5.5), (38.0, 5.5), (46.0, -5.5), (54.0, 5.5))
ALONG_MAX_DEPTH_M = 40.0  # beyond this one pixel is > 0.15 m along-track: too coarse to grade 0.25 m
PILLAR_SIZE = (1.0, 1.0, 5.0)  # length, width, height m


# --- geometry (conventions of stamp_reproj_check) ------------------------------------------------

class Cam:
    """Main camera in the ego frame (x right, y forward, z up), from config/cameras.yaml."""

    def __init__(self, rec: dict[str, Any], shape: tuple[int, int]) -> None:
        from python.sensors.cameras import yaw_pitch_to_dir_up

        self.x, self.y, self.z = (float(v) for v in rec["pos_m"][:3])
        self.h, self.w = int(shape[0]), int(shape[1])
        intr = rec["intrinsics"]
        self.fx, self.fy = float(intr["fx"]) * self.w / float(rec["resolution"][0]), float(intr["fy"]) * self.h / float(rec["resolution"][1])
        self.cx, self.cy = (self.w - 1.0) * 0.5, (self.h - 1.0) * 0.5
        (fx, fy, fz), (ux, uy, uz) = yaw_pitch_to_dir_up(float(rec["yaw_deg"]), float(rec["pitch_deg"]))
        self.f, self.u = (fx, fy, fz), (ux, uy, uz)
        self.r = (fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux)

    def pixel(self, e: tuple[float, float, float]) -> tuple[float, float, float] | None:
        d = (e[0] - self.x, e[1] - self.y, e[2] - self.z)
        depth = sum(a * b for a, b in zip(d, self.f))
        if depth <= 0.5:
            return None
        rx = sum(a * b for a, b in zip(d, self.r)) / depth
        ry = -sum(a * b for a, b in zip(d, self.u)) / depth
        return self.cx + rx * self.fx, self.cy + ry * self.fy, depth


def to_ego(pose: dict[str, Any], p: tuple[float, float, float], shift_m: float = 0.0) -> tuple[float, float, float]:
    dx, dy = pose["dir"][0], pose["dir"][1]
    n = math.hypot(dx, dy) or 1.0
    fx, fy = dx / n, dy / n
    ox, oy = pose["pos"][0] + shift_m * fx, pose["pos"][1] + shift_m * fy
    return ((p[0] - ox) * fy + (p[1] - oy) * (-fx), (p[0] - ox) * fx + (p[1] - oy) * fy, p[2] - pose["pos"][2])


def pillar_box(cam: Cam, pose: dict[str, Any], c: tuple[float, float, float], shift_m: float = 0.0):
    """Predicted (u_min, u_max, v_min, v_max, u_centre, depth) of a pillar, or None when not fully in view."""
    pts = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                q = (c[0] + sx * PILLAR_SIZE[0], c[1] + sy * PILLAR_SIZE[1], c[2] + sz * PILLAR_SIZE[2])
                px = cam.pixel(to_ego(pose, q, shift_m))
                if px is None:
                    return None
                pts.append(px)
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    if u0 < 3 or u1 > cam.w - 4 or v0 < 0 or v1 > cam.h - 1:
        return None
    ex = cam.pixel(to_ego(pose, c, shift_m))
    return u0, u1, v0, v1, (u0 + u1) * 0.5, ex[2]


def detect_u(img: np.ndarray, box: tuple, rgb: tuple[int, int, int], tol: int, pad: int = 24) -> float | None:
    """Centre column of the pillar-coloured run nearest the predicted centre (None: not found)."""
    u0, u1, v0, v1 = box[:4]
    x0, x1 = max(0, int(u0) - pad), min(img.shape[1], int(u1) + pad + 1)
    y0, y1 = max(0, int(v0)), min(img.shape[0], int(v1) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = img[y0:y1, x0:x1, :3].astype(np.int16)
    mask = np.all(np.abs(crop - np.array(rgb, dtype=np.int16)) <= tol, axis=2)
    on = mask.sum(axis=0) >= max(3, 0.08 * (y1 - y0))
    runs, start = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    runs = [r for r in runs if r[1] - r[0] >= 2]
    if not runs:
        return None
    mid = (box[4] - x0)
    r = min(runs, key=lambda r: abs((r[0] + r[1]) * 0.5 - mid))
    return x0 + (r[0] + r[1]) * 0.5


# --- measurement (shared by --stub and live) ----------------------------------------------------

def observations(cam: Cam, rows: list[dict], key: str, landmarks: list, rgb, tol) -> list[dict]:
    out = []
    for row in rows:
        img = row[key]
        for li, c in enumerate(landmarks):
            box = pillar_box(cam, row["pose"], c)
            if box is None:
                continue
            u = detect_u(img, box, rgb, tol)
            if u is None:
                continue
            out.append({"tick": row["tick"], "lm": li, "u_obs": u, "u_pred": box[4], "depth": box[5], "pose": row["pose"], "c": c})
    return out


def err_m(o: dict, cam: Cam, shift_m: float = 0.0) -> float:
    box = pillar_box(cam, o["pose"], o["c"], shift_m)
    if box is None:
        return float("inf")
    return (o["u_obs"] - box[4]) * box[5] / cam.fx


def fit_shift(obs: list[dict], cam: Cam) -> float | None:
    """Along-track shift of the ego pose (m) that best explains the observed pillar columns."""
    if not obs:
        return None
    best, best_s = float("inf"), None
    for s in np.arange(-4.0, 4.0001, 0.02):
        e = [abs(err_m(o, cam, float(s))) for o in obs]
        c = float(np.median(e))
        if c < best:
            best, best_s = c, float(s)
    return best_s


def along_m(o: dict, cam: Cam) -> float | None:
    """Along-track metres of ego shift that alone explains this pillar's observed column (0 = agrees)."""
    best, best_s = float("inf"), None
    for sh in np.arange(-3.0, 3.0001, 0.05):
        box = pillar_box(cam, o["pose"], o["c"], float(sh))
        if box is not None and abs(o["u_obs"] - box[4]) < best:
            best, best_s = abs(o["u_obs"] - box[4]), float(sh)
    return best_s


def stats(obs: list[dict], cam: Cam) -> dict[str, Any]:
    e = np.array([abs(err_m(o, cam)) for o in obs], dtype=float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"n": 0, "p95_worst_m": None, "median_m": None, "p95_along_m": None, "fit_shift_m": None}
    al = np.array([abs(v) for v in (along_m(o, cam) for o in obs if o["depth"] <= ALONG_MAX_DEPTH_M) if v is not None], dtype=float)
    return {"n": int(e.size), "p95_worst_m": round(float(np.percentile(e, 95)), 4),
            "median_m": round(float(np.median(e)), 4),
            "p95_along_m": round(float(np.percentile(al, 95)), 3) if al.size else None,
            "fit_shift_m": fit_shift(obs, cam)}


def summarize(cam: Cam, rows: list[dict], landmarks: list, rgb, tol, speed_mps: float) -> dict[str, Any]:
    first = stats(observations(cam, rows, "first_img", landmarks, rgb, tol), cam)
    ok_rows = [r for r in rows if r["settled"]]
    settled = stats(observations(cam, ok_rows, "settled_img", landmarks, rgb, tol), cam)
    lag_m = None
    if first["fit_shift_m"] is not None and settled["fit_shift_m"] is not None:
        lag_m = round(settled["fit_shift_m"] - first["fit_shift_m"], 3)
    reads = [r["reads"] for r in ok_rows]
    step_m = speed_mps * 0.1
    res = {
        "ticks": len(rows), "settled_ticks": len(ok_rows), "unsettled_ticks": len(rows) - len(ok_rows),
        "first_read": first, "settled_read": settled,
        "lag_m": lag_m, "lag_steps": None if lag_m is None or step_m <= 0 else round(lag_m / step_m, 2),
        "lag_reads_median": float(np.median(reads)) - 1.0 if reads else None,
        "reads_to_settle_max": max(reads) if reads else None,
        "settle_s_median": round(float(np.median([r["settle_s"] for r in ok_rows])), 4) if ok_rows else None,
        "first_differs_ticks": sum(r["first_differs"] for r in rows),
        "first_equals_prev_settled_ticks": sum(r["first_eq_prev_settled"] for r in rows),
        "late_read_same_ticks": sum(r["late_same"] is True for r in rows),
        "late_read_checked": sum(r["late_same"] is not None for r in rows),
        "speed_mps": round(speed_mps, 2),
        "clock": "state.time (one pose read per tick, after the settle, paused)",
    }
    n_ok = settled["n"]
    if n_ok < MIN_OBS or len(ok_rows) < 0.9 * max(1, len(rows)):
        res["verdict"] = "UNPROVEN"
        res["why"] = f"settled observations {n_ok} (< {MIN_OBS}) or settled ticks {len(ok_rows)}/{len(rows)} (< 90%)"
    elif settled["p95_worst_m"] <= PASS_M and (settled["p95_along_m"] or 0.0) <= PASS_M:
        res["verdict"] = "PASS"
    else:
        res["verdict"] = "FAIL"
        res["why"] = f"settled p95_worst_m {settled['p95_worst_m']} / p95_along_m {settled['p95_along_m']} > {PASS_M}"
    return res


def run_ticks(world, cam: Cam, landmarks: list, ticks: int, max_reads: int, gap_s: float, late_s: float) -> list[dict]:
    sig, _name = signature_fn()
    rows: list[dict] = []
    prev_settled_sig = None
    for k in range(ticks):
        world.step()
        captured: dict[str, Any] = {}

        def poll():
            got = world.poll()
            captured.setdefault("first", np.array(got[0]["main"], copy=True))
            return got

        frames, _stamps, _reasons, info = settle_frames(poll, sig, sleep=world.sleep, now=world.now, max_reads=max_reads, gap_s=gap_s)
        pose = world.pose()  # paused, after the settle: same sim time as the picture
        entry = info["main"]
        first_sig = sig(captured["first"])
        late_same = None
        if late_s > 0:
            world.sleep(late_s)
            late_same = sig(world.poll()[0]["main"]) == entry["sig"]
        rows.append({
            "tick": k, "pose": pose, "first_img": captured["first"], "settled_img": np.array(frames["main"], copy=True),
            "reads": entry["reads"], "settle_s": entry["settle_s"], "settled": entry["settled"],
            "first_differs": entry["first_differs"], "first_eq_prev_settled": first_sig == prev_settled_sig, "late_same": late_same,
        })
        prev_settled_sig = entry["sig"]
    return rows


# --- worlds ----------------------------------------------------------------------------------------

class StubWorld:
    """Straight road, car at ``speed`` m/s, pillars drawn white. The first read after a step is ``lag_steps`` old."""

    def __init__(self, cam: Cam, speed: float, lag_steps: int, pillars: list, settle_reads: int = 2) -> None:
        self.cam, self.speed, self.lag_steps, self.pillars = cam, speed, lag_steps, pillars
        self.steps, self.reads, self.clock = 0, 0, 0.0
        self.settle_reads = settle_reads

    def _pose(self, steps: int) -> dict[str, Any]:
        return {"pos": [0.0, self.speed * 0.1 * steps, 0.5], "dir": [0.0, 1.0, 0.0], "sim_t": 0.667 + 0.1 * steps, "speed_mps": self.speed}

    def sleep(self, s: float) -> None:
        self.clock += s

    def now(self) -> float:
        return self.clock

    def step(self) -> None:
        self.steps += 1
        self.reads = 0

    def pose(self) -> dict[str, Any]:
        return self._pose(self.steps)

    def _render(self, steps: int) -> np.ndarray:
        img = np.full((self.cam.h, self.cam.w, 3), 70, dtype=np.uint8)
        pose = self._pose(steps)
        for c in self.pillars:
            box = pillar_box(self.cam, pose, c)
            if box is not None:
                img[int(box[2]):int(box[3]) + 1, int(round(box[0])):int(round(box[1])) + 1] = 255
        return img

    def poll(self):
        self.reads += 1
        stale = self.reads < self.settle_reads
        img = self._render(self.steps - (self.lag_steps if stale else 0))
        return {"main": img}, {"main": {}}, {}


class LiveWorld:
    def __init__(self, args: argparse.Namespace) -> None:
        import scripts.collect_scene_lanes as collect
        from python.collect.level_session import set_ego
        from python.data.data_root import ensure_cache_dirs
        from python.sensors.cameras import load_camera_config
        from python.sensors.rig_overrides import rig_for_model
        from python.sensors.tech import load_tech_config, open_tech_beamngpy, widen_socket_timeout

        self.collect = collect
        if args.data_dir:
            import os

            os.environ["GVD_DATA_DIR"] = str(args.data_dir)
        ensure_cache_dirs()
        set_ego(args.ego_model, args.ego_config)
        cfg = load_tech_config()
        host = args.host or str(cfg.get("host") or "localhost")
        port = int(args.port if args.port is not None else cfg.get("port") or 25252)
        self.bng = open_tech_beamngpy(host, port, home=cfg.get("home") or None, user=cfg.get("user") or None, launch=False)
        widen_socket_timeout(self.bng, 120.0)
        cam_cfg = rig_for_model(load_camera_config(), args.ego_model)
        cam_cfg["cameras"] = [dict(c, train_gt=False) for c in cam_cfg.get("cameras", []) if c.get("id") == "main"]
        self.cam_cfg = cam_cfg
        opened = collect.enter_map(self.bng, args.map, cam_cfg, {})
        if opened.error or opened.vehicle is None or "main" not in (opened.cameras or {}):
            raise SystemExit(f"stepped_lag_probe: level load failed: {opened.error or 'no vehicle / main camera'}")
        self.vehicle, self.cams = opened.vehicle, opened.cameras
        self.stepper = Stepper(self.bng, period_s=0.1, fps=args.step_fps, max_reads=args.max_reads, gap_s=args.gap_s)
        self.sleep, self.now = time.sleep, time.monotonic

    def drive_to_speed(self, mps: float, timeout_s: float = 90.0) -> float:
        for cmd in self.collect.ai_commands(mps, None, traffic=False):
            self.collect._queue(self.vehicle, cmd)
        t0, speed, good = time.time(), 0.0, 0
        while time.time() - t0 < timeout_s:
            time.sleep(0.4)
            frames, _s, _r = self.collect._poll_cameras(self.cams)
            good = good + 1 if "main" in frames else 0
            speed = float(self.collect._read_vehicle(self.vehicle).get("speed_mps") or 0.0)
            if speed >= 0.85 * mps and good >= 3:
                break
        return speed

    def shape(self) -> tuple[int, int]:
        frames, _s, _r = self.collect._poll_cameras(self.cams)
        return frames["main"].shape[:2]

    def place(self, landmarks: list) -> None:
        from beamngpy.scenario.procedural import ProceduralCube  # type: ignore

        for i, c in enumerate(landmarks):
            ProceduralCube(tuple(c), PILLAR_SIZE, f"gvd_lagprobe_{i}", rot_quat=(0, 0, 0, 1), material=self.material).place(self.bng)

    material: str | None = None

    def step(self) -> None:
        self.stepper.step()

    def poll(self):
        return self.collect._poll_cameras(self.cams)

    def pose(self) -> dict[str, Any]:
        s = self.collect._read_vehicle(self.vehicle)  # vehicle state while paused; sim_t = State.time
        return {"pos": s["pos"], "dir": s["dir"], "sim_t": s.get("sim_t"), "speed_mps": float(s.get("speed_mps") or 0.0)}

    def close(self) -> None:
        self.stepper.close()
        try:
            self.collect.release_tech_beamngpy(self.bng)
        except Exception:
            pass


def landmarks_from(pose: dict[str, Any]) -> list[tuple[float, float, float]]:
    dx, dy = pose["dir"][0], pose["dir"][1]
    n = math.hypot(dx, dy) or 1.0
    fx, fy = dx / n, dy / n
    return [(pose["pos"][0] + fx * d + fy * lat, pose["pos"][1] + fy * d - fx * lat, pose["pos"][2] + PILLAR_SIZE[2] * 0.5 - 0.5) for d, lat in PILLARS]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--map", default="west_coast_usa")
    p.add_argument("--ego-model", default="etk800")
    p.add_argument("--ego-config", default="")
    p.add_argument("--speed", type=float, default=10.0, help="AI target speed m/s")
    p.add_argument("--ticks", type=int, default=24)
    p.add_argument("--step-fps", type=int, default=60)
    p.add_argument("--max-reads", type=int, default=6)
    p.add_argument("--gap-s", type=float, default=0.1, help="wall seconds between settle re-reads")
    p.add_argument("--late-s", type=float, default=0.3, help="re-read this long after the settle to check it held (0 = off)")
    p.add_argument("--landmark-rgb", default="255,255,255")
    p.add_argument("--landmark-tol", type=int, default=40)
    p.add_argument("--landmark-material", default="", help="BeamNG material for the pillars (empty = default)")
    p.add_argument("--out", default="stepped_probe")
    p.add_argument("--stub", action="store_true", help="offline: simulated world, no BeamNG")
    p.add_argument("--stub-lag-steps", type=int, default=1, help="--stub: the first read after a step is this many steps old")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rgb = tuple(int(v) for v in args.landmark_rgb.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from python.sensors.cameras import load_camera_config
    from python.sensors.rig_overrides import rig_for_model
    from python.data.raw_frames import camera_sidecar

    world: Any = None
    try:
        if args.stub:
            rec = [c for c in camera_sidecar(rig_for_model(load_camera_config(), args.ego_model)) if c["id"] == "main"][0]
            cam = Cam(rec, (rec["resolution"][1], rec["resolution"][0]))
            start = {"pos": [0.0, 0.0, 0.5], "dir": [0.0, 1.0, 0.0]}
            landmarks = landmarks_from(start)
            world = StubWorld(cam, args.speed, args.stub_lag_steps, landmarks)
            speed = args.speed
            late_s = 0.0 if args.late_s <= 0 else args.late_s
        else:
            world = LiveWorld(args)
            world.material = args.landmark_material or None
            rec = [c for c in camera_sidecar(world.cam_cfg, rig_model=args.ego_model) if c["id"] == "main"][0]
            speed = world.drive_to_speed(args.speed)
            print(f"stepped_lag_probe: speed before pause {speed:.2f} m/s", flush=True)
            cam = Cam(rec, world.shape())
            world.stepper.engage()
            pose0 = world.pose()
            landmarks = landmarks_from(pose0)
            world.place(landmarks)
            late_s = args.late_s
        rows = run_ticks(world, cam, landmarks, args.ticks, args.max_reads, args.gap_s, late_s)
    finally:
        if world is not None and hasattr(world, "close"):
            world.close()  # resume() always
    res = summarize(cam, rows, landmarks, rgb, args.landmark_tol, speed)
    res["mode"] = "stub (plumbing only, same projection renders and scores)" if args.stub else "live"
    res["stamp_reproj_check"] = "not imported, not vendored: on the unpushed stamp branch; this probe scores the signal_lamp-equivalent (px x depth / focal) on automatic pillars"
    res["cmd"] = " ".join(sys.argv)
    try:
        import cv2

        for r in rows[:3]:
            cv2.imwrite(str(out / f"tick{r['tick']:02d}_first.png"), r["first_img"])
            cv2.imwrite(str(out / f"tick{r['tick']:02d}_settled.png"), r["settled_img"])
    except Exception:
        pass
    (out / "probe.json").write_text(json.dumps({"summary": res, "ticks": [
        {k: v for k, v in r.items() if k not in ("first_img", "settled_img")} for r in rows]}, indent=1, default=str), encoding="utf-8")
    f, s = res["first_read"], res["settled_read"]
    print(f"first-read   p95_worst_m={f['p95_worst_m']} p95_along_m={f['p95_along_m']} median_m={f['median_m']} n={f['n']} fit_shift_m={f['fit_shift_m']}")
    print(f"settled-read p95_worst_m={s['p95_worst_m']} p95_along_m={s['p95_along_m']} median_m={s['median_m']} n={s['n']} fit_shift_m={s['fit_shift_m']}")
    print(f"lag_m={res['lag_m']} lag_steps={res['lag_steps']} lag_reads_median={res['lag_reads_median']} reads_to_settle_max={res['reads_to_settle_max']} "
          f"settle_s_median={res['settle_s_median']} first_differs={res['first_differs_ticks']}/{res['ticks']} "
          f"first==prev_settled={res['first_equals_prev_settled_ticks']}/{res['ticks']} late_read_same={res['late_read_same_ticks']}/{res['late_read_checked']} "
          f"unsettled_ticks={res['unsettled_ticks']}")
    print(f"clock={res['clock']} mode={res['mode']}")
    print(f"verdict={res['verdict']} (settled p95_worst_m and p95_along_m <= {PASS_M}) {res.get('why', '')}".rstrip())
    print(f"saved {out / 'probe.json'}")
    return {"PASS": 0, "FAIL": 1}.get(res["verdict"], 3)


if __name__ == "__main__":
    raise SystemExit(main())
