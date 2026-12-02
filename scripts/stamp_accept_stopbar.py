#!/usr/bin/env python3
"""Stop-bar acceptance for a stamped clip: along-path error of the painted bar the camera sees vs the paint at the stamp pose.

For each row ``i >= --from-frame`` that has ``<cam>``, ``<cam>_depth`` and ``<cam>_sem``:

* CAMERA: the bar the image shows. In a centre column band, ground pixels
  (sem class ASPHALT / STREET / *LINE*) are back-projected with the camera's own
  depth into the ego frame (x right, y forward along the heading); a bright
  run across the column (> PEAK_DL above the median of the ground within
  +-MED_HALF_M) is a paint crossing; ``cam_y`` is the nearest one. This side uses no pose clock at all.
* PAINT: DecalRoad paint (``PaintedLanes.stop_lines_ahead`` + ``masked_cross_paint``,
  no z gate) at the ego pose at the frame's capture stamp
  (``capture_stamp.pose_bracket``: pose at cap_lo / cap_est / cap_hi, in the
  stamp's own clock, never extrapolated). ``paint_y`` is the nearest bar in view.
* Pairing is ordinal (nearest camera bar <-> nearest paint bar in view), never
  nearest-of-many; further apart than ``--match-m`` is NO_MATCH (a fail, not
  a re-pair). ``err_m = cam_y - paint_y(cap_est)``; ``worst_m`` is the largest
  |error| over the three bracket poses (same world bar).

Verdict per frame: OK (|worst| <= --tol-m), BAD, NO_MATCH, NO_CAM_BAR (paint bar
in view, camera shows none: fail), UNSTAMPED (no stamp on the pose clock: fail),
NO_PAINT (camera bar, no paint: reported only), NONE (neither), NO_GT.

Also reports the cap_unc_s distribution and the clocks (``capture_stamp.cap_unc_summary``)
and checks every ``sim_state`` stamp equals its row's ``ego.sim_t``.

Exit 0 PASS: >= --min-frames OK frames and no BAD / NO_MATCH / NO_CAM_BAR /
UNSTAMPED frame. 1 FAIL. 3 UNPROVABLE (no stamped frame with depth+sem, or no paint).
No offset is fitted or applied anywhere.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data.capture_stamp import _q, cap_unc_summary, pose_bracket, stamp_clock_ok  # noqa: E402
from python.data.raw_frames import read_image_file  # noqa: E402
from python.debug.painted_lanes import PaintedLanes, load_painted_decals  # noqa: E402

PEAK_DL = 25.0  # grey levels above the running median (the #297 lag probe's detector, metre window)
MED_HALF_M = 2.0  # running-median half window along the column, metres of ground (bars are <= 0.6 m wide)
BAND_HALF_FRAC = 0.04  # column band: centre +- 4 % of the width
COL_STEP = 6
X_HALF_M = 1.5  # ego-frame |x| kept in the band
Y_RANGE = (2.0, 40.0)
MIN_COL_PTS = 30
CLUSTER_M = 0.5
MIN_CLUSTER = 4
FAILS = ("BAD", "NO_MATCH", "NO_CAM_BAR", "UNSTAMPED")


def _ground_ids(clip: Path) -> set[int]:
    try:
        classes = json.loads((clip / "sem_classes.json").read_text(encoding="utf-8"))["classes"]
    except Exception:  # noqa: BLE001
        return {2, 22, 24}  # wcusa ids of ASPHALT / SOLID_LINE / STREET in recorded clips
    return {int(k) for k, v in classes.items() if any(t in str(v).upper() for t in ("ASPHALT", "STREET", "LINE", "ROAD"))}


def _cameras(clip: Path) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in json.loads((clip / "cameras.json").read_text(encoding="utf-8"))["cameras"]}


def _basis(dir_: Any, up: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.asarray(dir_, float)[:3]
    u = np.asarray(up if up is not None else [0.0, 0.0, 1.0], float)[:3]
    f = f / np.linalg.norm(f)
    r = np.cross(f, u)
    r = r / np.linalg.norm(r)
    return r, f, np.cross(r, f)


def ego_xy(cam: dict[str, Any], depth_m: np.ndarray, dir_: Any, up: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel (x right, y forward along the heading) in metres from the ego origin, from planar depth."""
    k = cam["intrinsics"]
    fx, fy, cx, cy = k["fx"], k["fy"], k["cx"], k["cy"]
    cd, cu = np.asarray(cam["direction"], float), np.asarray(cam["up"], float)
    cr, cp = np.cross(cd, cu), np.asarray(cam["pos_m"], float)
    vs, us = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]]
    z = depth_m
    xc, yc = (us + 0.5 - cx) * z / fx, -(vs + 0.5 - cy) * z / fy
    pv = cp + xc[..., None] * cr + yc[..., None] * cu + z[..., None] * cd  # vehicle frame (x right, y fwd, z up)
    r, f, u = _basis(dir_, up)
    w = pv[..., 0:1] * r + pv[..., 1:2] * f + pv[..., 2:3] * u
    fh = np.asarray(dir_, float)[:2]
    fh = fh / np.hypot(*fh)
    rh = np.asarray([fh[1], -fh[0]])
    return w[..., :2] @ rh, w[..., :2] @ fh


def cam_bars(img: np.ndarray, sem: np.ndarray, x: np.ndarray, y: np.ndarray, depth_m: np.ndarray,
             ground: set[int]) -> tuple[list[float], float | None]:
    """Bright paint crossings (ego y, m) in the centre band, and the nearest visible ground y."""
    grey = img.astype(float).mean(2) if img.ndim == 3 else img.astype(float)
    h, w = grey.shape
    half = max(1, int(BAND_HALF_FRAC * w))
    hits, vis = [], []
    is_ground = np.isin(sem, list(ground))
    for u in range(w // 2 - half, w // 2 + half + 1, COL_STEP):
        col = [(y[v, u], grey[v, u]) for v in range(h - 1, 0, -1)
               if 0.5 < depth_m[v, u] < 60 and abs(x[v, u]) < X_HALF_M and is_ground[v, u]
               and Y_RANGE[0] < y[v, u] < Y_RANGE[1]]
        if len(col) < MIN_COL_PTS:
            continue
        lum = np.array([c[1] for c in col])
        yy = np.array([c[0] for c in col])
        vis.append(float(yy.min()))
        # Running median over +-MED_HALF_M of ground distance (not samples): a wide near bar spans tens of
        # pixels and would be its own median in a sample window.
        near = np.abs(yy[:, None] - yy[None, :]) <= MED_HALF_M
        med = np.nanmedian(np.where(near, lum[None, :], np.nan), axis=1)
        m = (lum - med) > PEAK_DL
        j = 0
        while j < len(m):
            if m[j]:
                e = j
                while e < len(m) and m[e]:
                    e += 1
                hits.append(float(np.median(yy[j:e])))
                j = e
            else:
                j += 1
    hits.sort()
    clusters: list[list[float]] = []
    for v in hits:
        if clusters and v - clusters[-1][-1] < CLUSTER_M:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.median(c)) for c in clusters if len(c) >= MIN_CLUSTER], (min(vis) if vis else None)


def paint_bars(lanes: PaintedLanes, pos: Any, dir_: Any) -> list[dict[str, Any]]:
    out = []
    f = np.asarray(dir_[:2], float)
    f = f / np.hypot(*f)
    for fn in (lanes.stop_lines_ahead, lanes.masked_cross_paint):
        for b in fn(pos, dir_, z_max_m=None):
            y = float(b["y_m"])
            out.append({"y": y, "src": b.get("src"), "w": np.asarray(pos[:2], float) + y * f})
    return sorted(out, key=lambda b: b["y"])


def _y_of(world_xy: np.ndarray, pose: dict[str, Any]) -> float:
    f = np.asarray(pose["dir"][:2], float)
    f = f / np.hypot(*f)
    return float((world_xy - np.asarray(pose["pos"][:2], float)) @ f)


def _load_decals(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if args.decals is not None:
        raw = args.decals.read_bytes()
        text = gzip.decompress(raw).decode("utf-8") if args.decals.suffix == ".gz" else raw.decode("utf-8")
        return json.loads(text)
    name = args.map or next((r.get("map") for r in rows if r.get("map")), None)
    rd = args.roads_dir
    if rd is None:
        try:
            from python.data.data_root import roads_dir

            rd = roads_dir()  # the collector's own paint cache (<map>_lines.json.gz), else BNG_HOME level zip
        except Exception:  # noqa: BLE001
            rd = None
    return load_painted_decals(name, rd) if name else []


def frame_result(clip: Path, rows: list[dict[str, Any]], k: int, cam_id: str, cam: dict[str, Any],
                 lanes: PaintedLanes, ground: set[int], tol_m: float, match_m: float) -> dict[str, Any]:
    row = rows[k]
    cams = row.get("cams") or {}
    meta, dmeta, smeta = cams.get(cam_id), cams.get(f"{cam_id}_depth"), cams.get(f"{cam_id}_sem")
    out: dict[str, Any] = {"i": row.get("i", k), "sim_t": (row.get("ego") or {}).get("sim_t")}
    if not all(isinstance(m, dict) and m.get("file") for m in (meta, dmeta, smeta)):
        return {**out, "verdict": "NO_GT"}
    out.update(cap_clock=meta.get("cap_clock"), cap_est=meta.get("cap_est"), cap_unc_s=meta.get("cap_unc_s"),
               cap_how=meta.get("cap_how"))
    pb = pose_bracket(rows, k, cam_id)
    if pb is None or pb["how"] != "stamped" or not stamp_clock_ok(row, cam_id):
        return {**out, "verdict": "UNSTAMPED"}
    img, depth, sem = (read_image_file(clip / m["file"]) for m in (meta, dmeta, smeta))
    if img is None or depth is None or sem is None:
        return {**out, "verdict": "NO_GT"}
    est = pb["poses"][1]
    depth_m = depth.astype(float) / 100.0  # <cam>_depth is uint16 cm (raw_frames)
    sem2 = sem if sem.ndim == 2 else sem[..., 0]
    x, y = ego_xy(cam, depth_m, est["dir"], (row.get("ego") or {}).get("up"))
    cams_y, ymin = cam_bars(img, sem2, x, y, depth_m, ground)
    ymin = Y_RANGE[0] if ymin is None else ymin
    bars = [b for b in paint_bars(lanes, est["pos"], est["dir"]) if ymin - tol_m <= b["y"] <= Y_RANGE[1]]
    out.update(cam_y=[round(v, 3) for v in cams_y], paint_y=[round(b["y"], 3) for b in bars], ymin=round(ymin, 2))
    if not cams_y and not bars:
        return {**out, "verdict": "NONE"}
    if not bars:
        return {**out, "verdict": "NO_PAINT"}
    if not cams_y:
        return {**out, "verdict": "NO_CAM_BAR"}
    c, b = cams_y[0], bars[0]
    err = c - b["y"]
    worst = max(abs(c - _y_of(b["w"], p)) for p in pb["poses"])
    out.update(err_m=round(err, 3), worst_m=round(worst, 3), unc_m=round(float(pb["unc_m"]), 3))
    if abs(err) > match_m:
        return {**out, "verdict": "NO_MATCH"}
    return {**out, "verdict": "OK" if worst <= tol_m else "BAD"}


def run(clip: Path, *, cam_id: str = "main", from_frame: int = 41, tol_m: float = 0.3, match_m: float = 4.5,
        min_frames: int = 10, decals: list[dict[str, Any]] | None = None) -> tuple[int, dict[str, Any]]:
    rows = [json.loads(x) for x in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    lanes = PaintedLanes(decals or [])
    report: dict[str, Any] = {"clip": str(clip), "cam": cam_id, "from_frame": from_frame, "tol_m": tol_m,
                              "match_m": match_m, "rows": len(rows), "cap_unc": cap_unc_summary(rows)}
    clock_bad = [r.get("i") for r in rows
                 if ((r.get("cams") or {}).get(cam_id) or {}).get("cap_clock") == "sim_state"
                 and (r["cams"][cam_id].get("cap_est") != (r.get("ego") or {}).get("sim_t"))]
    report["sim_state_stamp_ne_ego_sim_t"] = clock_bad
    if not lanes:
        report["verdict"] = "UNPROVABLE: no paint decals (pass --decals or --map with BNG_HOME/--roads-dir)"
        return 3, report
    cam = _cameras(clip)[cam_id]
    ground = _ground_ids(clip)
    frames = [frame_result(clip, rows, k, cam_id, cam, lanes, ground, tol_m, match_m)
              for k, r in enumerate(rows) if int(r.get("i", k)) >= from_frame]
    report["frames"] = frames
    counts: dict[str, int] = {}
    for f in frames:
        counts[f["verdict"]] = counts.get(f["verdict"], 0) + 1
    report["counts"] = counts
    scored = [f for f in frames if "err_m" in f and f["verdict"] in ("OK", "BAD")]
    errs = [abs(f["err_m"]) for f in scored]
    worst = [f["worst_m"] for f in scored]
    report["along_path_abs_err_m"] = None if not errs else {
        "n": len(errs), "p50": round(_q(errs, 0.5), 3), "p95": round(_q(errs, 0.95), 3), "max": round(max(errs), 3),
        "mean_signed": round(sum(f["err_m"] for f in scored) / len(scored), 3)}
    report["along_path_worst_m"] = None if not worst else {
        "p50": round(_q(worst, 0.5), 3), "p95": round(_q(worst, 0.95), 3), "max": round(max(worst), 3)}
    fails = sum(counts.get(v, 0) for v in FAILS) + len(clock_bad)
    if not any(f["verdict"] not in ("NO_GT", "UNSTAMPED") for f in frames):
        report["verdict"] = "UNPROVABLE: no stamped frame with depth+sem at/after from_frame"
        return 3, report
    ok = counts.get("OK", 0)
    passed = fails == 0 and ok >= min_frames
    report["verdict"] = ("PASS" if passed else "FAIL") + f": ok={ok} (need >= {min_frames}) fails={fails}"
    return (0 if passed else 1), report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--cam", default="main")
    ap.add_argument("--from-frame", type=int, default=41)
    ap.add_argument("--tol-m", type=float, default=0.3, help="along-path |error| bound per frame (Michael: bar on the paint, <= 0.3 m)")
    ap.add_argument("--match-m", type=float, default=4.5)
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--decals", type=Path, help="DecalRoad list (.json / .json.gz, painted_lanes format)")
    ap.add_argument("--map", help="level name for load_painted_decals (default: the rows' map)")
    ap.add_argument("--roads-dir", type=Path, default=None, help="paint cache dir (default: data_root.roads_dir(), as the collector)")
    ap.add_argument("--out", type=Path, help="write the JSON report here")
    args = ap.parse_args(argv)
    rows = [json.loads(x) for x in (args.clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    code, report = run(args.clip, cam_id=args.cam, from_frame=args.from_frame, tol_m=args.tol_m, match_m=args.match_m,
                       min_frames=args.min_frames, decals=_load_decals(args, rows))
    for f in report.get("frames", []):
        print(f"i={f['i']:>5} sim_t={f.get('sim_t')} clock={f.get('cap_clock')} unc_s={f.get('cap_unc_s')} "
              f"cam_y={f.get('cam_y')} paint_y={f.get('paint_y')} err_m={f.get('err_m')} worst_m={f.get('worst_m')} {f['verdict']}")
    summary = {k: v for k, v in report.items() if k != "frames"}
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
