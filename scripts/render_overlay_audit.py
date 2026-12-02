#!/usr/bin/env python3
"""Paint-decal overlay on a recorded camera frame, in the vehicle-ORIGIN frame the camera mounts are in.

Offline, CPU only. The decal polylines (level ``decals.json``) are moved world -> ref node (state ``pos``, ego
dir / up) -> vehicle origin (``vehicle_origin.world_to_origin_frame``, the ref node's position read from the jbeam of the
clip's ``collect.json`` ego.model) and projected through the clip's ``cameras.json``. ``--no-origin-shift`` draws the
old behaviour (the ref node as the origin) for a before / after.

Colour rule: centre line WHITE (yellow-family and dashed lane-divider decals), edge solid lines YELLOW
(``line_white`` / ``m_line_white``), road edges RED (``road_edge``). Nothing else is drawn: no orange layer, so decals
on another deck (|dz| > 3 m: a bridge, an underpass) are dropped, not recoloured.

The car moves between the state row and the rendered frame (camera time lag is not corrected here); only a stopped
frame (v ~ 0) is free of it.

    py -3 scripts/render_overlay_audit.py --clip <clip dir> --decals decals.json --vehicle-zip sbr.zip \\
        --frame 12 --cam wide --out f12_wide.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.debug.painted_lanes import _catmull_rom  # noqa: E402
from python.debug.vehicle_origin import ego_model_from_collect, ref_in_origin_frame_m, world_to_origin_frame  # noqa: E402

CENTRE = frozenset({"line_yellow", "m_line_yellow", "line_yellowblack", "line_dashed_short_yellow", "line_dashed_short", "line_dashed_long"})
EDGE_SOLID = frozenset({"line_white", "m_line_white"})
ROAD_EDGE = frozenset({"road_edge"})
BGR = {"centre": (255, 255, 255), "edge": (0, 255, 255), "road_edge": (0, 0, 255)}  # white, yellow, red
Z_DECK_M = 3.0
RANGE_M = 70.0
NEAR_Z = 0.3


def layer_of(material: object) -> str | None:
    m = str(material).lower()
    if m in CENTRE:
        return "centre"
    if m in EDGE_SOLID:
        return "edge"
    if m in ROAD_EDGE:
        return "road_edge"
    return None


def densify(nodes: list[list[float]], step: float = 0.25) -> np.ndarray:
    p = _catmull_rom(nodes)[:, :3]
    out = [np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / step))) for a, b in zip(p[:-1], p[1:])]
    return np.concatenate(out)


def project(cam: dict, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = cam["intrinsics"]
    cd, cu, cp = (np.asarray(cam[key], float) for key in ("direction", "up", "pos_m"))
    cr = np.cross(cd, cu)
    d = pts - cp
    x, y, z = d @ cr, d @ cu, d @ cd
    with np.errstate(all="ignore"):
        u = k["cx"] + k["fx"] * x / z
        v = k["cy"] - k["fy"] * y / z
    return np.stack([u, v], -1), z


def draw_polyline(img: np.ndarray, cam: dict, pts: np.ndarray, color: tuple[int, int, int], th: int, outline: bool = True) -> None:
    uv, z = project(cam, pts)
    for i in range(len(pts) - 1):
        pa, pb, za, zb = pts[i], pts[i + 1], z[i], z[i + 1]
        if za <= NEAR_Z and zb <= NEAR_Z:
            continue
        if za <= NEAR_Z or zb <= NEAR_Z:  # clip the segment to the camera near plane in 3-D
            m = pa + (pb - pa) * ((NEAR_Z - za) / (zb - za))
            if za <= NEAR_Z:
                pa = m
            else:
                pb = m
        (a, b), _ = project(cam, np.stack([pa, pb]))
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or max(abs(a).max(), abs(b).max()) > 1e5:
            continue
        pa_i, pb_i = tuple(int(round(x)) for x in a), tuple(int(round(x)) for x in b)
        if outline:  # dark halo so a white line stays visible on bright asphalt
            cv2.line(img, pa_i, pb_i, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.line(img, pa_i, pb_i, color, th, cv2.LINE_AA)


def render(clip: Path, decals: list[dict], ref: tuple[float, float, float], frame: int, cam_id: str, *, shift: bool = True, th: int = 2) -> np.ndarray:
    rows = {}
    for line in (clip / "state.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["i"]] = r
    ego = rows[frame]["ego"]
    cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text())["cameras"]}
    img = cv2.imread(str(clip / "raw" / cam_id / "000" / f"{frame:06d}.png"))
    if img is None:
        raise SystemExit(f"no {cam_id} image for frame {frame}")
    pos = np.asarray(ego["pos"], float)
    use = ref if shift else (0.0, 0.0, 0.0)
    for d in decals:
        layer = layer_of(d.get("material"))
        nodes = d.get("nodes") or []
        if layer is None or len(nodes) < 2:
            continue
        w = densify(nodes)
        near = np.hypot(w[:, 0] - pos[0], w[:, 1] - pos[1]) < RANGE_M
        deck = np.abs(w[:, 2] - pos[2]) <= Z_DECK_M
        keep = near & deck
        if not keep.any():
            continue
        v = world_to_origin_frame(w, ego["pos"], ego["dir"], ego["up"], use)
        run: list[int] = []
        for i, k in enumerate(list(keep) + [False]):
            if k:
                run.append(i)
            elif len(run) > 1:
                draw_polyline(img, cams[cam_id], v[run], BGR[layer], th)
                run = []
            else:
                run = []
    label = f"{clip.name[:12]} f{frame} {cam_id} v={ego['speed_mps']:.2f} m/s  origin shift {'ON ref=' + str(ref) if shift else 'OFF (ref node as origin)'}"
    cv2.putText(img, label, (5, 15), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (5, 15), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    legend = [("centre line", BGR["centre"]), ("edge solid line", BGR["edge"]), ("road edge", BGR["road_edge"])]
    for k, (txt, col) in enumerate(legend):
        y = img.shape[0] - 8 - 16 * k
        cv2.putText(img, txt, (8, y), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (8, y), 0, 0.45, col, 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--decals", type=Path, required=True)
    ap.add_argument("--vehicle-zip", type=Path, required=True, help="vehicles/<ego.model>.zip of the model the clip was recorded with")
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-origin-shift", action="store_true")
    a = ap.parse_args()
    model = ego_model_from_collect(json.loads((a.clip / "collect.json").read_text()))
    ref, src = ref_in_origin_frame_m(model, a.vehicle_zip)
    print(f"ego.model={model} ref in origin frame (right, fwd, up) = {ref} from {src}")
    img = render(a.clip, json.loads(a.decals.read_text()), ref, a.frame, a.cam, shift=not a.no_origin_shift)
    cv2.imwrite(str(a.out), img)
    print(a.out)


if __name__ == "__main__":
    main()
