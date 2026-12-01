"""Clay Reality View, offline only: a ``gvd_scene`` v1 dict -> chase-cam PNG.

Spec context: ``docs/specs/reality_view_3dgs.md`` (live pane stays the
placeholder) and ``/workspace/shared-cache/teslacam-reality-view-research.md``
section 8. Draws **model outputs only**: class-coloured occupancy cells
(``occ``), clay boxes for ``tracks``, flat ribbons for ``edges`` / ``lanes`` /
``crosswalks`` / ``stop_lines``. It never reads a camera image: the scene is
read through ``.get`` on the keys named in ``SCENE_KEYS`` / per-record fields
only, so pixel keys riding in the dict are never touched.

Rules:
* Off by default: CLI only (``python -m python.viz.rv_clay --scene s.json
  --out o.png``). Nothing on the supervisor, safety or actuation path imports
  it (``scripts/test_rv_clay.py`` checks the import graph).
* Unknown space is UNKNOWN_RGB, never free: sparse ``occ`` lists occupied
  cells only, so anything no primitive covers stays unknown, and a cell whose
  class index is not recognised draws in UNKNOWN_CELL_RGB.
* Red only for road edges and curbs (Michael's colour rule, as ``occ_viz``);
  a parked track is orange.
* Deterministic: fixed draw order, strict z-test, stdlib PNG encoder.

Frame: GVD ego frame, +X right, +Y forward, +Z up, ground at z = 0; chase pose
from ``config/cameras.yaml`` ``chase_camera`` via ``reality_view_c``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from python.viz.occ_viz import MAX_OCC_CELLS, OCC_CLASS_NAMES
from python.viz.reality_view_c import UNKNOWN_RGB, CameraPose, chase_pose_default, encode_png_bytes

DEFAULT_W, DEFAULT_H = 640, 360          # cameras.yaml chase_camera live_res
SCENE_KEYS = ("occ", "tracks", "edges", "lanes", "crosswalks", "stop_lines")
CLASS_RGB = {"other": (168, 160, 150), "drivable": (88, 92, 100), "vehicle": (214, 200, 180)}
UNKNOWN_CELL_RGB = (70, 64, 60)
MOTION_RGB = {"same_way": (90, 170, 100), "oncoming": (225, 190, 60), "crossing": (150, 100, 190),
              "alongside": (80, 130, 210), "parked": (235, 150, 50), "unknown": (80, 130, 210)}
EDGE_RGB = {"road_edge": (225, 45, 40), "curb": (225, 45, 40)}
LANE_RGB = {"white": (235, 235, 230), "yellow": (230, 190, 40)}
MARK_RGB = (235, 235, 230)
FACE_SHADE = (1.0, 0.82, 0.66)            # top, +-length faces, +-width faces
RIBBON_W = {"edge": 0.30, "lane": 0.15, "mark": 0.40}
RIBBON_Z = {"edge": 0.03, "lane": 0.02, "mark": 0.02}
TRACK_DEFAULT = {"l": 4.5, "w": 1.9, "h": 1.5}


@dataclass(frozen=True)
class ClayRender:
    rgb: np.ndarray        # (H, W, 3) uint8
    depth_m: np.ndarray    # (H, W) float64, 0 where nothing drawn
    observed: np.ndarray   # (H, W) bool, True where a primitive was drawn
    drawn: int             # triangles that hit at least one pixel


def palette() -> dict[str, tuple[int, int, int]]:
    """Every base colour the renderer can use, by role (tests check red is edges/curbs only)."""
    pal = {f"class:{k}": v for k, v in CLASS_RGB.items()}
    pal.update({f"motion:{k}": v for k, v in MOTION_RGB.items()})
    pal.update({f"edge:{k}": v for k, v in EDGE_RGB.items()})
    pal.update({f"lane:{k}": v for k, v in LANE_RGB.items()})
    pal.update({"mark": MARK_RGB, "unknown": tuple(UNKNOWN_RGB), "unknown_cell": UNKNOWN_CELL_RGB})
    return pal


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def _shade(rgb: Sequence[int], i: int) -> tuple[int, int, int]:
    return tuple(int(c) for c in (np.array(rgb, dtype=np.float64) * FACE_SHADE[i]).astype(np.uint8))


class _Raster:
    def __init__(self, cam: CameraPose) -> None:
        self.cam, self.R, self.pos = cam, cam.rotation_matrix(), np.array(cam.pos, dtype=np.float64)
        self.rgb = np.empty((cam.height, cam.width, 3), dtype=np.uint8)
        self.rgb[:] = np.array(UNKNOWN_RGB, dtype=np.uint8)
        self.z = np.full((cam.height, cam.width), np.inf)
        self.drawn = 0

    def tri(self, pts: np.ndarray, rgb: Sequence[int]) -> None:
        c = (pts - self.pos) @ self.R.T          # columns: right, up, fwd
        zf = c[:, 2]
        if (zf <= self.cam.near_m).any() or (zf >= self.cam.far_m).any():
            return
        u = self.cam.cx + self.cam.fx * c[:, 0] / zf
        v = self.cam.cy - self.cam.fy * c[:, 1] / zf
        x0, x1 = max(int(math.floor(u.min())), 0), min(int(math.ceil(u.max())), self.cam.width - 1)
        y0, y1 = max(int(math.floor(v.min())), 0), min(int(math.ceil(v.max())), self.cam.height - 1)
        if x0 > x1 or y0 > y1:
            return
        area = (u[1] - u[0]) * (v[2] - v[0]) - (v[1] - v[0]) * (u[2] - u[0])
        if abs(area) < 1e-9:
            return
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((u[2] - u[1]) * (py - v[1]) - (v[2] - v[1]) * (px - u[1])) / area
        w1 = ((u[0] - u[2]) * (py - v[2]) - (v[0] - v[2]) * (px - u[2])) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            return
        depth = 1.0 / (w0 / zf[0] + w1 / zf[1] + w2 / zf[2])
        zb = self.z[y0:y1 + 1, x0:x1 + 1]
        m = inside & (depth < zb)
        if m.any():
            zb[m] = depth[m]
            self.rgb[y0:y1 + 1, x0:x1 + 1][m] = np.array(rgb, dtype=np.uint8)
            self.drawn += 1

    def quad(self, q: np.ndarray, rgb: Sequence[int]) -> None:
        self.tri(q[[0, 1, 2]], rgb)
        self.tri(q[[0, 2, 3]], rgb)

    def box(self, ctr: Sequence[float], ax: np.ndarray, half: Sequence[float], rgb: Sequence[int]) -> None:
        """Box with length axis ``ax`` (unit, ground plane); top + camera-facing sides, shaded."""
        c = np.array(ctr, dtype=np.float64)
        ay, az = np.array([-ax[1], ax[0], 0.0]), np.array([0.0, 0.0, 1.0])
        e = (ax * half[0], ay * half[1], az * half[2])
        faces = ((az, e[2], e[0], e[1], 0), (ax, e[0], e[1], e[2], 1), (-ax, -e[0], e[1], e[2], 1),
                 (ay, e[1], e[0], e[2], 2), (-ay, -e[1], e[0], e[2], 2))
        for n, off, s, t, shade in faces:
            fc = c + off
            if float(np.dot(n, self.pos - fc)) <= 0.0:
                continue
            self.quad(np.array([fc - s - t, fc + s - t, fc + s + t, fc - s + t]), _shade(rgb, shade))

    def ribbon(self, pts: Sequence[Sequence[float]], width: float, z: float, rgb: Sequence[int]) -> None:
        for a, b in zip(pts[:-1], pts[1:]):
            d = np.array([b[0] - a[0], b[1] - a[1]], dtype=np.float64)
            n = float(np.hypot(*d))
            if n < 1e-6:
                continue
            o = np.array([-d[1], d[0]]) / n * (width / 2.0)
            q = [(a[0] - o[0], a[1] - o[1]), (b[0] - o[0], b[1] - o[1]), (b[0] + o[0], b[1] + o[1]), (a[0] + o[0], a[1] + o[1])]
            self.quad(np.array([(x, y, z) for x, y in q]), rgb)


def _pts(rec: Any) -> list[tuple[float, float]]:
    raw = rec.get("pts") if isinstance(rec, Mapping) else None
    out = []
    for p in raw if isinstance(raw, (list, tuple)) else []:
        if isinstance(p, (list, tuple)) and len(p) >= 2 and _num(p[0]) is not None and _num(p[1]) is not None:
            out.append((float(p[0]), float(p[1])))
    return out


def _cells(r: _Raster, occ: Any) -> None:
    if not isinstance(occ, Mapping):
        return
    vox, origin, cells = _num(occ.get("voxel")), occ.get("origin"), occ.get("cells")
    if vox is None or vox <= 0 or not isinstance(origin, (list, tuple)) or len(origin) != 3 or not isinstance(cells, list):
        return
    org = [_num(o) for o in origin]
    if None in org:
        return
    names = occ.get("classes")
    names = names if isinstance(names, list) and all(isinstance(n, str) for n in names) else list(OCC_CLASS_NAMES)
    ax = np.array([1.0, 0.0, 0.0])
    for cell in cells[:MAX_OCC_CELLS]:
        if not isinstance(cell, (list, tuple)) or len(cell) != 4 or any(_num(v) is None for v in cell):
            continue
        ix, iy, iz, k = (int(v) for v in cell)
        rgb = CLASS_RGB.get(names[k], UNKNOWN_CELL_RGB) if 0 <= k < len(names) else UNKNOWN_CELL_RGB
        ctr = [org[0] + (ix + 0.5) * vox, org[1] + (iy + 0.5) * vox, org[2] + (iz + 0.5) * vox]
        r.box(ctr, ax, (vox / 2.0, vox / 2.0, vox / 2.0), rgb)


def _tracks(r: _Raster, tracks: Any) -> None:
    for tr in tracks if isinstance(tracks, list) else []:
        if not isinstance(tr, Mapping):
            continue
        x, y = _num(tr.get("x")), _num(tr.get("y"))
        if x is None or y is None:
            continue
        dims = {k: (_num(tr.get(k)) or 0.0) if (_num(tr.get(k)) or 0.0) > 0 else d for k, d in TRACK_DEFAULT.items()}
        yaw, z0 = _num(tr.get("yaw")), _num(tr.get("z0")) or 0.0
        yaw = math.pi / 2.0 if yaw is None else yaw      # rad from +x; default faces +y (ego's way)
        motion = tr.get("motion") if tr.get("motion") in MOTION_RGB else "unknown"
        ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        r.box((x, y, z0 + dims["h"] / 2.0), ax, (dims["l"] / 2.0, dims["w"] / 2.0, dims["h"] / 2.0), MOTION_RGB[motion])


def render_scene(scene: Mapping[str, Any], cam: CameraPose | None = None) -> ClayRender:
    """Render a ``gvd_scene`` v1 dict from the chase camera. Reads only ``SCENE_KEYS``."""
    cam = cam or chase_pose_default(DEFAULT_W, DEFAULT_H)
    r = _Raster(cam)
    get = scene.get if isinstance(scene, Mapping) else (lambda _k: None)
    s = {k: get(k) for k in SCENE_KEYS}
    _cells(r, s["occ"])
    for ed in s["edges"] if isinstance(s["edges"], list) else []:
        kind = ed.get("class") if isinstance(ed, Mapping) else None
        r.ribbon(_pts(ed), RIBBON_W["edge"], RIBBON_Z["edge"], EDGE_RGB.get(kind, EDGE_RGB["road_edge"]))
    for ln in s["lanes"] if isinstance(s["lanes"], list) else []:
        paint = "yellow" if isinstance(ln, Mapping) and ln.get("paint") == "yellow" else "white"
        r.ribbon(_pts(ln), RIBBON_W["lane"], RIBBON_Z["lane"], LANE_RGB[paint])
    for group in ("crosswalks", "stop_lines"):
        for mk in s[group] if isinstance(s[group], list) else []:
            r.ribbon(_pts(mk), RIBBON_W["mark"], RIBBON_Z["mark"], MARK_RGB)
    _tracks(r, s["tracks"])
    observed = np.isfinite(r.z)
    return ClayRender(rgb=r.rgb, depth_m=np.where(observed, r.z, 0.0), observed=observed, drawn=r.drawn)


def render_png(scene: Mapping[str, Any], cam: CameraPose | None = None) -> bytes:
    return encode_png_bytes(render_scene(scene, cam).rgb)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline clay Reality View: gvd_scene JSON -> chase PNG (model outputs only)")
    ap.add_argument("--scene", required=True, type=Path, help="gvd_scene v1 JSON (e.g. from occ_viz.encode)")
    ap.add_argument("--out", required=True, type=Path, help="PNG to write")
    ap.add_argument("--width", type=int, default=DEFAULT_W)
    ap.add_argument("--height", type=int, default=DEFAULT_H)
    a = ap.parse_args(argv)
    scene = json.loads(a.scene.read_text(encoding="utf-8"))
    res = render_scene(scene, chase_pose_default(a.width, a.height))
    a.out.write_bytes(encode_png_bytes(res.rgb))
    print(f"rv_clay: {res.drawn} triangles, {int(res.observed.sum())} px drawn -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
