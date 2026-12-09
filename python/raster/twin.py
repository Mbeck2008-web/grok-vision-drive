"""Argus-style raster twin of a recorded camera frame (offline only; nothing at runtime imports this).

One twin per ``(clip, i, cam)`` pair from ``raster/pair.py``: flat class colours at 192x108, drawn from that
camera's own mount and K, with the ego pose at the frame's capture stamp. It is a training target / teacher only.

Projection chain (every stage is a function here, so a probe can print each one):

1. world -> vehicle-ORIGIN frame (x right, y forward, z up). BeamNG's state ``pos`` is the ref node, not the jbeam
   origin the camera mounts are measured from, so the ref node's offset (``ref_in_origin``, read from the driven
   model's jbeam via ``python.debug.vehicle_origin``) is added. The pose is the capture-stamp pose from ``pair.py``
   (``Pair.pos`` / ``Pair.dir``); ``up`` is the row's (``capture_stamp`` does not interpolate it).
2. origin -> camera: ``cameras.json`` ``pos_m``, ``direction``, ``up`` (right = direction x up); planar depth z.
3. camera -> pixel: the clip's K scaled to the output size per axis (a 4:3 camera keeps its field of view, so its
   output pixels are not square), pixel centres on integer coordinates.

Depth: one z-buffer over every twin element (a near box hides a far box, paint wins over the road it lies on by a
small depth bias), then the recorded ``raw/<cam>_depth`` (planar cm) at the same pixel: a twin pixel more than
``DEPTH_TOL_M + DEPTH_TOL_FRAC * z`` behind what the camera recorded there is occluded by something the map does not
have (a building, a crest, an unlisted car). Occluded pixels go to ``hidden_cls`` / ``hidden_inst`` only; each traffic
agent is also drawn alone so the part of it behind another agent is in the hidden planes. The visible planes and the
PNG never carry hidden content.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROADS = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
DEFAULT_PAINT = ROOT / "tests" / "fixtures" / "painted" / "west_coast_usa_v103_rows.json.gz"
JBEAM_FIXTURES = ROOT / "tests" / "fixtures" / "vehicles"

OUT_WH = (192, 108)
CLASS_NAMES = ("void", "road", "road_edge", "lane_white", "lane_yellow", "lane_dashed", "double_yellow", "stop_bar", "traffic")
CLASS_ID = {n: k for k, n in enumerate(CLASS_NAMES)}
CLASS_NAME = dict(enumerate(CLASS_NAMES))
PALETTE_BGR = (
    (0, 0, 0),        # void
    (90, 90, 90),     # road
    (0, 0, 220),      # road_edge
    (255, 255, 255),  # lane_white
    (0, 220, 255),    # lane_yellow
    (255, 200, 120),  # lane_dashed
    (0, 140, 255),    # double_yellow
    (255, 0, 255),    # stop_bar
    (0, 255, 0),      # traffic
)
PAINT_CLASSES = frozenset({CLASS_ID[n] for n in ("lane_white", "lane_yellow", "lane_dashed", "double_yellow", "stop_bar")})
LANE_LINE_CLASSES = frozenset({CLASS_ID[n] for n in ("lane_white", "lane_yellow", "lane_dashed", "double_yellow")})
# z-buffer key = z * (1 - bias): paint on the road wins over the road at the same depth; nothing else is biased.
DEPTH_BIAS = {CLASS_ID["road_edge"]: 0.01, **{c: 0.02 for c in PAINT_CLASSES}}

RANGE_M = 100.0  # map and traffic drawn within this XY distance of the ego
Z_DECK_M = 3.0  # deck gate: |dz| <= Z_DECK_M + Z_GRADE * XY distance (same 3 m as the overlay audit, plus a 12 % grade)
Z_GRADE = 0.12
STOP_BAR_MIN_DEG = 60.0  # painted_lanes.STOP_LINE_MIN_DEG: paint at >= 60 deg to the ego heading is a stop bar
ROAD_EDGE_W_M = 0.30
PAINT_LIFT_M = 0.02
MIN_PX = 1.0  # ribbons are widened to at least one output pixel (foreshortening included) so far paint does not vanish
MAX_RIBBON_HALF_W_M = 1.5  # cap on that widening (a stop bar 80 m out would otherwise become metres deep)
DEPTH_TOL_M = 0.5
DEPTH_TOL_FRAC = 0.05
NEAR_CLIP_M = 0.05
TRAFFIC_ROW_REACH = 2  # state.traffic is logged on every 3rd row: borrow the nearest logged row within +-2 rows
TRAFFIC_SAME_EPISODE_M = 30.0  # ... whose ego is within this of ours (never across a respawn)
TRAFFIC_BOTTOM_BELOW_POS_M = 0.3  # traffic ``pos`` is the agent's ref node, ~0.1-0.3 m above the ground (unmeasured)
# Fidelity metric
LAT_BAND_M = 1.0  # twin / camera paint within this many metres (along y) of the label lookahead
LAT_SEARCH_M = 2.5  # nearest paint further than this from the label line is a miss
LAT_CLUSTER_M = 0.5  # paint within this of the nearest point is the same painted line


# ----------------------------------------------------------------------------------------- geometry
def _unit(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError(f"zero vector {v}")
    return a / n


@dataclass(frozen=True)
class Camera:
    id: str
    K: np.ndarray  # 3x3 at the output size
    pos_m: np.ndarray  # mount, vehicle-origin frame
    R: np.ndarray  # rows: right, up, forward (origin frame)
    width: int
    height: int
    near: float
    far: float

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any], out_wh: tuple[int, int] | None = OUT_WH) -> "Camera":
        w, h = (int(x) for x in meta["resolution"])
        k = meta.get("intrinsics") or {}
        if not k and "K" in meta:  # state.jsonl cams entry: K = [fx, fy, cx, cy]
            fx, fy, cx, cy = (float(x) for x in meta["K"])
        else:
            fx, fy, cx, cy = (float(k[n]) for n in ("fx", "fy", "cx", "cy"))
        ow, oh = (w, h) if out_wh is None else (int(out_wh[0]), int(out_wh[1]))
        sx, sy = ow / w, oh / h
        K = np.asarray([[fx * sx, 0.0, (cx + 0.5) * sx - 0.5], [0.0, fy * sy, (cy + 0.5) * sy - 0.5], [0.0, 0.0, 1.0]])
        fwd, up = _unit(meta["direction"]), _unit(meta["up"])
        right = _unit(np.cross(fwd, up))
        up = np.cross(right, fwd)
        return cls(id=str(meta.get("id", "")), K=K, pos_m=np.asarray(meta["pos_m"], dtype=np.float64),
                   R=np.stack([right, up, fwd]), width=ow, height=oh,
                   near=max(float(meta.get("near_m", NEAR_CLIP_M)), NEAR_CLIP_M), far=float(meta.get("far_m", 1e4)))

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])


@dataclass(frozen=True)
class EgoPose:
    pos: Sequence[float]  # state pos (the ref node), world
    dir: Sequence[float]
    up: Sequence[float] | None = None
    ref_in_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (right, forward, up) from jbeam origin to ref node

    def rotation(self) -> np.ndarray:
        """Rows right, forward, up in world (``vehicle_origin._ego_rotation``)."""
        fwd = _unit(self.dir)
        up = _unit(self.up if self.up is not None else (0.0, 0.0, 1.0))
        right = _unit(np.cross(fwd, up))
        return np.stack([right, fwd, np.cross(right, fwd)])


def world_to_origin(points: Any, pose: EgoPose) -> np.ndarray:
    from python.debug.vehicle_origin import world_to_origin_frame

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return world_to_origin_frame(pts, pose.pos, pose.dir, pose.up, pose.ref_in_origin)


def origin_to_world(points: Any, pose: EgoPose) -> np.ndarray:
    o = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(pose.ref_in_origin, dtype=np.float64)
    return o @ pose.rotation() + np.asarray(pose.pos, dtype=np.float64)


def origin_to_cam(points: Any, cam: Camera) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64).reshape(-1, 3) - cam.pos_m) @ cam.R.T


def world_to_cam(points: Any, pose: EgoPose, cam: Camera) -> np.ndarray:
    """World -> camera (x right, y up, z forward = planar depth)."""
    return origin_to_cam(world_to_origin(points, pose), cam)


def project(cam: Camera, pc: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera points -> ``(uv, z, ok)``; ok = in front of the near plane and inside the frame."""
    pc = np.asarray(pc, dtype=np.float64).reshape(-1, 3)
    z = pc[:, 2]
    with np.errstate(all="ignore"):
        u = cam.K[0, 2] + cam.fx * pc[:, 0] / z
        v = cam.K[1, 2] - cam.fy * pc[:, 1] / z
    ok = (z > cam.near) & np.isfinite(u) & np.isfinite(v) & (u >= -0.5) & (u < cam.width - 0.5) & (v >= -0.5) & (v < cam.height - 0.5)
    return np.stack([u, v], -1), z, ok


def pixel_to_cam(cam: Camera, u: Any, v: Any, z: Any) -> np.ndarray:
    u, v, z = (np.asarray(a, dtype=np.float64).ravel() for a in (u, v, z))
    return np.stack([(u - cam.K[0, 2]) * z / cam.fx, -(v - cam.K[1, 2]) * z / cam.fy, z], -1)


def pixel_to_world(cam: Camera, pose: EgoPose, u: Any, v: Any, z: Any) -> np.ndarray:
    pc = pixel_to_cam(cam, u, v, z)
    return origin_to_world(pc @ cam.R + cam.pos_m, pose)


def cam_world_pos(pose: EgoPose, cam: Camera) -> np.ndarray:
    return origin_to_world(cam.pos_m[None, :], pose)[0]


def points_label_frame(world: Any, label_pos: Sequence[float], label_dir: Sequence[float]) -> np.ndarray:
    """World points -> the 2-D label frame of ``painted_lanes`` (origin the label pose, x right, y forward)."""
    w = np.asarray(world, dtype=np.float64).reshape(-1, 3)
    f = _unit([float(label_dir[0]), float(label_dir[1])])
    r = np.asarray([f[1], -f[0]])
    d = w[:, :2] - np.asarray([float(label_pos[0]), float(label_pos[1])])
    return np.stack([d @ r, d @ f], -1)


# ----------------------------------------------------------------------------------------- scene
@dataclass
class Scene:
    tris: np.ndarray  # (N, 3, 3) world
    cls: np.ndarray  # (N,) uint8
    inst: np.ndarray  # (N,) int32, traffic agent index or -1

    @classmethod
    def empty(cls) -> "Scene":
        return cls(np.zeros((0, 3, 3)), np.zeros(0, np.uint8), np.zeros(0, np.int32))

    @classmethod
    def from_quads(klass, quads: Any, cls: int, inst: int = -1) -> "Scene":
        q = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 3)
        tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        n = len(tris)
        return klass(tris, np.full(n, int(cls), np.uint8), np.full(n, int(inst), np.int32))

    @staticmethod
    def concat(parts: Iterable["Scene"]) -> "Scene":
        parts = [p for p in parts if len(p.tris)]
        if not parts:
            return Scene.empty()
        return Scene(np.concatenate([p.tris for p in parts]), np.concatenate([p.cls for p in parts]),
                     np.concatenate([p.inst for p in parts]))


def _box_quads(center: np.ndarray, fwd: np.ndarray, length: float, width: float, z0: float, z1: float) -> np.ndarray:
    f = np.asarray([fwd[0], fwd[1], 0.0])
    f = f / max(np.linalg.norm(f), 1e-9)
    r = np.asarray([f[1], -f[0], 0.0])
    hl, hw = 0.5 * length, 0.5 * width
    base = [center[:2] + s * hl * f[:2] + t * hw * r[:2] for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    lo = [np.r_[b, z0] for b in base]
    hi = [np.r_[b, z1] for b in base]
    faces = [[lo[0], lo[1], lo[2], lo[3]], [hi[0], hi[1], hi[2], hi[3]]]
    for a in range(4):
        b = (a + 1) % 4
        faces.append([lo[a], lo[b], hi[b], hi[a]])
    return np.asarray(faces)


def traffic_scene(traffic: Sequence[Mapping[str, Any]], *, near_pos: Sequence[float] | None = None,
                  range_m: float = RANGE_M) -> Scene:
    """Oriented boxes from recorded ``state.traffic`` (``length_m`` / ``width_m`` / ``height_m``); instance = index."""
    parts = []
    for k, a in enumerate(traffic or []):
        try:
            pos = np.asarray(a["pos"], dtype=np.float64)
            d = a.get("dir") or [math.cos(float(a["heading_rad"])), math.sin(float(a["heading_rad"])), 0.0]
            length, width, height = (float(a[n]) for n in ("length_m", "width_m", "height_m"))
        except (KeyError, TypeError, ValueError):
            continue
        if near_pos is not None and math.hypot(pos[0] - near_pos[0], pos[1] - near_pos[1]) > range_m:
            continue
        z0 = pos[2] - TRAFFIC_BOTTOM_BELOW_POS_M
        parts.append(Scene.from_quads(_box_quads(pos, np.asarray(d, dtype=np.float64), length, width, z0, z0 + height),
                                      CLASS_ID["traffic"], inst=k))
    return Scene.concat(parts)


def paint_class(material: Any) -> int | None:
    from python.debug.painted_lanes import is_paint

    m = str(material).lower()
    if not is_paint(m):
        return None
    if "yellowblack" in m:
        return CLASS_ID["double_yellow"]
    if "dashed" in m:
        return CLASS_ID["lane_dashed"]
    if "yellow" in m:
        return CLASS_ID["lane_yellow"]
    return CLASS_ID["lane_white"]


def _ribbon_quads(a: np.ndarray, b: np.ndarray, wa: np.ndarray, wb: np.ndarray, lift: float) -> np.ndarray:
    """Flat quads along segments a->b (N,3), half widths per end, perpendicular in XY."""
    d = b[:, :2] - a[:, :2]
    n = np.hypot(d[:, 0], d[:, 1])
    keep = n > 1e-6
    a, b, wa, wb, d, n = a[keep], b[keep], wa[keep], wb[keep], d[keep], n[keep]
    p = np.stack([d[:, 1] / n, -d[:, 0] / n, np.zeros(len(n))], -1)  # right of the segment
    lift_v = np.asarray([0.0, 0.0, lift])
    return np.stack([a - p * wa[:, None] + lift_v, a + p * wa[:, None] + lift_v,
                     b + p * wb[:, None] + lift_v, b - p * wb[:, None] + lift_v], 1)


class MapIndex:
    """Nav-road surfaces + edges (``road_network``) and painted segments (decals), gridded for range queries."""

    CELL = 50.0

    def __init__(self, roads: Iterable[Mapping[str, Any]], decals: Iterable[Mapping[str, Any]]) -> None:
        from python.debug.painted_lanes import _catmull_rom

        lefts, rights = [], []
        for road in roads:
            edges = road.get("edges") or []
            try:
                left = np.asarray([e["left"][:3] for e in edges], dtype=np.float64)
                right = np.asarray([e["right"][:3] for e in edges], dtype=np.float64)
            except (KeyError, TypeError, ValueError):
                continue
            if len(left) < 2 or left.shape != right.shape:
                continue
            lefts.append(left)
            rights.append(right)
        # Road strips: segment k = (left[k], right[k], right[k+1], left[k+1]).
        self.road_a_l = np.concatenate([l[:-1] for l in lefts]) if lefts else np.zeros((0, 3))
        self.road_a_r = np.concatenate([r[:-1] for r in rights]) if rights else np.zeros((0, 3))
        self.road_b_l = np.concatenate([l[1:] for l in lefts]) if lefts else np.zeros((0, 3))
        self.road_b_r = np.concatenate([r[1:] for r in rights]) if rights else np.zeros((0, 3))
        segs, cls_, wid = [], [], []
        for d in decals:
            c = paint_class(d.get("material"))
            nodes = d.get("nodes") or []
            if c is None or len(nodes) < 2:
                continue
            p = _catmull_rom([list(n) for n in nodes])[:, :3]
            w = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(nodes)),
                          [float(n[3]) if len(n) > 3 and n[3] is not None else 0.15 for n in nodes])
            segs.append(np.hstack([p[:-1], p[1:], w[:-1, None], w[1:, None]]))
            cls_.append(np.full(len(p) - 1, c, np.uint8))
        self.paint = np.vstack(segs) if segs else np.zeros((0, 8))
        self.paint_cls = np.concatenate(cls_) if cls_ else np.zeros(0, np.uint8)
        self._road_grid = self._grid(0.5 * (self.road_a_l[:, :2] + self.road_b_r[:, :2]))
        self._paint_grid = self._grid(0.5 * (self.paint[:, :2] + self.paint[:, 3:5]))

    @classmethod
    def from_fixtures(cls, roads_path: Path | str | None = DEFAULT_ROADS, decals_path: Path | str | None = None) -> "MapIndex":
        return _cached_map(str(roads_path or ""), str(decals_path or DEFAULT_PAINT))

    def _grid(self, mid: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        grid: dict[tuple[int, int], list[int]] = {}
        for j, (x, y) in enumerate(mid):
            grid.setdefault((int(x // self.CELL), int(y // self.CELL)), []).append(j)
        return {k: np.asarray(v) for k, v in grid.items()}

    def _near(self, grid: dict[tuple[int, int], np.ndarray], pos: Sequence[float], range_m: float) -> np.ndarray:
        cx, cy, r = int(pos[0] // self.CELL), int(pos[1] // self.CELL), int(math.ceil(range_m / self.CELL))
        idx = [grid[(cx + a, cy + b)] for a in range(-r, r + 1) for b in range(-r, r + 1) if (cx + a, cy + b) in grid]
        return np.concatenate(idx) if idx else np.zeros(0, np.int64)

    @staticmethod
    def _gate(pts: np.ndarray, pos: Sequence[float], range_m: float) -> np.ndarray:
        dxy = np.hypot(pts[..., 0] - pos[0], pts[..., 1] - pos[1])
        return (dxy <= range_m) & (np.abs(pts[..., 2] - pos[2]) <= Z_DECK_M + Z_GRADE * dxy)

    def scene_for(self, pose: EgoPose, cam: Camera, *, range_m: float = RANGE_M) -> Scene:
        """Road strips, road edges and paint near ``pose`` on the ego deck, ribbons >= MIN_PX wide in ``cam``."""
        pos = [float(x) for x in pose.pos]

        def half_w(a: np.ndarray, b: np.ndarray, w: np.ndarray, end: np.ndarray) -> np.ndarray:
            """Half width at ``end`` (a or b) of ribbons a->b, widened to >= MIN_PX output pixels across.

            Measured in the image: the pixel distance between ``end`` and ``end`` + 1 cm along the ribbon's XY
            normal (so ground foreshortening is included), capped at MAX_RIBBON_HALF_W_M.
            """
            d = b[:, :2] - a[:, :2]
            nrm = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
            n3 = np.stack([d[:, 1] / nrm, -d[:, 0] / nrm, np.zeros(len(nrm))], -1)
            pe, pn = world_to_cam(end, pose, cam), world_to_cam(end + 0.01 * n3, pose, cam)
            p0, p1 = world_to_cam(a, pose, cam), world_to_cam(b, pose, cam)

            def img(q: np.ndarray) -> np.ndarray:
                return np.stack([cam.fx * q[:, 0] / q[:, 2], -cam.fy * q[:, 1] / q[:, 2]], -1)

            with np.errstate(all="ignore"):
                t = img(p1) - img(p0)
                t /= np.linalg.norm(t, axis=1, keepdims=True)
                g = img(pn) - img(pe)
                across = np.abs(t[:, 0] * g[:, 1] - t[:, 1] * g[:, 0]) / 0.01  # pixels per metre across the ribbon
                need = 0.5 * MIN_PX / across
            ok = (pe[:, 2] > cam.near) & (p0[:, 2] > cam.near) & (p1[:, 2] > cam.near) & np.isfinite(need)
            need = np.where(ok, need, 0.0)
            return np.maximum(0.5 * w, np.minimum(need, MAX_RIBBON_HALF_W_M))

        parts = []
        j = self._near(self._road_grid, pos, range_m)
        if len(j):
            al, ar, bl, br = self.road_a_l[j], self.road_a_r[j], self.road_b_l[j], self.road_b_r[j]
            keep = (self._gate(al, pos, range_m) & self._gate(ar, pos, range_m) & self._gate(bl, pos, range_m)
                    & self._gate(br, pos, range_m))
            al, ar, bl, br = al[keep], ar[keep], bl[keep], br[keep]
            if len(al):
                parts.append(Scene.from_quads(np.stack([al, ar, br, bl], 1), CLASS_ID["road"]))
                ew = np.full(len(al), ROAD_EDGE_W_M)
                for a, b in ((al, bl), (ar, br)):
                    parts.append(Scene.from_quads(_ribbon_quads(a, b, half_w(a, b, ew, a), half_w(a, b, ew, b), PAINT_LIFT_M),
                                                  CLASS_ID["road_edge"]))
        j = self._near(self._paint_grid, pos, range_m)
        if len(j):
            s, c = self.paint[j], self.paint_cls[j]
            a, b = s[:, :3], s[:, 3:6]
            keep = self._gate(a, pos, range_m) & self._gate(b, pos, range_m)
            s, c, a, b = s[keep], c[keep], a[keep], b[keep]
            if len(s):
                f = _unit([float(pose.dir[0]), float(pose.dir[1])])
                d = b[:, :2] - a[:, :2]
                cosang = np.abs(d @ f) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
                stop = (cosang <= math.cos(math.radians(STOP_BAR_MIN_DEG))) & (c != CLASS_ID["double_yellow"])
                c = np.where(stop, CLASS_ID["stop_bar"], c).astype(np.uint8)
                q = _ribbon_quads(a, b, half_w(a, b, s[:, 6], a), half_w(a, b, s[:, 7], b), 2 * PAINT_LIFT_M)
                ok = np.hypot(d[:, 0], d[:, 1]) > 1e-6
                c = c[ok]
                tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                parts.append(Scene(tris, np.concatenate([c, c]), np.full(len(tris), -1, np.int32)))
        return Scene.concat(parts)


@lru_cache(maxsize=4)
def _cached_map(roads_path: str, decals_path: str) -> MapIndex:
    roads: list[Mapping[str, Any]] = []
    if roads_path:
        with gzip.open(roads_path, "rt", encoding="utf-8") as h:
            net = json.load(h)["road_network"]
        roads = list(net.values()) if isinstance(net, Mapping) else list(net)
    p = Path(decals_path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as h:  # type: ignore[operator]
        d = json.load(h)
    decals = d["decals"] if isinstance(d, Mapping) else d
    return MapIndex(roads, decals)


# ----------------------------------------------------------------------------------------- raster
def _clip_near(tri: np.ndarray, near: float) -> list[np.ndarray]:
    """Sutherland-Hodgman against z >= near (camera frame); returns the fan triangles."""
    inside = tri[:, 2] >= near
    if inside.all():
        return [tri]
    if not inside.any():
        return []
    poly = []
    for k in range(3):
        a, b = tri[k], tri[(k + 1) % 3]
        ia, ib = a[2] >= near, b[2] >= near
        if ia:
            poly.append(a)
        if ia != ib:
            t = (near - a[2]) / (b[2] - a[2])
            poly.append(a + t * (b - a))
    return [np.stack([poly[0], poly[k], poly[k + 1]]) for k in range(1, len(poly) - 1)]


def _zbuffer(tris_c: np.ndarray, cls: np.ndarray, inst: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = cam.height, cam.width
    key = np.full((H, W), np.inf)
    zb = np.full((H, W), np.inf)
    cb = np.zeros((H, W), np.uint8)
    ib = np.full((H, W), -1, np.int32)
    fx, fy, cx, cy = cam.fx, cam.fy, cam.K[0, 2], cam.K[1, 2]
    for tri0, c, k in zip(tris_c, cls, inst):
        bias = 1.0 - DEPTH_BIAS.get(int(c), 0.0)
        for tri in _clip_near(tri0, cam.near):
            z = tri[:, 2]
            u = cx + fx * tri[:, 0] / z
            v = cy - fy * tri[:, 1] / z
            u0, u1 = max(int(math.ceil(u.min())), 0), min(int(math.floor(u.max())), W - 1)
            v0, v1 = max(int(math.ceil(v.min())), 0), min(int(math.floor(v.max())), H - 1)
            if u0 > u1 or v0 > v1:
                continue
            area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
            if abs(area) < 1e-12:
                continue
            gu, gv = np.meshgrid(np.arange(u0, u1 + 1, dtype=np.float64), np.arange(v0, v1 + 1, dtype=np.float64))
            w0 = ((u[1] - gu) * (v[2] - gv) - (u[2] - gu) * (v[1] - gv)) / area
            w1 = ((u[2] - gu) * (v[0] - gv) - (u[0] - gu) * (v[2] - gv)) / area
            w2 = 1.0 - w0 - w1
            eps = -1e-9
            m = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            if not m.any():
                continue
            zz = 1.0 / (w0 / z[0] + w1 / z[1] + w2 / z[2])  # perspective-correct planar depth
            kk = zz * bias
            sub_k = key[v0:v1 + 1, u0:u1 + 1]
            win = m & (kk < sub_k)
            if not win.any():
                continue
            sub_k[win] = kk[win]
            zb[v0:v1 + 1, u0:u1 + 1][win] = zz[win]
            cb[v0:v1 + 1, u0:u1 + 1][win] = c
            ib[v0:v1 + 1, u0:u1 + 1][win] = k
    return cb, zb, ib


@dataclass
class Twin:
    cam: str
    cls: np.ndarray  # (H, W) uint8 visible class ids
    z: np.ndarray  # (H, W) planar depth of the visible twin surface, inf where void
    inst: np.ndarray  # (H, W) visible traffic instance, -1 elsewhere
    hidden_cls: np.ndarray  # occluded twin content, side label only
    hidden_inst: np.ndarray
    hidden_z: np.ndarray
    stats: dict[str, Any] = field(default_factory=dict)
    traffic_full: np.ndarray | None = None  # all traffic boxes rasterised alone (no recorded-depth test): metric only
    depth: np.ndarray | None = None  # the recorded depth handed to render, if any


def depth_tol(z: Any) -> Any:
    return DEPTH_TOL_M + DEPTH_TOL_FRAC * z


def render(scene: Scene, pose: EgoPose, cam: Camera, depth_m: np.ndarray | None = None) -> Twin:
    """Rasterise ``scene`` from ``cam`` at ``pose``; ``depth_m`` (H, W) recorded planar depth, inf = nothing hit."""
    H, W = cam.height, cam.width
    if len(scene.tris):
        tc = world_to_cam(scene.tris.reshape(-1, 3), pose, cam).reshape(-1, 3, 3)
        # Drop triangles entirely behind the camera or past far before the python loop.
        keep = (tc[:, :, 2].max(axis=1) >= cam.near) & (tc[:, :, 2].min(axis=1) <= cam.far)
        tc, cls, inst = tc[keep], scene.cls[keep], scene.inst[keep]
    else:
        tc, cls, inst = np.zeros((0, 3, 3)), np.zeros(0, np.uint8), np.zeros(0, np.int32)
    fc, fz, fi = _zbuffer(tc, cls, inst, cam)
    if depth_m is not None:
        d = np.asarray(depth_m, dtype=np.float64)
        if d.shape != (H, W):
            raise ValueError(f"depth {d.shape} != twin {(H, W)}")
        with np.errstate(invalid="ignore"):
            seen = (fc > 0) & (fz <= d + depth_tol(fz))
    else:
        seen = fc > 0
    occl = (fc > 0) & ~seen
    vis_c = np.where(seen, fc, 0).astype(np.uint8)
    vis_z = np.where(seen, fz, np.inf)
    vis_i = np.where(seen, fi, -1).astype(np.int32)
    hid_c = np.where(occl, fc, 0).astype(np.uint8)
    hid_z = np.where(occl, fz, np.inf)
    hid_i = np.where(occl, fi, -1).astype(np.int32)
    agents: dict[int, dict[str, int]] = {}
    tmask = cls == CLASS_ID["traffic"]
    traffic_full = _zbuffer(tc[tmask], cls[tmask], inst[tmask], cam)[0] > 0 if tmask.any() else np.zeros((H, W), bool)
    for k in sorted({int(x) for x in inst.tolist() if x >= 0}):
        m = inst == k
        ac, az, _ = _zbuffer(tc[m], cls[m], inst[m], cam)
        full = ac > 0
        hidden_k = full & (vis_i != k)
        closer = hidden_k & ((hid_c != CLASS_ID["traffic"]) | (az < hid_z))
        hid_c[closer] = CLASS_ID["traffic"]
        hid_i[closer] = k
        hid_z[closer] = az[closer]
        agents[k] = {"full_px": int(full.sum()), "visible_px": int((vis_i == k).sum()), "hidden_px": int(hidden_k.sum())}
    stats = {
        "tris": int(len(tc)),
        "visible_px": {CLASS_NAME[c]: int((vis_c == c).sum()) for c in range(1, len(CLASS_NAMES))},
        "hidden_px": {CLASS_NAME[c]: int((hid_c == c).sum()) for c in range(1, len(CLASS_NAMES))},
        "occluded_by_depth_px": int(occl.sum()),
        "agents": agents,
    }
    return Twin(cam.id, vis_c, vis_z, vis_i, hid_c, hid_i, hid_z, stats, traffic_full=traffic_full, depth=depth_m)


def twin_png(twin: Twin) -> np.ndarray:
    """Flat-colour BGR image of the VISIBLE classes only."""
    return np.asarray(PALETTE_BGR, dtype=np.uint8)[twin.cls]


def hidden_leak(twin: Twin) -> int:
    """Pixels whose hidden instance also shows in the visible plane (must be 0)."""
    return int(((twin.hidden_inst >= 0) & (twin.inst == twin.hidden_inst)).sum())


def occlusion_violations(twin: Twin, depth_m: np.ndarray) -> int:
    """Visible traffic pixels where the recorded depth shows an occluder in front (beyond the depth tolerance)."""
    d = np.asarray(depth_m, dtype=np.float64)
    m = twin.cls == CLASS_ID["traffic"]
    with np.errstate(invalid="ignore"):
        return int((m & (d < twin.z - depth_tol(twin.z))).sum())


# ----------------------------------------------------------------------------------------- fidelity
def lateral_errors(points_xy: Any, gt_lines: Sequence[Sequence[tuple[float, float]]], *, band_m: float = LAT_BAND_M,
                   search_m: float = LAT_SEARCH_M, cluster_m: float = LAT_CLUSTER_M) -> dict[str, Any]:
    """Lateral |x| error of painted points (label frame) against label line points ``(x, y)``.

    For each label point: paint within ``band_m`` along y; the paint point nearest in x; the painted line is the
    paint within ``cluster_m`` of it, and its x is their median. Nearest further than ``search_m`` -> a miss.
    """
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    items, errs, missed = [], [], 0
    for li, line in enumerate(gt_lines):
        for gx, gy in line:
            if gx is None or gy is None or not (math.isfinite(gx) and math.isfinite(gy)):
                continue
            cand = pts[np.abs(pts[:, 1] - gy) <= band_m] if len(pts) else pts
            if not len(cand):
                missed += 1
                items.append({"line": li, "y": gy, "gt_x": gx, "x": None, "err": None, "why": "no paint in band"})
                continue
            dx = cand[:, 0] - gx
            j = int(np.argmin(np.abs(dx)))
            if abs(dx[j]) > search_m:
                missed += 1
                items.append({"line": li, "y": gy, "gt_x": gx, "x": None, "err": None, "why": "nearest paint > search"})
                continue
            x = float(np.median(cand[np.abs(cand[:, 0] - cand[j, 0]) <= cluster_m, 0]))
            errs.append(abs(x - gx))
            items.append({"line": li, "y": gy, "gt_x": gx, "x": x, "err": abs(x - gx), "why": None})
    return {"matched": len(errs), "missed": missed, "median_m": float(np.median(errs)) if errs else float("nan"),
            "p90_m": float(np.quantile(errs, 0.9)) if errs else float("nan"), "errors": errs, "items": items}


def twin_paint_points(twin: Twin, cam: Camera, pose: EgoPose, classes: frozenset[int] = LANE_LINE_CLASSES) -> np.ndarray:
    """World points of the visible twin lane-line pixels (back-projected through the twin's own depth)."""
    v, u = np.nonzero(np.isin(twin.cls, list(classes)))
    if not len(u):
        return np.zeros((0, 3))
    return pixel_to_world(cam, pose, u, v, twin.z[v, u])


# ----------------------------------------------------------------------------------------- recorded data
def load_depth_m(path: Path | str, cam: Camera, far_m: float | None = None) -> np.ndarray:
    """Recorded planar depth (uint16 cm) -> metres at the camera's output size; no hit (>= far) -> inf."""
    import cv2

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    d = raw.astype(np.float64) / 100.0
    far = cam.far if far_m is None else far_m
    d[(raw == 0) | (d >= far - 0.06)] = np.inf
    if d.shape != (cam.height, cam.width):
        d = cv2.resize(d, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
    return d


class RefOffsetMissing(RuntimeError):
    """The driven car's ref-node offset cannot be read from vehicle-model data."""


def resolve_ref_offset(clip_dir: Path | str, *, vehicle_zip: Path | str | None = None) -> tuple[tuple[float, float, float], str]:
    """``(ref_in_origin_m, source)`` for the car driven in ``clip_dir``, read from vehicle-model data only.

    The model is the clip's ``collect.json`` ``ego.model`` (no default). The offset is the ``ref:`` node of the
    jbeam ``refNodes`` table (``-x, -y, +z``; jbeam +x left, +y backward), from, in order: a vehicle zip
    (``vehicle_zip``, else ``$GVD_VEHICLE_ZIP``), the clip's own ``vehicles/<model>.zip``, or the in-repo excerpt
    ``tests/fixtures/vehicles/<model>_refnodes.jbeam``. Never a hard-coded number: no data -> ``RefOffsetMissing``.
    """
    import os

    from python.debug.vehicle_origin import ego_model_from_collect, ref_in_origin_frame_m

    clip = Path(clip_dir)
    model = ego_model_from_collect(json.loads((clip / "collect.json").read_text()))
    cands: list[tuple[str, Path, bool]] = []
    for z in (vehicle_zip, os.environ.get("GVD_VEHICLE_ZIP"), clip / "vehicles" / f"{model}.zip"):
        if z and Path(z).is_file():
            cands.append(("zip", Path(z), True))
    fixture = JBEAM_FIXTURES / f"{model}_refnodes.jbeam"
    if fixture.is_file():
        cands.append(("jbeam", fixture, False))
    errors = []
    for _kind, path, is_zip in cands:
        try:
            ref, src = ref_in_origin_frame_m(model, vehicle_zip=path) if is_zip else ref_in_origin_frame_m(model, jbeam=path)
            return tuple(float(x) for x in ref), f"{path} ({src})"  # type: ignore[return-value]
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    raise RefOffsetMissing(
        f"{clip.name}: no ref-node offset for ego.model={model}: looked for a vehicle zip (vehicle_zip / $GVD_VEHICLE_ZIP / "
        f"{clip / 'vehicles' / (model + '.zip')}) and {fixture}" + (f"; errors: {'; '.join(errors)}" if errors else "")
        + ". The twin never assumes a default offset.")


def resolve_ref_offset_model(model: str) -> tuple[tuple[float, float, float], str]:
    """``(ref_in_origin_m, source)`` for ``model`` from the in-repo jbeam excerpt; ``RefOffsetMissing`` if there is none."""
    from python.debug.vehicle_origin import ref_in_origin_frame_m

    fixture = JBEAM_FIXTURES / f"{model}_refnodes.jbeam"
    if not fixture.is_file():
        raise RefOffsetMissing(f"no ref-node data for model={model}: {fixture} missing")
    ref, src = ref_in_origin_frame_m(model, jbeam=fixture)
    return tuple(float(x) for x in ref), f"{fixture} ({src})"  # type: ignore[return-value]


@lru_cache(maxsize=32)
def _clip_meta(clip_dir: str) -> tuple[dict[str, dict[str, Any]], tuple[float, float, float], dict[int, dict[str, Any]], str]:
    from python.raster.pair import _read_jsonl

    clip = Path(clip_dir)
    cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text())["cameras"]}
    ref, src = resolve_ref_offset(clip)
    rows = {int(r["i"]): r for r in _read_jsonl(clip / "state.jsonl")}
    return cams, ref, rows, src


def ref_offset_source(clip_dir: Path | str) -> str:
    return _clip_meta(str(clip_dir))[3]


def pair_pose(clip_dir: Path | str, pair: Any, *, use_stamp: bool = True, ref: bool = True) -> EgoPose:
    """The ego pose for a ``pair.Pair``: capture-stamp pos / dir, the row's up, the jbeam ref offset."""
    _cams, ref_off, rows, _src = _clip_meta(str(clip_dir))
    ego = rows[int(pair.i)]["ego"]
    pos, d = (pair.pos, pair.dir) if use_stamp and pair.pos is not None else (ego["pos"], ego["dir"])
    return EgoPose(pos=list(pos), dir=list(d), up=ego.get("up"), ref_in_origin=ref_off if ref else (0.0, 0.0, 0.0))


def _ego_read_time(row: Mapping[str, Any]) -> float | None:
    ego = row.get("ego") or {}
    a, b = ego.get("pc_before"), ego.get("pc_after")
    return 0.5 * (float(a) + float(b)) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def traffic_at(rows: Mapping[int, Mapping[str, Any]], i: int, cap_est: float | None) -> tuple[list[dict[str, Any]], str]:
    """Recorded traffic for row ``i``, moved to the frame's capture time with each agent's ``vel``.

    ``state.traffic`` is logged on every 3rd row only, so the nearest logged row within ``TRAFFIC_ROW_REACH`` (same
    episode: its ego within ``TRAFFIC_SAME_EPISODE_M``) is used. Agents carry no stamp of their own: they are taken as
    read with the ego (``ego.pc_before/after``) and advanced by ``vel * (cap_est - that read)`` (perf clock; when
    either is missing, by the row-t gap only). Returns (agents, how).
    """
    me = rows.get(i)
    if me is None:
        return [], "no_row"
    best = None
    for d in sorted(range(-TRAFFIC_ROW_REACH, TRAFFIC_ROW_REACH + 1), key=abs):
        r = rows.get(i + d)
        if r is None or not r.get("traffic"):
            continue
        ea, eb = (r.get("ego") or {}).get("pos"), (me.get("ego") or {}).get("pos")
        if ea is None or eb is None or math.dist(ea[:2], eb[:2]) > TRAFFIC_SAME_EPISODE_M:
            continue
        best = (d, r)
        break
    if best is None:
        return [], "none_logged"
    d, src = best
    read = _ego_read_time(src)
    if cap_est is not None and read is not None:
        dt, how = float(cap_est) - read, f"row{d:+d}@capture"
    else:
        t0, t1 = src.get("t"), me.get("t")
        dt = float(t1) - float(t0) if isinstance(t0, (int, float)) and isinstance(t1, (int, float)) else 0.0
        how = f"row{d:+d}@row_t"
    out = []
    for a in src["traffic"]:
        b = dict(a)
        v = a.get("vel")
        if isinstance(v, Sequence) and len(v) >= 3 and a.get("pos") is not None:
            b["pos"] = [float(p) + float(q) * dt for p, q in zip(a["pos"], v)]
        out.append(b)
    return out, how


def render_pair(clip_dir: Path | str, pair: Any, mp: MapIndex, *, out_wh: tuple[int, int] = OUT_WH,
                use_depth: bool = True, use_stamp: bool = True, ref: bool = True) -> Twin:
    """The twin of one ``(clip, i, cam)`` pair: map + recorded traffic, recorded depth occlusion."""
    clip = Path(clip_dir)
    cams, _ref, rows, _src = _clip_meta(str(clip))
    cam = Camera.from_meta(cams[pair.cam], out_wh=out_wh)
    pose = pair_pose(clip, pair, use_stamp=use_stamp, ref=ref)
    traffic, how = traffic_at(rows, int(pair.i), pair.cap_est)
    scene = Scene.concat([mp.scene_for(pose, cam), traffic_scene(traffic, near_pos=pose.pos)])
    depth = None
    if use_depth and pair.depth_file:
        depth = load_depth_m(clip / pair.depth_file, cam, far_m=float(cams[pair.cam].get("far_m", cam.far)))
    t = render(scene, pose, cam, depth)
    t.stats.update({"clip": pair.clip, "i": int(pair.i), "how": pair.how, "depth": depth is not None, "traffic": how})
    return t


def write_twin(twin: Twin, out_dir: Path | str, stem: str) -> dict[str, str]:
    """``<stem>.png`` (visible, flat colours) + ``<stem>.npz`` (cls, inst, z, hidden planes)."""
    import cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    png, npz = out / f"{stem}.png", out / f"{stem}.npz"
    cv2.imwrite(str(png), twin_png(twin))
    np.savez_compressed(npz, cls=twin.cls, inst=twin.inst, z=twin.z.astype(np.float32), hidden_cls=twin.hidden_cls,
                        hidden_inst=twin.hidden_inst, hidden_z=twin.hidden_z.astype(np.float32),
                        classes=np.asarray(CLASS_NAMES))
    return {"png": str(png), "npz": str(npz)}


# ----------------------------------------------------------------------------------------- camera-side paint (metric only)
SEM_ROAD_IDS = (2, 7, 22, 24, 30)  # sem_classes.json: ASPHALT, DASHED_LINE, SOLID_LINE, STREET, ZEBRA_CROSSING
YELLOW_HSV = ((15, 35), 90, 110)  # hue range, min S, min V (the overlay-origin fixture's HSV-yellow rule)
WHITE_MAX_S = 60
WHITE_ABOVE_LOCAL_V = 35  # brighter than the 31-px median of V by this much
WHITE_MEDIAN_PX = 31


def camera_paint_mask(bgr: np.ndarray, sem: np.ndarray | None) -> np.ndarray:
    """Painted-line pixels the camera recorded: HSV yellow, or white well above the local asphalt, on road sem.

    The recorded sem has SOLID_LINE / DASHED_LINE classes but they are nearly empty on these clips (26 px on
    clip_008 i=100 main), so the colour frame is the camera-side truth. Used by the fidelity metric only.
    """
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., k].astype(np.int32) for k in range(3))
    (h0, h1), smin, vmin = YELLOW_HSV
    yellow = (h >= h0) & (h <= h1) & (s >= smin) & (v >= vmin)
    local = cv2.medianBlur(hsv[..., 2], WHITE_MEDIAN_PX).astype(np.int32)
    white = (s < WHITE_MAX_S) & (v >= local + WHITE_ABOVE_LOCAL_V)
    m = yellow | white
    if sem is not None:
        m &= np.isin(sem, SEM_ROAD_IDS)
    return m


def camera_paint_world(clip_dir: Path | str, pair: Any, pose: EgoPose) -> np.ndarray:
    """World points of the camera's painted-line pixels, back-projected through the recorded depth at ``pose``."""
    import cv2

    clip = Path(clip_dir)
    cams, _ref, _rows, _src = _clip_meta(str(clip))
    cam = Camera.from_meta(cams[pair.cam], out_wh=None)
    bgr = cv2.imread(str(clip / pair.file))
    sem = cv2.imread(str(clip / pair.sem_file), cv2.IMREAD_UNCHANGED) if pair.sem_file else None
    if bgr is None or not pair.depth_file:
        return np.zeros((0, 3))
    depth = load_depth_m(clip / pair.depth_file, cam, far_m=float(cams[pair.cam].get("far_m", cam.far)))
    v, u = np.nonzero(camera_paint_mask(bgr, sem) & np.isfinite(depth))
    return pixel_to_world(cam, pose, u, v, depth[v, u])
