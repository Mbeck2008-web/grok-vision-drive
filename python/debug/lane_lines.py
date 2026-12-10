"""Lane-line features with a paint class, from the painted line decals (train/eval labels only).

One feature per painted line the camera sees, in the GVD vehicle frame (x right, y forward, z up, origin
at the state ``pos`` = ref node), each with a class from ``LANE_LINE_CLASSES``.

Schema ``lane_lines`` v2 (``LANE_LINES_VERSION``). main has no lane-line class emitter: ``PaintedLanes`` keeps
every paint decal as its own line with no class. v1 (``LANE_LINE_CLASSES_V1``) names that per-decal reading
(one class per decal material, no double line); no v1 writer ever shipped. Under it a solid double yellow
drawn as two ``line_yellow`` decals is two separate ``solid_yellow`` lines (clip028 f200: decals 8763 + 8765,
plus the ``line_yellowblack`` 8766 under them). v2 adds ``double_solid_yellow`` (Michael: a solid double
yellow is its own class, emitted as ONE feature). A reader must declare the versions it supports:
``validate_lane_lines_row`` / ``read_lane_lines`` reject any other version and any class that version does
not have (no remap of an unknown class to a known one); ``render_role`` has no default.

``double_solid_yellow`` comes from:

* ``line_yellowblack``: the level's own double-yellow decal (0.6 m wide, two yellow stripes on a black
  band). Solid yellow strokes laid inside that band (centre within its half width, 0.30 m, same surface,
  >= ``PAIR_MIN_OVERLAP_M``) are its stripes, not lines of their own: they join the one feature
  (geometry = the band centreline; stroke ids = the band first, then the stripes). clip028 f200 is this
  case: 8763 + 8765 (line_yellow, 0.30 m apart) lie inside 8766 (line_yellowblack); their midline is
  0.11 m (median, max 0.17 m) from the 8766 centreline.
* a PAIR of solid yellow strokes (``line_yellow`` / ``m_line_yellow``) with no band: the feature geometry
  is the midline of the pair over the paired run; both stroke ids stay in the row. A run pairs when, sample
  by sample (every ``STEP_M``), the foot on the other stroke is inside it (not past an end) on the same
  surface (``PAIR_MAX_DZ_M``) and the centre spacing is in the band below, AND over the run the spacing is
  steady (``PAIR_MAX_GAP_SLOPE``), the run is at least ``PAIR_MIN_OVERLAP_M`` long, and neither stroke is
  part of a ladder (in band beside two different strokes over the same stretch: hatch fill). Where the two
  strokes run apart (a junction flare) each continues as its own ``solid_yellow`` feature.

Thresholds, all from the west_coast_usa decals (12752 DecalRoads, ``/workspace/gvd-audit/s2/decals.json``;
survey scripts and logs in ``/workspace/swarm/swarm-4/double-yellow``):

* spacing band: centre spacing > the mean of the two stroke widths (line_yellow node width median 0.20 m,
  p5 0.20, p95 0.30; at or below it the stripes overlap: a splice or a duplicate decal, 18 such stable
  pairs at 0.00-0.12 m) and <= ``PAIR_MAX_GAP_M`` = 0.60 m = the line_yellowblack width (both stripes of
  the level's double decal sit inside it), the same value as ``painted_lanes.DOUBLE_LINE_M``. Stable
  pure pairs found: 8611/8685 0.25 m over 60 m, 10364/10442 0.28 m, 10365/10443 0.30 m. The next real
  yellow-yellow spacing above the band is 0.78-1.03 m (e.g. 9530/9700 0.84 m over 61 m, IQR 0.002): two
  lines, not a double.
* ``PAIR_MAX_GAP_SLOPE`` 0.01 m/m: every pure pair above has |slope| <= 0.0039 m/m (8763/8765 0.0028);
  lines that converge through the band at a junction or taper have |slope| 0.0145-0.11 m/m (3010/3011,
  8694/8724, 7028/7029, 8427/8429, 7770/7772, 3146/3156, 2291/5597, ...).
* ``PAIR_MIN_OVERLAP_M`` 3.0 m: the shortest real paired piece is 4.0 m (10365/10443, the continuation of
  the 10364/10442 double round a corner); the remaining steady in-band runs are 1.0-2.5 m stubs.
* ``PAIR_MAX_DZ_M`` 0.5 m: same road surface (two decks are >= 3 m apart; ``painted_lanes.Z_MAX_M``).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from python.debug.painted_lanes import LANE_LINE_MATERIALS, Z_MAX_M, _catmull_rom

LANE_LINES_VERSION = 2
LANE_LINE_CLASSES_V1 = ("solid_white", "solid_yellow", "dashed_white", "dashed_yellow", "reflectors")
LANE_LINE_CLASSES = LANE_LINE_CLASSES_V1 + ("double_solid_yellow",)
LANE_LINE_CLASSES_BY_VERSION = {1: LANE_LINE_CLASSES_V1, 2: LANE_LINE_CLASSES}

# Decal material -> class. Every LANE_LINE_MATERIALS entry has exactly one class (checked at import).
MATERIAL_CLASS = {
    "line_white": "solid_white",
    "m_line_white": "solid_white",
    "line_yellow": "solid_yellow",
    "m_line_yellow": "solid_yellow",
    "line_dashed_short": "dashed_white",
    "line_dashed_long": "dashed_white",
    "line_dashed_short_yellow": "dashed_yellow",
    "line_yellowblack": "double_solid_yellow",
    "line_reflectors": "reflectors",
}
if set(MATERIAL_CLASS) != set(LANE_LINE_MATERIALS):  # pragma: no cover - import-time contract
    raise RuntimeError("lane_lines.MATERIAL_CLASS must cover painted_lanes.LANE_LINE_MATERIALS exactly")
PAIRABLE = frozenset(m for m, c in MATERIAL_CLASS.items() if c == "solid_yellow")

PAIR_MAX_GAP_M = 0.60
PAIR_MAX_DZ_M = 0.5
PAIR_MIN_OVERLAP_M = 3.0
PAIR_MAX_GAP_SLOPE = 0.01
STEP_M = 0.5
RADIUS_M = 60.0
DEFAULT_WIDTH_M = 0.20
_CELL = 25.0

ROW_KEYS = ("v", "i", "t", "map", "lines")
LINE_KEYS = ("id", "cls", "strokes", "pts", "spacing_m", "overlap_m")
STROKE_KEYS = ("decal", "pid", "material")


class LaneLinesError(ValueError):
    """A ``lane_lines`` row its reader does not support (version, class, shape)."""


def _resample(nodes: list[list[float]]) -> tuple[np.ndarray, float] | None:
    p = _catmull_rom(nodes)[:, :3]
    seg = np.hypot(*np.diff(p[:, :2], axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return None
    t = np.r_[np.arange(0.0, s[-1], STEP_M), s[-1]]
    if len(t) >= 2 and t[-1] - t[-2] < 1e-6:
        t = t[:-1]
    q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1]), np.interp(t, s, p[:, 2])]
    widths = [float(n[3]) for n in nodes if len(n) > 3 and n[3] is not None and float(n[3]) > 0]
    return q, (float(np.median(widths)) if widths else DEFAULT_WIDTH_M)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def pair_spacing_ok(gap: np.ndarray | float, width_a: float, width_b: float) -> np.ndarray | bool:
    """Centre spacing of two parallel strokes that reads as a double line (see module doc)."""
    g = np.asarray(gap, dtype=np.float64)
    return (g > 0.5 * (float(width_a) + float(width_b))) & (g <= PAIR_MAX_GAP_M)


def run_is_parallel(gaps: np.ndarray) -> bool:
    """A painted double keeps its spacing along the run (|d gap / d s| <= ``PAIR_MAX_GAP_SLOPE``); two lines
    converging at a junction or taper sweep through the band."""
    g = np.asarray(gaps, dtype=np.float64)
    if len(g) < 3:
        return False
    slope = float(np.polyfit(np.arange(len(g)) * STEP_M, g, 1)[0])
    return abs(slope) <= PAIR_MAX_GAP_SLOPE


class LaneLineMap:
    """Classed lane-line features of one map; pairs are found once, at load."""

    def __init__(self, decals: Iterable[Mapping[str, Any]]) -> None:
        self.strokes: list[dict[str, Any]] = []
        for k, d in enumerate(decals):
            m = str(d.get("material") or "").strip().lower()
            nodes = d.get("nodes")
            if m not in MATERIAL_CLASS or not nodes or len(nodes) < 2:
                continue
            got = _resample(nodes)
            if got is None:
                continue
            q, w = got
            did = d.get("decal")
            did = int(did) if isinstance(did, int) and not isinstance(did, bool) else k  # a cut-out keeps its map index
            self.strokes.append({"decal": did, "pid": d.get("persistentId"), "material": m, "cls": MATERIAL_CLASS[m],
                                 "pts": q, "width": w})
        self.features = self._build()
        grid: dict[tuple[int, int], set[int]] = defaultdict(set)
        for fi, f in enumerate(self.features):
            for x, y in f["pts"][:, :2]:
                grid[(int(x // _CELL), int(y // _CELL))].add(fi)
        self.grid = {k: sorted(v) for k, v in grid.items()}

    def _cells(self, idx: Iterable[int]) -> dict[tuple[int, int], set[int]]:
        cells: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i in idx:
            for x, y in self.strokes[i]["pts"][:, :2]:
                cells[(int(x // 2.0), int(y // 2.0))].add(i)
        return cells

    def _near(self, cells: Mapping[tuple[int, int], set[int]], i: int) -> set[int]:
        near: set[int] = set()
        for x, y in self.strokes[i]["pts"][:, :2]:
            cx, cy = int(x // 2.0), int(y // 2.0)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    near |= cells.get((cx + dx, cy + dy), set())
        return near

    def _absorb(self) -> tuple[dict[int, list[int]], dict[int, np.ndarray]]:
        """Solid yellow paint laid inside a ``line_yellowblack`` band (parallel, same surface, centre within the
        band's half width, for at least ``PAIR_MIN_OVERLAP_M``) is a stripe of that double line, not a line of
        its own: ``{yellowblack: [absorbed strokes]}`` and the absorbed samples per stroke."""
        idx = [i for i, s in enumerate(self.strokes) if s["material"] in PAIRABLE]
        cells = self._cells(idx)
        into: dict[int, list[int]] = defaultdict(list)
        mask = {i: np.zeros(len(self.strokes[i]["pts"]), dtype=bool) for i in idx}
        for y in (i for i, s in enumerate(self.strokes) if s["material"] == "line_yellowblack"):
            Y = self.strokes[y]
            for k in sorted(self._near(cells, y)):
                gap, _foot, _arc, ok = self._project(self.strokes[k], Y)
                inside = ok & (gap <= 0.5 * Y["width"])
                runs = [(i0, i1) for i0, i1 in _runs(inside) if (i1 - i0) * STEP_M >= PAIR_MIN_OVERLAP_M]
                for i0, i1 in runs:
                    mask[k][i0:i1 + 1] = True
                if runs:
                    into[y].append(k)
        return into, mask

    def _pairs(self, absorbed: Mapping[int, np.ndarray] | None = None) -> list[tuple[int, int, int, int, np.ndarray, np.ndarray]]:
        """``(a, b, i0, i1, mid_pts, gaps)`` per paired run, a < b (indices into ``strokes``). Samples already
        absorbed into a ``line_yellowblack`` band never pair."""
        idx = [i for i, s in enumerate(self.strokes) if s["material"] in PAIRABLE]
        cells = self._cells(idx)
        absorbed = absorbed or {}
        out = []
        for a in idx:
            A = self.strokes[a]
            near = self._near(cells, a)
            for b in sorted(n for n in near if n > a):
                B = self.strokes[b]
                gap, proj, arc_b, ok = self._project(A, B)
                if not ok.any():
                    continue
                good = ok & pair_spacing_ok(gap, A["width"], B["width"])
                if a in absorbed:
                    good &= ~absorbed[a]
                if b in absorbed:
                    jb = np.clip(np.rint(arc_b / STEP_M).astype(int), 0, len(B["pts"]) - 1)
                    good &= ~absorbed[b][jb]
                for i0, i1 in _runs(good):
                    if not run_is_parallel(gap[i0:i1 + 1]):
                        continue
                    mid = 0.5 * (A["pts"][i0:i1 + 1] + proj[i0:i1 + 1])
                    lo_b, hi_b = sorted((float(arc_b[i0]), float(arc_b[i1])))
                    out.append((a, b, i0, i1, mid, gap[i0:i1 + 1], (i0 * STEP_M, i1 * STEP_M), (lo_b, hi_b)))
        # Runs of every length count here (the overlap minimum applies after).
        # Hatch (painted island / gore fill): a stroke that runs in band beside two different strokes over the
        # same stretch is one of a ladder of stripes, not half of a double line. Drop every run touching it.
        spans: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        for a, b, *_rest, sa, sb in out:
            spans[a].append((b, *sa))
            spans[b].append((a, *sb))
        ladder = {k for k, v in spans.items()
                  if any(p != q and min(h1, h2) > max(l1, l2) for p, l1, h1 in v for q, l2, h2 in v)}
        return [r[:6] for r in out if r[0] not in ladder and r[1] not in ladder
                and (r[3] - r[2]) * STEP_M >= PAIR_MIN_OVERLAP_M]

    @staticmethod
    def _project(A: Mapping[str, Any], B: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per A sample: distance to B, the foot point on B, the foot's arc position along B, and whether it
        counts (foot inside B, not past an end; same road surface). Parallelism is judged per run
        (``run_is_parallel``), not per sample."""
        pa = A["pts"]
        pb = B["pts"]
        s0, s1 = pb[:-1], pb[1:]
        d = s1[:, :2] - s0[:, :2]
        dd = np.maximum((d * d).sum(1), 1e-12)
        rel = pa[:, None, :2] - s0[None, :, :2]
        t = (rel * d[None]).sum(2) / dd[None]
        tc = np.clip(t, 0.0, 1.0)
        foot = s0[None, :, :] + tc[..., None] * (s1 - s0)[None, :, :]
        dist = np.hypot(*(pa[:, None, :2] - foot[..., :2]).transpose(2, 0, 1))
        j = np.argmin(dist, axis=1)
        r = np.arange(len(pa))
        gap = dist[r, j]
        f = foot[r, j]
        tj = t[r, j]
        inside = ~(((j == 0) & (tj < 0.0)) | ((j == len(d) - 1) & (tj > 1.0)))
        same = np.abs(pa[:, 2] - f[:, 2]) <= PAIR_MAX_DZ_M
        arc = (j + np.clip(tj, 0.0, 1.0)) * STEP_M
        return gap, f, arc, inside & same

    def _build(self) -> list[dict[str, Any]]:
        feats: list[dict[str, Any]] = []
        covered: dict[int, np.ndarray] = {i: np.zeros(len(s["pts"]), dtype=bool) for i, s in enumerate(self.strokes)}

        def stroke_ref(s: Mapping[str, Any]) -> dict[str, Any]:
            return {"decal": int(s["decal"]), "pid": s["pid"], "material": s["material"]}

        into, absorbed = self._absorb()
        for k, m in absorbed.items():
            covered[k] |= m
        for a, b, i0, i1, mid, gaps in self._pairs(absorbed):
            A, B = self.strokes[a], self.strokes[b]
            covered[a][i0:i1 + 1] = True
            # the B samples whose nearest point on A falls in this run
            pa = A["pts"][i0:i1 + 1, :2]
            db = np.hypot(*(B["pts"][:, None, :2] - pa[None]).transpose(2, 0, 1)).min(1)
            covered[b] |= db <= PAIR_MAX_GAP_M + STEP_M
            feats.append({"cls": "double_solid_yellow", "strokes": [stroke_ref(A), stroke_ref(B)], "pts": mid,
                          "spacing_m": round(float(np.median(gaps)), 3),
                          "overlap_m": round(float((i1 - i0) * STEP_M), 1)})
        for y, ks in into.items():
            Y = self.strokes[y]
            covered[y][:] = True
            feats.append({"cls": "double_solid_yellow", "strokes": [stroke_ref(Y)] + [stroke_ref(self.strokes[k]) for k in ks],
                          "pts": Y["pts"], "spacing_m": None, "overlap_m": None})
        for i, s in enumerate(self.strokes):
            for j0, j1 in _runs(~covered[i]):
                if j1 <= j0:
                    continue
                feats.append({"cls": s["cls"], "strokes": [stroke_ref(s)], "pts": s["pts"][j0:j1 + 1],
                              "spacing_m": None, "overlap_m": None})
        for n, f in enumerate(feats):
            f["id"] = n
        return feats

    def lines_at(self, pos: Sequence[float], direction: Sequence[float], *, radius_m: float = RADIUS_M,
                 z_max_m: float | None = Z_MAX_M) -> list[dict[str, Any]]:
        """Features within ``radius_m`` of ``pos`` (and ``z_max_m`` of its height), vehicle frame."""
        fw = np.asarray([float(direction[0]), float(direction[1])])
        nrm = float(np.hypot(*fw))
        if nrm < 1e-6:
            return []
        fw /= nrm
        rt = np.asarray([fw[1], -fw[0]])
        p0 = np.asarray([float(pos[0]), float(pos[1])])
        z0 = float(pos[2]) if len(pos) >= 3 and pos[2] is not None else None
        reach = int(math.ceil(radius_m / _CELL))
        cx, cy = int(p0[0] // _CELL), int(p0[1] // _CELL)
        cand = sorted({fi for a in range(-reach, reach + 1) for b in range(-reach, reach + 1)
                       for fi in self.grid.get((cx + a, cy + b), ())})
        out = []
        for fi in cand:
            f = self.features[fi]
            q = f["pts"]
            keep = np.hypot(*(q[:, :2] - p0).T) <= radius_m
            if z_max_m is not None and z0 is not None:
                keep &= np.abs(q[:, 2] - z0) <= float(z_max_m)
            for j0, j1 in _runs(keep):
                if j1 <= j0:
                    continue
                d = q[j0:j1 + 1, :2] - p0
                z = q[j0:j1 + 1, 2] - (z0 if z0 is not None else 0.0)
                pts = [[round(float(x), 3), round(float(y), 3), round(float(h), 3)]
                       for x, y, h in zip(d @ rt, d @ fw, z)]
                out.append({"id": int(f["id"]), "cls": f["cls"], "strokes": [dict(s) for s in f["strokes"]],
                            "pts": pts, "spacing_m": f["spacing_m"], "overlap_m": f["overlap_m"]})
        return out


def ego_pose(row: Mapping[str, Any]) -> tuple[list[float], list[float]] | None:
    """Pose from a recorder state row: ``ego.pos`` / ``ego.dir`` (recorder) or top-level ``pos`` / ``dir``."""
    for src in (row.get("ego"), row):
        if isinstance(src, Mapping):
            pos, d = src.get("pos"), src.get("dir") or src.get("direction")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2 and isinstance(d, (list, tuple)) and len(d) >= 2:
                return list(pos), list(d)
    return None


def label_row(lmap: LaneLineMap, row: Mapping[str, Any]) -> dict[str, Any]:
    pose = ego_pose(row)
    lines = lmap.lines_at(*pose) if pose is not None else []
    return {"v": LANE_LINES_VERSION, "i": row.get("i"), "t": row.get("t"), "map": row.get("map"), "lines": lines}


def validate_lane_lines_row(row: Any, supported_versions: Sequence[int] = (LANE_LINES_VERSION,)) -> dict[str, Any]:
    """Reject (``LaneLinesError``) a row whose version or any class the reader does not support. Never remaps."""
    if not isinstance(row, Mapping):
        raise LaneLinesError("lane_lines row is not an object")
    v = row.get("v")
    if isinstance(v, bool) or not isinstance(v, int) or v not in supported_versions or v not in LANE_LINE_CLASSES_BY_VERSION:
        raise LaneLinesError(f"unsupported lane_lines version {v!r}; reader supports {tuple(supported_versions)}")
    extra = [k for k in row if k not in ROW_KEYS]
    missing = [k for k in ROW_KEYS if k not in row]
    if extra or missing:
        raise LaneLinesError(f"lane_lines row keys: missing {missing}, unknown {extra}")
    classes = LANE_LINE_CLASSES_BY_VERSION[v]
    if not isinstance(row["lines"], list):
        raise LaneLinesError("lines is not a list")
    for n, ln in enumerate(row["lines"]):
        if not isinstance(ln, Mapping) or sorted(ln) != sorted(LINE_KEYS):
            raise LaneLinesError(f"lines[{n}]: keys must be {LINE_KEYS}")
        if ln["cls"] not in classes:
            raise LaneLinesError(f"lines[{n}]: class {ln['cls']!r} not in lane_lines v{v} classes {classes}")
        st = ln["strokes"]
        if not isinstance(st, list) or not st or any(not isinstance(s, Mapping) or sorted(s) != sorted(STROKE_KEYS) for s in st):
            raise LaneLinesError(f"lines[{n}]: strokes must be a non-empty list of {STROKE_KEYS}")
        if ln["cls"] == "double_solid_yellow":
            mats = [s["material"] for s in st]
            band = mats[0] == "line_yellowblack" and all(m in PAIRABLE for m in mats[1:])
            pair = len(mats) == 2 and all(m in PAIRABLE for m in mats)
            if not (band or pair):
                raise LaneLinesError(f"lines[{n}]: double_solid_yellow needs a line_yellowblack (+ the solid yellow stripes "
                                     f"laid in it) or exactly two solid yellow strokes, got {mats}")
        elif len(st) != 1:
            raise LaneLinesError(f"lines[{n}]: {ln['cls']} has {len(st)} strokes")
        pts = ln["pts"]
        if not isinstance(pts, list) or len(pts) < 2 or any(
                not isinstance(p, list) or len(p) != 3 or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in p)
                for p in pts):
            raise LaneLinesError(f"lines[{n}]: pts must be >= 2 finite [x, y, z]")
    return dict(row)


def read_lane_lines(path: Path | str, supported_versions: Sequence[int] = (LANE_LINES_VERSION,)) -> list[dict[str, Any]]:
    """Every row of a ``lane_lines.jsonl``, validated; the first unsupported row raises."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(validate_lane_lines_row(json.loads(line), supported_versions))
    return out


# Render role per class (Michael's colour rule for label proofs): every yellow class is a centre line and is
# drawn WHITE (the double thicker); a solid white line is the near-edge line, drawn YELLOW; dashed white lane
# dividers thin grey; road edges RED only from an edge helper (there is none: P3-04). No orange anywhere.
CLASS_ROLE = {
    "double_solid_yellow": ("centre", (255, 255, 255), 4),
    "solid_yellow": ("centre", (255, 255, 255), 2),
    "dashed_yellow": ("centre", (255, 255, 255), 1),
    "solid_white": ("near_edge", (0, 255, 255), 2),
    "dashed_white": ("lane_divider", (150, 150, 150), 1),
    "reflectors": ("lane_divider", (150, 150, 150), 1),
}
if set(CLASS_ROLE) != set(LANE_LINE_CLASSES):  # pragma: no cover - import-time contract
    raise RuntimeError("lane_lines.CLASS_ROLE must cover LANE_LINE_CLASSES exactly")


def render_role(cls: str) -> tuple[str, tuple[int, int, int], int]:
    """``(role, BGR colour, thickness)``; an unknown class raises (never drawn as some other class)."""
    if cls not in CLASS_ROLE:
        raise LaneLinesError(f"no render role for lane-line class {cls!r}")
    return CLASS_ROLE[cls]
