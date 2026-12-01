"""Lane targets from the painted line decals the camera actually sees.

The old label (gt_geom.follow_label) projects the car onto the drivable
road network's edges (``get_road_network`` with ``drivable_only=True``). On west_coast_usa 1294 of
those 1467 roads are ``road_invisible`` AI splines whose width is the nav
corridor, and whose lanesLeft/lanesRight default to 1/1. Splitting that
width into equal lanes gave 1.75-7.5 m lanes that do not sit on the paint.

Here the lane is bracketed by painted line decals (``line_white``,
``line_yellow``, ``line_dashed_*`` ...; only ``LANE_LINE_MATERIALS``), in
the vehicle frame: x right, y forward. By default the origin is the state
``pos``, which is the BeamNG ref node. The ref node is NOT the body centre:
on the etk800 it is ``f2r``, right of the body centreline by the offset
``python.debug.vehicle_origin`` reads from the jbeam.
``lane_at(origin_right_m=...)`` moves the lateral origin; the v103 labels (``scripts/relabel_v103.py``) put it on the
body centreline, where the main camera is mounted. The ego lane is the pair of
lines that contains the origin at y = 0; each lookahead follows those same two
lines, so curves are modelled and no lookahead picks a different lane. A
``LaneTracker`` keeps that choice from tick to tick (hysteresis). No paint on
one side means the slot is invalid (NaN, mask 0), never a synthetic 3.5 m
guess.

Paint on another deck (a bridge overhead, the road under an overpass, the
garage level or spiral lap above / below) and paint running more than
``HEADING_MAX_DEG`` off the car's heading (stop lines, crosswalk stripes) is
ignored. The deck gate is the road-surface rule of ``gt_geom`` (``ego_ground_z``,
``same_deck``), followed along the paint so a ramp keeps its own paint ahead;
see ``PaintedLanes._ego_deck``.
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from python.debug import gt_geom

LOOKAHEADS_M = (5.0, 10.0, 20.0, 30.0)
# The collector's car (etk800), bbox width as vehicle_half_width logs it.
EGO_WIDTH_M = 2.02
# A pair of lines is a lane when the car fits between them: narrower than
# the car's own width it is not a lane the car can be in (a gore wedge, a
# double line wider than DOUBLE_LINE_M, a taper's last metres). The old
# fixed 2.4 m had no source and dropped real narrow lanes (2.34 m at a lane
# end on west_coast_usa).
LANE_MIN_M = EGO_WIDTH_M
LANE_MAX_M = 5.0
DOUBLE_LINE_M = 0.6
SEARCH_M = 12.0
# Paint on another deck: a bridge overhead, the road under an overpass, a
# garage level or spiral lap 3.00 m away. Not a threshold of its own: the gate
# is gt_geom's road-surface rule (ego_ground_z, same_deck: strictly within
# gt_geom.DECK_DZ_M). The old raw-ego-z |dz| <= 3.0 kept the level 3.00 m up
# (it reads 3.0 - ride) and dropped a 20% ramp's own paint past 15 m.
# ``z_max_m=None`` turns the gate off (diagnostics); any other value must be
# this one.
Z_MAX_M = gt_geom.DECK_DZ_M
# Deck gate along the paint (``PaintedLanes._ego_deck``). Paint that touches
# paint already on the ego's surface, within one lane (LANE_MAX_M) in plan and
# on one deck there, is on that surface too: a ramp's next piece, the next
# lane line. At the 20% max measured grade (wcusa spiral 894606) 5 m of plan
# is 1.0 m of height, under DECK_DZ_M.
JOIN_M = LANE_MAX_M
# Paint within one CONFLICT_CELL_M cell neighbourhood (2.0-5.7 m in plan) of
# paint already kept, and not on one deck with it, is a deck stacked over or
# under it (the spiral lap above, the garage level above reached up the ramp).
# 2.0 m covers half of a 4 m lane, so a stacked line that would split the ego
# lane is always caught; 5.7 m at 20% is 1.1 m of height, under DECK_DZ_M.
CONFLICT_CELL_M = 2.0
# Paint that is on the ego's ground height but farther than SEARCH_M from the
# car and not reached along the paint is seeded only after everything reached.
_FAR_ARC_M = 1.0e6
# Per-call bound of the deck gate's nearest-first search (``PaintedLanes._ego_deck``) for the LIVE
# caller only: segments popped plus joins and stacked pairs scanned, ~10-20 ms of CPU on this box.
# Opt-in: ``PaintedLanes(decals, deck_work_max=_DECK_WORK_MAX)`` is passed by ``drive_log.PaintLaneGt``
# (run_vision's tick with --drive-log-gt), where a stall would delay the next command. Every other
# caller (label_stoplines, collect_scene_lanes, relabel_*, spawn_mix) builds ``PaintedLanes(decals)``
# and runs exact: no budget, nothing dropped. Past the budget the stacked paint not yet decided is
# dropped (never another deck's), and the call is flagged: ``PaintedLanes.last_deck_capped`` is True,
# so the result is incomplete and the caller must not write it as a complete label.
_DECK_WORK_MAX = 80000
# ROAD_CARRIERS (#297 Fix 3, Skeptic's clip000 152-bar case). A road with no lane paint under the car (clip000
# f54-f74 / f187-f213: a 13-15 deg descent painted only at the stop bars) gave the deck gate no seed, so the ego
# road's own bars 30-55 m ahead were dropped (60 of the 64 on-road drops). ``PaintedLanes(..., roads=...)`` adds
# the map's road network centrelines (BeamNG's evaluated edges, ``middle`` xyz every few metres; the same road
# dump gt_geom snaps to, ``tests/fixtures/roads/<map>.json.gz``) to the deck graph as carriers: seeded, joined and
# stacked exactly like paint (gt_geom's rule, no other threshold), so the gate follows the road's own z to the bar
# and a deck stacked over / under it is still dropped. Carriers are never output (``_frame`` keeps paint only).
# Without ``roads`` (default; every live caller) nothing changes. Not the DecalRoad ``road_invisible`` nodes:
# their chords span up to 74 m and miss a sag by 2.2 m (clip000 f60), which stacks the road's own paint. Paint
# with no carrier and no paint at the car's height is never guessed (GROUND_FALLBACK below).
# GROUND_FALLBACK: with no paint / carrier at the car's height, ``stop_lines_ahead(..., past=)`` seeds from
# gt_geom.ego_ground_at's past-slope ground (the car's own grade over its last 10 m) within PAST_SLOPE_RANGE_M
# (3.5 m, clip000's worst curvature) only; bars it cannot decide are ``last_unknown_bars`` (withheld, flagged),
# not dropped as another deck's.
# A lane line runs with the car. Stop lines and crosswalk bars run across it.
HEADING_MAX_DEG = 45.0
# Near-perpendicular paint is a stop line / crosswalk, not a lane.
STOP_LINE_MIN_DEG = 60.0
_CELL = 25.0


# DecalRoad materials that are lane lines, by name, from the west_coast_usa
# level (every ``line*`` / ``m_line*`` material it uses, with its median decal
# width). In: line_white, line_yellow, m_line_white, m_line_yellow (solid
# lines, 0.20 m); line_dashed_short, line_dashed_short_yellow,
# line_dashed_long (dashed lane lines, 0.20 m); line_yellowblack (0.6 m: a
# double yellow centre line on a black contrast band, its texture is two
# yellow stripes); line_reflectors (raised pavement markers laid as the lane
# line where there is no paint). Out: line_parking1 (a 5.4 m wide
# parking-bay decal; its centreline is not a line) and line_parking2 (0.5 m
# parking stall marks). The old prefix rule (``line*``) took the parking
# decals too.
LANE_LINE_MATERIALS = frozenset(
    {
        "line_white",
        "line_yellow",
        "line_dashed_short",
        "line_dashed_short_yellow",
        "line_dashed_long",
        "line_yellowblack",
        "line_reflectors",
        "m_line_white",
        "m_line_yellow",
    }
)


def is_paint(material: Any) -> bool:
    """True for a lane-line material (``LANE_LINE_MATERIALS``), case-insensitive."""
    return str(material or "").strip().lower() in LANE_LINE_MATERIALS


def road_centrelines(roads: Any) -> list[np.ndarray]:
    """``ROAD_CARRIERS``: ``gt_geom.road_centrelines`` (the shared ground-source parser) as (n, 3) arrays."""
    return [np.asarray(p, dtype=float) for p in gt_geom.road_centrelines(roads)]


def _plan_foot(px: Any, py: Any, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plan distance from ``(px, py)`` to each segment row ``(ax, ay, az, bx, by, bz)``, and its height there."""
    ax, ay, az, bx, by, bz = (s[..., i] for i in range(6))
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy)), az + t * (bz - az)


def _catmull_rom(nodes: list[list[float]], k: int = 4) -> np.ndarray:
    """DecalRoad nodes are spline controls; densify so curves stay curved."""
    p = np.asarray([n[:3] for n in nodes], dtype=np.float64)
    if len(p) < 3:
        return p
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1], q[i], q[i + 1], q[i + 2]
        for t in np.linspace(0.0, 1.0, k, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1])
    return np.asarray(out)


def decals_from_level_zip(zip_path: Path | str) -> list[dict[str, Any]]:
    """Every DecalRoad in a level zip: material and nodes. Read-only."""
    out: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".level.json"):
                continue
            for line in z.read(name).decode("utf-8", "replace").splitlines():
                if '"DecalRoad"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                out.append({"material": obj.get("material"), "nodes": obj.get("nodes"),
                            "persistentId": obj.get("persistentId")})
    return out


def load_painted_decals(map_name: str, roads_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """``<roads_dir>/<map>_lines.json.gz`` first, else ``$BNG_HOME/content/levels/<map>.zip``."""
    if roads_dir is not None:
        cached = Path(roads_dir) / f"{map_name}_lines.json.gz"
        if cached.is_file():
            with gzip.open(cached, "rt", encoding="utf-8") as fh:
                return json.load(fh)
    home = os.environ.get("BNG_HOME") or os.environ.get("BEAMNG_HOME")
    if home:
        zp = Path(home) / "content" / "levels" / f"{map_name}.zip"
        if zp.is_file():
            decals = [d for d in decals_from_level_zip(zp) if is_paint(d.get("material"))]
            if roads_dir is not None:
                Path(roads_dir).mkdir(parents=True, exist_ok=True)
                with gzip.open(Path(roads_dir) / f"{map_name}_lines.json.gz", "wt", encoding="utf-8") as fh:
                    json.dump(decals, fh)
            return decals
    return []



# Load-time deck-gate graphs (``PaintedLanes.__init__``), numpy only. Cells are
# packed into one int64 key: kx * _KEY + ky + _KEY // 2 (|k| < 2**20 cells).
_KEY = 1 << 21


def _cell_key(kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    return np.asarray(kx, dtype=np.int64) * _KEY + (np.asarray(ky, dtype=np.int64) + _KEY // 2)


def _expand(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ranges ``[lo[i], hi[i])`` flattened: ``(i for each position, position)``."""
    cnt = np.asarray(hi, dtype=np.int64) - np.asarray(lo, dtype=np.int64)
    i = np.repeat(np.arange(len(cnt)), cnt)
    start = np.cumsum(cnt) - cnt
    return i, np.arange(int(cnt.sum())) - np.repeat(start - np.asarray(lo, dtype=np.int64), cnt)


def _csr(n: int, rows: np.ndarray, cols: np.ndarray, *vals: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(indptr, cols, *vals)`` with rows sorted (stable)."""
    order = np.argsort(rows, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=ptr[1:])
    return (ptr, cols[order], *(v[order] for v in vals))


def _close_pairs(pa: np.ndarray, pb: np.ndarray, r: float, same: bool) -> tuple[np.ndarray, np.ndarray]:
    """Pairs ``(i, j)`` with ``|pa[i] - pb[j]| <= r`` in plan; ``same``: pa is pb and i < j."""
    out_i: list[np.ndarray] = []
    out_j: list[np.ndarray] = []
    if not len(pa) or not len(pb):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ka, kb = np.floor(pa / r).astype(np.int64), np.floor(pb / r).astype(np.int64)
    keyb = _cell_key(kb[:, 0], kb[:, 1])
    order = np.argsort(keyb, kind="stable")
    sk = keyb[order]
    step = 1 << 15
    for s0 in range(0, len(pa), step):
        kx, ky = ka[s0:s0 + step, 0], ka[s0:s0 + step, 1]
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                q = _cell_key(kx + du, ky + dv)
                i, pos = _expand(np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right"))
                i, j = i + s0, order[pos]
                if same:
                    keep = i < j
                    i, j = i[keep], j[keep]
                d = pa[i] - pb[j]
                keep = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] <= r * r
                out_i.append(i[keep])
                out_j.append(j[keep])
    return np.concatenate(out_i), np.concatenate(out_j)


def _join_pairs(segs: np.ndarray, mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every joined pair ``(i, j)``, i != j, once: an end of one within ``JOIN_M`` in plan of the
    other and ``same_deck`` at that closest point, among segments whose midpoints are within two
    ``_CELL`` grid cells (the deck gate's join rule)."""
    n = len(segs)
    none = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if n < 2:
        return none
    ln = np.hypot(segs[:, 3] - segs[:, 0], segs[:, 4] - segs[:, 1])
    ok = np.isfinite(mid).all(axis=1) & np.isfinite(ln)
    if not ok.any():
        return none
    # Candidates by midpoint distance: an end within JOIN_M of the other segment puts the
    # midpoints within JOIN_M + half of each length. Length classes keep that radius tight.
    edges = [0.0, 1.0, 4.0, 16.0, 64.0, max(64.0, float(ln[ok].max())) + 1.0]
    cls = np.clip(np.searchsorted(edges, ln, side="left"), 1, len(edges) - 1) - 1
    groups = [np.flatnonzero(ok & (cls == c)) for c in range(len(edges) - 1)]
    I_: list[np.ndarray] = []
    J_: list[np.ndarray] = []
    for a in range(len(groups)):
        for c in range(a, len(groups)):
            ga, gc = groups[a], groups[c]
            if not len(ga) or not len(gc):
                continue
            r = JOIN_M + 0.5 * (edges[a + 1] + edges[c + 1]) + 1e-6
            i, j = _close_pairs(mid[ga], mid[gc], r, same=a == c)
            I_.append(ga[i])
            J_.append(gc[j])
    I, J = np.concatenate(I_), np.concatenate(J_)
    cell = np.floor_divide(mid, _CELL)
    keep = (np.abs(cell[I] - cell[J]) <= 2).all(axis=1) & (I != J)
    I, J = I[keep], J[keep]
    out = np.zeros(len(I), dtype=bool)
    step = 1 << 18
    for s0 in range(0, len(I), step):
        si, sj = segs[I[s0:s0 + step]], segs[J[s0:s0 + step]]
        hit = np.zeros(len(si), dtype=bool)
        for k in (0, 3):  # each one's ends against the other
            d, zf = _plan_foot(si[:, k], si[:, k + 1], sj)
            hit |= (d <= JOIN_M) & gt_geom.same_deck(zf, si[:, k + 2])
            d, zf = _plan_foot(sj[:, k], sj[:, k + 1], si)
            hit |= (d <= JOIN_M) & gt_geom.same_deck(zf, sj[:, k + 2])
        out[s0:s0 + step] = hit
    return I[out], J[out]


def _stack_pairs(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every stacked pair ``(i, j)``, i < j: a point of one (points along it at most
    ``CONFLICT_CELL_M`` apart, ends included) in the 3x3 ``CONFLICT_CELL_M`` cells around a point
    of the other, not ``same_deck`` with it. Kept paint drops a segment stacked with it."""
    n = len(segs)
    none = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if n < 2:
        return none
    a, b = segs[:, :3], segs[:, 3:]
    ln = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    ln = np.where(np.isfinite(ln), ln, 0.0)
    npt = np.maximum(2, np.ceil(ln / CONFLICT_CELL_M).astype(np.int64) + 1)
    sid = np.repeat(np.arange(n), npt)
    k = np.arange(len(sid)) - np.repeat(np.cumsum(npt) - npt, npt)
    t = k * (1.0 / (npt[sid] - 1))  # == np.linspace(0, 1, npt)
    t[k == npt[sid] - 1] = 1.0
    p = a[sid] + t[:, None] * (b[sid] - a[sid])
    fin = np.isfinite(p[:, :2]).all(axis=1)
    sid, p = sid[fin], p[fin]
    z = p[:, 2]
    key = _cell_key(np.floor(p[:, 0] / CONFLICT_CELL_M), np.floor(p[:, 1] / CONFLICT_CELL_M))
    order = np.argsort(key, kind="stable")
    uk, first = np.unique(key[order], return_index=True)
    zs = z[order]
    cmin, cmax = np.minimum.reduceat(zs, first), np.maximum.reduceat(zs, first)  # NaN propagates
    lo, hi = cmin.copy(), cmax.copy()
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            q = uk + du * _KEY + dv
            at = np.minimum(np.searchsorted(uk, q), len(uk) - 1)
            hit = uk[at] == q
            lo[hit] = np.minimum(lo[hit], cmin[at[hit]])
            hi[hit] = np.maximum(hi[hit], cmax[at[hit]])
    cell = np.searchsorted(uk, key)
    D = gt_geom.DECK_DZ_M
    cand = np.flatnonzero(~((np.abs(z - lo[cell]) < D) & (np.abs(z - hi[cell]) < D)))
    if not len(cand):
        return none
    ck = key[cand]
    order = np.argsort(ck, kind="stable")
    sk = ck[order]
    I_: list[np.ndarray] = []
    J_: list[np.ndarray] = []
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            q = ck + du * _KEY + dv
            i, pos = _expand(np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right"))
            pi, qi = cand[i], cand[order[pos]]
            bad = (sid[pi] != sid[qi]) & ~(np.abs(z[pi] - z[qi]) < D)
            I_.append(sid[pi[bad]])
            J_.append(sid[qi[bad]])
    I, J = np.concatenate(I_), np.concatenate(J_)
    lo_, hi_ = np.minimum(I, J), np.maximum(I, J)
    pair = np.unique(lo_ * n + hi_)
    return pair // n, pair % n


class _Reach:
    """Window-exact connectivity of a join graph, small.

    The join graph inside a ``_frame`` window (5 x 5 ``_CELL`` cells) is the union, over the
    pairs of grid cells both in the window, of the joins between those two cells (a join never
    spans more than two cells apart). Each such per-cell-pair edge set is replaced by its
    connected components: paint is linked to a component, and two paint segments are connected in
    the window exactly when a chain of components of in-window cell pairs links them. A few links
    per segment instead of every join (up to ~200 per segment where many roads overlap).
    Built by ``_reaches``.
    """

    def __init__(self, n: int, node: np.ndarray, comp: np.ndarray, cells: np.ndarray) -> None:
        ncomp = len(cells)
        w = max(ncomp, 1)
        nc = np.unique(node * w + comp)
        self.n2c_ptr, self.n2c = _csr(n, nc // w, nc % w)
        self.c2n_ptr, self.c2n = _csr(ncomp, comp, node)
        self.cells = cells
        self.seen = np.zeros(ncomp, dtype=bool)

    def reach(self, idx: np.ndarray, loc: np.ndarray, center: tuple[int, int], src: np.ndarray) -> np.ndarray:
        """Mask over ``idx`` (window around grid cell ``center``; ``loc`` maps global -> window
        index): paint connected to ``src`` (window indices) by joins inside the window."""
        seen = np.zeros(len(idx), dtype=bool)
        front = np.unique(np.asarray(src, dtype=np.int64))
        seen[front] = True
        touched: list[np.ndarray] = []
        cx, cy = center
        try:
            while len(front):
                g = idx[front]
                _, pos = _expand(self.n2c_ptr[g], self.n2c_ptr[g + 1])
                c = self.n2c[pos]
                cl = self.cells[c]
                ok = ((np.abs(cl[:, 0] - cx) <= 2) & (np.abs(cl[:, 1] - cy) <= 2)
                      & (np.abs(cl[:, 2] - cx) <= 2) & (np.abs(cl[:, 3] - cy) <= 2) & ~self.seen[c])
                c = np.unique(c[ok])
                self.seen[c] = True
                touched.append(c)
                _, pos = _expand(self.c2n_ptr[c], self.c2n_ptr[c + 1])
                m = loc[self.c2n[pos]]
                m = m[m >= 0]
                m = np.unique(m[~seen[m]])
                seen[m] = True
                front = m
        finally:
            for c in touched:
                self.seen[c] = False
        return seen


def _reaches(n: int, cell: np.ndarray, I: np.ndarray, J: np.ndarray, subsets: list[np.ndarray]) -> list[_Reach]:
    """One ``_Reach`` per edge subset (bool masks over the joins ``(I, J)``)."""
    cell = np.asarray(cell, dtype=np.int64)
    ck = _cell_key(cell[:, 0], cell[:, 1])
    swap = ck[J] < ck[I]
    A, B = np.where(swap, J, I), np.where(swap, I, J)
    code = (cell[B, 0] - cell[A, 0] + 2) * 5 + (cell[B, 1] - cell[A, 1] + 2)  # the other cell, |dx|, |dy| <= 2
    _, gfirst, group = np.unique(ck[A] * 32 + code, return_index=True, return_inverse=True)
    del code, swap
    gcells = np.concatenate([cell[A[gfirst]], cell[B[gfirst]]], axis=1)  # per cell pair: ax, ay, bx, by
    del A, B
    group = group.ravel().astype(np.int64)
    # One copy of a segment per cell pair it has joins in; components over the copies.
    uc, inv = np.unique(np.concatenate([group * n + I, group * n + J]), return_inverse=True)
    del group
    inv = inv.ravel()
    ea, eb = inv[:len(I)], inv[len(I):]
    del inv
    node, gr = uc % n, uc // n
    del uc
    out = []
    for sub in subsets:
        a, b = ea[sub], eb[sub]
        lab = np.arange(len(node))
        while len(a):
            la, lb = lab[a], lab[b]
            if (la == lb).all():
                break
            m = np.minimum(la, lb)
            for x in (la, lb, a, b):
                np.minimum.at(lab, x, m)
            while True:
                nxt = lab[lab]
                if (nxt == lab).all():
                    break
                lab = nxt
        used = np.zeros(len(node), dtype=bool)
        used[a] = True
        used[b] = True
        root, comp = np.unique(lab[used], return_inverse=True)
        out.append(_Reach(n, node[used], comp.ravel(), gcells[gr[root]]))
    return out


class PaintedLanes:
    """Grid of painted segments for one map."""

    def __init__(
        self, decals: Iterable[dict[str, Any]], *, deck_work_max: int | None = None, roads: Any = None,
    ) -> None:
        """``deck_work_max``: None (default) runs the deck gate exact; an int bounds each call's
        search (live caller only, see ``_DECK_WORK_MAX``) and flags a capped call
        (``last_deck_capped``). ``roads``: the map's road network (``ROAD_CARRIERS``), deck gate
        only; None (default) is paint alone."""
        if deck_work_max is not None and (isinstance(deck_work_max, bool) or int(deck_work_max) != deck_work_max
                                          or deck_work_max < 0):
            raise ValueError(f"deck_work_max is None (exact) or a work count >= 0, not {deck_work_max!r}")
        self.deck_work_max = None if deck_work_max is None else int(deck_work_max)
        segs = []
        for d in decals:
            nodes = d.get("nodes")
            if not is_paint(d.get("material")) or not nodes or len(nodes) < 2:
                continue
            p = _catmull_rom(nodes)
            segs.append(np.hstack([p[:-1], p[1:]]))
        n_paint = sum(len(x) for x in segs)
        for p in road_centrelines(roads):
            segs.append(np.hstack([p[:-1], p[1:]]))
        self.segs = np.vstack(segs) if segs else np.zeros((0, 6))
        # Per segment: lane paint (True) or a road-centreline carrier (False, ROAD_CARRIERS): never output.
        self._paint = np.arange(len(self.segs)) < n_paint
        grid: dict[tuple[int, int], list[int]] = defaultdict(list)
        mid = (self.segs[:, :2] + self.segs[:, 3:5]) * 0.5
        for j, (x, y) in enumerate(mid):
            grid[(int(x // _CELL), int(y // _CELL))].append(j)
        self.grid = {k: np.asarray(v) for k, v in grid.items()}
        self._mid = mid
        # Deck-gate graphs, built once here (load time, outside any tick), numpy only:
        # joins (``_join_pairs``) as CSR with the plan hop between midpoints, stacked pairs
        # (``_stack_pairs``), and window-exact connectivity (``_Reach``) of all joins and of the
        # joins between unstacked paint. A call is then bounded (``_ego_deck``).
        n = len(self.segs)
        I, J = _join_pairs(self.segs, mid)
        hop = np.hypot(*(mid[J] - mid[I]).T) if len(I) else np.zeros(0)
        self._jptr, self._jto, self._jhop = _csr(n, np.concatenate([I, J]), np.concatenate([J, I]).astype(np.int32),
                                                 np.concatenate([hop, hop]))
        del hop
        si, sj = _stack_pairs(self.segs)
        self._sptr, self._sto = _csr(n, np.concatenate([si, sj]), np.concatenate([sj, si]))
        self._stacked = np.diff(self._sptr) > 0
        cell = np.floor_divide(mid, _CELL) if n else np.zeros((0, 2))
        cell = np.where(np.isfinite(cell), cell, 0).astype(np.int64)
        self._reach_all, self._reach_flat = _reaches(
            n, cell, I, J, [np.ones(len(I), dtype=bool), ~self._stacked[I] & ~self._stacked[J]])
        self._loc = np.full(n, -1, dtype=np.int64)  # global -> window index, for _loc_idx
        self._loc_idx: np.ndarray | None = None
        # Last gate result: lane_at, stop_lines_ahead and masked_cross_paint at one pose reuse it
        # (pose[+past], mask, capped, seedless).
        self._last_deck: tuple[tuple[float, ...], np.ndarray, bool, bool] | None = None
        # The last gated call had no paint / road carrier at the car's height (GROUND_FALLBACK).
        self.last_deck_seedless = False
        self.last_unknown_bars: list[dict[str, Any]] = []
        self._dir = (0.0, 1.0)
        # Work of the last gate call's search, as counted against deck_work_max (0: no search).
        self.last_deck_work = 0
        # The last lane_at / stop_lines_ahead / masked_cross_paint call hit deck_work_max: stacked
        # paint was left undecided and dropped, so its result is INCOMPLETE (fewer labels, never
        # another deck's). Always False when deck_work_max is None.
        self.last_deck_capped = False

    def _window_loc(self, idx: np.ndarray) -> np.ndarray:
        """``self._loc`` set to the window ``idx`` (global segment -> window index, else -1)."""
        cur = self._loc_idx
        if cur is not idx and not (cur is not None and len(cur) == len(idx) and np.array_equal(cur, idx)):
            if cur is not None:
                self._loc[cur] = -1
            self._loc[idx] = np.arange(len(idx))
            self._loc_idx = idx
        return self._loc

    @staticmethod
    def _foot_xy(px: float, py: float, s: np.ndarray) -> list[tuple[float, float]]:
        """Plan foot of (px, py) on each segment row of ``s``."""
        ax, ay, bx, by = s[:, 0], s[:, 1], s[:, 3], s[:, 4]
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
        return list(zip((ax + t * dx).tolist(), (ay + t * dy).tolist()))

    def _ego_deck(self, idx: np.ndarray, pos: Any, past: Any = None) -> np.ndarray:
        """Mask over ``self.segs[idx]``: paint on the ego's own road surface.

        Same rule as the road snap (``gt_geom``): the car's ground is
        ``ego_ground_z(z)``, and paint is on it when ``same_deck``. Raw dz to
        the car cannot tell a 20% ramp's paint 15 m ahead (3 m up, the ego's
        own road) from the garage level 3.00 m up, so the comparison is made
        where the paint is, against the ego road there, by following the road:

        - seeds: paint whose plan-nearest point to the car, within SEARCH_M,
          is ``same_deck`` with the car's ground;
        - grow: paint joined to kept paint (``_join_pairs``: within JOIN_M,
          same deck at the join) is on the same surface, so a ramp, a crest
          or a sag carries its own profile with it;
        - stacked: growth runs nearest-first along the road (Dijkstra on plan
          arc from the car), and paint within a CONFLICT_CELL_M neighbourhood
          of kept paint but not ``same_deck`` with it (``_stack_pairs``) is
          dropped and not grown from: the ego's own lap / level is reached
          first, the lap or level stacked over it only by going around or up
          the ramp;
        - paint on the car's ground height that nothing reached (farther than
          SEARCH_M, no paint between) is seeded last, under the same check.

        Cost is bounded per call. All geometry is precomputed at load. Paint
        the seeds reach (``_Reach``) with nothing stacked with it in the window
        is kept without a search: nothing can drop it. Otherwise the
        nearest-first search runs only until every stacked paint it can reach
        is decided, then the rest is kept by connectivity among unstacked
        paint. With ``deck_work_max`` set (live caller only), past it
        (segments popped + joins and stacked pairs scanned) the stacked paint
        not yet decided is dropped (fewer labels, never another deck's) and
        ``last_deck_capped`` is set: the result is incomplete. Without it
        (offline labellers, the default) the search runs to the end: exact.
        """
        pose = (float(pos[0]), float(pos[1]), float(pos[2]))
        if past is not None:  # the past-slope ground (no seed at the car) depends on the history too
            pose = pose + tuple(float(v) for q in past for v in q[:3])
        last = self._last_deck
        if last is not None and last[0] == pose:  # the window is a function of x, y
            self.last_deck_capped = last[2]
            self.last_deck_seedless = last[3]
            return last[1].copy()
        self.last_deck_work = 0
        self.last_deck_capped = False
        self.last_deck_seedless = False
        n = len(idx)
        kept = np.zeros(n, dtype=bool)
        if not n:
            return kept
        center = (int(float(pos[0]) // _CELL), int(float(pos[1]) // _CELL))
        loc = self._window_loc(idx)
        s = self.segs[idx]
        ground = gt_geom.ego_ground_z(float(pos[2]))
        dist, zf = _plan_foot(float(pos[0]), float(pos[1]), s)
        seed = np.flatnonzero(gt_geom.same_deck(zf, ground))
        if not len(seed):
            # No paint / road carrier at the car's height (GROUND_FALLBACK): the car's own past grade,
            # gt_geom.ego_ground_at, within PAST_SLOPE_RANGE_M ahead only. Nothing else is seeded.
            self.last_deck_seedless = True
            if past is not None:
                fxy = self._foot_xy(float(pos[0]), float(pos[1]), s)
                gz, src = gt_geom.ego_ground_at(fxy, pos, self._dir, past=past)
                ok = np.asarray([k == "past_slope" for k in src], dtype=bool)
                gz = np.asarray(gz, dtype=float)
                seed = np.flatnonzero(ok & (np.abs(zf - np.where(ok, gz, 0.0)) < gt_geom.DECK_DZ_M))
        if not len(seed):
            self._last_deck = (pose, kept.copy(), False, self.last_deck_seedless)
            return kept
        reached = self._reach_all.reach(idx, loc, center, seed)
        stacked = self._stacked[idx]
        # Stacked with other paint in this window (a pair with both ends here).
        cand = np.flatnonzero(reached & stacked)
        _, at = _expand(self._sptr[idx[cand]], self._sptr[idx[cand] + 1])
        if not len(at) or not (loc[self._sto[at]] >= 0).any():
            self._last_deck = (pose, reached.copy(), False, self.last_deck_seedless)
            return reached
        best = np.full(n, np.inf)
        # Nearest first in 3D (plan distance and height above / below the car's ground), not plan distance alone:
        # two decks both within DECK_DZ_M of the car's ground are told apart by which one the car is on.
        d3 = np.hypot(dist[seed], zf[seed] - ground)
        best[seed] = d3 + np.where(dist[seed] <= SEARCH_M, 0.0, _FAR_ARC_M)
        heap = [(float(best[k]), int(k)) for k in seed]
        heapq.heapify(heap)
        done = np.zeros(n, dtype=bool)
        pending = len(cand)  # stacked paint reached, not decided yet
        jptr, jto, jhop, sptr, sto = self._jptr, self._jto, self._jhop, self._sptr, self._sto
        work = 0
        budget = self.deck_work_max
        while heap and pending and (budget is None or work < budget):
            arc, k = heapq.heappop(heap)
            if done[k] or arc > best[k]:
                continue
            done[k] = True
            g = int(idx[k])
            if stacked[k]:
                pending -= 1
                other = loc[sto[sptr[g]:sptr[g + 1]]]
                work += 1 + len(other)
                if kept[other[other >= 0]].any():
                    continue  # stacked over / under paint already kept
            kept[k] = True
            work += 1 + int(jptr[g + 1] - jptr[g])
            m = loc[jto[jptr[g]:jptr[g + 1]]]
            on = m >= 0
            m, arcs = m[on], arc + jhop[jptr[g]:jptr[g + 1]][on]
            better = (arcs < best[m]) & ~done[m]
            for mm, cc in zip(m[better].tolist(), arcs[better].tolist()):
                best[mm] = cc
                heapq.heappush(heap, (cc, mm))
        self.last_deck_work = work
        # Stopped by the budget with stacked paint still undecided: that paint is dropped below.
        capped = budget is not None and bool(heap) and pending > 0 and work >= budget
        self.last_deck_capped = capped
        if heap:
            # Search stopped: every reached stacked paint is decided (or the pop budget ran out:
            # the undecided stacked paint is dropped). Unstacked paint is kept when joined to
            # kept paint through unstacked paint in the window.
            ks = np.flatnonzero(kept & stacked)
            _, at = _expand(jptr[idx[ks]], jptr[idx[ks] + 1])
            nb = loc[jto[at]]
            nb = nb[nb >= 0]
            src = np.concatenate([np.flatnonzero(kept & ~stacked), seed[~stacked[seed]], nb[~stacked[nb]]])
            kept = (kept & stacked) | (self._reach_flat.reach(idx, loc, center, src) & ~stacked)
        self._last_deck = (pose, kept.copy(), capped, self.last_deck_seedless)
        return kept

    def __bool__(self) -> bool:
        return bool(self._paint.any())

    def _frame(
        self,
        pos: Any,
        direction: Any,
        z_max_m: float | None,
        heading_max_deg: float | None,
        heading_min_deg: float | None = None,
        past: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Nearby paint segments in the vehicle frame: ``(p0, f, r, ax, ay, bx, by)``."""
        self.last_deck_capped = False
        self.last_deck_seedless = False
        f = np.asarray([float(direction[0]), float(direction[1])])
        norm = float(np.hypot(*f))
        if norm < 1e-6:
            return None
        f /= norm
        r = np.asarray([f[1], -f[0]])
        cx, cy = int(float(pos[0]) // _CELL), int(float(pos[1]) // _CELL)
        idx = [self.grid[(cx + a, cy + b)] for a in range(-2, 3) for b in range(-2, 3) if (cx + a, cy + b) in self.grid]
        if not idx:
            return None
        ids = np.concatenate(idx)
        s = self.segs[ids]
        keep = self._paint[ids].copy()  # road carriers decide the deck; only paint is output
        if z_max_m is not None and len(pos) >= 3 and pos[2] is not None:
            if float(z_max_m) != gt_geom.DECK_DZ_M:
                raise ValueError(f"z_max_m is the gt_geom deck gate ({gt_geom.DECK_DZ_M}) or None, not {z_max_m}")
            self._dir = (float(direction[0]), float(direction[1]))
            keep &= self._ego_deck(ids, pos, past)
        if heading_max_deg is not None or heading_min_deg is not None:
            d = s[:, 3:5] - s[:, :2]
            dl = np.hypot(d[:, 0], d[:, 1])
            cosang = np.abs(d @ f) / np.maximum(dl, 1e-9)
            keep &= dl > 1e-6
            if heading_max_deg is not None:
                keep &= cosang >= math.cos(math.radians(float(heading_max_deg)))
            if heading_min_deg is not None:
                keep &= cosang <= math.cos(math.radians(float(heading_min_deg)))
        s = s[keep]
        if not len(s):
            return None
        p0 = np.asarray([float(pos[0]), float(pos[1])])
        a, b = s[:, :2] - p0, s[:, 3:5] - p0
        ax, ay, bx, by = a @ r, a @ f, b @ r, b @ f
        return p0, f, r, ax, ay, bx, by

    @staticmethod
    def _lines_at(
        y: float, ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray, near: float, reach: float,
    ) -> list[tuple[float, float]]:
        """Painted lines crossing ``y`` within ``reach`` of ``near``: ``(x, dx/dy)``, doubles merged."""
        m = ((ay - y) * (by - y) <= 0.0) & (np.abs(by - ay) > 1e-6)
        slope = (bx[m] - ax[m]) / (by[m] - ay[m])
        hits = ax[m] + (y - ay[m]) * slope
        sel = np.abs(hits - near) < reach
        order = np.argsort(hits[sel])
        xs, ss = hits[sel][order], slope[sel][order]
        merged: list[list[float]] = []  # x, slope, count
        for v, sl in zip(xs, ss):
            if merged and v - merged[-1][0] / merged[-1][2] <= DOUBLE_LINE_M:
                merged[-1][0] += float(v)
                merged[-1][1] += float(sl)
                merged[-1][2] += 1.0
            else:
                merged.append([float(v), float(sl), 1.0])
        return [(x / n, sl / n) for x, sl, n in merged]

    def lane_at(
        self,
        pos: Any,
        direction: Any,
        ys: tuple[float, ...] = LOOKAHEADS_M,
        *,
        z_max_m: float | None = Z_MAX_M,
        heading_max_deg: float | None = HEADING_MAX_DEG,
        tracker: LaneTracker | None = None,
        origin_right_m: float = 0.0,
    ) -> list[tuple[float, float] | None]:
        """``(left_x, right_x)`` of the painted ego lane at each ``y``, vehicle frame.

        ``pos`` is the state ``pos`` (the ref node). ``origin_right_m`` puts the
        frame's lateral origin that far right of it (negative = left), so every
        x comes back relative to that point, and the ego lane is the one that
        contains it. 0.0 is the ref-node frame (v102 and earlier). The body
        centreline is ``vehicle_origin.centreline_origin_right_m(model)``
        (negative: left of the ref node). y stays measured from the ref node.

        The ego lane is the pair of adjacent painted lines that contains the
        frame origin at y = 0, ``LANE_MIN_M``-``LANE_MAX_M``
        wide. Each lookahead then follows those same two lines: each line is
        walked forward in ``FOLLOW_STEP_M`` steps, at each step the paint
        nearest where its last crossing and slope put it (within
        ``FOLLOW_M``), across gaps of up to ``CARRY_M``. No lookahead re-picks
        a different pair. A lookahead where either line has no paint, or the
        two are out of the width range, is None.

        ``tracker`` (a ``LaneTracker``, one per drive; reset it on a respawn or
        a new segment) keeps the previous tick's pair: it stays the ego lane
        until the frame origin is more than ``SWITCH_MARGIN_M`` past one of its
        lines, or the pair is gone (see ``LaneTracker``). Without a tracker
        each call is stateless.

        ``z_max_m`` / ``heading_max_deg`` of None disable that filter
        (diagnostics only). ``pos`` without a z skips the z filter.
        """
        if origin_right_m and pos is not None and direction is not None:
            fx, fy = float(direction[0]), float(direction[1])
            fn = math.hypot(fx, fy)
            if fn > 1e-6:
                o = float(origin_right_m) / fn  # right = (fy, -fx) / |f|
                pos = [float(pos[0]) + o * fy, float(pos[1]) - o * fx, *[float(v) for v in list(pos)[2:3]]]
        frame = self._frame(pos, direction, z_max_m, heading_max_deg)
        if frame is None:
            if tracker is not None:
                tracker.reset()
            return [None] * len(ys)
        p0, f, r, ax, ay, bx, by = frame
        lines0 = self._lines_at(0.0, ax, ay, bx, by, 0.0, SEARCH_M)
        anchor = _containing_pair(lines0)
        if tracker is not None:
            anchor = tracker._choose(anchor, lines0, p0, f, r)
        if anchor is None:
            return [None] * len(ys)
        out: list[tuple[float, float] | None] = []
        walk = (_LineWalk(anchor[0]), _LineWalk(anchor[1]))
        y_at = 0.0
        for y in ys:
            y = float(y)
            # Step both lines forward to y; each step sees the paint once for both.
            while y_at < y - 1e-9:
                y_at = min(y, y_at + FOLLOW_STEP_M)
                lines = self._lines_at(y_at, ax, ay, bx, by, 0.0, math.inf)
                _step_pair(walk, y_at, lines)
            left, right = walk[0].here(y), walk[1].here(y)
            if left is None or right is None or not (LANE_MIN_M <= right - left <= LANE_MAX_M):
                out.append(None)
            else:
                out.append((left, right))
        return out

    def stop_lines_ahead(
        self,
        pos: Any,
        direction: Any,
        *,
        z_max_m: float | None = Z_MAX_M,
        past: Any = None,
    ) -> list[dict[str, Any]]:
        """Near-perpendicular paint in the ego corridor, labelled ``src=stop_line``.

        Parallel lane paint is unchanged: this uses a complementary heading
        window and never writes ``lane_gt``.

        ``past``: the car's earlier ref-node positions (time order), for the past-slope ground when no paint /
        road carrier is at the car's height (GROUND_FALLBACK). ``last_unknown_bars``: after a gated call with no
        seed at the car, the corridor bars the gate could not decide (not on the past-slope ground within
        PAST_SLOPE_RANGE_M): withheld from the result, never decided as another deck's.
        """
        frame = self._frame(
            pos, direction, z_max_m, heading_max_deg=None, heading_min_deg=STOP_LINE_MIN_DEG, past=past,
        )
        bars = _bars_from_frame(frame, src="stop_line", valid=True)
        self.last_unknown_bars = []
        if z_max_m is not None and self.last_deck_seedless:
            capped = self.last_deck_capped
            raw = _bars_from_frame(
                self._frame(pos, direction, None, heading_max_deg=None, heading_min_deg=STOP_LINE_MIN_DEG),
                src="stop_line", valid=False,
            )
            self.last_deck_capped, self.last_deck_seedless = capped, True
            have = [b["y_m"] for b in bars]
            fallback = past is not None
            self.last_unknown_bars = [
                dict(b, deck="unknown") for b in raw
                if all(abs(b["y_m"] - y) > 0.5 for y in have)
                and not (fallback and 0.0 <= b["y_m"] <= gt_geom.PAST_SLOPE_RANGE_M)
            ]
        return bars

    def masked_cross_paint(
        self,
        pos: Any,
        direction: Any,
        *,
        z_max_m: float | None = Z_MAX_M,
    ) -> list[dict[str, Any]]:
        """Paint steeper than a lane line but shallower than a stop bar."""
        frame = self._frame(
            pos,
            direction,
            z_max_m,
            heading_max_deg=STOP_LINE_MIN_DEG - 1e-3,
            heading_min_deg=HEADING_MAX_DEG + 1e-3,
        )
        return _bars_from_frame(frame, src="mask", valid=False)


# SWITCH_MARGIN_M is a lateral lane-switch hysteresis margin, not a forward
# offset. It was fixed from the car before any replay census: half the ego
# half width, 0.5 * 1.01 m (2.02 m car) = 0.505 m. The pair the car was in
# stays the ego lane until the frame origin is more than this past one of its
# lines. The origin is the state pos ref node unless ``origin_right_m`` moves
# it; the ref node is not the body's lateral centre (etk800: f2r, right of
# it), so only a centreline origin makes this the body centre. At that
# point three quarters of the body (1.515 of 2.02 m) is over the line. Short of it the car straddles the line, and a car straddling a
# line has not changed lanes: it keeps the lane it came from.
SWITCH_MARGIN_M = 0.505
# A line of the previous pair matches a line seen this tick when it is this
# close to where the previous tick's crossing predicts it (one tick is a few
# metres of travel). Well under half the narrowest lane (LANE_MIN_M / 2):
# a neighbour line, a lane width away, can never match.
MATCH_M = 0.6
# Each line is walked forward in steps of FOLLOW_STEP_M. At each step it is
# the paint nearest the straight extension of its last crossing, within
# FOLLOW_M. Paint the heading filter keeps runs at most HEADING_MAX_DEG
# (45 deg) off the car, so it moves at most tan(45 deg) * 1 m = 1.0 m
# sideways in one step; and 1.0 m is under half the narrowest lane
# (LANE_MIN_M / 2 = 1.01 m), so the neighbour line is never taken. A step
# with no paint there (a gap between decal pieces) carries the line straight
# on; after more than CARRY_M without paint the line is lost.
FOLLOW_STEP_M = 1.0
FOLLOW_M = 1.0
# A line that starts inside the lane splits it only when it runs with the
# lane: no steeper against the lane's lines than a 10:1 taper (0.1 m/m, the
# shortest lane-shift taper at city speed). Steeper paint crossing the lane
# (junction guide lines, hatching) is not a lane line.
SPLIT_SLOPE_MAX = 0.1
# A line of the kept pair that is not seen at y = 0 (a gap between dashes, a
# decal piece ending) is carried from where it was last seen for at most this
# far behind the car: one 40 ft dash cycle (10 ft dash, 30 ft gap). Once both
# lines are unseen, or a line is carried farther, the pair is gone.
CARRY_M = 12.2


def _containing_pair(lines: list[tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The adjacent line pair with left <= 0 <= right, if it is a lane wide."""
    for left, right in zip(lines, lines[1:]):
        if left[0] <= 0.0 <= right[0]:
            if LANE_MIN_M <= right[0] - left[0] <= LANE_MAX_M:
                return left, right
            return None
    return None


class _LineWalk:
    """One painted line walked forward from y = 0 (``lane_at``)."""

    def __init__(self, start: tuple[float, float]) -> None:
        self.y, self.x, self.slope = 0.0, float(start[0]), float(start[1])
        self.seen_y = 0.0  # last y with paint on this line
        self.lost = False

    def guess(self, y: float) -> float:
        return self.x + self.slope * (float(y) - self.y)

    def candidates(self, y: float, lines: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if self.lost:
            return []
        g = self.guess(y)
        return [v for v in lines if abs(v[0] - g) <= FOLLOW_M]

    def take(self, y: float, line: tuple[float, float] | None) -> None:
        if self.lost:
            return
        if line is not None:
            self.x, self.slope = float(line[0]), float(line[1])
            self.seen_y = float(y)
        else:
            self.x = self.guess(y)
            if float(y) - self.seen_y > CARRY_M:
                self.lost = True
        self.y = float(y)

    def here(self, y: float) -> float | None:
        """x at ``y`` when the line has paint there (the walk is at ``y``)."""
        if self.lost or abs(self.seen_y - float(y)) > 1e-9:
            return None
        return self.x


def _step_pair(
    walk: tuple[_LineWalk, _LineWalk], y: float, lines: list[tuple[float, float]],
) -> None:
    """Advance both lines of the lane to ``y`` (updates ``walk`` in place).

    Each line takes the paint within FOLLOW_M of its straight extension.
    Where a line forks (a lane line and an exit or edge line leaving it,
    merged as one line until they are DOUBLE_LINE_M apart) both branches
    are candidates. A lane's two lines run parallel, so the lane's own line
    is the branch that runs parallel to the other side: the pair of
    candidates with the least slope difference is taken (nearest the
    extension on a tie, slopes compared to 0.01).
    """
    left, right = walk
    if not left.lost and not right.lost:
        # A lane that splits: a new line starts between the two (a lane
        # opening beside this one), runs with the lane (SPLIT_SLOPE_MAX), and
        # both parts are lanes. The ego lane is the part its own centre runs
        # into; the line on the other side moves to the new line.
        gl, gr = left.guess(y), right.guess(y)
        c = 0.5 * (gl + gr)
        along = 0.5 * (left.slope + right.slope)
        inner = [
            v for v in lines
            if gl + LANE_MIN_M <= v[0] <= gr - LANE_MIN_M and abs(v[1] - along) <= SPLIT_SLOPE_MAX
        ]
        if inner:
            split = min(inner, key=lambda v: abs(v[0] - c))
            if split[0] >= c:
                right.x, right.y, right.slope = split[0], y, split[1]
            else:
                left.x, left.y, left.slope = split[0], y, split[1]
    cl, cr = left.candidates(y, lines), right.candidates(y, lines)
    if cl and cr:
        gl, gr = left.guess(y), right.guess(y)
        lb, rb = min(
            ((a, b) for a in cl for b in cr if b[0] > a[0]),
            key=lambda p: (round(abs(p[1][1] - p[0][1]), 2), abs(p[0][0] - gl) + abs(p[1][0] - gr)),
            default=(None, None),
        )
        left.take(y, lb)
        right.take(y, rb)
        return
    # One side has no paint here: the other keeps nearest its extension.
    for side, cand in ((left, cl), (right, cr)):
        g = side.guess(y)
        side.take(y, min(cand, key=lambda v: abs(v[0] - g)) if cand else None)


class LaneTracker:
    """The previous tick's ego-lane pair for ``PaintedLanes.lane_at``. One per drive.

    Each line is kept as the world point where it crossed y = 0 when it was
    last seen, and its world direction. Next tick it is projected onto the
    car's new y = 0 and matched (``MATCH_M``) to a line seen there.

    The kept pair is replaced by the pair that contains the frame origin (or
    by none) only when that origin (``lane_at`` ``origin_right_m``) is more
    than ``SWITCH_MARGIN_M`` past one of its lines, or the pair is no longer a lane: both lines unseen, a line
    carried more than ``CARRY_M`` behind the car, paint seen between the two
    (they are not adjacent), or the two out of the lane width range.
    ``reset()`` forgets it (a respawn, a new segment, a new map).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.left: tuple[float, float, float, float] | None = None
        self.right: tuple[float, float, float, float] | None = None

    def _project(
        self, line: tuple[float, float, float, float], p0: np.ndarray, f: np.ndarray, r: np.ndarray,
    ) -> tuple[float, float, float] | None:
        """``(x, slope, behind_m)`` of a stored line on the car's y = 0 now."""
        qx, qy, dx, dy = line
        q = np.asarray([qx, qy]) - p0
        d = np.asarray([dx, dy])
        df = float(d @ f)
        if abs(df) < 1e-3:
            return None
        t = -float(q @ f) / df
        x = float((q + t * d) @ r)
        return x, float(d @ r) / df, -float(q @ f)

    def _choose(
        self,
        containing: tuple[tuple[float, float], tuple[float, float]] | None,
        lines0: list[tuple[float, float]],
        p0: np.ndarray,
        f: np.ndarray,
        r: np.ndarray,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        kept = None
        if self.left is not None and self.right is not None:
            sides = []
            seen = 0
            for line in (self.left, self.right):
                got = self._project(line, p0, f, r)
                if got is None:
                    sides = []
                    break
                x, slope, behind = got
                match = min(lines0, key=lambda v: abs(v[0] - x), default=None)
                if match is not None and abs(match[0] - x) <= MATCH_M:
                    sides.append((match, True))
                    seen += 1
                elif behind <= CARRY_M:
                    sides.append(((x, slope), False))
                else:
                    sides = []
                    break
            if len(sides) == 2 and seen >= 1:
                (left, left_seen), (right, right_seen) = sides
                # Still a lane: adjacent lines (no paint seen between them;
                # e.g. a lane line that tapers across under the car), a lane
                # wide.
                between = any(left[0] < x < right[0] and (x, sl) != left and (x, sl) != right for x, sl in lines0)
                if not between and LANE_MIN_M <= right[0] - left[0] <= LANE_MAX_M:
                    if left[0] <= SWITCH_MARGIN_M and right[0] >= -SWITCH_MARGIN_M:
                        kept = (left, left_seen), (right, right_seen)
        if kept is not None:
            (left, left_seen), (right, right_seen) = kept
            self._store(left, left_seen, right, right_seen, p0, f, r)
            return left, right
        if containing is None:
            self.left = self.right = None
            return None
        self._store(containing[0], True, containing[1], True, p0, f, r)
        return containing

    def _store(self, left, left_seen, right, right_seen, p0, f, r) -> None:
        def world(side: tuple[float, float]) -> tuple[float, float, float, float]:
            x, slope = side
            q = p0 + x * r
            d = f + slope * r
            d = d / float(np.hypot(*d))
            return float(q[0]), float(q[1]), float(d[0]), float(d[1])

        # A carried line keeps the point where it was last seen.
        self.left = world(left) if left_seen or self.left is None else self.left
        self.right = world(right) if right_seen or self.right is None else self.right



def paint_heading_role(angle_deg: float) -> str:
    """Classify paint by the unsigned angle between the stroke and the car heading.

    0 deg runs with the car (a lane line). 90 deg runs across it (a stop bar).
    The unused band between ``HEADING_MAX_DEG`` and ``STOP_LINE_MIN_DEG`` is
    ``mask``: too steep to be a lane, too shallow to call a stop line.
    """
    ang = abs(float(angle_deg)) % 180.0
    if ang > 90.0:
        ang = 180.0 - ang
    if ang <= HEADING_MAX_DEG:
        return "lane"
    if ang >= STOP_LINE_MIN_DEG:
        return "stop_line"
    return "mask"


def _bars_from_frame(
    frame: tuple | None,
    *,
    src: str,
    valid: bool,
    y_min: float = -1.0,
    y_max: float = 80.0,
) -> list[dict[str, Any]]:
    if frame is None:
        return []
    _p0, _f, _r, ax, ay, bx, by = frame
    out: list[dict[str, Any]] = []
    for x0, y0, x1, y1 in zip(ax.tolist(), ay.tolist(), bx.tolist(), by.tolist()):
        x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        # Keep only strokes that cross the ego centerline (x=0). Same-side
        # curved or corner lane paint is not a stop bar, even when the local
        # stroke is >= STOP_LINE_MIN_DEG off the current heading.
        if (x0 > 0.0) == (x1 > 0.0) and abs(x0) > 1e-6 and abs(x1) > 1e-6:
            continue
        elif abs(x1 - x0) < 1e-9:
            y = 0.5 * (y0 + y1)
        else:
            t = (0.0 - x0) / (x1 - x0)
            y = y0 + t * (y1 - y0)
        if y < y_min or y > y_max:
            continue
        out.append(
            {
                "src": src,
                "y_m": float(y),
                "x0": float(min(x0, x1)),
                "x1": float(max(x0, x1)),
                "valid": bool(valid),
            }
        )
    merged: list[dict[str, Any]] = []
    for row in sorted(out, key=lambda r: r["y_m"]):
        if merged and abs(row["y_m"] - merged[-1]["y_m"]) <= 0.5:
            prev = merged[-1]
            prev["x0"] = min(prev["x0"], row["x0"])
            prev["x1"] = max(prev["x1"], row["x1"])
            prev["y_m"] = 0.5 * (prev["y_m"] + row["y_m"])
            continue
        merged.append(dict(row))
    return merged


def heading_from_centers(c5: float | None, c10: float | None) -> float | None:
    """Same sign as ``gt_geom.ego_center_x``: positive when the car points left of the lane."""
    if c5 is None or c10 is None:
        return None
    return float(math.asin(max(-1.0, min(1.0, (float(c10) - float(c5)) / 5.0))))
