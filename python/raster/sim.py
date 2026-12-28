"""Small Argus-style raster sim (spec ``gvd-argus-raster-spec.md`` phase 1 item 2).

A kinematic-bicycle ego driven by Argus's 12 jerk actions (Sec. A.1, dt 0.3 s) on the
BeamNG west_coast_usa nav graph (``road_network`` of the road fixture, 3-D, deck z-gated),
among traffic replayed from recorded ``state.traffic`` rows, rewarded as Argus Sec. A.2
with the Eval column of Tab. 6. numpy only, CPU, no rendering dependency (the raster twin
renderer is a separate piece; ``RasterSim(render_fn=...)`` is the hook).

Nothing here imports ``python/raster/pair.py``: clip rows are read directly and respawns are
split here by a simple pose-jump / time-gap test.

Conventions
-----------
* The ego state ``(x, y)`` is the rear axle (the bicycle reference point, kappa = tan(delta)/L,
  L = 0.6 * length). The ego box centre is ``0.3 * length`` ahead of it. Road, goal, signal and
  collision tests use the box centre. Recorded poses (ego and traffic) are taken as box centres.
* Speed is kept in [0, vmax]: the ego does not reverse (Argus allows -2 m/s; dropped here).
* ``d`` is the signed lateral offset from a road centreline, positive to the left.
* Lanes: on a two-way road ``lanesRight`` lanes (counted from the right edge) run along the edge order,
  ``lanesLeft`` lanes against it; ``flipDirection`` swaps them. On a ``oneWay`` road every lane runs along
  the edge order (against it with ``flipDirection``), whatever lanesLeft/lanesRight say. Lane width = road width / lanes.
* The fixture has no speed limits: ``SimParams.default_speed_limit`` unless the scenario sets one.
* Signals (red light / stop sign) are a hook, off by default (``signals_active=False``): the
  per-tick ``signals.jsonl`` gives one point per controlled nav edge with no approach direction,
  and on the recorded clips a naive crossing test flags the AI driving through reds meant for
  cross traffic. Synthetic signals with a heading exercise the hook.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

# --------------------------------------------------------------------------- actions
LONG_JERKS = (-15.0, -4.0, 0.0, 4.0)
LAT_JERKS = (-4.0, 0.0, 4.0)
ACTIONS = np.array([(jl, jt) for jl in LONG_JERKS for jt in LAT_JERKS], dtype=np.float64)
ACTIONS.setflags(write=False)
N_ACTIONS = len(ACTIONS)

DEFAULT_LENGTH = 4.6
DEFAULT_WIDTH = 1.9

SIG_NONE, SIG_GREEN, SIG_YELLOW, SIG_RED, SIG_STOP = 0, 1, 2, 3, 4
_SIG_CODES = {"greenTrafficLight": SIG_GREEN, "yellowTrafficLight": SIG_YELLOW,
              "redTrafficLight": SIG_RED, "basicStop": SIG_STOP}

TERM_NAMES = ("goal", "event", "lane", "comfort", "motion")
EVENT_NAMES = ("collision", "offroad", "stop", "route_done")


@dataclass(frozen=True)
class SimParams:
    """Dynamics, reward coefficients (Argus Tab. 6, Eval column) and sim limits."""

    dt: float = 0.3
    vmax: float = 40.0
    c_throttle: float = 1.0
    c_steer: float = 1.0
    c_acc: float = 1.0
    length: float = DEFAULT_LENGTH
    width: float = DEFAULT_WIDTH
    delta_rate_max: float = 0.6
    delta_max: float = 0.55
    # rewards
    goal_radius: float = 2.0
    v_goal: float = 40.0
    a_coll: float = 3.0
    a_off: float = 3.0
    a_stop: float = 1.0
    a_align: float = 2.5e-2
    a_wrong: float = 1.0
    a_center: float = 3.8e-3
    bias: float = 0.0
    a_comf: float = 5e-2
    a_over: float = 5e-2
    a_rev: float = 5e-3
    a_prog: float = 2.5e-3
    a_time: float = 2.5e-5
    comfort_acc: float = 3.0
    comfort_jerk: float = 5.0
    overspeed_margin: float = 2.0
    default_speed_limit: float = 30.0
    # sim
    max_steps: int = 200
    max_agents: int = 32
    max_goals: int = 64
    max_signals: int = 512
    z_gate: float = 1.5  # road deck gate (stacked decks are ~3 m apart)
    goal_z_gate: float = 2.5
    coll_z_gate: float = 2.5
    signals_active: bool = False
    signal_lat_m: float = 5.0
    stop_speed: float = 0.5
    stop_memory_m: float = 15.0

    def __post_init__(self) -> None:
        if not (isinstance(self.dt, (int, float)) and math.isfinite(self.dt) and 0.0 < self.dt <= 1.0):
            raise ValueError(f"dt must be in (0, 1] s, got {self.dt!r}")
        for name in ("vmax", "length", "width", "delta_rate_max", "delta_max", "goal_radius", "z_gate"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be finite and > 0, got {v!r}")
        for name in ("max_steps", "max_agents", "max_goals", "max_signals"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")

    @property
    def wheelbase(self) -> float:
        return 0.6 * self.length

    @property
    def center_offset(self) -> float:
        return 0.3 * self.length


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# --------------------------------------------------------------------------- dynamics
def bicycle_step(x, y, psi, v, along, alat, delta, jlong, jlat, p: SimParams):
    """One Argus A.1 step, vectorised. Returns (x, y, psi, v, along, alat, delta)."""
    dt = p.dt
    L = p.wheelbase
    a1 = np.clip(along + p.c_throttle * jlong * dt, -5.0 * p.c_acc, 2.5 * p.c_acc)
    a1 = np.where(along * a1 < 0.0, 0.0, a1)
    l1 = np.clip(alat + p.c_steer * jlat * dt, -4.0, 4.0)
    l1 = np.where(alat * l1 < 0.0, 0.0, l1)
    v1 = np.clip(v + 0.5 * (along + a1) * dt, 0.0, p.vmax)
    stop = v1 <= 0.0
    v1 = np.where(stop, 0.0, v1)
    a1 = np.where(stop, 0.0, a1)
    l1 = np.where(stop, 0.0, l1)
    dstar = np.arctan(l1 * L / np.maximum(np.abs(v1), 1.0) ** 2)
    rate = p.delta_rate_max * dt
    d1 = np.clip(delta + np.clip(dstar - delta, -rate, rate), -p.delta_max, p.delta_max)
    kappa = np.tan(d1) / L
    ell = 0.5 * (v + v1) * dt
    dpsi = kappa * ell
    # sin(dpsi)/kappa and (1-cos dpsi)/kappa without a kappa==0 branch
    dxl = ell * np.sinc(dpsi / np.pi)
    dyl = ell * np.sin(0.5 * dpsi) * np.sinc(dpsi / (2.0 * np.pi))
    c, s = np.cos(psi), np.sin(psi)
    x1 = x + dxl * c - dyl * s
    y1 = y + dxl * s + dyl * c
    psi1 = np.arctan2(np.sin(psi + dpsi), np.cos(psi + dpsi))
    return x1, y1, psi1, v1, a1, l1, d1


# --------------------------------------------------------------------------- roads
def road_from_centerline(points: Iterable, half_width: float, lanes_left: int = 1, lanes_right: int = 1,
                         one_way: bool = False, flip: bool = False) -> dict:
    """A ``road_network``-style road dict from a 3-D centreline (for fixtures/tests)."""
    pts = np.asarray(list(points), dtype=np.float64)
    edges = []
    for k in range(len(pts)):
        a = pts[max(k - 1, 0)]
        b = pts[min(k + 1, len(pts) - 1)]
        t = b[:2] - a[:2]
        n = float(np.hypot(*t))
        nl = np.array([-t[1], t[0]]) / n if n > 1e-9 else np.array([0.0, 1.0])
        m = pts[k]
        left = [m[0] + nl[0] * half_width, m[1] + nl[1] * half_width, m[2]]
        right = [m[0] - nl[0] * half_width, m[1] - nl[1] * half_width, m[2]]
        edges.append({"left": left, "right": right, "middle": m.tolist()})
    return {"edges": edges, "lanesLeft": str(lanes_left), "lanesRight": str(lanes_right),
            "oneWay": "1" if one_way else "0", "flipDirection": "1" if flip else "0"}


class RoadIndex:
    """Nav-graph road surface: segments between consecutive edges + a uniform grid."""

    def __init__(self, roads: Iterable[dict], cell: float | None = None, width_margin: float = 0.0):
        """``width_margin`` widens the drivable test (not the lanes) on each side, in metres: the nav
        corridor is narrower than the physical road in places (see /workspace/shared-cache/argus-sim.md)."""
        self.width_margin = float(width_margin)
        A, B, ZA, ZB, WA, WB, CA, CB, RID, LL, LR, FL, OW = ([] for _ in range(13))
        n_roads = 0
        for ri, r in enumerate(roads):
            n_roads += 1
            edges = r.get("edges") or []
            mids, hws = [], []
            for e in edges:
                try:
                    m = np.asarray(e["middle"], dtype=np.float64)
                    lft = np.asarray(e["left"], dtype=np.float64)
                    rgt = np.asarray(e["right"], dtype=np.float64)
                except (KeyError, TypeError, ValueError):
                    continue
                if m.shape != (3,) or not (np.all(np.isfinite(m)) and np.all(np.isfinite(lft)) and np.all(np.isfinite(rgt))):
                    continue
                mids.append(m)
                hws.append(0.5 * float(np.hypot(*(lft[:2] - rgt[:2]))))
            segs = [(k, k + 1) for k in range(len(mids) - 1) if np.hypot(*(mids[k + 1][:2] - mids[k][:2])) > 1e-6]
            ll = int(float(r.get("lanesLeft", 1) or 0))
            lr = int(float(r.get("lanesRight", 1) or 0))
            if ll + lr <= 0:
                ll, lr = 0, 1
            fl = str(r.get("flipDirection", "0")).strip() in ("1", "true", "True")
            ow = str(r.get("oneWay", "0")).strip() in ("1", "true", "True")
            for j, (i0, i1) in enumerate(segs):
                A.append(mids[i0][:2]); B.append(mids[i1][:2])
                ZA.append(mids[i0][2]); ZB.append(mids[i1][2])
                WA.append(hws[i0]); WB.append(hws[i1])
                CA.append(j > 0)
                pv = segs[j - 1] if j > 0 else (i0, i1)
                CB.append(mids[pv[1]][:2] - mids[pv[0]][:2])  # previous segment direction (joint wedge)
                RID.append(ri); LL.append(ll); LR.append(lr); FL.append(fl); OW.append(ow)
        self.n_roads = n_roads
        f = lambda v, d=np.float64: np.asarray(v, dtype=d)  # noqa: E731
        self.a = f(A).reshape(-1, 2); self.b = f(B).reshape(-1, 2)
        self.za, self.zb, self.wa, self.wb = f(ZA), f(ZB), f(WA), f(WB)
        self.cap_a = f(CA, bool)
        pu = f(CB).reshape(-1, 2)
        self.u_prev = pu / np.maximum(np.hypot(pu[:, 0], pu[:, 1]), 1e-12)[:, None]
        self.road, self.lanes_left, self.lanes_right, self.flip = f(RID, np.int64), f(LL, np.int64), f(LR, np.int64), f(FL, bool)
        self.one_way = f(OW, bool)
        self.n_seg = len(self.a)
        ab = self.b - self.a
        self.len = np.hypot(ab[:, 0], ab[:, 1])
        self.u = ab / np.maximum(self.len, 1e-12)[:, None]
        self.heading = np.arctan2(ab[:, 1], ab[:, 0])
        wmax = np.maximum(self.wa, self.wb) + self.width_margin
        if cell is None:
            cell = max(10.0, 2.0 * float(np.percentile(wmax, 99))) if self.n_seg else 10.0
        self.cell = float(cell)
        self._build_grid(wmax)

    @classmethod
    def from_fixture(cls, path, materials_exclude: tuple = ("bank_erosion",), width_margin: float = 0.0) -> "RoadIndex":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        rn = data["road_network"]
        roads = rn.values() if isinstance(rn, dict) else rn
        return cls([r for r in roads if r.get("material") not in materials_exclude], width_margin=width_margin)

    def _build_grid(self, wmax) -> None:
        cs = self.cell
        keys, segs = [], []
        for s in range(self.n_seg):
            lo = np.minimum(self.a[s], self.b[s]) - wmax[s]
            hi = np.maximum(self.a[s], self.b[s]) + wmax[s]
            cx = np.arange(math.floor(lo[0] / cs), math.floor(hi[0] / cs) + 1)
            cy = np.arange(math.floor(lo[1] / cs), math.floor(hi[1] / cs) + 1)
            gx, gy = np.meshgrid(cx, cy, indexing="ij")
            keys.append(self._key(gx.ravel(), gy.ravel()))
            segs.append(np.full(gx.size, s, dtype=np.int64))
        if not keys:
            self.keys = np.zeros(0, np.int64)
            self.table = np.full((1, 1), -1, np.int64)
            return
        keys = np.concatenate(keys); segs = np.concatenate(segs)
        order = np.lexsort((segs, keys))
        keys, segs = keys[order], segs[order]
        uk, start, cnt = np.unique(keys, return_index=True, return_counts=True)
        K = int(cnt.max())
        table = np.full((len(uk) + 1, K), -1, dtype=np.int64)  # last row: empty cell
        col = np.arange(len(keys)) - np.repeat(start, cnt)
        table[np.repeat(np.arange(len(uk)), cnt), col] = segs
        self.keys, self.table = uk, table

    @staticmethod
    def _key(cx, cy):
        return (np.asarray(cx, np.int64) + (1 << 20)) * (1 << 21) + (np.asarray(cy, np.int64) + (1 << 20))

    def candidates(self, xy: np.ndarray) -> np.ndarray:
        k = self._key(np.floor(xy[:, 0] / self.cell), np.floor(xy[:, 1] / self.cell))
        idx = np.searchsorted(self.keys, k)
        idx_c = np.minimum(idx, max(len(self.keys) - 1, 0))
        found = (idx < len(self.keys)) & (self.keys[idx_c] == k) if len(self.keys) else np.zeros(len(k), bool)
        return self.table[np.where(found, idx_c, len(self.table) - 1)]

    def _lane_fwd(self, s, k, lr):
        """Lane ``k`` (0 = rightmost) of segment ``s`` runs along node order. Two-way road: the
        ``lanesRight`` lanes do, the ``lanesLeft`` lanes run against it, ``flipDirection`` swaps them.
        oneWay road: every lane runs along node order whatever lanesLeft/lanesRight say (BeamNG AI,
        recorded traffic: 99.7% of 3,923 samples on flip=0 one-way roads, lanesLeft-only included),
        and ``flipDirection`` reverses all of them."""
        return np.where(self.one_way[s], ~self.flip[s], (k < lr) ^ self.flip[s])

    def query(self, xy, z, z_gate: float | None = None, heading=None) -> dict:
        """On-road test + lane frame for points ``xy`` (N,2) at heights ``z`` (N,).

        ``z_gate``: deck gate in m for this query (None = the index default). The index is never
        mutated by a query. ``heading`` (N,): ego heading, used only to break lane ties (see below)."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        n = len(xy)
        cand = self.candidates(xy)  # (N,K)
        ok = cand >= 0
        c = np.where(ok, cand, 0)
        if self.n_seg == 0:
            zero = np.zeros(n)
            return {"on_road": np.zeros(n, bool), "d": zero, "z_road": z.copy(), "lane_off": zero.copy(),
                    "lane_head": zero.copy(), "theta_lane": zero.copy(), "seg": np.full(n, -1)}
        a = self.a[c]; u = self.u[c]; ln = self.len[c]
        rel = xy[:, None, :] - a
        along = rel[..., 0] * u[..., 0] + rel[..., 1] * u[..., 1]
        d = u[..., 0] * rel[..., 1] - u[..., 1] * rel[..., 0]
        t = along / ln
        tc = np.clip(t, 0.0, 1.0)
        hw = self.wa[c] + tc * (self.wb[c] - self.wa[c])
        zr = self.za[c] + tc * (self.zb[c] - self.za[c])
        dz = np.abs(z[:, None] - zr)
        wm = self.width_margin
        # SEG_RANGE_TOL_M: two collinear segments meeting at a node can both miss a point on the
        # node's cross-section by ~1e-16 (one t = 1 + 2e-16, the next t = -4e-17). Widen each
        # segment's along-range by <= 1e-9 m (in metres, so independent of segment length); a point
        # more than 1e-9 m past a free road end stays off-road.
        rect = (along >= -SEG_RANGE_TOL_M) & (along <= ln + SEG_RANGE_TOL_M) & (np.abs(d) <= hw + wm)
        da = np.hypot(rel[..., 0], rel[..., 1])
        # outer wedge of a bend: before this segment, past the previous one, within the joint width
        up = self.u_prev[c]
        past_prev = rel[..., 0] * up[..., 0] + rel[..., 1] * up[..., 1] > 0.0
        capa = (t < 0.0) & self.cap_a[c] & past_prev & (da <= self.wa[c] + wm)
        gate = self.z_gate_q if z_gate is None else float(z_gate)
        cover = ok & (rect | capa) & (dz <= gate)
        score = np.where(cover, dz + 1e-3 * np.abs(d) / np.maximum(hw, 1e-6), np.inf)
        j = np.argmin(score, axis=1)
        rows = np.arange(n)
        on = cover[rows, j]
        s = c[rows, j]
        dj, hwj = d[rows, j], hw[rows, j]
        ll, lr = self.lanes_left[s], self.lanes_right[s]
        nl = ll + lr
        lw = 2.0 * hwj / nl
        f = (dj + hwj) / np.maximum(lw, 1e-9)
        k = np.clip(np.floor(f), 0, nl - 1).astype(np.int64)
        fwd = self._lane_fwd(s, k, lr)
        lane_head = np.where(fwd, self.heading[s], self.heading[s] + np.pi)
        k_lane = k
        if heading is not None:
            # Lane tie: the ego's box centre sits on the boundary between two lanes of opposite
            # direction (e.g. exactly on the centre line of a two-way road; floor would put it in
            # the left, oncoming lane). Pick the lane whose direction agrees with the ego heading.
            # Boundaries between same-direction lanes are not ties. Clear of a boundary the
            # geometric lane is kept, so driving against a lane stays wrong-way.
            hd = np.asarray(heading, dtype=np.float64).reshape(-1)
            near = np.round(f)
            kb = near.astype(np.int64)
            tie = on & (kb >= 1) & (kb <= nl - 1) & (np.abs(f - near) * lw < LANE_TIE_TOL_M)
            low_fwd = self._lane_fwd(s, kb - 1, lr)
            high_fwd = self._lane_fwd(s, kb, lr)
            tie &= low_fwd != high_fwd
            ego_fwd = np.cos(_wrap(hd - self.heading[s])) >= 0.0
            pick_low = tie & (ego_fwd == low_fwd)
            pick_high = tie & ~pick_low
            fwd = np.where(pick_low, low_fwd, np.where(pick_high, high_fwd, fwd))
            k_lane = np.where(pick_low, kb - 1, np.where(pick_high, kb, k))
            lane_head = np.where(fwd, self.heading[s], self.heading[s] + np.pi)
        dc = -hwj + (k_lane + 0.5) * lw
        lane_off = np.where(fwd, dj - dc, dc - dj)
        return {"on_road": on, "d": np.where(on, dj, 0.0), "z_road": np.where(on, zr[rows, j], z),
                "lane_off": np.where(on, lane_off, 0.0), "lane_head": np.where(on, lane_head, 0.0),
                "theta_lane": np.where(on, _wrap(lane_head), 0.0), "seg": np.where(on, s, -1)}

    z_gate_q: float = 1.5


LANE_TIE_TOL_M = 1e-5  # distance to a lane boundary that still counts as "on" it (float noise only)
SEG_RANGE_TOL_M = 1e-9  # along-road slack of the segment range test (metres)


# --------------------------------------------------------------------------- traffic replay
def _finite(seq) -> bool:
    try:
        return all(math.isfinite(float(v)) for v in seq)
    except (TypeError, ValueError):
        return False


class TrafficLog:
    """Recorded traffic, per agent id, replayed by linear interpolation between its own samples.

    A row with ``traffic`` None was not sampled; a list (even empty) was. An agent is present
    at log time t only between two of its own samples at most ``max_gap_s`` apart, or exactly
    at a sample. Samples with non-finite pose are dropped; non-finite dims fall back to defaults.
    ``offset_s`` shifts the replay clock (sample at recorded t is placed at t + offset_s).
    """

    def __init__(self, tracks: dict, max_gap_s: float = 1.5):
        self.max_gap_s = float(max_gap_s)
        self.ids = sorted(tracks, key=str)
        self.tracks = {}
        for aid in self.ids:
            tr = sorted(tracks[aid], key=lambda r: r[0])
            ts, keep = [], []
            for r in tr:
                if ts and r[0] == ts[-1]:
                    continue
                ts.append(r[0]); keep.append(r)
            arr = np.array(keep, dtype=np.float64).reshape(-1, 7)
            self.tracks[aid] = arr  # columns t, x, y, z, heading, length, width

    @classmethod
    def from_rows(cls, rows: Iterable[dict], offset_s: float = 0.0, max_gap_s: float = 1.5) -> "TrafficLog":
        tracks: dict = {}
        for row in rows:
            tr = row.get("traffic")
            t = row.get("t")
            if tr is None or t is None or not _finite([t]):
                continue
            seen = set()
            for ag in tr:
                if not isinstance(ag, dict):
                    continue
                aid = ag.get("id", ag.get("name"))
                if aid is None or aid in seen:
                    continue
                pos = ag.get("pos")
                if not (isinstance(pos, (list, tuple)) and len(pos) >= 3 and _finite(pos[:3])):
                    continue
                h = ag.get("heading_rad")
                if h is None or not _finite([h]):
                    dr = ag.get("dir")
                    if not (isinstance(dr, (list, tuple)) and len(dr) >= 2 and _finite(dr[:2])) or (dr[0] == 0 and dr[1] == 0):
                        continue
                    h = math.atan2(dr[1], dr[0])
                ln = ag.get("length_m"); wd = ag.get("width_m")
                ln = float(ln) if ln is not None and _finite([ln]) and float(ln) > 0 else DEFAULT_LENGTH
                wd = float(wd) if wd is not None and _finite([wd]) and float(wd) > 0 else DEFAULT_WIDTH
                seen.add(aid)
                tracks.setdefault(aid, []).append((float(t) + offset_s, float(pos[0]), float(pos[1]), float(pos[2]), float(h), ln, wd))
        return cls(tracks, max_gap_s=max_gap_s)

    def _eval(self, aid, ts: np.ndarray):
        tr = self.tracks[aid]
        tt = tr[:, 0]
        S = len(tt)
        i = np.searchsorted(tt, ts, side="right") - 1
        ic = np.clip(i, 0, S - 1)
        inext = np.minimum(ic + 1, S - 1)
        exact = (i >= 0) & (tt[ic] == ts)
        bridge = (i >= 0) & (i + 1 < S) & ((tt[inext] - tt[ic]) <= self.max_gap_s)
        valid = exact | bridge
        span = np.where(inext > ic, tt[inext] - tt[ic], 1.0)
        w = np.where(bridge & ~exact, (ts - tt[ic]) / span, 0.0)
        p0, p1 = tr[ic, 1:4], tr[inext, 1:4]
        pos = p0 + w[:, None] * (p1 - p0)
        h = tr[ic, 4] + w * _wrap(tr[inext, 4] - tr[ic, 4])
        h = np.where(w == 0.0, tr[ic, 4], _wrap(h))
        return pos, h, valid, tr[0, 5], tr[0, 6]

    def at(self, t: float) -> dict:
        out = {}
        ts = np.array([float(t)])
        for aid in self.ids:
            pos, h, valid, ln, wd = self._eval(aid, ts)
            if valid[0]:
                out[aid] = (float(pos[0, 0]), float(pos[0, 1]), float(pos[0, 2]), float(h[0]), float(ln), float(wd))
        return out

    def grid(self, t0: float, dt: float, n_steps: int, max_agents: int, near=None) -> dict:
        ts = float(t0) + dt * np.arange(n_steps + 1)
        rows = []
        for aid in self.ids:
            pos, h, valid, ln, wd = self._eval(aid, ts)
            if valid.any():
                rows.append((aid, pos, h, valid, ln, wd))
        if len(rows) > max_agents:
            # over budget: keep the max_agents agents nearest to the ego spawn (``near``) at any
            # step of the episode (closest approach on the replay clock), ties by id order
            ego = np.zeros(2) if near is None else np.asarray(near, dtype=np.float64)[:2]
            dist = [float(np.hypot(*(r[1][r[3], :2] - ego).T).min()) for r in rows]
            order = sorted(range(len(rows)), key=lambda j: (dist[j], j))[:max_agents]
            rows = [rows[j] for j in sorted(order)]
        A = len(rows)
        out = {"ids": [r[0] for r in rows],
               "pos": np.zeros((n_steps + 1, A, 3)), "heading": np.zeros((n_steps + 1, A)),
               "valid": np.zeros((n_steps + 1, A), bool), "half": np.zeros((A, 2))}
        for j, (aid, pos, h, valid, ln, wd) in enumerate(rows):
            out["pos"][:, j] = pos; out["heading"][:, j] = h; out["valid"][:, j] = valid
            out["half"][j] = (0.5 * ln, 0.5 * wd)
        return out


# --------------------------------------------------------------------------- signals
@dataclass
class Signals:
    """Signal points (K,3), approach heading (K,) (NaN = any approach), states (T,K) at log times (T,)."""

    pos: np.ndarray
    heading: np.ndarray
    states: np.ndarray
    times: np.ndarray

    def states_at(self, ts: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(self.times, ts, side="right") - 1, 0, len(self.times) - 1)
        return self.states[i]

    @classmethod
    def from_rows(cls, rows: Iterable[dict]) -> "Signals":
        names, pos, states, times = [], [], [], []
        index: dict = {}
        raw = []
        for row in rows:
            t = row.get("t")
            if t is None or not _finite([t]):
                continue
            cur = {}
            for a, d in (row.get("signals") or {}).items():
                for b, lst in (d or {}).items():
                    for e in lst or []:
                        inst = e.get("instance") or f"{a}>{b}"
                        p = e.get("pos") or {}
                        xyz = (p.get("x"), p.get("y"), p.get("z"))
                        if inst not in index and _finite(xyz):
                            index[inst] = len(names); names.append(inst); pos.append(tuple(float(v) for v in xyz))
                        if inst in index:
                            cur[index[inst]] = _SIG_CODES.get(e.get("state"), SIG_NONE)
            raw.append((float(t), cur))
        K = len(names)
        st = np.zeros((max(len(raw), 1), K), np.int8)
        for r, (_, cur) in enumerate(raw):
            for k, code in cur.items():
                st[r, k] = code
        return cls(pos=np.array(pos, float).reshape(-1, 3), heading=np.full(K, np.nan),
                   states=st, times=np.array([t for t, _ in raw] or [0.0]))


# --------------------------------------------------------------------------- scenarios / clips
@dataclass
class Scenario:
    """Spawn (rear axle x, y, z, psi, v), route goals (G,3), optional traffic/signals."""

    ego: tuple
    goals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    traffic: TrafficLog | None = None
    signals: Signals | None = None
    speed_limit: float | None = None
    t0: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def traffic_grid(self, p: SimParams) -> dict:
        co = p.center_offset
        near = (float(self.ego[0]) + co * math.cos(float(self.ego[3])), float(self.ego[1]) + co * math.sin(float(self.ego[3])))
        key = ("tr", p.dt, p.max_steps, p.max_agents, near)
        if key not in self._cache:
            if self.traffic is None:
                self._cache[key] = TrafficLog({}).grid(self.t0, p.dt, p.max_steps, p.max_agents)
            else:
                self._cache[key] = self.traffic.grid(self.t0, p.dt, p.max_steps, p.max_agents, near=near)
        return self._cache[key]

    def signal_grid(self, p: SimParams):
        key = ("sig", p.dt, p.max_steps)
        if key not in self._cache:
            sg = self.signals
            if sg is None or len(sg.pos) == 0:
                self._cache[key] = None
            else:
                ts = self.t0 + p.dt * np.arange(p.max_steps + 1)
                self._cache[key] = (sg.pos[: p.max_signals], sg.heading[: p.max_signals], sg.states_at(ts)[:, : p.max_signals])
        return self._cache[key]


def split_segments(rows: list, max_jump_m: float = 30.0, max_gap_s: float = 5.0) -> list:
    """Split clip rows into episodes at respawns: a 2-D ego jump > max_jump_m or a time gap > max_gap_s."""
    segs, cur, prev = [], [], None
    for r in rows:
        if prev is not None:
            p0, p1 = prev["ego"]["pos"], r["ego"]["pos"]
            jump = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            gap = float(r["t"]) - float(prev["t"])
            if not (jump <= max_jump_m) or not (gap <= max_gap_s):
                segs.append(cur); cur = []
        cur.append(r)
        prev = r
    if cur:
        segs.append(cur)
    return segs


_CLIP_CACHE: dict = {}


def _read_jsonl(path: Path) -> list:
    out = []
    if not path.is_file():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def load_clip(clip_dir) -> dict:
    """Read state.jsonl / signals.jsonl of one clip; split at respawns; traffic per segment."""
    key = str(Path(clip_dir).resolve())
    if key in _CLIP_CACHE:
        return _CLIP_CACHE[key]
    d = Path(clip_dir)
    rows = [r for r in _read_jsonl(d / "state.jsonl") if isinstance(r.get("ego"), dict) and r.get("t") is not None]
    segments = split_segments(rows)
    seg_traffic = [TrafficLog.from_rows(s) for s in segments]
    sig_rows = _read_jsonl(d / "signals.jsonl")
    clip = {"dir": d, "rows": rows, "segments": segments, "seg_traffic": seg_traffic,
            "traffic": TrafficLog.from_rows(rows), "signals": Signals.from_rows(sig_rows) if sig_rows else None}
    _CLIP_CACHE[key] = clip
    return clip


def scenario_from_clip(clip, row: int, seed: int | None = None, params: SimParams | None = None,
                       max_goals: int = 20) -> Scenario:
    """Spawn at clip row ``i == row``; goals every U(20,60) m along the logged ego path (soft hint)."""
    p = params or SimParams()
    c = clip if isinstance(clip, dict) else load_clip(clip)
    for si, seg in enumerate(c["segments"]):
        for k, r in enumerate(seg):
            if r.get("i") == row:
                break
        else:
            continue
        break
    else:
        raise ValueError(f"row {row} not in clip {c['dir']}")
    ego = r["ego"]
    pos = ego.get("pos"); dr = ego.get("dir"); v = ego.get("speed_mps", 0.0)
    if not (pos and dr and _finite(pos[:3]) and _finite(dr[:2]) and _finite([v])):
        raise ValueError(f"row {row}: non-finite ego pose")
    psi = math.atan2(dr[1], dr[0])
    co = p.center_offset
    rear = (pos[0] - co * math.cos(psi), pos[1] - co * math.sin(psi), float(pos[2]), psi, float(min(max(v, 0.0), p.vmax)))
    rng = np.random.default_rng(seed)
    goals, acc, target = [], 0.0, float(rng.uniform(20.0, 60.0))
    prev = pos
    for q in seg[k + 1:]:
        qp = q["ego"]["pos"]
        if not _finite(qp[:3]):
            continue
        acc += math.hypot(qp[0] - prev[0], qp[1] - prev[1])
        prev = qp
        if acc >= target:
            goals.append(tuple(float(x) for x in qp[:3]))
            if len(goals) >= min(max_goals, p.max_goals):
                break
            acc, target = 0.0, float(rng.uniform(20.0, 60.0))
    return Scenario(ego=rear, goals=np.array(goals, float).reshape(-1, 3), traffic=c["seg_traffic"][si],
                    signals=c["signals"], t0=float(r["t"]))


def obb_overlap(ax, ay, ac, as_, ahl, ahw, bx, by, bc, bs, bhl, bhw):
    """Oriented boxes A and B overlap (touching counts), by separating axes; broadcasts.

    Each box: centre (x, y), heading (cos, sin), half length along heading, half width."""
    dx, dy = bx - ax, by - ay
    cu = np.abs(ac * bc + as_ * bs)       # |uA . uB| = |vA . vB|
    cv = np.abs(-as_ * bc + ac * bs)      # |vA . uB| = |uA . vB|
    sep = ((np.abs(dx * ac + dy * as_) > ahl + bhl * cu + bhw * cv)
           | (np.abs(-dx * as_ + dy * ac) > ahw + bhl * cv + bhw * cu)
           | (np.abs(dx * bc + dy * bs) > bhl + ahl * cu + ahw * cv)
           | (np.abs(-dx * bs + dy * bc) > bhw + ahl * cv + ahw * cu))
    return ~sep


# --------------------------------------------------------------------------- batch env
def _check_actions(actions, n: int) -> np.ndarray:
    a = np.asarray(actions)
    if a.shape != (n,):
        raise ValueError(f"expected {n} actions, got shape {a.shape}")
    if a.dtype.kind not in "iu":
        if a.dtype.kind == "f" and np.all(np.isfinite(a)) and np.all(a == np.round(a)):
            a = a.astype(np.int64)
        else:
            raise ValueError(f"actions must be integers in [0, {N_ACTIONS}), got {actions!r}")
    if np.any(a < 0) or np.any(a >= N_ACTIONS):
        raise ValueError(f"actions must be in [0, {N_ACTIONS}), got {a}")
    return a.astype(np.int64)


class BatchSim:
    """N independent episodes stepped together with numpy. A finished slot is frozen (reward 0,
    ``info['active']`` False) until ``reset_env``."""

    def __init__(self, road: RoadIndex, n: int, params: SimParams | None = None):
        self.road = road
        self.n = int(n)
        self.p = params or SimParams()
        p, N = self.p, self.n
        H = p.max_steps + 1
        z = lambda *s, d=np.float64: np.zeros(s, d)  # noqa: E731
        self.x, self.y, self.z, self.psi, self.v = z(N), z(N), z(N), z(N), z(N)
        self.al, self.at, self.de = z(N), z(N), z(N)
        self.k = z(N, d=np.int64)
        self.done = np.ones(N, bool)
        self.goals = z(N, p.max_goals, 3)
        self.n_goals = z(N, d=np.int64)
        self.gi = z(N, d=np.int64)
        self.limit = np.full(N, p.default_speed_limit)
        self.odo = z(N)
        self.odo_stop = np.full(N, -np.inf)
        self.tr_pos = z(N, H, p.max_agents, 2)
        self.tr_z = z(N, H, p.max_agents)
        self.tr_cs = z(N, H, p.max_agents, 2)
        self.tr_valid = z(N, H, p.max_agents, d=bool)
        self.tr_half = z(N, p.max_agents, 2)
        self.sig_on = np.zeros(N, bool)
        self.sig_pos = z(N, p.max_signals, 3)
        self.sig_head = np.full((N, p.max_signals), np.nan)
        self.sig_state = z(N, H, p.max_signals, d=np.int8)
        self._q = None

    @property
    def params(self) -> SimParams:
        return self.p

    def reset_env(self, k: int, scenario: Scenario, seed: int | None = None) -> None:
        p = self.p
        ego = tuple(float(v) for v in scenario.ego)
        if len(ego) != 5 or not all(math.isfinite(v) for v in ego):
            raise ValueError(f"non-finite or malformed spawn {scenario.ego!r}")
        g = np.asarray(scenario.goals, float).reshape(-1, 3)
        if len(g) > p.max_goals or not np.all(np.isfinite(g)):
            raise ValueError("too many or non-finite goals")
        self.x[k], self.y[k], self.z[k], self.psi[k] = ego[0], ego[1], ego[2], float(_wrap(ego[3]))
        self.v[k] = min(max(ego[4], 0.0), p.vmax)
        self.al[k] = self.at[k] = self.de[k] = 0.0
        self.k[k] = 0
        self.done[k] = False
        self.goals[k] = 0.0
        self.goals[k, : len(g)] = g
        self.n_goals[k] = len(g)
        self.gi[k] = 0
        self.limit[k] = scenario.speed_limit if scenario.speed_limit is not None else p.default_speed_limit
        self.odo[k] = 0.0
        self.odo_stop[k] = 0.0 if self.v[k] <= p.stop_speed else -np.inf
        tg = scenario.traffic_grid(p)
        A = len(tg["ids"])
        self.tr_valid[k] = False
        self.tr_half[k] = 0.0
        if A:
            self.tr_pos[k, :, :A] = tg["pos"][..., :2]
            self.tr_z[k, :, :A] = tg["pos"][..., 2]
            self.tr_cs[k, :, :A, 0] = np.cos(tg["heading"])
            self.tr_cs[k, :, :A, 1] = np.sin(tg["heading"])
            self.tr_valid[k, :, :A] = tg["valid"]
            self.tr_half[k, :A] = tg["half"]
        sg = scenario.signal_grid(p) if p.signals_active else None
        self.sig_on[k] = sg is not None
        self.sig_state[k] = SIG_NONE
        if sg is not None:
            K = len(sg[0])
            self.sig_pos[k, :K] = sg[0]
            self.sig_head[k] = np.nan
            self.sig_head[k, :K] = sg[1]
            self.sig_state[k, :, :K] = sg[2]
        self._q = None

    # -- observation
    def _center(self):
        co = self.p.center_offset
        return self.x + co * np.cos(self.psi), self.y + co * np.sin(self.psi)

    def observe(self, q: dict | None = None) -> dict:
        cx, cy = self._center()
        if q is None:
            q = self.road.query(np.stack([cx, cy], 1), self.z, self.p.z_gate, heading=self.psi)
        c, s = np.cos(self.psi), np.sin(self.psi)
        idx = self.gi[:, None] + np.arange(3)[None, :]
        mask = idx < self.n_goals[:, None]
        g = np.take_along_axis(self.goals, np.minimum(idx, self.p.max_goals - 1)[..., None], axis=1)
        dx, dy, dz = g[..., 0] - cx[:, None], g[..., 1] - cy[:, None], g[..., 2] - self.z[:, None]
        gv = np.stack([dx * c[:, None] + dy * s[:, None], -dx * s[:, None] + dy * c[:, None], dz], -1)
        gv = np.where(mask[..., None], gv, 0.0)
        theta = np.where(q["on_road"], _wrap(self.psi - q["lane_head"]), 0.0)
        ego = np.stack([self.v, self.al, self.at, self.de, q["lane_off"], theta,
                        q["on_road"].astype(np.float64), self.limit], 1)
        return {"ego": ego, "goals": gv, "goal_mask": mask.astype(np.float64),
                "pose": np.stack([self.x, self.y, self.z, self.psi], 1), "step": self.k.copy()}

    def reset_all(self, scenarios: list, seeds: list | None = None) -> dict:
        for k, sc in enumerate(scenarios):
            self.reset_env(k, sc, None if seeds is None else seeds[k])
        return self.observe()

    # -- step
    def step(self, actions):
        p, N = self.p, self.n
        a = _check_actions(actions, N)
        act = ~self.done
        jl, jt = ACTIONS[a, 0], ACTIONS[a, 1]
        cx0, cy0 = self._center()
        v0, al0, at0 = self.v, self.al, self.at
        x1, y1, psi1, v1, al1, at1, de1 = bicycle_step(self.x, self.y, self.psi, self.v, self.al, self.at, self.de, jl, jt, p)
        ell = 0.5 * (v0 + v1) * p.dt
        sel = lambda new, old: np.where(act, new, old)  # noqa: E731
        self.x, self.y, self.psi = sel(x1, self.x), sel(y1, self.y), sel(psi1, self.psi)
        jerk_l, jerk_t = (al1 - al0) / p.dt, (at1 - at0) / p.dt
        self.v, self.al, self.at, self.de = sel(v1, v0), sel(al1, al0), sel(at1, at0), sel(de1, self.de)
        self.k = self.k + act
        self.odo = self.odo + np.where(act, ell, 0.0)
        cx, cy = self._center()
        q = self.road.query(np.stack([cx, cy], 1), self.z, self.p.z_gate, heading=self.psi)
        on = q["on_road"]
        self.z = np.where(act & on, q["z_road"], self.z)
        kk = np.minimum(self.k, p.max_steps)
        rows = np.arange(N)

        # collision: ego OOBB vs replayed traffic OOBB (separating axes), deck-gated
        tp = self.tr_pos[rows, kk]            # (N,A,2)
        tcs = self.tr_cs[rows, kk]            # (N,A,2)
        tv = self.tr_valid[rows, kk] & (np.abs(self.tr_z[rows, kk] - self.z[:, None]) <= p.coll_z_gate)
        th = self.tr_half                     # (N,A,2)
        hit = obb_overlap(cx[:, None], cy[:, None], np.cos(self.psi)[:, None], np.sin(self.psi)[:, None],
                          0.5 * p.length, 0.5 * p.width,
                          tp[..., 0], tp[..., 1], tcs[..., 0], tcs[..., 1], th[..., 0], th[..., 1])
        coll = act & np.any(tv & hit, axis=1)
        off = act & ~on

        # signals hook (off by default)
        stop_ev = np.zeros(N, bool)
        self.odo_stop = np.where(act & (self.v <= p.stop_speed), self.odo, self.odo_stop)
        if p.signals_active and self.sig_on.any():
            sp, sh = self.sig_pos, self.sig_head
            st = self.sig_state[rows, kk]
            hx, hy = np.cos(self.psi)[:, None], np.sin(self.psi)[:, None]
            s0 = (sp[..., 0] - cx0[:, None]) * hx + (sp[..., 1] - cy0[:, None]) * hy
            s1 = (sp[..., 0] - cx[:, None]) * hx + (sp[..., 1] - cy[:, None]) * hy
            lat = hx * (sp[..., 1] - cy[:, None]) - hy * (sp[..., 0] - cx[:, None])
            appr = np.isnan(sh) | (np.cos(self.psi[:, None] - np.nan_to_num(sh)) > 0.7)
            cross = (s0 > 0) & (s1 <= 0) & (np.abs(lat) <= p.signal_lat_m) & appr \
                & (np.abs(sp[..., 2] - self.z[:, None]) <= p.coll_z_gate)
            no_stop = (self.odo - self.odo_stop) > p.stop_memory_m
            viol = cross & ((st == SIG_RED) | ((st == SIG_STOP) & no_stop[:, None]))
            stop_ev = act & self.sig_on & np.any(viol, axis=1)

        # goals reached on the swept centre segment this step
        n_goal = np.zeros(N)
        route_done = np.zeros(N, bool)
        sx, sy = cx - cx0, cy - cy0
        L2 = sx * sx + sy * sy
        for _ in range(4):
            has = act & (self.gi < self.n_goals)
            g = self.goals[rows, np.minimum(self.gi, p.max_goals - 1)]
            u = np.where(L2 > 0, ((g[:, 0] - cx0) * sx + (g[:, 1] - cy0) * sy) / np.where(L2 > 0, L2, 1.0), 0.0)
            u = np.clip(u, 0.0, 1.0)
            dist = np.hypot(cx0 + u * sx - g[:, 0], cy0 + u * sy - g[:, 1])
            last = self.gi == self.n_goals - 1
            hit = has & (dist <= p.goal_radius) & (np.abs(g[:, 2] - self.z) <= p.goal_z_gate) & (~last | (self.v <= p.v_goal))
            if not hit.any():
                break
            n_goal += hit
            route_done |= hit & last
            self.gi = self.gi + hit

        # rewards (Argus A.2)
        theta = np.where(on, _wrap(self.psi - q["lane_head"]), 0.0)
        cth = np.cos(theta)
        vv = self.v
        r_goal = n_goal
        r_event = -(p.a_coll + 0.1 * np.abs(vv)) * coll - p.a_off * off - p.a_stop * stop_ev
        r_align = p.a_align * p.dt * np.minimum(cth, 0.0) + p.a_wrong * np.minimum(vv * cth, 0.0) \
            + 0.0025 * (1.0 - 2.0 * np.abs(theta) / np.pi)
        e = np.abs(q["lane_off"] - p.bias)
        aligned = np.abs(theta) < (np.pi / 4)
        r_center = -p.a_center * p.dt * aligned * (e - 0.05 * np.exp(-(e - 0.5)))
        r_lane = np.where(on, r_align + r_center, 0.0)
        n_comf = ((np.abs(self.al) > p.comfort_acc).astype(float) + (np.abs(self.at) > p.comfort_acc)
                  + (np.abs(jerk_l) > p.comfort_jerk) + (np.abs(jerk_t) > p.comfort_jerk))
        over = vv > self.limit + p.overspeed_margin
        r_comf = -p.a_comf * n_comf - p.a_over * over
        active_motion = (vv > 0.0) | (self.al != 0.0) | (self.at != 0.0)
        r_motion = p.a_prog * p.dt * (vv > 2.5) * np.maximum(cth, 0.0) * on - p.a_rev * p.dt * (vv < 0.0) \
            - p.a_time * p.dt * active_motion
        terms = {"goal": r_goal, "event": r_event, "lane": r_lane, "comfort": r_comf, "motion": r_motion}
        terms = {k2: np.where(act, t, 0.0) for k2, t in terms.items()}
        reward = terms["goal"] + terms["event"] + terms["lane"] + terms["comfort"] + terms["motion"]

        terminated = act & (coll | off | stop_ev | route_done)
        truncated = act & ~terminated & (self.k >= p.max_steps)
        self.done = self.done | terminated | truncated
        events = {"collision": coll, "offroad": off, "stop": stop_ev, "route_done": route_done & act}
        info = {"terms": terms, "events": events, "goals_reached": n_goal.astype(np.int64), "active": act}
        return self.observe(q), reward, terminated, truncated, info


# --------------------------------------------------------------------------- scalar env
class RasterSim:
    """Gym-like single episode on top of a 1-slot BatchSim (same numbers as a batch slot)."""

    def __init__(self, road: RoadIndex, params: SimParams | None = None,
                 render_fn: Callable[[dict, dict], object] | None = None):
        self._b = BatchSim(road, 1, params)
        self.render_fn = render_fn
        self._scenario: Scenario | None = None

    @property
    def params(self) -> SimParams:
        return self._b.p

    def state(self) -> dict:
        b = self._b
        return {"x": float(b.x[0]), "y": float(b.y[0]), "z": float(b.z[0]), "psi": float(b.psi[0]), "v": float(b.v[0]),
                "along": float(b.al[0]), "alat": float(b.at[0]), "delta": float(b.de[0])}

    def _obs(self, obs: dict) -> dict:
        out = {k: v[0] for k, v in obs.items()}
        if self.render_fn is not None:
            sc = self._scenario
            t = (sc.t0 if sc else 0.0) + self.params.dt * int(self._b.k[0])
            traffic = sc.traffic.at(t) if sc is not None and sc.traffic is not None else {}
            out["raster"] = self.render_fn(self.state(), traffic)
        return out

    def reset(self, seed: int | None = None, clip=None, row: int | None = None, scenario: Scenario | None = None) -> dict:
        if scenario is None:
            if clip is None:
                raise ValueError("reset needs a scenario or a clip (+ row)")
            scenario = scenario_from_clip(clip, 0 if row is None else row, seed=seed, params=self.params)
        self._scenario = scenario
        self._b.reset_env(0, scenario, seed)
        return self._obs(self._b.observe())

    def step(self, action):
        if self._b.done[0]:
            raise RuntimeError("episode finished: call reset()")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError(f"action must be an int in [0, {N_ACTIONS}), got {action!r}")
        obs, r, te, tr, info = self._b.step(np.array([int(action)]))
        inf = {"terms": {k: float(v[0]) for k, v in info["terms"].items()},
               "events": {k: bool(v[0]) for k, v in info["events"].items()},
               "goals_reached": int(info["goals_reached"][0])}
        return self._obs(obs), float(r[0]), bool(te[0]), bool(tr[0]), inf
