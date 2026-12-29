"""IoU + constant-velocity tracker (BYTETrack-style drop after ~5 misses)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from python.perception.detect import Detection
from python.sensors.frame_slot import extract_sim_t, resolve_temporal_t


@dataclass
class Track:
    id: int
    cls: str
    x: float
    y: float
    yaw: float
    speed_mps: float = 0.0
    yaw_rate: float = 0.0
    hits: int = 1
    misses: int = 0
    age: int = 1
    conf: float = 0.0
    vx: float = 0.0  # filtered lateral velocity; speed_mps is the along-track one


# Alpha-beta gains: position and velocity share of each innovation.
ALPHA = 0.3
BETA = 0.05

# Tracker nominal period: 10 Hz, also the offscreen lane-camera rate.
NOMINAL_DT = 0.1
# Half a nominal frame. Normal 10 Hz frames with -30% jitter (70 ms) and the
# default 15 Hz supervisor (66.7 ms) pass. The engage-refit tick (0 s on sim_t,
# a few ms on wall time) and repeated frames do not.
MIN_VEL_DT = NOMINAL_DT / 2.0
# Ten nominal frames. A longer gap is stale (driving commands already gate at
# 300 ms frame age); cap extrapolation so a stale track cannot jump arbitrarily.
MAX_VEL_DT = 10.0 * NOMINAL_DT
MAX_TRACK_SPEED_MPS = 40.0  # existing alpha-beta filter limit
PHYSICAL_SPEED_CAP_MPS = 70.0  # outer backstop; the time gate does not depend on it


def _cap_speed(v: float) -> float:
    v = max(-MAX_TRACK_SPEED_MPS, min(MAX_TRACK_SPEED_MPS, v))
    return float(max(-PHYSICAL_SPEED_CAP_MPS, min(PHYSICAL_SPEED_CAP_MPS, v)))


class IoUTracker:
    def __init__(self, max_misses: int = 5, gate_m: float = 4.0) -> None:
        self.max_misses = max_misses
        self.gate_m = gate_m
        self._next_id = 1
        self.tracks: list[Track] = []
        self._last_t: float | None = None
        self._last_vel_t: float | None = None  # anchor of the last full prediction/velocity update
        self._anchor_pos: dict[int, tuple[float, float]] = {}
        self._staged_sim_t: float | None = None
        self._last_clock_src: str | None = None

    def stage_sim_t(self, sim_t: float | None) -> None:
        """Stage sim_t for the next update() call (consumed once; falls back to wall time if unset)."""
        self._staged_sim_t = extract_sim_t({"sim_t": sim_t})

    def update(self, dets: list[Detection], now: float, *, sim_t: float | None = None) -> list[Track]:
        staged = self._staged_sim_t
        self._staged_sim_t = None
        eff_sim_t = sim_t if sim_t is not None else staged
        clock_t, clock_src = resolve_temporal_t({"sim_t": eff_sim_t}, wall_t=float(now))
        switched = self._last_clock_src is not None and self._last_clock_src != clock_src
        refresh_only = False
        if self._last_vel_t is None or switched:
            dt = NOMINAL_DT
        else:
            elapsed = clock_t - self._last_vel_t
            if elapsed >= MIN_VEL_DT:
                dt = min(elapsed, MAX_VEL_DT)
            else:
                # Repeated, backwards, or sub-frame time: refresh measured positions
                # so CIPV sees the current range, but do not predict or change velocity.
                refresh_only = True
                dt = 0.0  # unused: refresh-only updates neither predict nor estimate velocity
        if refresh_only:
            for tr in self.tracks:
                self._anchor_pos.setdefault(tr.id, (tr.x, tr.y))
        else:
            # Restart from the last full update so interim position refreshes do not
            # change the next velocity estimate (A, A, B == A, B).
            for tr in self.tracks:
                if tr.id in self._anchor_pos:
                    tr.x, tr.y = self._anchor_pos[tr.id]
            self._anchor_pos.clear()
            self._last_t = clock_t
            self._last_vel_t = clock_t
            self._last_clock_src = clock_src
            # predict
            for tr in self.tracks:
                # constant-velocity predict (#151)
                tr.x += tr.vx * dt
                tr.y += tr.speed_mps * dt
                tr.age += 1
                tr.misses += 1

        unmatched = set(range(len(dets)))
        for tr in self.tracks:
            best_i, best_d = None, self.gate_m
            for i in list(unmatched):
                d = dets[i]
                if d.cls != tr.cls:
                    continue
                dist = ((d.x - tr.x) ** 2 + (d.y - tr.y) ** 2) ** 0.5
                if dist < best_d:
                    best_d, best_i = dist, i
            if best_i is None:
                continue
            d = dets[best_i]
            unmatched.discard(best_i)
            # Alpha-beta filter on (x, y) (#151). speed_mps is the signed filtered
            # along-track (y) velocity relative to ego, negative when closing; not road speed.
            rx, ry = d.x - tr.x, d.y - tr.y
            tr.x += ALPHA * rx
            tr.y += ALPHA * ry
            if not refresh_only:
                tr.vx = _cap_speed(tr.vx + BETA * rx / dt)
                tr.speed_mps = _cap_speed(tr.speed_mps + BETA * ry / dt)
            tr.yaw = d.yaw
            tr.conf = d.conf
            if not refresh_only:
                tr.hits += 1
            tr.misses = 0

        for i in unmatched:
            d = dets[i]
            self.tracks.append(
                Track(id=self._next_id, cls=d.cls, x=d.x, y=d.y, yaw=d.yaw, conf=d.conf, speed_mps=0.0)
            )
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return list(self.tracks)

    def as_dicts(self) -> list[dict]:
        return [
            {
                "id": t.id,
                "class": t.cls,
                "x": t.x,
                "y": t.y,
                "yaw": t.yaw,
                "speed_mps": t.speed_mps,
                "yaw_rate": t.yaw_rate,
                "hits": t.hits,
                "misses": t.misses,
                "age": t.age,
                "conf": t.conf,
            }
            for t in self.tracks
        ]
