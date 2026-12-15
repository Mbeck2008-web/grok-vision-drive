"""Pose at capture time for Reality View (rv-pose-at-capture, Tracer). numpy only.

Why: a recorded row carries ONE ego pose, read at the row's ego.sim_t. A camera frame stored in that row was not necessarily captured at that
time (stale / repeated frames, per-camera latency), and the wall clocks in the row (t, cams.*.t, dt_s, mono) are NOT the pose clock:
on clip015 the pose spacing correlates 1.000 with the sim_t spacing and -0.435 with the wall spacing (logs/rv_pose/probes/p1_clocks.log).
So the pose of a frame is the track interpolated at the frame's capture time on the POSE clock, per camera:

    capture time of (cam, row) = row pose time - lag(cam, row)      lag > 0: the frame is OLDER than the row's pose

Sources of the lag, in priority order (CapturePoses.how):
  "stamped"  the row carries valid capture stamps (python/data/capture_stamp.py): lag = cap_est(reference cam) - cap_est(cam) in the stamp's clock
             (a difference, never the raw cap_est: raw cap_est sits a variable 0.1-0.25 s before the pose time, see Clip.cap_lag_s on the hatch branches)
  "table"    a per-camera constant fitted from the images (PoseCorrection; only cameras marked identified)
  "row"      no information: the row's own pose, bit-for-bit (default; nothing is guessed)

Rotation is SLERP on unit quaternions, translation is linear. Rows are never shifted and recording files are never rewritten.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from python.data import capture_stamp as CS

REF_CAMS = ("main", "narrow", "wide")  # cameras read together in every row; the first stamped one is the lag reference
TABLE_KIND, TABLE_VERSION = "rv_pose_correction", 1
MIN_FRAMES, MAX_CI_WIDTH_S, BOOT_BLOCK, BOOT_B, BOOT_SEED = 30, 0.04, 10, 2000, 20261215
MIN_COVER_PX, COVER_RADIUS_S, GRADED_NEWER_TRAVEL_M = 100, 0.005, 2.0  # prereg 14.2 / 15.1 / 14.1 (N1): in-image reference pixels a candidate lag needs; a fit needs its +-0.005 s neighbourhood covered; newer lags are graded only up to 2.0 m of travel
NEAR_S, MIN_NEAR_FRAC = 0.02, 0.80  # constant-lag fit gate (prereg 7.3): >= 80 % of the per-frame lags within +-0.02 s of the median


# ------------------------------------------------------------------ rotations
def ego_rot(d, u) -> np.ndarray:
    """Rows = ego right / forward / up in world (same as scripts/rv_far_preview.ego_rot)."""
    fwd = np.asarray(d, np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    up = np.asarray(u, np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.stack([right, fwd, up])


def quat_from_rot(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] >= m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def rot_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:  # shortest arc
        q1, d = -q1, -d
    if d > 0.9995:  # nearly parallel: nlerp
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


# ------------------------------------------------------------------ pose track
class PoseTrack:
    """Ego pose samples (rot rows, pos) at strictly increasing times of ONE clock; at() interpolates (clamped to the ends, in_range() says so)."""

    def __init__(self, t, pos, rot, clock: str, rows=None):
        self.t = np.asarray(t, np.float64)
        self.pos = np.asarray(pos, np.float64)
        self.rot = np.asarray(rot, np.float64)
        self.clock = clock
        self.rows = np.arange(len(self.t)) if rows is None else np.asarray(rows, int)
        if len(self.t) < 2 or not np.all(np.isfinite(self.t)) or not np.all(np.diff(self.t) > 0):
            raise ValueError(f"pose track ({clock}) needs >= 2 samples with strictly increasing finite times")
        self._q = np.stack([quat_from_rot(r) for r in self.rot])
        self._row_k = {int(r): k for k, r in enumerate(self.rows)}

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping[str, Any]], clock: str = CS.CLOCK_SIM) -> "PoseTrack":
        """Track on clock (sim_state = ego.sim_t, perf = middle of the ego read window). Rows without a time in that clock are left out."""
        t, pos, rot, idx = [], [], [], []
        for j, r in enumerate(rows):
            s = CS.sample_time(r, clock)
            ego = r.get("ego") or {}
            if s is None or not all(k in ego for k in ("pos", "dir", "up")):
                continue
            t.append(s)
            pos.append(ego["pos"])
            rot.append(ego_rot(ego["dir"], ego["up"]))
            idx.append(j)
        if len(t) < 2:
            raise ValueError(f"no usable pose clock {clock!r} in these rows (need ego.sim_t or the pc window): the wall clock is not a pose clock")
        return cls(t, pos, rot, clock, idx)

    def time_of_row(self, j: int) -> float | None:
        k = self._row_k.get(int(j))
        return None if k is None else float(self.t[k])

    def in_range(self, s: float) -> bool:
        return bool(self.t[0] <= s <= self.t[-1])

    def at(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        s = float(s)
        k = int(np.searchsorted(self.t, s))
        if k < len(self.t) and self.t[k] == s:  # a sample time returns the recorded pose exactly (identity for lag 0)
            return self.rot[k].copy(), self.pos[k].copy()
        if s <= self.t[0]:
            return self.rot[0].copy(), self.pos[0].copy()
        if s >= self.t[-1]:
            return self.rot[-1].copy(), self.pos[-1].copy()
        a = (s - self.t[k - 1]) / (self.t[k] - self.t[k - 1])
        return rot_from_quat(slerp(self._q[k - 1], self._q[k], a)), (1 - a) * self.pos[k - 1] + a * self.pos[k]


def cam_to_world(ego_rot_m, ego_pos, ref, *, cam_pos_o, cam_dir_o, cam_up_o) -> np.ndarray:
    """Camera-to-world 4x4 (OpenCV camera: x right, y down, z forward) from an ego pose and the camera mount in the vehicle-origin frame.
    world = (p - ref) @ rot + pos; directions turn with rot only (same as Clip.to_world)."""
    rot = np.asarray(ego_rot_m, np.float64)
    pos_w = (np.asarray(cam_pos_o, np.float64) - np.asarray(ref, np.float64)) @ rot + np.asarray(ego_pos, np.float64)
    fwd = np.asarray(cam_dir_o, np.float64) @ rot
    up = np.asarray(cam_up_o, np.float64) @ rot
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, -up, fwd, pos_w
    return c2w


# ------------------------------------------------------------------ the table
@dataclass
class CamLag:
    lag_s: float = 0.0
    ci_s: tuple[float, float] | None = None
    n: int = 0
    identified: bool = False
    reason: str = "not fitted"


def _validate_cam(name: str, c: CamLag, is_ref: bool) -> None:
    """A hand-edited table must obey the same rules the builder enforces (prereg 7.3 F4); raises ValueError."""
    if not c.identified:
        if c.lag_s != 0.0:
            raise ValueError(f"camera {name}: not identified but lag_s = {c.lag_s} (must be 0.0)")
        return
    if c.ci_s is None or not all(math.isfinite(x) for x in c.ci_s) or c.ci_s[0] > c.ci_s[1]:
        raise ValueError(f"camera {name}: identified without a valid CI")
    if not (c.ci_s[0] - 1e-9 <= c.lag_s <= c.ci_s[1] + 1e-9):
        raise ValueError(f"camera {name}: lag {c.lag_s} is outside its own CI {c.ci_s}")
    if c.ci_s[1] - c.ci_s[0] > MAX_CI_WIDTH_S + 1e-9:
        raise ValueError(f"camera {name}: CI width {c.ci_s[1] - c.ci_s[0]:.3f} s > {MAX_CI_WIDTH_S} s")
    if is_ref:
        if c.lag_s != 0.0:
            raise ValueError(f"reference camera {name} must have lag 0")
    elif c.n < MIN_FRAMES:
        raise ValueError(f"camera {name}: identified with n = {c.n} < {MIN_FRAMES}")


@dataclass
class PoseCorrection:
    """Per-camera constant capture lag (s, on the sim clock). Only identified cameras are ever applied; the rest read 0.0 (row pose)."""
    cams: dict[str, CamLag] = field(default_factory=dict)
    ref_cam: str = "main"
    clock: str = CS.CLOCK_SIM
    meta: dict[str, Any] = field(default_factory=dict)

    def lag_s(self, cam: str) -> float:
        c = self.cams.get(cam)
        return 0.0 if c is None or not c.identified else float(c.lag_s)

    def to_json(self) -> dict[str, Any]:
        return {"kind": TABLE_KIND, "version": TABLE_VERSION, "ref_cam": self.ref_cam, "clock": self.clock,
                "cams": {k: {"lag_s": v.lag_s, "ci_s": None if v.ci_s is None else list(v.ci_s), "n": v.n, "identified": v.identified, "reason": v.reason}
                         for k, v in sorted(self.cams.items())}, "meta": self.meta}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "PoseCorrection":
        if d.get("kind") != TABLE_KIND or d.get("version") != TABLE_VERSION:
            raise ValueError(f"not a {TABLE_KIND} v{TABLE_VERSION} table")
        clock = str(d.get("clock", CS.CLOCK_SIM))
        if clock != CS.CLOCK_SIM:
            raise ValueError(f"table clock {clock!r} is not the pose clock {CS.CLOCK_SIM!r}")
        ref_cam = str(d.get("ref_cam", "main"))
        cams = {}
        for k, v in d["cams"].items():
            lag = float(v["lag_s"])
            if not math.isfinite(lag):
                raise ValueError(f"camera {k}: lag_s is not finite")
            ci = v.get("ci_s")
            ci = None if ci is None else (float(ci[0]), float(ci[1]))
            cl = CamLag(lag, ci, int(v.get("n", 0)), bool(v.get("identified", False)), str(v.get("reason", "")))
            _validate_cam(k, cl, k == ref_cam)
            cams[k] = cl
        return cls(cams, ref_cam, clock, dict(d.get("meta") or {}))

    @classmethod
    def load(cls, path) -> "PoseCorrection":
        return cls.from_json(json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1, sort_keys=True) + "\n")


# ------------------------------------------------------------------ stamped lag + the pose of a frame
def stamp_lag_s(row: Mapping[str, Any], cam: str, ref_cams: Sequence[str] = REF_CAMS) -> float | None:
    """Lag of the frame vs the row's reference camera from the capture stamps, in the stamp's own clock, or None (unstamped / another clock / bad stamp).
    A difference of two stamps of the same row and clock: the 0.1-0.25 s offset of raw cap_est to the pose time cancels."""
    if not CS.stamp_clock_ok(row, cam):
        return None
    st = CS.cam_stamp(row, cam)
    if st is None:
        return None
    for rc in ref_cams:
        if rc == cam:
            return 0.0
        rs = CS.cam_stamp(row, rc)
        if rs is not None and rs[3] == st[3] and CS.stamp_clock_ok(row, rc):
            return float(rs[1] - st[1])
    return None


class CapturePoses:
    """Pose of the frame stored at (cam, row): pose(cam, j) -> (rot, pos); how(cam, j) says which source decided ("stamped" | "table" | "row")."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], corr: PoseCorrection | None = None, ref_cams: Sequence[str] = REF_CAMS):
        self.rows, self.corr, self.ref_cams = rows, corr, tuple(ref_cams)
        self._tracks: dict[str, PoseTrack] = {}
        self._gates: dict[str, CamLag] = {}

    def track(self, clock: str) -> PoseTrack:
        if clock not in self._tracks:
            self._tracks[clock] = PoseTrack.from_rows(self.rows, clock)
        return self._tracks[clock]

    def stamp_gate(self, cam: str) -> CamLag:
        """Validity gate of the stamped lags of a camera: finite values and a count (>= MIN_FRAMES stamped rows). NOT the constant-lag / CI-width gate of a fitted table lag: a stamp is a
        per-row difference of two stamps, and a lag that varies per frame is exactly what it is for (prereg 9.2). A camera below the count falls back to table / row pose."""
        if cam not in self._gates:
            v = [x for x in (stamp_lag_s(r, cam, self.ref_cams) for r in self.rows) if x is not None and math.isfinite(x)]
            self._gates[cam] = CamLag(float(np.median(v)) if v else 0.0, None, len(v), len(v) >= MIN_FRAMES, f"{len(v)} finite stamped lags" + ("" if len(v) >= MIN_FRAMES else f" < {MIN_FRAMES}"))
        return self._gates[cam]

    def _resolve(self, cam: str, j: int) -> tuple[str, str, float]:
        """(how, clock, lag_s)."""
        row = self.rows[j]
        lag = stamp_lag_s(row, cam, self.ref_cams)
        if lag is not None and self.stamp_gate(cam).identified:
            return "stamped", str(CS.cam_stamp(row, cam)[3]), lag  # type: ignore[index]
        if self.corr is not None:
            lg = self.corr.lag_s(cam)
            if lg != 0.0:
                return "table", self.corr.clock, lg
        return "row", CS.CLOCK_SIM, 0.0

    def how(self, cam: str, j: int) -> str:
        return self._resolve(cam, j)[0]

    def lag_s(self, cam: str, j: int) -> float:
        return self._resolve(cam, j)[2]

    def pose(self, cam: str, j: int) -> tuple[np.ndarray, np.ndarray]:
        how, clock, lag = self._resolve(cam, j)
        row_pose = self._row_pose(j)
        if lag == 0.0:
            return row_pose
        tr = self.track(clock)
        s0 = tr.time_of_row(j)
        if s0 is None:
            return row_pose
        s = s0 - lag
        return tr.at(s) if tr.in_range(s) else row_pose  # never extrapolated past the recording

    def _row_pose(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        ego = self.rows[j]["ego"]
        return ego_rot(ego["dir"], ego["up"]), np.asarray(ego["pos"], np.float64)


# ------------------------------------------------------------------ estimation (images)
def cross_cam_residuals(lags, a_depth, a_img, k_a, b_img, b_depth, k_b, c2w_a, c2w_b_of_lag: Callable[[float], np.ndarray], *,
                        min_px: int = 150, trim: float = 0.25, z_lo: float = 0.5, z_hi: float = 80.0, edge_rel: float = 0.10) -> np.ndarray:
    """Photometric residual of camera B's frame vs camera A's frame, for each candidate lag of B (B's pose = track at row time - lag; A's pose fixed).
    A's planar depth is unprojected, moved into B, B's image is sampled (bilinear) and compared with A's pixels. Pixels: finite depth in [z_lo, z_hi],
    not on a depth edge, inside B, not occluded in B (planar depth of B agrees). Residual = trimmed mean (drop the top trim fraction, which holds
    moving vehicles and exposure) of the channel-mean abs difference, in levels. NaN where fewer than min_px pixels count. Arrays are given at the
    working resolution; k_* = (fx, fy, cx, cy) at that resolution (pixel centres at +0.5)."""
    h, w = a_depth.shape
    fx, fy, cx, cy = k_a
    bfx, bfy, bcx, bcy = k_b
    bh, bw = b_depth.shape
    z = np.asarray(a_depth, np.float64)
    ok = np.isfinite(z) & (z >= z_lo) & (z <= z_hi)
    zz = np.where(ok, z, np.nan)
    pad = np.pad(zz, 1, mode="edge")
    stack = np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    with np.errstate(invalid="ignore"):
        rng = np.nanmax(np.where(np.isfinite(stack), stack, -np.inf), 0) - np.nanmin(np.where(np.isfinite(stack), stack, np.inf), 0)
        ok &= np.isfinite(rng) & ~(rng > edge_rel * np.where(ok, z, 1.0))
    ys, xs = np.mgrid[0:h, 0:w]
    zs = np.where(ok, z, 1.0)
    pc = np.stack([(xs + 0.5 - cx) / fx * zs, (ys + 0.5 - cy) / fy * zs, zs], -1)[ok]
    pw = pc @ c2w_a[:3, :3].T + c2w_a[:3, 3]
    ref_px = np.asarray(a_img, np.float32)[ok]
    out = np.full(len(lags), np.nan)
    bimg = np.asarray(b_img, np.float32)
    bdep = np.asarray(b_depth, np.float64)
    for n, lag in enumerate(lags):
        inv = np.linalg.inv(c2w_b_of_lag(float(lag)))
        pb = pw @ inv[:3, :3].T + inv[:3, 3]
        zb = pb[:, 2]
        fr = zb > 0.3
        zsb = np.where(fr, zb, 1.0)
        u = bfx * pb[:, 0] / zsb + bcx - 0.5
        v = bfy * pb[:, 1] / zsb + bcy - 0.5
        ins = fr & (u >= 0) & (u <= bw - 1.001) & (v >= 0) & (v <= bh - 1.001)
        if ins.sum() < min_px:
            continue
        u, v, zb_i, ref_i = u[ins], v[ins], zb[ins], ref_px[ins]
        x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fxr, fyr = (u - x0).astype(np.float32)[:, None], (v - y0).astype(np.float32)[:, None]
        smp = (bimg[y0, x0] * (1 - fxr) + bimg[y0, x0 + 1] * fxr) * (1 - fyr) + (bimg[y0 + 1, x0] * (1 - fxr) + bimg[y0 + 1, x0 + 1] * fxr) * fyr
        db = bdep[np.rint(v).astype(int), np.rint(u).astype(int)]
        occ = np.isfinite(db) & (np.abs(zb_i - db) <= np.maximum(0.5, 0.06 * zb_i))
        if occ.sum() < min_px:
            continue
        d = np.abs(smp[occ] - ref_i[occ]).mean(-1)
        d = np.sort(d)[: max(1, int(round(len(d) * (1.0 - trim))))]
        out[n] = float(d.mean())
    return out


def fit_lag(curve_fn: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, step: float = 0.05, refine: int = 2, min_contrast: float = 0.5,
            cover_radius: float = COVER_RADIUS_S, info: dict | None = None):
    """Minimise curve_fn(lags) over [lo, hi]: coarse grid, then refine passes at step/10 around the best (resolution step/10**refine).
    A candidate is COVERED iff curve_fn is finite there (cross_cam_residuals is NaN below MIN_COVER_PX in-image reference pixels); an uncovered candidate is excluded,
    never scored: the argmin runs on the explicit coverage mask. Returns (lag, residual) or None: fewer than 60 % covered coarse points; minimum on the coarse grid's edge;
    contrast (median - min) < min_contrast levels; coverage gate (N1, prereg 15.1): the candidates at fit -/+ cover_radius are not both covered (the minimum sits on the coverage edge).
    If info is a dict it receives "why" (reason of a None, else "fitted") and "newer_uncovered" (some candidate with lag < 0 is uncovered)."""
    def done(res, why):
        if info is not None:
            info["why"] = why
        return res

    grid = np.arange(lo, hi + 1e-9, step)
    c = np.asarray(curve_fn(grid), np.float64)
    cov = np.isfinite(c)
    if info is not None:
        info["newer_uncovered"] = bool((~cov & (grid < -1e-9)).any())
    if cov.sum() < 0.6 * len(grid):
        return done(None, f"too few covered candidates ({int(cov.sum())}/{len(grid)} < 60%)")
    k = int(np.argmin(np.where(cov, c, np.inf)))
    if k in (0, len(grid) - 1):
        return done(None, "minimum on the search window's edge")
    if float(np.median(c[cov])) - float(c[k]) < min_contrast:
        return done(None, "contrast below min_contrast")
    best, bc, st = float(grid[k]), float(c[k]), step
    for _ in range(refine):
        st /= 10.0
        g = best + np.arange(-10, 11) * st
        cc = np.asarray(curve_fn(g), np.float64)
        cv = np.isfinite(cc)
        if not cv.any():
            break
        j = int(np.argmin(np.where(cv, cc, np.inf)))
        best, bc = float(g[j]), float(cc[j])
    nb = np.asarray(curve_fn(np.array([best - cover_radius, best + cover_radius])), np.float64)
    if not np.isfinite(nb).all():
        return done(None, f"coverage gate: the neighbourhood +-{cover_radius} s of the minimum {best:+.4f} s is not covered (minimum on the coverage edge)")
    return done((best, bc), "fitted")


def block_bootstrap_ci(values, *, block: int = BOOT_BLOCK, B: int = BOOT_B, seed: int = BOOT_SEED, stat=np.median, level: float = 95.0) -> tuple[float, float]:
    """Circular block bootstrap CI of stat over a time-ordered sequence."""
    v = np.asarray(values, np.float64)
    n = len(v)
    if n == 0:
        raise ValueError("no values")
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed)
    nb = -(-n // block)
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    s = np.array([stat(v[i.reshape(-1)[:n]]) for i in idx])
    a = (100.0 - level) / 2.0
    return float(np.percentile(s, a)), float(np.percentile(s, 100.0 - a))


def fit_camera_lag(per_frame_lags, *, min_frames: int = MIN_FRAMES, max_ci_width_s: float = MAX_CI_WIDTH_S, block: int = BOOT_BLOCK,
                   B: int = BOOT_B, seed: int = BOOT_SEED, near_s: float = NEAR_S, min_near_frac: float = MIN_NEAR_FRAC) -> CamLag:
    """Median of the per-frame lags (time ordered) with a block-bootstrap CI. identified iff n >= min_frames and CI width <= max_ci_width_s; else lag 0.0."""
    v = np.asarray([x for x in per_frame_lags if x is not None and math.isfinite(x)], np.float64)
    n = int(len(v))
    if n == 0:
        return CamLag(0.0, None, 0, False, "no frame could be fitted (no overlap / no texture)")
    med = float(np.median(v))
    ci = block_bootstrap_ci(v, block=block, B=B, seed=seed)
    if n < min_frames:
        return CamLag(0.0, ci, n, False, f"n_frames {n} < {min_frames}")
    if ci[1] - ci[0] > max_ci_width_s:
        return CamLag(0.0, ci, n, False, f"CI width {ci[1] - ci[0]:.3f} s > {max_ci_width_s} s")
    near = float(np.mean(np.abs(v - med) <= near_s + 1e-12))  # a constant lag must fit most frames: the median's CI alone cannot tell one mode from two
    if near < min_near_frac:
        return CamLag(0.0, ci, n, False, f"constant lag does not fit: only {near:.2f} of the frames are within +-{near_s} s of the median (< {min_near_frac})")
    return CamLag(med, ci, n, True, "fitted")


def compose_chain(fit: CamLag, ref: CamLag, ref_name: str, max_ci_width_s: float = MAX_CI_WIDTH_S) -> CamLag:
    """Lag of a camera vs main from its fit (fit) against a reference camera that was placed at its OWN already-corrected pose (ref = that reference's lag vs main).
    Because the reference was corrected, the fitted lag is already the lag vs main: it is NOT added to the reference's lag again (94e5004 did, and reported 0.073 s for a true 0.030 s;
    prereg section 8). A reference error d shifts the fitted lag by d, so the CI is the camera's own CI widened by the reference's CI on each side: width = own + reference
    (valid for any correlation between the two fits, which share frames of the reference). Identified iff both links are and the combined width <= max_ci_width_s.
    The point estimate is always inside the returned CI."""
    if not fit.identified:
        return CamLag(0.0, fit.ci_s, fit.n, False, f"vs {ref_name}: {fit.reason}")
    if not ref.identified or fit.ci_s is None or ref.ci_s is None:
        return CamLag(0.0, fit.ci_s, fit.n, False, f"reference {ref_name} not identified")
    lag = fit.lag_s
    # fit = true lag + (ref_est - ref_true), ref_true in [ref_lo, ref_hi]  =>  true lag in [fit_lo - (ref_est - ref_lo), fit_hi + (ref_hi - ref_est)]
    lo = min(fit.ci_s[0] - max(ref.lag_s - ref.ci_s[0], 0.0), lag)
    hi = max(fit.ci_s[1] + max(ref.ci_s[1] - ref.lag_s, 0.0), lag)
    if hi - lo > max_ci_width_s:
        return CamLag(0.0, (lo, hi), fit.n, False, f"chain vs {ref_name}: combined CI width {hi - lo:.3f} s > {max_ci_width_s} s")
    return CamLag(lag, (lo, hi), fit.n, True, f"fitted vs {ref_name}" + ("" if ref.n == 0 else f" (reference {ref_name} corrected by its own lag)"))


def pose_clock_report(rows: Sequence[Mapping[str, Any]], min_speed: float = 5.0) -> dict[str, Any]:
    """Which clock spaces the recorded poses: correlation of (distance / speed) per row gap with the sim_t gap and with the wall gap, rows faster than min_speed."""
    t = np.array([r["t"] for r in rows], np.float64)
    s = np.array([(r.get("ego") or {}).get("sim_t", np.nan) for r in rows], np.float64)
    pos = np.array([r["ego"]["pos"] for r in rows], np.float64)
    v = np.array([r["ego"]["speed_mps"] for r in rows], np.float64)
    dd = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    vm = 0.5 * (v[1:] + v[:-1])
    m = (vm > min_speed) & np.isfinite(np.diff(s))
    if m.sum() < 5:
        return {"n": int(m.sum()), "pose_clock": "n/a"}
    dpos = dd[m] / vm[m]
    cs, cw = float(np.corrcoef(dpos, np.diff(s)[m])[0, 1]), float(np.corrcoef(dpos, np.diff(t)[m])[0, 1])
    return {"n": int(m.sum()), "corr_pose_vs_sim_dt": cs, "corr_pose_vs_wall_dt": cw, "median_abs_err_vs_sim_s": float(np.median(abs(dpos - np.diff(s)[m]))),
            "median_abs_err_vs_wall_s": float(np.median(abs(dpos - np.diff(t)[m]))), "pose_clock": "sim_t" if cs > cw else "wall"}
