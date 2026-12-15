"""Temporal flicker metric for Reality View sequences (rv-diff-temporal, Tracer). numpy + OpenCV only; no model, no optical flow.

Frame t-1 is warped to t with the known ego pose and the planar depth at t (inverse warp: unproject every pixel of t with depth_t, move it into the
t-1 camera, sample t-1 bilinearly). Only pixels that are meaningful in BOTH frames are compared: valid in both, static (not a dynamic-class pixel in
either frame, masks dilated), non-sky, finite depth, inside the previous frame, not on a depth edge, not occluded in t-1. Flicker of a pixel is the
mean over channels of |warp(prev) - cur| (levels, 0..255). Per pair: mean and p95. Per clip: pixel-pooled mean and p95 (pooled histogram).
Raw and smoothed outputs share one Geometry (the mask never depends on the image being judged), so they are compared on identical pixels.

Pre-registered rules (handoffs/rv_diff_temporal_prereg.md): a smoother passes iff the UPPER 95 % bound of flicker_mean(out)/flicker_mean(raw) <= 1.10 and of
flicker_p95(out)/flicker_p95(raw) <= 1.15; the bound comes from a circular moving-block bootstrap over time (block 3.0 s, 2000 resamples, seed 20261215).
Nothing is ever 0 or NaN for "no data": a pair, clip or comparison with too little overlap is "n/a" (status), its numbers None.

Conventions: camera = OpenCV (x right, y down, z forward), pixel (x, y) has its centre at (x + 0.5, y + 0.5); depth is PLANAR z in metres (NaN or <= 0 = none);
a pose is a 4x4 camera-to-world matrix; rel_pose(prev, cur) maps points of the CURRENT camera into the PREVIOUS camera.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

MAX_GAP_S = 0.6  # consecutive pairs only if their time gap is <= this (primary; prereg)
MIN_OVERLAP_PX = 1024  # fewer counted pixels than this = the pair is n/a
DYN_DILATE_PX = 5
EDGE_REL = 0.10  # 3x3 depth range above this fraction of the depth = a depth edge (rejected)
OCC_ABS_M, OCC_REL = 0.30, 0.05  # |z in the previous camera - previous depth there| allowed: max(abs, rel * z)
HIST_STEP = 0.25  # histogram bin of a flicker value (levels); p95 is read from the pooled histogram
HIST_BINS = int(255 / HIST_STEP) + 2
DYNAMIC_CLASSES = ("CAR", "TRUCK", "TRUCK_TRAILERS")  # sem classes that can move (the recorder's VEHICLE_CLASSES)
MARGIN_MEAN, MARGIN_P95 = 1.10, 1.15  # prereg: smoothed may exceed raw by at most this factor (upper CI bound)
BLOCK_S, BOOT_B, BOOT_SEED, MIN_BLOCKS = 3.0, 2000, 20261215, 10
ALPHA_PCT = (2.5, 97.5)


class Intrinsics(NamedTuple):
    fx: float
    fy: float
    cx: float
    cy: float


# ------------------------------------------------------------------ poses
def crop_intrinsics(k: Intrinsics, crop: tuple, size: int) -> Intrinsics:
    """Intrinsics after cropping (y0, x0, h, w) and resizing the crop to size x size (the pair builder's centre crop + area resize)."""
    y0, x0, hh, ww = crop
    sx, sy = size / float(ww), size / float(hh)
    return Intrinsics(k.fx * sx, k.fy * sy, (k.cx - x0) * sx, (k.cy - y0) * sy)


def cam_to_world(ego_rot, ego_pos, ref, *, cam_pos_o, cam_dir_o, cam_up_o) -> np.ndarray:
    """Camera-to-world 4x4 from a recorded ego pose and the camera mount in the vehicle-origin frame (+X right, +Y forward, +Z up).
    ego_rot rows = ego right/fwd/up in world (clip.rot[i]); ego_pos = clip.pos[i]; ref = the origin-frame reference point (clip.ref).
    Same transform as the clip's to_world: world = (p - ref) @ rot + pos; directions turn with rot only."""
    rot = np.asarray(ego_rot, np.float64)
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


def rel_pose(c2w_prev: np.ndarray, c2w_cur: np.ndarray) -> np.ndarray:
    """4x4 that maps points in the CURRENT camera frame to the PREVIOUS camera frame."""
    return np.linalg.inv(np.asarray(c2w_prev, np.float64)) @ np.asarray(c2w_cur, np.float64)


# ------------------------------------------------------------------ geometry
def dilate(mask, px: int) -> np.ndarray:
    m = np.asarray(mask).astype(np.uint8)
    if px <= 0:
        return m.astype(bool)
    return cv2.dilate(m, np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool)


@dataclass
class Geometry:
    map_x: np.ndarray  # float32 HxW, x in the previous frame (pixel index units) each current pixel samples
    map_y: np.ndarray
    mask: np.ndarray  # bool HxW: pixels that are compared
    n: int
    reasons: dict  # per-condition pixel counts that FAILED (not exclusive): the trace of why pixels are dropped


def _depth_ok(d):
    d = np.asarray(d, np.float64)
    return np.isfinite(d) & (d > 0)


def _edge(depth, rel):
    ok = _depth_ok(depth)
    k = np.ones((3, 3), np.uint8)
    d = np.where(ok, depth, 0.0).astype(np.float32)
    mx = cv2.dilate(d, k)
    mn = cv2.erode(np.where(ok, depth, np.float32(1e9)).astype(np.float32), k)
    all_ok = cv2.erode(ok.astype(np.uint8), k).astype(bool)  # a neighbour without depth is an edge too
    return (~all_ok) | ((mx - mn) > rel * np.where(ok, depth, 1.0))


def _corner_valid(valid, xp, yp):
    """bilinear support valid: every neighbour that carries weight is valid."""
    h, w = valid.shape
    x0, y0 = np.floor(xp).astype(np.int64), np.floor(yp).astype(np.int64)
    fx, fy = xp - x0, yp - y0
    x0, y0 = np.clip(x0, 0, w - 1), np.clip(y0, 0, h - 1)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ok = valid[y0, x0] > 0
    ok &= (valid[y0, x1] > 0) | (fx <= 1e-6)
    ok &= (valid[y1, x0] > 0) | (fy <= 1e-6)
    ok &= (valid[y1, x1] > 0) | (fx <= 1e-6) | (fy <= 1e-6)  # the diagonal neighbour only carries weight when both fractions are non-zero
    return ok


def pair_geometry(depth_cur, k: Intrinsics, t_prev_from_cur, *, valid_prev=None, valid_cur=None, dynamic_prev=None, dynamic_cur=None,
                  depth_prev=None, sky_cur=None, region: str = "valid", dilate_px: int = DYN_DILATE_PX, edge_rel: float = EDGE_REL,
                  min_px: int = MIN_OVERLAP_PX) -> Geometry:
    """Warp maps (current pixel -> previous-frame sample position) and the mask of pixels that may be compared.
    region "valid": valid in both frames (primary). region "hole": invalid in both frames (informational: what a smoother invents)."""
    if region not in ("valid", "hole"):
        raise ValueError(f"region must be 'valid' or 'hole', got {region!r}")
    depth = np.asarray(depth_cur, np.float64)
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    dok = _depth_ok(depth)
    z = np.where(dok, depth, 1.0)
    pc = np.stack([(xs + 0.5 - k.cx) / k.fx * z, (ys + 0.5 - k.cy) / k.fy * z, z], -1)
    tm = np.asarray(t_prev_from_cur, np.float64)
    pp = pc @ tm[:3, :3].T + tm[:3, 3]
    zp = pp[..., 2]
    front = zp > 1e-3
    zs = np.where(front, zp, 1.0)
    xp = k.fx * pp[..., 0] / zs + k.cx - 0.5
    yp = k.fy * pp[..., 1] / zs + k.cy - 0.5
    inside = front & (xp >= 0.0) & (xp <= w - 1.0) & (yp >= 0.0) & (yp <= h - 1.0)
    xp = np.clip(xp, 0.0, w - 1.0)
    yp = np.clip(yp, 0.0, h - 1.0)
    xn, yn = np.rint(xp).astype(np.int64), np.rint(yp).astype(np.int64)
    ones = np.ones((h, w), np.uint8)
    vc = (ones if valid_cur is None else np.asarray(valid_cur)) > 0
    vp = ones if valid_prev is None else np.asarray(valid_prev)
    dyn_c = np.zeros((h, w), bool) if dynamic_cur is None else dilate(dynamic_cur, dilate_px)
    dyn_p = np.zeros((h, w), bool) if dynamic_prev is None else dilate(dynamic_prev, dilate_px)
    sky = np.zeros((h, w), bool) if sky_cur is None else np.asarray(sky_cur).astype(bool)
    if region == "valid":
        reg = vc & _corner_valid(vp, xp, yp)
    else:
        reg = (~vc) & (vp[yn, xn] == 0)
    static = ~dyn_c & ~dyn_p[yn, xn] & ~sky
    edge = _edge(depth, edge_rel)
    if depth_prev is None:
        occ_ok = np.ones((h, w), bool)
    else:
        dp = np.asarray(depth_prev, np.float64)[yn, xn]
        occ_ok = np.isfinite(dp) & (dp > 0) & (np.abs(zp - dp) <= np.maximum(OCC_ABS_M, OCC_REL * zp))
    mask = dok & inside & reg & static & ~edge & occ_ok
    reasons = {"no_depth": int((~dok).sum()), "outside_prev": int((dok & ~inside).sum()), "not_in_region": int((~reg).sum()),
               "dynamic_or_sky": int((~static).sum()), "depth_edge": int((dok & edge).sum()), "occluded_prev": int((~occ_ok).sum())}
    return Geometry(xp.astype(np.float32), yp.astype(np.float32), mask, int(mask.sum()), reasons)


def warp(img, geom: Geometry) -> np.ndarray:
    """Bilinear sample of img (HxW or HxWxC) at the geometry's maps, float32 (exact at integer positions: no fixed-point remap)."""
    a = np.asarray(img, np.float32)
    h, w = a.shape[:2]
    xp, yp = geom.map_x.astype(np.float64), geom.map_y.astype(np.float64)
    x0, y0 = np.floor(xp).astype(np.int64), np.floor(yp).astype(np.int64)
    fx, fy = (xp - x0).astype(np.float32), (yp - y0).astype(np.float32)
    x0, y0 = np.clip(x0, 0, w - 1), np.clip(y0, 0, h - 1)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    if a.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = a[y0, x0] * (1 - fx) + a[y0, x1] * fx
    bot = a[y1, x0] * (1 - fx) + a[y1, x1] * fx
    return top * (1 - fy) + bot * fy


# ------------------------------------------------------------------ per pair
def _hist(vals) -> np.ndarray:
    return np.bincount(np.minimum((vals / HIST_STEP).astype(np.int64), HIST_BINS - 1), minlength=HIST_BINS).astype(np.int64)


def flicker(prev, cur, geom: Geometry, min_px: int = MIN_OVERLAP_PX) -> dict:
    """Flicker of one pair on the geometry's pixels: {"status": "ok"|"n/a", "n", "mean", "p95", "sum_abs", "hist", "reasons"}; n/a keeps numbers None."""
    n_mask = int(np.count_nonzero(geom.mask))  # the mask is the truth (a caller may have narrowed it after pair_geometry)
    if n_mask < max(1, int(min_px)):
        return {"status": "n/a", "n": n_mask, "mean": None, "p95": None, "sum_abs": None, "hist": None, "reasons": geom.reasons}
    wp = warp(prev, geom)
    c = np.asarray(cur, np.float32)
    d = np.abs(wp - c)
    if d.ndim == 3:
        d = d.mean(-1)
    v = d[geom.mask].astype(np.float64)
    return {"status": "ok", "n": int(v.size), "mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "sum_abs": float(v.sum()), "hist": _hist(v),
            "reasons": geom.reasons}


def flicker_pair(prev, cur, depth_cur, k: Intrinsics, t_prev_from_cur, min_px: int = MIN_OVERLAP_PX, **kw) -> dict:
    """Geometry + flicker in one call (kw: valid_prev, valid_cur, dynamic_prev, dynamic_cur, depth_prev, sky_cur, region, dilate_px, edge_rel)."""
    return flicker(prev, cur, pair_geometry(depth_cur, k, t_prev_from_cur, **kw), min_px)


# ------------------------------------------------------------------ per clip
def hist_percentile(hist, q: float = 95.0) -> float | None:
    h = np.asarray(hist, np.float64)
    n = h.sum()
    if n <= 0:
        return None
    cum = np.cumsum(h)
    i = int(np.searchsorted(cum, q / 100.0 * n, side="left"))
    prev = cum[i - 1] if i > 0 else 0.0
    frac = (q / 100.0 * n - prev) / h[i] if h[i] > 0 else 0.0
    return float((i + min(max(frac, 0.0), 1.0)) * HIST_STEP)


def aggregate(recs) -> dict:
    """Pixel-pooled clip numbers from per-pair records (n/a pairs are counted, never averaged in)."""
    ok = [r for r in recs if r.get("status") == "ok"]
    out = {"n_pairs": len(recs), "n_pairs_ok": len(ok), "n_pairs_na": len(recs) - len(ok)}
    if not ok:
        return {**out, "status": "n/a", "n_px": 0, "mean": None, "p95": None}
    n = int(sum(r["n"] for r in ok))
    hist = np.sum([r["hist"] for r in ok], axis=0)
    return {**out, "status": "ok", "n_px": n, "mean": float(sum(r["sum_abs"] for r in ok) / n), "p95": hist_percentile(hist)}


# ------------------------------------------------------------------ block bootstrap (same algorithm as gvd/rv_diffuse/bootstrap.py, Breaker)
def make_slots(clips, ts):
    if len(clips) != len(ts):
        raise ValueError(f"make_slots: {len(clips)} clips vs {len(ts)} timestamps")
    keys = sorted({(str(c), float(t)) for c, t in zip(clips, ts)})
    clip_ids = {c: i for i, c in enumerate(sorted({kk[0] for kk in keys}))}
    index = {kk: i for i, kk in enumerate(keys)}
    return (np.array([index[(str(c), float(t))] for c, t in zip(clips, ts)], dtype=np.int64),
            np.array([clip_ids[kk[0]] for kk in keys], dtype=np.int64), np.array([kk[1] for kk in keys], dtype=np.float64))


def median_dt(slot_clip, slot_t):
    gaps = []
    for c in np.unique(slot_clip):
        g = np.diff(slot_t[slot_clip == c])
        gaps.extend(g[g > 0].tolist())
    return float(np.median(gaps)) if gaps else None


def block_len_slots(dt, block_s):
    if block_s <= 0:
        raise ValueError(f"block_s must be > 0, got {block_s}")
    return 1 if dt is None or dt <= 0 else max(1, int(round(block_s / dt)))


def resample_slot_index(slot_clip, L, B, seed):
    """int [B, n_slots]: circular moving blocks of L consecutive slots per clip, clips resampled independently."""
    if B < 1:
        raise ValueError("B must be >= 1")
    rng = np.random.default_rng(seed)
    out = np.empty((B, len(slot_clip)), dtype=np.int64)
    for c in np.unique(slot_clip):
        where = np.nonzero(slot_clip == c)[0]
        a, n = int(where[0]), len(where)
        kb = -(-n // L)
        starts = rng.integers(0, n, size=(B, kb))
        pos = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
        out[:, a:a + n] = a + pos.reshape(B, kb * L)[:, :n]
    return out


def _p95_rows(h):  # h [B, BINS] float -> p95 per row (same rule as hist_percentile)
    n = h.sum(axis=1)
    cum = np.cumsum(h, axis=1)
    thr = 0.95 * n
    i = (cum < thr[:, None]).sum(axis=1)
    i = np.minimum(i, h.shape[1] - 1)
    rows = np.arange(h.shape[0])
    prev = np.where(i > 0, cum[rows, np.maximum(i - 1, 0)], 0.0)
    cnt = h[rows, i]
    frac = np.where(cnt > 0, (thr - prev) / np.where(cnt > 0, cnt, 1.0), 0.0)
    return (i + np.clip(frac, 0.0, 1.0)) * HIST_STEP


class Boot:
    """Resampling plan for one ordered pair list (clips[i], ts[i] = clip and CURRENT-frame time of pair i). All intervals reuse the same resamples (paired)."""

    def __init__(self, clips, ts, block_s: float = BLOCK_S, B: int = BOOT_B, seed: int = BOOT_SEED):
        self.n_pairs = len(clips)
        if self.n_pairs == 0:
            self.slot_of_pair = self.slot_clip = np.zeros(0, np.int64)
            self.slot_t = np.zeros(0)
            self.n_slots, self.L, self.idx = 0, 1, np.zeros((B, 0), np.int64)
            self.info = {"block_s": float(block_s), "block_slots": 1, "median_dt_s": None, "n_slots": 0, "n_pairs": 0, "effective_blocks": 0, "resamples": int(B),
                         "seed": int(seed), "circular": True, "warning": "no pairs"}
            return
        self.slot_of_pair, self.slot_clip, self.slot_t = make_slots(clips, ts)
        self.n_slots = len(self.slot_clip)
        dt = median_dt(self.slot_clip, self.slot_t)
        self.L = block_len_slots(dt, block_s)
        self.idx = resample_slot_index(self.slot_clip, self.L, B, seed)
        eff = sum(int((self.slot_clip == c).sum()) // min(self.L, int((self.slot_clip == c).sum())) for c in np.unique(self.slot_clip))
        self.info = {"block_s": float(block_s), "block_slots": int(self.L), "median_dt_s": dt, "n_slots": int(self.n_slots), "n_pairs": self.n_pairs,
                     "effective_blocks": int(eff), "resamples": int(B), "seed": int(seed), "circular": True,
                     "warning": f"only {eff} effective blocks (< {MIN_BLOCKS}): the interval is optimistic" if eff < MIN_BLOCKS else None}

    def _slot_sum(self, x, ok):
        return np.bincount(self.slot_of_pair, weights=np.where(ok, x, 0.0), minlength=self.n_slots)

    def _slot_hist(self, recs):
        sh = np.zeros((self.n_slots, HIST_BINS), np.int64)
        for i, r in enumerate(recs):
            if r.get("status") == "ok":
                sh[self.slot_of_pair[i]] += r["hist"]
        return sh

    def ci_mean(self, num, den=None):
        """95 % interval of sum(num)/sum(den) (den None = count) over pairs where both are finite; None when there is no usable pair."""
        if self.n_pairs == 0:
            return None
        num = np.asarray([np.nan if v is None else v for v in num], np.float64)
        d = np.ones_like(num) if den is None else np.asarray([np.nan if v is None else v for v in den], np.float64)
        if len(num) != self.n_pairs or len(d) != len(num):
            raise ValueError("ci_mean: series length differs from the pair list")
        ok = np.isfinite(num) & np.isfinite(d)
        if not ok.any():
            return None
        sn, sd = self._slot_sum(num, ok), self._slot_sum(d, ok)
        bn, bd = sn[self.idx].sum(axis=1), sd[self.idx].sum(axis=1)
        good = bd != 0
        if not good.any() or sd.sum() == 0:
            return None
        lo, hi = np.percentile(bn[good] / bd[good], ALPHA_PCT)
        return {"point": float(sn.sum() / sd.sum()), "lo": float(lo), "hi": float(hi), "n": int(ok.sum())}

    def ci_p95(self, recs, chunk: int = 100):
        if self.n_pairs == 0 or not any(r.get("status") == "ok" for r in recs):
            return None
        sh = self._slot_hist(recs)
        stat = np.concatenate([_p95_rows(sh[self.idx[a:a + chunk]].sum(axis=1).astype(np.float64)) for a in range(0, len(self.idx), chunk)])
        lo, hi = np.percentile(stat, ALPHA_PCT)
        return {"point": hist_percentile(sh.sum(axis=0)), "lo": float(lo), "hi": float(hi), "n": sum(1 for r in recs if r.get("status") == "ok")}

    def _both(self, a, b):
        if len(a) != self.n_pairs or len(b) != self.n_pairs:
            raise ValueError("raw / out record lists differ in length from the pair list")
        a = [x if (x.get("status") == "ok" and y.get("status") == "ok") else {"status": "n/a"} for x, y in zip(a, b)]
        b = [y if x.get("status") == "ok" else {"status": "n/a"} for x, y in zip(a, b)]
        return a, b

    def ci_ratio_mean(self, num_recs, den_recs):
        """95 % interval of mean(num)/mean(den), pixel-pooled, on the pairs that are ok in BOTH."""
        a, b = self._both(num_recs, den_recs)
        if self.n_pairs == 0 or not any(r.get("status") == "ok" for r in a):
            return None
        an = np.array([r.get("sum_abs", 0.0) if r.get("status") == "ok" else 0.0 for r in a])
        bn = np.array([r.get("sum_abs", 0.0) if r.get("status") == "ok" else 0.0 for r in b])
        nn = np.array([r.get("n", 0) if r.get("status") == "ok" else 0.0 for r in a])  # same pixel set -> same n
        ok = nn > 0
        sa, sb, sn = self._slot_sum(an, ok), self._slot_sum(bn, ok), self._slot_sum(nn, ok)
        ba, bb = sa[self.idx].sum(axis=1), sb[self.idx].sum(axis=1)
        good = bb > 0
        if sb.sum() <= 0 or not good.any():
            return None
        lo, hi = np.percentile(ba[good] / bb[good], ALPHA_PCT)
        return {"point": float(sa.sum() / sb.sum()), "lo": float(lo), "hi": float(hi), "n": int(ok.sum())}

    def ci_ratio_p95(self, num_recs, den_recs, chunk: int = 100):
        a, b = self._both(num_recs, den_recs)
        if self.n_pairs == 0 or not any(r.get("status") == "ok" for r in a):
            return None
        ha, hb = self._slot_hist(a), self._slot_hist(b)
        stat = []
        for s in range(0, len(self.idx), chunk):
            ix = self.idx[s:s + chunk]
            pa = _p95_rows(ha[ix].sum(axis=1).astype(np.float64))
            pb = _p95_rows(hb[ix].sum(axis=1).astype(np.float64))
            stat.append(np.where(pb > 0, pa / np.where(pb > 0, pb, 1.0), np.nan))
        stat = np.concatenate(stat)
        stat = stat[np.isfinite(stat)]
        pb_pt = hist_percentile(hb.sum(axis=0))
        if stat.size == 0 or not pb_pt:
            return None
        lo, hi = np.percentile(stat, ALPHA_PCT)
        return {"point": float(hist_percentile(ha.sum(axis=0)) / pb_pt), "lo": float(lo), "hi": float(hi), "n": sum(1 for r in a if r.get("status") == "ok")}


def verdict(ci, margin: float) -> str:
    """PASS iff the UPPER bound is within the margin; FAIL iff the LOWER bound is above it; otherwise INDETERMINATE (not a pass)."""
    if ci is None:
        return "n/a"
    if ci["hi"] <= margin:
        return "PASS"
    if ci["lo"] > margin:
        return "FAIL"
    return "INDETERMINATE"


def compare(raw_recs, out_recs, clips, ts, *, margin_mean: float = MARGIN_MEAN, margin_p95: float = MARGIN_P95, block_s: float = BLOCK_S,
            B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Raw vs smoothed (pair-aligned record lists, same pixel sets). Ratio smoothed/raw for the pooled mean and p95 with moving-block CIs and the prereg verdict."""
    if not (len(raw_recs) == len(out_recs) == len(clips) == len(ts)):
        raise ValueError(f"compare: lengths differ (raw {len(raw_recs)}, out {len(out_recs)}, clips {len(clips)}, ts {len(ts)})")
    for a, b in zip(raw_recs, out_recs):
        if a.get("status") == "ok" and b.get("status") == "ok" and a["n"] != b["n"]:
            raise ValueError("compare: raw and out were not measured on the same pixel set")
    boot = Boot(clips, ts, block_s=block_s, B=B, seed=seed)
    both = [(a, b) for a, b in zip(raw_recs, out_recs) if a.get("status") == "ok" and b.get("status") == "ok"]
    rm, rp = boot.ci_ratio_mean(out_recs, raw_recs), boot.ci_ratio_p95(out_recs, raw_recs)
    vm, vp = verdict(rm, margin_mean), verdict(rp, margin_p95)
    overall = "n/a" if "n/a" in (vm, vp) else "FAIL" if "FAIL" in (vm, vp) else "PASS" if (vm, vp) == ("PASS", "PASS") else "INDETERMINATE"
    return {"status": "ok" if both else "n/a", "n_pairs_both_ok": len(both), "n_pairs": len(raw_recs), "boot": boot.info,
            "mean": {**(rm or {}), "verdict": vm, "margin": margin_mean}, "p95": {**(rp or {}), "verdict": vp, "margin": margin_p95},
            "verdict": overall, "margins": {"mean": margin_mean, "p95": margin_p95},
            "raw": aggregate(raw_recs), "out": aggregate(out_recs)}


def traffic_dynamic_mask(depth, k: Intrinsics, c2w, vehicles, margin_m: float = 2.0, below_m: float = 0.5, above_m: float = 1.0) -> np.ndarray:
    """bool HxW: pixels whose depth point (world frame via c2w) lies inside an oriented box around any vehicle.
    vehicles: dicts with pos (world xyz), dir (world heading, z ignored), length_m, width_m, height_m (state.jsonl "traffic" entries). The box is grown by margin_m
    horizontally (a vehicle moves ~1.4 m in 0.1 s: the row pose time is not the capture time), below_m under and above_m over its height."""
    d = np.asarray(depth, np.float64)
    h, w = d.shape
    ok = _depth_ok(d)
    out = np.zeros((h, w), bool)
    if not vehicles or not ok.any():
        return out
    ys, xs = np.nonzero(ok)
    z = d[ys, xs]
    pc = np.stack([(xs + 0.5 - k.cx) / k.fx * z, (ys + 0.5 - k.cy) / k.fy * z, z], -1)
    c = np.asarray(c2w, np.float64)
    pw = pc @ c[:3, :3].T + c[:3, 3]
    hit = np.zeros(len(z), bool)
    for v in vehicles:
        f = np.array([float(v["dir"][0]), float(v["dir"][1]), 0.0])
        nf = np.linalg.norm(f)
        if nf < 1e-9:
            continue
        f /= nf
        r = np.array([f[1], -f[0], 0.0])  # forward x up
        rel = pw - np.asarray(v["pos"], np.float64)
        a, b, up = rel @ f, rel @ r, rel[:, 2]
        hit |= (np.abs(a) <= 0.5 * float(v["length_m"]) + margin_m) & (np.abs(b) <= 0.5 * float(v["width_m"]) + margin_m) & (up >= -below_m) & (up <= float(v["height_m"]) + above_m)
    out[ys[hit], xs[hit]] = True
    return out


def static_masks_from_sem(sem, class_ids: dict, dynamic_classes=DYNAMIC_CLASSES):
    """(dynamic bool, sky bool) from a semantic label image and the clip's {name: id} table."""
    sem = np.asarray(sem)
    dyn = np.isin(sem, [class_ids[c] for c in dynamic_classes if c in class_ids])
    sky = sem == class_ids["SKY"] if "SKY" in class_ids else np.zeros(sem.shape, bool)
    return dyn, sky
