"""Circular moving-block bootstrap over contiguous time blocks inside each clip (task 4, Breaker). numpy only.

Unit of resampling = a time SLOT (one unique meta t inside a clip; every pair/cam at that t moves together).
Slots are ordered by (clip, t). Block length is given in seconds and converted to slots with the median positive
gap between consecutive slots. Clips are resampled independently (stratified) and pooled. Circular: a block that runs
past the end of a clip wraps to its start.

Pre-registered (rv_diff_eval_prereg.md r3): block 3.0 s, 2000 resamples, seed 20261215, 95 % percentile interval
(2.5 / 97.5), effective block count = sum over clips of floor(n_slots / L), warn when < 10.
"""
from __future__ import annotations

import numpy as np

DEFAULT_BLOCK_S = 3.0
DEFAULT_B = 2000
DEFAULT_SEED = 20261215
MIN_BLOCKS = 10
ALPHA_PCT = (2.5, 97.5)


def make_slots(clips, ts):
    """Returns (slot_of_pair int array, slot_clip int array, slot_t float array). Slots are ordered by (clip, t)."""
    if len(clips) != len(ts):
        raise ValueError(f"make_slots: {len(clips)} clips vs {len(ts)} timestamps")
    keys = sorted({(str(c), float(t)) for c, t in zip(clips, ts)})
    clip_ids = {c: i for i, c in enumerate(sorted({k[0] for k in keys}))}
    index = {k: i for i, k in enumerate(keys)}
    slot_of_pair = np.array([index[(str(c), float(t))] for c, t in zip(clips, ts)], dtype=np.int64)
    slot_clip = np.array([clip_ids[k[0]] for k in keys], dtype=np.int64)
    slot_t = np.array([k[1] for k in keys], dtype=np.float64)
    return slot_of_pair, slot_clip, slot_t


def median_dt(slot_clip, slot_t):
    """Median positive gap between consecutive slots of the same clip; None if there is none."""
    gaps = []
    for c in np.unique(slot_clip):
        t = slot_t[slot_clip == c]
        g = np.diff(t)
        gaps.extend(g[g > 0].tolist())
    return float(np.median(gaps)) if gaps else None


def block_len_slots(dt, block_s):
    if block_s <= 0:
        raise ValueError(f"block_s must be > 0, got {block_s}")
    if dt is None or dt <= 0:
        return 1
    return max(1, int(round(block_s / dt)))


def effective_blocks(slot_clip, L):
    total = 0
    for c in np.unique(slot_clip):
        n = int((slot_clip == c).sum())
        total += n // min(L, n)
    return total


def resample_slot_index(slot_clip, L, B, seed):
    """int array [B, n_slots]: for each resample the slots to take (circular moving blocks, per clip)."""
    if B < 1:
        raise ValueError("B must be >= 1")
    rng = np.random.default_rng(seed)
    S = len(slot_clip)
    out = np.empty((B, S), dtype=np.int64)
    for c in np.unique(slot_clip):
        where = np.nonzero(slot_clip == c)[0]
        a, n = int(where[0]), len(where)
        Lc = min(L, n)
        k = -(-n // Lc)
        starts = rng.integers(0, n, size=(B, k))
        pos = (starts[:, :, None] + np.arange(Lc)[None, None, :]) % n
        out[:, a:a + n] = a + pos.reshape(B, k * Lc)[:, :n]
    return out


class Boot:
    """Resampling plan for one ordered pair list. All CI helpers reuse the same slot resamples (paired intervals)."""

    def __init__(self, clips, ts, block_s=DEFAULT_BLOCK_S, B=DEFAULT_B, seed=DEFAULT_SEED):
        self.slot_of_pair, self.slot_clip, self.slot_t = make_slots(clips, ts)
        self.n_slots = len(self.slot_clip)
        dt = median_dt(self.slot_clip, self.slot_t)
        self.L = block_len_slots(dt, block_s)
        self.idx = resample_slot_index(self.slot_clip, self.L, B, seed)
        self.info = {"block_s": float(block_s), "block_slots": int(self.L), "median_dt_s": dt, "n_slots": int(self.n_slots),
                     "n_pairs": len(clips), "effective_blocks": int(effective_blocks(self.slot_clip, self.L)),
                     "resamples": int(B), "seed": int(seed), "circular": True}
        self.info["warning"] = (f"only {self.info['effective_blocks']} effective blocks (< {MIN_BLOCKS}): the interval is optimistic"
                                if self.info["effective_blocks"] < MIN_BLOCKS else None)

    def _slot_sum(self, x, mask):
        return np.bincount(self.slot_of_pair, weights=np.where(mask, x, 0.0), minlength=self.n_slots)

    def ci(self, num, den=None):
        """95 % interval of sum(num) / sum(den) over the pairs where both are finite (den None = count, i.e. the mean).
        Returns {"point", "lo", "hi", "n"} or None when there is no usable pair."""
        num = np.asarray([np.nan if v is None else v for v in num], dtype=np.float64)
        d = np.ones_like(num) if den is None else np.asarray([np.nan if v is None else v for v in den], dtype=np.float64)
        if len(num) != len(self.slot_of_pair) or len(d) != len(num):
            raise ValueError("ci: series length differs from the pair list")
        ok = np.isfinite(num) & np.isfinite(d)
        if not ok.any():
            return None
        sn, sd = self._slot_sum(num, ok), self._slot_sum(d, ok)
        den_pt = sd.sum()
        if den_pt == 0:
            return None
        boot_n, boot_d = sn[self.idx].sum(axis=1), sd[self.idx].sum(axis=1)
        good = boot_d != 0
        if not good.any():
            return None
        stat = boot_n[good] / boot_d[good]
        lo, hi = np.percentile(stat, ALPHA_PCT)
        return {"point": float(sn.sum() / den_pt), "lo": float(lo), "hi": float(hi), "n": int(ok.sum())}

    def ci_diff(self, a, b, scale_b=1.0):
        """Paired mean of (a - scale_b * b) over pairs where both exist."""
        a = [np.nan if v is None else v for v in a]
        b = [np.nan if v is None else v for v in b]
        return self.ci([x - scale_b * y for x, y in zip(a, b)])
