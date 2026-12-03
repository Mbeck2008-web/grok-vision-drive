"""Offline replay of recorded camera stamps: classify stale frames, find regime changes, test hypotheses.

Recorder / analysis only. Nothing here imports or touches the live path (run_vision,
perception, planning, control) and it has no dependency beyond the stdlib.

Question it answers (GVD bench 2026-12-02, 1cam run): ~43% of ``main`` frames were
repeats for the first ~240 s, then ~0%. Is that a regime change in the recorded stamps,
where is the boundary, and which candidate trigger does the data support?

Definition used (same as ``capture_stamp.stepped_stamp`` / the #299 rule): a frame is
STALE iff its pixel digest repeats the camera's previous read while the car is moving
(|speed| > ``STILL_MPS``) or its speed is unknown. A repeat while stopped is
``still_repeat`` (the picture legitimately did not change) and is not counted stale.
A frame with neither a digest nor a recorded ``cap_how`` is ``unknown`` and excluded
from every rate; it is never guessed.

Nothing is fitted silently: every model fit reports its log-likelihood so a caller can
see how much better one explanation is than another.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from python.data.capture_stamp import STILL_MPS

FRESH = "fresh"
STALE = "stale"
STILL_REPEAT = "still_repeat"
UNKNOWN = "unknown"

# Bernoulli log-likelihood ratio a split must beat to count as a regime boundary.
# ``null_max_llr`` measures the max-LLR distribution of a constant-rate series so this
# is not a guess: see FINDINGS.md (99th percentile for n~5500, p~0.17 is far below it).
DEFAULT_MIN_LLR = 15.0
DEFAULT_MIN_SEG = 100


@dataclass(frozen=True)
class FrameStamp:
    """One camera read of one row. All times in seconds."""

    idx: int  # row index in the source file
    wall_s: float | None  # host perf_counter seconds since the first row (tick_pc), None if absent
    sim_t: float | None  # BeamNG State.time at the ego read (ego.sim_t)
    speed_mps: float | None
    how: str | None  # recorder's cap_how: first / changed / repeat / ...
    sig: str | None = None  # pixel digest when the row has one
    cap_est: float | None = None
    pc_before: float | None = None
    pc_after: float | None = None
    epoch_s: float | None = None  # row.t, time.time() at the save; same clock as cam_rate.jsonl t_wall


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield dict rows; a torn/non-dict line is skipped (counted by ``count_bad_lines``), never raised."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def load_stamps(path: Path | str, cam: str = "main") -> list[FrameStamp]:
    """Read ``state.jsonl`` rows into stamps for one camera. Rows without that camera are skipped."""
    out: list[FrameStamp] = []
    t0: float | None = None
    for n, row in enumerate(iter_jsonl(path)):
        cams = row.get("cams")
        meta = cams.get(cam) if isinstance(cams, Mapping) else None
        if not isinstance(meta, Mapping):
            continue
        ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
        tick = _num(row.get("tick_pc"))
        if tick is not None and t0 is None:
            t0 = tick
        idx = row.get("i")
        out.append(
            FrameStamp(
                idx=int(idx) if isinstance(idx, int) and not isinstance(idx, bool) else n,
                wall_s=None if tick is None or t0 is None else tick - t0,
                sim_t=_num(ego.get("sim_t")),
                speed_mps=_num(ego.get("speed_mps")),
                how=meta.get("cap_how") if isinstance(meta.get("cap_how"), str) else None,
                sig=meta.get("sig") if isinstance(meta.get("sig"), str) else None,
                cap_est=_num(meta.get("cap_est")),
                pc_before=_num(meta.get("pc_before")),
                pc_after=_num(meta.get("pc_after")),
                epoch_s=_num(row.get("t")),
            )
        )
    return out


def classify(stamps: Sequence[FrameStamp]) -> list[str]:
    """Per-frame class, recomputed from the stamps (a digest, when present, wins over ``cap_how``).

    The first frame of a camera is fresh. A digest equal to the previous frame's digest, or
    ``cap_how == 'repeat'`` when no digests exist, is a repeat; a repeat is stale when moving
    or when speed is unknown, ``still_repeat`` when |speed| <= STILL_MPS.
    """
    out: list[str] = []
    prev_sig: str | None = None
    for k, fs in enumerate(stamps):
        if fs.sig is not None:
            rep = prev_sig is not None and fs.sig == prev_sig
            known = True
            prev_sig = fs.sig
        elif fs.how in ("repeat",):
            rep, known = True, True
            prev_sig = None
        elif fs.how in ("changed", "first", "stepped"):
            rep, known = False, True
            prev_sig = None
        else:
            rep, known = False, False
            prev_sig = None
        if k == 0 and known:
            rep = False
        if not known:
            out.append(UNKNOWN)
        elif not rep:
            out.append(FRESH)
        elif fs.speed_mps is None or abs(fs.speed_mps) > STILL_MPS:
            out.append(STALE)
        else:
            out.append(STILL_REPEAT)
    return out


def stale_flags(classes: Sequence[str]) -> list[int | None]:
    """1 stale, 0 fresh/still_repeat, None unknown (excluded)."""
    return [None if c == UNKNOWN else (1 if c == STALE else 0) for c in classes]


def _known(flags: Sequence[int | None]) -> list[int]:
    return [f for f in flags if f is not None]


def rolling_rate(flags: Sequence[int | None], window: int = 100) -> list[float | None]:
    """Stale fraction over the last ``window`` known frames (None until a full window)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    out: list[float | None] = []
    buf: list[int] = []
    s = 0
    for f in flags:
        if f is not None:
            buf.append(f)
            s += f
            if len(buf) > window:
                s -= buf[-window - 1]
        out.append(None if len(buf) < window else s / window)
    return out


def _bern_ll(k: int, n: int) -> float:
    if n <= 0 or k <= 0 or k >= n:
        return 0.0
    p = k / n
    return k * math.log(p) + (n - k) * math.log1p(-p)


@dataclass(frozen=True)
class Split:
    pos: int  # index into the known-flag list: first element of the right segment
    llr: float  # log-likelihood ratio of two Bernoulli rates vs one
    left_rate: float
    right_rate: float
    ci_lo: int  # positions whose LLR is within 2.0 of the best (approx. 95% interval)
    ci_hi: int


def best_split(flags: Sequence[int], min_seg: int = DEFAULT_MIN_SEG) -> Split | None:
    n = len(flags)
    if n < 2 * min_seg:
        return None
    pre = [0]
    for f in flags:
        pre.append(pre[-1] + f)
    total = pre[-1]
    ll0 = _bern_ll(total, n)
    llr_at: dict[int, float] = {}
    for pos in range(min_seg, n - min_seg + 1):
        llr_at[pos] = _bern_ll(pre[pos], pos) + _bern_ll(total - pre[pos], n - pos) - ll0
    best = max(llr_at, key=lambda p: llr_at[p])
    near = [p for p, v in llr_at.items() if v >= llr_at[best] - 2.0]
    return Split(
        pos=best,
        llr=llr_at[best],
        left_rate=pre[best] / best,
        right_rate=(total - pre[best]) / (n - best),
        ci_lo=min(near),
        ci_hi=max(near),
    )


@dataclass(frozen=True)
class Segment:
    start: int  # index into the *known* list, inclusive
    end: int  # exclusive
    rate: float
    n: int


def find_regimes(
    flags: Sequence[int | None], min_seg: int = DEFAULT_MIN_SEG, min_llr: float = DEFAULT_MIN_LLR
) -> tuple[list[Segment], list[Split]]:
    """Binary segmentation of the known flags into constant-rate regimes.

    Returns (segments in order, accepted splits, positions relative to the known list).
    A series with no split above ``min_llr`` is one segment (no regime change claimed).
    """
    known = _known(flags)
    splits: list[Split] = []

    def rec(lo: int, hi: int) -> None:
        sp = best_split(known[lo:hi], min_seg)
        if sp is None or sp.llr < min_llr:
            return
        abs_pos = lo + sp.pos
        splits.append(
            Split(abs_pos, sp.llr, sp.left_rate, sp.right_rate, lo + sp.ci_lo, lo + sp.ci_hi)
        )
        rec(lo, abs_pos)
        rec(abs_pos, hi)

    rec(0, len(known))
    cuts = [0] + sorted(s.pos for s in splits) + [len(known)]
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        seg = known[a:b]
        segs.append(Segment(a, b, sum(seg) / len(seg) if seg else 0.0, len(seg)))
    return segs, sorted(splits, key=lambda s: s.pos)


def known_to_stamp_index(flags: Sequence[int | None]) -> list[int]:
    """known-list position -> index in the stamp list."""
    return [i for i, f in enumerate(flags) if f is not None]


def null_max_llr(n: int, p: float, trials: int = 200, seed: int = 0, min_seg: int = DEFAULT_MIN_SEG) -> list[float]:
    """Max split LLR of ``trials`` constant-rate Bernoulli series: what a no-change run looks like."""
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        sp = best_split([1 if rng.random() < p else 0 for _ in range(n)], min_seg)
        out.append(0.0 if sp is None else sp.llr)
    return out


# ---------------------------------------------------------------------------
# Hypothesis machinery. Each returns numbers; the caller decides what they mean.
# ---------------------------------------------------------------------------


def _gaps(times: Sequence[float | None]) -> list[float | None]:
    out: list[float | None] = [None]
    for a, b in zip(times, times[1:]):
        out.append(None if a is None or b is None or b <= a else b - a)
    return out


def period_loglik(gaps: Sequence[float | None], flags: Sequence[int | None], period_s: float) -> float:
    """Log-likelihood of the flags if a free-running source updated every ``period_s``.

    A read ``g`` seconds after the previous one repeats iff no update fell between them:
    P(repeat) = max(0, 1 - g / period_s) for a random phase. Probabilities are clipped to
    [0.002, 0.998] so one surprise cannot give -inf. Rows without a gap or flag are skipped.
    This is the aliasing / beat hypothesis made quantitative: a fixed period gives a
    *constant* rate for a given sampling gap, so it cannot by itself create a regime flip.
    """
    ll = 0.0
    for g, f in zip(gaps, flags):
        if g is None or f is None:
            continue
        p = min(0.998, max(0.002, 1.0 - g / period_s))
        ll += math.log(p) if f else math.log1p(-p)
    return ll


def fit_period(
    gaps: Sequence[float | None], flags: Sequence[int | None], grid: Iterable[float] | None = None
) -> dict[str, Any]:
    """Best source period on a grid (default 20 ms .. 400 ms in 1 ms steps) and the LL at the requested one."""
    grid = list(grid) if grid is not None else [i / 1000.0 for i in range(20, 401)]
    scored = [(period_loglik(gaps, flags, p), p) for p in grid]
    ll, p = max(scored)
    return {"best_period_s": p, "best_ll": ll, "n": sum(1 for g, f in zip(gaps, flags) if g is not None and f is not None)}


def split_at(stamps: Sequence[FrameStamp], flags: Sequence[int | None], stamp_idx: int) -> tuple[slice, slice]:
    return slice(0, stamp_idx), slice(stamp_idx, len(stamps))


def rate_by_bin(
    values: Sequence[float | None], flags: Sequence[int | None], edges: Sequence[float]
) -> list[dict[str, Any]]:
    """Stale rate per value bin [edges[i], edges[i+1]); the last bin is open above."""
    out = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        ks = [f for v, f in zip(values, flags) if v is not None and f is not None and lo <= v < hi]
        out.append({"lo": lo, "hi": None if hi == math.inf else hi, "n": len(ks), "rate": (sum(ks) / len(ks)) if ks else None})
    return out


def _quantile(xs: Sequence[float], q: float) -> float | None:
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist_summary(xs: Sequence[float | None]) -> dict[str, Any]:
    v = [x for x in xs if x is not None]
    if not v:
        return {"n": 0}
    m = sum(v) / len(v)
    return {"n": len(v), "mean": m, "p05": _quantile(v, 0.05), "p50": _quantile(v, 0.5), "p95": _quantile(v, 0.95)}


def alternation(flags: Sequence[int | None]) -> dict[str, Any]:
    """Run structure of the stale flags: P(stale | prev fresh), P(stale | prev stale), isolated-stale share."""
    k = _known(flags)
    after_f = [b for a, b in zip(k, k[1:]) if a == 0]
    after_s = [b for a, b in zip(k, k[1:]) if a == 1]
    isolated = sum(1 for i in range(len(k)) if k[i] == 1 and (i == 0 or k[i - 1] == 0) and (i == len(k) - 1 or k[i + 1] == 0))
    n_stale = sum(k)
    return {
        "p_stale_after_fresh": (sum(after_f) / len(after_f)) if after_f else None,
        "p_stale_after_stale": (sum(after_s) / len(after_s)) if after_s else None,
        "isolated_stale_share": (isolated / n_stale) if n_stale else None,
        "n": len(k),
    }


def effect_table(
    rows: Sequence[Mapping[str, Any]], split_pos: int, flags_for_rows: Sequence[int | None] | None = None
) -> list[dict[str, Any]]:
    """For every numeric field the rows share: mean before vs after ``split_pos`` and a standardized difference.

    ``d`` = (mean_after - mean_before) / pooled sd. Large |d| means the field changed at the
    boundary and is a candidate co-trigger (or consequence). Nested dicts are flattened with
    dots; booleans count as 0/1. Also reports the within-regime correlation with the stale
    flag when ``flags_for_rows`` is given (is the field tied to individual stale frames?).
    """
    flat = [_flatten(r) for r in rows]
    keys = sorted({k for r in flat for k in r})
    out = []
    for key in keys:
        pre = [r[key] for r in flat[:split_pos] if key in r]
        post = [r[key] for r in flat[split_pos:] if key in r]
        if len(pre) < 30 or len(post) < 30:
            continue
        mp, mq = sum(pre) / len(pre), sum(post) / len(post)
        vp = sum((x - mp) ** 2 for x in pre) / (len(pre) - 1)
        vq = sum((x - mq) ** 2 for x in post) / (len(post) - 1)
        sd = math.sqrt(((len(pre) - 1) * vp + (len(post) - 1) * vq) / (len(pre) + len(post) - 2))
        d = 0.0 if sd == 0 else (mq - mp) / sd
        ent = {"field": key, "mean_before": mp, "mean_after": mq, "sd": sd, "d": d, "n_before": len(pre), "n_after": len(post)}
        if flags_for_rows is not None:
            ent["corr_before"] = _corr_in(flat[:split_pos], flags_for_rows[:split_pos], key)
            ent["corr_after"] = _corr_in(flat[split_pos:], flags_for_rows[split_pos:], key)
        out.append(ent)
    out.sort(key=lambda e: -abs(e["d"]))
    return out


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, bool):
            out[key] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            f = _num(v)
            if f is not None:
                out[key] = f
        elif isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
    return out


def _corr_in(flat_rows: Sequence[Mapping[str, float]], flags: Sequence[int | None], key: str) -> float | None:
    xs, ys = [], []
    for r, f in zip(flat_rows, flags):
        if f is None or key not in r:
            continue
        xs.append(r[key])
        ys.append(float(f))
    if len(xs) < 30:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def join_ticks_by_sim_t(
    sim_ts: Sequence[float | None], ticks: Sequence[Mapping[str, Any]], tol_s: float = 0.06
) -> list[int | None]:
    """For each stamp's sim_t the index of the tick row whose own sim_t is nearest within ``tol_s`` (else None).

    ticks.jsonl rows are per loop tick, state rows per saved tick, and neither carries the
    other's index, so sim time is the only shared clock. Both lists are assumed ascending.
    """
    tt = [(_num(t.get("sim_t")), j) for j, t in enumerate(ticks)]
    tt = [(s, j) for s, j in tt if s is not None]
    out: list[int | None] = []
    lo = 0
    for s in sim_ts:
        if s is None or not tt:
            out.append(None)
            continue
        while lo + 1 < len(tt) and tt[lo + 1][0] <= s:
            lo += 1
        cands = [tt[lo]] + ([tt[lo + 1]] if lo + 1 < len(tt) else [])
        best = min(cands, key=lambda c: abs(c[0] - s))
        out.append(best[1] if abs(best[0] - s) <= tol_s else None)
    return out


def heartbeat_gaps(log_lines: Iterable[str], marker: str = "GELua.GVD| [GVD][LUA] bus=") -> list[tuple[float, float]]:
    """(uptime_s, gap_s) of a ~1 Hz BeamNG-log heartbeat: a lower bound on GE frame time. Lines look ``  7.10683|I|...``."""
    ups = []
    for line in log_lines:
        if marker not in line:
            continue
        head = line.split("|", 1)[0].strip()
        try:
            ups.append(float(head))
        except ValueError:
            continue
    return [(b, b - a) for a, b in zip(ups, ups[1:])]


# ---------------------------------------------------------------------------
# cam_rate.jsonl (Breaker's gvd/recorder-cam-rate-log, 610f7a2): schema read here, code not shared.
#   {"kind":"cam_rate","ev":"attach","cam":C,"requested_update_s":x|null,"update_priority":y|null,"getters":{...},t_mono,t_wall}
#   {"kind":"cam_rate","ev":"getters","cams":{C:{requested_update_s,update_priority,repeat_pct,n,n_repeat,...}},...}  every ~30 s
#   {"kind":"cam_rate","ev":"regime","cams":{C:{repeat_pct,n,n_repeat}}[,"render_fps":x]}                           every ~1 s
#   {"kind":"cam_rate","ev":"render","render_fps":"unmeasured","reason":...}
# repeat_pct is over the last WINDOW_FRAMES (100) frames: repeat = signature equals the previous frame,
# whatever the speed (so it counts our STALE and STILL_REPEAT together).
# ---------------------------------------------------------------------------


@dataclass
class CamRate:
    """Parsed cam_rate.jsonl. Unknown ``ev`` values and torn lines are ignored, never raised."""

    attach: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # cam -> attach rows
    getters: list[dict[str, Any]] = field(default_factory=list)  # {"t_wall", "cams": {cam: {...}}}
    regime: list[dict[str, Any]] = field(default_factory=list)  # {"t_wall", "cams": {cam: {"repeat_pct",...}}, "render_fps"?}
    render: list[dict[str, Any]] = field(default_factory=list)

    @property
    def render_measured(self) -> bool:
        return any(_num(r.get("render_fps")) is not None for r in self.regime)


def load_cam_rate(path: Path | str) -> CamRate:
    out = CamRate()
    for row in iter_jsonl(path):
        if row.get("kind") != "cam_rate":
            continue
        ev, t = row.get("ev"), _num(row.get("t_wall"))
        if ev == "attach" and isinstance(row.get("cam"), str):
            out.attach.setdefault(row["cam"], []).append({"t_wall": t, "requested_update_s": _num(row.get("requested_update_s")), "update_priority": _num(row.get("update_priority")), "getters": row.get("getters")})
        elif ev == "getters" and isinstance(row.get("cams"), Mapping):
            out.getters.append({"t_wall": t, "cams": dict(row["cams"])})
        elif ev == "regime" and isinstance(row.get("cams"), Mapping):
            out.regime.append({"t_wall": t, "cams": dict(row["cams"]), "render_fps": row.get("render_fps")})
        elif ev == "render":
            out.render.append(dict(row))
    return out


def getter_series(cr: CamRate, cam: str, key: str) -> list[tuple[float, float | None]]:
    """(t_wall, value) of ``requested_update_s`` / ``update_priority`` for a camera: attach rows, then every getters row."""
    pts: list[tuple[float, float | None]] = []
    for a in cr.attach.get(cam, []):
        if a["t_wall"] is not None:
            pts.append((a["t_wall"], a.get(key)))
    for g in cr.getters:
        c = g["cams"].get(cam)
        if g["t_wall"] is not None and isinstance(c, Mapping):
            pts.append((g["t_wall"], _num(c.get(key))))
    return sorted(pts, key=lambda p: p[0])


def regime_parity(stamps: Sequence[FrameStamp], cr: CamRate, cam: str, window: int = 100) -> dict[str, Any]:
    """Compare the recorder's own rolling ``repeat_pct`` with the same window replayed from the saved stamps.

    The recorder's number counts every repeat (stopped or moving); the replay therefore counts
    ``stale + still_repeat``. Compared at each regime row against the newest saved stamp at or
    before its t_wall. They need not be equal: the recorder sees every fetched frame, the saved
    stamps only the frames that were saved. A large gap says which side to trust less.
    """
    cls = classify(stamps)
    rep = [None if c == UNKNOWN else (1 if c in (STALE, STILL_REPEAT) else 0) for c in cls]
    roll = rolling_rate(rep, window)
    pts = [(fs.epoch_s, r) for fs, r in zip(stamps, roll) if fs.epoch_s is not None and r is not None]
    diffs: list[float] = []
    j = 0
    for row in cr.regime:
        c = row["cams"].get(cam)
        if not isinstance(c, Mapping) or row["t_wall"] is None or _num(c.get("repeat_pct")) is None:
            continue
        while j + 1 < len(pts) and pts[j + 1][0] <= row["t_wall"]:
            j += 1
        if not pts or pts[j][0] > row["t_wall"]:
            continue
        diffs.append(_num(c["repeat_pct"]) - 100.0 * pts[j][1])
    if not diffs:
        return {"n": 0}
    ad = sorted(abs(d) for d in diffs)
    return {"n": len(diffs), "mean_diff_pct": sum(diffs) / len(diffs), "p50_abs_diff_pct": ad[len(ad) // 2], "p95_abs_diff_pct": ad[int(0.95 * (len(ad) - 1))], "max_abs_diff_pct": ad[-1]}


def mean_in_window(rows: Sequence[Mapping[str, Any]], cam: str, t_lo: float, t_hi: float, key: str = "repeat_pct") -> dict[str, Any]:
    v = [x for r in rows if r["t_wall"] is not None and t_lo <= r["t_wall"] < t_hi for x in [_num((r["cams"].get(cam) or {}).get(key))] if x is not None]
    return {"n": len(v), "mean": (sum(v) / len(v)) if v else None}


# ---------------------------------------------------------------------------
# Synthetic generator. Reproduces the SHAPE of the flip (two source periods) only;
# it says nothing about why a real sensor would change period.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthSpec:
    n: int = 5000
    tick_s: float = 0.1005
    tick_jitter_s: float = 0.004
    period_before_s: float = 0.19  # source period before the boundary
    period_after_s: float = 0.067  # and after
    boundary_wall_s: float | None = 240.0  # None = no flip (constant ``period_before_s``)
    speed_mps: float = 12.5
    seed: int = 0
    source_jitter: float = 0.1  # +-fraction on each source period


def synth_stamps(spec: SynthSpec) -> list[FrameStamp]:
    """A free-running source with period P(t) read every ``tick_s``: repeat iff no update since the last read."""
    rng = random.Random(spec.seed)
    t = 0.0
    next_update = rng.random() * spec.period_before_s
    out: list[FrameStamp] = []
    for i in range(spec.n):
        t += spec.tick_s + rng.uniform(-spec.tick_jitter_s, spec.tick_jitter_s)
        updated = False
        while next_update <= t:
            updated = True
            P = spec.period_before_s if (spec.boundary_wall_s is None or next_update < spec.boundary_wall_s) else spec.period_after_s
            next_update += P * (1.0 + rng.uniform(-spec.source_jitter, spec.source_jitter))
        out.append(
            FrameStamp(idx=i, wall_s=t, sim_t=12.0 + t, speed_mps=spec.speed_mps,
                       how="first" if i == 0 else ("changed" if updated else "repeat"))
        )
    return out


def synth_on_times(
    times_s: Sequence[float], period_s: float, seed: int = 0, speed_mps: float = 12.5, source_jitter: float = 0.1
) -> list[FrameStamp]:
    """Same free-running source, but read at the caller's own read times (e.g. a real run's sim_t).

    Tests whether a constant source period alone reproduces a regime's repeat rate AND its run
    structure (stale after fresh / stale after stale) when sampled the way the recorder sampled.
    """
    rng = random.Random(seed)
    nxt = times_s[0] + rng.random() * period_s
    out = []
    for i, t in enumerate(times_s):
        updated = False
        while nxt <= t:
            updated = True
            nxt += period_s * (1.0 + rng.uniform(-source_jitter, source_jitter))
        out.append(FrameStamp(idx=i, wall_s=t - times_s[0], sim_t=t, speed_mps=speed_mps, how="first" if i == 0 else ("changed" if updated else "repeat")))
    return out


def synth_state_rows(stamps: Sequence[FrameStamp], cam: str = "main") -> list[dict[str, Any]]:
    """state.jsonl-shaped rows (only the keys the loader reads) so a test can round-trip through a file."""
    rows = []
    for fs in stamps:
        rows.append({
            "i": fs.idx,
            "tick_pc": 1000.0 + (fs.wall_s or 0.0),
            "ego": {"sim_t": fs.sim_t, "speed_mps": fs.speed_mps},
            "cams": {cam: {"cap_how": fs.how}},
        })
    return rows


@dataclass
class Report:
    """What ``analyze`` returns; JSON-serialisable via ``as_dict``."""

    cam: str
    n_rows: int
    n_known: int
    counts: dict[str, int]
    overall_rate: float | None
    segments: list[dict[str, Any]] = field(default_factory=list)
    boundaries: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def analyze(
    stamps: Sequence[FrameStamp], cam: str = "main", min_seg: int = DEFAULT_MIN_SEG, min_llr: float = DEFAULT_MIN_LLR
) -> Report:
    classes = classify(stamps)
    flags = stale_flags(classes)
    known_idx = known_to_stamp_index(flags)
    segs, splits = find_regimes(flags, min_seg, min_llr)
    counts: dict[str, int] = {}
    for c in classes:
        counts[c] = counts.get(c, 0) + 1
    k = _known(flags)

    def at(known_pos: int) -> dict[str, Any]:
        si = known_idx[known_pos] if known_pos < len(known_idx) else len(stamps)
        fs = stamps[min(si, len(stamps) - 1)]
        return {"stamp_index": si, "row_i": fs.idx, "wall_s": fs.wall_s, "sim_t": fs.sim_t}

    return Report(
        cam=cam,
        n_rows=len(stamps),
        n_known=len(k),
        counts=counts,
        overall_rate=(sum(k) / len(k)) if k else None,
        segments=[{"start": at(s.start), "end_exclusive": at(s.end), "rate": s.rate, "n": s.n} for s in segs],
        boundaries=[
            {**at(sp.pos), "llr": sp.llr, "rate_before": sp.left_rate, "rate_after": sp.right_rate,
             "ci_first": at(sp.ci_lo), "ci_last": at(sp.ci_hi)}
            for sp in splits
        ],
    )
