"""rv-smear scoring library: one metric path for every render of a held-out view (docs/specs/rv_smear_score/prereg.md + amend1).

Pure numpy / OpenCV. Nothing here reads a flag, a splat size or any candidate-specific field: a render is an RGB image plus two
coverage masks (drawn by ANY layer / observed by layer 1). Primary metrics use layer 1 only: every non-observed pixel is black
(Breaker prereg s3); the same metrics with every layer drawn are reported as *_all.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BOOT_B = 2000
BOOT_SEED = 20261215
BLOCK_S = 3.0
CI_PCT = (2.5, 97.5)
BLOCK = 8
FLAT_WIN = 5
MIN_EFF_BLOCKS = 10
MIN_FRAMES = {"pillarL": 15, "main": 35}
# eligibility thresholds (spec 11:18 AM amendment; Breaker prereg s6)
EDGE_MIN_REL_IMPROVEMENT = 0.20
SSIM_LOWER_BOUND_MIN = -0.01
HOLE_MAX_RISE_UPPER = 0.01  # CI upper bound of the hole delta, 1 percentage point as a fraction
LATENCY_MAX_S = 1.5
QUIET_LOAD1_MAX = 6.0
SIMPLICITY_ORDER = ("A'", "B", "B+A'", "C")
ROW_GATED = "gt_valid"  # primary, gated: every GT-valid pixel, empty = black
ROW_REPORTED = "gt_valid_x_baseline_observed"  # reported, NOT gated
ROWS = (ROW_GATED, ROW_REPORTED)
ROW_DRAWN = "gt_valid_drawn"  # far path only (GVD 14:22, prereg amend2): GT-valid pixels scored on the DRAWN image, empty = black


def gated_row(path: str) -> str:
    """The row that decides: layer1 -> gt_valid (layer-1 image); far -> gt_valid_drawn (drawn image)."""
    return ROW_DRAWN if path == "far" else ROW_GATED


def rows_for(path: str) -> tuple:
    return (ROW_DRAWN, ROW_GATED, ROW_REPORTED) if path == "far" else ROWS


def drawn_view(fm: dict) -> dict:
    """A frame_metrics dict re-expressed on the DRAWN image: primary = *_all (only never-drawn px black), hole = hole_any (no layer drew it)."""
    g = dict(fm)
    ns = fm["n_S"]
    g["ssim"], g["edge"] = fm["ssim_all"], fm["edge_all"]
    g["ssim_sum"] = None if fm["ssim_all"] is None else fm["ssim_all"] * ns
    g["edge_sum"] = None if fm["edge_all"] is None else fm["edge_all"] * ns
    g["hole_num"], g["hole_l1"] = fm["hole_any_num"], fm["hole_any"]
    return g

FRAMES = {
    "pillarL": [15, 50, 65, 80, 110, 115, 120, 125, 140, 155, 160, 165, 175, 180, 190, 200, 205],
    "main": list(range(0, 210, 5)),
}


# clip000 (candidate C judged clip, GVD ratification; Breaker C prereg s5): for each camera and each slot k = 0, 5, ..., 265, the tick
# with a recorded frame for that camera nearest to k within +-2 ticks; ties -> earlier tick; a tick never used twice. Derived from
# clip000 frame availability only (pillarL 54, main 54); identical to the lists written in s5.
CLIP000_FRAMES = {
    "pillarL": [2, 6, 10, 15, 19, 23, 28, 37, 41, 45, 49, 53, 61, 66, 70, 74, 78, 83, 91, 95, 100, 104, 109, 113, 118, 123, 132, 136,
                141, 145, 149, 154, 158, 163, 171, 175, 180, 185, 190, 195, 199, 204, 209, 213, 218, 223, 228, 233, 242, 246, 250, 256,
                261, 266],
    "main": [0, 4, 10, 14, 20, 24, 30, 34, 40, 44, 50, 54, 60, 64, 70, 74, 80, 84, 90, 94, 100, 104, 110, 114, 120, 124, 130, 134, 140,
             144, 150, 154, 160, 164, 170, 174, 180, 184, 190, 194, 200, 204, 210, 214, 220, 224, 230, 234, 240, 244, 250, 254, 260, 264],
}
DEFAULT_CLIP = "clip015"
CLIP_FRAMES = {"clip015": FRAMES, "clip000": CLIP000_FRAMES}
# judged conditions per clip (GVD ruling on the C amendment, condition 2); None = no restriction (clip015 keeps its A'/B/B+A'/C order)
CLIP_CONDITIONS = {"clip015": None, "clip000": ("C1", "C2'", "C1+C2'")}


def frames_for(clip: str = DEFAULT_CLIP) -> dict:
    if clip not in CLIP_FRAMES:
        raise ValueError(f"unknown clip {clip!r}; known: {sorted(CLIP_FRAMES)}")
    return CLIP_FRAMES[clip]


class FrozenSetError(Exception):
    pass


def check_ticks(cam: str, ticks, clip: str = DEFAULT_CLIP) -> None:
    """The tick list of a run must be exactly the preregistered list for that camera (no cherry-picking)."""
    frames = frames_for(clip)
    if cam not in frames:
        raise ValueError(f"unknown held-out camera {cam!r}; preregistered: {sorted(frames)}")
    if [int(t) for t in ticks] != frames[cam]:
        where = "" if clip == DEFAULT_CLIP else f" of {clip}"
        raise ValueError(f"tick list for {cam} differs from the preregistered list{where} ({len(frames[cam])} ticks)")


# ---------------------------------------------------------------- image metrics (all on S only)
def gray(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float64)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def restrict(img: np.ndarray, S: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[~S] = 0
    return out


def _gauss(x: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(x, (11, 11), 1.5)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _gauss(a), _gauss(b)
    saa = _gauss(a * a) - mu_a * mu_a
    sbb = _gauss(b * b) - mu_b * mu_b
    sab = _gauss(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (saa + sbb + c2))


def ssim_mean(render: np.ndarray, gt: np.ndarray, S: np.ndarray):
    if not S.any():
        return None
    m = ssim_map(gray(restrict(render, S)), gray(restrict(gt, S)))
    return float(m[S].mean())


def _sobel_mag(g: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def edge_error(render: np.ndarray, gt: np.ndarray, S: np.ndarray):
    if not S.any():
        return None
    d = np.abs(_sobel_mag(gray(restrict(render, S))) - _sobel_mag(gray(restrict(gt, S))))
    return float(d[S].mean())


def block8_excess(img: np.ndarray, S: np.ndarray):
    """Mean |gray difference| across 8-px grid boundaries minus the same over non-boundary pairs (x and y averaged); pairs inside S only."""
    g = gray(img)
    parts = []
    for axis in (1, 0):
        if axis == 1:
            d = np.abs(g[:, 1:] - g[:, :-1])
            ok = S[:, 1:] & S[:, :-1]
            pos = np.arange(1, g.shape[1])[None, :] * np.ones((g.shape[0], 1), np.int64)
        else:
            d = np.abs(g[1:, :] - g[:-1, :])
            ok = S[1:, :] & S[:-1, :]
            pos = np.arange(1, g.shape[0])[:, None] * np.ones((1, g.shape[1]), np.int64)
        bnd = (pos % BLOCK) == 0  # the pair (k*8-1, k*8) straddles a grid line
        if (ok & bnd).any() and (ok & ~bnd).any():
            parts.append(float(d[ok & bnd].mean() - d[ok & ~bnd].mean()))
    return float(np.mean(parts)) if parts else None


def block8_score(render: np.ndarray, gt: np.ndarray, S: np.ndarray):
    a, b = block8_excess(restrict(render, S), S), block8_excess(restrict(gt, S), S)
    return None if a is None or b is None else a - b


def _const_window(img: np.ndarray) -> np.ndarray:
    k = np.ones((FLAT_WIN, FLAT_WIN), np.uint8)
    return (cv2.dilate(img, k) == cv2.erode(img, k)).all(axis=-1)


def flat5_share(render: np.ndarray, gt: np.ndarray, S: np.ndarray):
    if not S.any():
        return None
    r, g = restrict(render, S), restrict(gt, S)
    return float((_const_window(r) & ~_const_window(g))[S].mean())


def _black(render: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = render.copy()
    out[~mask] = 0
    return out


def frame_metrics(render, drawn, observed, gt, valid, S) -> dict:
    """All metrics of one frame. observed = layer 1 drew the pixel, drawn = any layer drew it. Primary (ssim, edge, block8, flat5): every
    non-observed pixel is black. *_all: only pixels no layer drew are black. valid = G (hole % denominator), S = the scored pixel set."""
    for name, a in (("drawn", drawn), ("observed", observed), ("valid", valid), ("S", S)):
        if a.shape != render.shape[:2]:
            raise ValueError(f"{name} shape {a.shape} != render {render.shape[:2]}")
    if gt.shape != render.shape or render.ndim != 3 or render.shape[2] != 3:
        raise ValueError(f"gt shape {gt.shape} != render {render.shape}")
    observed = observed.astype(bool)
    drawn = drawn.astype(bool) | observed
    valid, S = valid.astype(bool), S.astype(bool)
    r_l1, r_all = _black(render, observed), _black(render, drawn)
    nv, ns = int(valid.sum()), int(S.sum())
    ssim, edge = ssim_mean(r_l1, gt, S), edge_error(r_l1, gt, S)
    return {
        "n_S": ns, "n_undrawn_S": int((S & ~drawn).sum()), "n_G": nv, "n_unobserved_S": int((S & ~observed).sum()),
        "ssim": ssim, "edge": edge, "block8": block8_score(r_l1, gt, S), "flat5": flat5_share(r_l1, gt, S),
        "ssim_all": ssim_mean(r_all, gt, S), "edge_all": edge_error(r_all, gt, S),
        "ssim_sum": None if ssim is None else ssim * ns, "edge_sum": None if edge is None else edge * ns,
        "hole_num": int((valid & ~observed).sum()), "hole_any_num": int((valid & ~drawn).sum()),
        "hole_l1": None if nv == 0 else float((valid & ~observed).sum()) / nv,
        "hole_any": None if nv == 0 else float((valid & ~drawn).sum()) / nv,
    }


# ---------------------------------------------------------------- frozen masks (kind "G" = GT-valid, "BO_<path>" = baseline layer-1 observed)
def _mask_sha(m: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(m.astype(np.uint8)).tobytes() + str(m.shape).encode()).hexdigest()


def save_frozen(dirpath, masks: dict, kind: str = "G") -> None:
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "frozen_manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    for (cam, tick), m in sorted(masks.items()):
        m = m.astype(bool)
        cv2.imwrite(str(d / f"{kind}_{cam}_t{int(tick):06d}.png"), np.where(m, 255, 0).astype(np.uint8))
        man.setdefault(kind, {}).setdefault(cam, {})[str(int(tick))] = {"sha256": _mask_sha(m), "px": int(m.sum()), "shape": list(m.shape)}
    mp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


def load_frozen(dirpath, cam: str, ticks, kind: str = "G") -> dict:
    d = Path(dirpath)
    mp = d / "frozen_manifest.json"
    if not mp.exists():
        raise FrozenSetError(f"no frozen_manifest.json in {d}")
    man = json.loads(mp.read_text()).get(kind, {}).get(cam, {})
    out = {}
    for t in ticks:
        ent = man.get(str(int(t)))
        f = d / f"{kind}_{cam}_t{int(t):06d}.png"
        if ent is None or not f.exists():
            raise FrozenSetError(f"frozen set {kind} has no mask for {cam} tick {t}")
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FrozenSetError(f"unreadable frozen mask {f}")
        m = a > 127
        if _mask_sha(m) != ent["sha256"] or int(m.sum()) != ent["px"]:
            raise FrozenSetError(f"frozen mask {f.name} does not match its manifest sha256 (altered after freezing)")
        out[int(t)] = m
    return out


def scored_set(gt_valid: np.ndarray, baseline_observed: np.ndarray, row: str) -> np.ndarray:
    """ROW_GATED: all GT-valid pixels (empty = black). ROW_REPORTED: GT-valid AND baseline layer-1 observed. Nothing from a candidate."""
    g = gt_valid.astype(bool)
    if row == ROW_GATED:
        return g
    if row == ROW_REPORTED:
        return g & baseline_observed.astype(bool)
    raise ValueError(f"unknown row {row!r}")


# ---------------------------------------------------------------- circular moving-block bootstrap over time slots (paired)
def slot_block_len(times, block_s: float = BLOCK_S) -> int:
    t = np.sort(np.asarray(times, np.float64))
    g = np.diff(t)
    g = g[g > 0]
    if g.size == 0:
        return 1
    return max(1, int(round(block_s / float(np.median(g)))))


def effective_blocks(n: int, L: int) -> int:
    return n // min(L, n) if n else 0


def block_indices(n: int, L: int, B: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    """[B, n] slot indices: ceil(n/L) circular blocks of L consecutive slots, trimmed to n (same algorithm as gvd/rv_diffuse/bootstrap.py, one clip)."""
    if n < 1 or L < 1 or B < 1:
        raise ValueError("n, L, B must be >= 1")
    rng = np.random.default_rng(seed)
    k = -(-n // L)
    starts = rng.integers(0, n, size=(B, k))
    pos = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
    return pos.reshape(B, k * L)[:, :n]


def make_plan(times, block_s: float = BLOCK_S, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    n = len(times)
    L = slot_block_len(times, block_s)
    t = np.sort(np.asarray(times, np.float64))
    g = np.diff(t)
    g = g[g > 0]
    return {"n_slots": n, "L": L, "eff_blocks": effective_blocks(n, L), "block_s": block_s, "B": B, "seed": seed,
            "median_dt_s": float(np.median(g)) if g.size else None, "idx": block_indices(n, L, B, seed)}


def _pct(v: np.ndarray) -> tuple:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (None, None)
    lo, hi = np.percentile(v, CI_PCT)
    return (float(lo), float(hi))


def _boot_ratio(num, den, idx):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    bn, bd = num[idx].sum(axis=1), den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bd != 0, bn / bd, np.nan)


def _point_ratio(num, den):
    d = float(np.sum(den))
    return None if d == 0 else float(np.sum(num) / d)


STATS = {"edge": ("edge_num", "den_S"), "ssim": ("ssim_num", "den_S"), "hole": ("hole_num", "den_G")}


def stat_ci(pool: dict, which: str, plan: dict) -> dict:
    """Ratio of sums over the slots (pooled statistic), with the block-bootstrap interval."""
    nk, dk = STATS[which]
    return {"point": _point_ratio(pool[nk], pool[dk]), "ci": _pct(_boot_ratio(pool[nk], pool[dk], plan["idx"]))}


def delta_ci(base: dict, cand: dict, which: str, plan: dict) -> dict:
    """cand - base of the pooled statistic on the SAME resamples."""
    nk, dk = STATS[which]
    pb, pc = _point_ratio(base[nk], base[dk]), _point_ratio(cand[nk], cand[dk])
    boot = _boot_ratio(cand[nk], cand[dk], plan["idx"]) - _boot_ratio(base[nk], base[dk], plan["idx"])
    return {"point": None if pb is None or pc is None else pc - pb, "ci": _pct(boot)}


def rel_improvement(base: dict, cand: dict, which: str, plan: dict) -> dict:
    """1 - cand/base of the pooled statistic, plus the CI of the difference (base - cand) that the winner rule needs to exclude 0."""
    nk, dk = STATS[which]
    pb, pc = _point_ratio(base[nk], base[dk]), _point_ratio(cand[nk], cand[dk])
    bb, bc = _boot_ratio(base[nk], base[dk], plan["idx"]), _boot_ratio(cand[nk], cand[dk], plan["idx"])
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(bb != 0, 1.0 - bc / bb, np.nan)
    return {"point": None if not pb else 1.0 - pc / pb, "ci": _pct(rel), "diff_point": None if pb is None or pc is None else pb - pc,
            "diff_ci": _pct(bb - bc)}


def build_pool(frames: dict, slots: list, cams=None) -> dict:
    """frames: cam -> {tick: frame_metrics dict}. Per-slot sums over the cams present (ratio-of-sums inputs) + frame counts with non-empty S."""
    cams = list(frames) if cams is None else list(cams)
    n = len(slots)
    pool = {k: np.zeros(n) for k in ("edge_num", "ssim_num", "hole_num", "den_S", "den_G")}
    for j, t in enumerate(slots):
        for c in cams:
            f = frames.get(c, {}).get(t)
            if f is None:
                continue
            pool["den_G"][j] += f["n_G"]
            pool["hole_num"][j] += f["hole_num"]
            if f["n_S"] > 0:
                pool["den_S"][j] += f["n_S"]
                pool["edge_num"][j] += f["edge_sum"]
                pool["ssim_num"][j] += f["ssim_sum"]
    for c in ("pillarL", "main"):
        pool["n_" + c] = int(sum(1 for t in slots if frames.get(c, {}).get(t) is not None and frames[c][t]["n_S"] > 0)) if c in cams else 0
    return pool


def judged(pool: dict, plan: dict, views: tuple | None = None) -> tuple:
    """(ok, reason). Breaker prereg s5: >= 10 effective blocks AND >= 15 pillarL AND >= 35 main frames with non-empty S, else NOT JUDGED."""
    why = []
    if plan["eff_blocks"] < MIN_EFF_BLOCKS:
        why.append(f"only {plan['eff_blocks']} effective blocks (< {MIN_EFF_BLOCKS})")
    for c, m in MIN_FRAMES.items():
        if views is not None and c not in views:
            continue  # a per-view secondary needs only its own view's frames
        if pool.get("n_" + c, 0) < m:
            why.append(f"only {pool.get('n_' + c, 0)} {c} frames with non-empty S (< {m})")
    return (not why, "; ".join(why))


# ---------------------------------------------------------------- eligibility / winner (spec 11:18 + Breaker prereg s6)
def assess(base: dict, cand: dict, plan: dict, latency: dict | None, hole_bar: float = HOLE_MAX_RISE_UPPER) -> dict:
    ok, why = judged(base, plan)
    if not ok:
        return {"status": "not-judged", "reason": "NOT JUDGED: " + why, "gates": {}}
    rel = rel_improvement(base, cand, "edge", plan)
    d_ssim, d_hole = delta_ci(base, cand, "ssim", plan), delta_ci(base, cand, "hole", plan)
    gates = {
        "edge": {"rel_improvement": rel, "bar": EDGE_MIN_REL_IMPROVEMENT,
                 "pass": bool(rel["point"] is not None and rel["diff_ci"][0] is not None and rel["point"] >= EDGE_MIN_REL_IMPROVEMENT and rel["diff_ci"][0] > 0)},
        "ssim": {"delta": d_ssim, "bar_ci_lower": SSIM_LOWER_BOUND_MIN, "pass": bool(d_ssim["ci"][0] is not None and d_ssim["ci"][0] >= SSIM_LOWER_BOUND_MIN)},
        "hole": {"delta": d_hole, "bar_ci_upper": hole_bar, "pass": bool(d_hole["ci"][1] is not None and d_hole["ci"][1] <= hole_bar)},
    }
    if not latency or latency.get("median_s") is None:
        gates["latency"] = {"median_s": None, "quiet": None, "bar": LATENCY_MAX_S, "pass": None}
    else:
        quiet = bool(latency.get("load_start", 99) <= QUIET_LOAD1_MAX and latency.get("load_end", 99) <= QUIET_LOAD1_MAX)
        gates["latency"] = {"median_s": latency["median_s"], "quiet": quiet, "bar": LATENCY_MAX_S,
                            "pass": (latency["median_s"] <= LATENCY_MAX_S) if quiet else None}
    if any(gates[k]["pass"] is False for k in gates):
        status = "ineligible"
    elif gates["latency"]["pass"] is None:
        status = "pending-latency"
    else:
        status = "eligible"
    return {"status": status, "reason": None, "gates": gates}


def _pair_pick(names: list, cands: dict, order: list, plan: dict) -> dict:
    ranked = sorted(names, key=lambda n: (_point_ratio(cands[n]["pool"]["edge_num"], cands[n]["pool"]["den_S"]), order.index(n)))
    best = ranked[0]
    if len(ranked) == 1:
        return {"pick": best, "best": best, "reason": f"{best} is the only candidate in this class"}
    second = ranked[1]
    d = delta_ci(cands[best]["pool"], cands[second]["pool"], "edge", plan)  # E_second - E_best
    if d["ci"][0] is not None and d["ci"][0] <= 0 <= d["ci"][1] and order.index(second) < order.index(best):
        return {"pick": second, "best": best, "reason": f"{second} is simpler than {best} and the paired CI of E_{second} - E_{best} includes 0 [{d['ci'][0]:.4g}, {d['ci'][1]:.4g}]"}
    return {"pick": best, "best": best, "reason": f"{best} has the lowest edge-error; vs {second} the paired CI of the difference is [{d['ci'][0]:.4g}, {d['ci'][1]:.4g}]"}


def pick_winner(cands: dict, order: list, plan: dict) -> dict:
    """cands: name -> {"assessment": assess(...), "pool": pool}. Best two by E; if their paired CI includes 0 the simpler wins (order = simplest first)."""
    for n in cands:
        if n not in order:
            raise ValueError(f"candidate {n!r} not in the simplicity order {order}")
    elig = [n for n, c in cands.items() if c["assessment"]["status"] == "eligible"]
    pend = [n for n, c in cands.items() if c["assessment"]["status"] == "pending-latency"]
    if elig:
        s = _pair_pick(elig, cands, order, plan)
        return {"winner": s["pick"], "best_edge": s["best"], "provisional": None, "reason": s["reason"]}
    if pend:
        s = _pair_pick(pend, cands, order, plan)
        return {"winner": None, "best_edge": None, "provisional": s["pick"],
                "reason": "no candidate is eligible; " + s["pick"] + " would win but its latency is NOT JUDGED (not a quiet box)"}
    return {"winner": None, "best_edge": None, "provisional": None, "reason": "no eligible candidate: no winner"}


# ---------------------------------------------------------------- post-hoc tie rule for clip000 C judging (coordinator ruling 2026-12-16 06:45 CT)
COMBO_CONDITIONS = ("C1+C2'",)


def _edge_point(pool: dict):
    return _point_ratio(pool["edge_num"], pool["den_S"])


def tied_within_noise(pa: dict, pb: dict, plan: dict) -> bool:
    """Two candidates tie within the measurement's noise when the paired block-bootstrap CI of (E_a - E_b) includes 0 (same test the
    preregistered simplicity tie uses), or when either CI bound is undefined."""
    d = delta_ci(pa, pb, "edge", plan)
    return d["ci"][0] is None or d["ci"][1] is None or (d["ci"][0] <= 0 <= d["ci"][1])


def _smaller_diff_pick(tied: list, sizes: dict) -> tuple:
    """(pick or None, why) among candidates tied within noise. sizes: name -> changed non-test lines (CLI input)."""
    if len(tied) == 1:
        return tied[0], f"{tied[0]} is the only candidate tied for the lowest edge-error"
    known = {n: sizes[n] for n in tied if n in sizes}
    if len(known) == len(tied):
        m = min(known.values())
        small = sorted(n for n in tied if known[n] == m)
        if len(small) == 1:
            return small[0], f"tied within noise {sorted(tied)}; {small[0]} has the smaller diff ({m} changed non-test lines)"
        return None, f"tie: {small} tied within noise with the same diff size ({m} changed non-test lines): no winner"
    singles = sorted(n for n in tied if n not in COMBO_CONDITIONS)
    combos = sorted(n for n in tied if n in COMBO_CONDITIONS)
    if len(singles) == 1 and not [n for n in tied if n in sizes]:
        return singles[0], f"tied within noise {sorted(tied)}; diff sizes not supplied, the single {singles[0]} beats {combos} (ruling)"
    return None, (f"tie: {sorted(tied)} tied within noise and diff sizes are not supplied for all of them "
                  f"(singles among them: {singles}): no winner")


def pick_winner_smaller_diff(cands: dict, plan: dict, sizes: dict | None = None) -> dict:
    """Post-hoc tie rule (clip000 C judging): lowest gated edge-error; every candidate whose paired CI of (E - E_best) includes 0 is tied
    with the best; among the tied, the smaller diff (fewest changed non-test lines) wins; both singles still tied -> no winner."""
    sizes = dict(sizes or {})
    def pick_in(names):
        best = min(names, key=lambda n: (_edge_point(cands[n]["pool"]), n))
        tied = [n for n in names if n == best or tied_within_noise(cands[n]["pool"], cands[best]["pool"], plan)]
        pick, why = _smaller_diff_pick(sorted(tied), sizes)
        return pick, best, why, sorted(tied)
    elig = [n for n, c in cands.items() if c["assessment"]["status"] == "eligible"]
    pend = [n for n, c in cands.items() if c["assessment"]["status"] == "pending-latency"]
    if elig:
        pick, best, why, tied = pick_in(elig)
        return {"winner": pick, "best_edge": best, "provisional": None, "reason": why, "tied_within_noise": tied, "tie_rule": "smaller-diff (post-hoc)"}
    if pend:
        pick, best, why, tied = pick_in(pend)
        return {"winner": None, "best_edge": None, "provisional": pick, "tied_within_noise": tied, "tie_rule": "smaller-diff (post-hoc)",
                "reason": "no candidate is eligible; " + (f"{pick} would win" if pick else "no pick (" + why + ")") + " but latency is NOT JUDGED (not a quiet box)"}
    return {"winner": None, "best_edge": None, "provisional": None, "reason": "no eligible candidate: no winner", "tie_rule": "smaller-diff (post-hoc)"}
