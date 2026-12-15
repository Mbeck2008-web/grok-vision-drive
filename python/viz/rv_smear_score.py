"""rv-smear scoring library: one metric path for every render of the held-out view (docs/specs/rv_smear_score/prereg.md).

Pure numpy / OpenCV. Nothing here reads a flag, a splat size or any candidate-specific field: a render is an RGB image plus two
coverage masks (drawn by ANY layer / observed by layer 1), and every metric is computed on the frozen pixel set S only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BOOT_B = 2000
BOOT_SEED = 20261215
CI_PCT = (2.5, 97.5)
BLOCK = 8
FLAT_WIN = 5
# eligibility thresholds (spec 11:18 AM amendment)
EDGE_MIN_REL_IMPROVEMENT = 0.20
SSIM_LOWER_BOUND_MIN = -0.01
HOLE_MAX_RISE = 0.01  # 1 percentage point, as a fraction
LATENCY_MAX_S = 1.5
QUIET_LOAD1_MAX = 2.0
SIMPLICITY_ORDER = ("A'", "B", "B+A'", "C")

FRAMES = {
    "pillarL": [15, 50, 65, 80, 110, 115, 120, 125, 140, 155, 160, 165, 175, 180, 190, 200, 205],
    "main": list(range(0, 210, 5)),
}


class FrozenSetError(Exception):
    pass


def check_ticks(cam: str, ticks) -> None:
    """The tick list of a run must be exactly the preregistered list for that camera (no cherry-picking)."""
    if cam not in FRAMES:
        raise ValueError(f"unknown held-out camera {cam!r}; preregistered: {sorted(FRAMES)}")
    if [int(t) for t in ticks] != FRAMES[cam]:
        raise ValueError(f"tick list for {cam} differs from the preregistered list ({len(FRAMES[cam])} ticks)")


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
    """All metrics of one frame. drawn = any layer drew the pixel, observed = layer 1 (splats) drew it; undrawn S px count as black."""
    for name, a in (("drawn", drawn), ("observed", observed), ("valid", valid), ("S", S)):
        if a.shape != render.shape[:2]:
            raise ValueError(f"{name} shape {a.shape} != render {render.shape[:2]}")
    if gt.shape != render.shape or render.ndim != 3 or render.shape[2] != 3:
        raise ValueError(f"gt shape {gt.shape} != render {render.shape}")
    drawn = drawn.astype(bool) | observed.astype(bool)
    observed, valid, S = observed.astype(bool), valid.astype(bool), S.astype(bool)
    r_any, r_l1 = _black(render, drawn), _black(render, observed)
    nv = int(valid.sum())
    return {
        "n_S": int(S.sum()), "n_undrawn_S": int((S & ~drawn).sum()), "n_valid": nv,
        "ssim": ssim_mean(r_any, gt, S), "edge": edge_error(r_any, gt, S), "block8": block8_score(r_any, gt, S),
        "flat5": flat5_share(r_any, gt, S),
        "ssim_l1": ssim_mean(r_l1, gt, S), "edge_l1": edge_error(r_l1, gt, S),
        "hole_l1": None if nv == 0 else float((valid & ~observed).sum()) / nv,
        "hole_any": None if nv == 0 else float((valid & ~drawn).sum()) / nv,
    }


# ---------------------------------------------------------------- frozen pixel set
def frozen_set(gt_valid: np.ndarray, baseline_observed: np.ndarray) -> np.ndarray:
    """S = GT-valid AND baseline layer-1 observed. Takes nothing else: no candidate can move it."""
    return gt_valid.astype(bool) & baseline_observed.astype(bool)


def _mask_sha(m: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(m.astype(np.uint8)).tobytes() + str(m.shape).encode()).hexdigest()


def save_frozen(dirpath, masks: dict) -> None:
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "frozen_manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    for (cam, tick), m in sorted(masks.items()):
        m = m.astype(bool)
        cv2.imwrite(str(d / f"{cam}_t{int(tick):06d}.png"), np.where(m, 255, 0).astype(np.uint8))
        man.setdefault(cam, {})[str(int(tick))] = {"sha256": _mask_sha(m), "px": int(m.sum()), "shape": list(m.shape)}
    mp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


def load_frozen(dirpath, cam: str, ticks) -> dict:
    d = Path(dirpath)
    mp = d / "frozen_manifest.json"
    if not mp.exists():
        raise FrozenSetError(f"no frozen_manifest.json in {d}")
    man = json.loads(mp.read_text()).get(cam, {})
    out = {}
    for t in ticks:
        ent = man.get(str(int(t)))
        f = d / f"{cam}_t{int(t):06d}.png"
        if ent is None or not f.exists():
            raise FrozenSetError(f"frozen set has no mask for {cam} tick {t}")
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FrozenSetError(f"unreadable frozen mask {f}")
        m = a > 127
        if _mask_sha(m) != ent["sha256"] or int(m.sum()) != ent["px"]:
            raise FrozenSetError(f"frozen mask {f.name} does not match its manifest sha256 (altered after freezing)")
        out[int(t)] = m
    return out


# ---------------------------------------------------------------- bootstrap
def boot_indices(n: int, B: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def _ci(v: np.ndarray) -> tuple:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (None, None)
    lo, hi = np.percentile(v, CI_PCT)
    return (float(lo), float(hi))


def bootstrap_ci(x, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    x = np.asarray(x, np.float64)
    means = x[boot_indices(len(x), B, seed)].mean(axis=1)
    return {"mean": float(x.mean()), "ci": _ci(means), "n": int(len(x))}


def paired_ci(base, cand, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """delta = cand - base on the same resampled frames."""
    d = np.asarray(cand, np.float64) - np.asarray(base, np.float64)
    return bootstrap_ci(d, B, seed)


def rel_improvement_ci(base, cand, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """1 - mean(cand)/mean(base) over resampled frames (same frames for both)."""
    b, c = np.asarray(base, np.float64), np.asarray(cand, np.float64)
    idx = boot_indices(len(b), B, seed)
    mb, mc = b[idx].mean(axis=1), c[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(mb != 0, 1.0 - mc / mb, np.nan)
    point = None if b.mean() == 0 else float(1.0 - c.mean() / b.mean())
    return {"mean": point, "ci": _ci(rel), "n": int(len(b))}


def summarize_metric(frames: list, key: str) -> dict:
    vals = [f[key] for f in frames if f.get(key) is not None and np.isfinite(f[key])]
    out = {"n": len(vals), "n_not_judged": len(frames) - len(vals)}
    if not vals:
        return {**out, "mean": None, "ci": (None, None)}
    return {**out, **{k: v for k, v in bootstrap_ci(vals).items() if k != "n"}}


# ---------------------------------------------------------------- eligibility / winner (prereg s6)
def assess(base: dict, cand: dict, latency: dict | None) -> dict:
    """Per-frame arrays edge, ssim, hole_l1 (same ticks) for baseline and candidate + the candidate's latency record."""
    rel = rel_improvement_ci(base["edge"], cand["edge"])
    d_ssim = paired_ci(base["ssim"], cand["ssim"])
    d_hole = paired_ci(base["hole_l1"], cand["hole_l1"])
    gates = {
        "edge": {"rel_improvement": rel, "bar": EDGE_MIN_REL_IMPROVEMENT,
                 "pass": bool(rel["mean"] is not None and rel["ci"][0] is not None and rel["mean"] >= EDGE_MIN_REL_IMPROVEMENT and rel["ci"][0] > 0)},
        "ssim": {"delta": d_ssim, "bar_ci_lower": SSIM_LOWER_BOUND_MIN, "pass": bool(d_ssim["ci"][0] >= SSIM_LOWER_BOUND_MIN)},
        "hole": {"delta": d_hole, "bar": HOLE_MAX_RISE, "pass": bool(d_hole["mean"] <= HOLE_MAX_RISE + 1e-12)},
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
    return {"status": status, "gates": gates}


def _select(names: list, cands: dict, order: list) -> dict:
    rank = {n: order.index(n) for n in names}
    best = min(names, key=lambda n: (float(np.mean(cands[n]["frames"]["edge"])), rank[n]))
    for n in sorted(names, key=lambda n: rank[n]):
        if rank[n] >= rank[best]:
            break
        d = paired_ci(cands[best]["frames"]["edge"], cands[n]["frames"]["edge"])  # edge_n - edge_best
        if d["ci"][0] <= 0:  # the simpler one is not significantly worse than the best
            return {"pick": n, "best": best, "reason": f"{n} is simpler than {best} and its edge-error is not significantly worse (paired CI lower {d['ci'][0]:.4g} <= 0)"}
    return {"pick": best, "best": best, "reason": f"{best} has the lowest edge-error and no simpler eligible candidate is within its CI"}


def pick_winner(cands: dict, order: list, base: dict | None = None) -> dict:
    """cands: name -> {"assessment": assess(...), "frames": {"edge": per-frame array, ...}}. Simplicity order = order (simplest first)."""
    for n in cands:
        if n not in order:
            raise ValueError(f"candidate {n!r} not in the simplicity order {order}")
    elig = [n for n, c in cands.items() if c["assessment"]["status"] == "eligible"]
    pend = [n for n, c in cands.items() if c["assessment"]["status"] == "pending-latency"]
    if elig:
        s = _select(elig, cands, order)
        return {"winner": s["pick"], "best_edge": s["best"], "provisional": None, "reason": s["reason"]}
    if pend:
        s = _select(pend, cands, order)
        return {"winner": None, "best_edge": None, "provisional": s["pick"],
                "reason": "no candidate is eligible; " + s["pick"] + " would win but its latency is NOT JUDGED (not a quiet box)"}
    return {"winner": None, "best_edge": None, "provisional": None, "reason": "no eligible candidate: no winner"}
