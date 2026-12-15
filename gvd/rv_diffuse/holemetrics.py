"""Hole-only metrics and the pre-registered hole verdict (numpy only). Bars: docs/rv_diffuse_hole_prereg.md (HQ1-HQ5).

Locked px (layers {1,3,4}) are restored to rv by the hard lock, so locked-pixel bars are vacuous; quality is judged on the hole region only.
The hole mask (layers {0,2}; valid == 0 only as the labelled no-layer fallback) is defined in gvd/rv_diffuse/lock.py:hole_mask and passed in per frame.
"""
from __future__ import annotations

import numpy as np

HQ1_CHANGED, HQ1_FRAME_FRAC = 0.5, 0.95
HQ2_MARGIN_DB = 1.0


def hole_psnr(out: np.ndarray, target: np.ndarray, hole: np.ndarray) -> float | None:
    if not hole.any():
        return None
    d = out.astype(np.float64)[hole] - target.astype(np.float64)[hole]
    mse = float(np.mean(d * d))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def hole_mad(out: np.ndarray, target: np.ndarray, hole: np.ndarray) -> float | None:
    if not hole.any():
        return None
    return float(np.mean(np.abs(out.astype(np.float64)[hole] - target.astype(np.float64)[hole])))


def hole_changed(out: np.ndarray, rv: np.ndarray, hole: np.ndarray) -> float | None:
    if not hole.any():
        return None
    return float((out != rv).any(axis=2)[hole].mean())


def hole_psnr_delta(frames: list[dict]) -> dict:
    """C2 (docs/rv_diffuse_crop_prereg.md): frames [{'name', 'out' (crop run), 'full' (full-frame run), 'target', 'hole'}].
    delta_db = mean over frames with hole px of hole_psnr(out) - hole_psnr(full); only hole px enter. Frames without holes are skipped."""
    rows = []
    for f in frames:
        h = np.asarray(f["hole"], bool)
        if not h.any():
            continue
        a, b = hole_psnr(f["out"], f["target"], h), hole_psnr(f["full"], f["target"], h)
        rows.append({"name": f.get("name"), "crop_db": a, "full_db": b, "delta_db": a - b})
    if not rows:
        return {"n": 0, "delta_db": None, "per_frame": []}
    d = [r["delta_db"] for r in rows]
    return {"n": len(rows), "delta_db": float(np.mean(d)), "min_delta_db": float(min(d)), "per_frame": rows}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def judge_holes(frames: list[dict], baseline: dict | None, prefix: dict | None) -> dict:
    """frames: [{'name', 'out', 'rv', 'hole' (bool HxW), 'target'}] of the judged run. baseline / prefix: {name: out} or None (missing -> NOT JUDGED).

    Returns {'verdict': PASS|FAIL|NOT JUDGED, 'checks': {...}, ...}. Verdict is PASS only if HQ1-HQ4 all pass.
    """
    rows, skipped = [], 0
    for f in frames:
        h = f["hole"]
        if not h.any():
            skipped += 1
            continue
        row = {"name": f["name"], "hole_px": int(h.sum()), "hole_psnr": hole_psnr(f["out"], f["target"], h), "hole_mad": hole_mad(f["out"], f["target"], h),
               "hole_changed": hole_changed(f["out"], f["rv"], h), "raw_psnr": hole_psnr(f["rv"], f["target"], h)}
        if baseline is not None and f["name"] in baseline:
            row["baseline_psnr"] = hole_psnr(baseline[f["name"]], f["target"], h)
        if prefix is not None and f["name"] in prefix:
            row["holes_equal_prefix"] = bool(np.array_equal(f["out"][h], prefix[f["name"]][h]))
        rows.append(row)
    checks: dict = {}
    if not rows:
        return {"verdict": "NOT JUDGED", "reason": "no frame has hole pixels", "frames_with_holes": 0, "frames_without_holes": skipped}
    frac = float(np.mean([r["hole_changed"] >= HQ1_CHANGED for r in rows]))
    checks["HQ1"] = {"value": round(frac, 4), "bar": f">= {HQ1_FRAME_FRAC} of frames with hole_changed >= {HQ1_CHANGED}", "result": "PASS" if frac >= HQ1_FRAME_FRAC else "FAIL"}
    m_sdxs, m_raw = _mean([r["hole_psnr"] for r in rows]), _mean([r["raw_psnr"] for r in rows])
    if baseline is None or not all("baseline_psnr" in r for r in rows):
        checks["HQ2"] = {"result": "NOT JUDGED", "reason": "baseline outputs missing"}
    else:
        m_b = _mean([r["baseline_psnr"] for r in rows])
        checks["HQ2"] = {"sdxs_db": round(m_sdxs, 3), "baseline_db": round(m_b, 3), "bar": f"sdxs >= baseline - {HQ2_MARGIN_DB} dB",
                         "result": "PASS" if m_sdxs >= m_b - HQ2_MARGIN_DB else "FAIL"}
    checks["HQ3"] = {"sdxs_db": round(m_sdxs, 3), "raw_rv_db": round(m_raw, 3), "bar": "sdxs >= raw rv", "result": "PASS" if m_sdxs >= m_raw else "FAIL"}
    if prefix is None or not all("holes_equal_prefix" in r for r in rows):
        checks["HQ4"] = {"result": "NOT JUDGED", "reason": "pre-fix outputs missing"}
    else:
        n_eq = sum(r["holes_equal_prefix"] for r in rows)
        checks["HQ4"] = {"equal_frames": n_eq, "frames": len(rows), "result": "PASS" if n_eq == len(rows) else "FAIL"}
    res = [c["result"] for c in checks.values()]
    verdict = "FAIL" if "FAIL" in res else ("NOT JUDGED" if "NOT JUDGED" in res else "PASS")
    return {"verdict": verdict, "checks": checks, "frames_with_holes": len(rows), "frames_without_holes": skipped,
            "hole_mad_mean": round(_mean([r["hole_mad"] for r in rows]), 3), "per_frame": rows,
            "note": "val = clip015: indicative only"}
