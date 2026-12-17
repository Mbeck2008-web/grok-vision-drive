#!/usr/bin/env python3
"""Verdicts for docs/rv_diffuse_crop_prereg.md (+ its 11:28 AM CT amendment) from saved runs; no re-measurement.

  python scripts/rv_diffuse_crop_verdict.py RUNROOT      # RUNROOT holds a1 a2 (old aaa1a13, crop off) b1 b2 (new, crop on) f (new, --crop-holes off)

Rules (amendment): a bar whose input run had a smoother fallback (exception / timeout / rss) or has no recorded call status is NOT JUDGED, never PASS / MISS.
The old runs (a1, a2: aaa1a13) predate the #361 fallback wrapper and are exempt. C1 is VACUOUS (both runs apply the same hard lock). LAT1 / W3 are
RUNNER-PATH numbers: the in-game (hook) latency AC stays UNMET until the hook calls smooth_crops (#366 after #362 is GREEN).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd.rv_diffuse import holemetrics as HM  # noqa: E402
from gvd.rv_diffuse.lock import drawn_mask, hole_mask  # noqa: E402
from rv_diffuse_judge import fallback_gate  # noqa: E402


def _gate_text(names, gates):
    bad = [f"{n}: {gates[n]['why']}" for n in names if gates[n]["state"] != "ok"]
    return "; ".join(bad)


def verdicts(Q, expected_n: int = 80) -> dict:
    Q = Path(Q)
    rep = {k: json.loads((Q / k / "report.json").read_text()) for k in ("a1", "a2", "b1", "b2", "f")}
    gates = {k: fallback_gate(rep[k]) for k in ("b1", "b2", "f")}
    L: list[str] = []
    for k, r in rep.items():
        g = gates.get(k)
        fb = "old code, no fallback wrapper (exempt)" if g is None else f"fallback_calls={r.get('fallback_calls')} frames={r.get('fallback_frames')} unavailable={r.get('status_unavailable_calls')} state={g['state']}"
        L.append(f"{k}: n={r['n']} p50={r['p50_s']} p95={r['p95_s']} max={r['max_s']} cpu_p50={r['cpu_p50_s']} load {r['load_start']} -> {r['load_end']} "
                 f"crop_modes={r.get('crop_modes')} area_p50={r.get('crop_area_frac_p50')} | {fb}")
    tmo = {k: rep[k].get("timeout_s", "unrecorded") for k in ("b1", "b2", "f")}
    if len(set(map(str, tmo.values()))) == 1:
        t = next(iter(tmo.values()))
        meaning = {"none": "no timeout: slow CPU frames are measured, a timeout fallback cannot occur",
                   "default": f"default fallback timeout ACTIVE ({rep['b1'].get('timeout_s_effective')} s): a frame over it is rv unchanged and its bars are NOT JUDGED"}.get(str(t), "explicit timeout")
        L.append(f"timeout_s: {t} for b1 b2 f -- {meaning}")
    else:
        L.append(f"timeout_s: MIXED {tmo} (b1 b2 f)")
    res: dict = {}
    A = rep["a1"]["per_frame_s"] + rep["a2"]["per_frame_s"]
    B = rep["b1"]["per_frame_s"] + rep["b2"]["per_frame_s"]
    pa, pb = float(np.percentile(A, 50)), float(np.percentile(B, 50))
    ratio = pb / pa
    L.append(f"per-pair p50 ratio B1/A1 {rep['b1']['p50_s'] / rep['a1']['p50_s']:.3f}x  B2/A2 {rep['b2']['p50_s'] / rep['a2']['p50_s']:.3f}x  F/A pooled {rep['f']['p50_s'] / pa:.3f}x")
    gb = _gate_text(("b1", "b2"), gates)
    res["LAT1"] = "NOT JUDGED" if gb else ("PASS" if ratio <= 1.25 else "UNMET AC")
    L.append(f"LAT1 [runner path only; in-game hook latency AC stays UNMET until the hook calls smooth_crops] pooled 512 p50 ratio new/old = {pb:.3f}/{pa:.3f} = {ratio:.3f}x "
             f"(bar <= 1.25x): {res['LAT1']}" + (f" -- fallback rule: {gb}" if gb else ""))
    w3 = [rep["b1"]["p95_s"], rep["b2"]["p95_s"]]
    res["W3"] = "NOT JUDGED" if gb else ("PASS" if max(w3) <= 40 else "MISS")
    L.append(f"W3 [runner path only] 512 p95 B1 {w3[0]} s, B2 {w3[1]} s (bar each <= 40 s): {res['W3']}" + (f" -- fallback rule: {gb}" if gb else ""))
    c1, frames, nfr = True, [], 0
    for fb in sorted((Q / "b1").glob("*.npz")):
        b, f = np.load(fb), np.load(Q / "f" / fb.name)
        lay = b["layer"] if "layer" in b.files else None
        lk = drawn_mask(valid=b["valid"], layer=lay)
        c1 &= bool(np.array_equal(b["out"][lk], f["out"][lk]) and np.array_equal(b["out"][lk], b["rv"][lk]))
        frames.append({"name": fb.stem, "out": b["out"], "full": f["out"], "target": b["target"], "hole": hole_mask(layer=lay, valid=b["valid"])})
        nfr += 1
    res["C1"] = ("VACUOUS" if c1 else "FAIL") if nfr == expected_n else "NOT JUDGED"
    L.append(f"C1 VACUOUS: locked px {{1,3,4}} crop == full-frame lock output (== rv) on {nfr} frames: {'equal' if c1 else 'NOT EQUAL (lock broken)'}; "
             f"both runs apply the same hard lock so equality holds by construction and C1 can never FAIL (like K1): not evidence of quality"
             + ("" if nfr == expected_n else f" [frames {nfr} != expected {expected_n}: NOT JUDGED]"))
    gc = _gate_text(("b1", "f"), gates)
    d = HM.hole_psnr_delta(frames)
    no_hole = sum(1 for fr in frames if not fr["hole"].any())
    if d["delta_db"] is None:  # no frame has {0,2} px: nothing to compare (Skeptic 1f5fea0 nit 4)
        res["C2"] = "NOT JUDGED"
        L.append(f"C2 hole PSNR delta (layers 0,2 only): NOT JUDGED -- no frame has {{0,2}} px ({no_hole} frames without {{0,2}} px, {nfr} frames read)")
    else:
        res["C2"] = "NOT JUDGED" if gc else ("PASS" if d["delta_db"] >= -0.2 else "MISS")
        L.append(f"C2 hole PSNR delta (layers 0,2 only) crop - full = {d['delta_db']:.4f} dB over {d['n']} frames ({no_hole} frames without {{0,2}} px skipped), worst frame "
                 f"{d['min_delta_db']:.4f} dB (bar >= -0.2 dB): {res['C2']}" + (f" -- fallback rule: the reference or the crop run was not model output: {gc}" if gc else ""))
    l5 = rep["b1"].get("layer5") or {}
    L.append(f"layer 5 left at rv outside every crop (b1, report only; intended scope cut, GVD 11:28 AM CT): {l5.get('outside_crops_px')} of {l5.get('px')} px = {l5.get('outside_crops_frac')}")
    nh = (rep["b1"].get("frames_no_hole") or {})
    L.append(f"frames without {{0,2}} px (b1; counted and named, V5/hole bars use the other {nh.get('v5_frames')}): {nh.get('count')} {nh.get('names')}")
    res["lines"] = L
    return res


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1:
        print(__doc__)
        return 2
    print("\n".join(verdicts(a[0])["lines"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
