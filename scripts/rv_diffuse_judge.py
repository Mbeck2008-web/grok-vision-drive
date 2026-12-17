#!/usr/bin/env python3
"""Judge a zero-shot output dir against the pre-registered bars and print PASS/FAIL. Exit 0 only if every judged bar passes.

  python scripts/rv_diffuse_judge.py --out <sdxs dir> --baseline <baseline_cv dir> --prefix <pre-fix sdxs dir> [--old-p50 S]

The crop (256|512) is read from report.json. Locked-pixel bars K1 (layers {1,3,4}, docs/rv_diffuse_lock134_prereg.md) are computed but labelled VACUOUS
in hard mode (locked px are restored to rv). Hole bars HQ1'-HQ3' (layers {0,2}) are the quality verdict; HQ4' (holes vs the pre-fix output) is REPORTED, not a gate
(GVD 10:26 AM CT), but a missing pre-fix dir makes it NOT JUDGED. Latency/RSS bars: W1-W4 (weights prereg) and V6 (p50 ratio <= 1.25x the old run).
A missing reference or an unjudged bar is NOT JUDGED and exits nonzero. Writes judge.json next to report.json. A non-PASS run prints only the bars
that are not met (no per-bar PASS lines under a FAIL / NOT JUDGED verdict).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gvd.rv_diffuse import holemetrics as HM  # noqa: E402
from gvd.rv_diffuse import lock as LK  # noqa: E402
from gvd.rv_diffuse import lockmetrics as LM  # noqa: E402

OLD = {256: {"p50": 0.5744, "p95": 2.7506}, 512: {"p50": 1.9761, "p95": 2.2348}}  # aaa1a13 zero-shot, same val_snapshot
V6_RATIO = 1.25
W_P95 = {256: 10.0, 512: 40.0}
RSS_MAX_MB = 6 * 1024


def fallback_gate(rep: dict) -> dict:
    """Did the model really produce this run's output? (#361 smooth() returns rv UNCHANGED on exception / timeout / rss; Skeptic e01d919 finding 4.)
    state: ok (status recorded, no fallback) | fallback (>= 1 call fell back) | unrecorded (no status in report.json, or a smoother that offers none).
    The baseline backend runs no model and is exempt. A bar whose input is not 'ok' is NOT JUDGED, never PASS / FAIL."""
    if rep.get("backend") == "baseline":
        return {"state": "ok", "why": "baseline backend: no model call"}
    if "fallback_calls" not in rep or "status_unavailable_calls" not in rep:
        return {"state": "unrecorded", "why": "report.json has no per-call fallback status (run predates status recording)"}
    info = {"fallback_calls": rep["fallback_calls"], "fallback_frames": rep.get("fallback_frames"), "by_reason": rep.get("fallback_by_reason"),
            "status_unavailable_calls": rep["status_unavailable_calls"], "timeout_s": rep.get("timeout_s")}
    if rep["fallback_calls"]:
        return {"state": "fallback", "why": f"{rep['fallback_calls']} smoother call(s) in {rep.get('fallback_frames')} frame(s) fell back to rv unchanged {rep.get('fallback_by_reason')}", **info}
    if rep["status_unavailable_calls"]:
        return {"state": "unrecorded", "why": f"{rep['status_unavailable_calls']} call(s) returned no status (cannot show there was no fallback)", **info}
    return {"state": "ok", "why": "status recorded for every call, no fallback", **info}


def load_dir(d: Path) -> dict:
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        out[f.stem] = dict(np.load(f, allow_pickle=True))
    return out


def judge(out_dir, baseline_dir=None, prefix_dir=None, old_p50=None, old_p95=None) -> dict:
    out_dir = Path(out_dir)
    rep = json.loads((out_dir / "report.json").read_text())
    cur = load_dir(out_dir)
    crop = int(rep["crop"])
    res: dict = {"out": str(out_dir), "crop": crop, "n": len(cur), "lock": rep.get("lock"), "drawn_px": {}, "latency": {}}
    # masks: GVD ruling 9:24 AM CT -> locked = layers {1,3,4}, hole region = layers {0,2}, shadow = layer 5 reported separately
    has_layer = bool(cur) and all("layer" in d for d in cur.values())
    res["mask_source"] = "layer codes (locked {1,3,4}, holes {0,2})" if has_layer else "FALLBACK valid (outputs have no layer codes): locked valid>0, holes valid==0"
    # locked-pixel bars K1 (docs/rv_diffuse_lock134_prereg.md): regression guard, vacuous in hard mode (restored by construction)
    v = {"V1": 0, "V2": 0, "V4": 0}
    locked_frac = []
    for name, d in cur.items():
        L = LK.drawn_mask(layer=d["layer"]) if has_layer else LK.drawn_mask(valid=d["valid"])
        locked_frac.append(float(L.mean()))
        r = LM.report(d["out"], d["rv"], L)
        v["V1"] += LM.meets_v1(r)
        v["V2"] += LM.meets_v2(r)
        v["V4"] += bool(r["exact"])
    n = len(cur)
    res["drawn_px"] = {k: f"{c}/{n}" for k, c in v.items()}
    res["drawn_px"]["locked_frac_mean"] = round(float(np.mean(locked_frac)), 4) if locked_frac else None
    res["drawn_px"]["label"] = "K1 regression guard; VACUOUS in hard mode (locked px restored to rv by construction)" if rep.get("lock") == "hard" else "lock is not hard"
    res["drawn_px"]["result"] = "PASS" if n and all(c == n for c in v.values()) else "FAIL"
    # holes = layers {0,2} (HQ1'-HQ3' prereg bars; HQ4' reported only)
    base = {k: d["out"] for k, d in load_dir(Path(baseline_dir)).items()} if baseline_dir else None
    pre = {k: d["out"] for k, d in load_dir(Path(prefix_dir)).items()} if prefix_dir else None
    frames = [{"name": k, "out": d["out"], "rv": d["rv"], "target": d["target"],
               "hole": LK.hole_mask(layer=d["layer"]) if has_layer else LK.hole_mask(valid=d["valid"])} for k, d in cur.items()]
    hres = HM.judge_holes(frames, base, pre)
    chk = hres.get("checks", {})
    if "HQ4" in chk:
        eq = dict(chk.pop("HQ4"))
        if eq["result"] != "NOT JUDGED":  # a missing pre-fix dir stays NOT JUDGED (GVD 10:26 AM CT); present -> report only, not a gate
            eq["result"] = "REPORTED"
            eq["note"] = "HQ4': layer 2 was locked before the {1,3,4} ruling, so holes differ from pre-fix by design; reported, not a gate (GVD 10:26 AM CT)"
        chk["HQ4'"] = eq
    if chk:
        rr = [c["result"] for c in chk.values() if c["result"] != "REPORTED"]
        hres["verdict"] = "FAIL" if "FAIL" in rr else ("NOT JUDGED" if "NOT JUDGED" in rr else "PASS")
    fills = [r["hole_changed"] for r in hres.get("per_frame", []) if r.get("hole_changed") is not None]
    hres["fill_fraction_mean"] = round(float(np.mean(fills)), 4) if fills else None
    hres["hole_px_frac_mean"] = round(float(np.mean([r["hole_px"] / cur[r["name"]]["rv"].shape[0] / cur[r["name"]]["rv"].shape[1] for r in hres.get("per_frame", [])])), 4) if hres.get("per_frame") else None
    hres["mask"] = "layers {0,2}" if has_layer else "valid == 0 (fallback)"
    res["holes"] = hres
    # shadow (layer 5): reported separately, no bar
    if has_layer:
        sh = []
        for d in cur.values():
            m = d["layer"] == 5
            if m.any():
                ps = HM.hole_psnr(d["out"], d["target"], m)
                sh.append({"changed": HM.hole_changed(d["out"], d["rv"], m), "psnr": ps, "frac": float(m.mean())})
        res["shadow_layer5"] = {"frames": len(sh), "px_frac_mean": round(float(np.mean([x["frac"] for x in sh])), 4) if sh else None,
                                "changed_mean": round(float(np.mean([x["changed"] for x in sh])), 4) if sh else None,
                                "psnr_mean": round(float(np.mean([x["psnr"] for x in sh if x["psnr"] is not None])), 3) if sh else None, "bar": "none (report only)"}
    # latency / RSS
    lat = {}
    p95_bar = W_P95.get(crop)
    lat["W_p95"] = {"value": rep["p95_s"], "bar": p95_bar, "result": ("PASS" if rep["p95_s"] <= p95_bar else "FAIL") if p95_bar else "NOT JUDGED"}
    if crop == 256:
        lat["W1_p50"] = {"value": rep["p50_s"], "bar": 10.0, "result": "PASS" if rep["p50_s"] <= 10.0 else "FAIL"}
    lat["RSS"] = {"value": rep["peak_rss_mb"], "bar_mb": RSS_MAX_MB, "result": "PASS" if (rep["peak_rss_mb"] or 1e9) <= RSS_MAX_MB else "FAIL"}
    o50 = old_p50 if old_p50 is not None else OLD.get(crop, {}).get("p50")
    if o50:
        ratio = rep["p50_s"] / o50
        lat["V6_p50_ratio"] = {"value": round(ratio, 3), "bar": V6_RATIO, "old_p50": o50, "result": "PASS" if ratio <= V6_RATIO else "FAIL"}
        if ratio > V6_RATIO:
            lat["V6_p50_ratio"]["note"] = f"UNMET AC: p50 ratio {ratio:.3f}x > {V6_RATIO}x"
    else:
        lat["V6_p50_ratio"] = {"result": "NOT JUDGED"}
    for k, c in lat.items():
        if isinstance(c, dict) and c.get("result") == "FAIL":
            c.setdefault("note", f"MISS: {k} {c.get('value')} fails bar {c.get('bar', c.get('bar_mb'))}")
    lat["load"] = [rep.get("load_start"), rep.get("load_end")]
    # fallback rule (GVD 11:28 AM CT): bars whose input is rv-unchanged fallback output, or has no recorded status, are NOT JUDGED
    gate = fallback_gate(rep)
    res["fallback"] = gate
    if gate["state"] != "ok":
        note = f"NOT JUDGED: {gate['why']}"
        for k, c in res["holes"].get("checks", {}).items():
            if c.get("result") != "REPORTED":
                c["result_before_fallback_rule"], c["result"], c["note"] = c.get("result"), "NOT JUDGED", note
        if res["holes"].get("checks"):
            res["holes"]["verdict"] = "NOT JUDGED"
        for k in ("W_p95", "W1_p50", "V6_p50_ratio"):
            if k in lat:
                lat[k]["result_before_fallback_rule"], lat[k]["result"], lat[k]["note"] = lat[k].get("result"), "NOT JUDGED", note
    res["latency"] = lat
    allr = [res["drawn_px"]["result"], res["holes"]["verdict"]] + [x["result"] for x in lat.values() if isinstance(x, dict)]
    res["verdict"] = "FAIL" if "FAIL" in allr else ("NOT JUDGED" if "NOT JUDGED" in allr else "PASS")
    return res


def render_lines(r: dict, out: str) -> list[str]:
    """Console report. Under PASS: every bar. Under FAIL / NOT JUDGED: only the bars that are not met, plus a count of the met ones (no PASS lines,
    no per-bar green words next to a failing run); the full detail is always in judge.json."""
    ok = r["verdict"] == "PASS"
    lines = [f"masks: {r['mask_source']}"]
    dp = r["drawn_px"]
    k1 = dp.get("result")
    if k1 == "PASS":
        lines.append(f"K1 locked px V1/V2/V4 {dp['V1']} {dp['V2']} {dp['V4']} (locked frac {dp.get('locked_frac_mean')}): {dp['label']}")
    else:  # a failing / unjudged K1 is named like every other unmet bar (Skeptic afbccad #3); no per-check PASS words next to it
        lines.append(f"{'MISS' if k1 == 'FAIL' else k1} K1 locked px {{1,3,4}}: {k1} (locked frac {dp.get('locked_frac_mean')}; per-check detail in judge.json)")
    bars = {**{k: c for k, c in r["holes"].get("checks", {}).items()}, **{k: c for k, c in r["latency"].items() if isinstance(c, dict)}}
    met = 0
    for k, c in bars.items():
        res = c.get("result")
        if res == "PASS":
            met += 1
            if ok:
                lines.append(f"{k}: {c}")
        elif res is not None:
            tag = "UNMET AC" if k == "V6_p50_ratio" and res == "FAIL" else ("MISS" if res == "FAIL" else res)
            lines.append(f"{tag} {k}: {c}")
    if not ok:
        lines.append(f"bars met: {met} (detail in judge.json)")
    fb = r.get("fallback") or {}
    if fb.get("state") not in (None, "ok"):
        lines.append(f"NOT JUDGED fallback rule: {fb['why']} (state {fb['state']}, timeout_s {fb.get('timeout_s')}); hole and latency bars above are NOT JUDGED")
    elif fb:
        lines.append(f"fallback status: {fb['why']} (timeout_s {fb.get('timeout_s')})")
    lines.append(f"holes: {r['holes']['verdict'] if ok else 'see bars above'} (frames with holes {r['holes'].get('frames_with_holes')}, fill {r['holes'].get('fill_fraction_mean')}, hole px {r['holes'].get('hole_px_frac_mean')})")
    if "shadow_layer5" in r:
        lines.append(f"shadow layer 5 (report only): {r['shadow_layer5']}")
    lines.append(f"load {r['latency'].get('load')}")
    lines.append(f"JUDGE {r['verdict']} ({out})")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--old-p50", type=float, default=None)
    a = ap.parse_args(argv)
    r = judge(a.out, a.baseline, a.prefix, a.old_p50)
    (Path(a.out) / "judge.json").write_text(json.dumps(r, indent=1))
    print("\n".join(render_lines(r, a.out)))
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
