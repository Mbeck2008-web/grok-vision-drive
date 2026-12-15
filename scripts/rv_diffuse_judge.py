#!/usr/bin/env python3
"""Judge a zero-shot output dir against the pre-registered bars and print PASS/FAIL. Exit 0 only if every judged bar passes.

  python scripts/rv_diffuse_judge.py --out <sdxs dir> --baseline <baseline_cv dir> --prefix <pre-fix sdxs dir> [--crop 256|512] [--old-p50 S --old-p95 S]

Drawn-pixel bars V1-V4 (docs/rv_diffuse_lock_prereg.md) are computed and printed but labelled VACUOUS in hard mode (drawn px are restored to rv).
Hole-only bars HQ1-HQ4 (docs/rv_diffuse_hole_prereg.md) are the quality verdict. Latency/RSS bars: W1-W4 (weights prereg) and V6 (lock prereg, p50 ratio
<= 1.25x the old run). A missing reference or an unjudged bar is NOT JUDGED and exits nonzero. Writes judge.json next to report.json.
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
from gvd.rv_diffuse import lockmetrics as LM  # noqa: E402

OLD = {256: {"p50": 0.5744, "p95": 2.7506}, 512: {"p50": 1.9761, "p95": 2.2348}}  # aaa1a13 zero-shot, same val_snapshot
V6_RATIO = 1.25
W_P95 = {256: 10.0, 512: 40.0}
RSS_MAX_MB = 6 * 1024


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
    # drawn-pixel regression guards (vacuous in hard mode)
    v = {"V1": 0, "V2": 0, "V4": 0}
    for name, d in cur.items():
        L = d["valid"] > 0
        r = LM.report(d["out"], d["rv"], L)
        v["V1"] += LM.meets_v1(r)
        v["V2"] += LM.meets_v2(r)
        v["V4"] += bool(r["exact"])
    n = len(cur)
    res["drawn_px"] = {k: f"{c}/{n}" for k, c in v.items()}
    res["drawn_px"]["label"] = "VACUOUS in hard mode (drawn px restored to rv by construction); regression guard only" if rep.get("lock") == "hard" else "lock is not hard"
    res["drawn_px"]["result"] = "PASS" if all(c == n for c in v.values()) else "FAIL"
    # holes
    base = {k: d["out"] for k, d in load_dir(Path(baseline_dir)).items()} if baseline_dir else None
    pre = {k: d["out"] for k, d in load_dir(Path(prefix_dir)).items()} if prefix_dir else None
    frames = [{"name": k, "out": d["out"], "rv": d["rv"], "valid": d["valid"], "target": d["target"]} for k, d in cur.items()]
    res["holes"] = HM.judge_holes(frames, base, pre)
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
    else:
        lat["V6_p50_ratio"] = {"result": "NOT JUDGED"}
    lat["load"] = [rep.get("load_start"), rep.get("load_end")]
    res["latency"] = lat
    allr = [res["drawn_px"]["result"], res["holes"]["verdict"]] + [x["result"] for x in lat.values() if isinstance(x, dict)]
    res["verdict"] = "FAIL" if "FAIL" in allr else ("NOT JUDGED" if "NOT JUDGED" in allr else "PASS")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--old-p50", type=float, default=None)
    a = ap.parse_args(argv)
    r = judge(a.out, a.baseline, a.prefix, a.old_p50)
    (Path(a.out) / "judge.json").write_text(json.dumps(r, indent=1))
    print(f"drawn px (V1/V2/V4): {r['drawn_px']}")
    for k, c in r["holes"].get("checks", {}).items():
        print(f"{k}: {c}")
    print(f"holes verdict: {r['holes']['verdict']} (frames with holes {r['holes'].get('frames_with_holes')})")
    for k, c in r["latency"].items():
        print(f"{k}: {c}")
    print(f"JUDGE {r['verdict']} ({a.out})")
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
