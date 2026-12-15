#!/usr/bin/env python3
"""Judge a memory-fill export per docs/rv_diff_cond_prereg_amend1.md (M1 coverage bar, M2 flag-off identity, M3-M6 numbers).

  python scripts/rv_diff_cond_coverage.py --on CACHE_ON --off CACHE_OFF_RERUN --old CACHE_D82CD04 --out R.json [--csv trace.csv]

Reads only the exported npz files + export_run.json (no clip data). M1: per pair cov = count(depth > 0) / (size*size); statistic =
np.median over the 80 clip015 pairs (every pair of the val split), bar 0.40, flag-ON export. The same statistic on the flag-OFF re-run
and on the old cache is the "before". Nothing here changes a cache.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

BAR = 0.40
KEYS = ("depth", "bev", "geo")


def load_cov(cache: Path):
    man = json.loads((cache / "manifest.json").read_text())
    out = {}
    for e in man["files"]:
        z = np.load(cache / e["file"], allow_pickle=False)
        d = z["depth"].astype(np.float32)
        meta = json.loads(str(z["meta"]))
        out[e["file"]] = {"cov": float((d > 0).mean()), "clip": meta["clip"], "cam": meta["cam"], "row": meta["row"], "split": meta["split"],
                          "range_ok": bool(np.all((d == 0) | ((d >= 0.5) & (d <= 200)))), "meta": meta}
    return man, out


def stats(xs):
    if not xs:
        return None
    a = np.asarray(xs, np.float64)
    q = np.percentile(a, [0, 10, 25, 50, 75, 90, 100])
    return {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean()), "min": float(q[0]), "p10": float(q[1]), "p25": float(q[2]),
            "p75": float(q[4]), "p90": float(q[5]), "max": float(q[6])}


def by_group(cov):
    g = {}
    for f, c in cov.items():
        g.setdefault(("clip", c["clip"]), []).append(c["cov"])
        g.setdefault(("cam", f"{c['clip']}:{c['cam']}"), []).append(c["cov"])
    return {f"{k[0]}:{k[1]}": stats(v) for k, v in sorted(g.items())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True)
    ap.add_argument("--off", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    on, off, old = Path(a.on), Path(a.off), Path(a.old)
    man_on, c_on = load_cov(on)
    man_off, c_off = load_cov(off)
    man_old, c_old = load_cov(old)
    run_on = json.loads((on / "export_run.json").read_text())
    trace = {r["pair"]: r for r in run_on["per_pair"]}
    sel = lambda cov, clip: {f: c for f, c in cov.items() if c["clip"] == clip}  # noqa: E731
    res = {"bar": BAR, "n_on": len(c_on), "n_off": len(c_off), "n_old": len(c_old), "head_on": man_on["head"], "head_off": man_off["head"]}
    # M1
    m1 = {}
    for clip in sorted({c["clip"] for c in c_on.values()}):
        xs = [c["cov"] for c in sel(c_on, clip).values()]
        ys = [c["cov"] for c in sel(c_off, clip).values()]
        zs = [c["cov"] for c in sel(c_old, clip).values()]
        m1[clip] = {"on": stats(xs), "off_rerun": stats(ys), "old_cache": stats(zs)}
    res["M1"] = m1
    c15 = m1.get("clip015", {}).get("on")
    res["M1_verdict"] = None if c15 is None else {"clip015_median_on": c15["median"], "n": c15["n"], "bar": BAR,
                                                  "result": "PASS" if (c15["n"] == 80 and c15["median"] >= BAR) else "MISS"}
    res["coverage_by_group_on"] = by_group(c_on)
    res["coverage_by_group_off"] = by_group(c_off)
    # trace: where depth comes from (px share of the whole 256x256 grid, per clip)
    tr = {}
    for clip in sorted({c["clip"] for c in c_on.values()}):
        rows = [trace[f] for f, c in c_on.items() if c["clip"] == clip and f in trace]
        tot = [r["px_cam"] + r["px_fill"] + r["px_mem"] + r["px_none"] for r in rows]
        tr[clip] = {k: stats([r[k] / t for r, t in zip(rows, tot)]) for k in ("px_cam", "px_fill", "px_mem", "px_none")}
        tr[clip]["mem_ticks_ingested_median"] = float(np.median([r["mem_ticks_ingested"] for r in rows]))
        tr[clip]["mem_voxels_median"] = float(np.median([r["mem_voxels"] for r in rows]))
    res["trace_share_of_pixels"] = tr
    # M2: flag-off re-run arrays == the d82cd04 cache arrays, every pair
    same, diff = 0, []
    for f in c_old:
        if f not in c_off:
            diff.append(f)
            continue
        z0, z1 = np.load(old / f, allow_pickle=False), np.load(off / f, allow_pickle=False)
        if all(z0[k].tobytes() == z1[k].tobytes() for k in KEYS):
            same += 1
        else:
            diff.append(f)
    res["M2"] = {"pairs": len(c_old), "byte_identical": same, "different": diff[:10], "result": "PASS" if same == len(c_old) == len(c_off) else "FAIL"}
    # M3 / M4 / M5 / M6
    res["M3"] = {"range_fail_files": sum(not c["range_ok"] for c in c_on.values()),
                 "pairs_with_memory_px": sum(1 for r in trace.values() if r["px_mem"] > 0), "px_mem_total": int(sum(r["px_mem"] for r in trace.values()))}
    res["M4"] = {"mem_dynamic_label_pts_total": int(sum(r["mem_dynamic_label_pts"] for r in trace.values())),
                 "mem_in_dynamic_3x3_pts_total": int(sum(r["mem_in_dynamic_3x3_pts"] for r in trace.values())),
                 "note": "clip015 sem is all zeros: no point is ever dynamic there, so only clip000 exercises the rule on real data"}
    res["M5"] = {"source_mismatch": run_on["source_mismatch"], "target_cam_in_source_cams": sum(c["cam"] in c["meta"]["source_cams"] for c in c_on.values())}
    res["M6"] = {"peak_rss_mb": run_on["peak_rss_mb"], "rss_bar_mb": 3072, "wall_s": run_on["wall_s"],
                 "s_per_pair_median": float(np.median([r["s"] for r in run_on["per_pair"]])), "load1_median": float(np.median([r["load1"] for r in run_on["per_pair"]]))}
    res["pairs_hit_bar_clip015"] = sum(1 for c in sel(c_on, "clip015").values() if c["cov"] >= BAR)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair", "clip", "cam", "row", "cov_on", "cov_off", "px_cam", "px_fill", "px_mem", "px_none", "mem_ticks", "mem_voxels", "s", "rss_mb", "load1"])
            for f, c in sorted(c_on.items()):
                r = trace.get(f, {})
                w.writerow([f, c["clip"], c["cam"], c["row"], round(c["cov"], 5), round(c_off.get(f, {}).get("cov", float("nan")), 5), r.get("px_cam"),
                            r.get("px_fill"), r.get("px_mem"), r.get("px_none"), r.get("mem_ticks_ingested"), r.get("mem_voxels"), r.get("s"),
                            r.get("rss_mb"), r.get("load1")])
    print(json.dumps({k: res[k] for k in ("M1_verdict", "M2", "M3", "M4", "M5", "M6", "pairs_hit_bar_clip015")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
