#!/usr/bin/env python3
"""Judge a memory-fill export per docs/rv_diff_cond_prereg_amend1.md (+ amend2): M1 coverage bar, M2 flag-off identity, M3-M6 numbers.

  python scripts/rv_diff_cond_coverage.py --on CACHE[,CACHE2] --off CACHE_OFF_RERUN --old CACHE_D82CD04 --out R.json [--csv trace.csv]
      [--allow-holdout]

Reads only the exported npz files + export_run.json (no clip data, no GT). M1: per pair cov = count(depth > 0) / (size*size); statistic =
np.median over the 80 clip015 pairs (every pair of the val split), bar 0.40, flag-ON export. The same statistic on the flag-OFF re-run and
on the old cache is the "before". M1 is INDICATIVE (clip015 is the tuned-on clip, the v2 holdout is empty). --on may list several cache dirs
(e.g. one per clip); their manifests / run logs are merged.
Prints PASS / FAIL per item. Exit codes: 0 all PASS, 1 any FAIL (M1 miss, M2 fail, M3-M6), 2 refused (holdout files without
--allow-holdout), 3 not judged (the 80 clip015 pairs are not all there). Nothing here changes a cache.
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
RSS_BAR_MB = 3072
LABEL = "INDICATIVE (clip015 is the tuned-on clip; v2 holdout is empty)"


def is_holdout(rel: str, meta: dict | None = None) -> bool:
    return str(rel).split("/")[0] == "holdout" or bool(meta and meta.get("split") == "holdout")


def load_cov(caches, allow_holdout: bool = False):
    """(merged manifest, {file: info}, merged export_run) over one or more cache dirs; refuses holdout files first."""
    caches = [Path(c) for c in caches]
    files, out, runs = [], {}, []
    for cache in caches:
        man = json.loads((cache / "manifest.json").read_text())
        ho = [e["file"] for e in man["files"] if is_holdout(e["file"])]
        if ho and not allow_holdout:
            print(f"refused: {len(ho)} holdout file(s) in {cache} (e.g. {ho[0]}); pass --allow-holdout", file=sys.stderr)
            raise SystemExit(2)
        for e in man["files"]:
            z = np.load(cache / e["file"], allow_pickle=False)
            d = z["depth"].astype(np.float32)
            meta = json.loads(str(z["meta"]))
            if is_holdout(e["file"], meta) and not allow_holdout:
                print(f"refused: holdout pair {e['file']}; pass --allow-holdout", file=sys.stderr)
                raise SystemExit(2)
            out[e["file"]] = {"cov": float((d > 0).mean()), "clip": meta["clip"], "cam": meta["cam"], "row": meta["row"], "split": meta["split"],
                              "range_ok": bool(np.all((d == 0) | ((d >= 0.5) & (d <= 200)))), "meta": meta, "cache": str(cache)}
            files.append(e)
        rp = cache / "export_run.json"
        if rp.exists():
            runs.append(json.loads(rp.read_text()))
    merged = {"per_pair": [r for run in runs for r in run["per_pair"]], "source_mismatch": [x for run in runs for x in run["source_mismatch"]],
              "peak_rss_mb": max((run["peak_rss_mb"] for run in runs), default=0.0), "wall_s": sum(run["wall_s"] for run in runs),
              "n_processes": len(runs)}
    return {"files": files, "head": json.loads((caches[0] / "manifest.json").read_text()).get("head")}, out, merged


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", required=True, help="flag-on cache dir(s), comma separated")
    ap.add_argument("--off", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--allow-holdout", action="store_true", help="read holdout files too (refused by default, #361 parity)")
    a = ap.parse_args(argv)
    ah = a.allow_holdout
    man_on, c_on, run_on = load_cov(a.on.split(","), ah)
    man_off, c_off, _ = load_cov([a.off], ah)
    man_old, c_old, _ = load_cov([a.old], ah)
    trace = {r["pair"]: r for r in run_on["per_pair"]}
    sel = lambda cov, clip: {f: c for f, c in cov.items() if c["clip"] == clip}  # noqa: E731
    res = {"bar": BAR, "label": LABEL, "n_on": len(c_on), "n_off": len(c_off), "n_old": len(c_old), "head_on": man_on["head"], "head_off": man_off["head"]}
    m1 = {}
    for clip in sorted({c["clip"] for c in c_on.values()}):
        m1[clip] = {"on": stats([c["cov"] for c in sel(c_on, clip).values()]), "off_rerun": stats([c["cov"] for c in sel(c_off, clip).values()]),
                    "old_cache": stats([c["cov"] for c in sel(c_old, clip).values()])}
    res["M1"] = m1
    c15 = m1.get("clip015", {}).get("on")
    if c15 is None or c15["n"] != 80:
        v1 = {"clip015_median_on": None if c15 is None else c15["median"], "n": 0 if c15 is None else c15["n"], "bar": BAR, "result": "NOT_JUDGED"}
    else:
        v1 = {"clip015_median_on": c15["median"], "n": c15["n"], "bar": BAR, "result": "PASS" if c15["median"] >= BAR else "FAIL"}
    v1["label"] = LABEL
    res["M1_verdict"] = v1
    res["coverage_by_group_on"] = by_group(c_on)
    res["coverage_by_group_off"] = by_group(c_off)
    tr = {}
    for clip in sorted({c["clip"] for c in c_on.values()}):
        rows = [trace[f] for f, c in c_on.items() if c["clip"] == clip and f in trace]
        if not rows:
            continue
        tot = [r["px_cam"] + r["px_fill"] + r["px_mem"] + r["px_none"] for r in rows]
        tr[clip] = {k: stats([r[k] / t for r, t in zip(rows, tot)]) for k in ("px_cam", "px_fill", "px_mem", "px_none")}
        if all("px_mem_shadowed" in r for r in rows):
            tr[clip]["px_mem_shadowed"] = stats([r["px_mem_shadowed"] for r in rows])
        tr[clip]["mem_ticks_ingested_median"] = float(np.median([r["mem_ticks_ingested"] for r in rows]))
        tr[clip]["mem_voxels_median"] = float(np.median([r["mem_voxels"] for r in rows]))
    res["trace_share_of_pixels"] = tr
    same, diff = 0, []
    for f in c_old:
        if f not in c_off:
            diff.append(f)
            continue
        z0, z1 = np.load(Path(c_old[f]["cache"]) / f, allow_pickle=False), np.load(Path(c_off[f]["cache"]) / f, allow_pickle=False)
        if all(z0[k].tobytes() == z1[k].tobytes() for k in KEYS):
            same += 1
        else:
            diff.append(f)
    res["M2"] = {"pairs": len(c_old), "byte_identical": same, "different": diff[:10], "result": "PASS" if same == len(c_old) == len(c_off) else "FAIL"}
    nrange = sum(not c["range_ok"] for c in c_on.values())
    res["M3"] = {"range_fail_files": nrange, "pairs_with_memory_px": sum(1 for r in trace.values() if r["px_mem"] > 0),
                 "px_mem_total": int(sum(r["px_mem"] for r in trace.values())), "result": "PASS" if nrange == 0 else "FAIL"}
    nd = int(sum(r["mem_dynamic_label_pts"] for r in trace.values()))
    n3 = int(sum(r["mem_in_dynamic_3x3_pts"] for r in trace.values()))
    res["M4"] = {"mem_dynamic_label_pts_total": nd, "mem_in_dynamic_3x3_pts_total": n3, "result": "PASS" if nd == 0 and n3 == 0 else "FAIL",
                 "note": "clip015 sem is all zeros: no point is ever dynamic there, so only clip000 exercises the rule on real data"}
    nt = sum(c["cam"] in c["meta"]["source_cams"] for c in c_on.values())
    res["M5"] = {"source_mismatch": run_on["source_mismatch"], "target_cam_in_source_cams": nt, "result": "PASS" if not run_on["source_mismatch"] and nt == 0 else "FAIL"}
    res["M6"] = {"peak_rss_mb": run_on["peak_rss_mb"], "rss_bar_mb": RSS_BAR_MB, "wall_s_sum": run_on["wall_s"], "processes": run_on["n_processes"],
                 "s_per_pair_median": float(np.median([r["s"] for r in run_on["per_pair"]])) if run_on["per_pair"] else None,
                 "load1_median": float(np.median([r["load1"] for r in run_on["per_pair"]])) if run_on["per_pair"] else None,
                 "result": "PASS" if run_on["peak_rss_mb"] <= RSS_BAR_MB else "FAIL"}
    res["pairs_hit_bar_clip015"] = sum(1 for c in sel(c_on, "clip015").values() if c["cov"] >= BAR)
    results = {k: res[k]["result"] for k in ("M2", "M3", "M4", "M5", "M6")}
    results["M1"] = v1["result"]
    code = 1 if "FAIL" in results.values() else (3 if "NOT_JUDGED" in results.values() else 0)
    res["results"] = results
    res["exit_code"] = code
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair", "clip", "cam", "row", "cov_on", "cov_off", "px_cam", "px_fill", "px_mem", "px_mem_shadowed", "px_none", "mem_ticks", "mem_voxels", "s", "rss_mb", "load1"])
            for f, c in sorted(c_on.items()):
                r = trace.get(f, {})
                w.writerow([f, c["clip"], c["cam"], c["row"], round(c["cov"], 5), round(c_off.get(f, {}).get("cov", float("nan")), 5), r.get("px_cam"),
                            r.get("px_fill"), r.get("px_mem"), r.get("px_mem_shadowed"), r.get("px_none"), r.get("mem_ticks_ingested"), r.get("mem_voxels"),
                            r.get("s"), r.get("rss_mb"), r.get("load1")])
    print(f"M1 {v1['result']} ({LABEL}): clip015 median {v1['clip015_median_on']} n={v1['n']} bar {BAR}; {res['pairs_hit_bar_clip015']} pairs >= bar")
    for k in ("M2", "M3", "M4", "M5", "M6"):
        print(f"{k} {res[k]['result']}: " + json.dumps({x: y for x, y in res[k].items() if x not in ('result', 'note')}))
    print(f"RESULT {'PASS' if code == 0 else 'FAIL' if code == 1 else 'NOT_JUDGED'} (exit {code})")
    return code


if __name__ == "__main__":
    sys.exit(main())
