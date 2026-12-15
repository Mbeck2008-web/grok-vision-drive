#!/usr/bin/env python3
"""Depth error of conditioning caches against the held-out camera's own recorded depth, on FIXED pixel sets (prereg amend2).

  python scripts/rv_diff_cond_accuracy.py --off C0 --old C1 --new C2[,C3] --pairs-dir P --clip NAME=DIR ... --out R.json [--allow-holdout]

OFF = flag-off cache, OLD = nearest-wins memory cache (20d7b68), NEW = camera-first re-export. G = GT finite and 0.5 < gt <= 200.
S_cam = G and OFF depth > 0; S_all = G and NEW depth > 0 and OLD depth > 0; S_mem = S_all minus S_cam. relerr = |d - gt| / gt, evaluated for a cache
only on pixels of the set where it has depth (the count of set pixels it lacks is reported). OFF is evaluated on S_cam only. Also: GT-valid
coverage and accuracy-qualified coverage (relerr <= 0.10) over G, depth where GT is invalid, and how many S_cam pixels NEW keeps byte-equal to OFF.
GT is read AFTER the export, from the held-out camera's own files, in this process only (nothing flows back). Holdout files are refused (exit 2)
unless --allow-holdout. Pairs whose GT cannot be read are named with the reason. Indicative only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rv_diff_cond_verify as V  # noqa: E402
import rv_far_preview as P  # noqa: E402

TOL = 0.10
SETS = ("S_cam", "S_mem", "S_all")


def load_manifest(dirs):
    files = {}
    for d in dirs:
        man = json.loads((Path(d) / "manifest.json").read_text())
        V.refuse_holdout(man, ALLOW[0])
        for e in man["files"]:
            files[e["file"]] = Path(d)
    return files


ALLOW = [False]


def med(xs):
    return float(np.median(xs)) if len(xs) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True, help="comma separated cache dirs")
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--clip", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-holdout", action="store_true")
    a = ap.parse_args(argv)
    ALLOW[0] = a.allow_holdout
    clips = dict(s.split("=", 1) for s in a.clip)
    f_off, f_old, f_new = load_manifest([a.off]), load_manifest([a.old]), load_manifest(a.new.split(","))
    loaded: dict = {}
    per = {}  # (clip, cam) -> {cache: {set: [per-pair medians]}}, plus pooled arrays
    pooled: dict = {}
    qual: dict = {}
    skipped: list = []
    keep_eq = {"equal": 0, "n": 0}
    nogt_px = {"off": 0, "old": 0, "new": 0}
    for name in sorted(f_new):
        if name not in f_off or name not in f_old:
            skipped.append({"pair": name, "reason": "missing in OFF or OLD cache"})
            continue
        zs = {k: np.load(d[name] / name, allow_pickle=False) for k, d in (("off", f_off), ("old", f_old), ("new", f_new))}
        meta = json.loads(str(zs["new"]["meta"]))
        cname, cam, row, crop, size = meta["clip"], meta["cam"], int(meta["row"]), meta["crop"], int(meta["size"])
        if cname not in loaded:
            loaded.clear()
            loaded[cname] = P.Clip(Path(clips[cname]))
        try:
            gt = V.gt_depth(loaded[cname], cam, row, crop, size)
        except V.GT_ERRORS as ex:
            skipped.append({"pair": name, "reason": f"{type(ex).__name__}: {str(ex)[:100]}"})
            continue
        d = {k: zs[k]["depth"].astype(np.float32) for k in zs}
        G = np.isfinite(gt) & (gt > 0.5) & (gt <= 200)
        if G.sum() < 50:
            skipped.append({"pair": name, "reason": f"only {int(G.sum())} GT-valid px"})
            continue
        s_cam = G & (d["off"] > 0)
        s_all = G & (d["new"] > 0) & (d["old"] > 0)
        sets = {"S_cam": s_cam, "S_all": s_all, "S_mem": s_all & ~s_cam}
        keep_eq["n"] += int(s_cam.sum())
        keep_eq["equal"] += int((s_cam & (d["new"] == d["off"])).sum())
        grp = ((cname, "all"), (cname, cam))
        for k in ("off", "old", "new"):
            nogt_px[k] += int(((d[k] > 0) & ~G).sum())
            valid = G & (d[k] > 0)
            re = np.where(valid, np.abs(d[k] - gt) / np.where(G, gt, 1.0), np.nan)
            for g in grp:
                qual.setdefault((g, k), {"gt_cov": [], "qual_cov": []})
                qual[(g, k)]["gt_cov"].append(float(valid.sum() / G.sum()))
                qual[(g, k)]["qual_cov"].append(float((valid & (re <= TOL)).sum() / G.sum()))
            for sn, sm in sets.items():
                if k == "off" and sn != "S_cam":
                    continue
                m = sm & (d[k] > 0)
                for g in grp:
                    cell = per.setdefault((g, k, sn), {"pair_med": [], "missing": 0, "n_set": 0})
                    cell["n_set"] += int(sm.sum())
                    cell["missing"] += int(sm.sum() - m.sum())
                    if m.sum():
                        cell["pair_med"].append(float(np.median(re[m])))
                        pooled.setdefault((g, k, sn), []).append(re[m].astype(np.float32))
    out: dict = {"tol": TOL, "sets": "S_cam=G&OFF>0; S_all=G&NEW>0&OLD>0; S_mem=S_all-S_cam; G=GT finite 0.5<gt<=200", "groups": {}}
    for (g, k, sn), cell in sorted(per.items()):
        pl = np.concatenate(pooled[(g, k, sn)]) if (g, k, sn) in pooled else np.empty(0)
        key = f"{g[0]}:{g[1]}"
        out["groups"].setdefault(key, {}).setdefault(k, {})[sn] = {"pairs": len(cell["pair_med"]), "median_of_pair_medians": med(cell["pair_med"]),
                                                                 "pooled_median": med(pl), "n_px": int(pl.size), "set_px_without_depth": cell["missing"]}
    for (g, k), q in sorted(qual.items()):
        key = f"{g[0]}:{g[1]}"
        out["groups"].setdefault(key, {}).setdefault(k, {})["coverage_of_GT_valid_px"] = {"gt_valid_cov_median": med(q["gt_cov"]), "within_10pct_cov_median": med(q["qual_cov"]), "pairs": len(q["gt_cov"])}
    out["depth_px_where_GT_invalid_total"] = nogt_px
    out["S_cam_px_new_equals_off"] = {**keep_eq, "frac": keep_eq["equal"] / max(keep_eq["n"], 1)}
    out["gt_skipped_n"] = len(skipped)
    out["gt_skipped"] = skipped
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for key, v in sorted(out["groups"].items()):
        if not key.endswith(":all"):
            continue
        for k in ("off", "old", "new"):
            row = v.get(k, {})
            print(key, k, {sn: (None if sn not in row else (None if row[sn]["median_of_pair_medians"] is None else round(row[sn]["median_of_pair_medians"], 4), row[sn]["n_px"])) for sn in SETS},
                  {x: round(y, 4) for x, y in row.get("coverage_of_GT_valid_px", {}).items() if x != "pairs"})
    print("S_cam px with NEW == OFF:", out["S_cam_px_new_equals_off"], "| depth px with no valid GT:", nogt_px, "| GT-skipped pairs:", len(skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
