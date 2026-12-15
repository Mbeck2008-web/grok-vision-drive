#!/usr/bin/env python3
"""rv-bev-objmem AC1 measurement: memory-fill px and within-10 % depth accuracy with the RV memory age cap at 10 s vs 15 s (prereg
docs/rv_bev_objmem_prereg.md, "AC1 measurement"). INDICATIVE: clip015 is the tuning clip.

  python scripts/rv_bev_objmem_age_eval.py --pairs-dir P --clip clip015=DIR --out R.json [--caps 10,15]

Per target cam one ascending pass over ticks 0..max pair row with that cam held out; one rv_bev_densify.BevMemory per cap fed the same
ticks incrementally (== a fresh warm-up of every earlier tick, scripts/test_rv_bev_objmem.py O11); at each pair row (before it is ingested)
the conditioning is fused with rv_diff_cond.conditioning_from_cloud exactly as fuse_conditioning does, once per cap. GT = the held-out cam's
own recorded depth, read after both fusions, in this process only. PRIMARY = pairs whose row is >= 15 s after the clip start.
Bar: median P10(15 s) >= median P10(10 s) - 0.020 on PRIMARY -> MET, else UNMET AC; < 10 GT-readable PRIMARY pairs -> NOT JUDGED.
Report-only TAIL (prereg addendum 2, A2-3; no bar, no verdict change): per-pair d = P10(15 s) - P10(10 s): n_worse, worst 5, p10 / p50 / p90, mean.
P10 = share of GT-valid depth px within 10 %; C10 = within-10 % px / GT-valid px (coverage, reported); px_mem reported. CPU only.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_bev_densify as DZ  # noqa: E402
from python.viz import rv_diff_cond as C  # noqa: E402

TOL = 0.10
BAR_PT = 0.020
FULL_WINDOW_S = 15.0
MIN_PRIMARY = 10


def incremental(P, clip, cam: str, rows, caps, road, dynamic):
    """Yield (row, {cap: BevMemory}, live cloud) at each row in rows (ascending); memories hold every earlier tick, cam held out."""
    want = sorted({int(r) for r in rows})
    mems = {float(c): DZ.BevMemory(max_age_s=float(c)) for c in caps}
    last = want[-1]
    wset = set(want)
    for k in range(0, last + 1):
        with C.held_out(P, cam):
            cl, used = P.gather(clip, k, "all", road)
        if cam in used or cam in tuple(cl.used_cams):
            raise C.HoldoutLeak(f"target cam {cam} in the cloud of tick {k}")
        if k in wset:
            yield k, mems, cl
        if k < last and cl.pts.shape[0]:
            w = np.asarray(clip.to_world(cl.pts, k), np.float64).reshape(-1, 3)
            for m in mems.values():
                m.ingest(w, cl.cols, cl.labels, cl.cam_index, float(clip.t[k]), dynamic_ids=dynamic)


def tail_report(per, lo="cap10", hi="cap15", k=5):
    """Paired tail of d = P10(hi) - P10(lo) over per-pair records (report-only): counts worse, worst k pairs, p10 / p50 / p90, mean."""
    if not per:
        return {"pairs": 0}
    d = np.array([r[hi]["P10"] - r[lo]["P10"] for r in per], np.float64)
    order = sorted(range(len(per)), key=lambda i: (d[i], per[i]["pair"]))[:k]
    return {"pairs": len(per), "n_worse": int((d < 0).sum()), "n_worse_gt_1pt": int((d < -0.01).sum()),
            "worst5": [{"pair": per[i]["pair"], "d": float(d[i]), "px_mem_delta": int(per[i][hi]["px_mem"] - per[i][lo]["px_mem"])} for i in order],
            "p10": float(np.percentile(d, 10)), "p50": float(np.percentile(d, 50)), "p90": float(np.percentile(d, 90)), "mean": float(d.mean())}


def med(xs):
    return None if not xs else float(np.median(xs))


def main(argv=None) -> int:
    import rv_diff_cond_verify as V
    import rv_far_preview as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir")
    ap.add_argument("--clip", help="NAME=DIR")
    ap.add_argument("--out")
    ap.add_argument("--caps", default="10,15")
    ap.add_argument("--retail", default=None, help="print the tail of an existing result json and exit (no measurement)")
    a = ap.parse_args(argv)
    if a.retail:
        res = json.loads(Path(a.retail).read_text())
        lo, hi = f"cap{min(res['caps']):g}", f"cap{max(res['caps']):g}"
        print(json.dumps({n: tail_report(sel, lo, hi) for n, sel in (("PRIMARY", [r for r in res["per_pair"] if r["primary"]]), ("ALL", res["per_pair"]))}, indent=1))
        return 0
    if not (a.pairs_dir and a.clip and a.out):
        ap.error("--pairs-dir, --clip and --out are required unless --retail is given")
    name, _, cdir = a.clip.partition("=")
    caps = tuple(float(x) for x in a.caps.split(","))
    t_start = time.time()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    pairs = []
    for f in sorted((Path(a.pairs_dir) / "val").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        if meta.get("clip") == name:
            pairs.append((f.name, meta))
    clip = P.Clip(Path(cdir))
    road = P.road_classes(clip.sem)
    ground = set(road) | {clip.sem[n] for n in P.BEV_TERRAIN_CLASSES if n in clip.sem}
    dynamic = {clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem}
    per = []
    skipped = []
    for cam in sorted({m["cam"] for _, m in pairs}):
        mine = sorted([(int(m["row"]), fn, m) for fn, m in pairs if m["cam"] == cam])
        byrow: dict = {}
        for r, fn, m in mine:
            byrow.setdefault(r, []).append((fn, m))
        for row, mems, cl in incremental(P, clip, cam, list(byrow), caps, road, dynamic):
            i = row
            for fn, m in byrow[row]:
                t0 = time.time()
                tcam = C.crop_camera(clip.source_pose(cam), m["crop"], int(m["size"]))
                deps = {}
                for cap, mem in mems.items():
                    st: dict = {}
                    d, b = C.conditioning_from_cloud(cl.pts, cl.cols, cl.foot, cl.labels, cl.cam_index, tcam,
                                                     to_world=lambda q: clip.to_world(q, i), to_origin=lambda q: clip.to_origin(q, i),
                                                     ground_ids=ground, dynamic_ids=dynamic, stats=st, memory=mem, t_now=float(clip.t[i]))
                    deps[cap] = (C.pack(d, b)["depth"].astype(np.float32), st)
                try:
                    gt = V.gt_depth(clip, cam, row, m["crop"], int(m["size"]))
                except V.GT_ERRORS as ex:
                    skipped.append({"pair": fn, "reason": f"{type(ex).__name__}: {str(ex)[:100]}"})
                    continue
                G = np.isfinite(gt) & (gt > 0.5) & (gt <= 200)
                if G.sum() < 50:
                    skipped.append({"pair": fn, "reason": f"only {int(G.sum())} GT-valid px"})
                    continue
                rec = {"pair": fn, "cam": cam, "row": row, "t_since_start_s": round(float(clip.t[row] - clip.t[0]), 3),
                       "primary": bool(clip.t[row] - clip.t[0] >= FULL_WINDOW_S), "s": None}
                for cap, (d, st) in deps.items():
                    valid = G & (d > 0)
                    re = np.where(valid, np.abs(d - gt) / np.where(G, gt, 1.0), np.inf)
                    good = valid & (re <= TOL)
                    rec[f"cap{cap:g}"] = {"px_mem": int(st.get("px_mem", 0)), "mem_voxels": int(st.get("mem_voxels", 0)),
                                         "P10": float(good.sum() / max(int(valid.sum()), 1)), "C10": float(good.sum() / G.sum()),
                                         "gt_valid_cov": float(valid.sum() / G.sum())}
                rec["s"] = round(time.time() - t0, 2)
                per.append(rec)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                print(f"[{len(per)}/{len(pairs)}] {fn} t+{rec['t_since_start_s']} s " +
                      " ".join(f"cap{c:g}: mem {rec[f'cap{c:g}']['px_mem']} P10 {rec[f'cap{c:g}']['P10']:.4f}" for c in caps) +
                      f" {rec['s']} s rss {rss:.0f} MB", flush=True)
    out = {"head": head, "clip": name, "caps": caps, "tol": TOL, "bar_pt": BAR_PT, "label": "INDICATIVE (clip015 is the tuning clip)",
           "n_pairs": len(pairs), "n_scored": len(per), "skipped": skipped, "per_pair": per}
    for setname, sel in (("PRIMARY", [r for r in per if r["primary"]]), ("ALL", per)):
        agg = {"pairs": len(sel)}
        for c in caps:
            k = f"cap{c:g}"
            agg[k] = {"P10_median": med([r[k]["P10"] for r in sel]), "C10_median": med([r[k]["C10"] for r in sel]),
                      "px_mem_median": med([r[k]["px_mem"] for r in sel]), "px_mem_total": int(sum(r[k]["px_mem"] for r in sel)),
                      "gt_valid_cov_median": med([r[k]["gt_valid_cov"] for r in sel])}
        out[setname] = agg
    out["TAIL"] = {n: tail_report(sel, f"cap{min(caps):g}", f"cap{max(caps):g}")
                   for n, sel in (("PRIMARY", [r for r in per if r["primary"]]), ("ALL", per))}
    pr = out["PRIMARY"]
    lo, hi = f"cap{min(caps):g}", f"cap{max(caps):g}"
    if pr["pairs"] < MIN_PRIMARY:
        verdict = "NOT JUDGED"
    else:
        verdict = "MET" if pr[hi]["P10_median"] >= pr[lo]["P10_median"] - BAR_PT else "UNMET AC"
    out["AC1_verdict"] = verdict
    out["wall_s"] = round(time.time() - t_start, 1)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("head", "n_pairs", "n_scored", "PRIMARY", "ALL", "TAIL", "AC1_verdict", "wall_s", "peak_rss_mb")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
