"""rv-3d-densify held-out-camera eval (prereg: scratch/rv3d/prereg_invariants.md P1..P5). Offline CPU, review only.

The held-out camera is never fused: its points are removed before the BEV (densify held_out_source). The other cameras of the same
tick are rendered from the held-out camera's own pose with render_splats, flag off (plain) vs on (BEV densify). clip015 is the
tuning clip: indicative only, never a held-out verdict (rv_diff_pairs_f6f1cf3.md ruling 2).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import rv_far_preview as P  # noqa: E402
from python.viz import rv_bev_densify as DZ  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402

SEAM_DRGB = 32
PREREG = {"hole_ratio_max": 0.90, "ground_hole_ratio_max": 0.75, "seam_pp_max": 0.5, "agree_color_p95_max": 40.0,
          "agree_height_p95_max": 0.15, "rss_gb_max": 3.0, "densify_s_median_max": 1.5}


def seam_frac(rgb: np.ndarray, obs: np.ndarray, src: np.ndarray) -> float:
    a = rgb.astype(np.int16)
    hit = np.zeros(obs.shape, bool)
    for sl_a, sl_b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        both = obs[sl_a] & obs[sl_b] & (src[sl_a] != src[sl_b])
        big = np.abs(a[sl_a] - a[sl_b]).max(axis=-1) > SEAM_DRGB
        e = both & big
        hit[sl_a] |= e
        hit[sl_b] |= e
    return float(hit.sum()) / max(int(obs.sum()), 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held-out", default="main")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--max-ticks", type=int, default=20)
    a = ap.parse_args(argv)
    clip = P.Clip(Path(a.clip))
    road = P.road_classes(clip.sem)
    ground = road | {clip.sem[n] for n in P.BEV_TERRAIN_CLASSES if n in clip.sem}
    dynamic = {clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem}
    sky = clip.sem.get("SKY", -999)
    ho = a.held_out
    k = F.RV_FAR_RIG.index(ho)
    ticks = [i for i in clip.avail[ho] if i % a.every == 0][: a.max_ticks]
    rows = []
    for i in ticks:
        cloud, _used = P.gather(clip, i, "all", road)
        keep = cloud.cam_index != k
        cam = clip.source_pose(ho)
        dcm = cv2.imread(str(clip.frame_file(ho, i, "_depth")), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(clip.frame_file(ho, i, "_sem")), cv2.IMREAD_UNCHANGED)
        depth = F.recorded_depth_to_m(dcm, clip.cams[ho]["far_m"])
        valid = np.isfinite(depth) & (depth > 0) & (sem != sky)
        gvalid = valid & np.isin(sem, list(ground))
        off = F.render_splats(cloud.pts[keep], cloud.cols[keep], cloud.foot[keep], cam,
                              labels=cloud.cam_index[keep].astype(np.int32))
        t0 = time.time()
        world = clip.to_world(cloud.pts, i)
        res = DZ.densify(world, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=ground, dynamic_ids=dynamic,
                         held_out_source=k)
        fill_o = clip.to_origin(res.fill_pts, i) if res.fill_pts.shape[0] else np.empty((0, 3))
        dt = time.time() - t0
        pts = np.concatenate([cloud.pts[res.keep], fill_o])
        cols = np.concatenate([cloud.cols[res.keep], res.fill_cols])
        foot = np.concatenate([res.foot, res.fill_foot])
        src = np.concatenate([cloud.cam_index[res.keep].astype(np.int32), res.fill_source.astype(np.int32)])
        on = F.render_splats(pts, cols, foot, cam, labels=src)
        nv, ng = max(int(valid.sum()), 1), max(int(gvalid.sum()), 1)
        row = {"i": i, "points": int(keep.sum()), "fills": int(res.fill_pts.shape[0]), "densify_s": round(dt, 3),
               "hole_off": float((valid & ~off.observed).sum()) / nv, "hole_on": float((valid & ~on.observed).sum()) / nv,
               "ghole_off": float((gvalid & ~off.observed).sum()) / ng, "ghole_on": float((gvalid & ~on.observed).sum()) / ng,
               "seam_off": seam_frac(off.rgb, off.observed, off.label), "seam_on": seam_frac(on.rgb, on.observed, on.label),
               "agree_all": res.stats["agree_all"], "agree_ground": res.stats["agree_ground"],
               "stats": {kk: v for kk, v in res.stats.items() if not kk.startswith("agree")}}
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()
                          if kk not in ("agree_all", "stats")}), flush=True)
    med = lambda key: float(np.median([r[key] for r in rows])) if rows else None  # noqa: E731
    def pmed(key, sub):
        v = [r[key][sub] for r in rows if r[key][sub] is not None]
        return float(np.median(v)) if v else None
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    s = {"clip": str(clip.dir), "held_out": ho, "ticks": ticks, "n": len(rows), "indicative_only": True,
         "hole_off_med": med("hole_off"), "hole_on_med": med("hole_on"), "ghole_off_med": med("ghole_off"),
         "ghole_on_med": med("ghole_on"), "seam_off_med": med("seam_off"), "seam_on_med": med("seam_on"),
         "agree_ground_color_p95_med": pmed("agree_ground", "color_p95"), "agree_ground_height_p95_med": pmed("agree_ground", "height_p95"),
         "agree_all_color_p95_med": pmed("agree_all", "color_p95"), "agree_all_height_p95_med": pmed("agree_all", "height_p95"),
         "densify_s_med": med("densify_s"), "peak_rss_gb": round(rss_gb, 3), "prereg": PREREG}
    no_ground = all(r["stats"]["cells_ground"] == 0 for r in rows)
    if rows and no_ground:  # e.g. a clip whose sem frames carry no classes: nothing is ground, densify is a no-op by design
        nj = "NOT JUDGED: 0 ground cells on every tick (no road / terrain labels in this clip's sem frames)"
        s.update({"P1_hole": nj, "P1_ground_hole": nj, "P2_seam": nj, "P3_agree": nj})
        s["P4_rss"] = rss_gb <= PREREG["rss_gb_max"]
        s["P5_time"] = s["densify_s_med"] <= PREREG["densify_s_median_max"]
    elif rows:
        s["P1_hole"] = s["hole_on_med"] <= PREREG["hole_ratio_max"] * s["hole_off_med"]
        s["P1_ground_hole"] = s["ghole_on_med"] <= PREREG["ground_hole_ratio_max"] * s["ghole_off_med"]
        s["P2_seam"] = s["seam_on_med"] <= s["seam_off_med"] + PREREG["seam_pp_max"] / 100.0
        s["P3_agree"] = (s["agree_ground_color_p95_med"] is not None and s["agree_ground_color_p95_med"] <= PREREG["agree_color_p95_max"]
                         and s["agree_ground_height_p95_med"] <= PREREG["agree_height_p95_max"])
        s["P4_rss"] = rss_gb <= PREREG["rss_gb_max"]
        s["P5_time"] = s["densify_s_med"] <= PREREG["densify_s_median_max"]
    Path(a.out).write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
