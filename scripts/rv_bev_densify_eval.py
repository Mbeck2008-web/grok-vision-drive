"""rv-3d-densify held-out-camera eval (prereg: scratch/rv3d/prereg_invariants.md P1..P5 + prereg addendum 1). Offline CPU, review only.

The held-out camera is skipped at GATHER time (clip.held_out), so it reaches neither the cloud, nor the BEV memory (warm-up included),
nor the densify. The other cameras of the same tick (+ a memory warmed with the 3 ticks before it, same exclusion) are rendered from the
held-out camera's own pose with render_splats: flag off (plain cloud) vs on (what rv_far_preview.bev_densify_cloud returns).
clip015 is the tuning clip: EXPLORATORY, indicative only (rv_diff_pairs_f6f1cf3.md ruling 2).

Exit codes: 0 judged run, 2 bad arguments / locked value without --exploratory, 3 NOT JUDGED (no ground labels) or zero ticks.
"""
from __future__ import annotations

import argparse
import json
import os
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
LOCKED = {"every": 20, "max_ticks": 10, "warmup": 3}
EXIT_OK, EXIT_ARGS, EXIT_NOT_JUDGED = 0, 2, 3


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


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--held-out", default="pillarL")
    ap.add_argument("--every", type=int, default=LOCKED["every"])
    ap.add_argument("--max-ticks", type=int, default=LOCKED["max_ticks"])
    ap.add_argument("--warmup", type=int, default=LOCKED["warmup"])
    ap.add_argument("--exploratory", action="store_true", help="allow non-prereg --every/--max-ticks/--warmup; output is stamped NOT AC")
    a = ap.parse_args(argv)
    if a.held_out not in F.RV_FAR_RIG:
        print(f"error: --held-out must be one of {list(F.RV_FAR_RIG)}, got {a.held_out!r}", file=sys.stderr)
        raise SystemExit(EXIT_ARGS)
    if a.every < 1 or a.max_ticks < 1 or a.warmup < 0:
        print("error: --every and --max-ticks must be >= 1, --warmup >= 0", file=sys.stderr)
        raise SystemExit(EXIT_ARGS)
    if not a.exploratory and (a.every, a.max_ticks, a.warmup) != (LOCKED["every"], LOCKED["max_ticks"], LOCKED["warmup"]):
        print(f"error: --every/--max-ticks/--warmup are locked to {LOCKED} (prereg addendum 1 s5); pass --exploratory to change them", file=sys.stderr)
        raise SystemExit(EXIT_ARGS)
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    load_start = os.getloadavg()
    t_start = time.time()
    clip = P.Clip(Path(a.clip))
    road = P.road_classes(clip.sem)
    ground, dynamic = P.bev_ids(clip)
    sky = clip.sem.get("SKY", -999)
    ho = a.held_out
    clip.held_out = ho
    clip.bev_densify = True
    k = F.RV_FAR_RIG.index(ho)
    ticks = [i for i in clip.avail[ho] if i % a.every == 0][: a.max_ticks]
    rows = []
    for i in ticks:
        clip.bev_memory = DZ.BevMemory()  # fresh memory per tick: warmed with the ticks before it only
        for j in range(max(0, i - a.warmup), i):
            cj, _u = P.gather(clip, j, "all", road)  # held-out cam skipped inside gather
            P.update_memory(P.Enhance(memory=None), clip, j, cj)
        t0 = time.perf_counter()
        cloud, _used = P.gather(clip, i, "all", road)
        dt_gather = time.perf_counter() - t0
        assert not np.any(cloud.cam_index == k)
        cam = clip.source_pose(ho)
        dcm = cv2.imread(str(clip.frame_file(ho, i, "_depth")), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(clip.frame_file(ho, i, "_sem")), cv2.IMREAD_UNCHANGED)
        depth = F.recorded_depth_to_m(dcm, clip.cams[ho]["far_m"])
        valid = np.isfinite(depth) & (depth > 0) & (sem != sky)
        gvalid = valid & np.isin(sem, list(ground))
        # timing 1: with agreement stats (the 28eefc5 definition)
        t0 = time.perf_counter()
        world = clip.to_world(cloud.pts, i)
        res = DZ.densify(world, cloud.cols, cloud.foot, cloud.labels, cloud.cam_index, ground_ids=ground, dynamic_ids=dynamic,
                         memory=clip.bev_memory, t_now=float(clip.t[i]), held_out_source=k)
        _ = clip.to_origin(np.concatenate([res.mem_pts, res.fill_pts]), i) if (res.mem_pts.shape[0] + res.fill_pts.shape[0]) else None
        dt_agree = time.perf_counter() - t0
        # timing 2: the render path (agreement off) = what rv_far_preview calls
        t0 = time.perf_counter()
        out, bstats, _nb = P.bev_densify_cloud(clip, i, cloud, None)
        dt_render = time.perf_counter() - t0
        t0 = time.perf_counter()
        off = F.render_splats(cloud.pts, cloud.cols, cloud.foot, cam, labels=cloud.cam_index.astype(np.int32))
        dt_render_off = time.perf_counter() - t0
        t0 = time.perf_counter()
        on = F.render_splats(out.pts, out.cols, out.foot, cam, labels=out.cam_index.astype(np.int32))
        dt_render_on = time.perf_counter() - t0
        # the live preview ingests this tick into the BEV memory after drawing it (update_memory): part of the tick's cost
        t0 = time.perf_counter()
        P.bev_ingest(clip, i, cloud)
        dt_ingest = time.perf_counter() - t0
        # GVD ruling 11:19: the 1.5 s bar is END-TO-END per tick = gather + ingest + densify (render path) + render (+ agreement
        # when on; the preview renders with agreement off). Diagnostic only; the bar is unchanged.
        e2e = dt_gather + dt_ingest + dt_render + dt_render_on
        e2e_agree = dt_gather + dt_ingest + dt_agree + dt_render_on
        nv, ng = max(int(valid.sum()), 1), max(int(gvalid.sum()), 1)
        row = {"i": i, "points": int(cloud.pts.shape[0]), "fills": int(res.fill_pts.shape[0]),
               "mem_points": int(res.mem_pts.shape[0]), "mem_cells_drawn": res.stats["mem_cells_drawn"], "memory_voxels": len(clip.bev_memory),
               "densify_s_agree": round(dt_agree, 3), "densify_s_render": round(dt_render, 3),
               "stage_s": {"gather": round(dt_gather, 4), "ingest": round(dt_ingest, 4), "densify_render": round(dt_render, 4),
                           "densify_agree": round(dt_agree, 4), "render_on": round(dt_render_on, 4), "render_off": round(dt_render_off, 4)},
               "e2e_s": round(e2e, 4), "e2e_agree_s": round(e2e_agree, 4),
               "hole_off": float((valid & ~off.observed).sum()) / nv, "hole_on": float((valid & ~on.observed).sum()) / nv,
               "ghole_off": float((gvalid & ~off.observed).sum()) / ng, "ghole_on": float((gvalid & ~on.observed).sum()) / ng,
               "seam_off": seam_frac(off.rgb, off.observed, off.label), "seam_on": seam_frac(on.rgb, on.observed, on.label),
               "agree_all": res.stats["agree_all"], "agree_ground": res.stats["agree_ground"],
               "stats": {kk: v for kk, v in res.stats.items() if not kk.startswith("agree")}}
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()
                          if kk not in ("agree_all", "agree_ground", "stats")}), flush=True)
    med = lambda key: float(np.median([r[key] for r in rows])) if rows else None  # noqa: E731

    def pmed(key, sub):
        v = [r[key][sub] for r in rows if r[key][sub] is not None]
        return float(np.median(v)) if v else None
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    s = {"clip": str(clip.dir), "held_out": ho, "ticks": ticks, "n": len(rows), "warmup_ticks": a.warmup,
         "label": "EXPLORATORY, clip015 is the tuning clip: indicative only" + ("; NOT AC (non-prereg arguments)" if a.exploratory else ""),
         "locked_args": not a.exploratory,
         "hole_off_med": med("hole_off"), "hole_on_med": med("hole_on"), "ghole_off_med": med("ghole_off"),
         "ghole_on_med": med("ghole_on"), "seam_off_med": med("seam_off"), "seam_on_med": med("seam_on"),
         "agree_ground_color_p95_med": pmed("agree_ground", "color_p95"), "agree_ground_height_p95_med": pmed("agree_ground", "height_p95"),
         "mem_points_med": med("mem_points"), "mem_cells_drawn_med": med("mem_cells_drawn"), "fills_med": med("fills"),
         "memory_voxels_med": med("memory_voxels"),
         "densify_s_agree_med": med("densify_s_agree"), "densify_s_render_med": med("densify_s_render"),
         "stage_s_med": {kk: (float(np.median([r["stage_s"][kk] for r in rows])) if rows else None)
                         for kk in ("gather", "ingest", "densify_render", "densify_agree", "render_on", "render_off")},
         "e2e_s_med": med("e2e_s"), "e2e_agree_s_med": med("e2e_agree_s"),
         "e2e_bar_s": PREREG["densify_s_median_max"],
         "e2e_scope": "end-to-end per tick (GVD ruling 11:19): gather + BEV-memory ingest + densify + render; agreement reported separately",
         "load_avg_start": [round(x, 2) for x in load_start], "load_avg_end": [round(x, 2) for x in os.getloadavg()],
         "wall_s": round(time.time() - t_start, 1), "peak_rss_gb": round(rss_gb, 3), "prereg": PREREG}
    no_ground = all(r["stats"]["cells_ground"] == 0 for r in rows)
    code = EXIT_OK
    if not rows:
        s["verdict"] = "NOT JUDGED: zero ticks"
        code = EXIT_NOT_JUDGED
    elif no_ground:
        nj = "NOT JUDGED: 0 ground cells on every tick (no road / terrain labels in this clip's sem frames)"
        s["verdict"] = nj
        s["hole_seam_agree"] = nj + "; the numbers above are raw, unlabelled, no verdict"
        # neutral: measurements next to their bars, no pass/fail boolean
        s["rss_gb"], s["rss_gb_bar"] = rss_gb, PREREG["rss_gb_max"]
        s["densify_s_render_median"], s["densify_s_bar"] = s["densify_s_render_med"], PREREG["densify_s_median_max"]
        code = EXIT_NOT_JUDGED
    else:
        s["verdict"] = "judged"
        s["P1_hole"] = s["hole_on_med"] <= PREREG["hole_ratio_max"] * s["hole_off_med"]
        s["P1_ground_hole"] = s["ghole_on_med"] <= PREREG["ground_hole_ratio_max"] * s["ghole_off_med"]
        s["P2_seam"] = s["seam_on_med"] <= s["seam_off_med"] + PREREG["seam_pp_max"] / 100.0
        s["P3_agree"] = (s["agree_ground_color_p95_med"] is not None and s["agree_ground_color_p95_med"] <= PREREG["agree_color_p95_max"]
                         and s["agree_ground_height_p95_med"] <= PREREG["agree_height_p95_max"])
        s["P4_rss"] = rss_gb <= PREREG["rss_gb_max"]
        s["P5_time"] = s["e2e_s_med"] <= PREREG["densify_s_median_max"]
    Path(a.out).write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    print(json.dumps(s))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
