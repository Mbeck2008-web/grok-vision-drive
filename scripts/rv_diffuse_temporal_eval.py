#!/usr/bin/env python3
"""Temporal flicker of raw RV vs smoothed outputs on pair shards (rv-diff-temporal, Tracer). Offline, numpy + OpenCV; reads only.

For every (clip, cam) stream the pair shards are ordered by row; consecutive pairs whose time gap is <= --max-gap-s are compared: the previous frame is
warped to the current one with the ego pose recorded in state.jsonl and the camera's GT depth at the current row (no optical flow), static + valid pixels only.
Raw RV, each --method (a dir of NPZ with an "out" key, same file names as the pairs), and the REAL camera frame ("target", the warp validation) are measured
on the same geometry. Everything on clip015 val is INDICATIVE ONLY (see handoffs/rv_diff_temporal_prereg.md).

  python scripts/rv_diffuse_temporal_eval.py --pairs-dir /workspace/gvd-data/rv_diffuse/pairs/val --clip clip015=/workspace/rv-preview/v2src/clip015 \
      --method sdxs=/workspace/gvd-data/rv_diffuse/zeroshot/sdxs/256 --method baseline_cv=/workspace/gvd-data/rv_diffuse/zeroshot/baseline_cv/256 --out-dir DIR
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
from gvd.rv_diffuse import temporal as T  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402


LOW_SIGNAL_LEVEL = 0.5  # prereg section 3: raw mean flicker below this level -> low_signal, verdict NOT_JUDGED
EXIT_WARP_AC_NOT_PASSED = 3  # not judged (warp AC failed or n/a, low_signal, exploratory): exit 3, never a success code
EXIT_PARAM_REFUSED = 2  # a prereg parameter was changed without --exploratory
PREREG_PARAMS = {"max_gap_s": T.MAX_GAP_S, "block_s": T.BLOCK_S, "bootstrap_b": T.BOOT_B, "bootstrap_seed": T.BOOT_SEED}
NEUTRAL_READING = {"PASS": "within_margin", "FAIL": "outside_margin", "INDETERMINATE": "margin_undecided"}
WARP_TRUST_RATIO = 0.5  # amendment 2 (post-hoc): a pair is warp-trusted iff its real-frame warped/unwarped residual ratio is <= this


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB


def load_pair(p: Path) -> dict:
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def crop_resize(a: np.ndarray, crop, size: int) -> np.ndarray:
    y0, x0, hh, ww = crop
    return cv2.resize(np.ascontiguousarray(a[y0:y0 + hh, x0:x0 + ww]), (size, size), interpolation=cv2.INTER_NEAREST)


class ClipGeo:
    """Pose, intrinsics, GT depth and dynamic/sky masks of one clip, at the pair size."""

    def __init__(self, clip_dir: Path, gt_depth: Path | None = None):
        self.clip = P.Clip(Path(clip_dir))
        self.gt_depth = None if gt_depth is None else Path(gt_depth)  # <root>/<cam>_depth/000/<row:06d>.png (clip015: .../v2src/gt_eval_only)

    def intrinsics(self, cam: str, crop, size: int) -> T.Intrinsics:
        k = self.clip.cams[cam]["intrinsics"]
        return T.crop_intrinsics(T.Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"]), crop, size)

    def c2w(self, cam: str, row: int) -> np.ndarray:
        c = self.clip.cams[cam]
        return T.cam_to_world(self.clip.rot[row], self.clip.pos[row], self.clip.ref, cam_pos_o=c["pos_m"], cam_dir_o=c["direction"], cam_up_o=c["up"])

    def depth_masks(self, cam: str, row: int, crop, size: int):
        """(planar depth m at pair size, dynamic bool, sky bool). Dynamic = inside a grown box of a traffic vehicle of this row (clips without sem labels);
        sky = depth sentinel/no return. The pose of the box test is the camera's row pose, same as the warp."""
        far = self.clip.cams[cam]["far_m"]
        f = self.gt_depth / f"{cam}_depth" / "000" / f"{row:06d}.png" if self.gt_depth is not None else self.clip.frame_file(cam, row, "_depth")
        dcm = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if dcm is None:
            raise FileNotFoundError(f"GT depth missing for {cam} row {row}: {f}")
        depth = crop_resize(F.recorded_depth_to_m(dcm, far), crop, size)
        k = self.intrinsics(cam, crop, size)
        dyn = T.traffic_dynamic_mask(depth, k, self.c2w(cam, row), self.clip.rows[row].get("traffic") or [])
        return depth, dyn, ~np.isfinite(depth)


def residual_by_depth(prev, cur, geom, depth) -> list:
    """Trace: warped residual of the real frames per depth band (a wrong warp shows up as a depth-dependent residual)."""
    w = T.warp(prev, geom)
    d = np.abs(w - np.asarray(cur, np.float32)).mean(-1)
    bands = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)]
    out = []
    for lo, hi in bands:
        m = geom.mask & (depth >= lo) & (depth < hi)
        out.append({"z_m": [lo, None if hi > 1e8 else hi], "n": int(m.sum()), "warped_mean": float(d[m].mean()) if m.any() else None})
    return out


def strip_png(path: Path, prev, cur, geom, labels) -> None:
    """raw-prev warped | raw cur | |diff| x4 on counted px, for raw and the first smoother, side by side (one pair)."""
    tiles = []
    for name, (pv, cv) in labels.items():
        w = T.warp(pv, geom)
        d = np.abs(w - np.asarray(cv, np.float32)).mean(-1)
        heat = np.clip(d * 8.0, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(np.where(geom.mask, heat, 0).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~geom.mask] = (heat[~geom.mask] * 0.25).astype(np.uint8)
        tiles.append(np.concatenate([np.clip(w, 0, 255).astype(np.uint8)[..., ::-1], np.asarray(cv, np.uint8)[..., ::-1], heat], axis=1))
    cv2.imwrite(str(path), np.concatenate(tiles, axis=0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--clip", action="append", required=True, help="NAME=clip_dir (the recorded clip: state.jsonl, cameras.json, raw/)")
    ap.add_argument("--gt-depth", action="append", default=[], help="NAME=dir with <cam>_depth/000/<row>.png (GT depth outside the clip dir)")
    ap.add_argument("--method", action="append", default=[], help="NAME=dir of NPZ with an 'out' key (same file names as the pairs)")
    ap.add_argument("--max-gap-s", type=float, default=T.MAX_GAP_S)
    ap.add_argument("--block-s", type=float, default=T.BLOCK_S)
    ap.add_argument("--bootstrap-b", type=int, default=T.BOOT_B)
    ap.add_argument("--bootstrap-seed", type=int, default=T.BOOT_SEED)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--png", action="store_true", help="write one side-by-side strip (the first usable pair)")
    ap.add_argument("--exploratory", action="store_true", help="allow non-prereg gap / block / B / seed; the result is then NOT_JUDGED")
    a = ap.parse_args(argv)
    changed = {k: getattr(a, k) for k, v in PREREG_PARAMS.items() if getattr(a, k) != v}
    if changed and not a.exploratory:
        print(f"refused: {changed} differ from the prereg values {PREREG_PARAMS}; use --exploratory to run them as NOT_JUDGED", file=sys.stderr)
        return EXIT_PARAM_REFUSED
    t0 = time.time()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = dict(s.split("=", 1) for s in a.clip)
    methods = dict(s.split("=", 1) for s in a.method)
    gtd = dict(x.split("=", 1) for x in a.gt_depth)
    geo = {n: ClipGeo(Path(d), gtd.get(n)) for n, d in clips.items()}
    files = sorted(Path(a.pairs_dir).glob("*.npz"))
    streams: dict = {}
    for f in files:
        m = json.loads(str(np.load(f, allow_pickle=False)["meta"]))
        streams.setdefault((m["clip"], m["cam"]), []).append((m["row"], m["t"], f))
    recs = {k: [] for k in ["raw", "target", "target_unwarped", *methods, "raw_hole", *[m + "_hole" for m in methods]]}
    meta_rows, who, trace = [], [], []
    png_done = False
    for (clip, cam), lst in sorted(streams.items()):
        lst.sort()
        g = geo[clip]
        prev_item = None
        for row, t, f in lst:
            cur = load_pair(f)
            cur["out"] = {n: np.load(Path(d) / f.name, allow_pickle=False) for n, d in methods.items()}
            for n, z in cur["out"].items():  # the smoother's file must be the same pair (same rv, same meta clip/row)
                zm = json.loads(str(z["meta"]))
                if (zm["clip"], zm["row"], zm["cam"]) != (clip, row, cam) or not np.array_equal(z["rv"], cur["rv"]):
                    raise ValueError(f"{n}/{f.name}: not the same pair as the pair shard")
            cur["out"] = {n: z["out"] for n, z in cur["out"].items()}
            if prev_item is not None and (t - prev_item["t"]) <= a.max_gap_s and t > prev_item["t"]:
                pv = prev_item
                size = cur["rv"].shape[0]
                crop = cur["meta"]["crop"]
                K = g.intrinsics(cam, crop, size)
                Tp = T.rel_pose(g.c2w(cam, pv["row"]), g.c2w(cam, row))
                d_cur, dyn_c, sky_c = g.depth_masks(cam, row, crop, size)
                d_prev, dyn_p, _ = g.depth_masks(cam, pv["row"], crop, size)
                kw = dict(valid_prev=pv["valid"], valid_cur=cur["valid"], dynamic_prev=dyn_p, dynamic_cur=dyn_c, depth_prev=d_prev, sky_cur=sky_c)
                geom = T.pair_geometry(d_cur, K, Tp, **kw)
                geom_h = T.pair_geometry(d_cur, K, Tp, region="hole", **kw)
                ones = np.ones_like(cur["valid"])
                geom_t = T.pair_geometry(d_cur, K, Tp, **{**kw, "valid_prev": ones, "valid_cur": ones})
                recs["raw"].append(T.flicker(pv["rv"], cur["rv"], geom))
                recs["raw_hole"].append(T.flicker(pv["rv"], cur["rv"], geom_h))
                recs["target"].append(T.flicker(pv["target"], cur["target"], geom_t))
                geom_u = T.Geometry(np.mgrid[0:size, 0:size][1].astype(np.float32), np.mgrid[0:size, 0:size][0].astype(np.float32), geom_t.mask, geom_t.n, {})
                recs["target_unwarped"].append(T.flicker(pv["target"], cur["target"], geom_u))  # same pixels, no warp
                for n in methods:
                    recs[n].append(T.flicker(pv["out"][n], cur["out"][n], geom))
                    recs[n + "_hole"].append(T.flicker(pv["out"][n], cur["out"][n], geom_h))
                who.append((clip, t, cam))
                meta_rows.append({"clip": clip, "cam": cam, "row_prev": pv["row"], "row": row, "t": t, "gap_s": round(t - pv["t"], 4), "n_valid_static": geom.n, "n_target": geom_t.n,
                                  "n_hole": geom_h.n, "reasons": geom.reasons})
                if len(trace) < 3 and geom_t.n >= T.MIN_OVERLAP_PX:
                    trace.append({"clip": clip, "cam": cam, "row_prev": pv["row"], "row": row, "gap_s": round(t - pv["t"], 4),
                                  "ego_move_m": float(np.linalg.norm(g.clip.pos[row] - g.clip.pos[pv["row"]])), "T_translation_m": [round(float(x), 4) for x in Tp[:3, 3]],
                                  "target_warped_mean": recs["target"][-1]["mean"], "target_unwarped_mean": recs["target_unwarped"][-1]["mean"], "n": geom_t.n,
                                  "by_depth": residual_by_depth(pv["target"], cur["target"], geom_t, d_cur), "reasons": geom_t.reasons})
                if a.png and not png_done and geom.n >= T.MIN_OVERLAP_PX:
                    labels = {"raw": (pv["rv"], cur["rv"]), **{n: (pv["out"][n], cur["out"][n]) for n in list(methods)[:1]}}
                    strip_png(out_dir / "strip_first_pair.png", pv["rv"], cur["rv"], geom, labels)
                    png_done = True
            prev_item = {"t": t, "row": row, "rv": cur["rv"], "valid": cur["valid"], "target": cur["target"], "out": cur["out"]}
    clips_l = [w[0] for w in who]
    ts = [w[1] for w in who]
    summary = {"indicative_only": True, "pairs_dir": str(a.pairs_dir), "max_gap_s": a.max_gap_s, "n_pairs_total": len(files), "n_consecutive_pairs": len(who),
               "streams": {f"{c}/{k}": len(v) for (c, k), v in sorted(streams.items())}}
    # warp validation on the REAL camera frames
    tw, tu = recs["target"], recs["target_unwarped"]
    ratios = [r["mean"] / u["mean"] for r, u in zip(tw, tu) if r["status"] == "ok" and u["status"] == "ok" and u["mean"] > 0]
    summary["warp_validation"] = {"target_warped": T.aggregate(tw), "target_unwarped": T.aggregate(tu), "n_pairs_ratio": len(ratios),
                                  "median_ratio_warped_over_unwarped": float(np.median(ratios)) if ratios else None, "AC_median_ratio_le": 0.5,
                                  "verdict": ("n/a" if not ratios else "PASS" if float(np.median(ratios)) <= 0.5 else "FAIL")}
    boot_t = T.Boot(clips_l, ts, a.block_s, a.bootstrap_b, a.bootstrap_seed)
    summary["warp_validation"]["warped_mean_ci"] = boot_t.ci_mean([r["sum_abs"] if r["status"] == "ok" else None for r in tw], [r["n"] if r["status"] == "ok" else None for r in tw])
    summary["warp_validation"]["unwarped_mean_ci"] = boot_t.ci_mean([r["sum_abs"] if r["status"] == "ok" else None for r in tu], [r["n"] if r["status"] == "ok" else None for r in tu])
    summary["raw"] = {"valid_static": T.aggregate(recs["raw"]), "hole_informational": T.aggregate(recs["raw_hole"]),
                      "mean_ci": boot_t.ci_mean([r["sum_abs"] if r["status"] == "ok" else None for r in recs["raw"]], [r["n"] if r["status"] == "ok" else None for r in recs["raw"]]),
                      "p95_ci": boot_t.ci_p95(recs["raw"])}
    # prereg reading: all consecutive pairs. A smoother is JUDGED only if the warp AC passed, the run is not exploratory, and raw flicker is not low-signal.
    warp_ac = summary["warp_validation"]["verdict"]
    raw_mean = summary["raw"]["valid_static"]["mean"]
    low_signal = raw_mean is not None and raw_mean < LOW_SIGNAL_LEVEL
    reasons = []
    if warp_ac != "PASS":
        reasons.append("warp AC " + ("failed" if warp_ac == "FAIL" else "n/a"))
    if a.exploratory or changed:
        reasons.append("exploratory (non-prereg parameters)")
    if low_signal:
        reasons.append(f"low_signal (raw mean flicker {raw_mean:.3f} < {LOW_SIGNAL_LEVEL})")
    judged = not reasons
    summary["params"] = {"max_gap_s": a.max_gap_s, "block_s": a.block_s, "bootstrap_b": a.bootstrap_b, "bootstrap_seed": a.bootstrap_seed, "prereg": PREREG_PARAMS,
                         "non_prereg": changed, "exploratory": bool(a.exploratory)}
    summary["low_signal"] = bool(low_signal)
    summary["judgement"] = {"judged": judged, "reasons": reasons}
    if not judged and summary["warp_validation"]["verdict"] == "PASS":  # a not-judged run must not carry the string PASS anywhere (Skeptic rule)
        summary["warp_validation"]["verdict"] = "within_limit"
    summary["exit_code"] = 0 if judged else EXIT_WARP_AC_NOT_PASSED  # every NOT_JUDGED run (warp AC fail/n-a, low_signal, exploratory) exits 3

    def gate(c: dict) -> dict:
        """compare() result -> reported result. Judged: verdicts as compare() gave them. Not judged: every 'verdict' key is NOT_JUDGED and the compare()
        verdicts move to ratio_reading (a reading of the ratios, never a pass)."""
        if judged:
            return c
        out = {}
        for k, v in c.items():
            if k == "verdict":
                out["ratio_reading"] = NEUTRAL_READING.get(v, v)  # within_margin / outside_margin / margin_undecided / n/a: never a pass/fail word
                out["verdict"] = "NOT_JUDGED"
            elif isinstance(v, dict):
                out[k] = gate(v)
            else:
                out[k] = v
        return out

    def exploratory(c: dict) -> dict:
        """post-hoc trusted subset: ratios only, no verdict of any kind."""
        return {"exploratory_ratio": {"mean": {k: c["mean"].get(k) for k in ("point", "lo", "hi")}, "p95": {k: c["p95"].get(k) for k in ("point", "lo", "hi")},
                                      "margins_not_applied": c["margins"], "n_pairs_both_ok": c["n_pairs_both_ok"], "boot": c["boot"],
                                      "label": "EXPLORATORY post-hoc subset (warp-trusted pairs, amendment 2); not a verdict, ratios only"}}

    trusted = [i for i, (r, u) in enumerate(zip(tw, tu)) if r["status"] == "ok" and u["status"] == "ok" and u["mean"] > 0 and r["mean"] / u["mean"] <= WARP_TRUST_RATIO]
    summary["trusted_pairs"] = {"rule": f"real-frame warped/unwarped <= {WARP_TRUST_RATIO} per pair (post-hoc, amendment 2)", "n": len(trusted), "of": len(who),
                                "rows": [[meta_rows[i]["cam"], meta_rows[i]["row_prev"], meta_rows[i]["row"]] for i in trusted]}
    summary["methods"] = {}
    for n in methods:
        c = T.compare(recs["raw"], recs[n], clips_l, ts, block_s=a.block_s, B=a.bootstrap_b, seed=a.bootstrap_seed)
        ch = T.compare(recs["raw_hole"], recs[n + "_hole"], clips_l, ts, block_s=a.block_s, B=a.bootstrap_b, seed=a.bootstrap_seed)
        entry = {"valid_static": gate(c), "hole_informational": gate({k: ch[k] for k in ("n_pairs_both_ok", "mean", "p95", "raw", "out")})}
        if trusted:
            ct = T.compare([recs["raw"][i] for i in trusted], [recs[n][i] for i in trusted], [clips_l[i] for i in trusted], [ts[i] for i in trusted],
                           block_s=a.block_s, B=a.bootstrap_b, seed=a.bootstrap_seed)
            entry.update(exploratory(ct))
        summary["methods"][n] = entry
    summary["bootstrap"] = boot_t.info
    summary["peak_rss_mb"] = round(peak_rss_mb(), 1)
    summary["wall_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: None if o is None else str(o)))
    with (out_dir / "pairs.jsonl").open("w") as fh:
        for i, r in enumerate(meta_rows):
            row = dict(r)
            for k in recs:
                x = recs[k][i]
                row[k] = {"status": x["status"], "n": x["n"], "mean": x["mean"], "p95": x["p95"]}
            fh.write(json.dumps(row) + "\n")
    (out_dir / "trace_warp.json").write_text(json.dumps(trace, indent=1))
    print(json.dumps({k: summary[k] for k in ("n_consecutive_pairs", "warp_validation", "raw", "low_signal", "judgement", "bootstrap", "peak_rss_mb", "wall_s")}, indent=1, default=str))

    def line(tag, c):
        v = c["verdict"]
        extra = f" (ratio reading {c['ratio_reading']})" if "ratio_reading" in c else ""
        mv, pv = c["mean"]["verdict"], c["p95"]["verdict"]
        return (f"{tag}: verdict {v}{extra}  mean ratio {c['mean'].get('point')} [{c['mean'].get('lo')}, {c['mean'].get('hi')}] ({mv}, margin {c['mean']['margin']})  "
                f"p95 ratio {c['p95'].get('point')} [{c['p95'].get('lo')}, {c['p95'].get('hi')}] ({pv}, margin {c['p95']['margin']})  pairs {c['n_pairs_both_ok']}/{c['n_pairs']}  eff_blocks {c['boot']['effective_blocks']}")
    print("trusted pairs:", summary["trusted_pairs"]["n"], "of", summary["trusted_pairs"]["of"])
    for n, v in summary["methods"].items():
        print(line(n + " [all pairs]", v["valid_static"]))
        if "exploratory_ratio" in v:
            e = v["exploratory_ratio"]
            print(f"{n} [trusted subset, EXPLORATORY, not a verdict]: mean ratio {e['mean']['point']} [{e['mean']['lo']}, {e['mean']['hi']}]  p95 ratio {e['p95']['point']} [{e['p95']['lo']}, {e['p95']['hi']}]")
    if summary["exit_code"]:
        print(f"not judged ({'; '.join(reasons)}): exit {summary['exit_code']}", file=sys.stderr)
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
