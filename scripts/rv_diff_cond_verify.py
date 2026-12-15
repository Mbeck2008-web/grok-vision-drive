#!/usr/bin/env python3
"""Verify an rv_diff_cond cache against its pairs (prereg docs/rv_diff_cond_prereg.md A1-A3, A6, A7, A10 + indicative numbers).

Runs AFTER the export, outside the held-out guard: it reads the target camera's own frame (A7: the pair builder's crop/resize of
it must equal the pair's target byte-for-byte) and its GT depth (indicative error only). Nothing here feeds the cache.
  python scripts/rv_diff_cond_verify.py --cache /workspace/rv_cond_cache --pairs-dir PAIRS --clip NAME=DIR ... --out R.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import rv_far_preview as P  # noqa: E402
from python.viz import rv_diff_cond as C  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402


def fit(img, crop, size, interp):
    y0, x0, hh, ww = (int(v) for v in crop)
    return cv2.resize(np.ascontiguousarray(img[y0:y0 + hh, x0:x0 + ww]), (size, size), interpolation=interp)


def gt_depth(clip, cam: str, row: int, crop, size: int) -> np.ndarray:
    """The held-out camera's own recorded depth (m, float32), cropped and nearest-resized to the pair grid; raises (never returns junk)."""
    dcm = cv2.imread(str(clip.frame_file(cam, row, "_depth")), cv2.IMREAD_UNCHANGED)
    if dcm is None:
        raise FileNotFoundError("GT depth png missing or unreadable")
    return fit(F.recorded_depth_to_m(dcm, clip.cams[cam]["far_m"]).astype(np.float32), crop, size, cv2.INTER_NEAREST)


GT_ERRORS = (KeyError, TypeError, ValueError, IndexError, OSError, cv2.error)


def refuse_holdout(man: dict, allow: bool) -> None:
    """Exit 2 before any target frame / GT depth is read when the manifest lists holdout files (parity with #361)."""
    ho = [e["file"] for e in man["files"] if str(e["file"]).split("/")[0] == "holdout"]
    if ho and not allow:
        print(f"refused: {len(ho)} holdout file(s) in the manifest (e.g. {ho[0]}); pass --allow-holdout to read their target / GT", file=sys.stderr)
        raise SystemExit(2)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--clip", action="append", required=True)
    ap.add_argument("--rerun-dir", default=None, help="a second export of some pairs: arrays must be byte-identical")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-holdout", action="store_true", help="read target frames / GT of holdout files (refused by default)")
    a = ap.parse_args(argv)
    cache, pairs_dir = Path(a.cache), Path(a.pairs_dir)
    clips = dict(s.split("=", 1) for s in a.clip)
    man = json.loads((cache / "manifest.json").read_text())
    refuse_holdout(man, a.allow_holdout)
    msha = hashlib.sha256((cache / "manifest.json").read_bytes()).hexdigest()
    gt_skipped: list = []
    fails: dict = {k: [] for k in ("sha", "A1", "A2", "A3", "A6", "A7")}
    n_pairs = len(list(pairs_dir.glob("*/*.npz")))
    a3_max, cov, rel_errs, per_cam = 0.0, [], [], {}
    loaded: dict = {}
    for e in man["files"]:
        f = cache / e["file"]
        name = e["file"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != e["sha256"]:
            fails["sha"].append(name)
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        pz = np.load(pairs_dir / meta["pair"], allow_pickle=False)
        pm = json.loads(str(pz["meta"]))
        s = int(pm["size"])
        d, b, g = z["depth"], z["bev"], z["geo"]
        if not (d.shape == (s, s) and b.shape == (s, s, 4) and g.shape == (s, s, 7) and d.dtype == b.dtype == g.dtype == np.float16):
            fails["A1"].append(name)
            continue
        d32, b32, g32 = d.astype(np.float32), b.astype(np.float32), g.astype(np.float32)
        hv = b32[..., 0]
        nan = np.isnan(hv)
        ok2 = (np.all((d32 == 0) | ((d32 >= 0.5) & (d32 <= 200))) and np.all(np.abs(hv[~nan]) <= 4) and np.all(b32[nan, 1:] == 0)
               and np.all((b32[..., 1:] >= 0) & (b32[..., 1:] <= 255)) and np.all(np.isfinite(g32))
               and g32[..., 0].min() >= 0 and g32[..., 0].max() <= 1 and set(np.unique(g32[..., 1])) <= {0, 1}
               and set(np.unique(g32[..., 6])) <= {0, 1} and np.all(np.abs(g32[..., 2:6]) <= 1)
               and np.array_equal(g32[..., 6] == 0, nan) and np.array_equal(g32[..., 1] > 0, d32 > 0)
               and np.all(g32[..., 0][d32 == 0] == 0) and np.all(g32[..., 2:6][nan] == 0))
        if not ok2:
            fails["A2"].append(name)
        err = float(np.abs(C.geo_planes(d32, b32) - g32).max())
        a3_max = max(a3_max, err)
        if err > 1e-3:
            fails["A3"].append(name)
        if meta["cam"] in meta["source_cams"] or meta["source_cams"] != sorted(pm.get("source_cams") or []):
            fails["A6"].append(name)
        cname = pm["clip"]
        if cname not in loaded:
            loaded.clear()
            loaded[cname] = P.Clip(Path(clips[cname]))
        clip = loaded[cname]
        cam, row = pm["cam"], int(pm["row"])
        bgr = cv2.imread(str(clip.frame_file(cam, row)), cv2.IMREAD_COLOR)
        tgt = fit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), pm["crop"], s, cv2.INTER_AREA)
        if tgt.tobytes() != pz["target"].tobytes():
            fails["A7"].append(name)
        layer = pz["layer"] if "layer" in pz.files else None
        unk = ~np.isin(layer, [1, 2, 3, 4]) if layer is not None else np.zeros((s, s), bool)
        cov.append({"pair": name, "depth": float((d32 > 0).mean()), "bev": float((~nan).mean()), "unknown_px": int(unk.sum()),
                    "depth_in_unknown": float((d32 > 0)[unk].mean()) if unk.any() else None,
                    "bev_in_unknown": float((~nan)[unk].mean()) if unk.any() else None})
        try:
            gt = gt_depth(clip, cam, row, pm["crop"], s)
            both = (d32 > 0) & np.isfinite(gt) & (gt > 0.5) & (gt <= 200)
            if both.sum() > 50:
                r = float(np.median(np.abs(d32[both] - gt[both]) / gt[both]))
                rel_errs.append(r)
                per_cam.setdefault(f"{cname}:{cam}", []).append(r)
            else:
                gt_skipped.append({"pair": name, "reason": f"only {int(both.sum())} px with both depth and GT (need > 50)"})
        except GT_ERRORS as ex:  # named, never silent
            gt_skipped.append({"pair": name, "reason": f"{type(ex).__name__}: {str(ex)[:100]}"})
    rerun = None
    if a.rerun_dir:
        rr = Path(a.rerun_dir)
        same, n = 0, 0
        for f in sorted(rr.glob("*/*.npz")):
            n += 1
            z0, z1 = np.load(cache / f.relative_to(rr), allow_pickle=False), np.load(f, allow_pickle=False)
            same += all(z0[k].tobytes() == z1[k].tobytes() for k in ("depth", "bev", "geo"))
        rerun = {"n": n, "byte_identical": same}
    med = lambda xs: float(np.median(xs)) if xs else None  # noqa: E731
    res = {"manifest_sha256": msha, "n_manifest": len(man["files"]), "n_pairs_dir": n_pairs, "total_bytes": man["total_bytes"],
           "fails": {k: len(v) for k, v in fails.items()}, "fail_examples": {k: v[:5] for k, v in fails.items() if v},
           "A3_max_abs": a3_max, "rerun": rerun, "gt_skipped_n": len(gt_skipped), "gt_skipped": gt_skipped,
           "indicative": {"depth_valid_frac_median": med([c["depth"] for c in cov]), "bev_valid_frac_median": med([c["bev"] for c in cov]),
                          "depth_in_unknown_median": med([c["depth_in_unknown"] for c in cov if c["depth_in_unknown"] is not None]),
                          "bev_in_unknown_median": med([c["bev_in_unknown"] for c in cov if c["bev_in_unknown"] is not None]),
                          "pairs_with_unknown_px": sum(1 for c in cov if c["unknown_px"]),
                          "gt_depth_rel_err_median": med(rel_errs), "gt_n": len(rel_errs),
                          "gt_depth_rel_err_by_cam": {k: [len(v), round(med(v), 4)] for k, v in sorted(per_cam.items())}},
           "coverage": cov}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "coverage"}, indent=1))


if __name__ == "__main__":
    main()
