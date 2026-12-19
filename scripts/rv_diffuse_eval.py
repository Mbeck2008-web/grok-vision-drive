#!/usr/bin/env python3
"""RV diffusion smoother eval (task 4, Breaker). CPU only, torch/diffusers NOT needed unless --method model.

Pairs: NPZ shards (keys rv HxWx3 uint8, valid HxW uint8, target HxWx3 uint8, meta json str {clip,t,cam,dt_s?};
optional mem HxWx3 + mem_valid HxW, labels (or label) HxW uint8; unknown keys such as layer are ignored). A shard may stack N
pairs (leading axis, meta = json list). Shards are found recursively (pairs/train/, pairs/val/).
Methods: identity (out = rv) | baseline (--baseline-script PATH, e.g. Historian's rv_diffuse_baselines.py smooth_baseline; else
scripts/rv_diffuse_baselines.py if importable; else a LABELED local fallback: cv2.inpaint TELEA on valid == 0 + bilateral) |
model (gvd.rv_diffuse.model.RVSmoother, smooth(rv, valid, steps=K); skipped with a message if it cannot be imported).
--model-tag zeroshot|finetuned is a label; --model-checkpoint / --model-adapter are passed to RVSmoother (keyword arguments
checkpoint= / adapter=, only those its signature accepts).

Split: --split-manifest PATH (default: pairs-dir/rv_diffuse_split.json, then ROOT/data/rv_diffuse_split.json; none found = an
UNFROZEN run, AC unproven) with --expected-split-sha (default = Tracer's frozen manifest, below). Mismatch, val clip in train,
a train clip under val/ (or the reverse) => REFUSED. Optional manifest key "holdout": those pairs are never read unless
--allow-holdout. --tuned-clips (default clip015, plus manifest tuned_on): a run that scores one is labelled
"INDICATIVE — tuned-on clip" and the FINAL AC is NOT JUDGED; the final AC is judged on holdout only.

Metrics (valid region vs hole region): PSNR, SSIM (gaussian 11/1.5), LPIPS-lite (numpy proxy, NOT LPIPS), seam score
(2D equivalent; #351's is depth geometry and is not on main), temporal flicker (consecutive outputs minus consecutive
targets per (clip, cam) stream ordered by t), latency (ms per frame p50/p95, per step = frame / K), peak RSS (whole
process, includes model load). rv_deviation = REPORT ONLY (valid px, low band sigma 4 and high band). The FAIL gate is
contradiction (mem, labels, label consistency), reported for valid and hole px separately. See gvd/rv_diffuse/metrics.py.
Every headline metric carries a 95 % circular moving-block bootstrap interval (gvd/rv_diffuse/bootstrap.py): blocks of
--block-s seconds (3.0) of contiguous time slots inside each clip, 2000 resamples, seed 20261215. Margins are judged on the
conservative bound of the paired interval.

PRE-DECLARED LIMITS (rv_diff_eval_prereg.md r2 + r3 addendum, written BEFORE any measurement on real pairs; never edit after measuring):
  A1 lower bound of hole PSNR delta >= +1.0 dB  OR  upper bound of (lpips_hole - 0.90 x baseline lpips_hole) <= 0
  A2 lower bound of valid PSNR delta >= -0.5 dB     A3 upper bound of (seam - 1.05 x baseline seam) <= 0
  A4 upper bound of flicker_excess <= 2.0 levels and upper bound of (excess - baseline excess) <= 0
  A5 CPU p50 ms/step <= 3000 (box usability only). IQU45 target <= 12.5 ms/step fp16, <= 4 GB VRAM, 1-4 steps: UNPROVEN here
  A6 peak RSS incl. model load <= 6.0 GB
  A7 contradiction FAIL if any set (valid or hole) of: mem frac > 0.05, label-colour frac > 0.10, label-consistency frac > 0.05
     (point value); PASS only if the interval's upper bound is also within the limit, else UNPROVEN.
     No mem/labels in the data => "n/a" (UNPROVEN), never PASS.
  D1 manifest sha mismatch or val clip in train => refuse (exit 2)
  D2 |dt_s| > 0.05 s flagged; > 5 % flagged => TIME_OFFSET_WARN
Exit codes: 0 ok (a skipped model is exit 0, status "skipped"), 2 refused/bad input.
3 verdict NOT JUDGED: fewer than 10 effective blocks, or block length != 3.0 s (prereg amendment 1).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gvd.rv_diffuse import bootstrap as BS  # noqa: E402
from gvd.rv_diffuse import metrics as M  # noqa: E402

DEFAULT_PAIRS = "/workspace/gvd-data/rv_diffuse/pairs/"
DEFAULT_SPLIT_SHA = "651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8"   # Tracer's frozen manifest (origin/gvd/rv-diff-pairs f6f1cf3)
DEFAULT_TUNED = "clip015"
INDICATIVE = "INDICATIVE — tuned-on clip"
LIM = {
    "hole_psnr_margin_db": 1.0, "hole_lpips_ratio": 0.90, "valid_psnr_drop_db": 0.5, "seam_ratio": 1.05,
    "flicker_excess_max": 2.0, "cpu_ms_per_step_max": 3000.0, "peak_rss_mb_max": 6144.0,
    "mem_frac_max": 0.05, "label_frac_max": 0.10, "cons_frac_max": 0.05,
    "dt_limit_s": 0.05, "dt_warn_frac": 0.05,
}
IQU45_TARGET = "<= 12.5 ms/step fp16, <= 4 GB VRAM, 1-4 steps (not measurable on this box: UNPROVEN)"
_BASELINE_NAMES = ("smooth_baseline", "smooth", "baseline", "run_baseline", "classical_baseline", "inpaint_bilateral", "smooth_rv")
_SPLIT_DIRS = ("train", "val", "holdout")


class Refused(Exception):
    """Bad input or a failed data-integrity gate (exit 2)."""


# ---- pairs ------------------------------------------------------------------------------------------
def _meta(x):
    v = x.item() if x.ndim == 0 else x.tolist()
    if isinstance(v, bytes):
        v = v.decode()
    return json.loads(v) if isinstance(v, str) else v


def _read_shard(f, meta_only=False):
    """Lazy NPZ read: the meta member first; the arrays only when meta_only is False."""
    with np.load(f, allow_pickle=False) as z:
        if "meta" not in z.files:
            raise Refused(f"{Path(f).name}: missing key meta")
        meta = _meta(z["meta"])
        if meta_only:
            return meta, None
        for k in ("rv", "valid", "target"):
            if k not in z.files:
                raise Refused(f"{Path(f).name}: missing key {k}")
        arr = {k: z[k] for k in ("rv", "valid", "target")}
        for k in ("mem", "mem_valid", "labels", "label"):
            if k in z.files:
                arr["labels" if k == "label" else k] = z[k]
        return meta, arr


def _expand(f, meta, arr, split_dir):
    rv, valid, target = arr["rv"], arr["valid"], arr["target"]
    opt = {k: arr.get(k) for k in ("mem", "mem_valid", "labels")}
    if rv.ndim == 3:
        rv, valid, target = rv[None], valid[None], target[None]
        meta = [meta]
        opt = {k: (None if v is None else v[None]) for k, v in opt.items()}
    elif rv.ndim != 4:
        raise Refused(f"{f.name}: rv must be HxWx3 or NxHxWx3, got {rv.shape}")
    if isinstance(meta, dict):
        meta = [meta] * len(rv)
    if len(meta) != len(rv) or len(valid) != len(rv) or len(target) != len(rv):
        raise Refused(f"{f.name}: rv/valid/target/meta lengths differ")
    out = []
    for i in range(len(rv)):
        if not isinstance(meta[i], dict):
            raise Refused(f"{f.name}: meta is not a json object")
        out.append({"src": f"{f.name}#{i}", "split_dir": split_dir, "rv": rv[i], "valid": valid[i], "target": target[i], "meta": meta[i],
                    "mem": None if opt["mem"] is None else opt["mem"][i],
                    "mem_valid": None if opt["mem_valid"] is None else opt["mem_valid"][i],
                    "labels": None if opt["labels"] is None else opt["labels"][i]})
    return out


def _clips_of(meta):
    ms = meta if isinstance(meta, list) else [meta]
    return {str(m.get("clip", "")) for m in ms if isinstance(m, dict)}


def load_pairs(pairs_dir, manifest=None, allow_holdout=False, stats=None):
    """Load pair shards. manifest = M.load_manifest(...) dict or None (None: load everything).
    With a manifest only val clips (and holdout clips when allow_holdout) have their ARRAYS read; holdout shards are skipped
    after reading their meta member only. A shard under val/ with a non-val clip, under train/ with a non-train clip, or under
    holdout/ with a non-holdout clip is a leak => Refused."""
    d = Path(pairs_dir)
    files = sorted(p for p in d.rglob("*.npz"))
    if not files:
        raise Refused(f"no *.npz pair shards in {d}")
    st = stats if stats is not None else {}
    st.update({"n_files": len(files), "n_loaded": 0, "n_skipped_train": 0, "n_skipped_holdout": 0, "n_skipped_other": 0})
    out = []
    for f in files:
        sdir = f.parent.name if f.parent.name in _SPLIT_DIRS else None
        if manifest is None:
            meta, arr = _read_shard(f)
            out.extend(_expand(f, meta, arr, sdir))
            st["n_loaded"] += 1
            continue
        meta, _unused = _read_shard(f, meta_only=True)
        clips = _clips_of(meta)
        want = {"val": manifest["val"], "train": manifest["train"], "holdout": manifest["holdout"]}
        if sdir is not None and not clips <= want[sdir]:
            raise Refused(f"leak: {f.name} sits under {sdir}/ but its clip {sorted(clips - want[sdir])} is not a {sdir} clip in the manifest")
        if clips & manifest["holdout"] and not allow_holdout:
            st["n_skipped_holdout"] += 1
            continue
        if clips & manifest["train"] and not clips & (manifest["val"] | (manifest["holdout"] if allow_holdout else set())):
            st["n_skipped_train"] += 1
            continue
        if not clips & (manifest["val"] | (manifest["holdout"] if allow_holdout else set())):
            st["n_skipped_other"] += 1
            continue
        meta, arr = _read_shard(f)
        out.extend(_expand(f, meta, arr, sdir))
        st["n_loaded"] += 1
    return out, st


def _t(p, i):
    try:
        return float(p["meta"].get("t", i))
    except (TypeError, ValueError):
        return float(i)


def _tkey(p, i):
    t = p["meta"].get("t", i)
    cam = str(p["meta"].get("cam", ""))
    try:
        return (str(p["meta"].get("clip", "")), 0, float(t), "", cam)
    except (TypeError, ValueError):
        return (str(p["meta"].get("clip", "")), 1, 0.0, str(t), cam)


def order_pairs(pairs):
    return [p for _, p in sorted(((_tkey(p, i), p) for i, p in enumerate(pairs)), key=lambda kp: kp[0])]


def find_manifest(pairs_dir):
    for c in (Path(pairs_dir) / "rv_diffuse_split.json", Path(pairs_dir) / "split.json", ROOT / "data" / "rv_diffuse_split.json"):
        if c.is_file():
            return c
    return None


def prepare(pairs_dir, manifest_path=None, expected_sha=None, allow_holdout=False, tuned_clips=DEFAULT_TUNED):
    """Frozen-split load. Returns (ordered pairs, split_info). Raises Refused on a failed D1 gate."""
    if manifest_path is None:
        manifest_path = find_manifest(pairs_dir)
    stats = {}
    if manifest_path is None:
        pairs, _unused = load_pairs(pairs_dir, None, False, stats)
        man = None
    else:
        try:
            man = M.load_manifest(manifest_path, expected_sha or DEFAULT_SPLIT_SHA)
        except M.ManifestError as e:
            raise Refused(str(e))
        pairs, _unused = load_pairs(pairs_dir, man, allow_holdout, stats)
        if not pairs:
            raise Refused(f"no pair belongs to a val clip (val clips: {sorted(man['val'])})")
    tuned = {c.strip() for c in str(tuned_clips or "").split(",") if c.strip()} | (man["tuned_on"] if man else set())
    clips = sorted({str(p["meta"].get("clip", "")) for p in pairs})
    hit = sorted(set(clips) & tuned)
    holdout_run = bool(man) and allow_holdout and set(clips) <= man["holdout"] and bool(clips)
    info = {"frozen": man is not None, "manifest": None if manifest_path is None else str(manifest_path),
            "sha256": None if man is None else (expected_sha or DEFAULT_SPLIT_SHA), "scored_clips": clips,
            "allow_holdout": bool(allow_holdout), "holdout_pairs_read": bool(allow_holdout and man and man["holdout"] & set(clips)),
            "loader": stats, "scored_on": "holdout" if holdout_run else "val",
            "label": (f"{INDICATIVE} ({', '.join(hit)}); not a held-out result" if hit else None),
            "final_ac": "judged on holdout only" if holdout_run else "NOT JUDGED (no holdout run: final AC is judged on holdout only)"}
    if man is None:
        info["note"] = "NO split manifest: all pairs scored, AC UNPROVEN"
    else:
        info.update({"n_val_clips": len(man["val"]), "n_holdout_clips": len(man["holdout"])})
    return order_pairs(pairs), info


# ---- methods ----------------------------------------------------------------------------------------
def method_identity():
    return (lambda rv, valid: rv.copy()), {"impl": "identity"}


def fallback_baseline(rv, valid):
    """LABELED FALLBACK (not Historian's baseline): cv2.inpaint TELEA on valid == 0, then a light bilateral."""
    hole = (np.asarray(valid) == 0).astype(np.uint8) * 255
    filled = cv2.inpaint(rv, hole, 3, cv2.INPAINT_TELEA) if hole.any() else rv.copy()
    return cv2.bilateralFilter(filled, 5, 25, 5)


def _load_module_from_path(path):
    path = Path(path)
    if not path.is_file():
        raise Refused(f"--baseline-script not found: {path}")
    spec = importlib.util.spec_from_file_location("rv_diffuse_baselines_ext", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rv_diffuse_baselines_ext"] = mod
    spec.loader.exec_module(mod)
    return mod, hashlib.sha256(path.read_bytes()).hexdigest()


def method_baseline(script=None):
    sha = None
    if script is not None:
        B, sha = _load_module_from_path(script)
        where = str(script)
    else:
        try:
            import rv_diffuse_baselines as B  # type: ignore
        except ImportError:
            return fallback_baseline, {"impl": "FALLBACK local cv2.inpaint TELEA + bilateral (scripts/rv_diffuse_baselines.py not importable)"}
        where = "scripts/rv_diffuse_baselines"
    for n in _BASELINE_NAMES:
        fn = getattr(B, n, None)
        if callable(fn):
            return (lambda rv, valid, _f=fn: _f(rv, valid)), {"impl": f"{where}.{n}" + (f" sha256={sha}" if sha else "")}
    return fallback_baseline, {"impl": "FALLBACK local (rv_diffuse_baselines has none of " + ",".join(_BASELINE_NAMES) + ")"}


def method_model(steps, checkpoint=None, adapter=None):
    """Returns (smooth_fn, info) or (None, {"skipped": reason})."""
    try:
        from gvd.rv_diffuse.model import RVSmoother
    except Exception as e:  # ImportError, or torch/diffusers missing inside the module
        return None, {"skipped": f"gvd.rv_diffuse.model.RVSmoother not importable: {type(e).__name__}: {e}"}
    params = inspect.signature(RVSmoother).parameters
    kw = {}
    if checkpoint is not None and "checkpoint" in params:
        kw["checkpoint"] = checkpoint
    if adapter is not None and "adapter" in params:
        kw["adapter"] = adapter
    if (checkpoint is not None and "checkpoint" not in params) or (adapter is not None and "adapter" not in params):
        return None, {"skipped": f"RVSmoother{tuple(params)} takes no checkpoint=/adapter= keyword but one was given"}
    model = RVSmoother(**kw)
    if hasattr(model, "eval"):
        model.eval()
    return (lambda rv, valid: model.smooth(rv, valid, steps=steps)), {"impl": "gvd.rv_diffuse.model.RVSmoother", "kwargs": {k: str(v) for k, v in kw.items()}}


# ---- resources ---------------------------------------------------------------------------------------
def peak_rss_mb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except ImportError:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 * 1024.0)
    except ImportError:
        return None


# ---- evaluation --------------------------------------------------------------------------------------
def _pool(per_pair, key):
    """Pool {valid,hole}: {n_bad,n_px} over pairs. Returns {set: {n_bad, n_px, frac}}."""
    res = {}
    for s in ("valid", "hole"):
        bad = sum(p[key][s]["n_bad"] for p in per_pair if p[key] and p[key][s])
        n = sum(p[key][s]["n_px"] for p in per_pair if p[key] and p[key][s])
        res[s] = {"n_bad": bad, "n_px": n, "frac": (bad / n) if n else None}
    return res


def _pool_cons(per_pair):
    res = {}
    for s in ("valid", "hole"):
        bad = sum(p["label_consistency"][s]["n_inconsistent"] for p in per_pair if p["label_consistency"])
        n = sum(p["label_consistency"][s]["n_entries"] for p in per_pair if p["label_consistency"])
        res[s] = {"n_inconsistent": bad, "n_entries": n, "frac": (bad / n) if n else None}
    return res


def contradiction_verdict(contra, ci=None):
    """FAIL if the point value of any set of any check is over its limit. PASS needs the interval's upper bound within the limit too
    (when ci is given), else UNPROVEN. n/a (not a pass) when no check had data."""
    lims = {"mem": LIM["mem_frac_max"], "labels": LIM["label_frac_max"], "consistency": LIM["cons_frac_max"]}
    ran, fails, straddle = [], [], []
    for chk, lim in lims.items():
        for s in ("valid", "hole"):
            f = contra[chk][s]["frac"]
            if f is None:
                continue
            ran.append(f"{chk}/{s}")
            if f > lim:
                fails.append(f"{chk}/{s} {f:.4f} > {lim}")
                continue
            c = None if ci is None else (ci.get(chk) or {}).get(s)
            if c is not None and c["hi"] > lim:
                straddle.append(f"{chk}/{s} {f:.4f} (upper bound {c['hi']:.4f} > {lim})")
    if not ran:
        return {"status": "n/a", "detail": "no mem, no labels in the pairs: contradiction not measured (UNPROVEN)", "checks_run": []}
    if fails:
        return {"status": "FAIL", "detail": "; ".join(fails), "checks_run": ran}
    if straddle:
        return {"status": "UNPROVEN", "detail": "interval straddles the limit: " + "; ".join(straddle), "checks_run": ran}
    return {"status": "PASS", "detail": "all measured checks within limits", "checks_run": ran}


def _series(per, key, sub=None):
    out = []
    for r in per:
        v = r[key]
        if sub is not None:
            for s in sub:
                v = None if v is None else v[s]
        out.append(v)
    return out


def run_eval(pairs, smooth, steps=1, dt_limit=None, block_s=BS.DEFAULT_BLOCK_S, B=BS.DEFAULT_B, seed=BS.DEFAULT_SEED):
    """pairs: ordered list of pair dicts. smooth(rv, valid) -> HxWx3 uint8. Returns the metrics dict (no gates)."""
    dt_limit = LIM["dt_limit_s"] if dt_limit is None else dt_limit
    per, lat, outs = [], [], []
    for p in pairs:
        rv, v, tgt = M.check_pair(p["rv"], p["valid"], p["target"])
        t0 = time.perf_counter()
        out = smooth(rv.copy(), v.astype(np.uint8))
        lat.append((time.perf_counter() - t0) * 1000.0)
        try:
            out = M.check_image("method output", out)
        except ValueError as e:
            raise Refused(str(e))
        if out.shape != rv.shape:
            raise Refused(f"method output: shape {out.shape} != rv {rv.shape}")
        outs.append(out)
        per.append(M.pair_metrics(rv, v, tgt, out, p.get("mem"), p.get("mem_valid"), p.get("labels")))
    n = len(pairs)
    keys = ("psnr_valid", "psnr_hole", "ssim_valid", "ssim_hole", "lpips_lite_valid", "lpips_lite_hole", "seam")
    series = {k: [r[k] for r in per] for k in keys}
    agg = {k: M.mean_or_none(series[k]) for k in keys}
    for band in ("total", "low", "high"):
        series[f"rvdev_{band}"] = [r["rv_deviation"][band]["mean_abs_dev"] if r["rv_deviation"] else None for r in per]
    agg["rv_deviation"] = {band: {"mean_abs_dev": M.mean_or_none(series[f"rvdev_{band}"]),
                                  "frac_over": M.mean_or_none([r["rv_deviation"][band]["frac_over"] for r in per if r["rv_deviation"]])}
                           for band in ("total", "low", "high")}
    # flicker: one stream per (clip, cam), ordered by t (pairs arrive ordered by clip, t, cam)
    streams, fl_out, fl_tgt, fl_exc = {}, [None] * n, [None] * n, [None] * n
    for i, p in enumerate(pairs):
        streams.setdefault((str(p["meta"].get("clip", "")), str(p["meta"].get("cam", ""))), []).append(i)
    gaps = []
    for ids in streams.values():
        for a, b in zip(ids, ids[1:]):
            f = M.flicker([outs[a], outs[b]], [pairs[a]["target"], pairs[b]["target"]])
            fl_out[b], fl_tgt[b], fl_exc[b] = f["out"], f["target"], f["excess"]
            gaps.append(abs(_t(pairs[b], b) - _t(pairs[a], a)))
    series.update({"flicker_out": fl_out, "flicker_target": fl_tgt, "flicker_excess": fl_exc})
    nf = sum(1 for x in fl_exc if x is not None)
    agg["flicker"] = {"out": M.mean_or_none(fl_out), "target": M.mean_or_none(fl_tgt), "excess": M.mean_or_none(fl_exc), "n": nf,
                      "median_gap_s": float(np.median(gaps)) if gaps else None} if nf else None
    contra = {"mem": _pool(per, "contradiction_mem"), "labels": _pool(per, "contradiction_labels"), "consistency": _pool_cons(per)}
    cser = {}
    for chk, key in (("mem", "contradiction_mem"), ("labels", "contradiction_labels")):
        for s in ("valid", "hole"):
            cser[f"{chk}_{s}_bad"] = _series(per, key, (s, "n_bad"))
            cser[f"{chk}_{s}_n"] = _series(per, key, (s, "n_px"))
    for s in ("valid", "hole"):
        cser[f"consistency_{s}_bad"] = _series(per, "label_consistency", (s, "n_inconsistent"))
        cser[f"consistency_{s}_n"] = _series(per, "label_consistency", (s, "n_entries"))
    series.update(cser)
    # block bootstrap
    clips = [str(p["meta"].get("clip", "")) for p in pairs]
    ts = [_t(p, i) for i, p in enumerate(pairs)]
    boot = BS.Boot(clips, ts, block_s, B, seed)
    ci = {k: boot.ci(series[k]) for k in keys}
    ci.update({f"rvdev_{b}": boot.ci(series[f"rvdev_{b}"]) for b in ("total", "low", "high")})
    ci.update({k: boot.ci(series[k]) for k in ("flicker_out", "flicker_target", "flicker_excess")})
    ci["contradiction"] = {chk: {s: boot.ci(cser[f"{chk}_{s}_bad"], cser[f"{chk}_{s}_n"]) for s in ("valid", "hole")} for chk in ("mem", "labels", "consistency")}
    steady = lat[1:] if len(lat) >= 3 else lat
    return {
        "n_pairs": n, "steps_k": steps, "agg": agg, "ci": ci, "bootstrap": boot.info, "series": series,
        "pair_meta": {"clip": clips, "cam": [str(p["meta"].get("cam", "")) for p in pairs], "t": ts, "src": [p.get("src") for p in pairs]},
        "contradiction": contra, "contradiction_verdict": contradiction_verdict(contra, ci["contradiction"]),
        "latency_ms": {"frame_p50": M.percentile(steady, 50), "frame_p95": M.percentile(steady, 95), "first_call": lat[0] if lat else None,
                       "per_step_p50": (M.percentile(steady, 50) / steps) if steady else None,
                       "note": "p50/p95 exclude the first call when >= 3 frames"},
        "dt_s": M.dt_stats([p["meta"].get("dt_s") for p in pairs], dt_limit),
    }


def paired_bounds(res, base):
    """Paired block-bootstrap intervals of candidate vs baseline (same pairs, same resamples)."""
    if res["pair_meta"] != base["pair_meta"]:
        raise Refused("candidate and baseline scored different pair lists: no paired interval")
    b = res["bootstrap"]
    boot = BS.Boot(res["pair_meta"]["clip"], res["pair_meta"]["t"], b["block_s"], b["resamples"], b["seed"])
    s, o = res["series"], base["series"]
    return {
        "psnr_hole_delta": boot.ci_diff(s["psnr_hole"], o["psnr_hole"]),
        "psnr_valid_delta": boot.ci_diff(s["psnr_valid"], o["psnr_valid"]),
        "lpips_hole_excess": boot.ci_diff(s["lpips_lite_hole"], o["lpips_lite_hole"], LIM["hole_lpips_ratio"]),
        "seam_excess": boot.ci_diff(s["seam"], o["seam"], LIM["seam_ratio"]),
        "flicker_excess": boot.ci(s["flicker_excess"]),
        "flicker_delta": boot.ci_diff(s["flicker_excess"], o["flicker_excess"]),
    }


def _fmt(c, n=3):
    return "n/a" if c is None else f"{c['point']:.{n}f} [{c['lo']:.{n}f}, {c['hi']:.{n}f}]"


def ac_verdicts(res, base=None, bounds=None):
    """PASS/FAIL/UNPROVEN per pre-declared criterion. base = the baseline method's result; A1-A4 are judged on the conservative
    bound of the paired block-bootstrap interval (bounds, computed from the two series when not given)."""
    g = {}
    c = res["contradiction_verdict"]
    g["A7_contradiction"] = {"status": {"n/a": "UNPROVEN"}.get(c["status"], c["status"]), "detail": c["detail"]}
    rss = res.get("peak_rss_mb")
    g["A6_peak_rss"] = {"status": "UNPROVEN" if rss is None else ("PASS" if rss <= LIM["peak_rss_mb_max"] else "FAIL"), "detail": f"{rss} MB (limit {LIM['peak_rss_mb_max']}, incl. model load)"}
    ps = res["latency_ms"]["per_step_p50"]
    g["A5_cpu_latency"] = {"status": "UNPROVEN" if ps is None else ("PASS" if ps <= LIM["cpu_ms_per_step_max"] else "FAIL"), "detail": f"{ps} ms/step p50 (limit {LIM['cpu_ms_per_step_max']}); IQU45 target {IQU45_TARGET}"}
    dts = res.get("dt_s")
    if dts is not None:
        g["D2_time_offset"] = {"status": "FAIL" if dts["frac_over"] > LIM["dt_warn_frac"] else "PASS", "detail": f"{dts['n_over']}/{dts['n']} pairs |dt_s| > {dts['limit_s']} s"}
    if not res.get("split", {}).get("frozen"):
        g["D1_frozen_split"] = {"status": "UNPROVEN", "detail": "no split manifest: AC cannot be claimed"}
    if base is not None:
        if bounds is None:
            bounds = paired_bounds(res, base) if res.get("series") and base.get("series") else {}
        unp = {"status": "UNPROVEN", "detail": "no paired interval (missing series or no usable pair)"}
        bh, bl = bounds.get("psnr_hole_delta"), bounds.get("lpips_hole_excess")
        if bh is None and bl is None:
            g["A1_hole_quality"] = dict(unp)
        else:
            ok = (bh is not None and bh["lo"] >= LIM["hole_psnr_margin_db"]) or (bl is not None and bl["hi"] <= 0.0)
            g["A1_hole_quality"] = {"status": "PASS" if ok else "FAIL",
                                    "detail": f"hole PSNR delta {_fmt(bh)} dB (lower bound must be >= {LIM['hole_psnr_margin_db']}) or lpips_hole - {LIM['hole_lpips_ratio']} x base {_fmt(bl, 5)} (upper bound must be <= 0)"}
        bv = bounds.get("psnr_valid_delta")
        g["A2_valid_no_regress"] = dict(unp) if bv is None else {"status": "PASS" if bv["lo"] >= -LIM["valid_psnr_drop_db"] else "FAIL", "detail": f"valid PSNR delta {_fmt(bv)} dB (lower bound must be >= -{LIM['valid_psnr_drop_db']})"}
        bs = bounds.get("seam_excess")
        g["A3_seam"] = dict(unp) if bs is None else {"status": "PASS" if bs["hi"] <= 0.0 else "FAIL", "detail": f"seam - {LIM['seam_ratio']} x base {_fmt(bs, 5)} (upper bound must be <= 0)"}
        fe, fd = bounds.get("flicker_excess"), bounds.get("flicker_delta")
        if fe is None or fd is None:
            g["A4_flicker"] = {"status": "UNPROVEN", "detail": "needs >= 2 frames per (clip, cam) stream"}
        else:
            ok = fe["hi"] <= LIM["flicker_excess_max"] and fd["hi"] <= 0.0
            g["A4_flicker"] = {"status": "PASS" if ok else "FAIL", "detail": f"flicker excess {_fmt(fe)} (upper bound must be <= {LIM['flicker_excess_max']}); vs baseline {_fmt(fd)} (upper bound must be <= 0)"}
    return g


def blocks_not_judged(res):
    """None when the run has enough blocks at the fixed block length, else the 'NOT JUDGED: ...' reason."""
    b = res.get("bootstrap")
    if res.get("exploratory"):
        return "NOT JUDGED: NOT AC (exploratory bootstrap parameters)"
    if not b:
        return "NOT JUDGED: result has no bootstrap block info (missing bootstrap key)"
    if "effective_blocks" not in b or "block_s" not in b:
        return "NOT JUDGED: bootstrap block info incomplete (effective_blocks / block_s missing)"
    if float(b["block_s"]) != BS.DEFAULT_BLOCK_S:
        return f"NOT JUDGED: block length {b['block_s']} s is not the fixed {BS.DEFAULT_BLOCK_S} s"
    if int(b["effective_blocks"]) < BS.MIN_BLOCKS:
        return f"NOT JUDGED: {b['effective_blocks']} blocks < {BS.MIN_BLOCKS}"
    return None


def not_judged_reason(res):
    """None when the AC of this result is actually judged (a holdout run with enough blocks at the fixed block length),
    else the 'NOT JUDGED: ...' reason. Every NOT JUDGED exits 3."""
    why = blocks_not_judged(res)
    if why:
        return why
    if res.get("split", {}).get("scored_on") != "holdout":
        return "NOT JUDGED: " + str(res.get("split", {}).get("final_ac", "no holdout run: final AC is judged on holdout only"))
    fa = res.get("final_ac")
    if isinstance(fa, dict) and fa.get("status") == "NOT JUDGED":
        return str(fa.get("detail") or "NOT JUDGED")  # stored verdict of a loaded result
    return None


def verdict_exit(results):
    """Exit code of the verdict: 3 when an ok result is NOT JUDGED (block rule, missing bootstrap info, exploratory, or not a
    holdout run), else 0. Exit 0 only when the AC is judged on the holdout."""
    return 3 if any(r.get("status") == "ok" and not_judged_reason(r) for r in results) else 0


def _is_judged(res):
    """True only when this result's AC is actually judged: a holdout run with enough blocks at the fixed block length whose
    stored final_ac (if present) is a judged status. A result loaded from an old JSON may carry a stale final_ac."""
    return not not_judged_reason(res)


def _run_judged(results):
    """A report (single method or compare) is judged only when every ok result in it is judged."""
    ok = [r for r in results if r.get("status") == "ok"]
    return bool(ok) and all(_is_judged(r) for r in ok)


def verdict_word(status, judged):
    """Gate status as printed. Under NOT JUDGED the judged verdict words are replaced by within_limit/over_limit."""
    if judged:
        return status
    return {"PASS": "within_limit", "FAIL": "over_limit"}.get(status, status)


def final_verdict(res, gates):
    """The final AC is judged on holdout only. Amendment 1 (prereg_amend1): fewer than MIN_BLOCKS effective blocks => NOT JUDGED,
    and a block length other than the pre-registered 3.0 s => NOT JUDGED (blocks are never shrunk after the fact)."""
    why = blocks_not_judged(res)
    if why:
        return {"status": "NOT JUDGED", "detail": why}
    if res.get("split", {}).get("scored_on") != "holdout":
        return {"status": "NOT JUDGED", "detail": res.get("split", {}).get("final_ac", "no holdout run")}
    st = {v["status"] for v in gates.values()}
    return {"status": "FAIL" if "FAIL" in st else ("PASS" if st == {"PASS"} else "UNPROVEN"), "detail": "holdout run"}


def run_method(args, pairs, split):
    t_start = time.perf_counter()
    base = {"method": args.method, "tag": args.model_tag, "split": split, "label": split.get("label")}
    if args.method == "identity":
        fn, info = method_identity()
    elif args.method == "baseline":
        fn, info = method_baseline(args.baseline_script)
    else:
        fn, info = method_model(args.steps, args.model_checkpoint, args.model_adapter)
    if fn is None:
        return {**base, "status": "skipped", **info}
    load_s = time.perf_counter() - t_start
    steps = args.steps if args.method == "model" else 1
    res = run_eval(pairs, fn, steps, block_s=args.block_s, B=args.bootstrap_b, seed=args.bootstrap_seed)
    res.update({**base, "status": "ok", "load_s": load_s, "peak_rss_mb": peak_rss_mb(), **info})
    res["exploratory"] = bool(getattr(args, "exploratory", False))
    res["gates"] = ac_verdicts(res)
    res["final_ac"] = final_verdict(res, res["gates"])
    return res


# ---- reporting ---------------------------------------------------------------------------------------
def _f(x, n=4):
    return "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def _cell(ci, point, n=4):
    if ci is None:
        return _f(point, n)
    return f"{ci['point']:.{n}f} [{ci['lo']:.{n}f}, {ci['hi']:.{n}f}]"


def banner(results):
    lines = []
    if any(r.get("exploratory") for r in results):
        lines.append("**NOT AC — exploratory bootstrap parameters (not the prereg 3.0 s / 2000 / seed 20261215); verdict NOT JUDGED**")
    for r in results:
        if r.get("label"):
            lines.append(f"**{r['label']}** — {r['method']}{':' + r['tag'] if r.get('tag') else ''}")
    b = next((r.get("bootstrap") for r in results if r.get("bootstrap")), None)
    bkeys = ("block_s", "block_slots", "median_dt_s", "n_slots", "n_pairs", "effective_blocks", "resamples", "seed")
    if b and any(k not in b for k in bkeys):
        lines.append("bootstrap block info incomplete in a loaded result (" + ", ".join(k for k in bkeys if k not in b) + " missing); verdict NOT JUDGED")
    elif b:
        lines.append(f"95 % circular moving-block bootstrap: block {b['block_s']} s = {b['block_slots']} slots (median dt {_f(b['median_dt_s'], 3)} s), "
                     f"{b['n_slots']} slots / {b['n_pairs']} pairs, effective blocks {b['effective_blocks']}, B={b['resamples']}, seed {b['seed']}")
        if b.get("warning"):
            lines.append(f"WARNING: {b['warning']}")
    return "\n".join(lines)


def table(results, judged=None):
    names = [f"{r['method']}{':' + r['tag'] if r.get('tag') else ''}" for r in results]
    rows = []

    def add(label, fn):
        rows.append([label] + [("skipped" if r.get("status") != "ok" else fn(r)) for r in results])

    for k, lab in (("psnr_valid", "PSNR valid dB"), ("psnr_hole", "PSNR hole dB"), ("ssim_valid", "SSIM valid"), ("ssim_hole", "SSIM hole"),
                   ("lpips_lite_valid", "LPIPS-lite valid (proxy)"), ("lpips_lite_hole", "LPIPS-lite hole (proxy)"), ("seam", "seam (2D equiv)")):
        add(lab, lambda r, k=k: _cell(r["ci"][k], r["agg"][k]))
    add("flicker excess", lambda r: _cell(r["ci"]["flicker_excess"], r["agg"]["flicker"]["excess"] if r["agg"]["flicker"] else None))
    for band in ("low", "high", "total"):
        add(f"rv_dev {band} mean abs (report only)", lambda r, b=band: _cell(r["ci"][f"rvdev_{b}"], r["agg"]["rv_deviation"][b]["mean_abs_dev"]))
    for chk in ("mem", "labels", "consistency"):
        for s in ("valid", "hole"):
            add(f"contradiction {chk}/{s} frac", lambda r, c=chk, s=s: _cell(r["ci"]["contradiction"][c][s], r["contradiction"][c][s]["frac"]))
    add("contradiction verdict", lambda r: verdict_word(r["contradiction_verdict"]["status"], _run_judged(results) if judged is None else judged))
    add("K steps", lambda r: str(r["steps_k"]))
    add("latency ms/frame p50 / p95", lambda r: f"{_f(r['latency_ms']['frame_p50'], 2)} / {_f(r['latency_ms']['frame_p95'], 2)}")
    add("latency ms/step p50", lambda r: _f(r["latency_ms"]["per_step_p50"], 2))
    add("peak RSS MB (incl. load)", lambda r: _f(r["peak_rss_mb"], 1))
    out = ["| metric (mean [95 % CI]) | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


EXPECTED_CAMS = ("pillarL", "pillarR", "chase")  # chase is out of scope this round: always listed, n=0 => n/a


def camera_breakdown(res, expected=EXPECTED_CAMS):
    """Per-camera rows for one result: every expected camera plus every camera seen. A camera with 0 pairs is n/a, n=0."""
    cams = list(expected) + sorted({c for c in res["pair_meta"]["cam"] if c not in expected})
    rows = []
    for cam in cams:
        idx = [i for i, c in enumerate(res["pair_meta"]["cam"]) if c == cam]
        row = {"cam": cam, "n": len(idx)}
        for k in ("psnr_valid", "psnr_hole", "ssim_valid", "ssim_hole", "lpips_lite_hole", "seam"):
            vals = [res["series"][k][i] for i in idx if res["series"][k][i] is not None]
            row[k] = float(np.mean(vals)) if vals else None
        rows.append(row)
    return rows


def camera_table(results, expected=EXPECTED_CAMS):
    lines = ["", "per-camera breakdown (point means, no CI; a camera with 0 pairs is n/a, n=0; chase is out of scope this round)"]
    lines.append("| method | cam | n | PSNR valid | PSNR hole | SSIM valid | SSIM hole | LPIPS-lite hole | seam |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        if r.get("status") != "ok":
            continue
        rows = camera_breakdown(r, expected)
        r["per_camera"] = rows
        name = f"{r['method']}{':' + r['tag'] if r.get('tag') else ''}"
        for row in rows:
            cells = [_f(row[k]) if row["n"] else "n/a" for k in ("psnr_valid", "psnr_hole", "ssim_valid", "ssim_hole", "lpips_lite_hole", "seam")]
            lines.append(f"| {name} | {row['cam']} | {row['n']} | " + " | ".join(cells) + " |")
    return chr(10).join(lines)


def gates_text(results):
    base = next((r for r in results if r["method"] == "baseline" and r.get("status") == "ok"), None)
    lines = []
    for r in results:
        if r.get("status") != "ok" or r["method"] in ("identity", "baseline"):
            continue
        lines.append(f"### {r['method']}:{r.get('tag') or ''} vs baseline ({base['impl'] if base else 'NO BASELINE RUN'})")
        if r.get("label"):
            lines.append(f"**{r['label']}**")
        g = ac_verdicts(r, base)
        fv = final_verdict(r, g)
        # judged only if the recomputed verdict, the stored verdict of a loaded result, and the whole report are judged
        judged = fv["status"] != "NOT JUDGED" and _is_judged(r) and _run_judged(results)
        for k, v in g.items():
            lines.append(f"- {k}: **{verdict_word(v['status'], judged)}** — {v['detail']}")
        if judged:
            lines.append(f"- FINAL AC: **{fv['status']}** — {fv['detail']}")
        else:
            why = fv["detail"] if fv["status"] == "NOT JUDGED" else (not_judged_reason(r) or "NOT JUDGED: another result in this report is NOT JUDGED")
            lines.append(f"- FINAL AC: **NOT JUDGED** — {why}")
    return "\n".join(lines)


# ---- CLI ---------------------------------------------------------------------------------------------
def _parse_compare(spec):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if item.endswith(".json"):
            out.append(("json", item, None, None))
            continue
        name, _, tail = item.partition(":")
        tag, _, adapter = tail.partition("=")
        if name not in ("identity", "baseline", "model"):
            raise Refused(f"--compare: unknown method {name!r} in {item!r}")
        out.append((name, tag or None, adapter or None, None))
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs-dir", default=DEFAULT_PAIRS)
    ap.add_argument("--method", choices=("identity", "baseline", "model"), default="identity")
    ap.add_argument("--model-tag", default=None, help="label, e.g. zeroshot / finetuned")
    ap.add_argument("--model-checkpoint", default=None)
    ap.add_argument("--model-adapter", default=None)
    ap.add_argument("--baseline-script", default=None, help="path to Historian's rv_diffuse_baselines.py (loaded from the path, never merged)")
    ap.add_argument("--steps", type=int, default=1, help="sampler steps K (model only)")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--split-manifest", default=None)
    ap.add_argument("--expected-split-sha", default=DEFAULT_SPLIT_SHA)
    ap.add_argument("--allow-holdout", action="store_true", help="read the manifest's holdout pairs (final AC run only)")
    ap.add_argument("--tuned-clips", default=DEFAULT_TUNED, help="comma list: results on these clips are INDICATIVE")
    ap.add_argument("--block-s", type=float, default=BS.DEFAULT_BLOCK_S)
    ap.add_argument("--bootstrap-b", type=int, default=BS.DEFAULT_B)
    ap.add_argument("--bootstrap-seed", type=int, default=BS.DEFAULT_SEED)
    ap.add_argument("--out", default=None, help="write JSON here")
    ap.add_argument("--exploratory", action="store_true", help="allow non-prereg --block-s/--bootstrap-b/--bootstrap-seed; output is labelled NOT AC and the verdict is NOT JUDGED")
    ap.add_argument("--compare", default=None, help="comma list: identity,baseline,model:zeroshot,model:finetuned=ADAPTER or *.json result files")
    return ap


def prereg_param_mismatch(args):
    """Bootstrap parameters that differ from the pre-registered ones (amendment 1 / Skeptic fix d)."""
    bad = []
    for flag, got, want in (("--block-s", float(args.block_s), BS.DEFAULT_BLOCK_S), ("--bootstrap-b", int(args.bootstrap_b), BS.DEFAULT_B),
                            ("--bootstrap-seed", int(args.bootstrap_seed), BS.DEFAULT_SEED)):
        if got != want:
            bad.append(f"{flag} {got} != prereg {want}")
    return bad


def report_view(res, judged_override=None):
    """Copy of a result for the JSON report. Under NOT JUDGED the gate statuses are written as within_limit/over_limit, never PASS/FAIL."""
    if res.get("status") != "ok":
        return res
    judged = _is_judged(res) if judged_override is None else judged_override
    if judged:
        return res
    out = dict(res)
    why = not_judged_reason(res)
    if "final_ac" in out and (out.get("final_ac") or {}).get("status") != "NOT JUDGED":
        # stale verdict stored in an old JSON, or a judged result inside a report that is NOT JUDGED as a whole
        out["final_ac"] = {"status": "NOT JUDGED", "detail": why or "NOT JUDGED: another result in this report is NOT JUDGED"}
    if "gates" in res:
        out["gates"] = {k: {**v, "status": verdict_word(v["status"], False)} for k, v in res["gates"].items()}
    if "contradiction_verdict" in out:
        out["contradiction_verdict"] = {**out["contradiction_verdict"], "status": verdict_word(out["contradiction_verdict"]["status"], False)}
    out["gate_status_words"] = "within_limit/over_limit (NOT JUDGED: verdict words are not used)"
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    bad = prereg_param_mismatch(args)
    if bad and not args.exploratory:
        print("REFUSED: bootstrap parameters are fixed by the prereg in AC/verdict mode (" + "; ".join(bad) + "). "
              "Pass --exploratory to run them as a NOT AC exploratory run.", file=sys.stderr)
        return 2
    try:
        if args.steps < 1:
            raise Refused("--steps must be >= 1")
        if args.compare:
            return _compare(args)
        pairs, split = prepare(args.pairs_dir, args.split_manifest, args.expected_split_sha, args.allow_holdout, args.tuned_clips)
        if args.max_pairs > 0:
            pairs = pairs[:args.max_pairs]
        res = run_method(args, pairs, split)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    if res["status"] == "skipped":
        print(f"SKIP {args.method}: {res['skipped']}")
    else:
        print(f"{res['method']} {res.get('tag') or ''} impl={res['impl']} n={res['n_pairs']} K={res['steps_k']}")
        print(banner([res]))
        print(table([res]))
        print(camera_table([res]))
        judged = res["final_ac"]["status"] != "NOT JUDGED"
        for k, v in res["gates"].items():
            print(f"{k}: {verdict_word(v['status'], judged)} - {v['detail']}")
        print(f"FINAL AC: {res['final_ac']['status']} - {res['final_ac']['detail']}")
        if not_judged_reason(res):
            print(f"VERDICT REFUSED: {not_judged_reason(res)} (metrics above are indicative only)")
    if args.out:
        res["verdict_exit"] = verdict_exit([res]) if res["status"] == "ok" else 0
        Path(args.out).write_text(json.dumps(report_view(res), indent=1, ensure_ascii=False))
    return verdict_exit([res]) if res["status"] == "ok" else 0


def _compare(args):
    runs = _parse_compare(args.compare)
    results = []
    with tempfile.TemporaryDirectory(prefix="rv-eval-") as td:
        for i, (name, tag, adapter, _unused) in enumerate(runs):
            if name == "json":
                results.append(json.loads(Path(tag).read_text()))
                continue
            outp = Path(td) / f"r{i}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--pairs-dir", args.pairs_dir, "--method", name, "--steps", str(args.steps), "--out", str(outp),
                   "--expected-split-sha", args.expected_split_sha, "--tuned-clips", args.tuned_clips, "--block-s", str(args.block_s),
                   "--bootstrap-b", str(args.bootstrap_b), "--bootstrap-seed", str(args.bootstrap_seed)]
            if args.allow_holdout:
                cmd.append("--allow-holdout")
            if args.exploratory:
                cmd.append("--exploratory")
            for flag, val in (("--model-tag", tag), ("--model-checkpoint", args.model_checkpoint), ("--model-adapter", adapter or args.model_adapter),
                              ("--split-manifest", args.split_manifest), ("--baseline-script", args.baseline_script),
                              ("--max-pairs", str(args.max_pairs) if args.max_pairs else None)):
                if val is not None:
                    cmd += [flag, val]
            p = subprocess.run(cmd, capture_output=True, text=True)  # one process per method: clean peak RSS
            if p.returncode not in (0, 3):  # 3 = verdict NOT JUDGED (< 10 blocks): results are still written
                raise Refused(f"{name}:{tag}: child exit {p.returncode}: {p.stderr.strip()[-400:]}")
            results.append(json.loads(outp.read_text()))
    for r in results:
        if r.get("status") != "ok":
            print(f"SKIP {r['method']}:{r.get('tag') or ''}: {r.get('skipped')}")
    ok = [r for r in results if r.get("status") == "ok"]
    print(banner(ok))
    print(table(ok if ok else results))
    print()
    print(gates_text(results))
    print(camera_table(ok))
    code = verdict_exit(ok)
    if code:
        why = sorted({not_judged_reason(r) for r in ok if not_judged_reason(r)})
        print(f"VERDICT REFUSED: {'; '.join(why)} (metrics above are indicative only)")
    if args.out:
        rj = _run_judged(results)
        Path(args.out).write_text(json.dumps([report_view(r, rj) for r in results], indent=1, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
