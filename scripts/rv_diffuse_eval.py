#!/usr/bin/env python3
"""RV diffusion smoother eval (task 4, Breaker). CPU only, torch/diffusers NOT needed unless --method model.

Pairs: NPZ shards (keys rv HxWx3 uint8, valid HxW uint8, target HxWx3 uint8, meta json str {clip,t,cam,dt_s?};
optional mem HxWx3 + mem_valid HxW, labels HxW uint8). A shard may stack N pairs (leading axis, meta = json list).
Methods: identity (out = rv) | baseline (scripts/rv_diffuse_baselines.py if importable, else a LABELED local
fallback: cv2.inpaint TELEA on valid == 0 + bilateral) | model (gvd.rv_diffuse.model.RVSmoother, smooth(rv, valid, steps=K);
skipped with a message if it cannot be imported). --model-tag zeroshot|finetuned is a label; --model-checkpoint /
--model-adapter are passed to RVSmoother (keyword arguments checkpoint= / adapter=, only those its signature accepts).

Metrics (valid region vs hole region): PSNR, SSIM (gaussian 11/1.5), LPIPS-lite (numpy proxy, NOT LPIPS), seam score
(2D equivalent; #351's is depth geometry and is not on main), temporal flicker (consecutive outputs minus consecutive
targets, same clip, ordered by meta clip,t), latency (ms per frame p50/p95, per step = frame / K), peak RSS (whole
process, includes model load). rv_deviation = REPORT ONLY (valid px, low band sigma 4 and high band). The FAIL gate is
contradiction (mem, labels, label consistency), reported for valid and hole px separately. See gvd/rv_diffuse/metrics.py.

PRE-DECLARED LIMITS (rv_diff_eval_prereg.md r2, written 2026-12-15 05:28 CST BEFORE any measurement; never edit after measuring):
  A1 hole PSNR >= baseline + 1.0 dB  OR  hole LPIPS-lite <= 0.90 x baseline
  A2 valid PSNR >= baseline - 0.5 dB          A3 seam <= 1.05 x baseline
  A4 flicker_excess <= 2.0 levels and <= baseline's
  A5 CPU p50 ms/step <= 3000 (box usability only). IQU45 target <= 12.5 ms/step fp16, <= 4 GB VRAM, 1-4 steps: UNPROVEN here
  A6 peak RSS incl. model load <= 6.0 GB
  A7 contradiction FAIL if any set (valid or hole) of: mem frac > 0.05, label-colour frac > 0.10, label-consistency frac > 0.05.
     No mem/labels in the data => "n/a" (UNPROVEN), never PASS.
  D1 --split-manifest needs --split-sha; sha mismatch or val clip in train => refuse (exit 2)
  D2 |dt_s| > 0.05 s flagged; > 5 % flagged => TIME_OFFSET_WARN
Exit codes: 0 ok (a skipped model is exit 0, status "skipped"), 2 refused/bad input.
"""
from __future__ import annotations

import argparse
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

from gvd.rv_diffuse import metrics as M  # noqa: E402

DEFAULT_PAIRS = "/workspace/gvd-data/rv_diffuse/pairs/"
LIM = {
    "hole_psnr_margin_db": 1.0, "hole_lpips_ratio": 0.90, "valid_psnr_drop_db": 0.5, "seam_ratio": 1.05,
    "flicker_excess_max": 2.0, "cpu_ms_per_step_max": 3000.0, "peak_rss_mb_max": 6144.0,
    "mem_frac_max": 0.05, "label_frac_max": 0.10, "cons_frac_max": 0.05,
    "dt_limit_s": 0.05, "dt_warn_frac": 0.05,
}
IQU45_TARGET = "<= 12.5 ms/step fp16, <= 4 GB VRAM, 1-4 steps (not measurable on this box: UNPROVEN)"
_BASELINE_NAMES = ("smooth", "baseline", "run_baseline", "classical_baseline", "inpaint_bilateral", "smooth_rv")


class Refused(Exception):
    """Bad input or a failed data-integrity gate (exit 2)."""


# ---- pairs ------------------------------------------------------------------------------------------
def _meta(x):
    v = x.item() if x.ndim == 0 else x.tolist()
    if isinstance(v, bytes):
        v = v.decode()
    return json.loads(v) if isinstance(v, str) else v


def _one(src, rv, valid, target, meta, mem, mem_valid, labels, idx):
    if not isinstance(meta, dict):
        raise Refused(f"{src}: meta is not a json object")
    return {"src": f"{src}#{idx}", "rv": rv, "valid": valid, "target": target, "meta": meta,
            "mem": mem, "mem_valid": mem_valid, "labels": labels}


def load_pairs(pairs_dir):
    d = Path(pairs_dir)
    files = sorted(d.glob("*.npz"))
    if not files:
        raise Refused(f"no *.npz pair shards in {d}")
    out = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            for k in ("rv", "valid", "target", "meta"):
                if k not in z.files:
                    raise Refused(f"{f.name}: missing key {k}")
            rv, valid, target, meta = z["rv"], z["valid"], z["target"], _meta(z["meta"])
            opt = {k: (z[k] if k in z.files else None) for k in ("mem", "mem_valid", "labels")}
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
        for i in range(len(rv)):
            out.append(_one(f.name, rv[i], valid[i], target[i], meta[i],
                            None if opt["mem"] is None else opt["mem"][i],
                            None if opt["mem_valid"] is None else opt["mem_valid"][i],
                            None if opt["labels"] is None else opt["labels"][i], i))
    return out


def _tkey(p, i):
    t = p["meta"].get("t", i)
    try:
        return (str(p["meta"].get("clip", "")), 0, float(t), "")
    except (TypeError, ValueError):
        return (str(p["meta"].get("clip", "")), 1, 0.0, str(t))


def order_pairs(pairs):
    return [p for _, p in sorted(((_tkey(p, i), p) for i, p in enumerate(pairs)), key=lambda kp: kp[0])]


def select_pairs(pairs, manifest=None, split_sha=None):
    """Apply the frozen split. Returns (pairs, split_info). Raises Refused on a failed D1 gate."""
    if manifest is None:
        return order_pairs(pairs), {"frozen": False, "note": "NO split manifest: all pairs scored, AC UNPROVEN"}
    try:
        val, train = M.load_manifest(manifest, split_sha)
    except M.ManifestError as e:
        raise Refused(str(e))
    keep = [p for p in pairs if str(p["meta"].get("clip", "")) in val]
    if not keep:
        raise Refused(f"no pair belongs to a val clip (val clips: {sorted(val)})")
    n_train = sum(1 for p in pairs if str(p["meta"].get("clip", "")) in train)
    return order_pairs(keep), {"frozen": True, "manifest": str(manifest), "sha256": split_sha, "n_val_clips": len(val),
                               "n_pairs_val": len(keep), "n_pairs_train_skipped": n_train,
                               "n_pairs_in_neither": len(pairs) - len(keep) - n_train}


# ---- methods ----------------------------------------------------------------------------------------
def method_identity():
    return (lambda rv, valid: rv.copy()), {"impl": "identity"}


def fallback_baseline(rv, valid):
    """LABELED FALLBACK (not Historian's baseline): cv2.inpaint TELEA on valid == 0, then a light bilateral."""
    hole = (np.asarray(valid) == 0).astype(np.uint8) * 255
    filled = cv2.inpaint(rv, hole, 3, cv2.INPAINT_TELEA) if hole.any() else rv.copy()
    return cv2.bilateralFilter(filled, 5, 25, 5)


def method_baseline():
    try:
        import rv_diffuse_baselines as B  # type: ignore
    except ImportError:
        return fallback_baseline, {"impl": "FALLBACK local cv2.inpaint TELEA + bilateral (scripts/rv_diffuse_baselines.py not importable)"}
    for n in _BASELINE_NAMES:
        fn = getattr(B, n, None)
        if callable(fn):
            return (lambda rv, valid, _f=fn: _f(rv, valid)), {"impl": f"scripts/rv_diffuse_baselines.{n}"}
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
    """Pool {valid,hole}: {n_bad,n_px} over pairs. Returns {set: frac or None}, plus n."""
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


def contradiction_verdict(contra):
    """FAIL if any set of any check is over its limit; n/a (not a pass) when no check had data."""
    lims = {"mem": LIM["mem_frac_max"], "labels": LIM["label_frac_max"], "consistency": LIM["cons_frac_max"]}
    ran, fails = [], []
    for chk, lim in lims.items():
        for s in ("valid", "hole"):
            f = contra[chk][s]["frac"]
            if f is None:
                continue
            ran.append(f"{chk}/{s}")
            if f > lim:
                fails.append(f"{chk}/{s} {f:.4f} > {lim}")
    if not ran:
        return {"status": "n/a", "detail": "no mem, no labels in the pairs: contradiction not measured (UNPROVEN)", "checks_run": []}
    if fails:
        return {"status": "FAIL", "detail": "; ".join(fails), "checks_run": ran}
    return {"status": "PASS", "detail": "all measured checks within limits", "checks_run": ran}


def run_eval(pairs, smooth, steps=1, dt_limit=None):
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
    keys = ("psnr_valid", "psnr_hole", "ssim_valid", "ssim_hole", "lpips_lite_valid", "lpips_lite_hole", "seam")
    agg = {k: M.mean_or_none([r[k] for r in per]) for k in keys}
    dev = {}
    for band in ("total", "low", "high"):
        dev[band] = {m: M.mean_or_none([r["rv_deviation"][band][m] for r in per if r["rv_deviation"]]) for m in ("mean_abs_dev", "frac_over")}
    agg["rv_deviation"] = dev
    # flicker per clip (pairs are ordered by clip, t)
    by = {}
    for p, o in zip(pairs, outs):
        by.setdefault(str(p["meta"].get("clip", "")), []).append((o, p["target"]))
    fl = [f for f in (M.flicker([a for a, _ in g], [b for _, b in g]) for g in by.values()) if f]
    nfl = sum(f["n"] for f in fl)
    agg["flicker"] = ({k: sum(f[k] * f["n"] for f in fl) / nfl for k in ("out", "target", "excess")} | {"n": nfl}) if nfl else None
    contra = {"mem": _pool(per, "contradiction_mem"), "labels": _pool(per, "contradiction_labels"), "consistency": _pool_cons(per)}
    steady = lat[1:] if len(lat) >= 3 else lat
    return {
        "n_pairs": len(pairs), "steps_k": steps, "agg": agg, "contradiction": contra, "contradiction_verdict": contradiction_verdict(contra),
        "latency_ms": {"frame_p50": M.percentile(steady, 50), "frame_p95": M.percentile(steady, 95), "first_call": lat[0] if lat else None,
                       "per_step_p50": (M.percentile(steady, 50) / steps) if steady else None,
                       "note": "p50/p95 exclude the first call when >= 3 frames"},
        "dt_s": M.dt_stats([p["meta"].get("dt_s") for p in pairs], dt_limit),
    }


def ac_verdicts(res, base=None):
    """PASS/FAIL/UNPROVEN per pre-declared criterion. base = the baseline method's result (for A1-A4)."""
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
        a, b = res["agg"], base["agg"]

        def have(*xs):
            return all(x is not None for x in xs)

        if have(a["psnr_hole"], b["psnr_hole"], a["lpips_lite_hole"], b["lpips_lite_hole"]):
            m = a["psnr_hole"] - b["psnr_hole"]
            ok = m >= LIM["hole_psnr_margin_db"] or a["lpips_lite_hole"] <= LIM["hole_lpips_ratio"] * b["lpips_lite_hole"]
            g["A1_hole_quality"] = {"status": "PASS" if ok else "FAIL", "detail": f"hole PSNR margin {m:+.3f} dB (need >= {LIM['hole_psnr_margin_db']}) or LPIPS-lite {a['lpips_lite_hole']:.5f} vs 0.9 x {b['lpips_lite_hole']:.5f}"}
        else:
            g["A1_hole_quality"] = {"status": "UNPROVEN", "detail": "no hole px"}
        if have(a["psnr_valid"], b["psnr_valid"]):
            d = a["psnr_valid"] - b["psnr_valid"]
            g["A2_valid_no_regress"] = {"status": "PASS" if d >= -LIM["valid_psnr_drop_db"] else "FAIL", "detail": f"valid PSNR delta {d:+.3f} dB (need >= -{LIM['valid_psnr_drop_db']})"}
        else:
            g["A2_valid_no_regress"] = {"status": "UNPROVEN", "detail": "no valid px"}
        g["A3_seam"] = {"status": "PASS" if a["seam"] <= LIM["seam_ratio"] * b["seam"] else "FAIL", "detail": f"seam {a['seam']:.6f} vs {LIM['seam_ratio']} x {b['seam']:.6f}"}
        fa, fb = a["flicker"], b["flicker"]
        if fa and fb:
            ok = fa["excess"] <= LIM["flicker_excess_max"] and fa["excess"] <= fb["excess"]
            g["A4_flicker"] = {"status": "PASS" if ok else "FAIL", "detail": f"flicker excess {fa['excess']:+.4f} (limit {LIM['flicker_excess_max']}, baseline {fb['excess']:+.4f})"}
        else:
            g["A4_flicker"] = {"status": "UNPROVEN", "detail": "needs >= 2 frames per clip"}
    return g


def run_method(args, pairs, split):
    t_start = time.perf_counter()
    base = {"method": args.method, "tag": args.model_tag, "split": split}
    if args.method == "identity":
        fn, info = method_identity()
    elif args.method == "baseline":
        fn, info = method_baseline()
    else:
        fn, info = method_model(args.steps, args.model_checkpoint, args.model_adapter)
    if fn is None:
        return {**base, "status": "skipped", **info}
    load_s = time.perf_counter() - t_start
    steps = args.steps if args.method == "model" else 1
    res = run_eval(pairs, fn, steps)
    res.update({**base, "status": "ok", "load_s": load_s, "peak_rss_mb": peak_rss_mb(), **info})
    res["gates"] = ac_verdicts(res)
    return res


# ---- reporting ---------------------------------------------------------------------------------------
def _f(x, n=4):
    return "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def table(results):
    names = [f"{r['method']}{':' + r['tag'] if r.get('tag') else ''}" for r in results]
    rows = []

    def add(label, fn):
        rows.append([label] + [("skipped" if r.get("status") != "ok" else fn(r)) for r in results])

    for k, lab in (("psnr_valid", "PSNR valid dB"), ("psnr_hole", "PSNR hole dB"), ("ssim_valid", "SSIM valid"), ("ssim_hole", "SSIM hole"),
                   ("lpips_lite_valid", "LPIPS-lite valid (proxy)"), ("lpips_lite_hole", "LPIPS-lite hole (proxy)"), ("seam", "seam (2D equiv)")):
        add(lab, lambda r, k=k: _f(r["agg"][k]))
    add("flicker excess", lambda r: _f(r["agg"]["flicker"]["excess"]) if r["agg"]["flicker"] else "n/a")
    for band in ("low", "high", "total"):
        add(f"rv_dev {band} (report only)", lambda r, b=band: f"{_f(r['agg']['rv_deviation'][b]['mean_abs_dev'])} / {_f(r['agg']['rv_deviation'][b]['frac_over'])}")
    for chk in ("mem", "labels", "consistency"):
        for s in ("valid", "hole"):
            add(f"contradiction {chk}/{s} frac", lambda r, c=chk, s=s: _f(r["contradiction"][c][s]["frac"]))
    add("contradiction verdict", lambda r: r["contradiction_verdict"]["status"])
    add("K steps", lambda r: str(r["steps_k"]))
    add("latency ms/frame p50 / p95", lambda r: f"{_f(r['latency_ms']['frame_p50'], 2)} / {_f(r['latency_ms']['frame_p95'], 2)}")
    add("latency ms/step p50", lambda r: _f(r["latency_ms"]["per_step_p50"], 2))
    add("peak RSS MB (incl. load)", lambda r: _f(r["peak_rss_mb"], 1))
    out = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


def gates_text(results):
    base = next((r for r in results if r["method"] == "baseline" and r.get("status") == "ok"), None)
    lines = []
    for r in results:
        if r.get("status") != "ok" or r["method"] in ("identity", "baseline"):
            continue
        lines.append(f"### {r['method']}:{r.get('tag') or ''} vs baseline ({base['impl'] if base else 'NO BASELINE RUN'})")
        for k, v in ac_verdicts(r, base).items():
            lines.append(f"- {k}: **{v['status']}** — {v['detail']}")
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
    ap.add_argument("--steps", type=int, default=1, help="sampler steps K (model only)")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--split-manifest", default=None)
    ap.add_argument("--split-sha", default=None)
    ap.add_argument("--out", default=None, help="write JSON here")
    ap.add_argument("--compare", default=None, help="comma list: identity,baseline,model:zeroshot,model:finetuned=ADAPTER or *.json result files")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.steps < 1:
            raise Refused("--steps must be >= 1")
        if args.split_sha and not args.split_manifest:
            raise Refused("--split-sha without --split-manifest")
        if args.compare:
            return _compare(args)
        pairs = load_pairs(args.pairs_dir)
        pairs, split = select_pairs(pairs, args.split_manifest, args.split_sha)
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
        print(table([res]))
        for k, v in res["gates"].items():
            print(f"{k}: {v['status']} - {v['detail']}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


def _compare(args):
    runs = _parse_compare(args.compare)
    results = []
    with tempfile.TemporaryDirectory(prefix="rv-eval-") as td:
        for i, (name, tag, adapter, _unused) in enumerate(runs):
            if name == "json":
                results.append(json.loads(Path(tag).read_text()))
                continue
            outp = Path(td) / f"r{i}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "--pairs-dir", args.pairs_dir, "--method", name, "--steps", str(args.steps), "--out", str(outp)]
            for flag, val in (("--model-tag", tag), ("--model-checkpoint", args.model_checkpoint), ("--model-adapter", adapter or args.model_adapter),
                              ("--split-manifest", args.split_manifest), ("--split-sha", args.split_sha),
                              ("--max-pairs", str(args.max_pairs) if args.max_pairs else None)):
                if val is not None:
                    cmd += [flag, val]
            p = subprocess.run(cmd, capture_output=True, text=True)  # one process per method: clean peak RSS
            if p.returncode != 0:
                raise Refused(f"{name}:{tag}: child exit {p.returncode}: {p.stderr.strip()[-400:]}")
            results.append(json.loads(outp.read_text()))
    for r in results:
        if r.get("status") != "ok":
            print(f"SKIP {r['method']}:{r.get('tag') or ''}: {r.get('skipped')}")
    ok = [r for r in results if r.get("status") == "ok"]
    print(table(ok if ok else results))
    print()
    print(gates_text(results))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
