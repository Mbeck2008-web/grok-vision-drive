#!/usr/bin/env python3
"""Zero-shot RVSmoother (pretrained few-step SDXS, no LoRA) on Tracer's val pairs, CPU, 1 step: latency + RSS + NPZ outputs.

Reads pairs through gvd.rv_diffuse.data.iter_split with a sha256-pinned split manifest (only "train"/"val" are read, only val is
processed; the manifest is read from a git ref read-only or from a file). Writes one NPZ per pair with the shared-contract keys
(rv, valid, target, meta, + layer/mem_valid when the pair has them) plus "out" (HxWx3 uint8, same shape as rv), and report.json.
--backend baseline runs the OpenCV floor (scripts/rv_diffuse_baselines.py, smooth-valid) on the same pairs for a latency comparison.

  nice -n 10 python scripts/rv_diffuse_zeroshot.py --crop 256 --out /workspace/gvd-data/rv_diffuse/zeroshot/sdxs/256 --threads 6
Crop N != pair size resizes the pair to NxN (bicubic rv/target, nearest valid/layer/mem_valid); Tracer's val pairs are 256 px, so
crop 512 is a x2 upsample (labelled in the report as 'resized_from').
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd.rv_diffuse.data import iter_split, load_split_manifest, save_pair  # noqa: E402
from gvd.rv_diffuse.lock import MODES as LOCK_MODES, apply_lock, drawn_mask, hole_mask, smooth_crops  # noqa: E402

# split v2 (Tracer 1a95f3f, dt-filtered pairs, empty holdout). v1 = 651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8 (frozen,
# pass it with --manifest-sha and --manifest-ref origin/gvd/rv-diff-pairs:data/rv_diffuse_split.json). Only the holdout clip IDS are compared (overlap refusal in data.load_split_manifest); no holdout content is read.
PINNED_SPLIT_SHA = "b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a"
DEFAULT_MANIFEST_REF = "origin/gvd/rv-diff-pairs:data/rv_diffuse_split_v2.json"
MAX_THREADS = 6


def clamp_threads(n: int) -> int:
    return max(1, min(MAX_THREADS, int(n)))


def peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def cur_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None


def resize_pair(p: dict, crop: int) -> dict:
    h = p["rv"].shape[0]
    if h == crop and p["rv"].shape[1] == crop:
        return p
    out = dict(p)
    for k in ("rv", "target"):
        out[k] = cv2.resize(p[k], (crop, crop), interpolation=cv2.INTER_CUBIC if crop > h else cv2.INTER_AREA)
    for k in ("valid", "layer", "mem_valid", "tri"):
        if k in p and p[k] is not None:
            out[k] = cv2.resize(p[k], (crop, crop), interpolation=cv2.INTER_NEAREST)
    return out


def pair_name(p: dict, i: int) -> str:
    m = p["meta"]
    row = m.get("row", i)
    return f"{m['clip']}__{m['cam']}__r{int(row):05d}"


def percentile(xs, q):
    return float(np.percentile(np.asarray(xs, np.float64), q)) if len(xs) else None


def count_params(smoother) -> int | None:
    try:
        return int(sum(p.numel() for p in smoother.backbone.parameters()))
    except Exception:  # noqa: BLE001
        return None


TIMEOUT_DEFAULT = "default"  # sentinel: do not pass timeout_s, the smoother keeps its own default (#361 fallback.DEFAULT_TIMEOUT_S = 10 s)


def parse_timeout(v):
    """--timeout-s: 'default' -> sentinel (unchanged behaviour), 'none' -> None (no timeout, slow CPU frames are measured not replaced), else seconds > 0."""
    if v is None or isinstance(v, (int, float)):
        if v is not None and float(v) <= 0:
            raise ValueError("--timeout-s must be 'default', 'none' or seconds > 0")
        return None if v is None else float(v)
    t = str(v).strip().lower()
    if t == TIMEOUT_DEFAULT:
        return TIMEOUT_DEFAULT
    if t == "none":
        return None
    x = float(t)
    if x <= 0:
        raise ValueError("--timeout-s must be 'default', 'none' or seconds > 0")
    return x


def timeout_label(t):
    return TIMEOUT_DEFAULT if isinstance(t, str) else ("none" if t is None else float(t))


def _norm_status(st) -> dict | None:
    if not isinstance(st, dict) or "fallback" not in st:
        return None
    return {"applied": st.get("applied"), "fallback": bool(st["fallback"]), "reason": st.get("reason"), "error": st.get("error")}


def call_smoother(smoother, r, t, steps, kw):
    """smoother.smooth with the call status (#361 contract, rv_diff_model_1856e78.md): return_status=True first, else last_smooth_status / last_status
    read after a plain call. Returns (out, status); status is None when the smoother offers none (counted as unavailable, never as healthy)."""
    try:
        has_rs = "return_status" in inspect.signature(smoother.smooth).parameters
    except (TypeError, ValueError):
        has_rs = False
    if has_rs:
        res = smoother.smooth(r, t, steps=steps, return_status=True, **kw)
        out, st = res if isinstance(res, tuple) and len(res) == 2 else (res, None)
        return out, _norm_status(st)
    for a in ("last_smooth_status", "last_status"):  # clear a stale status so an old value is never read for this call
        try:
            setattr(smoother, a, None)
        except (AttributeError, TypeError):
            pass
    out = smoother.smooth(r, t, steps=steps, **kw)
    st = getattr(smoother, "last_smooth_status", None)
    if st is None:
        st = getattr(smoother, "last_status", None)
    return out, _norm_status(st)


def run_zeroshot(pairs_dir, out_dir, crop, smoother, manifest_path, manifest_sha, *, backend="sdxs", threads=6, warmup=1, limit=None,
                 steps=1, rss_after_load_mb=None, nice=0, split_ref=None, lock="hard", crop_holes=True, timeout_s=TIMEOUT_DEFAULT) -> dict:
    """Smooth every val pair, write NPZs + report.json, return the report. Refuses a manifest whose sha256 is not the pinned one.
    Every smoother call's status (applied / fallback + reason, per frame and per crop) is recorded in report.json: a run that fell back is not a measurement
    of the model (judge and crop verdict print NOT JUDGED). timeout_s: 'default' (not passed), None (disabled) or seconds."""
    timeout_s = parse_timeout(timeout_s)
    skw = {} if timeout_s == TIMEOUT_DEFAULT else {"timeout_s": timeout_s}
    splits = load_split_manifest(manifest_path, manifest_sha)  # ValueError before anything is written
    threads = clamp_threads(threads)
    if nice:
        try:
            os.nice(nice)
        except (AttributeError, OSError):
            pass
    cv2.setNumThreads(threads)
    if backend != "baseline":
        import torch

        torch.set_num_threads(threads)
    out_dir = Path(out_dir)
    pairs = list(iter_split(pairs_dir, splits, "val"))
    if limit:
        pairs = pairs[: int(limit)]
    if not pairs:
        raise ValueError(f"no val pairs under {pairs_dir}")
    n_total = len(pairs)
    src_size = int(pairs[0]["rv"].shape[0])
    split_version = json.loads(Path(manifest_path).read_bytes()).get("version")  # only the scalar version; no other key is read
    if backend == "baseline":
        from rv_diffuse_baselines import smooth_baseline

        def run1(p):
            # same drawn-pixel lock as the SDXS path (--lock), so --lock is never silently ignored by the baseline
            return apply_lock(smooth_baseline(p["rv"], p["valid"]), p["rv"], drawn_mask(valid=p["valid"], layer=p.get("layer")), lock)
    else:
        def run1(p):
            # the smoother only locks the tri-state's VALID px (observed); the locked px (layers 1,3,4; GVD ruling) are what must not be repainted
            # (docs/rv_diffuse_lock_prereg.md): composite with rv on them, hard by default.
            # crop_holes (docs/rv_diffuse_crop_prereg.md): the model runs only on padded crops around the {0,2} holes (none -> no call)
            def fn(r, t):
                o, st = call_smoother(smoother, r, t, steps, skw)
                cur_calls.append(st)
                return o

            cur_calls.clear()
            if crop_holes:
                out, plan = smooth_crops(fn, p["rv"], p["tri"], hole_mask(layer=p.get("layer"), valid=p["valid"]))
            else:
                out, plan = fn(p["rv"], p["tri"]), {"mode": "off", "area_frac": 1.0}
            plans.append(plan)
            frame_calls.append(list(cur_calls))
            return apply_lock(out, p["rv"], drawn_mask(valid=p["valid"], layer=p.get("layer")), lock)

    plans: list[dict] = []
    cur_calls: list = []
    frame_calls: list = []
    load0 = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    t0 = time.perf_counter()
    for i in range(max(0, warmup)):
        run1(resize_pair(pairs[i % len(pairs)], crop))
    warm_s = time.perf_counter() - t0 if warmup else 0.0
    warm_fb = sum(1 for fc in frame_calls for st in fc if st is None or st["fallback"])
    del plans[:], frame_calls[:]
    out_dir.mkdir(parents=True, exist_ok=True)
    lat, cpu, names = [], [], []
    n_nolayer = 0
    status_rows, no_hole, l5 = [], [], {"px": 0, "outside": 0, "equal_rv": 0, "frames": 0}
    for i, p in enumerate(pairs):
        q = resize_pair(p, crop)
        n_nolayer += int(q.get("layer") is None)
        t, c = time.perf_counter(), time.process_time()
        out = run1(q)
        lat.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c)  # CPU seconds summed over threads: less load-dependent than wall time
        assert out.dtype == np.uint8 and out.shape == q["rv"].shape, (out.dtype, out.shape)
        name = pair_name(q, i)
        names.append(name)
        if backend != "baseline":
            plan, calls = plans[-1], frame_calls[-1]
            H, W = q["rv"].shape[:2]
            boxes = plan["boxes"] if plan["mode"] == "crops" else [(0, H, 0, W)]
            status_rows.append({"name": name, "mode": plan["mode"], "calls": [
                {"box": [int(v) for v in b], **(st or {"applied": None, "fallback": None, "reason": "status unavailable", "error": None})} for b, st in zip(boxes, calls)]})
            if not hole_mask(layer=q.get("layer"), valid=q["valid"]).any():
                no_hole.append(name)
            if q.get("layer") is not None and (q["layer"] == 5).any():
                m5 = q["layer"] == 5
                cov = np.zeros((H, W), bool)
                if plan["mode"] == "crops":
                    for y0, y1, x0, x1 in plan["boxes"]:
                        cov[y0:y1, x0:x1] = True
                elif plan["mode"] != "skip":
                    cov[:] = True
                l5["px"] += int(m5.sum())
                l5["outside"] += int((m5 & ~cov).sum())
                l5["equal_rv"] += int((m5 & (out == q["rv"]).all(axis=2)).sum())
                l5["frames"] += 1
        extra = {k: q[k] for k in ("layer", "mem_valid") if k in q}
        np.savez_compressed(out_dir / f"{name}.npz", rv=q["rv"], valid=q["valid"], target=q["target"], meta=np.array(json.dumps(q["meta"])),
                            out=out, **extra)
    peak = peak_rss_mb()
    n_par = count_params(smoother) if backend != "baseline" else None
    rep = {"n": len(lat), "crop": int(crop), "resized_from": src_size if src_size != crop else None, "backend": backend, "steps": int(steps), "lock": lock,
           "p50_s": round(percentile(lat, 50), 4), "p95_s": round(percentile(lat, 95), 4), "max_s": round(max(lat), 4),
           "min_s": round(min(lat), 4), "cpu_p50_s": round(percentile(cpu, 50), 4), "cpu_p95_s": round(percentile(cpu, 95), 4), "mean_s": round(float(np.mean(lat)), 4), "warmup_s": round(warm_s, 3), "warmup_n": int(warmup),
           "threads": threads, "nice": nice, "load_start": load0, "load_end": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
           "peak_rss_mb": peak, "rss_after_load_mb": rss_after_load_mb, "params": n_par, "split_sha256": manifest_sha, "split_ref": split_ref, "split_version": split_version,
           "val_pair_count": len(pairs), "val_pair_count_total": n_total, "indicative_only": True,
           "lock_mask_source": "layer codes {1,3,4}" if not n_nolayer else f"valid>0 FALLBACK on {n_nolayer} of {len(pairs)} frames (no layer codes)", "frames_without_layer": n_nolayer,
           "note": "val = clip015, contaminated (used to tune #357/#351): indicative only, never a pass/fail on quality", "pairs_dir": str(pairs_dir),
           "files": names[:3] + (["..."] if len(names) > 3 else []), "per_frame_s": [round(x, 4) for x in lat]}
    if backend != "baseline":
        sts = [c for row in status_rows for c in row["calls"]]
        rep["timeout_s"] = timeout_label(timeout_s)
        try:
            from gvd.rv_diffuse import fallback as _FB

            rep["timeout_s_effective"] = None if timeout_s is None else (_FB.DEFAULT_TIMEOUT_S if timeout_s == TIMEOUT_DEFAULT else timeout_s)
        except ImportError:
            rep["timeout_s_effective"] = None if timeout_s is None else (None if timeout_s == TIMEOUT_DEFAULT else timeout_s)
        rep["model_calls"] = len(sts)
        rep["fallback_calls"] = sum(1 for c in sts if c["fallback"] is True)
        rep["fallback_frames"] = sum(1 for row in status_rows if any(c["fallback"] is True for c in row["calls"]))
        rep["fallback_by_reason"] = {k: sum(1 for c in sts if c["fallback"] is True and c["reason"] == k) for k in sorted({c["reason"] for c in sts if c["fallback"] is True}, key=str)}
        rep["status_unavailable_calls"] = sum(1 for c in sts if c["fallback"] is None)
        rep["warmup_fallback_or_unknown_calls"] = warm_fb
        rep["per_frame_status"] = status_rows
        rep["frames_no_hole"] = {"count": len(no_hole), "names": no_hole, "v5_frames": len(names) - len(no_hole),
                                 "note": "frames with no layer {0,2} px: counted and named, not silently skipped; V5 / hole bars are over the other frames"}
        rep["layer5"] = {"px": l5["px"], "frames_with_layer5": l5["frames"], "outside_crops_px": l5["outside"],
                         "outside_crops_frac": round(l5["outside"] / l5["px"], 6) if l5["px"] else None,
                         "equal_rv_px": l5["equal_rv"], "equal_rv_frac": round(l5["equal_rv"] / l5["px"], 6) if l5["px"] else None,
                         "note": "layer 5 (shadow) px outside every crop stay rv by design (GVD 11:28 AM CT: diffusion changes only true holes); report only"}
        modes = [q["mode"] for q in plans]
        rep["crop_holes"] = bool(crop_holes)
        rep["crop_modes"] = {m: modes.count(m) for m in sorted(set(modes))}
        rep["crop_area_frac_p50"] = round(percentile([q["area_frac"] for q in plans], 50), 4) if plans else None
        rep["per_frame_crop"] = [{"mode": q["mode"], "area_frac": round(q["area_frac"], 4), "boxes": len(q.get("boxes", []))} for q in plans]
    if backend not in ("baseline",) and n_par:
        w = n_par * 2 / 1e9
        act = max(0.0, ((peak or 0) - (rss_after_load_mb or 0)) / 1024.0 / 2.0) if rss_after_load_mb else None
        rep["vram_fp16_est_gb"] = {"label": "ESTIMATE, not measured (no GPU on the box)", "weights_gb": round(w, 3),
                                   "activations_gb": None if act is None else round(act, 3),
                                   "total_gb": None if act is None else round(w + act + 0.4, 3),
                                   "basis": "params x 2 bytes + (CPU fp32 RSS rise during inference)/2 + ~0.4 GB CUDA context"}
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def _manifest_from_git(ref: str) -> Path:
    raw = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True, check=True).stdout
    fh = tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False)
    fh.write(raw)
    fh.close()
    return Path(fh.name)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default="/workspace/gvd-data/rv_diffuse/pairs")
    ap.add_argument("--manifest", default=None, help="split manifest file (default: read --manifest-ref from git, read-only)")
    ap.add_argument("--manifest-ref", default=DEFAULT_MANIFEST_REF, help="git ref:path of the split manifest (read-only)")
    ap.add_argument("--manifest-sha", default=PINNED_SPLIT_SHA, help="pinned sha256 of the split manifest (default: split v2)")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=("sdxs", "baseline"), default="sdxs")
    ap.add_argument("--name", default="sdxs-512-dreamshaper", help="checkpoint id in checkpoints.json")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--judge", action="store_true", help="after the run, judge the outputs against the pre-registered bars (scripts/rv_diffuse_judge.py); exit 1 on FAIL / NOT JUDGED")
    ap.add_argument("--judge-baseline", default=None, help="baseline output dir for HQ2")
    ap.add_argument("--judge-prefix", default=None, help="pre-fix SDXS output dir for HQ4")
    ap.add_argument("--crop-holes", choices=("on", "off"), default="on", help="run the model only on padded crops around the layer {0,2} holes (docs/rv_diffuse_crop_prereg.md); off = full frame (comparison)")
    ap.add_argument("--timeout-s", default=TIMEOUT_DEFAULT, help="per smoother call: 'default' (unchanged: the smoother's own 10 s fallback timeout), 'none' (no timeout: slow CPU frames are measured, "
                    "not silently replaced by rv) or seconds; recorded in report.json")
    ap.add_argument("--lock", choices=LOCK_MODES, default="hard", help="hold the locked px (layers 1,3,4; valid>0 only for pairs without layer codes): hard = bit-exact (default), off = no lock (comparison only)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    man = Path(a.manifest) if a.manifest else _manifest_from_git(a.manifest_ref)
    sm, rss_load = None, None
    if a.backend == "sdxs":
        import torch

        torch.set_num_threads(clamp_threads(a.threads))
        t = time.perf_counter()
        from gvd.rv_diffuse.model import RVSmoother

        sm = RVSmoother.from_pretrained(a.name)  # never downloads; zero-shot = no LoRA, condition conv at zero
        print(f"loaded {a.name} in {time.perf_counter() - t:.1f}s", flush=True)
        rss_load = cur_rss_mb()
    rep = run_zeroshot(a.pairs, a.out, a.crop, sm, man, a.manifest_sha, backend=a.backend, threads=a.threads, warmup=a.warmup,
                       limit=a.limit, steps=a.steps, rss_after_load_mb=rss_load, nice=a.nice,
                       split_ref=a.manifest if a.manifest else a.manifest_ref, lock=a.lock, crop_holes=a.crop_holes == "on", timeout_s=parse_timeout(a.timeout_s))
    print(f"zeroshot {a.backend} crop={a.crop} n={rep['n']} p50={rep['p50_s']}s p95={rep['p95_s']}s peak_rss={rep['peak_rss_mb']}MB "
          f"threads={rep['threads']} load {rep['load_start']}->{rep['load_end']} timeout_s={rep.get('timeout_s')} fallback_calls={rep.get('fallback_calls')} "
          f"status_unavailable={rep.get('status_unavailable_calls')} -> {a.out}")
    if a.judge:
        import rv_diffuse_judge as J

        jr = J.judge(a.out, a.judge_baseline, a.judge_prefix)
        (Path(a.out) / "judge.json").write_text(json.dumps(jr, indent=1))
        print("\n".join(J.render_lines(jr, a.out)), flush=True)
        return 0 if jr["verdict"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
