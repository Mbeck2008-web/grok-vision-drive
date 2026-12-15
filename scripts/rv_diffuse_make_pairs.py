#!/usr/bin/env python3
"""RV render <-> real camera frame pairs for the RV diffusion smoother (GVD, gvd/rv-diff-pairs). OFFLINE, CPU, no new deps, no new renderer.

Each pair is one NPZ file (one pair per file; the 'shards' of the swarm contract):
  rv      HxWx3 uint8   Reality View render (rv_far_preview.render_tick, GT-depth preview path) seen FROM the target camera's pose
  valid   HxW   uint8   1 = pixel carries evidence (live frame, <= 9 px hole fill, world memory, sky); 0 = shadow fill / never seen
  target  HxWx3 uint8   the REAL frame of the target camera, stored at the same recorder row as the render tick
  meta    json str      clip, t, cam, row, size, source_cams, memory_source_cams, files_read_cams, dt_s, dt_wall_s, dt_src_max_abs_s, ...
optional keys: mem_valid (HxW uint8: drawn from world memory), label (HxW uint8: the target frame's own sim sem labels), layer (HxW uint8:
  0 unfilled 1 observed 2 hole-fill 3 memory 4 sky 5 shadow). meta.has_mem / meta.has_label say which optional keys exist.

HELD-OUT TARGET CAMERA (Skeptic gate 1): the target cam is removed from EVERY renderer input: the live gather, the world-memory warm-up and update,
the re-texture cache and the sky samples all come from gather(), and Clip.frame_file refuses the target cam's files at runtime (HoldoutLeak).
The camera ids that actually contributed are recorded per pair (source_cams, memory_source_cams, files_read_cams) and traced to a JSONL.

MEASURED TIME (Skeptic gate 2): dt_s = t_target - median(t_src) over the front cams {main, narrow, wide} the render used, on the recorder's perf
clock (mono_before/mono_after midpoint of each stored frame); dt_wall_s is the same on the 't' field. A pair is kept only if the target frame is stored
at the render tick row AND |dt_s| <= DT_MAX_S. cap_est / pc_before (the #351 timing fields) are not in these clips: this is the recorder's own timing, not cap_est.

H and W are multiples of 64 (SD latents /8 and the UNet another /8): square centre crop of the camera frame, resized to --size (default 256, option 512).

  PYTHONNOUSERSITE=1 python scripts/rv_diffuse_make_pairs.py --clip clip015=<shim dir> --clip clip000=<clip dir> --split data/rv_diffuse_split.json \
      --out /workspace/gvd-data/rv_diffuse/pairs --cams pillarL,pillarR,chase --size 256 --tick-stride 4 --max-pairs 80
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import rv_far_preview as P  # noqa: E402

DEFAULT_SIZE = 256
FRONT_CAMS = ("main", "narrow", "wide")
DT_MAX_S = 0.05  # AMENDED by GVD 2026-12-15 6:20 AM CST (was 0.12 in the first pre-registration; handoffs/rv_diff_pairs_ACS_prereg.md, A1)
DT_MEDIAN_MAX_S = 0.035  # AMENDED: median |dt_s| of the kept set (was 0.02; the 0.02 returns after the c017 cap_est fix)
SPLITS = ("train", "val", "holdout")
_STAGE = ["init"]  # what the builder is doing now, tagged into the RSS trace
LAYER_CODES = {"unfilled": 0, "observed": 1, "hole": 2, "memory": 3, "sky": 4, "shadow": 5}
_FRAME_FILE = P.Clip.frame_file  # unpatched original: the builder reads TARGET frames through this, never through the guarded one


class HoldoutLeak(RuntimeError):
    """The held-out target camera would have fed the render."""


def check_size(size: int) -> int:
    if not isinstance(size, int) or size <= 0 or size % 64:
        raise ValueError(f"size must be a positive multiple of 64 (SD latent /8 x UNet /8), got {size!r}")
    return size


def dt_median_gate(dts: list, max_median: float = DT_MEDIAN_MAX_S) -> dict:
    """The amended median AC over the KEPT pairs' dt_s."""
    if not dts:
        return {"n": 0, "median_abs_s": None, "max_median_s": max_median, "ok": False}
    med = float(np.median(np.abs(np.asarray(dts, float))))
    return {"n": len(dts), "median_abs_s": round(med, 4), "max_median_s": max_median, "ok": med <= max_median}


def mono_mid(ent: dict) -> float:
    return 0.5 * (float(ent["mono_before"]) + float(ent["mono_after"]))


def new_stats() -> dict:
    return {"kept": 0, "skipped": {}, "dt_s": [], "dt_wall_s": [], "dt_src_max_abs_s": [], "first_reject": None, "first_dt_over_0p05": None,
            "candidates": 0, "render_s": [], "peak_rss_mb": 0.0, "rejected_dt": [], "pre_render_rejects": 0}


def _skip(stats: dict, reason: str) -> None:
    stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1


def evaluate_pair(rows: list, i: int, cam: str, used: dict, target_row: int | None = None, max_dt: float = DT_MAX_S) -> dict:
    """Accept / reject one (render tick i, target cam) pair from MEASURED timing. 'used' = {cam: lag in ticks} of the cams the render used."""
    tr = i if target_row is None else int(target_row)
    res = {"accepted": False, "reason": None, "dt_s": None, "dt_wall_s": None, "dt_src_max_abs_s": None, "dt_by_cam": {}}
    if tr != i:
        res["reason"] = "target_row_mismatch"  # the target frame must be stored at the render tick row (exact row match)
        return res
    ent = rows[tr].get("cams", {}).get(cam)
    if not isinstance(ent, dict) or "file" not in ent:
        res["reason"] = "no_target_frame_at_tick"
        return res
    t_mono, t_wall = mono_mid(ent), float(ent["t"])
    by_cam, front_m, front_w = {}, [], []
    for c, lag in used.items():
        e = rows[i - int(lag)]["cams"][c]
        by_cam[c] = round(t_mono - mono_mid(e), 6)
        if c in FRONT_CAMS:
            front_m.append(mono_mid(e))
            front_w.append(float(e["t"]))
    res["dt_by_cam"] = by_cam
    res["dt_src_max_abs_s"] = round(max((abs(v) for v in by_cam.values()), default=0.0), 6)
    if not front_m:
        res["reason"] = "no_front_source"
        return res
    res["dt_s"] = round(t_mono - statistics.median(front_m), 6)
    res["dt_wall_s"] = round(t_wall - statistics.median(front_w), 6)
    if abs(res["dt_s"]) > max_dt:
        res["reason"] = "dt_over_threshold"
        return res
    res["accepted"] = True
    return res


# ---------------------------------------------------------------- held-out camera + overlay-free render
class Probe:
    def __init__(self) -> None:
        self.gather_cams: set[str] = set()  # every cam any gather() used since the pass began (live + memory warm-up + ingest)
        self.files: list[tuple[str, int]] = []  # every (cam file key, row) read through Clip.frame_file
        self.last_tick: set[str] = set()

    def file_cams(self) -> list[str]:
        return sorted({k.split("_")[0] for k, _ in self.files})


@contextlib.contextmanager
def held_out(cam: str, probe: Probe, filter_rig: bool = True):
    """Remove 'cam' from every renderer input (P.RIG is what gather() loops over) and log what is read."""
    orig_rig, orig_gather = P.RIG, P.gather

    def guarded_frame_file(self, cid, j, kind=""):
        probe.files.append((cid + kind, int(j)))
        if cid == cam:
            raise HoldoutLeak(f"held-out cam {cam!r} frame {j} requested by the render")
        return _FRAME_FILE(self, cid, j, kind)

    def traced_gather(*a, **k):
        cloud, used = orig_gather(*a, **k)
        probe.gather_cams |= set(used)
        probe.last_tick = set(used)
        return cloud, used

    P.Clip.frame_file = guarded_frame_file
    P.gather = traced_gather
    if filter_rig:
        P.RIG = tuple(c for c in orig_rig if c != cam)
    try:
        yield
    finally:
        P.Clip.frame_file, P.gather, P.RIG = _FRAME_FILE, orig_gather, orig_rig


@contextlib.contextmanager
def no_overlays():
    """No HUD text, no planner ribbon on the pair image (the real camera frame has neither)."""
    orig_hud, orig_comp = P.hud, P.F.composite_ribbon
    P.hud = lambda *a, **k: None
    P.F.composite_ribbon = lambda *a, **k: None
    try:
        yield
    finally:
        P.hud, P.F.composite_ribbon = orig_hud, orig_comp


# ---------------------------------------------------------------- crop / resize
def crop_box(h: int, w: int) -> tuple[int, int, int, int]:
    s = min(h, w)
    return (h - s) // 2, (w - s) // 2, s, s


def fit(img: np.ndarray, size: int, interp: int) -> np.ndarray:
    y0, x0, hh, ww = crop_box(*img.shape[:2])
    return cv2.resize(np.ascontiguousarray(img[y0:y0 + hh, x0:x0 + ww]), (size, size), interpolation=interp)


def fit_mask(m: np.ndarray, size: int, thresh: float) -> np.ndarray:
    return (fit(m.astype(np.float32), size, cv2.INTER_AREA) >= thresh).astype(np.uint8)


# ---------------------------------------------------------------- split manifest
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_split_manifest(path: Path, train: list, val: list, holdout: list | None = None, note: str = "", version: int = 1,
                         supersedes_sha256: str | None = None, holdout_status: str | None = None) -> dict:
    """Split by clip. 'holdout' may be empty (blocked on a third untouched clip); train / val / holdout never share a clip."""
    holdout = list(holdout or [])
    if not train or not val:
        raise ValueError("train and val need at least one clip")
    for x, y, nx, ny in ((train, val, "train", "val"), (train, holdout, "train", "holdout"), (val, holdout, "val", "holdout")):
        if set(x) & set(y):
            raise ValueError(f"clip in both {nx} and {ny}: {sorted(set(x) & set(y))}")
    man = {"version": version, "split_by": "clip", "train": sorted(train), "val": sorted(val), "holdout": sorted(holdout), "note": note}
    if holdout_status:
        man["holdout_status"] = holdout_status
    if supersedes_sha256:
        man["supersedes_sha256"] = supersedes_sha256
    Path(path).write_text(json.dumps(man, indent=1) + "\n")
    return man


def load_split(path: Path) -> dict:
    man = json.loads(Path(path).read_text())
    man.setdefault("holdout", [])  # v1 manifests have no holdout
    for x, y in (("train", "val"), ("train", "holdout"), ("val", "holdout")):
        if set(man[x]) & set(man[y]):
            raise ValueError(f"clip in both {x} and {y}")
    return man


def check_split_no_leak(out_dir: Path, manifest: Path) -> dict:
    man = load_split(manifest)
    found = {}
    for split in SPLITS:
        clips = set()
        d = Path(out_dir) / split
        for f in sorted(d.glob("*.npz")) if d.is_dir() else []:
            clips.add(json.loads(str(np.load(f, allow_pickle=False)["meta"]))["clip"])
        found[split] = sorted(clips)
        wrong = clips - set(man[split])
        if wrong:
            raise ValueError(f"clip leak: {sorted(wrong)} found under {split}/ but the manifest assigns it elsewhere / nowhere")
    for x, y in (("train", "val"), ("train", "holdout"), ("val", "holdout")):
        if set(found[x]) & set(found[y]):
            raise ValueError(f"clip leak across splits {x}/{y}: {sorted(set(found[x]) & set(found[y]))}")
    return found


# ---------------------------------------------------------------- builder
def _layers_to_arrays(layers: dict, shape: tuple) -> tuple:
    layer = np.zeros(shape, np.uint8)
    for name in ("observed", "hole", "memory", "sky", "shadow"):  # an earlier layer is never overwritten (the renderer fills only unfilled px)
        m = layers.get(name)
        if m is not None:
            layer[(layer == 0) & m] = LAYER_CODES[name]
    valid = np.isin(layer, [1, 2, 3, 4]).astype(np.uint8)
    mem = (layer == LAYER_CODES["memory"]).astype(np.uint8)
    return layer, valid, mem


def build_clip_pairs(clip_dir, clip_name: str, split: str, out_dir, cams: list, size: int = DEFAULT_SIZE, tick_stride: int = 4,
                     warm: int = P.MEMORY_WARMUP_TICKS, max_pairs: int | None = None, stats: dict | None = None,
                     trace_path=None, label_ok: bool = True, far_at_cap: bool = False, mask: str = "all",
                     target_row_offset: int = 0, max_dt: float = DT_MAX_S, _break_holdout: bool = False) -> list:
    check_size(size)
    stats = new_stats() if stats is None else stats
    clip = P.Clip(Path(clip_dir), far_at_cap=far_at_cap)
    road = P.road_classes(clip.sem)
    n = len(clip.rows)
    out = Path(out_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    trace = open(trace_path, "a") if trace_path else None
    paths: list = []

    def cam_ent(i, cam):
        e = clip.rows[i].get("cams", {}).get(cam)
        return e if isinstance(e, dict) else None

    def ingest(i):
        if enh.memory is not None:  # the world memory still ingests every recorded row
            cloud, _ = P.gather(clip, i, mask, road)
            P.update_memory(enh, clip, i, cloud)

    try:
        for cam in cams:
            if cam not in clip.cams:
                _skip(stats, "cam_not_in_clip")
                continue
            cands = list(range(0, n, max(1, int(tick_stride))))
            has_file = {i: bool(cam_ent(i, cam) and "file" in cam_ent(i, cam) and (clip.dir / cam_ent(i, cam)["file"]).exists()) for i in cands}
            live = [i for i in cands if has_file[i]]
            if not live:
                for i in cands:
                    _skip(stats, "no_target_frame_at_tick" if cam_ent(i, cam) is None else "target_file_missing")
                continue
            _STAGE[0] = f"{clip_name}:{cam}"
            enh = P.make_enhance(clip)
            probe = Probe()
            pose = clip.source_pose(cam)
            kept_cam = 0
            start = max(0, live[0] - warm)
            candset = set(cands)
            for i in cands:  # candidates before the first stored target frame (counted, never rendered)
                if i < live[0]:
                    _skip(stats, "no_target_frame_at_tick" if cam_ent(i, cam) is None else "target_file_missing")
            with held_out(cam, probe, filter_rig=not _break_holdout), no_overlays():
                if enh.memory is not None:
                    P.warm_memory(clip, enh, start, live[0] - start, mask, road)
                for i in range(live[0], n):
                    if max_pairs is not None and kept_cam >= max_pairs:
                        break
                    if i not in candset:
                        ingest(i)
                        continue
                    stats["candidates"] += 1
                    if not has_file[i]:
                        _skip(stats, "no_target_frame_at_tick" if cam_ent(i, cam) is None else "target_file_missing")
                        ingest(i)
                        continue
                    pre = pre_render_dt(clip, i, cam)  # cheap front-cam dt before paying for a render; evaluate_pair stays the authority
                    if pre is not None and abs(pre) > max_dt:
                        _skip(stats, "dt_over_threshold")
                        stats["rejected_dt"].append(pre)
                        stats["pre_render_rejects"] += 1
                        if stats["first_reject"] is None:
                            stats["first_reject"] = {"clip": clip_name, "cam": cam, "row": i, "reason": "dt_over_threshold", "dt_s": pre, "dt_by_cam": "pre-render"}
                        if trace:
                            trace.write(json.dumps({"clip": clip_name, "cam": cam, "row": i, "target_cam": cam, "accepted": False, "reason": "dt_over_threshold",
                                                    "dt_s": pre, "pre_render": True, "source_cams": [], "memory_source_cams": sorted(probe.gather_cams)}) + "\n")
                        ingest(i)
                        continue
                    t0 = time.time()
                    img, m = P.render_tick(clip, i, pose, None, mask, road, "green", 1.0, enh=enh)
                    stats["render_s"].append(round(time.time() - t0, 3))
                    stats["peak_rss_mb"] = max(stats["peak_rss_mb"], P._peak_rss_mb())
                    used = dict(m["cams"])
                    ev = evaluate_pair(clip.rows, i, cam, used, target_row=i + int(target_row_offset), max_dt=max_dt)
                    rec = {"clip": clip_name, "cam": cam, "row": i, "t_row": clip.rows[i]["t"], "target_cam": cam, "source_cams": sorted(used),
                           "lag_ticks": used, "memory_source_cams": sorted(probe.gather_cams), "files_read_cams": probe.file_cams(), **ev}
                    if not ev["accepted"]:
                        _skip(stats, ev["reason"])
                        if ev["reason"] == "dt_over_threshold":
                            stats["rejected_dt"].append(ev["dt_s"])
                        if stats["first_reject"] is None:
                            stats["first_reject"] = {k: rec[k] for k in ("clip", "cam", "row", "reason", "dt_s", "dt_by_cam")}
                    else:
                        tbgr = cv2.imread(str(_FRAME_FILE(clip, cam, i)), cv2.IMREAD_COLOR)
                        if tbgr is None or tbgr.shape[:2] != img.shape[:2]:
                            _skip(stats, "target_shape_mismatch" if tbgr is not None else "target_file_missing")
                            rec["accepted"], rec["reason"] = False, "target_shape_mismatch"
                        else:
                            target = cv2.cvtColor(tbgr, cv2.COLOR_BGR2RGB)
                            layer, valid, mem = _layers_to_arrays(enh.last, img.shape[:2])
                            leak = {cam} & (set(used) | probe.gather_cams | set(probe.file_cams()))
                            if leak:
                                raise HoldoutLeak(f"target cam {cam} contributed to its own render: {sorted(leak)}")
                            arrs = {"rv": fit(img, size, cv2.INTER_AREA), "valid": fit_mask(valid, size, 1.0), "target": fit(target, size, cv2.INTER_AREA),
                                    "mem_valid": fit_mask(mem, size, 0.5), "layer": fit(layer, size, cv2.INTER_NEAREST)}
                            has_label = False
                            sem_ent = cam_ent(i, cam + "_sem")
                            if label_ok and sem_ent and (clip.dir / sem_ent["file"]).exists():
                                lab = cv2.imread(str(clip.dir / sem_ent["file"]), cv2.IMREAD_UNCHANGED)
                                if lab is not None and lab.ndim == 2 and lab.shape == img.shape[:2] and lab.max() < 256:
                                    arrs["label"] = fit(lab.astype(np.uint8), size, cv2.INTER_NEAREST)
                                    has_label = True
                            meta = {"clip": clip_name, "t": clip.rows[i]["t"], "cam": cam, "row": i, "size": size, "crop": list(crop_box(*img.shape[:2])),
                                    "source_cams": sorted(used), "memory_source_cams": sorted(probe.gather_cams), "files_read_cams": probe.file_cams(),
                                    "dt_s": ev["dt_s"], "dt_wall_s": ev["dt_wall_s"], "dt_src_max_abs_s": ev["dt_src_max_abs_s"], "dt_by_cam": ev["dt_by_cam"],
                                    "has_mem": True, "has_label": has_label, "mem_px_frac": round(float(mem.mean()), 5),
                                    "valid_frac": round(float(valid.mean()), 5), "far_at_cap": bool(far_at_cap), "render_hw": list(img.shape[:2]),
                                    "split": split}
                            f = out / f"{clip_name}__{cam}__r{i:05d}.npz"
                            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrs)
                            paths.append(str(f))
                            kept_cam += 1
                            stats["kept"] += 1
                            for k in ("dt_s", "dt_wall_s", "dt_src_max_abs_s"):
                                stats[k].append(ev[k])
                            if stats["first_dt_over_0p05"] is None and abs(ev["dt_s"]) > 0.05:
                                stats["first_dt_over_0p05"] = {"clip": clip_name, "cam": cam, "row": i, "dt_s": ev["dt_s"], "dt_by_cam": ev["dt_by_cam"]}
                    if trace:
                        trace.write(json.dumps(rec) + "\n")
                        trace.flush()
    finally:
        if trace:
            trace.close()
    return paths


def pre_render_dt(clip, i: int, cam: str):
    """dt_s predicted from the front cams gather() would pick (latest depth frame <= i, not stale); None if it cannot be told."""
    ent = clip.rows[i].get("cams", {}).get(cam)
    if not isinstance(ent, dict) or "mono_before" not in ent:
        return None
    ms = []
    for c in FRONT_CAMS:
        js = [j for j in clip.avail.get(c, []) if j <= i]
        if not js or clip.t[i] - clip.t[js[-1]] > P.MAX_STALE_S:
            continue
        e = clip.rows[js[-1]]["cams"].get(c)
        if not isinstance(e, dict) or "mono_before" not in e:
            return None
        ms.append(mono_mid(e))
    return None if not ms else round(mono_mid(ent) - statistics.median(ms), 6)


def _dist(xs: list) -> dict:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    ab = np.abs(a)
    return {"n": int(a.size), "min": round(float(a.min()), 4), "median": round(float(np.median(a)), 4), "p90_abs": round(float(np.percentile(ab, 90)), 4),
            "max_abs": round(float(ab.max()), 4), "mean": round(float(a.mean()), 4), "median_abs": round(float(np.median(ab)), 4)}


def summarize(stats: dict) -> dict:
    return {"kept": stats["kept"], "candidates": stats["candidates"], "skipped": stats["skipped"], "dt_s": _dist(stats["dt_s"]),
            "dt_wall_s": _dist(stats["dt_wall_s"]), "dt_src_max_abs_s": _dist(stats["dt_src_max_abs_s"]), "first_reject": stats["first_reject"],
            "dt_median_gate": dt_median_gate(stats["dt_s"]), "first_dt_over_0p05": stats["first_dt_over_0p05"], "rejected_dt": _dist(stats["rejected_dt"]), "pre_render_rejects": stats["pre_render_rejects"], "render_s": _dist(stats["render_s"]), "peak_rss_mb": stats["peak_rss_mb"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="append", required=True, help="NAME=DIR (a clip dir Clip() can load); repeat")
    ap.add_argument("--no-label", action="append", default=[], help="clip NAME whose sem files are synthesized (no real labels)")
    ap.add_argument("--split", required=True, help="frozen split manifest json (clip -> train|val)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cams", default="pillarL,pillarR,chase")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE, help="square output side, multiple of 64 (256 default, 512 option)")
    ap.add_argument("--tick-stride", type=int, default=4)
    ap.add_argument("--max-pairs", type=int, default=None, help="cap per (clip, cam)")
    ap.add_argument("--warm", type=int, default=P.MEMORY_WARMUP_TICKS)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--far-at-cap", action="store_true")
    ap.add_argument("--max-dt", type=float, default=DT_MAX_S, help="reject pairs with |dt_s| above this (default = the pre-registered AC)")
    ap.add_argument("--rss-trace", default=None, help="write a VmRSS/VmHWM sample per second (jsonl) tagged with the clip:cam being built")
    ap.add_argument("--tag", default="all", help="name of this run's summary file (parallel runs write separate summaries)")
    ap.add_argument("--index-only", action="store_true", help="build nothing: leak-check the shards, write index.json, merge build_summary_*.json")
    a = ap.parse_args(argv)
    check_size(a.size)
    rss_stop = None
    if a.rss_trace:
        rss_stop = threading.Event()
        Path(a.rss_trace).parent.mkdir(parents=True, exist_ok=True)

        def _sample() -> None:
            t0 = time.time()
            with open(a.rss_trace, "w") as fh:
                while not rss_stop.is_set():
                    d = {}
                    for line in open("/proc/self/status"):
                        if line.startswith(("VmRSS", "VmHWM")):
                            k, v = line.split(":")
                            d[k] = round(int(v.split()[0]) / 1024.0, 1)
                    fh.write(json.dumps({"t": round(time.time() - t0, 1), "stage": _STAGE[0], **d}) + "\n")
                    fh.flush()
                    rss_stop.wait(1.0)

        threading.Thread(target=_sample, daemon=True).start()
    man = load_split(Path(a.split))
    out, tdir = Path(a.out), Path(a.trace_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    wall0 = time.time()
    all_stats = {}
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for spec in ([] if a.index_only else a.clip):
        name, _, d = spec.partition("=")
        split = next((sp for sp in SPLITS if name in man[sp]), None)
        if split is None:
            raise SystemExit(f"clip {name!r} is in no split of {a.split}: refusing to build (split is by clip)")
        st = new_stats()
        tp = tdir / f"trace_{name}_{a.tag}.jsonl"
        tp.unlink(missing_ok=True)
        build_clip_pairs(Path(d), name, split, out, [c for c in a.cams.split(",") if c], size=a.size, tick_stride=a.tick_stride, warm=a.warm,
                         max_pairs=a.max_pairs, stats=st, trace_path=tp, label_ok=name not in a.no_label, far_at_cap=a.far_at_cap, max_dt=a.max_dt)
        all_stats[name] = {"split": split, **summarize(st)}
        print(json.dumps({name: all_stats[name]}), flush=True)
    found = check_split_no_leak(out, Path(a.split))
    files = sorted(out.glob("*/*.npz"))
    summary = {"head": sha, "size": a.size, "cams": a.cams, "tick_stride": a.tick_stride, "max_pairs": a.max_pairs, "split_manifest": a.split,
               "split_sha256": sha256_file(Path(a.split)), "clips_by_split": found, "per_clip": all_stats,
               "pairs": {s: len(list((out / s).glob("*.npz"))) for s in SPLITS},
               "shard_total_mb": round(sum(f.stat().st_size for f in files) / 1e6, 2), "shard_max_mb": round(max((f.stat().st_size for f in files), default=0) / 1e6, 3),
               "wall_s": round(time.time() - wall0, 1), "peak_rss_mb": P._peak_rss_mb()}
    dts = [json.loads(str(np.load(f, allow_pickle=False)["meta"]))["dt_s"] for f in files]
    summary["dt_s_all_kept"] = _dist(dts)
    summary["dt_median_gate"] = dt_median_gate(dts)
    summary["dt_max_s"] = a.max_dt
    (out / "index.json").write_text(json.dumps({"files": [str(f.relative_to(out)) for f in files], "summary": summary}, indent=1))
    (tdir / f"build_summary_{a.tag}.json").write_text(json.dumps(summary, indent=1))
    if a.index_only:
        parts = {f.name: json.loads(f.read_text()) for f in sorted(tdir.glob("build_summary_*.json")) if f.name != f"build_summary_{a.tag}.json"}
        summary["runs"] = {k: {"wall_s": v["wall_s"], "peak_rss_mb": v["peak_rss_mb"], "per_clip": v["per_clip"]} for k, v in parts.items()}
        (tdir / f"build_summary_{a.tag}.json").write_text(json.dumps(summary, indent=1))
    if rss_stop is not None:
        rss_stop.set()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
