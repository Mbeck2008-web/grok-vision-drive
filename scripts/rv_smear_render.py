#!/usr/bin/env python3
"""Held-out-view renderer + GT extractor for the rv-smear scorer (scripts/rv_smear_score.py). Offline CPU only.

  extract-gt --clip CLIP --cam pillarL --out GTDIR
  render     --clip CLIP --cam pillarL --out DIR [--worktree WT] [--preview-args="--far-at-cap --splat-px 4"] [--ticks 15,50] [--warmup 12]
             [--freeze FROZENDIR]   (baseline only: also writes the frozen pixel set S = GT-valid AND layer-1 observed; refuses to overwrite)

render drives scripts/rv_far_preview.py from WT (default: this checkout = the baseline) so a candidate branch is scored by its OWN renderer: one fresh
memory per tick, warmed with the --warmup earlier ticks, the held-out camera skipped at gather time, the render made from the held-out camera's own pose
and resolution with the full layer stack but NO ribbon / HUD / ego mesh. Per tick it writes t<tick>_rgb.png, _drawn.png (any layer) and _obs.png (layer 1).
Prereg: docs/specs/rv_smear_score/prereg.md. Candidate flags are passed through --preview-args to rv_far_preview.parse_args exactly as on its CLI; flags the
baseline parser does not know are listed in render_meta.json "new_args" and, if the renderer module defines apply_args(clip, args), it is called.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASELINE_SHA = "62363f0"
EXIT_OK, EXIT_ARGS, EXIT_NOT_JUDGED = 0, 2, 3


def _load_lib():
    spec = importlib.util.spec_from_file_location("rv_smear_score_lib", ROOT / "python" / "viz" / "rv_smear_score.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rv_smear_score_lib"] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load_lib()  # by path: the candidate worktree's own "python" package must stay importable under that name
import cv2  # noqa: E402
import numpy as np  # noqa: E402

BASE_ARGS = ["--start", "0", "--out", "/dev/null"]
# rv_far_preview.parse_args destinations at the baseline 62363f0; anything else a candidate adds is reported in render_meta.json "new_args"
BASELINE_DESTS = frozenset(['bev_densify', 'clip', 'far_at_cap', 'fps', 'frames', 'height', 'held_out', 'legacy', 'mask', 'memory_warmup', 'no_memory', 'no_retex', 'no_shadow', 'no_sky', 'out', 'point_budget', 'ribbon', 'ribbon_check', 'splat_px', 'start', 'stills', 'stride', 'target_fps', 'width'])


def load_preview(worktree: Path):
    wt = Path(worktree).resolve()
    sys.path[:0] = [str(wt / "scripts"), str(wt)]
    import rv_far_preview as P  # noqa: E402
    if Path(P.__file__).resolve().parent != wt / "scripts":
        raise SystemExit(f"error: rv_far_preview was not loaded from {wt}/scripts ({P.__file__})")
    return P


def git_head(wt: Path) -> str:
    return subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def gt_frame(P, clip, cam: str, tick: int):
    F = P.F
    rgb = cv2.cvtColor(cv2.imread(str(clip.frame_file(cam, tick)), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    dcm = cv2.imread(str(clip.frame_file(cam, tick, "_depth")), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(clip.frame_file(cam, tick, "_sem")), cv2.IMREAD_UNCHANGED)
    if rgb is None or dcm is None or sem is None:
        raise FileNotFoundError(f"GT files missing for {cam} tick {tick}")
    depth = F.recorded_depth_to_m(dcm, clip.cams[cam]["far_m"])
    valid = np.isfinite(depth) & (depth > 0) & (sem != clip.sem.get("SKY", -999))
    return rgb, valid


def cmd_extract_gt(a) -> int:
    P = load_preview(ROOT)
    clip = P.Clip(Path(a.clip))
    ticks = C.FRAMES[a.cam]
    d = Path(a.out) / a.cam
    d.mkdir(parents=True, exist_ok=True)
    for t in ticks:
        rgb, valid = gt_frame(P, clip, a.cam, t)
        cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(d / f"t{t:06d}_valid.png"), np.where(valid, 255, 0).astype(np.uint8))
    print(f"wrote GT for {a.cam}: {len(ticks)} ticks -> {d}")
    return EXIT_OK


def memo_gather(P, keep: int = 14):
    """Warm-up gathers of overlapping windows are identical (same clip, same held-out): cache the cloud per tick. Results are unchanged."""
    orig, store = P.gather, {}

    def wrapped(clip, i, mask_mode, road, stride=None, budget=None, cache=None, sky_out=None, stats=None, nbr_out=None):
        if cache is not None or sky_out is not None or stats is not None or nbr_out is not None:
            return orig(clip, i, mask_mode, road, stride=stride, budget=budget, cache=cache, sky_out=sky_out, stats=stats, nbr_out=nbr_out)
        key = (i, clip.held_out, mask_mode, stride, budget)
        if key not in store:
            if len(store) >= keep:
                store.pop(next(iter(store)))
            store[key] = orig(clip, i, mask_mode, road, stride=stride, budget=budget)
        return store[key]

    P.gather = wrapped


def cmd_render(a) -> int:
    wt = Path(a.worktree or ROOT).resolve()
    P = load_preview(wt)
    try:
        extra = shlex.split(a.preview_args or "")
        args = P.parse_args(["--clip", a.clip, *BASE_ARGS, "--held-out", a.cam, *extra])
    except SystemExit:
        print("error: --preview-args rejected by rv_far_preview.parse_args", file=sys.stderr)
        return EXIT_ARGS
    if a.freeze:
        diff = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", BASELINE_SHA, "--", "scripts/rv_far_preview.py", "python", ":(exclude)python/viz/rv_smear_score.py"])
        if diff.returncode != 0 or extra:
            print(f"error: --freeze only on the baseline renderer ({BASELINE_SHA}, no --preview-args)", file=sys.stderr)
            return EXIT_ARGS
        mp = Path(a.freeze) / "frozen_manifest.json"
        if mp.exists() and a.cam in json.loads(mp.read_text()):
            print(f"error: frozen set for {a.cam} already exists in {a.freeze}: it is never overwritten", file=sys.stderr)
            return EXIT_ARGS
    ticks = [int(t) for t in a.ticks.split(",")] if a.ticks else list(C.FRAMES[a.cam])
    if not a.ticks:
        C.check_ticks(a.cam, ticks)
    F = P.F
    P.hud = lambda *x, **k: None  # no text overlay in a scored image
    F.composite_ribbon = lambda *x, **k: None  # no ribbon either
    if not a.no_memo:
        memo_gather(P)
    clip = P.Clip(Path(a.clip), far_at_cap=args.far_at_cap)
    if args.splat_px is not None and not args.far_at_cap:
        print("error: --splat-px needs --far-at-cap", file=sys.stderr)
        return EXIT_ARGS
    clip.splat_px = P.splat_px_from_args(args)
    clip.bev_densify = bool(args.bev_densify)
    clip.held_out = a.cam
    if hasattr(P, "apply_args"):
        P.apply_args(clip, args)
    new_args = sorted(set(vars(args)) - BASELINE_DESTS)
    if new_args:
        print(f"note: flags unknown to the baseline parser: {new_args} (applied only if the renderer reads them from the Clip / apply_args)", file=sys.stderr)
    road = P.road_classes(clip.sem)
    chase = clip.source_pose(a.cam)
    out = Path(a.out)
    (out / a.cam).mkdir(parents=True, exist_ok=True)
    frozen = {}
    render_s, per = {}, {}
    load_start = os.getloadavg()[0]
    for t in ticks:
        if t not in clip.avail[a.cam]:
            print(f"error: held-out camera {a.cam} has no frame at tick {t}", file=sys.stderr)
            return EXIT_NOT_JUDGED
        clip.bev_memory = None
        enh = P.make_enhance(clip, retex=not args.no_retex, memory=not args.no_memory, sky=not args.no_sky, shadow=not args.no_shadow)
        if enh.memory is not None:
            P.warm_memory(clip, enh, t - a.warmup, a.warmup, args.mask, road)
        t0 = time.time()
        img, m = P.render_tick(clip, t, chase, None, args.mask, road, args.ribbon, 1.0, enh=enh)
        render_s[str(t)] = round(time.time() - t0, 3)
        layers = getattr(enh, "last", None) or {}
        obs = np.asarray(layers["observed"], bool)
        drawn = np.zeros_like(obs)
        for v in layers.values():
            if isinstance(v, np.ndarray) and v.dtype == bool and v.shape == obs.shape:
                drawn |= v
        _rgb, valid = gt_frame(P, clip, a.cam, t)
        base = out / a.cam / f"t{t:06d}"
        cv2.imwrite(f"{base}_rgb.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{base}_drawn.png", np.where(drawn, 255, 0).astype(np.uint8))
        cv2.imwrite(f"{base}_obs.png", np.where(obs, 255, 0).astype(np.uint8))
        frozen[(a.cam, t)] = C.frozen_set(valid, obs)
        per[str(t)] = {"obs_px": int(obs.sum()), "drawn_px": int(drawn.sum()), "valid_px": int(valid.sum()), "S_px": int(frozen[(a.cam, t)].sum()),
                       "points": m.get("points"), "peak_rss_mb": m.get("peak_rss_mb")}
        print(json.dumps({"tick": t, "render_s": render_s[str(t)], **per[str(t)]}), flush=True)
    meta = {"cam": a.cam, "ticks": ticks, "clip": str(a.clip), "head": git_head(wt), "worktree": str(wt), "baseline_sha": BASELINE_SHA,
            "flags": extra, "new_args": new_args, "warmup": a.warmup, "render_s": render_s, "load_start": round(load_start, 2), "load_end": round(os.getloadavg()[0], 2),
            "per_tick": per, "memo_gather": not a.no_memo, "peak_rss_mb": round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024.0, 1)}
    (out / "render_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    if a.freeze:
        C.save_frozen(a.freeze, frozen)
        print(f"froze {len(frozen)} masks -> {a.freeze}")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("extract-gt")
    g.add_argument("--clip", required=True)
    g.add_argument("--cam", required=True, choices=sorted(C.FRAMES))
    g.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--clip", required=True)
    r.add_argument("--cam", required=True, choices=sorted(C.FRAMES))
    r.add_argument("--out", required=True)
    r.add_argument("--worktree", default=None, help="checkout whose scripts/rv_far_preview.py renders (default: this one = baseline)")
    r.add_argument("--preview-args", default="", help="flags passed to rv_far_preview.parse_args, e.g. --preview-args='--far-at-cap --splat-px 4' (use the = form: the value starts with --)")
    r.add_argument("--ticks", default=None, help="comma list (smoke tests only; not the preregistered list)")
    r.add_argument("--warmup", type=int, default=12)
    r.add_argument("--freeze", default=None)
    r.add_argument("--no-memo", action="store_true", help="disable the warm-up gather cache (identical output, slower)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_ARGS if e.code else EXIT_OK
    return cmd_extract_gt(a) if a.cmd == "extract-gt" else cmd_render(a)


if __name__ == "__main__":
    raise SystemExit(main())
