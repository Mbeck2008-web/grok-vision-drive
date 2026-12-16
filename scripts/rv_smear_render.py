#!/usr/bin/env python3
"""Held-out-view renderer + GT / frozen-mask extractor for the rv-smear scorer (scripts/rv_smear_score.py). Offline CPU only.

  extract-gt --clip CLIP --out GTDIR --frozen FROZENDIR [--frames-clip clip015|clip000]
        GT rgb of every preregistered (cam, tick), times.json, and the GT-valid masks G (kind "G") into FROZENDIR (never overwritten).
  render     --clip CLIP --cam pillarL|main --path layer1|far --out DIR [--worktree WT] [--preview-args="--smear-cap-px 5"] [--ticks 15,50]
             [--freeze FROZENDIR] [--frames-clip clip015|clip000]
             (baseline renderer only: also writes the baseline layer-1 observed masks, kind "BO_<path>"; never overwritten)

--clip is the clip DIRECTORY. --frames-clip (default clip015) picks the preregistered frame lists of that clip: clip015 = the
clip015 lists; clip000 = Breaker C prereg s5 (pillarL 54, main 54).

Two render paths, both from the held-out camera's OWN pose and resolution, the held-out camera skipped at gather time, no ribbon / HUD / ego mesh:
  layer1  Breaker's prereg s2 / amend1: bev_densify ON, BEV memory warmed with the 3 earlier ticks, layer 1 only (no retexture / hole fill / memory
          layer / sky / shadow). The candidate flags (--smear-cap-px, --smear-edge) are applied by the renderer's own render_tick.
  far     the --far-at-cap preview path (Michael's t160 still, rv_far_depth.render_gap_rects), flags otherwise default, full layer stack (retex,
          memory 12-tick warm-up, sky, shadow), bev_densify off. Layer 1 of that render = what render_far observed.
Per tick: t<tick>_rgb.png, _drawn.png (any layer), _obs.png (layer 1). The scorer blackens every non-observed px for the primary metrics.
A candidate is rendered by ITS OWN renderer: --worktree points at a checkout of the candidate branch (this script only drives it).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASELINE_SHA = "7b5dc35"
EXIT_OK, EXIT_ARGS, EXIT_NOT_JUDGED = 0, 2, 3


class SmearFlagError(Exception):
    pass


def _is_off(v) -> bool:
    return v is None or v is False


def forward_smear_flags(clip, args) -> dict:
    """Copy EVERY parsed smear_* argument (A' --smear-cap-px, B --smear-edge, C1 --smear-ellipse, C2' --smear-softz, and any future
    --smear-*) onto the Clip, then verify it landed. A requested flag the Clip cannot hold, or one that did not land, raises
    SmearFlagError: a flag is never silently dropped. Returns the active smear flags read back from the Clip."""
    names = sorted(k for k in vars(args) if k.startswith("smear_"))
    for name in names:
        want = getattr(args, name)
        if not hasattr(clip, name):
            if not _is_off(want):
                raise SmearFlagError(f"--{name.replace('_', '-')} = {want!r} requested, but this renderer's Clip has no attribute {name!r}")
            continue
        setattr(clip, name, want)
    active = {}
    for name in names:
        want = getattr(args, name)
        if not hasattr(clip, name):
            continue
        got = getattr(clip, name)
        same = (bool(got) == bool(want)) if isinstance(want, bool) else (got == want)
        if not same:
            raise SmearFlagError(f"--{name.replace('_', '-')} = {want!r} did not reach the Clip (Clip.{name} = {got!r})")
        active[name] = got
    return active


def clip_smear_state(clip) -> dict:
    return {k: getattr(clip, k) for k in sorted(vars(clip)) if k.startswith("smear_")} if hasattr(clip, "__dict__") else {}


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
# rv_far_preview.parse_args destinations at the baseline; anything else a candidate adds is reported in render_meta.json "new_args"
BASELINE_DESTS = frozenset(['bev_densify', 'clip', 'far_at_cap', 'fps', 'frames', 'height', 'held_out', 'legacy', 'mask', 'memory_warmup', 'no_memory',
                            'no_retex', 'no_shadow', 'no_sky', 'out', 'point_budget', 'ribbon', 'ribbon_check', 'splat_px', 'start', 'stills', 'stride',
                            'target_fps', 'width'])
PRESETS = {"layer1": {"far_at_cap": False, "bev_densify": True, "layers": False, "warmup": 3},
           "far": {"far_at_cap": True, "bev_densify": False, "layers": True, "warmup": 12}}


def load_preview(worktree: Path):
    wt = Path(worktree).resolve()
    sys.path[:0] = [str(wt / "scripts"), str(wt)]
    import rv_far_preview as P  # noqa: E402
    if Path(P.__file__).resolve().parent != wt / "scripts":
        raise SystemExit(f"error: rv_far_preview was not loaded from {wt}/scripts ({P.__file__})")
    return P


def git_head(wt: Path) -> str:
    return subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def gt_valid(P, clip, cam: str, tick: int):
    """(GT rgb, G): recorded depth finite, 0.5 m <= d <= the camera's far cap, sem != SKY, not ego body (Breaker prereg s3)."""
    F = P.F
    rgb = cv2.cvtColor(cv2.imread(str(clip.frame_file(cam, tick)), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    dcm = cv2.imread(str(clip.frame_file(cam, tick, "_depth")), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(clip.frame_file(cam, tick, "_sem")), cv2.IMREAD_UNCHANGED)
    if rgb is None or dcm is None or sem is None:
        raise FileNotFoundError(f"GT files missing for {cam} tick {tick}")
    far = float(clip.cams[cam]["far_m"])
    depth = F.recorded_depth_to_m(dcm, far)
    ok = np.isfinite(depth) & (depth >= 0.5) & (depth <= far) & (sem != clip.sem.get("SKY", -999))
    G = ok.copy()
    if ok.any():
        view = F.SourceFrame(cam=clip.source_pose(cam), rgb=np.zeros(depth.shape + (3,), np.uint8), depth_m=np.where(ok, depth, np.nan).astype(np.float32),
                             keep_mask=ok, stride=1)
        pts, _c, _f = F.unproject_unbounded(view)
        ys, xs = np.nonzero(ok)  # unproject walks the valid px in row-major order
        if len(ys) != pts.shape[0]:
            raise RuntimeError("unproject_unbounded returned a different point count than the valid-pixel count")
        G[ys, xs] = F.outside_ego_body(pts)
    return rgb, G


def frames_clip_of(argv) -> str:
    """The --frames-clip value in argv (default clip015), for callers that inspect an invocation."""
    argv = list(argv)
    for i, x in enumerate(argv):
        if x == "--frames-clip" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--frames-clip="):
            return x.split("=", 1)[1]
    return C.DEFAULT_CLIP


def cmd_extract_gt(a) -> int:
    P = load_preview(ROOT)
    clip = P.Clip(Path(a.clip))
    frames = C.frames_for(a.frames_clip)
    mp = Path(a.frozen) / "frozen_manifest.json"
    if mp.exists() and "G" in json.loads(mp.read_text()):
        print(f"error: GT-valid masks already exist in {a.frozen}: they are never overwritten", file=sys.stderr)
        return EXIT_ARGS
    times, masks = {}, {}
    for cam, ticks in frames.items():
        d = Path(a.out) / cam
        d.mkdir(parents=True, exist_ok=True)
        for t in ticks:
            if t not in clip.avail[cam]:
                print(f"error: {cam} has no recorded frame at tick {t}", file=sys.stderr)
                return EXIT_NOT_JUDGED
            rgb, G = gt_valid(P, clip, cam, t)
            cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            masks[(cam, t)] = G
            times[str(t)] = float(clip.t[t])
    (Path(a.out) / "times.json").write_text(json.dumps(times, indent=1, sort_keys=True) + "\n")
    C.save_frozen(a.frozen, masks, kind="G")
    print(f"wrote GT rgb + times + {len(masks)} GT-valid masks")
    return EXIT_OK


def memo_gather(P, keep: int = 14):
    """Warm-up gathers of overlapping windows are identical (same clip, same held-out): cache the cloud per tick. Results are unchanged."""
    orig, store = P.gather, {}

    def wrapped(clip, i, mask_mode, road, **kw):
        if any(kw.get(k) is not None for k in ("cache", "sky_out", "stats", "nbr_out", "edge_out")):
            return orig(clip, i, mask_mode, road, **kw)
        key = (i, clip.held_out, mask_mode, kw.get("stride"), kw.get("budget"))
        if key not in store:
            if len(store) >= keep:
                store.pop(next(iter(store)))
            store[key] = orig(clip, i, mask_mode, road, **kw)
        return store[key]

    P.gather = wrapped


def cmd_render(a) -> int:
    wt = Path(a.worktree or ROOT).resolve()
    P = load_preview(wt)
    pre = PRESETS[a.path]
    try:
        extra = shlex.split(a.preview_args or "")
        args = P.parse_args(["--clip", a.clip, *BASE_ARGS, "--held-out", a.cam, *extra])
    except SystemExit:
        print("error: --preview-args rejected by rv_far_preview.parse_args", file=sys.stderr)
        return EXIT_ARGS
    if args.far_at_cap != pre["far_at_cap"] and args.far_at_cap:
        print(f"error: --far-at-cap belongs to --path far (path {a.path} was asked)", file=sys.stderr)
        return EXIT_ARGS
    if args.splat_px is not None and not pre["far_at_cap"]:
        print("error: --splat-px applies to --path far only", file=sys.stderr)
        return EXIT_ARGS
    if a.freeze:
        diff = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", BASELINE_SHA, "--", "scripts/rv_far_preview.py", "python", ":(exclude)python/viz/rv_smear_score.py"])
        if diff.returncode != 0 or extra:
            print(f"error: --freeze only on the baseline renderer ({BASELINE_SHA}, no --preview-args)", file=sys.stderr)
            return EXIT_ARGS
        mp = Path(a.freeze) / "frozen_manifest.json"
        if mp.exists() and a.cam in json.loads(mp.read_text()).get("BO_" + a.path, {}):
            print(f"error: BO_{a.path} for {a.cam} already exists in {a.freeze}: never overwritten", file=sys.stderr)
            return EXIT_ARGS
    ticks = [int(t) for t in a.ticks.split(",")] if a.ticks else list(C.frames_for(a.frames_clip)[a.cam])
    if not a.ticks:
        C.check_ticks(a.cam, ticks, clip=a.frames_clip)
    warmup = pre["warmup"] if a.warmup is None else a.warmup
    F = P.F
    P.hud = lambda *x, **k: None  # no text overlay in a scored image
    F.composite_ribbon = lambda *x, **k: None  # no ribbon either
    if not a.no_memo:
        memo_gather(P)
    clip = P.Clip(Path(a.clip), far_at_cap=pre["far_at_cap"])
    clip.splat_px = P.splat_px_from_args(args) if hasattr(P, "splat_px_from_args") else None
    clip.bev_densify = bool(pre["bev_densify"] or args.bev_densify)
    clip.held_out = a.cam
    try:
        forward_smear_flags(clip, args)  # every smear_* flag (A', B, C1, C2', ...): the renderer's own render_tick reads them off the Clip
    except SmearFlagError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    if hasattr(P, "apply_args"):
        P.apply_args(clip, args)
    try:
        smear_active = forward_smear_flags(clip, args)  # re-apply + verify after apply_args
    except SmearFlagError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    smear_seen = []

    def _check_clip_flags(cl):
        st = clip_smear_state(cl)
        for k, v in smear_active.items():
            got = st.get(k)
            if (bool(got) if isinstance(v, bool) else got) != (bool(v) if isinstance(v, bool) else v):
                raise SmearFlagError(f"Clip.{k} = {got!r} at render time, requested {v!r}")
        smear_seen.append(st)
    new_args = sorted(set(vars(args)) - BASELINE_DESTS)
    if new_args:
        print(f"note: flags unknown to the baseline parser: {new_args} (set on the Clip when named smear_*; else only via apply_args)", file=sys.stderr)
    road = P.road_classes(clip.sem)
    chase = clip.source_pose(a.cam)
    out = Path(a.out)
    (out / a.cam).mkdir(parents=True, exist_ok=True)
    obs_masks, render_s, per = {}, {}, {}
    load_start = os.getloadavg()[0]
    for t in ticks:
        if t not in clip.avail[a.cam]:
            print(f"error: held-out camera {a.cam} has no frame at tick {t}", file=sys.stderr)
            return EXIT_NOT_JUDGED
        clip.bev_memory = None
        enh = P.make_enhance(clip, retex=pre["layers"], memory=pre["layers"], sky=pre["layers"], shadow=pre["layers"])
        if a.path == "far" and (args.no_retex or args.no_memory or args.no_sky or args.no_shadow):
            enh = P.make_enhance(clip, retex=not args.no_retex, memory=not args.no_memory, sky=not args.no_sky, shadow=not args.no_shadow)
        if enh.memory is not None or clip.bev_densify:
            P.warm_memory(clip, enh, t - warmup, warmup, args.mask, road)
        t0 = time.time()
        try:
            _check_clip_flags(clip)  # the flags on the Clip right before this tick renders must be the requested ones
            img, m = P.render_tick(clip, t, chase, None, args.mask, road, args.ribbon, 1.0, enh=enh)
        except (ValueError, SmearFlagError) as e:  # e.g. a candidate renderer refusing a flag on the far path
            print(f"error: renderer refused: {e}", file=sys.stderr)
            return EXIT_ARGS
        render_s[str(t)] = round(time.time() - t0, 3)
        layers = getattr(enh, "last", None) or {}
        obs = np.asarray(layers["observed"], bool)
        drawn = np.zeros_like(obs)
        for v in layers.values():
            if isinstance(v, np.ndarray) and v.dtype == bool and v.shape == obs.shape:
                drawn |= v
        base = out / a.cam / f"t{t:06d}"
        cv2.imwrite(f"{base}_rgb.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{base}_drawn.png", np.where(drawn, 255, 0).astype(np.uint8))
        cv2.imwrite(f"{base}_obs.png", np.where(obs, 255, 0).astype(np.uint8))
        obs_masks[(a.cam, t)] = obs
        per[str(t)] = {"obs_px": int(obs.sum()), "drawn_px": int(drawn.sum()), "points": m.get("points"), "peak_rss_mb": m.get("peak_rss_mb"),
                       "smear": m.get("smear")}
        print(json.dumps({"tick": t, "render_s": render_s[str(t)], **{k: v for k, v in per[str(t)].items() if k != "smear"}}), flush=True)
    meta = {"cam": a.cam, "path": a.path, "ticks": ticks, "clip": str(a.clip), "head": git_head(wt), "worktree": str(wt), "baseline_sha": BASELINE_SHA,
            "flags": extra, "new_args": new_args, "warmup": warmup, "render_s": render_s, "load_start": round(load_start, 2), "load_end": round(os.getloadavg()[0], 2),
            "per_tick": per, "memo_gather": not a.no_memo, "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)}
    (out / "render_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    # active smear flags, read back from the Clip at every render_tick, + candidate head (sidecar: render_meta.json unchanged)
    flags_doc = {"cam": a.cam, "path": a.path, "ticks": ticks, "frames_clip": a.frames_clip, "head": meta["head"], "worktree": str(wt),
                 "preview_args": extra, "smear_flags": smear_active, "clip_smear_state_seen": sorted({json.dumps(x, sort_keys=True) for x in smear_seen}),
                 "ticks_checked": len(smear_seen), "harness_render": git_head(ROOT)}
    (out / "smear_flags.json").write_text(json.dumps(flags_doc, indent=1, sort_keys=True) + "\n")
    if a.freeze:
        C.save_frozen(a.freeze, obs_masks, kind="BO_" + a.path)
        print(f"froze {len(obs_masks)} baseline-observed masks (BO_{a.path}) -> {a.freeze}")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("extract-gt")
    g.add_argument("--clip", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--frozen", required=True)
    g.add_argument("--frames-clip", default=C.DEFAULT_CLIP, choices=sorted(C.CLIP_FRAMES), help="preregistered frame lists (default clip015)")
    r = sub.add_parser("render")
    r.add_argument("--clip", required=True)
    r.add_argument("--cam", required=True, choices=sorted(C.FRAMES))
    r.add_argument("--path", required=True, choices=sorted(PRESETS))
    r.add_argument("--out", required=True)
    r.add_argument("--worktree", default=None, help="checkout whose scripts/rv_far_preview.py renders (default: this one)")
    r.add_argument("--preview-args", default="", help="flags for rv_far_preview.parse_args; use the = form: --preview-args='--smear-cap-px 5'")
    r.add_argument("--ticks", default=None, help="comma list (smoke tests only; not the preregistered list)")
    r.add_argument("--warmup", type=int, default=None, help="memory warm-up ticks (default: 3 for layer1, 12 for far)")
    r.add_argument("--freeze", default=None)
    r.add_argument("--frames-clip", default=C.DEFAULT_CLIP, choices=sorted(C.CLIP_FRAMES), help="preregistered frame lists (default clip015)")
    r.add_argument("--no-memo", action="store_true", help="disable the warm-up gather cache (identical output, slower)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_ARGS if e.code else EXIT_OK
    return cmd_extract_gt(a) if a.cmd == "extract-gt" else cmd_render(a)


if __name__ == "__main__":
    raise SystemExit(main())
