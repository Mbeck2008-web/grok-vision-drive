#!/usr/bin/env python3
"""clip015 before/after harness for the Reality View far path (GVD, gvd/rv-clip015-harness). SCRIPT ONLY: no renderer or product code.

One ruler for every RV branch: it renders clip015 from /workspace/rv-preview/v2src (RGB + GT depth, NO seg) at a frozen tick set with the code of any
git ref / worktree and reports, per tick and in total: disc share, hatch count, thin holes, smear_any, memory fill px, peak RSS.
v2src is read only. Segmentation is SYNTHESIZED wherever the preview needs it (sky = sensor no-return, every other px class 0), so class masks,
vehicle filtering and car-smear are NOT exercised; every output says so. Not c017, not net output, GT depth, offline, CPU only.

Usage (venv312; the code under test needs numpy + opencv only):
  /workspace/skeptic/venv312/bin/python scripts/rv_clip015_harness.py --code 7e6c03e --out /tmp/h/base          # a git ref of this repo
  ... --code /path/to/worktree --out /tmp/h/pr352 --preview-args=--no-memory-tiers                             # a worktree + preview flags
  ... --code origin/gvd/rv-nearest-time-fill --out /tmp/h/ntf --stills /tmp/h/ntf_stills --ticks 110,160,200
Writes <out>.json, <out>.tsv (per tick + TOTAL) and <out>_frames.tsv (per hatch frame). --preview-args is one shlex string handed to
scripts/rv_far_preview.py after "--clip --out --start --frames 1 --stills 0 --far-at-cap" (use the --preview-args=... form).

FROZEN METRICS (each copied from its source; a source is a file:line, an exact quote lives there). Nothing here is new.
 M1 disc_share  [rv_memory_foot_cap_prereg.md:8-9 (Breaker, /workspace/shared-cache/handoffs/), same number as rv_side_noise_rootcause.md:15 "Table A" and
                memabl.py:10-27 (/workspace/swarm/swarm-4/scratch/side-noise/)]: in rv_far_view.render_memory the points handed to the splat renderer (the
                "sel" set: inside the 960x540 far chase image and within MEMORY_DILATE_PX of an unobserved pixel of the live render) get
                d = max(2, min(fy * foot_given_to_the_renderer / z_chase, 16)) px; disc_share = 100 * #(d > 8) / #sel (%). Full preview tick, --far-at-cap,
                2 px round splats (default), memory warm-up 12 ticks. The foot is captured from the actual renderer call.
 M2 hatch_lines, thin_hole_px, hole_pct, obs_px  [rv_hatch_diagnosis.md:10 (Tracer), code rv_hatch_proof.py:200-207 hatch() (/workspace/swarm/swarm-2/logs/rv_hatch/)]:
                obs = SplatRender.observed; clo = closing(obs, 15x15); hole = clo & ~obs; thin = hole & ~opening(hole, 5x5); hatch_lines = # 8-connected
                components of thin with area >= 15 px and max(bbox w, h) >= 10 px; thin_hole_px = |thin|; hole_pct = 100 |hole| / |clo|; obs_px = |obs|.
                Path [rv_hatch_diagnosis.md:7, rv_hatch_proof.py:128-137 base_points()/render()]: LIVE per-camera points, one source camera at a time,
                RFD.render_far(p, c, foot, far chase 960x540, splat_px=2.0, limit_foot=True, fade=True), GT depth, tf = None (no stale transform),
                keep = finite depth > 0, points outside the ego body only. The memory layer is NOT in this path.
 M3 smear_any   [trace.smear_masks, /workspace/gvd-main/scratch/rv-splats/trace.py:53-60 (+ seen_check :34-51, chase_points :26-32, cam_views :11-24), as used in
                the #352 clip015 run, rv_nearest_time_fill_6d33b2a.md "Real-clip clip015"]: px of the MEMORY fill (observed & drawn by the memory layer) whose
                depth is < 0.8 * RFD.SKY_DOME_M and whose 3-D point no source camera sees (depth agreeing within max(0.5 m, 5 % z)) while some camera has a nearer
                surface there. Source views per tick = latest frame <= tick per camera, <= MAX_STALE_S old, ROW pose (trace.cam_views), GT depth.
 M4 mem_fill_px [metrics.json px_memory of rv_far_preview; = memory-layer px that fill_unobserved painted]; mem_fill_pct = metrics memory_pct_of_pixels.
 M5 peak_rss_mb [resource.getrusage(RUSAGE_SELF).ru_maxrss of the worker process; = metrics.json peak_rss_mb for the preview]. A MEASUREMENT: it varies
                run to run (about +-1 %), so it is excluded from canonical_md5 / tsv_det_md5 and kept under "rss_mb" / the last 2 TSV columns.
FROZEN FRAME SETS: full-preview ticks = TICKS below (t110/t160/t200 + Tracer's held-out ticks). Hatch frames = HATCH_EXPLORATORY (rv_hatch_proof.py:23,
 the 7 frames Tracer ran BEFORE pre-registering: NOT pre-registered) + HATCH_HELDOUT (rv_hatch_diagnosis.md:16-17, 8 frames, chosen before any run).
OPEN DEFINITIONS (not resolved here, see the handoff): disc share is the MEMORY-layer share (M1); rv_side_noise_rootcause.md "Table B" (and ablate.py:60) uses a
 different "disc_pct" (live per-camera points, % of chase-visible points with d > 8) which this harness does NOT compute; Tracer's "smear" (cross_depth_new_px,
 rv_hatch_diagnosis.md:13) needs a base AND a variant render in one process and is NOT computed (smear_any is the pinned smear here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
V2SRC = Path("/workspace/rv-preview/v2src")
HARNESS_VERSION = 1
SEG_LABEL = "SYNTHESIZED seg (v2src has none): sky = sensor no-return, every other px class 0; no vehicle classes, so car-smear is not scored"

TICKS = (110, 131, 146, 160, 175, 200, 205)
# rv_hatch_proof.py:23 (exploratory, NOT pre-registered) and rv_hatch_diagnosis.md:16-17 (held-out, pre-registered 16:17 CST)
HATCH_EXPLORATORY = ((110, "pillarL"), (110, "pillarR"), (110, "repeatL"), (110, "repeatR"), (160, "pillarL"), (160, "repeatL"), (200, "pillarL"))
HATCH_HELDOUT = ((131, "pillarL"), (131, "repeatL"), (146, "pillarR"), (146, "repeatR"), (175, "pillarL"), (175, "repeatL"), (205, "pillarL"), (205, "repeatL"))
SYNTH_SKY_CLASS = 21  # sem_classes.json "21": "SKY"
CHASE_W, CHASE_H = 960, 540
DISC_MIN_D, DISC_MAX_D, DISC_GT = 2.0, 16.0, 8.0  # rv_memory_foot_cap_prereg.md:9 ; memabl.py:25


# ---------------------------------------------------------------- metrics (pure functions; the test pins them on fixtures with known answers)
def hatch(obs: np.ndarray) -> dict:
    """M2, rv_hatch_proof.py:200-207 (rv_hatch_diagnosis.md:10)."""
    obs = np.asarray(obs, bool)
    clo = cv2.morphologyEx(obs.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    hole = clo & ~obs
    thick = cv2.morphologyEx(hole.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    thin = hole & ~thick
    n, _lab, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    lines = sum(1 for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 15 and max(st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]) >= 10)
    return dict(hatch_lines=int(lines), thin_hole_px=int(thin.sum()), hole_pct=round(float(100.0 * hole.sum() / max(1, clo.sum())), 3), obs_px=int(obs.sum()))


def chase_z(pts: np.ndarray, chase) -> np.ndarray:
    return ((np.asarray(pts, np.float64).reshape(-1, 3) - np.asarray(chase.pos, np.float64)) @ chase.rotation_matrix().T)[:, 2]


def disc_counts(pts: np.ndarray, foot: np.ndarray, chase) -> tuple[int, int]:
    """M1 (rv_memory_foot_cap_prereg.md:9, memabl.py:25): (#points handed to the renderer, #points drawn with d > 8 px)."""
    z = chase_z(pts, chase)
    f = np.asarray(foot, np.float64).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.maximum(DISC_MIN_D, np.minimum(chase.fy * f / z, DISC_MAX_D))
    return int(d.size), int((d > DISC_GT).sum())


def cam_views(P, F, clip, i):
    """trace.py:11-24 (verbatim logic): [(cam id, CameraPose, depth_m, sem, stale transform)] for the latest frame <= tick i of every rig camera."""
    out = []
    for cid in P.RIG:
        js = [j for j in clip.avail[cid] if j <= i]
        if not js:
            continue
        j = js[-1]
        if clip.t[i] - clip.t[j] > P.MAX_STALE_S:
            continue
        dcm = cv2.imread(str(clip.frame_file(cid, j, "_depth")), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(clip.frame_file(cid, j, "_sem")), cv2.IMREAD_UNCHANGED)
        if sem.ndim == 3:
            sem = sem[..., 0]
        d = F.recorded_depth_to_m(dcm, clip.cams[cid]["far_m"])
        tf = None if j == i else F.stale_transform(clip.rot[i], clip.pos[i], clip.rot[j], clip.pos[j], clip.ref)
        out.append((cid, clip.source_pose(cid), d, sem, tf))
    return out


def _chase_points(chase, depth, mask):  # trace.py:26-32
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(np.float64)
    x = (u + 0.5 - chase.cx) / chase.fx * z
    y = -(v + 0.5 - chase.cy) / chase.fy * z
    p = np.asarray(chase.pos, np.float64) + np.stack([x, y, z], 1) @ chase.rotation_matrix()
    return v, u, p


def _seen_check(views, veh_ids, P3, rel=0.05, abs_m=0.5):  # trace.py:34-51
    n = len(P3)
    seen = np.zeros(n, bool)
    behind_veh = np.zeros(n, bool)
    behind_any = np.zeros(n, bool)
    for _cid, cam, d, sem, tf in views:
        p = P3 if tf is None else (P3 - tf[1][None, :]) @ tf[0]
        c = (p - np.asarray(cam.pos)[None, :]) @ cam.rotation_matrix().T
        z = c[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.floor(cam.cx + cam.fx * c[:, 0] / z)
            v = np.floor(cam.cy - cam.fy * c[:, 1] / z)
        ok = (z > 0.1) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        k = np.nonzero(ok)[0]
        uu = u[k].astype(int)
        vv = v[k].astype(int)
        dz = d[vv, uu]
        tol = np.maximum(abs_m, rel * z[k])
        agree = np.isfinite(dz) & (np.abs(dz - z[k]) <= tol)
        nearer = np.isfinite(dz) & (dz < z[k] - tol)
        seen[k[agree]] = True
        behind_any[k[nearer]] = True
        behind_veh[k[nearer & np.isin(sem[vv, uu], list(veh_ids))]] = True
    return seen, behind_veh & ~seen, behind_any & ~seen


def smear_masks(chase, observed, depth_m, views, veh_ids, sky_dome_m):
    """M3, trace.py:53-60: (car-smear mask, smear_any mask) of the drawn px in observed/depth_m."""
    m = np.asarray(observed, bool) & (depth_m > 0) & (depth_m < 0.8 * sky_dome_m)
    v, u, p = _chase_points(chase, depth_m, m)
    _seen, bv, ba = _seen_check(views, veh_ids, p)
    h, w = m.shape
    car = np.zeros((h, w), bool)
    anyb = np.zeros((h, w), bool)
    car[v[bv], u[bv]] = True
    anyb[v[ba], u[ba]] = True
    return car, anyb


# ---------------------------------------------------------------- shim (clip015 + synthesized seg), v2src read only
def build_shim(v2src: Path, dest: Path) -> dict:
    """Symlinks to v2src RGB + GT depth, a synthesized _sem (sky = no-return, else 0) written under dest, collect.json from clip_tags.json."""
    cl = Path(v2src) / "clip015"
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("state.jsonl", "cameras.json", "sem_classes.json", "clip_tags.json"):
        p = dest / f
        if not p.is_symlink() and not p.exists():
            p.symlink_to(cl / f)
    (dest / "collect.json").write_text(json.dumps({"ego": {"model": json.loads((cl / "clip_tags.json").read_text())["ego_model"]}}))
    rows = [json.loads(line) for line in (cl / "state.jsonl").open()]
    n = dict(rgb=0, depth=0, sem=0, missing=0)
    for r in rows:
        for key, ent in r["cams"].items():
            rel = ent["file"] if isinstance(ent, dict) else ent
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if key.endswith("_sem"):
                dk = key[:-4] + "_depth"
                de = r["cams"].get(dk)
                if de is None:
                    continue
                cam = key[:-4]
                drel = de["file"] if isinstance(de, dict) else de
                gp = Path(v2src) / "gt_eval_only" / (cam + "_depth") / Path(drel).relative_to("raw/" + cam + "_depth")
                if not gp.exists():
                    n["missing"] += 1
                    continue
                if not dst.exists():
                    d = cv2.imread(str(gp), cv2.IMREAD_UNCHANGED)
                    sentinel = min(65535, int(round(float(r["cams"][cam]["far_m"]) * 100.0)))
                    sem = np.zeros(d.shape[:2], np.uint8)
                    sem[(d >= sentinel) | (d <= 0)] = SYNTH_SKY_CLASS
                    cv2.imwrite(str(dst), sem)
                    n["sem"] += 1
            elif key.endswith("_depth"):
                cam = key[:-6]
                gp = Path(v2src) / "gt_eval_only" / (cam + "_depth") / Path(rel).relative_to("raw/" + cam + "_depth")
                if not gp.exists():
                    n["missing"] += 1
                    continue
                if not dst.is_symlink() and not dst.exists():
                    dst.symlink_to(gp)
                    n["depth"] += 1
            else:
                sp = cl / rel
                if not sp.exists():
                    n["missing"] += 1
                    continue
                if not dst.is_symlink() and not dst.exists():
                    dst.symlink_to(sp)
                    n["rgb"] += 1
    return n


# ---------------------------------------------------------------- code under test
def load_code(root: Path) -> types.SimpleNamespace:
    """Import the renderer from a code root (a repo checkout). Only this root is on sys.path first."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import rv_far_preview as P
    from python.viz import rv_far_depth as RFD
    from python.viz import rv_far_view as F
    from python.viz.reality_view_c import CameraPose, chase_pose_preset

    return types.SimpleNamespace(P=P, RFD=RFD, F=F, CameraPose=CameraPose, chase_pose_preset=chase_pose_preset, root=root)


def _src_pose(code, c):  # rv_hatch_proof.py:30-35
    fwd = np.asarray(c["direction"], np.float64)
    up = np.asarray(c["up"], np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    k = c["intrinsics"]
    return code.CameraPose(cam_id=c["id"], pos=tuple(c["pos_m"]), right=tuple(right), up=tuple(up / np.linalg.norm(up)), fwd=tuple(fwd / np.linalg.norm(fwd)),
                           width=int(c["resolution"][0]), height=int(c["resolution"][1]), fx=float(k["fx"]), fy=float(k["fy"]), cx=float(k["cx"]), cy=float(k["cy"]),
                           near_m=0.05, far_m=code.F.RV_FAR_UNBOUNDED_M)


def hatch_frame(code, v2src: Path, cid: str, tick: int) -> dict:
    """M2 on one live per-camera frame (rv_hatch_proof.py:38-45 load(), 128-137 base_points()/render())."""
    F, RFD = code.F, code.RFD
    cams = {c["id"]: c for c in json.load(open(Path(v2src) / "clip015" / "cameras.json"))["cameras"]}
    name = f"{tick:06d}.png"
    rgb = cv2.cvtColor(cv2.imread(str(Path(v2src) / "clip015" / "raw" / cid / "000" / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    dcm = cv2.imread(str(Path(v2src) / "gt_eval_only" / f"{cid}_depth" / "000" / name), cv2.IMREAD_UNCHANGED)
    depth = F.recorded_depth_to_m(dcm, cams[cid]["far_m"]).astype(np.float64)
    valid = np.isfinite(depth) & (depth > 0)
    view = F.SourceFrame(cam=_src_pose(code, cams[cid]), rgb=rgb, depth_m=depth.astype(np.float32), keep_mask=valid, stride=1, labels=None)
    p, c, f = F.unproject_unbounded(view)
    body = F.outside_ego_body(p)
    chase = code.chase_pose_preset("far", CHASE_W, CHASE_H)
    sc = RFD.render_far(p[body], c[body], f[body], chase, splat_px=2.0, limit_foot=True, fade=True)
    return dict(tick=int(tick), cam=cid, **hatch(sc.observed))


# ---------------------------------------------------------------- workers (one subprocess each, so peak RSS is per job)
def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def worker_hatch(a) -> None:
    code = load_code(Path(a.code_root))
    frames = [hatch_frame(code, Path(a.v2src), cid, a.tick) for cid in a.cams.split(",")]
    json.dump(dict(frames=frames, rss_mb=_rss_mb()), open(a.result, "w"))


def worker_preview(a) -> None:
    code = load_code(Path(a.code_root))
    P, F, RFD = code.P, code.F, code.RFD
    rec = dict(n_sel=0, n_gt8=0, calls=0, layer=None, filled=None)
    orig_rm, orig_fill = F.render_memory, F.fill_unobserved

    def rm(*args, **kw):  # observational: record the foot handed to the renderer, change nothing
        args = list(args)
        chase = args[4] if len(args) > 4 else kw["chase"]
        base = (args[8] if len(args) > 8 else kw.get("renderer")) or F.render_splats

        def rec_renderer(pts, cols, foot, ch, **k2):
            n, g = disc_counts(pts, foot, chase)
            rec["n_sel"] += n
            rec["n_gt8"] += g
            return base(pts, cols, foot, ch, **k2)

        if len(args) > 8:
            args[8] = rec_renderer
        else:
            kw["renderer"] = rec_renderer
        layer = orig_rm(*args, **kw)
        rec["calls"] += 1
        rec["layer"] = layer
        return layer

    def fill(img, taken, layer):
        out, filled = orig_fill(img, taken, layer)
        rec["filled"] = np.array(filled, bool)
        return out, filled

    F.render_memory, F.fill_unobserved = rm, fill
    out = Path(a.out_dir)
    P.main(["--clip", str(a.shim), "--out", str(out), "--start", str(a.tick), "--frames", "1", "--stills", "0", "--far-at-cap"] + shlex.split(a.preview_args))
    m = json.load(open(out / "metrics.json"))["frames"][0]
    res = dict(tick=a.tick, px_memory_metrics=int(m["px_memory"]), mem_fill_pct=m.get("memory_pct_of_pixels"), cams_stale_ticks=m.get("cams"),
               memory_layer_calls=rec["calls"], disc_sel_pts=rec["n_sel"], disc_gt8_pts=rec["n_gt8"])
    res["disc_share_pct"] = round(100.0 * rec["n_gt8"] / max(1, rec["n_sel"]), 3)
    if rec["filled"] is not None:
        filled = rec["filled"]
        clip = P.Clip(Path(a.shim), far_at_cap=True)
        chase = P.make_chase(CHASE_W, CHASE_H)
        veh = {clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem}
        views = cam_views(P, F, clip, a.tick)
        layer = rec["layer"]
        _car, anyb = smear_masks(chase, filled & np.asarray(layer.observed, bool), np.asarray(layer.depth_m), views, veh, RFD.SKY_DOME_M)
        res.update(mem_fill_px=int(filled.sum()), smear_any_px=int(anyb.sum()), smear_views=[v[0] for v in views])
    else:
        res.update(mem_fill_px=0, smear_any_px=0, smear_views=[])
    fr = out / "frames" / "0000.png"
    res["preview_frame_md5"] = hashlib.md5(fr.read_bytes()).hexdigest()
    res["rss_mb"] = _rss_mb()
    json.dump(res, open(a.result, "w"))


# ---------------------------------------------------------------- controller
def _run_worker(py: str, args: list[str]) -> None:
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.run([py, str(Path(__file__).resolve())] + args, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"worker failed rc={p.returncode}: {' '.join(args[:6])}\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")


def resolve_code(spec: str, work: Path) -> tuple[Path, str, bool]:
    """(code root, sha or 'worktree', created-by-us). A directory is used as is; anything else is a git ref of this repo, checked out detached under work/."""
    pth = Path(spec)
    if pth.is_dir():
        sha = subprocess.run(["git", "-C", str(pth), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "worktree"
        return pth.resolve(), sha, False
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", spec + "^{commit}"], capture_output=True, text=True)
    if sha.returncode != 0:
        raise SystemExit(f"cannot resolve --code {spec!r}: {sha.stderr.strip()}")
    sha = sha.stdout.strip()
    wt = work / f"code_{sha[:12]}"
    if not wt.exists():
        subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), sha], check=True, capture_output=True)
    return wt, sha, True


def tsv_text(data: dict, rss: bool) -> str:
    cols = ["tick", "hatch_frames", "hatch_lines", "thin_hole_px", "hatch_obs_px", "disc_sel_pts", "disc_gt8_pts", "disc_share_pct", "mem_fill_px", "mem_fill_pct",
            "smear_any_px", "preview_frame_md5"]
    rcols = ["rss_preview_mb", "rss_hatch_mb"]
    lines = [f"# harness v{data['harness_version']} code={data['code']['ref']} sha={data['code']['sha']} preview_args={data['code']['preview_args']!r}",
             f"# seg: {data['seg']}", "\t".join(cols + (rcols if rss else []))]
    for r in data["per_tick"] + [data["totals"]["all"]]:
        row = [r.get(c, "") for c in cols]
        if rss:
            row += [r.get(c, "") for c in rcols]
        lines.append("\t".join("" if v is None else str(v) for v in row))
    return "\n".join(lines) + "\n"


def _no_rss(o):
    """Drop every peak-RSS field (key starts with "rss"): a measurement, not a metric."""
    if isinstance(o, dict):
        return {k: _no_rss(v) for k, v in o.items() if not str(k).startswith("rss") and k != "canonical_md5"}
    if isinstance(o, list):
        return [_no_rss(v) for v in o]
    return o


def canonical_md5(data: dict) -> str:
    return hashlib.md5(json.dumps(_no_rss(data), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def aggregate(code_info: dict, ticks, per_tick_prev: dict, hatch_frames: list, rss_h: dict) -> dict:
    per_tick = []
    for t in ticks:
        pv = per_tick_prev[t]
        hf = [f for f in hatch_frames if f["tick"] == t]
        row = dict(tick=t, hatch_frames=len(hf), hatch_lines=sum(f["hatch_lines"] for f in hf), thin_hole_px=sum(f["thin_hole_px"] for f in hf),
                   hatch_obs_px=sum(f["obs_px"] for f in hf), disc_sel_pts=pv["disc_sel_pts"], disc_gt8_pts=pv["disc_gt8_pts"], disc_share_pct=pv["disc_share_pct"],
                   mem_fill_px=pv["mem_fill_px"], mem_fill_pct=pv["mem_fill_pct"], smear_any_px=pv["smear_any_px"], preview_frame_md5=pv["preview_frame_md5"],
                   rss_preview_mb=pv["rss_mb"], rss_hatch_mb=rss_h.get(t))
        per_tick.append(row)
    sel, g8 = sum(r["disc_sel_pts"] for r in per_tick), sum(r["disc_gt8_pts"] for r in per_tick)
    tot = dict(tick="TOTAL", hatch_frames=len(hatch_frames), hatch_lines=sum(f["hatch_lines"] for f in hatch_frames), thin_hole_px=sum(f["thin_hole_px"] for f in hatch_frames),
               hatch_obs_px=sum(f["obs_px"] for f in hatch_frames), disc_sel_pts=sel, disc_gt8_pts=g8, disc_share_pct=round(100.0 * g8 / max(1, sel), 3),
               mem_fill_px=sum(r["mem_fill_px"] for r in per_tick), mem_fill_pct=None, smear_any_px=sum(r["smear_any_px"] for r in per_tick), preview_frame_md5="",
               rss_preview_mb=max(r["rss_preview_mb"] for r in per_tick), rss_hatch_mb=max([v for v in rss_h.values()] or [None]))

    def sub(frames):
        return dict(frames=len(frames), hatch_lines=sum(f["hatch_lines"] for f in frames), thin_hole_px=sum(f["thin_hole_px"] for f in frames), obs_px=sum(f["obs_px"] for f in frames))

    ex = [f for f in hatch_frames if (f["tick"], f["cam"]) in set(HATCH_EXPLORATORY)]
    ho = [f for f in hatch_frames if (f["tick"], f["cam"]) in set(HATCH_HELDOUT)]
    data = dict(harness_version=HARNESS_VERSION, seg=SEG_LABEL, code=code_info, ticks=list(ticks), per_tick=per_tick,
                totals=dict(all=tot, hatch_exploratory_7_not_preregistered=sub(ex), hatch_heldout_8_preregistered=sub(ho)),
                hatch_frames=sorted(hatch_frames, key=lambda f: (f["tick"], f["cam"])),
                smear_views={str(t): per_tick_prev[t]["smear_views"] for t in ticks}, memory_layer_calls={str(t): per_tick_prev[t]["memory_layer_calls"] for t in ticks},
                px_memory_equals_metrics=all(per_tick_prev[t]["mem_fill_px"] == per_tick_prev[t]["px_memory_metrics"] for t in ticks))
    data["tsv_det_md5"] = hashlib.md5(tsv_text(data, False).encode()).hexdigest()
    data["rss_mb"] = dict(preview={str(r["tick"]): r["rss_preview_mb"] for r in per_tick}, hatch={str(t): v for t, v in rss_h.items()}, max=max(tot["rss_preview_mb"], tot["rss_hatch_mb"] or 0.0))
    data["canonical_md5"] = canonical_md5(data)
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worker", choices=("preview", "hatch"))
    ap.add_argument("--code", help="git ref of this repo, or a worktree/checkout path")
    ap.add_argument("--out", help="output prefix: <out>.json, <out>.tsv, <out>_frames.tsv")
    ap.add_argument("--v2src", default=str(V2SRC))
    ap.add_argument("--work", default=None, help="scratch dir (shim, renders, detached worktree); default a temp dir, removed at the end")
    ap.add_argument("--ticks", default=",".join(str(t) for t in TICKS))
    ap.add_argument("--preview-args", default="", help="shlex string for rv_far_preview.py, e.g. --preview-args=--no-memory-tiers")
    ap.add_argument("--stills", default=None, help="copy each tick's preview frame here as t<T>.png")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--code-root"), ap.add_argument("--tick", type=int), ap.add_argument("--cams"), ap.add_argument("--shim"), ap.add_argument("--out-dir"), ap.add_argument("--result")
    a = ap.parse_args(argv)
    if a.worker == "preview":
        return worker_preview(a) or 0
    if a.worker == "hatch":
        return worker_hatch(a) or 0
    if not a.code or not a.out:
        ap.error("--code and --out are required")
    v2src = Path(a.v2src)
    if not (v2src / "clip015" / "state.jsonl").exists():
        raise SystemExit(f"v2src not found: {v2src}")
    work_is_tmp = a.work is None
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="rv015h_"))
    work.mkdir(parents=True, exist_ok=True)
    root, sha, made_wt = resolve_code(a.code, work)
    ticks = [int(t) for t in a.ticks.split(",") if t]
    try:
        shim = work / "shim"
        build_shim(v2src, shim)
        py = sys.executable
        frames_by_tick: dict[int, list[str]] = {}
        for t, cid in HATCH_EXPLORATORY + HATCH_HELDOUT:
            if t in ticks:
                frames_by_tick.setdefault(t, []).append(cid)
        prev, hatch_frames, rss_h = {}, [], {}
        for t in ticks:
            od, rj = work / f"run_t{t}", work / f"prev_t{t}.json"
            _run_worker(py, ["--worker", "preview", "--code-root", str(root), "--tick", str(t), "--shim", str(shim), "--out-dir", str(od), "--result", str(rj),
                             f"--preview-args={a.preview_args}"])
            prev[t] = json.load(open(rj))
            if a.stills:
                Path(a.stills).mkdir(parents=True, exist_ok=True)
                shutil.copy(od / "frames" / "0000.png", Path(a.stills) / f"t{t}.png")
            if t in frames_by_tick:
                hj = work / f"hatch_t{t}.json"
                _run_worker(py, ["--worker", "hatch", "--code-root", str(root), "--tick", str(t), "--cams", ",".join(frames_by_tick[t]), "--v2src", str(v2src), "--result", str(hj)])
                h = json.load(open(hj))
                hatch_frames += h["frames"]
                rss_h[t] = h["rss_mb"]
        info = dict(ref=a.code, sha=sha, preview_args=a.preview_args, v2src=str(v2src))
        data = aggregate(info, ticks, prev, hatch_frames, rss_h)
        outp = Path(a.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.with_suffix(".json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        outp.with_suffix(".tsv").write_text(tsv_text(data, True))
        fl = ["tick\tcam\tset\thatch_lines\tthin_hole_px\thole_pct\tobs_px"]
        for f in data["hatch_frames"]:
            fl.append(f"{f['tick']}\t{f['cam']}\t{'heldout' if (f['tick'], f['cam']) in set(HATCH_HELDOUT) else 'exploratory'}\t{f['hatch_lines']}\t{f['thin_hole_px']}\t{f['hole_pct']}\t{f['obs_px']}")
        outp.with_name(outp.name + "_frames.tsv").write_text("\n".join(fl) + "\n")
        print(json.dumps(dict(sha=sha, canonical_md5=data["canonical_md5"], tsv_det_md5=data["tsv_det_md5"], totals=data["totals"]["all"]), indent=1))
    finally:
        if made_wt and not a.keep_work:
            subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(root)], capture_output=True)
        if work_is_tmp and not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
