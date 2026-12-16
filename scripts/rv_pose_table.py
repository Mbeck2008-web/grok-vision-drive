#!/usr/bin/env python3
"""Build a pose-at-capture table for a recorded clip (rv-pose-at-capture, Tracer): per-camera capture lag on the ego.sim_t clock.

For every camera X with a reference chain (default narrow:main, wide:main, pillarL:wide, pillarR:wide) and every row where both cameras have a frame and a
GT depth, scan the lag of X (X's pose = track at row sim_t - lag; the reference at its own lag) by the photometric residual of X's frame against the reference
camera's frame (python/viz/rv_pose_time.cross_cam_residuals), fit per frame, then take the median over frames with a block-bootstrap CI. A camera is
"identified" only with >= 30 fitted frames, a CI width <= 0.04 s and a constant-lag fit (>= 80 % of the per-frame lags within +-0.02 s of the median); every other camera is written with lag 0.0,
identified=false and the reason. A chained camera is fitted against its reference placed at the reference's own corrected pose, so its fit IS the lag vs main; its CI is its own CI widened by the
reference's, and the combined width must also be <= 0.04 s (rv_pose_time.compose_chain). Exit code 3 (table still written) when no camera other than the reference is identified.
The reference camera (main) is lag 0 by definition: a constant shift of all cameras together cannot be observed from images.
Nothing is written into the clip; the table is the only output (plus <out>.frames.json with every per-frame fit).

  python scripts/rv_pose_table.py --clip <clip_dir> [--gt-depth <root with <cam>_depth/000/NNNNNN.png>] --out table.json
Use it: python scripts/rv_far_preview.py --clip <clip_dir> --pose-table table.json ...
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import rv_far_preview as P  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

DEFAULT_CHAINS = "narrow:main,wide:main,pillarL:wide,pillarR:wide"
LAG_LO, LAG_HI, LAG_STEP = -0.4, 1.0, 0.05


def load_view(clip: P.Clip, gt_depth: Path | None, cam: str, row: int, scale: int):
    """(image float32 BGR, planar depth m, (fx, fy, cx, cy)) at 1/scale resolution, or None when a file is missing."""
    bgr = cv2.imread(str(clip.frame_file(cam, row)), cv2.IMREAD_COLOR)
    f = gt_depth / f"{cam}_depth" / "000" / f"{row:06d}.png" if gt_depth is not None else clip.frame_file(cam, row, "_depth")
    dcm = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    if bgr is None or dcm is None:
        return None
    h, w = bgr.shape[:2]
    img = cv2.resize(bgr, (w // scale, h // scale), interpolation=cv2.INTER_AREA).astype(np.float32)
    dep = F.recorded_depth_to_m(dcm, clip.cams[cam]["far_m"])[::scale, ::scale][: img.shape[0], : img.shape[1]]
    k = clip.cams[cam]["intrinsics"]
    return img, dep, (k["fx"] / scale, k["fy"] / scale, k["cx"] / scale, k["cy"] / scale)


def wall_vs_sim_gap(clip: P.Clip, track: PT.PoseTrack) -> dict:
    """Per camera, over consecutive rows that store a frame of it: |wall gap - sim gap| (s). The error of treating the wall clock as the pose clock."""
    out = {}
    for cam in clip.cams:
        js = [r["i"] for r in clip.rows if cam in (r.get("cams") or {}) and track.time_of_row(r["i"]) is not None]
        if len(js) < 2:
            out[cam] = {"n": 0}
            continue
        d = np.array([abs((clip.t[b] - clip.t[a]) - (track.time_of_row(b) - track.time_of_row(a))) for a, b in zip(js[:-1], js[1:])])
        out[cam] = {"n": int(len(d)), "median_s": round(float(np.median(d)), 4), "p95_s": round(float(np.percentile(d, 95)), 4)}
    return out


def build_table(clip: P.Clip, gt_depth: Path | None, chains: dict[str, str], *, scale: int = 4, log=print, boot_seed: int = PT.BOOT_SEED) -> tuple[PT.PoseCorrection, dict]:
    track = PT.PoseTrack.from_rows(clip.rows, PT.CS.CLOCK_SIM)
    ref_cam = "main"
    cams: dict[str, PT.CamLag] = {ref_cam: PT.CamLag(0.0, (0.0, 0.0), 0, True, "reference (lag 0 by definition)")}
    frames: dict[str, list] = {}
    done: dict[str, PT.CamLag] = dict(cams)

    def c2w(cam: str, row: int, lag: float) -> np.ndarray:
        c = clip.cams[cam]
        s = track.time_of_row(row) - lag
        rot, pos = track.at(s)
        return PT.cam_to_world(rot, pos, clip.ref, cam_pos_o=c["pos_m"], cam_dir_o=c["direction"], cam_up_o=c["up"])

    order = sorted(chains, key=lambda c: 0 if chains[c] == ref_cam else 1)  # a camera is fitted after its reference
    for cam in order:
        ref = chains[cam]
        if cam not in clip.cams or ref not in done:
            cams[cam] = PT.CamLag(0.0, None, 0, False, f"reference {ref} not available")
            continue
        lag_ref = done[ref].lag_s if done[ref].identified else 0.0
        if not done[ref].identified:
            cams[cam] = PT.CamLag(0.0, None, 0, False, f"reference {ref} not identified")
            done[cam] = cams[cam]
            continue
        rows_ok = [r["i"] for r in clip.rows if cam in r["cams"] and f"{cam}_depth" in r["cams"] and ref in r["cams"] and f"{ref}_depth" in r["cams"]
                   and track.time_of_row(r["i"]) is not None]
        per_frame, t0 = [], time.time()
        for j in rows_ok:
            a, b = load_view(clip, gt_depth, ref, j, scale), load_view(clip, gt_depth, cam, j, scale)
            if a is None or b is None:
                continue
            ca = c2w(ref, j, lag_ref)
            info: dict = {}
            fit = PT.fit_lag(lambda lags: PT.cross_cam_residuals(lags, a[1], a[0], a[2], b[0], b[1], b[2], ca, lambda l, j=j: c2w(cam, j, l), min_px=PT.MIN_COVER_PX),
                             LAG_LO, LAG_HI, LAG_STEP, info=info)
            per_frame.append({"row": j, "lag_s": None if fit is None else round(fit[0], 5), "resid": None if fit is None else round(fit[1], 3),
                              "why": info.get("why", "not fitted"), "newer_uncovered": bool(info.get("newer_uncovered", False))})
        frames[cam] = per_frame
        fitted = [x["lag_s"] for x in per_frame if x["lag_s"] is not None]
        cl = PT.compose_chain(PT.fit_camera_lag(fitted, seed=boot_seed), done[ref], ref)  # the fit is against the reference at ITS corrected pose = already the lag vs main; CI widened by the reference's; 0.04 s bar on the combined width
        n_cov = sum(1 for x in per_frame if x["why"].startswith("coverage gate"))  # Skeptic e9a1bd2 finding 2: only frames the coverage gate rejected; an uncovered newer side alone is the normal state at 30 m/s
        if not cl.identified and per_frame and n_cov * 2 > len(per_frame):  # camera-level flag: not identified and the coverage gate rejected most frames
            cl = dataclasses.replace(cl, lag_s=0.0, reason=f"coverage gate: the coverage gate rejected {n_cov} of {len(per_frame)} frames (newer lags are graded only up to {PT.GRADED_NEWER_TRAVEL_M} m of travel); not identified, row poses kept; was: {cl.reason}")
        n_nu = sum(1 for x in per_frame if x["newer_uncovered"])
        if cl.identified and per_frame and n_nu * 2 > len(per_frame):
            # prereg 16.1 reverse-direction check: the newer side was uncovered in most frames, so an interior alias of an uncovered newer lag is possible. Fit the same pairs with the roles swapped
            # (this camera's frame is the reference, the reference camera's lag is searched); the camera's lag relative to its reference is minus that fit.
            rev = []
            for j in rows_ok:
                a, b = load_view(clip, gt_depth, ref, j, scale), load_view(clip, gt_depth, cam, j, scale)
                if a is None or b is None:
                    continue
                cb = c2w(cam, j, lag_ref)  # the camera at its reference's corrected lag: the reverse fit is then relative to the reference camera, like the forward fit
                rf = PT.fit_lag(lambda ms: PT.cross_cam_residuals(ms, b[1], b[0], b[2], a[0], a[1], a[2], cb, lambda m, j=j: c2w(ref, j, lag_ref + m), min_px=PT.MIN_COVER_PX),
                                LAG_LO, LAG_HI, LAG_STEP)
                if rf is not None:
                    rev.append(-rf[0])
            rc = PT.fit_camera_lag(rev, seed=boot_seed)
            fwd_rel = cl.lag_s - lag_ref  # the forward fit is the lag vs main; relative to the reference camera it is that minus the reference's lag
            if not rc.identified:
                # prereg 16b (POST-HOC fail-safe veto, GVD ruling 2026-12-16 6:30 AM CST): the reverse fit is not identified, so the forward lag cannot be confirmed in the low-cover regime: fall back to row poses, flag set.
                # The veto only removes an applied lag; it never adds, changes or re-picks one.
                cl = dataclasses.replace(cl, lag_s=0.0, identified=False, reason=f"coverage gate: reverse-direction check: not confirmed (reverse fit not identified: {rc.reason}); forward {fwd_rel:+.4f} s vs {ref}; row poses kept")
            elif abs(fwd_rel - rc.lag_s) > PT.MAX_CI_WIDTH_S:
                cl = dataclasses.replace(cl, lag_s=0.0, identified=False, reason=f"coverage gate: reverse-direction check: forward {fwd_rel:+.4f} s vs {ref} disagrees with the reverse fit {rc.lag_s:+.4f} s by more than {PT.MAX_CI_WIDTH_S} s; row poses kept")
        cams[cam] = cl
        done[cam] = cl
        log(f"{cam} vs {ref}: rows {len(rows_ok)} fitted {len(fitted)} -> {cl.lag_s:+.4f} s ci {cl.ci_s} identified={cl.identified} ({cl.reason}) {time.time() - t0:.0f}s")
    for cam in clip.cams:
        cams.setdefault(cam, PT.CamLag(0.0, None, 0, False, "no overlapping reference camera / no frames on disk: n/a"))
    meta = {"clip": str(clip.dir), "pose_clock": PT.pose_clock_report(clip.rows), "wall_vs_sim_gap": wall_vs_sim_gap(clip, track),
            "chains": chains, "scale": scale, "grid_s": [LAG_LO, LAG_HI, LAG_STEP], "gauge": "main = 0 (a shift of all cameras together is not observable)"}
    return PT.PoseCorrection(cams, ref_cam, PT.CS.CLOCK_SIM, meta), frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--gt-depth", default=None, help="root with <cam>_depth/000/<row:06d>.png (GT depth kept outside the clip dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chains", default=DEFAULT_CHAINS, help="cam:reference,... (default %(default)s)")
    ap.add_argument("--scale", type=int, default=4, help="working resolution = full / scale")
    a = ap.parse_args(argv)
    clip = P.Clip(Path(a.clip))
    chains = dict(x.split(":", 1) for x in a.chains.split(",") if x)
    corr, frames = build_table(clip, None if a.gt_depth is None else Path(a.gt_depth), chains, scale=a.scale)
    corr.save(a.out)
    Path(str(a.out) + ".frames.json").write_text(json.dumps(frames))
    print(f"wrote {a.out}")
    if not any(c.identified for k, c in corr.cams.items() if k != corr.ref_cam):
        print("no camera other than the reference could be identified: the table changes nothing", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
