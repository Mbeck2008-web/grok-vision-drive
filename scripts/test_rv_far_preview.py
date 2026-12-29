#!/usr/bin/env python3
"""Offline checks for the far-chase preview driver (scripts/rv_far_preview.py) on a synthetic 8-cam clip.

Skeptic 723a440 Major 2: the driver (camera set, stale-camera motion compensation, masks, stride,
far preset, outputs) had no test, so "all 8 cams" and "no distance limit" were pinned on the library only.

D1 All 8 rig cameras are gathered into every tick (lags reported), stride 1 keeps every valid pixel.
D2 No distance limit in the driver: every 155 m pixel of every camera is kept (> 150 m count exact).
D3 Sky-labelled pixels are dropped even when they carry a finite depth; ``road`` keeps road classes only.
D4 Stale cameras are motion-compensated into the current ego frame by the recorded pose.
D5 The chase is the far preset; the default style is photo with the green planner-style ribbon.
D6 render_tick draws the splats and the ribbon; CLI main() writes frames, stills, metrics, MP4.
D7 Ribbon-vs-sem check: fraction on road classes, overlay drawn in the ribbon colour.
D8 Density/resolution (Michael 10:15 PM): stride 1 on every camera at native resolution, a budget above
   the native pixel count, output frame size honoured (not raised), stride/budget flags honoured.
D9 Research pass A: <= 9 px hole fill only; real-pixel re-texture with a per-camera visibility test.
D11 Frame cadence (Michael 11:18 PM): target fps (default 2) renders every Nth recorded frame, the memory still
   ingests EVERY recorded frame, and the output never falls below the 1 fps floor (>= 1 frame per recorded second).
D10 Sky / memory / shadow layers (Michael 10:12-10:13 PM): fresh observations always win, memory is
   world-anchored and never holds a vehicle, per-layer pixel tags land in metrics.json and summary.json.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

H, W = 12, 16
ROWS = 12
CAMS = {  # id: (pos, yaw, pitch, fov_v, every-n-rows)
    "narrow": ((0.03, 1.2, 1.28), 0.0, -4.0, 21.4, 1),
    "main": ((0.0, 1.2, 1.26), 0.0, -6.0, 34.0, 1),
    "wide": ((-0.03, 1.2, 1.24), 0.0, -8.0, 88.7, 1),
    "pillarL": ((-0.88, 0.4, 1.18), -78.0, -6.0, 65.3, 2),
    "pillarR": ((0.88, 0.4, 1.18), 78.0, -6.0, 65.3, 2),
    "repeatL": ((-1.1, 0.0, 0.9), -150.0, -8.0, 55.4, 4),
    "repeatR": ((1.1, 0.0, 0.9), 150.0, -8.0, 55.4, 4),
    "rear": ((0.0, -2.25, 0.78), 180.0, -10.0, 80.0, 4),
}
SKY, NATURE, ASPHALT = 21, 12, 2
FAR_M = 300.0
PER_CAM_ALL = 2 * W + 4 * W  # nature rows (155 m) + asphalt rows (40 m)
PER_CAM_ROAD = 4 * W
PER_CAM_FAR = 2 * W


def build_clip(root: Path) -> Path:
    from python.viz.reality_view_c import camera_from_angles

    clip = root / "clip_synth"
    cams_json = []
    for cid, (pos, yaw, pitch, fov, _) in CAMS.items():
        p = camera_from_angles(cid, pos, yaw, pitch, fov, W, H)
        cams_json.append({
            "id": cid, "pos_m": list(pos), "yaw_deg": yaw, "pitch_deg": pitch, "fov_v": fov, "far_m": FAR_M,
            "resolution": [W, H], "direction": list(p.fwd), "up": list(p.up),
            "intrinsics": {"model": "pinhole", "fx": p.fx, "fy": p.fy, "cx": p.cx, "cy": p.cy},
        })
    clip.mkdir(parents=True)
    (clip / "cameras.json").write_text(json.dumps({"cameras": cams_json}))
    (clip / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (clip / "sem_classes.json").write_text(json.dumps({"classes": {"0": "unknown", "2": "ASPHALT", "12": "NATURE", "21": "SKY"}}))
    depth = np.zeros((H, W), np.uint16)
    sem = np.zeros((H, W), np.uint8)
    depth[0:2, :] = int(FAR_M * 100)  # sensor no-return (sky)
    sem[0:2, :] = SKY
    depth[2, 0:2] = 3300  # sky class WITH a finite depth: must still be dropped
    sem[2, 0:2] = SKY
    depth[3:5, :] = 15500  # 155 m
    sem[3:5, :] = NATURE
    depth[5:9, :] = 4000  # 40 m
    sem[5:9, :] = ASPHALT
    rng = np.random.default_rng(0)
    rgb = rng.integers(40, 220, (H, W, 3), dtype=np.uint8)
    rows = []
    for i in range(ROWS):
        cams = {}
        for cid, (_, _, _, _, every) in CAMS.items():
            if i % every:
                continue
            for kind, arr in (("", rgb), ("_depth", depth), ("_sem", sem)):
                rel = f"raw/{cid}{kind}/000/{i:06d}.png"
                f = clip / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(f), arr)
                cams[cid + kind] = {"file": rel}
        rows.append({"i": i, "t": 100.0 + 0.5 * i, "ego": {"pos": [0.0, float(i), 0.0], "dir": [0.0, 1.0, 0.0],
                                                           "up": [0.0, 0.0, 1.0], "speed_mps": 1.0}, "cams": cams})
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return clip


DENSE_EXPECT: list[int] = [0, 0]


def build_dense_clip(root: Path) -> Path:
    """One tick, 8 cameras at the real recorded sizes with every pixel valid (> 2M points)."""
    from python.viz.reality_view_c import camera_from_angles

    sizes = {"wide": (640, 360), "rear": (640, 360)}
    clip = root / "clip_dense"
    cams_json, total, inside = [], 0, 0
    clip.mkdir(parents=True)
    for cid, (pos, yaw, pitch, fov, _) in CAMS.items():
        w, h = sizes.get(cid, (640, 480))
        p = camera_from_angles(cid, pos, yaw, pitch, fov, w, h)
        cams_json.append({
            "id": cid, "pos_m": list(pos), "yaw_deg": yaw, "pitch_deg": pitch, "fov_v": fov, "far_m": FAR_M,
            "resolution": [w, h], "direction": list(p.fwd), "up": list(p.up),
            "intrinsics": {"model": "pinhole", "fx": p.fx, "fy": p.fy, "cx": p.cx, "cy": p.cy},
        })
        from python.viz import rv_far_view as F
        view = F.SourceFrame(cam=p, rgb=np.zeros((h, w, 3), np.uint8), depth_m=np.full((h, w), 60.0))
        pts, _, _ = F.unproject_unbounded(view)
        total += pts.shape[0]
        inside += int((~F.outside_ego_body(pts)).sum())
    DENSE_EXPECT[0], DENSE_EXPECT[1] = total, inside
    (clip / "cameras.json").write_text(json.dumps({"cameras": cams_json}))
    (clip / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (clip / "sem_classes.json").write_text(json.dumps({"classes": {"0": "unknown", "2": "ASPHALT", "21": "SKY"}}))
    cams = {}
    for cid, c in zip(CAMS, cams_json):
        w, h = c["resolution"]
        for kind, arr in (("", np.full((h, w, 3), 120, np.uint8)), ("_depth", np.full((h, w), 6000, np.uint16)),
                          ("_sem", np.full((h, w), 2, np.uint8))):
            rel = f"raw/{cid}{kind}/000/000000.png"
            f = clip / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(f), arr)
            cams[cid + kind] = {"file": rel}
    row = {"i": 0, "t": 100.0, "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "speed_mps": 1.0},
           "cams": cams}
    (clip / "state.jsonl").write_text(json.dumps(row) + "\n")
    return clip


def main() -> None:
    if cv2 is None:
        skip_check("driver", "cv2 not installed")
        print("test_rv_far_preview: SKIPPED (no cv2)")
        return
    import rv_far_preview as P
    from python.viz import rv_far_view as F

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_"))
    try:
        clip_dir = build_clip(tmp)
        clip = P.Clip(clip_dir)
        road = P.road_classes(clip.sem)
        i = 3  # ticks 3..11 give a 8 m recorded path ahead; side cams are 1-3 ticks stale

        # D1 / D2 / D3
        assert tuple(P.RIG) == tuple(F.RV_FAR_RIG) and len(P.RIG) == 8
        assert P.STRIDE == 1, "stride > 1 would drop pixels while the budget is unused"
        cloud, used = P.gather(clip, i, "all", road)
        assert used == {"narrow": 0, "main": 0, "wide": 0, "pillarL": 1, "pillarR": 1, "repeatL": 3, "repeatR": 3, "rear": 3}, used
        assert cloud.used_cams == F.RV_FAR_RIG
        assert cloud.pts.shape[0] == 8 * PER_CAM_ALL, cloud.pts.shape  # every valid pixel, none of the sky
        assert P.POINT_BUDGET is None, "no point budget by default (Skeptic Major: the 2M budget thinned real pixels)"
        assert sorted(set(cloud.cam_index.tolist())) == list(range(8))
        for k in range(8):
            assert int((cloud.cam_index == k).sum()) == PER_CAM_ALL, k
        dist = np.linalg.norm(cloud.pts[:, :2], axis=1)
        assert int((dist > 150.0).sum()) == 8 * PER_CAM_FAR, int((dist > 150.0).sum())
        assert dist.max() > 150.0
        cloud_r, _ = P.gather(clip, i, "road", road)
        assert cloud_r.pts.shape[0] == 8 * PER_CAM_ROAD and not np.isin(cloud_r.labels, [SKY, NATURE]).any()
        assert np.isin(cloud_r.labels, [ASPHALT]).all()
        assert not np.any(cloud.labels == SKY)

        # D4 stale cameras are motion compensated by the recorded pose (ego moves +1 m/tick along +y)
        for cid, lag in used.items():
            k = F.RV_FAR_RIG.index(cid)
            j = i - lag
            frame = _frame(clip, cid, j, F)
            raw, _, _ = F.unproject_unbounded(frame)
            raw = raw[F.outside_ego_body(raw)]
            got = cloud.pts[cloud.cam_index == k]
            assert got.shape == raw.shape, (cid, got.shape, raw.shape)
            assert np.allclose(got, raw + np.array([0.0, -float(lag), 0.0]), atol=1e-6), (cid, lag)

        # D5 preset + defaults
        chase = P.make_chase(960, 540)
        assert chase.pos == (0.0, -14.0, 7.0) and math.isclose(math.degrees(math.asin(chase.fwd[2])), -11.0, abs_tol=1e-9)
        assert chase.far_m >= 1e5 and chase.width == 960 and chase.height == 540
        args = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
        assert args.mask == "all" and args.ribbon == "green" and args.fps is None  # MP4 plays at the target fps unless --fps is given
        assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--ribbon", "ice"]).ribbon == "ice"
        assert P.STYLE == "photo"

        # D6 render a tick
        img, m = P.render_tick(clip, i, chase, None, "all", road, "green", 10.0)
        assert img.shape == (540, 960, 3) and img.dtype == np.uint8
        assert m["cams"] == used and m["points"] == 8 * PER_CAM_ALL and m["points_over_150m"] == 8 * PER_CAM_FAR
        assert m["ribbon_core_px"] > 100 and m["ribbon_style"] == "green" and m["style"] == "photo"
        assert 0.0 <= m["ribbon_unobserved_frac"] <= 1.0 and m["rgb_finite"]
        assert m["ribbon_len_m"] > 0
        # distances are labelled by kind: planar camera depth vs ray (3D) vs ground-plane xy
        assert math.isclose(m["max_planar_depth_m"], 155.0, abs_tol=0.05), m["max_planar_depth_m"]
        assert m["max_ray_dist_m"] > m["max_planar_depth_m"] and m["max_ray_dist_m"] < 2.5 * m["max_planar_depth_m"]
        assert m["max_point_dist_xy_m"] <= m["max_ray_dist_m"] + 1e-6 and m["max_point_dist_m"] == m["max_point_dist_xy_m"]
        assert m["max_ray_dist_m"] > m["max_point_dist_xy_m"], "ray (3D) must exceed the ground-plane xy distance for an elevated farthest point"
        out = tmp / "out"
        P.main(["--clip", str(clip_dir), "--out", str(out), "--start", "2", "--frames", "2", "--stills", "0,1",
                "--fps", "10", "--width", "320", "--height", "180", "--ribbon-check"])
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["style"] == "photo" and metrics["ribbon_style"] == "green" and len(metrics["frames"]) == 2
        assert (out / "frames" / "0000.png").is_file() and (out / "still_tick00002.png").is_file()
        assert list(out.glob("ribbon_check_tick*.jpg")), "ribbon check overlays written for stills"
        f0 = cv2.imread(str(out / "frames" / "0000.png"))
        assert f0.shape == (180, 320, 3), "the requested output size is honoured"
        assert (metrics["width"], metrics["height"], metrics["stride"], metrics["point_budget"]) == (320, 180, 1, P.POINT_BUDGET)
        summ = json.loads((out / "summary.json").read_text())
        assert summ["frames"] == 2 and summ["stride"] == 1 and summ["peak_rss_mb"] > 0 and summ["point_budget"] is None
        assert summ["farthest_planar_depth_m"] <= summ["farthest_ray_dist_m"] and "farthest_xy_dist_m" in summ
        assert "farthest_point_m" not in summ, "ambiguous distance label removed"
        assert summ["memory_filled_px_total"] == sum(f["px_memory"] for f in metrics["frames"])
        assert summ["sky_px_total"] == sum(f["px_sky"] for f in metrics["frames"])
        assert 0.0 <= summ["memory_pct_of_pixels_median"] <= 100.0 and "memory_age_max_s" in summ
        if shutil.which("ffmpeg"):
            assert (out / "rv_far.mp4").stat().st_size > 1000
        # CI has no ffmpeg: the MP4 is optional, everything else is still written (PR #323 CI failure at 53dcc10..8afc832)
        import os
        out2 = tmp / "out_noffmpeg"
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(tmp / "empty_bin")
        try:
            P.main(["--clip", str(clip_dir), "--out", str(out2), "--start", "2", "--frames", "1", "--stills", "0",
                    "--width", "160", "--height", "90"])
        finally:
            os.environ["PATH"] = old_path
        assert (out2 / "summary.json").is_file() and (out2 / "metrics.json").is_file() and not (out2 / "rv_far.mp4").exists()

        # D7 ribbon vs sem (visible samples only; samples behind a nearer surface are hidden, not scored)
        cam = clip.source_pose("main")
        track = np.stack([np.zeros(30), np.linspace(3.0, 40.0, 30), np.zeros(30)], axis=1)
        n, frac, hid = P.ribbon_road_fraction(cam, track, np.full((H, W), ASPHALT, np.uint8), road)
        assert n > 0 and frac == 1.0 and hid == 0, (n, frac, hid)
        n2, frac2, _ = P.ribbon_road_fraction(cam, track, np.full((H, W), NATURE, np.uint8), road)
        assert n2 == n and frac2 == 0.0
        behind = np.stack([np.zeros(5), np.linspace(-30.0, -10.0, 5), np.zeros(5)], axis=1)
        assert P.ribbon_road_fraction(cam, behind, np.full((H, W), ASPHALT, np.uint8), road)[0] == 0
        far_d = np.full((H, W), 1000.0, np.float32)
        assert P.ribbon_road_fraction(cam, track, np.full((H, W), ASPHALT, np.uint8), road, "green", far_d) == (n, 1.0, 0)
        wall_d = np.full((H, W), 1.0, np.float32)  # a wall 1 m ahead hides every ribbon sample
        nw, fw, hw = P.ribbon_road_fraction(cam, track, np.full((H, W), NATURE, np.uint8), road, "green", wall_d)
        assert nw == 0 and hw == n and math.isnan(fw)
        # D7b the hidden test: 5 % + 0.5 m tolerance, and a +-2 row window for grazing pixels
        geo = F.ribbon_samples(track, width_m=float(F.RIBBON_STYLES["green"]["width"]))
        zc = ((geo - np.asarray(cam.pos)) @ cam.rotation_matrix().T)[:, 2]
        u0, v0, ok0, _ = P.project_ribbon(cam, track, "green")
        D = 15.0
        _, _, _, h15 = P.project_ribbon(cam, track, "green", np.full((H, W), D, np.float32))
        want = ok0 & (zc > D * 1.05 + 0.5)
        assert np.array_equal(h15, want) and h15.any() and (~h15 & ok0).any()
        inside_tol = ok0 & (zc > D) & (zc <= D * 1.05 + 0.5)
        assert inside_tol.any() and not h15[inside_tol].any(), "samples within the depth tolerance stay visible"
        k = int(np.flatnonzero(ok0)[len(np.flatnonzero(ok0)) // 2])
        thin = np.full((H, W), 1000.0, np.float32)
        thin[v0[k], :] = 1.0  # one near row between far rows is a grazing pixel, not an occluder
        assert not P.project_ribbon(cam, track, "green", thin)[3][k]
        thick = np.full((H, W), 1000.0, np.float32)
        thick[max(v0[k] - 2, 0):v0[k] + 3, :] = 1.0  # a nearer surface over the whole window hides it
        assert P.project_ribbon(cam, track, "green", thick)[3][k]
        nan_d = np.full((H, W), np.nan, np.float32)  # no-return depth never hides a sample
        assert not P.project_ribbon(cam, track, "green", nan_d)[3].any()
        canvas = np.zeros((480, 640, 3), np.uint8)
        big = clip.source_pose("main")
        big = type(big)(**{**big.__dict__, "width": 640, "height": 480, "fx": big.fx * 40, "fy": big.fy * 40,
                           "cx": 320.0, "cy": 240.0})
        P.draw_ribbon_overlay(canvas, big, track, "green")
        hidden_canvas = np.zeros((480, 640, 3), np.uint8)
        P.draw_ribbon_overlay(hidden_canvas, big, track, "green", np.full((480, 640), 1.0, np.float32))
        assert hidden_canvas.sum() == 0, "hidden ribbon samples are not drawn"
        lit = canvas.reshape(-1, 3).astype(int)
        lit = lit[lit.sum(axis=1) > 0]
        assert lit.shape[0] > 200 and np.all(lit[:, 1] >= lit[:, 0]) and np.all(lit[:, 1] >= lit[:, 2])

        # D11 frame cadence: target fps, 1 fps floor, memory ingests every recorded frame
        assert P.DEFAULT_TARGET_FPS == 2.0 and P.MIN_OUTPUT_FPS == 1.0
        assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0"]).target_fps == 2.0
        assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--target-fps", "4"]).target_fps == 4.0
        tt = 100.0 + 0.12 * np.arange(300)
        sel = P.select_ticks(tt, 0, 300, 2.0)
        gaps = np.diff(tt[sel])
        assert sel[0] == 0 and 0.48 - 1e-6 <= gaps.min() and gaps.max() <= 0.5 + 1e-9 and 2.0 - 1e-9 <= P.output_fps(tt, sel) <= 2.2, (gaps.min(), gaps.max())
        assert abs(len(sel) - 36 / 0.48) <= 3, "about 2 frames per recorded second at the default target"
        for tgt in (0.2, 0.5, 0.99):  # a target below the floor is clamped to it: still >= 1 frame per recorded second
            sel_f = P.select_ticks(tt, 0, 300, tgt)
            assert np.diff(tt[sel_f]).max() <= 1.0 + 1e-9 and P.output_fps(tt, sel_f) >= 1.0 - 1e-9, tgt
            assert abs(P.output_fps(np.array([0.0, 0.5, 2.0]), [0, 1, 2]) - 1.0 / 1.5) < 1e-9, "output_fps is 1 / the LONGEST gap"
        assert P.select_ticks(tt, 0, 300, 1000.0) == list(range(300)), "a high target renders every recorded frame"
        jit = 100.0 + np.cumsum(np.random.default_rng(1).uniform(0.05, 0.45, 300))
        for tgt in (1.0, 2.0, 5.0, 0.3):
            assert np.diff(jit[P.select_ticks(jit, 0, 300, tgt)]).max() <= 1.0 + 1e-9, tgt
        assert {40, 41, 97} <= set(P.select_ticks(tt, 0, 300, 2.0, force=(40, 41, 97)))
        assert np.diff(tt[P.select_ticks(tt, 0, 300, 2.0, force=(40, 41, 97))]).max() <= 1.0
        for bad in (0.0, -1.0):
            try:
                P.select_ticks(tt, 0, 10, bad)
            except ValueError:
                pass
            else:
                raise AssertionError("target fps must be positive")
        seen: list[int] = []
        real_update = P.update_memory
        P.update_memory = lambda enh_, clip_, k_, cloud_: (seen.append(k_), real_update(enh_, clip_, k_, cloud_))[1]
        try:
            outc = tmp / "out_cadence"
            P.main(["--clip", str(clip_dir), "--out", str(outc), "--start", "2", "--frames", "8", "--stills", "0",
                    "--width", "160", "--height", "90", "--target-fps", "1", "--fps", "1", "--memory-warmup", "2"])
        finally:
            P.update_memory = real_update
        assert set(range(2, 10)) <= set(seen), ("the memory must ingest every recorded tick", sorted(set(seen)))
        sm = json.loads((outc / "summary.json").read_text())
        mm = json.loads((outc / "metrics.json").read_text())
        assert sm["target_fps"] == 1.0 and sm["frames"] == 4 and sm["recorded_ticks_in_window"] == 8
        assert sm["ticks_ingested_into_memory"] == 8 and sm["min_output_fps_recorded"] >= 1.0 - 1e-9
        assert sm["max_gap_recorded_s"] <= 1.0 + 1e-9 and sm["wall_s_per_frame_median"] > 0 and sm["achieved_fps_wall"] > 0
        assert "box_load_1min_median_per_frame" in sm and mm["target_fps"] == 1.0
        assert [f["i"] for f in mm["frames"]] == [2, 4, 6, 8]

        # playback factor: a single-tick (still / legacy "before") window is not "x0.0"
        tt_p = 100.0 + 0.5 * np.arange(12)
        assert P.recorded_span_s(tt_p, 3, 4) == 0.5, "one tick covers one recorded tick interval"
        assert P.recorded_span_s(tt_p, 11, 12) == 0.5, "last tick: the interval from the previous tick"
        assert P.recorded_span_s(tt_p, 2, 10) == 3.5
        tu = np.array([0.0, 0.1, 0.5, 0.6, 1.4])  # uneven tick spacing: the single tick uses the NEXT interval
        assert abs(P.recorded_span_s(tu, 2, 3) - 0.1) < 1e-9, P.recorded_span_s(tu, 2, 3)
        assert abs(P.recorded_span_s(tu, 4, 5) - 0.8) < 1e-9, "last tick: the interval from the previous tick"
        outl = tmp / "out_legacy_still"
        P.main(["--clip", str(clip_dir), "--out", str(outl), "--start", "4", "--frames", "1", "--legacy",
                "--width", "160", "--height", "90", "--fps", "10"])
        ml = json.loads((outl / "metrics.json").read_text())
        assert ml["drive_s"] == 0.5 and ml["playback_x"] == 5.0, (ml["drive_s"], ml["playback_x"])
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
            P.parse_args(["--help"])
        hlp = " ".join(buf.getvalue().split())
        assert "= real time" not in hlp and "RECORDED time" in hlp and "x0.69" in hlp, "the --fps help must not claim real time"

        # Mutant N14 (memory updated before render): the memory used to render tick i holds only ticks < i,
        # so every stored memory point is at least one recorded tick (0.5 s here) older than the rendered tick.
        ages_n14: list[float] = []
        real_rm = P.F.render_memory

        def spy_rm(pts_, rgb_, foot_, age_s_, chase_, observed_, *a_, **k_):
            if len(age_s_):
                ages_n14.append(float(np.min(age_s_)))
            return real_rm(pts_, rgb_, foot_, age_s_, chase_, observed_, *a_, **k_)

        P.F.render_memory = spy_rm
        try:
            P.main(["--clip", str(clip_dir), "--out", str(tmp / "out_n14"), "--start", "2", "--frames", "8",
                    "--width", "160", "--height", "90", "--target-fps", "1000", "--memory-warmup", "0"])
        finally:
            P.F.render_memory = real_rm
        assert len(ages_n14) >= 5, ages_n14
        assert min(ages_n14) >= 0.5 - 1e-6, ("memory rendered for tick i must contain only earlier ticks", ages_n14)

        # D8 density and resolution
        assert P.POINT_BUDGET is None, "no default budget: every valid pixel of every camera, every tick"
        a0 = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
        assert a0.stride == 1 and (a0.width, a0.height) == (960, 540) and a0.point_budget == P.POINT_BUDGET
        a1 = P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--stride", "2", "--point-budget", "123",
                           "--width", "320", "--height", "180", "--no-memory", "--no-sky", "--no-retex", "--no-shadow"])
        assert (a1.stride, a1.point_budget, a1.width, a1.height) == (2, 123, 320, 180)
        assert a1.no_memory and a1.no_sky and a1.no_retex and a1.no_shadow and a0.memory_warmup >= 1
        full1, _ = P.gather(clip, i, "all", road, stride=1)
        full2, _ = P.gather(clip, i, "all", road, stride=2)
        assert full1.pts.shape[0] == 8 * PER_CAM_ALL and full2.pts.shape[0] == 8 * 3 * (W // 2), full2.pts.shape
        # a frame above 2M points keeps H x W valid points per camera with the defaults
        dense = build_dense_clip(tmp)
        dclip = P.Clip(dense)
        dcloud, dused = P.gather(dclip, 0, "all", set())
        assert len(dused) == 8 and dcloud.pts.shape[0] > 2_000_000, dcloud.pts.shape
        assert dcloud.pts.shape[0] == DENSE_EXPECT[0] - DENSE_EXPECT[1], (dcloud.pts.shape[0], DENSE_EXPECT)
        dlod, _ = P.gather(dclip, 0, "all", set(), budget=2_000_000)  # explicit LOD flag only
        assert dlod.pts.shape[0] <= 2_000_000 < dcloud.pts.shape[0]
        thin, _ = P.gather(clip, i, "all", road, budget=100)
        assert 50 <= thin.pts.shape[0] <= 100
        d_all = np.linalg.norm(full1.pts[:, :2], axis=1)
        d_thin = np.linalg.norm(thin.pts[:, :2], axis=1)
        assert abs(float((d_thin > 150).mean()) - float((d_all > 150).mean())) < 0.1, "budget thinning is not by distance"

        # D9 pass A: small-hole fill and re-texture
        obs = np.ones((60, 80), bool)
        obs[10:15, 10:15] = False     # 5 px hole
        obs[25:55, 30:70] = False     # large unseen area
        base = np.zeros((60, 80, 3), np.uint8)
        base[obs] = (50, 60, 70)
        filled_img, hole = P.small_hole_fill(base, obs)
        assert hole[10:15, 10:15].all() and not hole[28:52, 33:67].any(), "only holes <= 9 px are closed"
        assert np.array_equal(filled_img[obs], base[obs]) and not (hole & obs).any()
        assert np.abs(filled_img[10:15, 10:15].astype(int) - np.array([50, 60, 70])).max() <= 1
        assert (filled_img[28:52, 33:67] == 0).all(), "a large unseen area is never invented"

        chase_s = P.make_chase(320, 180)
        cache: dict = {}
        cl_s, _ = P.gather(clip, i, "all", road, cache=cache)
        assert set(cache) == set(F.RV_FAR_RIG) and all(len(v) == 3 for v in cache.values())
        sc = F.render_splats(cl_s.pts, cl_s.cols, cl_s.foot, chase_s, labels=cl_s.labels)
        only_main = {"main": (cache["main"][0], np.full_like(cache["main"][1], (10, 200, 30)), cache["main"][2])}
        vs, us, col, src = P.retexture(clip, i, chase_s, sc.depth_m, sc.observed, sc.height_m, only_main)
        got = src >= 0
        assert vs.size == int(sc.observed.sum()) and got.any()
        assert (np.rint(col[got]) == np.array([10, 200, 30])).all() and (src[got] == F.RV_FAR_RIG.index("main")).all()
        wall = {"main": (cache["main"][0], only_main["main"][1], np.full_like(cache["main"][2], 1.0))}
        assert not (P.retexture(clip, i, chase_s, sc.depth_m, sc.observed, sc.height_m, wall)[3] >= 0).any(), \
            "a source pixel whose own depth says something nearer is in front is never sampled"

        # D10 layers: fresh wins, disjoint tags, memory never holds a vehicle
        enh = P.make_enhance(clip)
        assert enh.memory is not None and enh.sky and enh.shadow and enh.retex
        P.warm_memory(clip, enh, 0, 3, "all", road)
        assert len(enh.memory) > 0
        for k in (3, 4, 5):
            img_on, m_on = P.render_tick(clip, k, chase_s, None, "all", road, "green", 10.0, enh=enh)
            L = enh.last
            img_off, m_off = P.render_tick(clip, k, chase_s, None, "all", road, "green", 10.0)
            tags = ("observed", "hole", "memory", "sky", "shadow")
            for a_ in tags:
                for b_ in tags:
                    if a_ < b_:
                        assert not (L[a_] & L[b_]).any(), (k, a_, b_)
            touched = L["hole"] | L["memory"] | L["sky"] | L["shadow"]
            assert not (touched & L["observed"]).any(), "fresh observations always win"
            mid = slice(60, 118)
            same = ~(touched | L["observed"])[mid]
            assert np.array_equal(img_on[mid][same], img_off[mid][same]), "untouched pixels are identical"
            for key in ("memory", "sky", "shadow", "hole"):
                assert m_on[f"px_{key}"] == int(L[key].sum())
            assert m_on["px_total"] == 320 * 180 and m_on["px_observed"] == int(L["observed"].sum())
            assert m_on["px_unfilled"] == int((~(L["observed"] | touched)).sum())
            assert 0.0 <= m_on["memory_pct_of_pixels"] <= 100.0 and m_on["memory_pct_of_unobserved"] <= 100.0
            assert m_on["memory_age_max_s"] <= enh.memory.max_age_s + 1e-9 and "peak_rss_mb" in m_on
            assert "px_memory" not in m_off
            assert m_on["sky_source"] in ("camera", "fallback_gradient")
            assert (img_on[L["sky"]].astype(int).sum(axis=1) > 0).all()
        # a car is never stored, at either position
        enh.vehicle_ids = frozenset({5})
        enh.memory = F.WorldMemory()
        red = np.array([255, 0, 0], np.uint8)
        for k, cy in ((6, 20.0), (7, 30.0)):
            xs, ys, zs = np.meshgrid(np.arange(-1, 1.1, 0.2), np.arange(-2, 2.1, 0.2), np.arange(0.2, 1.5, 0.2))
            carp = np.stack([xs.ravel(), ys.ravel() + cy, zs.ravel()], axis=1)
            roadp = np.stack([np.random.default_rng(k).uniform(-5, 5, 400), np.random.default_rng(k + 1).uniform(5, 40, 400),
                              np.zeros(400)], axis=1)
            pts = np.concatenate([roadp, carp])
            cols = np.concatenate([np.tile(np.array([80, 90, 80], np.uint8), (400, 1)), np.tile(red, (len(carp), 1))])
            labs = np.r_[np.full(400, ASPHALT), np.full(len(carp), 5)].astype(np.int32)
            cloud = F.MergedCloud(pts, cols, np.full(len(pts), 0.2), labs, np.zeros(len(pts), np.int8), ("main",))
            P.update_memory(enh, clip, k, cloud)
            pos, rgb_m, _, _ = enh.memory.points()
            assert len(pos) > 0 and not (rgb_m == red).all(axis=1).any(), "no vehicle in memory"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    test_preview_carve_runs_on_lag0_depth_with_retex_off()
    test_preview_carve_wiring_frame_and_stale_cameras()
    test_preview_gather_applies_ego_body_mask()
    test_preview_memory_smoothing_and_seam_blend()
    test_preview_retex_on_with_memory_off()
    print("test_rv_far_preview: OK")


def _frame(clip, cid, j, F):
    rgb = cv2.cvtColor(cv2.imread(str(clip.frame_file(cid, j))), cv2.COLOR_BGR2RGB)
    dcm = cv2.imread(str(clip.frame_file(cid, j, "_depth")), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(clip.frame_file(cid, j, "_sem")), cv2.IMREAD_UNCHANGED)
    depth = F.recorded_depth_to_m(dcm, clip.cams[cid]["far_m"])
    return F.SourceFrame(cam=clip.source_pose(cid), rgb=rgb, depth_m=depth, keep_mask=sem != SKY, stride=1, labels=sem)



def test_driver() -> None:
    main()


def _origin_seeds(clip, P_i, seeds):
    return clip.to_world(np.asarray(seeds, np.float64).reshape(-1, 3), P_i)


def _seed_memory(enh, clip, i, seeds, cols=None):
    w = _origin_seeds(clip, i, seeds)
    cols = np.full((len(w), 3), 200, np.uint8) if cols is None else cols
    enh.memory.add(w, cols, np.full(len(w), 0.1), float(clip.t[i]) - 0.5)


def _carve_spy(F, clip, i, log):
    real = F.WorldMemory.carve_dynamic

    def spy(self, w2e, fresh, *a, **k):
        n = real(self, w2e, fresh, *a, **k)
        rem = sorted(tuple(np.round(p, 2)) for p in clip.to_origin(self._pos.astype(np.float64), i))
        log.append({"fresh": len(fresh), "dropped": n, "remaining": rem,
                    "frames": [np.round(w2e(np.zeros((1, 3)))[0], 6).tolist(),
                                np.round(w2e(np.array([[1.0, 2.0, 3.0]]))[0], 6).tolist()]})
        return n

    F.WorldMemory.carve_dynamic = spy
    return real


def test_preview_carve_runs_on_lag0_depth_with_retex_off() -> None:
    """Major: --no-retex (retex=False) must still carve free-space ghosts from current-tick depth."""
    if cv2 is None:
        skip_check("carve retex off", "cv2 not installed")
        return
    import rv_far_preview as P
    from python.viz import rv_far_view as F

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_carve_"))
    try:
        clip = P.Clip(build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        i = 3
        seeds = [[0.0, 0.0, 0.8], [0.0, 12.0, 0.8], [3.0, 12.0, 0.8], [5.0, 0.0, 0.8], [-5.0, 0.0, 0.8],
                 [0.0, -8.0, 0.8], [0.0, 20.0, 0.0]]
        results = {}
        for retex in (True, False):
            log: list = []
            real = _carve_spy(F, clip, i, log)
            try:
                enh = P.make_enhance(clip, retex=retex, memory=True, sky=False, shadow=False)
                _seed_memory(enh, clip, i, seeds)
                P.render_tick(clip, i, chase, None, "all", road, "green", 1.0, enh)
            finally:
                F.WorldMemory.carve_dynamic = real
            assert len(log) == 1, (retex, log)
            results[retex] = log[0]
        on, off = results[True], results[False]
        assert off["fresh"] == on["fresh"] == 3, (on, off)  # narrow, main, wide are lag-0 at tick 3
        assert off["dropped"] == on["dropped"] == 3, (on, off)
        assert off["remaining"] == on["remaining"], (on, off)
        for ghost in ((0.0, 12.0, 0.8), (3.0, 12.0, 0.8), (0.0, 0.0, 0.8)):
            assert ghost not in off["remaining"], (ghost, off)
        for keep in ((5.0, 0.0, 0.8), (-5.0, 0.0, 0.8), (0.0, -8.0, 0.8), (0.0, 20.0, 0.0)):
            assert keep in off["remaining"], (keep, off)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_preview_carve_wiring_frame_and_stale_cameras() -> None:
    """Carve is called with the origin-frame transform and only lag-0 cameras."""
    if cv2 is None:
        skip_check("carve wiring", "cv2 not installed")
        return
    import rv_far_preview as P
    from python.viz import rv_far_view as F

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_wire_"))
    try:
        clip = P.Clip(build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        i = 3
        # side / rear ghosts are only visible to stale cameras (pillar / repeat / rear lag >= 1 at tick 3)
        seeds = [[0.0, -8.0, 0.8], [0.0, -12.0, 0.8], [5.0, 0.0, 0.8], [-5.0, 0.0, 0.8], [0.0, 12.0, 0.8]]
        log: list = []
        real = _carve_spy(F, clip, i, log)
        try:
            enh = P.make_enhance(clip, retex=True, memory=True, sky=False, shadow=False)
            _seed_memory(enh, clip, i, seeds)
            P.render_tick(clip, i, chase, None, "all", road, "green", 1.0, enh)
        finally:
            F.WorldMemory.carve_dynamic = real
        assert len(log) == 1
        got = log[0]
        assert got["fresh"] == 3, got
        # origin frame: world -> origin of tick i (not identity, not to_world)
        probe = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        want = [np.round(clip.to_origin(probe[:1], i)[0], 6).tolist(), np.round(clip.to_origin(probe[1:], i)[0], 6).tolist()]
        assert got["frames"] == want, (got["frames"], want)
        assert got["remaining"] == sorted([(-5.0, 0.0, 0.8), (5.0, 0.0, 0.8), (0.0, -8.0, 0.8), (0.0, -12.0, 0.8)]), got
        assert got["dropped"] == 1, got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_preview_gather_applies_ego_body_mask() -> None:
    """gather() drops source pixels inside the ego body before merging."""
    if cv2 is None:
        skip_check("gather ego mask", "cv2 not installed")
        return
    import rv_far_preview as P
    from python.viz import rv_far_view as F

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_ego_"))
    try:
        cd = build_clip(tmp)
        clip = P.Clip(cd)
        for cid in P.RIG:
            for j in clip.avail[cid]:
                f = clip.frame_file(cid, j, "_depth")
                dcm = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                dcm[8:, :] = 100  # 1 m: bottom rows land inside the ego body
                assert cv2.imwrite(str(f), dcm)
        clip = P.Clip(cd)
        road = P.road_classes(clip.sem)
        masked, _ = P.gather(clip, 3, "all", road)
        real = P.F.ego_body_mask
        P.F.ego_body_mask = lambda cam, d: np.zeros(np.shape(d), bool)
        try:
            unmasked, _ = P.gather(clip, 3, "all", road)
        finally:
            P.F.ego_body_mask = real
        assert masked.pts.shape[0] < unmasked.pts.shape[0], (masked.pts.shape, unmasked.pts.shape)
        # every masked-away point is inside the ego body box
        assert masked.pts.shape[0] == 950 and unmasked.pts.shape[0] == 964, (masked.pts.shape, unmasked.pts.shape)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_preview_memory_smoothing_and_seam_blend() -> None:
    """Bilateral smoothing touches memory pixels only; 6 px seam blended with weight (1 - dist/6) * 0.65."""
    if cv2 is None:
        skip_check("memory smoothing", "cv2 not installed")
        return
    import rv_far_preview as P
    from python.viz import rv_far_view as F

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_smooth_"))
    saved = (F.fill_unobserved, P.hud, F.composite_ribbon)
    try:
        clip = P.Clip(build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        i = 3
        rng = np.random.default_rng(0)
        xs, ys = np.meshgrid(np.arange(-12, 12.01, 0.1), np.arange(-15, 30.01, 0.1))
        pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
        cols = rng.integers(0, 255, (len(pts), 3), dtype=np.uint8)
        rec: dict = {}

        def spy_fill(img, taken, layer):
            out, mem = saved[0](img, taken, layer)
            rec["pre"], rec["taken"], rec["mem"] = out.copy(), taken.copy(), mem.copy()
            return out, mem

        F.fill_unobserved = spy_fill
        P.hud = lambda *a, **k: None
        F.composite_ribbon = lambda *a, **k: None
        enh = P.make_enhance(clip, retex=True, memory=True, sky=False, shadow=False)
        enh.memory.add(clip.to_world(pts, i), cols, np.full(len(pts), 0.1), float(clip.t[i]) - 0.5)
        img, _ = P.render_tick(clip, i, chase, None, "all", road, "green", 1.0, enh)
        pre, taken, mem = rec["pre"], rec["taken"], enh.last["memory"]
        assert mem.sum() > 1000 and np.array_equal(mem, rec["mem"])
        sm = cv2.bilateralFilter(pre, d=9, sigmaColor=40, sigmaSpace=9)
        exp = pre.copy()
        exp[mem] = sm[mem]
        dist = cv2.distanceTransform((~taken).astype(np.uint8), cv2.DIST_L2, 3)
        seam = mem & (dist > 0) & (dist <= 6.0)
        assert (seam & (dist > 3.0)).sum() > 100 and (seam & (dist <= 3.0)).sum() > 100
        blur = cv2.GaussianBlur(exp, (9, 9), 2.5)
        bw = np.clip(1.0 - dist[seam] / 6.0, 0.0, 1.0) * 0.65
        exp[seam] = np.clip(np.rint(exp[seam] * (1.0 - bw[:, None]) + blur[seam] * bw[:, None]), 0, 255).astype(np.uint8)
        assert np.array_equal(img, exp), int((img != exp).any(axis=2).sum())
        assert np.array_equal(img[~mem], pre[~mem]), "non-memory pixels are never smoothed"
    finally:
        F.fill_unobserved, P.hud, F.composite_ribbon = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_preview_retex_on_with_memory_off() -> None:
    """Minor N03: retex on + memory off (--no-memory) still gets the depth cache, so retexture runs."""
    if cv2 is None:
        skip_check("retex on memory off", "cv2 not installed")
        return
    import rv_far_preview as P

    tmp = Path(tempfile.mkdtemp(prefix="rvfar_nomem_"))
    try:
        clip = P.Clip(build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        enh = P.make_enhance(clip, retex=True, memory=False, sky=False, shadow=False)
        assert enh.retex and enh.memory is None
        img, m = P.render_tick(clip, 3, chase, None, "all", road, "green", 1.0, enh)
        assert img.shape == (180, 320, 3) and img.dtype == np.uint8, (img.shape, img.dtype)
        assert m["px_retex"] > 0, m["px_retex"]
        assert m["px_memory"] == 0, m["px_memory"]
        # legacy enh=None still renders without layers
        img0, m0 = P.render_tick(clip, 3, chase, None, "all", road, "green", 1.0)
        assert img0.shape == (180, 320, 3) and "px_retex" not in m0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
