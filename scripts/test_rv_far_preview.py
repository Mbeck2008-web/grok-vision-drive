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
        assert P.POINT_BUDGET >= 2_000_000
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
        assert args.mask == "all" and args.ribbon == "green" and args.fps == 10.0
        assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--ribbon", "ice"]).ribbon == "ice"
        assert P.STYLE == "photo"

        # D6 render a tick
        img, m = P.render_tick(clip, i, chase, None, "all", road, "green", 10.0)
        assert img.shape == (540, 960, 3) and img.dtype == np.uint8
        assert m["cams"] == used and m["points"] == 8 * PER_CAM_ALL and m["points_over_150m"] == 8 * PER_CAM_FAR
        assert m["ribbon_core_px"] > 100 and m["ribbon_style"] == "green" and m["style"] == "photo"
        assert 0.0 <= m["ribbon_unobserved_frac"] <= 1.0 and m["rgb_finite"]
        assert m["ribbon_len_m"] > 0
        out = tmp / "out"
        P.main(["--clip", str(clip_dir), "--out", str(out), "--start", "2", "--frames", "2", "--stills", "0,1",
                "--fps", "10", "--width", "320", "--height", "180", "--ribbon-check"])
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["style"] == "photo" and metrics["ribbon_style"] == "green" and len(metrics["frames"]) == 2
        assert (out / "frames" / "0000.png").is_file() and (out / "still_tick00002.png").is_file()
        assert list(out.glob("ribbon_check_tick*.jpg")), "ribbon check overlays written for stills"
        if shutil.which("ffmpeg"):
            assert (out / "rv_far.mp4").stat().st_size > 1000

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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_far_preview: OK")


def _frame(clip, cid, j, F):
    rgb = cv2.cvtColor(cv2.imread(str(clip.frame_file(cid, j))), cv2.COLOR_BGR2RGB)
    dcm = cv2.imread(str(clip.frame_file(cid, j, "_depth")), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(clip.frame_file(cid, j, "_sem")), cv2.IMREAD_UNCHANGED)
    depth = F.recorded_depth_to_m(dcm, clip.cams[cid]["far_m"])
    return F.SourceFrame(cam=clip.source_pose(cid), rgb=rgb, depth_m=depth, keep_mask=sem != SKY, stride=1, labels=sem)


if __name__ == "__main__":
    main()


def test_driver() -> None:
    main()
