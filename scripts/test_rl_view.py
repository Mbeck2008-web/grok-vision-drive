"""Spec-derived tests for python.viz.rl_view (RL View visualizer).

Covers:
1. Default-OFF opt-in toggle (`RLViewConfig.enabled=False` -> exact zero-copy identity passthrough).
2. Geometry & projection (`project_ego_xy_to_image`, `ego_xy_to_bev_px`, behind-camera filtering).
3. Action pair & divergence math (`delta_a_lat`, `delta_a_lon`, `max_lateral_divergence_m`).
4. Visual rendering invariants (canvas shape, uint8 BGR, byte-identical determinism,
   rejected vs chosen pixel differentiation, DPO margin strip on/off, traffic boxes).
5. Strict validation guards (NaN/Inf, empty frame, bad shapes, invalid tag, invalid calib).
6. Safety isolation (zero imports from safety/actuation/heartbeat/torch/#389 modules).
7. Real BeamNG clips (`clip015` + `clip_000_cut_in_west_coast_usa`) verification + preview export.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.train.plan_labels import PLAN_STEPS, PLAN_T_IDXS  # noqa: E402
from python.sensors.cameras import yaw_pitch_to_dir_up  # noqa: E402
from python.viz.rl_view import (  # noqa: E402
    RLActionPair,
    RLCameraCalib,
    RLMarginInfo,
    RLTrafficBox,
    RLViewConfig,
    RLViewError,
    RLViewSample,
    _camera_basis,
    _scale_calib,
    camera_calib_from_cameras_json,
    _world_to_ego,
    ego_xy_to_bev_px,
    load_beamng_rl_view_sample,
    max_lateral_divergence_m,
    project_ego_xy_to_image,
    render_rl_view,
    render_rl_view_if_enabled,
)

CLIP015_DIR = Path("/workspace/rv-preview/v2src/clip015")
CLIP000_DIR = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
PREVIEW_DIR = Path("/workspace/shared-cache/rl-view-preview")


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except BaseException as exc:
        raise AssertionError(f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected {exc_type.__name__}, but call succeeded")


def _synthetic_frame(w: int = 640, h: int = 480) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky top half, asphalt bottom half
    img[: h // 2, :] = (180, 140, 90)
    img[h // 2 :, :] = (55, 55, 60)
    return img


def _synthetic_trajs() -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(PLAN_T_IDXS, dtype=np.float64)
    y = 1.5 + 10.0 * t  # forward m
    x_chosen = 0.02 * (t**2)  # gentle right curve
    x_rejected = x_chosen + 0.35 * t  # drifts right by 3.5 m at 10 s
    yaw_c = np.gradient(x_chosen, np.maximum(y, 1e-3))
    yaw_r = np.gradient(x_rejected, np.maximum(y, 1e-3))
    spd = np.full_like(t, 10.0)
    chosen = np.stack([x_chosen, y, yaw_c, spd], axis=1)
    rejected = np.stack([x_rejected, y, yaw_r, spd], axis=1)
    return chosen, rejected


def _synthetic_sample(with_margin: bool = True, with_traffic: bool = True) -> RLViewSample:
    chosen, rejected = _synthetic_trajs()
    calib = RLCameraCalib(
        width=640,
        height=480,
        fx=520.0,
        fy=520.0,
        cx=320.0,
        cy=240.0,
        pos_m=(0.0, 0.3, 1.45),
        pitch_deg=-3.0,
        yaw_deg=0.0,
    )
    return RLViewSample(
        chosen_traj=chosen,
        rejected_traj=rejected,
        mistake_tag="lane_drift",
        severity="bad",
        action_pair=RLActionPair(
            rejected_a_lat=1.85,
            rejected_a_lon=-0.40,
            chosen_a_lat=0.35,
            chosen_a_lon=-0.10,
        ),
        camera=calib,
        ego_speed_mps=10.0,
        frame_idx=42,
        timestamp_s=8.4,
        clip_id="synthetic_001",
        margin_info=(
            RLMarginInfo(dpo_margin=1.42, chosen_reward=0.84, rejected_reward=-0.58, step=1200)
            if with_margin
            else None
        ),
        traffic=(
            (RLTrafficBox(x_m=3.4, y_m=22.0, length_m=4.6, width_m=2.0, yaw_rad=0.0, label="lead"),)
            if with_traffic
            else ()
        ),
    )


def check_default_off_passthrough() -> None:
    cfg = RLViewConfig()
    assert cfg.enabled is False, "RLViewConfig must default to enabled=False"
    frame = _synthetic_frame()
    sample = _synthetic_sample()

    out = render_rl_view_if_enabled(frame, sample, config=cfg)
    assert out is frame, "OFF mode must return original frame by exact identity (zero copy)"

    # Also default config (None) is OFF
    out_none = render_rl_view_if_enabled(frame, sample)
    assert out_none is frame

    # When enabled=True, renders composite canvas with expected size
    cfg_on = RLViewConfig(enabled=True)
    rendered = render_rl_view_if_enabled(frame, sample, config=cfg_on)
    assert rendered is not frame
    assert rendered.shape == (cfg_on.cam_height + cfg_on.hud_height, cfg_on.cam_width + cfg_on.bev_width, 3)
    assert rendered.dtype == np.uint8
    print("default-OFF toggle: zero-copy identity passthrough + ON render OK")


def check_geometry_and_action_math() -> None:
    calib = RLCameraCalib(
        width=640,
        height=480,
        fx=520.0,
        fy=520.0,
        cx=320.0,
        cy=240.0,
        pos_m=(0.0, 0.0, 1.5),
        pitch_deg=0.0,
        yaw_deg=0.0,
    )
    # Point straight ahead on ground (x=0, y=15, z=0) -> u=cx=320, v > cy (below horizon)
    pts = np.array([[0.0, 15.0], [2.0, 15.0], [-2.0, 15.0], [0.0, -5.0]], dtype=np.float64)
    uv, valid = project_ego_xy_to_image(pts, calib)
    assert uv.shape == (4, 2)
    assert valid.tolist() == [True, True, True, False], f"unexpected valid mask: {valid}"
    assert abs(uv[0, 0] - 320.0) < 1e-6
    assert uv[0, 1] > 240.0, "ground point must project below horizon cy"
    assert uv[1, 0] > uv[0, 0], "+X right must project to larger u"
    assert uv[2, 0] < uv[0, 0], "-X left must project to smaller u"

    # BEV mapping: ego origin (0, 0) near bottom-center, +Y moves UP (smaller py), +X moves RIGHT (larger px)
    bev_w, bev_h = 352, 432
    p0 = ego_xy_to_bev_px(0.0, 0.0, bev_w=bev_w, bev_h=bev_h, max_forward_m=80.0, half_lat_m=20.0)
    p_fwd = ego_xy_to_bev_px(0.0, 40.0, bev_w=bev_w, bev_h=bev_h, max_forward_m=80.0, half_lat_m=20.0)
    p_right = ego_xy_to_bev_px(10.0, 0.0, bev_w=bev_w, bev_h=bev_h, max_forward_m=80.0, half_lat_m=20.0)
    assert p_fwd[1] < p0[1], "+Y forward must move up in BEV"
    assert p_right[0] > p0[0], "+X right must move right in BEV"
    assert abs(p0[0] - bev_w // 2) <= 1

    # Action deltas & divergence
    ap = RLActionPair(rejected_a_lat=1.8, rejected_a_lon=-0.5, chosen_a_lat=0.3, chosen_a_lon=-0.1)
    assert abs(ap.delta_a_lat - (-1.5)) < 1e-9
    assert abs(ap.delta_a_lon - 0.4) < 1e-9

    chosen, rejected = _synthetic_trajs()
    div = max_lateral_divergence_m(chosen, rejected)
    assert abs(div - 3.5) < 1e-6, f"expected 3.5 m divergence, got {div}"
    print("geometry & action math: projection, BEV mapping, deltas, divergence OK")


def check_render_determinism_and_visual_invariants() -> None:
    frame = _synthetic_frame()
    sample = _synthetic_sample(with_margin=True, with_traffic=True)
    cfg = RLViewConfig(enabled=True)

    out_a = render_rl_view(frame, sample, config=cfg)
    out_b = render_rl_view(frame, sample, config=cfg)
    assert np.array_equal(out_a, out_b), "RL View rendering must be byte-deterministic"
    sha_a = hashlib.sha256(out_a.tobytes()).hexdigest()
    sha_b = hashlib.sha256(out_b.tobytes()).hexdigest()
    assert sha_a == sha_b

    # Verify both camera panel and BEV panel actually drew chosen + rejected pixels
    cam_panel = out_a[: cfg.cam_height, : cfg.cam_width]
    bev_panel = out_a[: cfg.cam_height, cfg.cam_width :]
    hud_panel = out_a[cfg.cam_height :, :]

    # Camera panel differs from resized raw input (ribbons + legend drawn)
    raw_resized = cv2.resize(frame, (cfg.cam_width, cfg.cam_height), interpolation=cv2.INTER_AREA)
    assert int(np.count_nonzero(np.any(cam_panel != raw_resized, axis=2))) > 1500

    # BEV panel contains both warm rejected (high R) and cool/emerald chosen (high G/B) pixels
    bev_red = np.count_nonzero((bev_panel[:, :, 2] > 180) & (bev_panel[:, :, 0] < 90))
    bev_green_cyan = np.count_nonzero((bev_panel[:, :, 1] > 170) & (bev_panel[:, :, 2] < 130))
    assert bev_red > 100, f"expected red/amber rejected trajectory pixels in BEV, got {bev_red}"
    assert bev_green_cyan > 100, f"expected emerald/ice-blue chosen trajectory pixels in BEV, got {bev_green_cyan}"

    # HUD with margin differs from HUD without margin
    sample_no_margin = _synthetic_sample(with_margin=False, with_traffic=False)
    out_no_margin = render_rl_view(frame, sample_no_margin, config=cfg)
    assert not np.array_equal(hud_panel, out_no_margin[cfg.cam_height :, :]), "DPO margin strip must affect HUD"

    # Negative margin renders distinct red bar vs positive green bar
    sample_neg = RLViewSample(
        chosen_traj=sample.chosen_traj,
        rejected_traj=sample.rejected_traj,
        mistake_tag="ttc_aeb",
        severity="bad",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=12.0,
        margin_info=RLMarginInfo(dpo_margin=-0.95, chosen_reward=-0.20, rejected_reward=0.75),
    )
    out_neg = render_rl_view(frame, sample_neg, config=cfg)
    assert not np.array_equal(out_a[cfg.cam_height :, :], out_neg[cfg.cam_height :, :])
    # Verify negative DPO margin bar renders red (R>200, G<100) in right HUD block
    hud_neg_right = out_neg[cfg.cam_height + 40 : cfg.cam_height + 64, int((cfg.cam_width + cfg.bev_width) * 0.67) :]
    assert int(np.count_nonzero((hud_neg_right[:, :, 2] > 200) & (hud_neg_right[:, :, 1] < 100))) > 50

    # 2-column (N, 2) trajectories also supported alongside (N, 4)
    sample_2col = RLViewSample(
        chosen_traj=sample.chosen_traj[:, :2],
        rejected_traj=sample.rejected_traj[:, :2],
        mistake_tag="good",
        severity="good",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=8.0,
    )
    out_2col = render_rl_view(frame, sample_2col, config=cfg)
    assert out_2col.shape == out_a.shape
    print("render determinism & visual invariants: byte-identical, ribbons, BEV, DPO HUD OK")


def check_validation_guards() -> None:
    frame = _synthetic_frame()
    sample = _synthetic_sample()
    cfg = RLViewConfig(enabled=True)

    # Empty / wrong-rank frame
    _assert_raises(RLViewError, render_rl_view, np.zeros((0, 0, 3), dtype=np.uint8), sample, config=cfg)
    _assert_raises(RLViewError, render_rl_view, np.zeros((64, 64), dtype=np.uint8), sample, config=cfg)

    # NaN in trajectory
    bad_traj = sample.chosen_traj.copy()
    bad_traj[5, 0] = float("nan")
    _assert_raises(
        RLViewError,
        RLViewSample,
        chosen_traj=bad_traj,
        rejected_traj=sample.rejected_traj,
        mistake_tag="lane_drift",
        severity="bad",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=10.0,
    )

    # Too few points (<2)
    _assert_raises(
        RLViewError,
        RLViewSample,
        chosen_traj=sample.chosen_traj[:1],
        rejected_traj=sample.rejected_traj,
        mistake_tag="lane_drift",
        severity="bad",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=10.0,
    )

    # Invalid severity
    _assert_raises(
        RLViewError,
        RLViewSample,
        chosen_traj=sample.chosen_traj,
        rejected_traj=sample.rejected_traj,
        mistake_tag="lane_drift",
        severity="catastrophic",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=10.0,
    )

    # Empty mistake_tag
    _assert_raises(
        RLViewError,
        RLViewSample,
        chosen_traj=sample.chosen_traj,
        rejected_traj=sample.rejected_traj,
        mistake_tag="   ",
        severity="bad",
        action_pair=sample.action_pair,
        camera=sample.camera,
        ego_speed_mps=10.0,
    )

    # Non-finite action_pair
    _assert_raises(
        RLViewError,
        RLActionPair,
        rejected_a_lat=float("inf"),
        rejected_a_lon=0.0,
        chosen_a_lat=0.0,
        chosen_a_lon=0.0,
    )

    # Invalid camera focal length / dimensions
    _assert_raises(
        RLViewError,
        RLCameraCalib,
        width=0,
        height=480,
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
    )
    _assert_raises(
        RLViewError,
        RLCameraCalib,
        width=640,
        height=480,
        fx=-10.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
    )

    # Invalid config dims / bool enabled check
    _assert_raises(RLViewError, RLViewConfig, enabled="yes")  # type: ignore[arg-type]
    _assert_raises(RLViewError, RLViewConfig, cam_width=32)
    print("validation guards: NaN/Inf, shape, severity, tag, calib, config OK")


def check_safety_isolation() -> None:
    forbidden = (
        "python.control",
        "python.runtime",
        "python.run_vision",
        "python.collect.tech_watchdog",
        "torch",
        "python.viz.rv_clip_bundle",
        "python.viz.rv_model_tiers",
    )
    mod_path = REPO_ROOT / "python/viz/rl_view.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for bad in forbidden:
        for imp in imported:
            assert imp != bad and not imp.startswith(bad + "."), (
                f"rl_view.py must not import {bad!r}, found {imp!r}"
            )
    print("safety isolation: zero safety/actuation/heartbeat/torch/#389 imports OK")


def check_real_beamng_clips_and_previews() -> None:
    if not CLIP015_DIR.exists() or not CLIP000_DIR.exists():
        print("real BeamNG clips: SKIP (clip015 or clip_000 not present on this host)")
        return

    calib015 = camera_calib_from_cameras_json(CLIP015_DIR / "cameras.json", cam_id="main")
    assert calib015.width == 640 and calib015.height == 480 and calib015.fx > 0

    cfg = RLViewConfig(enabled=True)

    # 1. Real clip015 sample
    frame015, sample015 = load_beamng_rl_view_sample(
        CLIP015_DIR,
        frame_idx=80,
        mistake_tag="lane_drift",
        severity="bad",
        lateral_drift_m=2.2,
        long_overshoot_m=4.5,
        margin_info=RLMarginInfo(dpo_margin=1.65, chosen_reward=0.91, rejected_reward=-0.74, step=2400),
    )
    assert frame015.shape[:2] == (480, 640)
    assert sample015.chosen_traj.shape == (PLAN_STEPS, 4)
    assert sample015.rejected_traj.shape == (PLAN_STEPS, 4)
    assert abs(sample015.action_pair.delta_a_lon) > 1e-3, "long_overshoot_m must produce non-zero delta_a_lon"
    img015 = render_rl_view(frame015, sample015, config=cfg)
    assert img015.dtype == np.uint8 and img015.shape[2] == 3

    # 2. Real clip_000_cut_in_west_coast_usa sample
    frame000, sample000 = load_beamng_rl_view_sample(
        CLIP000_DIR,
        frame_idx=120,
        mistake_tag="ttc_aeb",
        severity="bad",
        lateral_drift_m=-1.3,
        long_overshoot_m=7.5,
        margin_info=RLMarginInfo(dpo_margin=2.10, chosen_reward=1.12, rejected_reward=-0.98, step=2400),
    )
    assert frame000.shape[:2] == (480, 640)
    img000 = render_rl_view(frame000, sample000, config=cfg)
    assert img000.dtype == np.uint8 and img000.shape[2] == 3

    # Tests never write to shared-cache unless explicitly requested (--export-preview or
    # RL_VIEW_EXPORT_PREVIEW=1); otherwise previews go to a TemporaryDirectory.
    export = ("--export-preview" in sys.argv[1:]) or os.environ.get("RL_VIEW_EXPORT_PREVIEW") == "1"
    with tempfile.TemporaryDirectory(prefix="rl_view_prev_") as td:
        out_dir = PREVIEW_DIR if export else Path(td)
        out_dir.mkdir(parents=True, exist_ok=True)
        p1 = out_dir / "rl_view_clip015_f0080.png"
        p2 = out_dir / "rl_view_clip000_f0120.png"
        assert cv2.imwrite(str(p1), img015)
        assert cv2.imwrite(str(p2), img000)
        assert p1.stat().st_size > 20_000 and p2.stat().st_size > 20_000
        size1, size2 = p1.stat().st_size, p2.stat().st_size
    print(
        f"real BeamNG clips: clip015 ({size1} B) & clip_000 ({size2} B) "
        f"rendered & saved to {out_dir} OK"
    )



def _count_color(img: np.ndarray, bgr: tuple[int, int, int], tol: int = 6) -> int:
    d = np.abs(img.astype(np.int16) - np.asarray(bgr, dtype=np.int16)[None, None, :])
    return int(np.count_nonzero(np.all(d <= tol, axis=2)))


def check_camera_yaw_pitch_convention() -> None:
    """Camera basis must match cameras.json `direction` / cameras.py:yaw_pitch_to_dir_up (yaw right+)."""
    cams_path = CLIP015_DIR / "cameras.json"
    specs = [
        ("main", 0.0, -6.0),
        ("pillarL", -78.0, -6.0),
        ("pillarR", 78.0, -6.0),
        ("repeatL", -150.0, -8.0),
        ("repeatR", 150.0, -8.0),
        ("rear", 180.0, -10.0),
    ]
    raw = None
    if cams_path.exists():
        raw = {c["id"]: c for c in json.loads(cams_path.read_text(encoding="utf-8"))["cameras"]}
    with tempfile.TemporaryDirectory(prefix="rl_view_cams_") as td:
        synth = Path(td) / "cameras.json"
        synth.write_text(
            json.dumps(
                {
                    "cameras": [
                        {
                            "id": cid,
                            "resolution": [640, 480],
                            "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
                            "yaw_deg": yaw,
                            "pitch_deg": pitch,
                        }
                        for cid, yaw, pitch in specs
                    ]
                }
            ),
            encoding="utf-8",
        )
        for cid, yaw, pitch in specs:
            calib = camera_calib_from_cameras_json(synth, cam_id=cid)
            assert calib.yaw_deg == yaw and calib.pitch_deg == pitch
            right, up, fwd = _camera_basis(calib)
            ref_dir, ref_up = yaw_pitch_to_dir_up(yaw, pitch)
            err = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(fwd, np.asarray(ref_dir)))))))
            assert err < 1e-4, f"{cid}: basis fwd off by {err:.3f} deg vs yaw_pitch_to_dir_up"
            assert float(np.dot(up, np.asarray(ref_up))) > 0.9999, f"{cid}: camera up mismatch"
            assert abs(float(np.linalg.norm(right)) - 1.0) < 1e-9
            if raw is not None and cid in raw and "direction" in raw[cid]:
                d_json = np.asarray(raw[cid]["direction"], dtype=np.float64)
                calib_real = camera_calib_from_cameras_json(cams_path, cam_id=cid)
                _, _, fwd_real = _camera_basis(calib_real)
                err_j = math.degrees(
                    math.acos(max(-1.0, min(1.0, float(np.dot(fwd_real, d_json / np.linalg.norm(d_json))))))
                )
                assert err_j < 0.01, f"{cid}: basis fwd off by {err_j:.3f} deg vs cameras.json direction"

    # pillarR (+78 deg, looks right): a point straight ahead of ego must land LEFT of image center
    base = RLCameraCalib(width=640, height=480, fx=520.0, fy=520.0, cx=320.0, cy=240.0,
                         pos_m=(0.0, 0.3, 1.45), pitch_deg=-3.0, yaw_deg=0.0)
    pt = np.array([[0.0, 25.0]])
    uv0, v0 = project_ego_xy_to_image(pt, base)
    uv_r, v_r = project_ego_xy_to_image(pt, replace(base, yaw_deg=30.0))
    uv_l, v_l = project_ego_xy_to_image(pt, replace(base, yaw_deg=-30.0))
    assert v0[0] and v_r[0] and v_l[0]
    assert uv_r[0, 0] < uv0[0, 0] - 50.0, f"+yaw (right) must shift ahead-point left: {uv_r[0, 0]} vs {uv0[0, 0]}"
    assert uv_l[0, 0] > uv0[0, 0] + 50.0, f"-yaw (left) must shift ahead-point right: {uv_l[0, 0]} vs {uv0[0, 0]}"

    # pitch down (more negative) moves ground points UP in the image (smaller v); pitch up moves them down
    uv_dn, v_dn = project_ego_xy_to_image(pt, replace(base, pitch_deg=-15.0))
    uv_up, v_up = project_ego_xy_to_image(pt, replace(base, pitch_deg=10.0))
    assert v_dn[0] and v_up[0]
    assert uv_dn[0, 1] < uv0[0, 1] - 20.0, f"pitch down must decrease v: {uv_dn[0, 1]} vs {uv0[0, 1]}"
    assert uv_up[0, 1] > uv0[0, 1] + 20.0, f"pitch up must increase v: {uv_up[0, 1]} vs {uv0[0, 1]}"
    print("camera yaw/pitch convention: matches cameras.json + yaw_pitch_to_dir_up, yaw/pitch shift u/v OK")


def check_render_feature_invariants() -> None:
    """Pixel-level checks for traffic boxes, severity colors, calib scaling, dtype guard, camera ribbons."""
    frame = _synthetic_frame()
    cfg = RLViewConfig(enabled=True)
    sample = _synthetic_sample(with_margin=True, with_traffic=True)

    def panels(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            img[: cfg.cam_height, : cfg.cam_width],
            img[: cfg.cam_height, cfg.cam_width :],
            img[cfg.cam_height :, :],
        )

    # M10: traffic boxes are drawn in BEV
    out_tr = render_rl_view(frame, sample, config=cfg)
    out_notr = render_rl_view(frame, replace(sample, traffic=()), config=cfg)
    _, bev_tr, _ = panels(out_tr)
    _, bev_notr, _ = panels(out_notr)
    diff_tr = int(np.count_nonzero(np.any(bev_tr != bev_notr, axis=2)))
    assert diff_tr > 50, f"traffic boxes must change BEV pixels, diff={diff_tr}"
    box_fill = _count_color(bev_tr, (120, 130, 150), tol=3) - _count_color(bev_notr, (120, 130, 150), tol=3)
    assert box_fill > 30, f"traffic box fill pixels missing, got {box_fill}"

    # Nit 12: yaw_rad rotates the footprint and label is drawn
    tb0 = sample.traffic[0]
    out_yaw = render_rl_view(frame, replace(sample, traffic=(replace(tb0, yaw_rad=0.7, label=""),)), config=cfg)
    out_lbl = render_rl_view(frame, replace(sample, traffic=(replace(tb0, yaw_rad=0.0, label="truck"),)), config=cfg)
    out_plain = render_rl_view(frame, replace(sample, traffic=(replace(tb0, yaw_rad=0.0, label=""),)), config=cfg)
    assert not np.array_equal(panels(out_yaw)[1], panels(out_plain)[1]), "traffic yaw_rad must rotate BEV box"
    assert not np.array_equal(panels(out_lbl)[1], panels(out_plain)[1]), "traffic label must be drawn in BEV"

    # M27: yaw_rad is CCW-positive. A long thin box at yaw=+pi/4 must run top-left <-> bottom-right
    # in BEV (+Y up); the CW (sign-flipped) orientation runs top-right <-> bottom-left.
    long_box = RLTrafficBox(x_m=0.0, y_m=35.0, length_m=14.0, width_m=1.2, yaw_rad=math.pi / 4.0, label="")
    base_tr = replace(sample, traffic=(), chosen_traj=sample.chosen_traj[:, :2] * 0.0 + np.array([[-18.0, 2.0]]),)
    base_tr = replace(
        base_tr,
        chosen_traj=np.array([[-18.0, 1.0], [-18.0, 3.0]]),
        rejected_traj=np.array([[-18.0, 1.0], [-18.0, 3.0]]),
    )
    bev_bg = panels(render_rl_view(frame, base_tr, config=cfg))[1]
    bev_rot = panels(render_rl_view(frame, replace(base_tr, traffic=(long_box,)), config=cfg))[1]
    box_mask = np.any(bev_rot != bev_bg, axis=2)
    bx, by = ego_xy_to_bev_px(
        0.0, 35.0, bev_w=cfg.bev_width, bev_h=cfg.cam_height,
        max_forward_m=cfg.bev_max_forward_m, half_lat_m=cfg.bev_half_lat_m,
    )
    ys, xs = np.nonzero(box_mask)
    far = (np.abs(xs - bx) + np.abs(ys - by)) >= 12  # ignore centre / ego-overlap region
    xs, ys = xs[far], ys[far]
    assert xs.size > 20, f"rotated long traffic box not visible, got {xs.size} px"
    ccw_quad = int(np.count_nonzero(((xs < bx) & (ys < by)) | ((xs > bx) & (ys > by))))  # TL + BR
    cw_quad = int(np.count_nonzero(((xs > bx) & (ys < by)) | ((xs < bx) & (ys > by))))  # TR + BL
    assert ccw_quad > 3 * max(cw_quad, 1), (
        f"yaw_rad=+pi/4 must rotate box CCW (top-left/bottom-right), ccw_px={ccw_quad}, cw_px={cw_quad}"
    )
    # negative yaw must mirror: CW orientation
    bev_neg = panels(render_rl_view(frame, replace(base_tr, traffic=(replace(long_box, yaw_rad=-math.pi / 4.0),)), config=cfg))[1]
    ys_n, xs_n = np.nonzero(np.any(bev_neg != bev_bg, axis=2))
    far_n = (np.abs(xs_n - bx) + np.abs(ys_n - by)) >= 12
    xs_n, ys_n = xs_n[far_n], ys_n[far_n]
    cw_n = int(np.count_nonzero(((xs_n > bx) & (ys_n < by)) | ((xs_n < bx) & (ys_n > by))))
    ccw_n = int(np.count_nonzero(((xs_n < bx) & (ys_n < by)) | ((xs_n > bx) & (ys_n > by))))
    assert cw_n > 3 * max(ccw_n, 1), f"yaw_rad=-pi/4 must rotate box CW, cw_px={cw_n}, ccw_px={ccw_n}"

    # M11: severity badge colors are distinct per severity
    badge_cols: dict[str, tuple[int, int, int]] = {}
    for sev in ("bad", "non_ideal", "good"):
        hud = panels(render_rl_view(frame, replace(sample, severity=sev), config=cfg))[2]
        badge_cols[sev] = tuple(int(v) for v in hud[16, 300])
    assert badge_cols["bad"][2] > badge_cols["bad"][1] + 80, f"bad badge must be red, got {badge_cols['bad']}"
    assert badge_cols["non_ideal"][2] > 180 and badge_cols["non_ideal"][1] > 100 and badge_cols["non_ideal"][0] < 90, (
        f"non_ideal badge must be amber, got {badge_cols['non_ideal']}"
    )
    assert badge_cols["good"][1] > badge_cols["good"][2] + 50, f"good badge must be green, got {badge_cols['good']}"
    assert len(set(badge_cols.values())) == 3, f"severity badge colors must differ: {badge_cols}"

    # M13: intrinsics scale with panel resolution
    cal = sample.camera
    sc = _scale_calib(cal, cfg.cam_width, cfg.cam_height)
    sx, sy = cfg.cam_width / cal.width, cfg.cam_height / cal.height
    assert abs(sx - 1.0) > 0.05 and abs(sy - 1.0) > 0.05
    for name, got, exp in (
        ("fx", sc.fx, cal.fx * sx),
        ("fy", sc.fy, cal.fy * sy),
        ("cx", sc.cx, cal.cx * sx),
        ("cy", sc.cy, cal.cy * sy),
    ):
        assert abs(got - exp) < 1e-9, f"_scale_calib {name}: got {got}, expected {exp}"
    # End-to-end: calib declared at half resolution must give the same panel projection as full resolution
    half = replace(cal, width=cal.width // 2, height=cal.height // 2, fx=cal.fx / 2, fy=cal.fy / 2,
                   cx=cal.cx / 2, cy=cal.cy / 2)
    out_full = render_rl_view(frame, sample, config=cfg)
    out_half = render_rl_view(frame, replace(sample, camera=half), config=cfg)
    assert np.array_equal(panels(out_full)[0], panels(out_half)[0]), "camera panel must be invariant to calib resolution units"

    # M16: non-uint8 frames rejected
    _assert_raises(RLViewError, render_rl_view, frame.astype(np.float32), sample, config=cfg)
    _assert_raises(RLViewError, render_rl_view, frame.astype(np.uint16) * 200, sample, config=cfg)

    # M18: camera panel shows BOTH rejected (amber-red) and chosen (emerald) ribbons where they diverge
    cam_panel = panels(out_tr)[0]
    cam_body = cam_panel[70:, :]  # exclude legend/title pills
    rej_px = _count_color(cam_body, (55, 140, 255), tol=25)
    cho_px = _count_color(cam_body, (165, 245, 120), tol=25)
    assert rej_px > 40, f"camera panel missing rejected ribbon pixels, got {rej_px}"
    assert cho_px > 40, f"camera panel missing chosen ribbon pixels, got {cho_px}"
    # Spatial check: rejected ribbon must appear on the rejected side, away from chosen path
    scaled = _scale_calib(cal, cfg.cam_width, cfg.cam_height)
    k = PLAN_STEPS - 1
    uv_r, ok_r = project_ego_xy_to_image(sample.rejected_traj[k : k + 1, :2], scaled, min_depth_m=1.2)
    uv_c, ok_c = project_ego_xy_to_image(sample.chosen_traj[k : k + 1, :2], scaled, min_depth_m=1.2)
    assert ok_r[0] and ok_c[0]
    assert uv_r[0, 0] - uv_c[0, 0] > 15.0, "synthetic rejected end must project right of chosen end"

    def patch(uv: np.ndarray) -> np.ndarray:
        u, v = int(round(uv[0])), int(round(uv[1]))
        return cam_panel[max(0, v - 6) : v + 7, max(0, u - 6) : u + 7]

    rej_near = _count_color(patch(uv_r[0]), (55, 140, 255), tol=40)
    assert rej_near > 3, f"rejected ribbon not drawn at rejected end in camera panel, got {rej_near}"
    print("render feature invariants: traffic boxes/yaw/label, severity colors, calib scaling, dtype, cam ribbons OK")


def _write_synth_clip(
    root: Path,
    *,
    ego_dir: tuple[float, float, float] = (0.0, 1.0, 0.0),
    left_turn: bool = False,
    n: int = 260,
    traffic: bool = True,
) -> None:
    (root / "raw" / "main" / "000").mkdir(parents=True, exist_ok=True)
    (root / "cameras.json").write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "id": "main",
                        "resolution": [640, 480],
                        "intrinsics": {"fx": 510.0, "fy": 511.0, "cx": 320.0, "cy": 240.0},
                        "pos_m": [0.0, 1.2, 1.26],
                        "pitch_deg": -6.0,
                        "yaw_deg": 0.0,
                    },
                    {
                        "id": "pillarR",
                        "resolution": [640, 480],
                        "intrinsics": {"fx": 300.0, "fy": 300.0, "cx": 320.0, "cy": 240.0},
                        "pos_m": [0.88, 0.4, 1.18],
                        "pitch_deg": -6.0,
                        "yaw_deg": 78.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    dt = 0.05
    speed = 12.0
    lines = []
    heading = math.atan2(ego_dir[1], ego_dir[0])  # world heading of +Y_ego (CCW from +X world)
    x, y = 100.0, -50.0
    for i in range(n):
        img = np.full((480, 640, 3), 70 + (i % 5), dtype=np.uint8)
        assert cv2.imwrite(str(root / "raw" / "main" / "000" / f"{i:06d}.jpg"), img)
        d = (math.cos(heading), math.sin(heading)) if any(ego_dir) else tuple(ego_dir)
        row = {
            "i": i,
            "t": 1000.0 + i * dt,
            "ego": {"pos": [x, y, 0.0], "dir": [d[0], d[1], 0.0], "speed_mps": speed},
        }
        if traffic:
            # traffic 20 m ahead of ego along ego forward, 3 m to ego right
            fwd_w = (d[0], d[1])
            right_w = (d[1], -d[0])
            row["traffic"] = [
                {"pos": [x + 20.0 * fwd_w[0] + 3.0 * right_w[0], y + 20.0 * fwd_w[1] + 3.0 * right_w[1], 0.0]},
                {"pos": [x + 200.0 * fwd_w[0], y + 200.0 * fwd_w[1], 0.0]},
            ]
        lines.append(json.dumps(row))
        x += speed * dt * d[0]
        y += speed * dt * d[1]
        if left_turn:
            heading += 0.004  # CCW yaw in world -> left turn
    (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rewrite_ego(root: Path, *, dir_: list[float] | None = None, pos: list[float] | None = None, row: int = 0) -> None:
    lines = [json.loads(ln) for ln in (root / "state.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if dir_ is not None:
        lines[row]["ego"]["dir"] = dir_
    if pos is not None:
        lines[row]["ego"]["pos"] = pos
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")


def _rewrite_traffic_pos(root: Path, pos: list[float], *, row: int) -> None:
    lines = [json.loads(ln) for ln in (root / "state.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines[row]["traffic"][0]["pos"] = pos
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")


def check_beamng_loader_synthetic() -> None:
    """Temp-dir unit tests for cameras.json calib + load_beamng_rl_view_sample (runs in CI without real clips)."""
    with tempfile.TemporaryDirectory(prefix="rl_view_clip_") as td:
        root = Path(td) / "synth_clip"
        _write_synth_clip(root, left_turn=True)

        cal = camera_calib_from_cameras_json(root / "cameras.json", cam_id="main")
        assert (cal.width, cal.height) == (640, 480)
        assert abs(cal.fx - 510.0) < 1e-9 and abs(cal.fy - 511.0) < 1e-9
        assert cal.pos_m == (0.0, 1.2, 1.26) and cal.pitch_deg == -6.0 and cal.yaw_deg == 0.0
        cal_r = camera_calib_from_cameras_json(root / "cameras.json", cam_id="pillarR")
        assert cal_r.yaw_deg == 78.0
        _assert_raises(RLViewError, camera_calib_from_cameras_json, root / "cameras.json", cam_id="nope")

        frame, s = load_beamng_rl_view_sample(
            root,
            frame_idx=10,
            mistake_tag="lane_drift",
            severity="bad",
            lateral_drift_m=2.0,
            long_overshoot_m=5.0,
            margin_info=RLMarginInfo(dpo_margin=1.0, chosen_reward=0.5, rejected_reward=-0.5, step=7),
        )
        assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
        assert s.chosen_traj.shape == (PLAN_STEPS, 4) and s.rejected_traj.shape == (PLAN_STEPS, 4)
        assert s.frame_idx == 10 and s.clip_id == "synth_clip"
        assert abs(s.timestamp_s - 0.5) < 1e-6
        assert abs(s.ego_speed_mps - 12.0) < 1e-9
        assert s.camera == cal
        assert s.margin_info is not None and s.margin_info.step == 7
        # straight-ish start at ego origin, forward motion
        assert abs(s.chosen_traj[0, 0]) < 1e-6 and abs(s.chosen_traj[0, 1]) < 1e-6
        assert s.chosen_traj[-1, 1] > 50.0
        # left turn -> chosen x goes negative (left) and CCW-positive yaw becomes positive
        assert s.chosen_traj[-1, 0] < -1.0, f"left turn must give negative x, got {s.chosen_traj[-1, 0]}"
        assert s.chosen_traj[-1, 2] > 0.05, f"left turn must give positive CCW yaw, got {s.chosen_traj[-1, 2]}"
        # rejected drifts right by lateral_drift_m at horizon
        assert abs((s.rejected_traj[-1, 0] - s.chosen_traj[-1, 0]) - 2.0) < 1e-6
        assert abs((s.rejected_traj[-1, 1] - s.chosen_traj[-1, 1]) - 5.0) < 1e-6
        # longitudinal overshoot -> rejected faster -> delta_a_lon = chosen - rejected < 0
        assert s.action_pair.delta_a_lon < -1e-2, f"expected negative delta_a_lon, got {s.action_pair.delta_a_lon}"
        _, s_under = load_beamng_rl_view_sample(root, frame_idx=10, long_overshoot_m=-5.0)
        assert s_under.action_pair.delta_a_lon > 1e-2, f"undershoot must give positive delta_a_lon"
        _, s_zero = load_beamng_rl_view_sample(root, frame_idx=10, long_overshoot_m=0.0)
        assert abs(s_zero.action_pair.delta_a_lon) < 1e-9
        # right drift -> rejected a_lat larger -> delta_a_lat negative
        assert s.action_pair.delta_a_lat < 0.0
        # traffic: 20 m ahead, 3 m right kept; 200 m ahead dropped
        assert len(s.traffic) == 1, f"expected 1 nearby traffic box, got {len(s.traffic)}"
        assert abs(s.traffic[0].x_m - 3.0) < 1e-6 and abs(s.traffic[0].y_m - 20.0) < 1e-6

        # cam_id selection
        (root / "raw" / "pillarR" / "000").mkdir(parents=True)
        assert cv2.imwrite(str(root / "raw" / "pillarR" / "000" / "000010.jpg"), np.full((480, 640, 3), 90, np.uint8))
        _, s_pr = load_beamng_rl_view_sample(root, frame_idx=10, cam_id="pillarR")
        assert s_pr.camera.yaw_deg == 78.0

        # missing RGB frame -> RLViewError
        (root / "raw" / "main" / "000" / "000040.jpg").unlink()
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root, frame_idx=40)

        # straight road -> ~zero yaw
        root_r = Path(td) / "synth_right"
        _write_synth_clip(root_r, left_turn=False)
        _, s_st = load_beamng_rl_view_sample(root_r, frame_idx=10)
        assert abs(s_st.chosen_traj[-1, 2]) < 1e-6

        # degenerate ego dir -> RLViewError (with traffic present and without)
        root_bad = Path(td) / "synth_bad_dir"
        _write_synth_clip(root_bad, ego_dir=(0.0, 0.0, 0.0), traffic=True)
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_bad, frame_idx=0)
        root_bad2 = Path(td) / "synth_bad_dir_notraffic"
        _write_synth_clip(root_bad2, ego_dir=(0.0, 0.0, 0.0), traffic=False)
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_bad2, frame_idx=0)

        # non-finite ego dir / pos -> RLViewError (NaN < 1e-6 is False, so explicit isfinite guards)
        nan, inf = float("nan"), float("inf")
        for bad_dir in ([nan, 1.0, 0.0], [0.0, nan, 0.0], [inf, 1.0, 0.0], [0.0, -inf, 0.0]):
            root_nan = Path(td) / "synth_nan_dir"
            _write_synth_clip(root_nan, n=1, traffic=False)
            _rewrite_ego(root_nan, dir_=bad_dir)
            _assert_raises(RLViewError, load_beamng_rl_view_sample, root_nan, frame_idx=0)
            root_nan_t = Path(td) / "synth_nan_dir_traffic"
            _write_synth_clip(root_nan_t, traffic=True)
            _rewrite_ego(root_nan_t, dir_=bad_dir, row=10)
            _assert_raises(RLViewError, load_beamng_rl_view_sample, root_nan_t, frame_idx=10)
        for bad_pos in ([nan, 0.0, 0.0], [0.0, inf, 0.0]):
            root_nan_p = Path(td) / "synth_nan_pos"
            _write_synth_clip(root_nan_p, n=1, traffic=False)
            _rewrite_ego(root_nan_p, pos=bad_pos)
            _assert_raises(RLViewError, load_beamng_rl_view_sample, root_nan_p, frame_idx=0)
        # non-finite future ego pos / traffic pos -> RLViewError
        root_fut = Path(td) / "synth_nan_future"
        _write_synth_clip(root_fut, traffic=False)
        _rewrite_ego(root_fut, pos=[nan, 0.0, 0.0], row=30)
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_fut, frame_idx=10)
        root_tr = Path(td) / "synth_nan_traffic"
        _write_synth_clip(root_tr, traffic=True)
        _rewrite_traffic_pos(root_tr, [inf, 0.0, 0.0], row=10)
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_tr, frame_idx=10)
        # finite ego.dir whose math.hypot overflows to inf -> None / RLViewError (norm isfinite guard)
        big = sys.float_info.max
        assert not math.isfinite(math.hypot(big, big))
        assert _world_to_ego((1.0, 2.0), (0.0, 0.0, 0.0), (big, big, 0.0)) is None
        assert _world_to_ego((1.0, 2.0), {"x": 0.0, "y": 0.0}, {"x": -big, "y": big}) is None
        root_big = Path(td) / "synth_hypot_overflow"
        _write_synth_clip(root_big, n=1, traffic=False)
        _rewrite_ego(root_big, dir_=[big, big, 0.0])
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_big, frame_idx=0)
        root_big_l = Path(td) / "synth_hypot_overflow_long"
        _write_synth_clip(root_big_l, traffic=True)
        _rewrite_ego(root_big_l, dir_=[big, big, 0.0], row=10)
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_big_l, frame_idx=10)
        # direct helper checks
        assert _world_to_ego((1.0, 2.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == (1.0, 2.0)
        assert _world_to_ego((1.0, 2.0), (0.0, 0.0, 0.0), (nan, 1.0, 0.0)) is None
        assert _world_to_ego((1.0, 2.0), {"x": nan, "y": 0.0}, {"x": 0.0, "y": 1.0}) is None
        assert _world_to_ego((inf, 2.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) is None
        assert _world_to_ego((1.0, nan), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)) is None

        # empty state.jsonl / missing frame
        root_empty = Path(td) / "synth_empty"
        _write_synth_clip(root_empty, n=3)
        (root_empty / "state.jsonl").write_text("", encoding="utf-8")
        _assert_raises(RLViewError, load_beamng_rl_view_sample, root_empty, frame_idx=0)

        # short future (<1 s) falls back to constant-speed straight chosen path
        _, s_short = load_beamng_rl_view_sample(root_empty.parent / "synth_clip", frame_idx=258)
        assert s_short.chosen_traj.shape == (PLAN_STEPS, 4)

        out = render_rl_view(frame, s, config=RLViewConfig(enabled=True))
        assert out.dtype == np.uint8
    print("beamng loader synthetic temp-dir: calib, loader, delta_a_lon, yaw sign, traffic, degenerate dir OK")

def main() -> int:
    check_default_off_passthrough()
    check_geometry_and_action_math()
    check_render_determinism_and_visual_invariants()
    check_validation_guards()
    check_camera_yaw_pitch_convention()
    check_render_feature_invariants()
    check_beamng_loader_synthetic()
    check_safety_isolation()
    check_real_beamng_clips_and_previews()
    print("test_rl_view: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
