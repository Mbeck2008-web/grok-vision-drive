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
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from python.train.plan_labels import PLAN_STEPS, PLAN_T_IDXS
from python.viz.rl_view import (
    RLActionPair,
    RLCameraCalib,
    RLMarginInfo,
    RLTrafficBox,
    RLViewConfig,
    RLViewError,
    RLViewSample,
    camera_calib_from_cameras_json,
    ego_xy_to_bev_px,
    load_beamng_rl_view_sample,
    max_lateral_divergence_m,
    project_ego_xy_to_image,
    render_rl_view,
    render_rl_view_if_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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

    # Save 2 sample preview PNGs for Michael when shared-cache is writable (or temp dir otherwise)
    out_dir = PREVIEW_DIR if PREVIEW_DIR.parent.exists() else Path(tempfile.mkdtemp(prefix="rl_view_prev_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "rl_view_clip015_f0080.png"
    p2 = out_dir / "rl_view_clip000_f0120.png"
    assert cv2.imwrite(str(p1), img015)
    assert cv2.imwrite(str(p2), img000)
    assert p1.stat().st_size > 20_000 and p2.stat().st_size > 20_000
    print(
        f"real BeamNG clips: clip015 ({p1.stat().st_size} B) & clip_000 ({p2.stat().st_size} B) "
        f"rendered & saved to {out_dir} OK"
    )


def main() -> int:
    check_default_off_passthrough()
    check_geometry_and_action_math()
    check_render_determinism_and_visual_invariants()
    check_validation_guards()
    check_safety_isolation()
    check_real_beamng_clips_and_previews()
    print("test_rl_view: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
