#!/usr/bin/env python3
"""Offline tests for Closed-Loop RL Phase 1: continuous logger + mistake flagger.

Covers:
  - Default OFF / opt-in contract (no disk writes when disabled).
  - Continuous segmented recording without fixed 30 s clip stops (duration & byte rotation).
  - Atomic chunk finalization (.staging -> chunks/chunk_XXXXXX), SHA-256 verification,
    strict JSON sanitization of non-finite floats, rolling retention (max_total_bytes),
    min_free_bytes low-disk stop, and graceful STOP file handling.
  - Automated per-frame & event mistake flagger across all categories:
      lane_drift, harsh_steer, steer_oscillation, longitudinal_jerk,
      ttc_near_collision, aeb_active, collision_damage,
      speed_overshoot, curvature_overshoot, player_override, disengage.
  - >=15 s pre-event run-up context extraction (single clip + cross-chunk session + export).
  - Real BeamNG clip verification on box (clip015, clip_000_cut_in, clip_003_sharp_curve).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gvd_test_env  # noqa: E402

from python.rl.continuous_logger import (  # noqa: E402
    SCHEMA_VERSION,
    STOP_FILE_REASON,
    ContinuousLogger,
    ContinuousLoggerConfig,
    extract_session_context,
    extract_session_context_with_gt,
    iter_session_rows,
    load_session_chunks,
)
from python.rl.mistake_flagger import (  # noqa: E402
    MIN_CONTEXT_PRE_S,
    FlaggerConfig,
    export_flagged_segments,
    flag_recording,
    flag_rows,
    load_jsonl,
)

REAL_CLIP015 = Path("/workspace/rv-preview/v2src/clip015")
REAL_CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
REAL_CLIP003 = Path("/workspace/rv-preview/drift_eval/clip_003_sharp_curve_west_coast_usa")


def _make_row(
    i: int,
    t: float,
    *,
    speed_mps: float = 12.0,
    yaw_rate: float = 0.0,
    steer: float = 0.0,
    damage: float = 0.0,
    set_speed_mps: float | None = 15.0,
    engaged: bool = True,
    disengage_reason: str = "none",
    driver: str = "gvd",
    aeb: str = "off",
    ttc_lead: float | None = None,
    lane_offset_m: float | None = None,
    off_road: bool = False,
    heading_err_rad: float | None = None,
    settle: bool = False,
    segment: int = 0,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "i": i,
        "t": t,
        "segment": segment,
        "settle": settle,
        "driver": driver,
        "engaged": engaged,
        "disengage_reason": disengage_reason,
        "ego": {
            "sim_t": t,
            "speed_mps": speed_mps,
            "yaw_rate": yaw_rate,
            "damage": damage,
            "pos": [0.0, speed_mps * t, 0.0],
            "dir": [0.0, 1.0, 0.0],
        },
        "wheel": {"steer": steer},
        "pedals": {"throttle": 0.2, "brake": 0.0},
        "planner": {"aeb": aeb},
    }
    if ttc_lead is not None:
        row["planner"]["ttc_lead"] = ttc_lead
    if set_speed_mps is not None:
        row["ai_cmd"] = {"set_speed_mps": set_speed_mps}
    if lane_offset_m is not None:
        row["planner"]["lane_offset_m"] = lane_offset_m
    if off_road:
        row["off_road"] = True
    if heading_err_rad is not None:
        row["heading_err_rad"] = heading_err_rad
    return row


def _make_clean_stream(n: int, *, dt: float = 0.2, t0: float = 1000.0) -> list[dict[str, Any]]:
    return [_make_row(i, t0 + i * dt) for i in range(n)]


def test_default_off_opt_in_is_noop() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "should_not_exist"
        cfg = ContinuousLoggerConfig(root_dir=out_dir)
        assert cfg.enabled is False, "ContinuousLoggerConfig must default to enabled=False"
        logger = ContinuousLogger(cfg)
        assert logger.enabled is False
        res = logger.log_frame(_make_row(0, 100.0))
        assert res is None
        assert logger.rotate() is None
        logger.close()
        assert not out_dir.exists(), "disabled logger must not create directories or files"


def test_config_validation() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        for bad in (0.0, -5.0, float("nan"), float("inf")):
            try:
                ContinuousLoggerConfig(root_dir=p, enabled=True, chunk_duration_s=bad)
                raise AssertionError(f"expected ValueError for chunk_duration_s={bad}")
            except ValueError:
                pass
        for bad_bytes in (0, -100):
            try:
                ContinuousLoggerConfig(root_dir=p, enabled=True, max_chunk_bytes=bad_bytes)
                raise AssertionError(f"expected ValueError for max_chunk_bytes={bad_bytes}")
            except ValueError:
                pass
        try:
            ContinuousLoggerConfig(root_dir=p, enabled=True, max_total_bytes=0)
            raise AssertionError("expected ValueError for max_total_bytes=0")
        except ValueError:
            pass
        try:
            ContinuousLoggerConfig(root_dir=p, enabled=True, min_free_bytes=-1)
            raise AssertionError("expected ValueError for min_free_bytes=-1")
        except ValueError:
            pass
        try:
            FlaggerConfig(context_pre_s=14.9)
            raise AssertionError("expected ValueError for context_pre_s < 15.0")
        except ValueError:
            pass
        assert FlaggerConfig().context_pre_s >= MIN_CONTEXT_PRE_S


def test_continuous_chunking_beyond_30s_atomic_and_sha256() -> None:
    """Record 75 s continuously across 20 s rolling chunks (no fixed 30 s clip stops)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "usb_raid_bay"
        cfg = ContinuousLoggerConfig(
            root_dir=root,
            enabled=True,
            session_id="sess_75s",
            chunk_duration_s=20.0,
            fsync_on_finalize=False,
        )
        # 150 frames @ 2 Hz = 74.5 s continuous stream
        rows = _make_clean_stream(150, dt=0.5, t0=2000.0)
        gt_rows = [{"i": i, "t": 2000.0 + i * 0.5, "tech": {"lane_gt": [float("nan"), 0.0]}} for i in range(150)]

        with ContinuousLogger(cfg) as logger:
            for r, g in zip(rows, gt_rows):
                logger.log_frame(r, gt_row=g)
            # Mid-session staging dir exists, finalized chunks already visible before close
            pre_close = load_session_chunks(root)
            assert len(pre_close) >= 3, f"expected >=3 rotated chunks before close, got {len(pre_close)}"

        chunks = load_session_chunks(root)
        assert len(chunks) == 4, f"74.5s at 20s/chunk should produce 4 chunks, got {len(chunks)}"
        assert sum(c["n_rows"] for c in chunks) == 150
        # Verify monotonic global_i and SHA-256 + strict JSON (no NaN literals)
        expected_i = 0
        for idx, c in enumerate(chunks):
            assert c["chunk_id"] == f"chunk_{idx:06d}"
            assert c["status"] == "finalized"
            assert c["first_i"] == expected_i
            assert c["last_i"] == expected_i + c["n_rows"] - 1
            expected_i += c["n_rows"]
            chunk_dir = root / "chunks" / c["chunk_id"]
            state_path = chunk_dir / "state.jsonl"
            gt_path = chunk_dir / "gt.jsonl"
            assert state_path.is_file() and gt_path.is_file()
            raw_state = state_path.read_bytes()
            assert hashlib.sha256(raw_state).hexdigest() == c["state_sha256"]
            raw_gt = gt_path.read_bytes()
            assert hashlib.sha256(raw_gt).hexdigest() == c["gt_sha256"]
            assert b"NaN" not in raw_gt, "strict JSON must sanitize NaN to null"

        # Stream back seamlessly across chunk boundaries
        replayed = list(iter_session_rows(root))
        assert len(replayed) == 150
        assert [r["i"] for _, r in replayed] == list(range(150))
        manifest = json.loads((root / "session_manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == SCHEMA_VERSION
        assert manifest["session_id"] == "sess_75s"
        assert manifest["total_rows"] == 150
        assert manifest["active"] is False
        assert manifest["stop_reason"] == "closed"

        # Unfinalized dir inside chunks/ must be ignored by load_session_chunks
        orphan = root / "chunks" / "chunk_999999"
        orphan.mkdir(parents=True)
        (orphan / "state.jsonl").write_text('{"i":999}\n', encoding="utf-8")
        assert len(load_session_chunks(root)) == 4


def test_byte_rotation_and_rolling_retention_and_low_disk() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "byte_rot"
        # Tiny max_chunk_bytes to force frequent byte rotations, and max_total_bytes to evict oldest
        cfg = ContinuousLoggerConfig(
            root_dir=root,
            enabled=True,
            chunk_duration_s=3600.0,
            max_chunk_bytes=1200,
            max_total_bytes=4500,
            fsync_on_finalize=False,
        )
        with ContinuousLogger(cfg) as logger:
            for i in range(40):
                logger.log_frame(_make_row(i, 100.0 + i * 0.2))
        chunks = load_session_chunks(root)
        assert len(chunks) >= 1
        total_b = sum(c["bytes"] for c in chunks)
        assert total_b <= 4500 or len(chunks) == 1
        # Oldest chunk(s) must have been evicted
        assert chunks[0]["chunk_id"] != "chunk_000000", "expected oldest chunks to be evicted under max_total_bytes"

        # Low-disk guard triggers graceful stop_reason="low_disk"
        low_root = Path(td) / "low_disk"
        huge_min_free = 10**18  # 1 exabyte free required -> always triggers low_disk
        low_cfg = ContinuousLoggerConfig(
            root_dir=low_root,
            enabled=True,
            min_free_bytes=huge_min_free,
            fsync_on_finalize=False,
        )
        with ContinuousLogger(low_cfg) as logger:
            res = logger.log_frame(_make_row(0, 1.0))
            assert res is None
            assert logger.stopped is True
            assert logger.stop_reason == "low_disk"
        manifest = json.loads((low_root / "session_manifest.json").read_text(encoding="utf-8"))
        assert manifest["stop_reason"] == "low_disk"


def test_graceful_stop_file_flushes_buffered_chunk() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "stop_test"
        stop_file = root / "STOP"
        cfg = ContinuousLoggerConfig(
            root_dir=root,
            enabled=True,
            chunk_duration_s=120.0,
            stop_file=stop_file,
            fsync_on_finalize=False,
        )
        logger = ContinuousLogger(cfg)
        for i in range(10):
            assert logger.log_frame(_make_row(i, 500.0 + i * 0.2)) is not None
        # Drop STOP file mid-chunk
        stop_file.write_text("operator pause\n", encoding="utf-8")
        # Next frame sees STOP, flushes the 10 buffered frames atomically, and stops
        assert logger.log_frame(_make_row(10, 502.0)) is None
        assert logger.stopped is True
        assert logger.stop_reason == STOP_FILE_REASON
        # Subsequent frames remain clean no-ops
        assert logger.log_frame(_make_row(11, 502.2)) is None

        chunks = load_session_chunks(root)
        assert len(chunks) == 1
        assert chunks[0]["n_rows"] == 10
        assert chunks[0]["first_i"] == 0 and chunks[0]["last_i"] == 9
        manifest = json.loads((root / "session_manifest.json").read_text(encoding="utf-8"))
        assert manifest["stop_reason"] == STOP_FILE_REASON
        assert manifest["active"] is False
        assert manifest["total_rows"] == 10


def test_flagger_clean_drive_is_all_good() -> None:
    rows = _make_clean_stream(120, dt=0.2, t0=100.0)
    report = flag_rows(rows)
    assert report.summary["total_frames"] == 120
    assert report.summary["good"] == 120
    assert report.summary["non_ideal"] == 0
    assert report.summary["bad"] == 0
    assert report.events == []


def test_flagger_all_mistake_categories_and_boundaries() -> None:
    cfg = FlaggerConfig()

    # 1. Lane drift: just below non_ideal -> good; at non_ideal -> non_ideal; at bad -> bad; off_road -> bad
    rows = [
        _make_row(0, 0.0, lane_offset_m=cfg.lane_drift_non_ideal_m - 0.01),
        _make_row(1, 0.2, lane_offset_m=cfg.lane_drift_non_ideal_m),
        _make_row(2, 0.4, lane_offset_m=cfg.lane_drift_bad_m),
        _make_row(3, 0.6, off_road=True),
        _make_row(4, 0.8, heading_err_rad=cfg.heading_err_non_ideal_rad),
        _make_row(5, 1.0, heading_err_rad=cfg.heading_err_bad_rad),
    ]
    rep = flag_rows(rows, config=cfg)
    assert rep.frames[0].label == "good"
    assert rep.frames[1].label == "non_ideal" and "lane_drift" in rep.frames[1].reasons
    assert rep.frames[2].label == "bad" and "lane_drift" in rep.frames[2].reasons
    assert rep.frames[3].label == "bad" and "lane_drift" in rep.frames[3].reasons
    assert rep.frames[4].label == "non_ideal" and "lane_drift" in rep.frames[4].reasons
    assert rep.frames[5].label == "bad" and "lane_drift" in rep.frames[5].reasons

    # Also via gt.jsonl tech.lane_gt slot 0 + lane_gt_valid
    gt_rows = [
        {"i": 0, "t": 0.0, "tech": {"lane_gt": [0.2], "lane_gt_valid": [1.0]}},
        {"i": 1, "t": 0.2, "tech": {"lane_gt": [1.5], "lane_gt_valid": [0.0]}},  # invalid -> ignored
        {"i": 2, "t": 0.4, "tech": {"lane_gt": [-1.5], "lane_gt_valid": [1.0]}},  # valid -> bad
    ]
    rep_gt = flag_rows(_make_clean_stream(3, dt=0.2, t0=0.0), gt_rows=gt_rows, config=cfg)
    assert rep_gt.frames[0].label == "good"
    assert rep_gt.frames[1].label == "good"
    assert rep_gt.frames[2].label == "bad" and "lane_drift" in rep_gt.frames[2].reasons

    # 2. Harsh steer + steer oscillation + longitudinal jerk
    # dt=0.2: steer jump 0.35 -> rate 1.75 (non_ideal); jump 0.6 -> rate 3.0 (bad)
    steer_rows = [
        _make_row(0, 0.0, steer=0.0),
        _make_row(1, 0.2, steer=0.28),  # rate 1.4 < 1.5 -> good
        _make_row(2, 0.4, steer=0.60),  # rate 1.6 -> non_ideal
        _make_row(3, 0.6, steer=0.00),  # rate 3.0 -> bad
    ]
    rep_s = flag_rows(steer_rows, config=cfg)
    assert rep_s.frames[1].label == "good"
    assert rep_s.frames[2].label == "non_ideal" and "harsh_steer" in rep_s.frames[2].reasons
    assert rep_s.frames[3].label == "bad" and "harsh_steer" in rep_s.frames[3].reasons

    # Steer oscillation: alternating +-0.15 at 0.2 s (rate 0.75..1.5 -> below bad rate, triggers oscillation)
    osc_steers = [0.0, 0.12, -0.12, 0.12, -0.12, 0.12, -0.12, 0.12]
    osc_rows = [_make_row(i, i * 0.25, steer=s) for i, s in enumerate(osc_steers)]
    rep_osc = flag_rows(osc_rows, config=cfg)
    assert any("steer_oscillation" in f.reasons and f.label == "non_ideal" for f in rep_osc.frames)
    assert any("steer_oscillation" in f.reasons and f.label == "bad" for f in rep_osc.frames)

    # Longitudinal jerk: v=[10, 10, 10.6, 10.0] dt=0.2 -> a=[0, +3, -3] -> jerk=|(-3)-(+3)|/0.2 = 30 m/s^3 (bad)
    jerk_rows = [
        _make_row(0, 0.0, speed_mps=10.0),
        _make_row(1, 0.2, speed_mps=10.0),
        _make_row(2, 0.4, speed_mps=10.6),  # a=+3.0, prev_a=0 -> jerk=15.0 (bad)
        _make_row(3, 0.6, speed_mps=10.9),  # a=+1.5, prev_a=+3.0 -> jerk=7.5 (non_ideal)
    ]
    rep_j = flag_rows(jerk_rows, config=cfg)
    assert rep_j.frames[2].label == "bad" and "longitudinal_jerk" in rep_j.frames[2].reasons
    assert rep_j.frames[3].label == "non_ideal" and "longitudinal_jerk" in rep_j.frames[3].reasons

    # 3. TTC / AEB / collision damage
    saf_rows = [
        _make_row(0, 0.0, ttc_lead=3.5),
        _make_row(1, 0.2, ttc_lead=2.2),
        _make_row(2, 0.4, ttc_lead=1.1),
        _make_row(3, 0.6, aeb="brake"),
        _make_row(4, 0.8, damage=0.0),
        _make_row(5, 1.0, damage=0.25),
    ]
    rep_saf = flag_rows(saf_rows, config=cfg)
    assert rep_saf.frames[0].label == "good"
    assert rep_saf.frames[1].label == "non_ideal" and "ttc_near_collision" in rep_saf.frames[1].reasons
    assert rep_saf.frames[2].label == "bad" and "ttc_near_collision" in rep_saf.frames[2].reasons
    assert rep_saf.frames[3].label == "bad" and "aeb_active" in rep_saf.frames[3].reasons
    assert rep_saf.frames[5].label == "bad" and "collision_damage" in rep_saf.frames[5].reasons

    # 4. Speed overshoot + curvature / lateral accel overshoot (isolated to avoid cross-frame jerk)
    spd_rows = [
        _make_row(0, 0.0, speed_mps=17.5, set_speed_mps=15.0, segment=0),  # +2.5 -> good
        _make_row(1, 0.2, speed_mps=18.5, set_speed_mps=15.0, segment=1),  # +3.5 -> non_ideal
        _make_row(2, 0.4, speed_mps=21.5, set_speed_mps=15.0, segment=2),  # +6.5 -> bad
    ]
    rep_spd = flag_rows(spd_rows, config=cfg)
    assert rep_spd.frames[0].label == "good"
    assert rep_spd.frames[1].label == "non_ideal" and "speed_overshoot" in rep_spd.frames[1].reasons
    assert rep_spd.frames[2].label == "bad" and "speed_overshoot" in rep_spd.frames[2].reasons

    curv_rows = [
        _make_row(0, 0.0, speed_mps=10.0, yaw_rate=0.35),  # a_lat=3.5 -> good
        _make_row(1, 0.2, speed_mps=10.0, yaw_rate=0.45),  # a_lat=4.5 -> non_ideal
        _make_row(2, 0.4, speed_mps=10.0, yaw_rate=0.65),  # a_lat=6.5 -> bad
        _make_row(3, 0.6, speed_mps=2.0, yaw_rate=0.80, segment=1),   # |yaw_rate|=0.80 -> non_ideal
        _make_row(4, 0.8, speed_mps=2.0, yaw_rate=1.25, segment=1),   # |yaw_rate|=1.25 -> bad
    ]
    rep_curv = flag_rows(curv_rows, config=cfg)
    assert rep_curv.frames[0].label == "good"
    assert rep_curv.frames[1].label == "non_ideal" and "curvature_overshoot" in rep_curv.frames[1].reasons
    assert rep_curv.frames[2].label == "bad" and "curvature_overshoot" in rep_curv.frames[2].reasons
    assert rep_curv.frames[3].label == "non_ideal" and "curvature_overshoot" in rep_curv.frames[3].reasons
    assert rep_curv.frames[4].label == "bad" and "curvature_overshoot" in rep_curv.frames[4].reasons

    # 5. Player override & disengage
    ovr_rows = [
        _make_row(0, 0.0, engaged=True, disengage_reason="none", driver="gvd"),
        _make_row(1, 0.2, engaged=False, disengage_reason="user_toggle", driver="gvd"),  # clean toggle -> non_ideal
        _make_row(2, 0.4, engaged=True, disengage_reason="none", driver="gvd"),
        _make_row(3, 0.6, engaged=False, disengage_reason="player_steer", driver="gvd"),  # override -> bad
        _make_row(4, 0.8, engaged=True, disengage_reason="none", driver="beamng_ai"),
        _make_row(5, 1.0, engaged=True, disengage_reason="none", driver="human"),  # driver takeover -> bad
    ]
    rep_ovr = flag_rows(ovr_rows, config=cfg)
    assert rep_ovr.frames[0].label == "good"
    assert rep_ovr.frames[1].label == "non_ideal" and "disengage" in rep_ovr.frames[1].reasons
    assert rep_ovr.frames[3].label == "bad" and "player_override" in rep_ovr.frames[3].reasons
    assert rep_ovr.frames[5].label == "bad" and "player_override" in rep_ovr.frames[5].reasons


def test_settle_segment_and_nan_guards() -> None:
    """Derivatives must reset across settle/segment transitions and survive NaN fields."""
    rows = [
        _make_row(0, 0.0, steer=0.0, speed_mps=15.0, segment=0),
        _make_row(1, 0.2, steer=0.9, speed_mps=0.0, segment=1),  # segment jump -> no harsh_steer / jerk
        _make_row(2, 0.4, steer=0.0, speed_mps=20.0, set_speed_mps=25.0, settle=True, segment=1),  # settle -> no harsh_steer / jerk
        _make_row(3, 0.6, steer=float("nan"), speed_mps=float("nan"), yaw_rate=float("nan"), segment=1),
    ]
    rep = flag_rows(rows)
    assert all(f.label == "good" for f in rep.frames), f"unexpected flags on settle/segment/NaN: {rep.frames}"


def test_event_grouping_and_15s_cross_chunk_context_extraction() -> None:
    """Verify >=15 s pre-event run-up context extraction across continuous logger chunks."""
    # 50 s drive @ 5 Hz = 250 frames; inject a mistake at t=28.0..28.8 s (i=140..144)
    # and an early mistake at t=4.0 s (i=20) to verify honest has_full_pre_context=False.
    rows = _make_clean_stream(250, dt=0.2, t0=1000.0)
    rows[20]["planner"]["ttc_lead"] = 1.0  # t=1004.0 (only 4s pre-context)
    for k in range(140, 145):
        rows[k]["planner"]["lane_offset_m"] = 1.6  # t=1028.0..1028.8 (28s pre-context available)

    with tempfile.TemporaryDirectory() as td:
        sess_dir = Path(td) / "sess"
        cfg = ContinuousLoggerConfig(
            root_dir=sess_dir,
            enabled=True,
            chunk_duration_s=10.0,  # 5 chunks of 10 s each
            fsync_on_finalize=False,
        )
        with ContinuousLogger(cfg) as logger:
            for r in rows:
                logger.log_frame(r)
        assert len(load_session_chunks(sess_dir)) == 5

        report = flag_recording(sess_dir)
        assert len(report.events) == 2, f"expected 2 distinct events, got {len(report.events)}"
        early, late = report.events[0], report.events[1]

        assert early.severity == "bad"
        assert "ttc_near_collision" in early.reasons
        assert early.has_full_pre_context is False
        assert abs(early.context_span_s - 4.0) < 0.25

        assert late.severity == "bad"
        assert "lane_drift" in late.reasons
        assert late.has_full_pre_context is True
        assert late.context_span_s >= 15.0

        # Cross-chunk context extraction directly from ContinuousLogger session
        ctx_rows = extract_session_context(sess_dir, event_t_start=late.t_start, event_t_end=late.t_end, pre_s=15.0, post_s=5.0)
        assert len(ctx_rows) > 0
        assert ctx_rows[0]["t"] <= late.t_start - 15.0 + 1e-6
        assert ctx_rows[-1]["t"] >= late.t_end + 5.0 - 0.25

        # Export self-contained flagged segment bundles atomically
        out_dir = Path(td) / "flagged_segments"
        exported = export_flagged_segments(sess_dir, out_dir, report=report)
        assert len(exported) == 2
        late_dir = out_dir / late.event_id
        assert (late_dir / "event.json").is_file()
        assert (late_dir / "state.jsonl").is_file()
        seg_rows = load_jsonl(late_dir / "state.jsonl")
        assert seg_rows[0]["t"] <= late.t_start - 15.0 + 1e-6
        assert late.t_start - seg_rows[0]["t"] >= 15.0

    # Non-aligned discrete-rate (dt=0.23 s): must bracket t_start - 15.0 s so
    # context_span_s >= 15.0 s and has_full_pre_context is True (no 14.8 s shortfall).
    non_aligned = [_make_row(i, i * 0.23) for i in range(120)]
    non_aligned[100]["ego"]["damage"] = 0.5
    rep_na = flag_rows(non_aligned)
    assert len(rep_na.events) == 1
    assert rep_na.events[0].context_span_s >= 15.0
    assert rep_na.events[0].has_full_pre_context is True


def test_real_beamng_clips_on_box() -> None:
    """Verify continuous logger + mistake flagger on real recorded BeamNG clips."""
    available = [p for p in (REAL_CLIP015, REAL_CLIP000, REAL_CLIP003) if (p / "state.jsonl").is_file()]
    if not available:
        gvd_test_env.skip_check("real_beamng_clips", "no on-box /workspace/rv-preview clips present")
        return

    with tempfile.TemporaryDirectory() as td:
        for clip_dir in available:
            state_rows = load_jsonl(clip_dir / "state.jsonl")
            gt_path = clip_dir / "gt.jsonl"
            gt_rows = load_jsonl(gt_path) if gt_path.is_file() else None
            assert len(state_rows) > 50

            # Stream the real clip through ContinuousLogger with 15 s rolling chunks
            sess_dir = Path(td) / clip_dir.name
            cfg = ContinuousLoggerConfig(
                root_dir=sess_dir,
                enabled=True,
                session_id=f"real_{clip_dir.name}",
                chunk_duration_s=15.0,
                fsync_on_finalize=False,
            )
            gt_by_i = {g.get("i"): g for g in (gt_rows or [])}
            with ContinuousLogger(cfg) as logger:
                for r in state_rows:
                    logger.log_frame(r, gt_row=gt_by_i.get(r.get("i")))

            chunks = load_session_chunks(sess_dir)
            assert len(chunks) >= 2, f"{clip_dir.name}: expected >=2 rolling chunks"
            assert sum(c["n_rows"] for c in chunks) == len(state_rows)

            # Run flagger on the chunked session and verify parity with direct clip flagging
            rep_sess = flag_recording(sess_dir)
            rep_direct = flag_rows(state_rows, gt_rows=gt_rows)
            assert rep_sess.summary == rep_direct.summary
            assert len(rep_sess.events) == len(rep_direct.events)

            if clip_dir == REAL_CLIP015:
                # clip015 has logged ego damage (0.1187) -> must flag collision_damage
                assert rep_direct.summary["bad"] >= 1
                assert any("collision_damage" in e.reasons for e in rep_direct.events)
            elif clip_dir == REAL_CLIP000:
                # clip_000 has real 1.44 m lane drift + 3.42 /s steer rate
                assert rep_direct.summary["bad"] >= 1
                assert any("lane_drift" in e.reasons for e in rep_direct.events)
            elif clip_dir == REAL_CLIP003:
                # clip_003 sharp curve has |a_lat| up to 9.04 m/s^2 & |yaw_rate| up to 2.0 rad/s
                assert rep_direct.summary["bad"] >= 1
                assert any("curvature_overshoot" in e.reasons for e in rep_direct.events)





def test_export_uses_report_context_window_and_session_gt() -> None:
    """Regression: export_flagged_segments with custom-pre_s report and config=None + gt.jsonl."""
    with tempfile.TemporaryDirectory() as td:
        sess_dir = Path(td) / "sess"
        out_dir = Path(td) / "exports"
        cfg = ContinuousLoggerConfig(
            root_dir=sess_dir,
            enabled=True,
            session_id="custom_pre_s",
            chunk_duration_s=10.0,
            fsync_on_finalize=False,
        )
        with ContinuousLogger(cfg) as logger:
            for idx in range(200):  # 40.0 s at dt=0.2
                t = idx * 0.2
                row = _make_row(idx, t, speed_mps=15.0, steer=0.0, damage=0.5 if idx == 140 else 0.0)
                gt = {"i": idx, "t": t, "lane_gt": [[0.0, 0.0]] * 8, "lane_gt_valid": [1] * 8}
                logger.log_frame(row, gt_row=gt)

        custom_cfg = FlaggerConfig(context_pre_s=20.0, context_post_s=4.0)
        rep = flag_recording(sess_dir, config=custom_cfg)
        assert len(rep.events) == 1
        ev = rep.events[0]
        assert abs((ev.t_start - ev.context_t_start) - 20.0) < 1e-6

        # Pass report WITHOUT config -> must still export 20s pre + 4s post AND gt.jsonl
        exported = export_flagged_segments(sess_dir, out_dir, report=rep)
        assert len(exported) == 1
        seg_rows = load_jsonl(exported[0] / "state.jsonl")
        seg_gt = load_jsonl(exported[0] / "gt.jsonl")
        assert len(seg_rows) > 0
        assert seg_rows[0]["t"] <= ev.t_start - 20.0 + 1e-6, f"expected <= {ev.t_start - 20.0}, got {seg_rows[0]['t']}"
        assert seg_rows[-1]["t"] >= ev.t_end + 4.0 - 0.25
        assert len(seg_gt) == len(seg_rows)
        assert seg_gt[0]["i"] == seg_rows[0]["i"]


def test_non_aligned_cross_chunk_and_row_bracketing_with_gt() -> None:
    """Verify prev-chunk and row-level bracketing when w0 falls in inter-chunk or intra-chunk gaps."""
    with tempfile.TemporaryDirectory() as td:
        sess_dir = Path(td) / "sess"
        cfg = ContinuousLoggerConfig(
            root_dir=sess_dir,
            enabled=True,
            session_id="non_aligned",
            chunk_duration_s=10.0,
            fsync_on_finalize=False,
        )
        # dt = 0.3 s -> chunk 0 ends at t=9.9 (i=33), chunk 1 starts at t=10.2 (i=34)
        with ContinuousLogger(cfg) as logger:
            for idx in range(100):
                t = round(idx * 0.3, 6)
                row = _make_row(idx, t, speed_mps=15.0)
                gt = {"i": idx, "t": t, "lane_gt": [[0.0, 0.0]] * 8, "lane_gt_valid": [1] * 8}
                logger.log_frame(row, gt_row=gt)

        # Inter-chunk gap: w0 = 25.0 - 15.0 = 10.0 falls strictly between chunk0(9.9) and chunk1(10.2)
        rows, gts = extract_session_context_with_gt(
            sess_dir, event_t_start=25.0, event_t_end=25.3, pre_s=15.0, post_s=0.6
        )
        assert rows[0]["t"] <= 10.0, f"expected prev-chunk bracket <= 10.0, got {rows[0]['t']}"
        assert abs(rows[0]["t"] - 9.9) < 1e-6
        assert len(gts) == len(rows) and gts[0]["i"] == rows[0]["i"]

        # Intra-chunk gap: w0 = 25.05 - 10.0 = 15.05 falls between 15.0 and 15.3 inside chunk 1
        rows2, gts2 = extract_session_context_with_gt(
            sess_dir, event_t_start=25.05, event_t_end=25.35, pre_s=10.0, post_s=0.6
        )
        assert rows2[0]["t"] <= 15.05, f"expected row bracket <= 15.05, got {rows2[0]['t']}"
        assert abs(rows2[0]["t"] - 15.0) < 1e-6
        assert len(gts2) == len(rows2)


def test_retention_never_evicts_sole_chunk() -> None:
    """Retention cap smaller than a single chunk must keep at least 1 finalized chunk."""
    with tempfile.TemporaryDirectory() as td:
        sess_dir = Path(td) / "sess"
        cfg = ContinuousLoggerConfig(
            root_dir=sess_dir,
            enabled=True,
            session_id="sole_chunk",
            chunk_duration_s=10.0,
            max_total_bytes=1,
            fsync_on_finalize=False,
        )
        with ContinuousLogger(cfg) as logger:
            for idx in range(5):
                logger.log_frame(_make_row(idx, idx * 0.2, speed_mps=10.0))
        chunks = load_session_chunks(sess_dir)
        assert len(chunks) == 1, f"expected sole chunk retained, got {len(chunks)}"


def test_flagger_config_and_edge_branches() -> None:
    """Guard FlaggerConfig monotonicity, dt-bounds reset, disengage bad, slot3, aeb cmd_reason, osc expiry, settle reset."""
    # M04: FlaggerConfig threshold monotonicity
    for bad_kwargs in (
        {"lane_drift_non_ideal_m": 1.5, "lane_drift_bad_m": 1.0},
        {"ttc_non_ideal_s": 1.5, "ttc_bad_s": 2.0},
        {"steer_rate_non_ideal": 0.0},
    ):
        try:
            FlaggerConfig(**bad_kwargs)
            raise AssertionError(f"Expected ValueError for {bad_kwargs}")
        except ValueError:
            pass

    # M05: dt > max_dt_s and dt < min_dt_s must reset kinematics (no false harsh_steer/jerk)
    gap_rows = [
        _make_row(0, 0.0, speed_mps=15.0, steer=-0.8),
        _make_row(1, 5.0, speed_mps=15.0, steer=0.8),  # dt=5.0 > max_dt_s=2.0
    ]
    rep_gap = flag_rows(gap_rows)
    assert rep_gap.summary["good"] == 2, f"gap should not flag: {rep_gap.frames}"

    tiny_dt_rows = [
        _make_row(0, 0.0, speed_mps=15.0, steer=0.0),
        _make_row(1, 1e-5, speed_mps=15.0, steer=0.05),  # dt=1e-5 < min_dt_s=1e-3
    ]
    rep_tiny = flag_rows(tiny_dt_rows)
    assert rep_tiny.summary["good"] == 2, f"tiny dt should not flag: {rep_tiny.frames}"

    # M06: non-toggle disengage -> bad
    dis_rows = [
        _make_row(0, 0.0, speed_mps=15.0, engaged=True),
        _make_row(1, 0.2, speed_mps=15.0, engaged=False, disengage_reason="safety_fault"),
    ]
    rep_dis = flag_rows(dis_rows)
    assert rep_dis.frames[1].label == "bad"
    assert "disengage" in rep_dis.frames[1].reasons

    # M07: lane_gt 10 m slot 3 fallback when slot 0 is invalid
    slot3_rows = [_make_row(0, 0.0, speed_mps=15.0)]
    slot3_gt = [{
        "i": 0,
        "t": 0.0,
        "tech": {
            "lane_gt": [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "lane_gt_valid": [0, 0, 0, 1, 0, 0, 0, 0],
        },
    }]
    rep_s3 = flag_rows(slot3_rows, gt_rows=slot3_gt)
    assert rep_s3.frames[0].label == "bad"
    assert "lane_drift" in rep_s3.frames[0].reasons

    # M08: _is_aeb_active via cmd_reason containing "aeb"
    aeb_row = _make_row(0, 0.0, speed_mps=15.0, engaged=True, aeb="off")
    aeb_row["cmd_reason"] = "aeb_override"
    rep_aeb = flag_rows([aeb_row])
    assert rep_aeb.frames[0].label == "bad"
    assert "aeb_active" in rep_aeb.frames[0].reasons

    # M11: steer_oscillation sliding-window expiry (spaced > oscillation_window_s apart -> no flag)
    osc_rows = []
    for idx in range(14):
        steer = 0.25 if (idx % 2 == 0) else -0.25
        osc_rows.append(_make_row(idx, idx * 1.6, speed_mps=15.0, steer=steer))
    rep_osc = flag_rows(osc_rows)
    assert all("steer_oscillation" not in f.reasons for f in rep_osc.frames), (
        f"expired reversals should not trigger steer_oscillation: {rep_osc.frames}"
    )

    # M12: settle=True resets kinematics so the immediately following frame does not diff against pre-settle
    settle_rows = [
        _make_row(0, 0.0, speed_mps=15.0, steer=-0.5, settle=False),
        _make_row(1, 0.2, speed_mps=15.0, steer=-0.5, settle=True),
        _make_row(2, 0.4, speed_mps=15.0, steer=0.5, settle=False),
    ]
    rep_set = flag_rows(settle_rows)
    assert rep_set.frames[2].label == "good", f"post-settle frame should not diff pre-settle: {rep_set.frames}"


def main() -> int:
    tests = [
        test_default_off_opt_in_is_noop,
        test_config_validation,
        test_continuous_chunking_beyond_30s_atomic_and_sha256,
        test_byte_rotation_and_rolling_retention_and_low_disk,
        test_graceful_stop_file_flushes_buffered_chunk,
        test_flagger_clean_drive_is_all_good,
        test_flagger_all_mistake_categories_and_boundaries,
        test_settle_segment_and_nan_guards,
        test_event_grouping_and_15s_cross_chunk_context_extraction,
        test_export_uses_report_context_window_and_session_gt,
        test_non_aligned_cross_chunk_and_row_bracketing_with_gt,
        test_retention_never_evicts_sole_chunk,
        test_flagger_config_and_edge_branches,
        test_real_beamng_clips_on_box,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} RL continuous-logger & mistake-flagger tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
