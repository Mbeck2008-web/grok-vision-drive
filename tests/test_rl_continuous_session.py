"""Offline tests for ``python.rl.continuous_session``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.rl.continuous_session import (
    ACTION_QUALITIES,
    MANIFEST_FILENAME,
    SPANS_FILENAME,
    ActionSpan,
    ContinuousSessionRecorder,
    RecorderConfig,
)


def test_config_and_span_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RecorderConfig(chunk_max_frames=0)
    with pytest.raises(ValueError):
        RecorderConfig(chunk_max_frames=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RecorderConfig(chunk_max_duration_s=0.0)
    with pytest.raises(ValueError):
        RecorderConfig(max_gap_s=-0.1)
    with pytest.raises(ValueError):
        RecorderConfig(min_pre_event_s=-1.0)
    with pytest.raises(ValueError):
        RecorderConfig(post_event_s=float("nan"))
    with pytest.raises(ValueError):
        ContinuousSessionRecorder(tmp_path / "s", "")

    with pytest.raises(ValueError):
        ActionSpan("sp1", 10.0, 9.0, "bad", "lane_drift_left")
    with pytest.raises(ValueError):
        ActionSpan("sp1", 10.0, 12.0, "invalid_quality", "lane_drift_left")
    with pytest.raises(ValueError):
        ActionSpan("sp1", 10.0, 12.0, "bad", "")
    assert ACTION_QUALITIES == ("good", "non_ideal", "bad", "critical")


def test_continuous_multi_chunk_zero_gap_and_monotonic_guard(tmp_path: Path) -> None:
    cfg = RecorderConfig(chunk_max_frames=100, chunk_max_duration_s=15.0, max_gap_s=0.25)
    sdir = tmp_path / "sess_cont"
    with ContinuousSessionRecorder(sdir, "sess_001", config=cfg) as rec:
        # Record 60 seconds at 10 Hz (600 frames -> 6 chunks, zero gaps, not fixed 30s clips).
        for i in range(600):
            ts = round(i * 0.1, 4)
            rec.append_frame(ts, speed_mps=12.0 + 0.01 * i, steer=0.05, throttle=0.3, brake=0.0)

        # Reject non-monotonic, NaN, Inf, bool timestamps.
        with pytest.raises(ValueError):
            rec.append_frame(59.9)  # duplicate last ts
        with pytest.raises(ValueError):
            rec.append_frame(50.0)  # backwards
        with pytest.raises(ValueError):
            rec.append_frame(float("nan"))
        with pytest.raises(ValueError):
            rec.append_frame(float("inf"))
        with pytest.raises(ValueError):
            rec.append_frame(True)  # type: ignore[arg-type]

        idx = rec.build_episode_index()
        assert idx.total_frames == 600
        assert idx.chunk_count == 6
        assert idx.gap_count == 0
        assert idx.duration_s == pytest.approx(59.9, abs=1e-4)
        assert (sdir / MANIFEST_FILENAME).exists()


def test_crash_safe_recovery_truncates_torn_lines_and_resumes(tmp_path: Path) -> None:
    cfg = RecorderConfig(chunk_max_frames=50, chunk_max_duration_s=30.0, max_gap_s=0.25)
    sdir = tmp_path / "sess_crash"
    rec = ContinuousSessionRecorder(sdir, "sess_crash", config=cfg)
    for i in range(75):
        rec.append_frame(round(i * 0.1, 4), speed_mps=10.0, steer=0.0)
    rec.add_span(ActionSpan("sp_good", 1.0, 3.0, "good", "clean_lane_keep"))
    rec.close()

    # Simulate abrupt power loss: append torn/unterminated JSON lines to last chunk and spans.jsonl.
    last_chunk = sdir / "chunk_000001.jsonl"
    with open(last_chunk, "ab") as fh:
        fh.write(b'{"frame_index":75,"ts_s":7.5,"speed_mps":10')
    with open(sdir / SPANS_FILENAME, "ab") as fh:
        fh.write(b'{"span_id":"sp_torn","start_ts_s":4.0')

    # Reopen recorder -> recovers 75 frames + 1 span, drops 2 torn lines, resumes seamlessly.
    rec2 = ContinuousSessionRecorder(sdir, "sess_crash", config=cfg)
    assert rec2.total_frames == 75
    assert len(rec2.spans) == 1
    assert rec2.recovered_corrupt_lines == 2

    fr = rec2.append_frame(7.5, speed_mps=11.0, steer=0.1)
    assert fr.frame_index == 75
    assert rec2.total_frames == 76
    rec2.close()


def test_hindsight_segments_cross_chunk_runup_and_insufficient_flags(tmp_path: Path) -> None:
    cfg = RecorderConfig(chunk_max_frames=80, chunk_max_duration_s=10.0, max_gap_s=0.25, min_pre_event_s=15.0, post_event_s=5.0)
    sdir = tmp_path / "sess_hindsight"
    with ContinuousSessionRecorder(sdir, "sess_hs", config=cfg) as rec:
        # Off-grid timestamps: 0.05, 0.15, ..., 34.95 (350 frames), then a 2.0s gap, then 37.05..59.95.
        for i in range(350):
            rec.append_frame(round(0.05 + i * 0.1, 4), speed_mps=14.0, steer=0.1)
        for i in range(230):
            rec.append_frame(round(37.05 + i * 0.1, 4), speed_mps=12.0, steer=-0.2)

        assert len(rec.gaps) == 1
        assert rec.gaps[0].gap_s == pytest.approx(2.1, abs=1e-3)

        # 1) Good span (not exported by default hindsight qualities unless requested).
        sp_good = rec.add_span(ActionSpan("s_good", 1.0, 5.0, "good", "clean_cruise"))
        # 2) Bad span at t=20.00..22.00 (off-grid frames): >=15s contiguous run-up across multiple chunks!
        sp_ready = rec.add_span(ActionSpan("s_ready", 20.0, 22.0, "bad", "cut_in_late_yield"))
        # 3) Early span at t=6.00..7.00: session started <15s earlier -> insufficient_runup.
        sp_early = rec.add_span(ActionSpan("s_early", 6.0, 7.0, "non_ideal", "lane_drift_left"))
        # 4) Post-gap span at t=44.00..45.00: gap at 35..37s cuts run-up to ~7s -> insufficient_runup.
        sp_gap = rec.add_span(ActionSpan("s_gap", 44.0, 45.0, "critical", "stopped_car_overshoot"))
        # 5) Out-of-range span at t=200.0..201.0 -> no_frames_in_window.
        sp_empty = ActionSpan("s_empty", 200.0, 201.0, "bad", "phantom_brake")

        seg_ready = rec.extract_hindsight_segment(sp_ready)
        assert seg_ready.has_sufficient_runup is True
        assert seg_ready.insufficient_runup_reason is None
        assert seg_ready.actual_pre_event_s >= 15.0
        assert seg_ready.actual_post_event_s >= 4.9
        assert len(seg_ready.chunk_ids) >= 2
        assert seg_ready.max_internal_dt_s <= cfg.max_gap_s
        assert seg_ready.mean_speed_mps == pytest.approx(14.0)

        seg_early = rec.extract_hindsight_segment(sp_early)
        assert seg_early.insufficient_runup is True
        assert seg_early.insufficient_runup_reason == "session_start_within_pre_event_window"
        assert seg_early.actual_pre_event_s < 15.0

        seg_gap = rec.extract_hindsight_segment(sp_gap)
        assert seg_gap.insufficient_runup is True
        assert seg_gap.insufficient_runup_reason == "recording_gap_truncated_runup"
        assert seg_gap.actual_pre_event_s < 15.0
        assert seg_gap.max_internal_dt_s <= cfg.max_gap_s  # never stitched across gap

        seg_empty = rec.extract_hindsight_segment(sp_empty)
        assert seg_empty.insufficient_runup is True
        assert seg_empty.insufficient_runup_reason == "no_frames_in_window"
        assert len(seg_empty.frames) == 0

        # Export hindsight segments and verify index JSON.
        out_dir = tmp_path / "exported_hindsight"
        exported = rec.export_hindsight_segments(out_dir)
        assert len(exported) == 3  # excludes "good" by default
        exp_index = json.loads((out_dir / "hindsight_export_index.json").read_text(encoding="utf-8"))
        assert exp_index["segment_count"] == 3
        assert exp_index["ready_count"] == 1
        assert exp_index["insufficient_runup_count"] == 2
        assert (out_dir / "segment_s_ready.json").exists()

        ep_idx = rec.build_episode_index()
        assert ep_idx.span_counts_by_quality == {"good": 1, "non_ideal": 1, "bad": 1, "critical": 1}
        assert ep_idx.hindsight_ready_count == 1
        assert ep_idx.hindsight_insufficient_runup_count == 2
        assert json.loads(json.dumps(ep_idx.to_dict()))["session_id"] == "sess_hs"
        assert sp_good.quality == "good"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-W", "error"]))
