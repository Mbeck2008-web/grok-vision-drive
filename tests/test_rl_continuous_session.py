"""Offline tests for ``python.rl.continuous_session``."""

from __future__ import annotations

import json
import os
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


def test_post_session_end_span_is_insufficient(tmp_path: Path) -> None:
    """Major fix + M31: span starting after last recorded frame is never marked ready."""
    rec = ContinuousSessionRecorder(tmp_path / "sess", session_id="s_post")
    for i in range(300):  # 0.0 .. 29.9 at 10 Hz
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=10.0, steer=0.0)
    # 29.90 has a frame inside the span -> ready
    seg_ok = rec.extract_hindsight_segment(
        ActionSpan(span_id="at_end", start_ts_s=29.90, end_ts_s=30.0, label="lane_drift_left", quality="bad")
    )
    assert not seg_ok.insufficient_runup
    # 29.95, 30.0, 31.0, 34.8 all start after last frame (29.9) -> insufficient!
    for start_t in (29.95, 30.0, 31.0, 34.8):
        sp = ActionSpan(span_id=f"after_{start_t}", start_ts_s=start_t, end_ts_s=start_t + 0.5, label="off_road_left", quality="critical")
        seg = rec.extract_hindsight_segment(sp)
        assert seg.insufficient_runup is True
        assert seg.insufficient_runup_reason == "event_after_session_end"
        assert len(seg.frames) == 0

    rec.add_span(ActionSpan(span_id="late_crit", start_ts_s=31.0, end_ts_s=31.5, label="off_road_left", quality="critical"))
    rec.export_hindsight_segments(tmp_path / "exp")
    idx = json.loads((tmp_path / "exp" / "hindsight_export_index.json").read_text(encoding="utf-8"))
    assert idx["ready_count"] == 0
    assert idx["insufficient_runup_count"] == 1
    ep = rec.build_episode_index()
    assert ep.hindsight_ready_count == 0
    assert ep.hindsight_insufficient_runup_count == 1
    rec.close()


def test_gap_before_pad_start_reports_gap_reason(tmp_path: Path) -> None:
    """Minor 2: gap 1.0 -> 19.0 before span at 25.0 reports recording_gap_truncated_runup."""
    rec = ContinuousSessionRecorder(tmp_path / "sess", session_id="s_gap_pre")
    for i in range(11):  # 0.0 .. 1.0
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=8.0, steer=0.0)
    for i in range(190, 270):  # 19.0 .. 26.9
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=8.0, steer=0.0)
    seg = rec.extract_hindsight_segment(
        ActionSpan(span_id="sp1", start_ts_s=25.0, end_ts_s=25.5, label="harsh_brake", quality="bad")
    )
    assert seg.insufficient_runup is True
    assert seg.insufficient_runup_reason == "recording_gap_truncated_runup"
    rec.close()


def test_recovery_handles_schema_invalid_tail_and_midfile_corruption(tmp_path: Path) -> None:
    """Minor 3 + Nit 8 + M03: schema-invalid tail truncated on disk; corrupt mid-file line preserves tail."""
    sess_dir = tmp_path / "sess"
    rec = ContinuousSessionRecorder(sess_dir, session_id="s_corrupt")
    for i in range(10):
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=5.0, steer=0.0)
    rec.add_span(ActionSpan(span_id="ok", start_ts_s=0.2, end_ts_s=0.5, label="lane_drift_left", quality="bad"))
    rec.close()

    chunk0 = sess_dir / "chunk_000000.jsonl"
    spans_f = sess_dir / "spans.jsonl"
    # Inject valid-JSON but schema-invalid tail in chunk and spans (Minor 3) + corrupt line in middle (Nit 8).
    lines = chunk0.read_text(encoding="utf-8").splitlines(keepends=True)
    # Put corrupt line at index 3, keep lines 3..9 after it, and add schema-invalid tail missing ts_s.
    chunk0.write_text(
        "".join(lines[:3]) + "{bad_mid_line\n" + "".join(lines[3:]) + '{"frame_index":99}\n',
        encoding="utf-8",
    )
    with open(spans_f, "a", encoding="utf-8") as fh:
        fh.write('{"span_id":"broken_no_end","start_ts_s":0.1}\n')

    reopened = ContinuousSessionRecorder(sess_dir, session_id="s_corrupt")
    # All 10 valid frames recovered (mid-file corrupt line skipped without dropping tail), bad tail truncated on disk!
    assert reopened.total_frames == 10
    assert len(reopened.spans) == 1
    # M03: verify torn tail was actually truncated on disk!
    disk_text = chunk0.read_text(encoding="utf-8")
    assert '"frame_index":99' not in disk_text
    assert '"broken_no_end"' not in spans_f.read_text(encoding="utf-8")
    reopened.close()


def test_missing_middle_chunk_rejected(tmp_path: Path) -> None:
    """Minor 4: deleting a middle chunk raises ValueError on reopen instead of silently duplicating indices."""
    sess_dir = tmp_path / "sess"
    rec = ContinuousSessionRecorder(
        sess_dir, session_id="s_hole", config=RecorderConfig(chunk_max_frames=10)
    )
    for i in range(30):
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=5.0, steer=0.0)
    rec.close()
    (sess_dir / "chunk_000001.jsonl").unlink()
    with pytest.raises(ValueError, match="missing chunk"):
        ContinuousSessionRecorder(sess_dir, session_id="s_hole", config=RecorderConfig(chunk_max_frames=10))


def test_export_sanitized_filename_collisions_stay_unique(tmp_path: Path) -> None:
    """Minor 5: span ids sanitizing to the same filename never overwrite each other."""
    rec = ContinuousSessionRecorder(tmp_path / "sess", session_id="s_collide")
    for i in range(250):
        rec.append_frame(ts_s=round(i * 0.1, 4), speed_mps=10.0, steer=0.0)
    for sid in ("a/b", "a_b", "a/b"):
        rec.add_span(ActionSpan(span_id=sid, start_ts_s=18.0, end_ts_s=19.0, label="lane_drift_left", quality="bad"))
    out = tmp_path / "exp"
    rec.export_hindsight_segments(out)
    seg_files = sorted(p.name for p in out.glob("segment_*.json"))
    assert len(seg_files) == 3
    idx = json.loads((out / "hindsight_export_index.json").read_text(encoding="utf-8"))
    assert idx["segment_count"] == 3
    assert len({s["filename"] for s in idx["segments"]}) == 3
    rec.close()


def test_strict_json_rejects_nan_metadata_and_session_id_mismatch(tmp_path: Path) -> None:
    """Nit 7 (allow_nan=False) + Nit 9 (session_id mismatch on reopen)."""
    sess_dir = tmp_path / "sess"
    rec = ContinuousSessionRecorder(sess_dir, session_id="orig_id")
    with pytest.raises(ValueError):
        rec.append_frame(ts_s=0.0, speed_mps=5.0, steer=0.0, metadata={"x": float("nan")})
    rec.append_frame(ts_s=0.0, speed_mps=5.0, steer=0.0, metadata={"x": 1.0})
    with pytest.raises(ValueError):
        rec.add_span(
            ActionSpan(span_id="nan_meta", start_ts_s=0.0, end_ts_s=0.0, label="x", quality="bad", metadata={"v": float("inf")})
        )
    rec.close()

    with pytest.raises(ValueError, match="session_id mismatch"):
        ContinuousSessionRecorder(sess_dir, session_id="other_id")


def test_mutant_killers_boundaries_and_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kills surviving mutants M02, M04, M05, M06, M10, M17, M18, M20, M21, M23, M24, M26, M28, M29, M30, M32, M33."""
    # M23: bool timestamp rejected on first frame
    rec_bool = ContinuousSessionRecorder(tmp_path / "s_bool", session_id="s_bool")
    with pytest.raises((TypeError, ValueError)):
        rec_bool.append_frame(ts_s=True, speed_mps=5.0, steer=0.0)  # type: ignore[arg-type]
    rec_bool.close()

    # M04 + M29: chunk_max_frames exact [100, 100, 50] and end_frame_index exact
    rec_f = ContinuousSessionRecorder(
        tmp_path / "s_frames", session_id="s_frames", config=RecorderConfig(chunk_max_frames=100, chunk_max_duration_s=999.0)
    )
    for i in range(250):
        rec_f.append_frame(ts_s=round(i * 0.1, 4), speed_mps=5.0, steer=0.0)
    rec_f.flush()
    assert [c.frame_count for c in rec_f.chunks] == [100, 100, 50]
    assert rec_f.chunks[0].start_frame_index == 0 and rec_f.chunks[0].end_frame_index == 99
    assert rec_f.chunks[1].start_frame_index == 100 and rec_f.chunks[1].end_frame_index == 199
    assert rec_f.chunks[2].start_frame_index == 200 and rec_f.chunks[2].end_frame_index == 249
    rec_f.close()

    # M05: chunk_max_duration_s boundary
    rec_d = ContinuousSessionRecorder(
        tmp_path / "s_dur", session_id="s_dur", config=RecorderConfig(chunk_max_frames=1000, chunk_max_duration_s=1.0)
    )
    for i in range(25):  # 0.0 .. 2.4 at 10 Hz
        rec_d.append_frame(ts_s=round(i * 0.1, 4), speed_mps=5.0, steer=0.0)
    rec_d.flush()
    assert [c.frame_count for c in rec_d.chunks] == [10, 10, 5]
    assert rec_d.chunks[0].end_ts_s == pytest.approx(0.9)
    rec_d.close()

    # M02 + M24: dt == max_gap_s -> 0 gaps; dt > max_gap_s -> 1 gap reflected in episode index
    rec_g = ContinuousSessionRecorder(
        tmp_path / "s_gap", session_id="s_gap", config=RecorderConfig(max_gap_s=0.25)
    )
    rec_g.append_frame(ts_s=0.0, speed_mps=5.0, steer=0.0)
    rec_g.append_frame(ts_s=0.25, speed_mps=5.0, steer=0.0)  # exact boundary -> NOT a gap
    assert len(rec_g.gaps) == 0
    rec_g.append_frame(ts_s=0.60, speed_mps=5.0, steer=0.0)  # 0.35 > 0.25 -> 1 gap
    assert len(rec_g.gaps) == 1
    assert rec_g.build_episode_index().gap_count == 1
    rec_g.close()

    # M17 + M26 + M28: manifest written atomically on close; reopen rejects backwards ts_s
    replace_calls: list[tuple[str, str]] = []
    real_replace = os.replace
    def spy_replace(src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]) -> None:
        replace_calls.append((str(src_p), str(dst_p)))
        real_replace(src_p, dst_p)
    monkeypatch.setattr(os, "replace", spy_replace)

    sess_m = tmp_path / "s_man"
    rec_m = ContinuousSessionRecorder(sess_m, session_id="s_man")
    for i in range(30):
        rec_m.append_frame(ts_s=round(i * 0.1, 4), speed_mps=2.0 if i % 2 == 0 else 10.0, steer=0.0)
    rec_m.close()
    assert any(dst.endswith("session_manifest.json") for _, dst in replace_calls)
    manifest = json.loads((sess_m / "session_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_frames"] == 30

    reopened_m = ContinuousSessionRecorder(sess_m, session_id="s_man")
    with pytest.raises(ValueError):
        reopened_m.append_frame(ts_s=2.0, speed_mps=5.0, steer=0.0)  # backwards vs 2.9
    reopened_m.close()

    # M06, M10, M18, M20, M21, M30, M32, M33:
    rec_w = ContinuousSessionRecorder(
        tmp_path / "s_win", session_id="s_win", config=RecorderConfig(chunk_max_frames=50, max_gap_s=0.25)
    )
    # 0.0 .. 27.0 continuous (271 frames), then gap to 29.0..30.0
    for i in range(271):
        rec_w.append_frame(ts_s=round(i * 0.1, 4), speed_mps=2.0 if i % 2 == 0 else 10.0, steer=0.0)
    for i in range(290, 301):
        rec_w.append_frame(ts_s=round(i * 0.1, 4), speed_mps=6.0, steer=0.0)

    # Span 20.0..22.0 with pre=15.0, post=5.0 -> win_start=5.0, win_end=27.0
    seg = rec_w.extract_hindsight_segment(
        ActionSpan(span_id="w1", start_ts_s=20.0, end_ts_s=22.0, label="lane_drift_left", quality="bad"),
        min_pre_event_s=15.0,
        post_event_s=5.0,
    )
    assert not seg.insufficient_runup
    # M06: actual_pre measured from span.start_ts_s (20.0 - 5.0 == 15.0, NOT 17.0)
    assert seg.actual_pre_event_s == pytest.approx(15.0)
    # M32: actual_post measured from span.end_ts_s (27.0 - 22.0 == 5.0, NOT 7.0)
    assert seg.actual_post_event_s == pytest.approx(5.0)
    # M20: backward walk stops at win_start=5.0 (no extra 4.9 frame)
    assert seg.frames[0].ts_s == pytest.approx(5.0)
    # M18: window end inclusive (27.0 included)
    assert seg.frames[-1].ts_s == pytest.approx(27.0)
    # M30: mean_speed is ~6.0 (not max 10.0)
    assert 5.5 <= seg.mean_speed_mps <= 6.5
    # M33: chunk_ids narrowed (chunk 0 covers 0.0..4.9 -> NOT included!)
    assert 0 not in seg.chunk_ids

    # M10: post-event gap at 27.0 -> 29.0 must NOT be stitched across even with post_event_s=10.0
    seg_post_gap = rec_w.extract_hindsight_segment(
        ActionSpan(span_id="w2", start_ts_s=20.0, end_ts_s=22.0, label="lane_drift_left", quality="bad"),
        min_pre_event_s=15.0,
        post_event_s=10.0,
    )
    assert seg_post_gap.frames[-1].ts_s == pytest.approx(27.0)

    # M21: eps tolerance is 1e-6 (not 1.0): 14.5s pre-event with req=15.0s is insufficient!
    seg_short = rec_w.extract_hindsight_segment(
        ActionSpan(span_id="w3", start_ts_s=14.5, end_ts_s=15.0, label="lane_drift_left", quality="bad"),
        min_pre_event_s=15.0,
        post_event_s=2.0,
    )
    assert seg_short.insufficient_runup is True
    rec_w.close()
