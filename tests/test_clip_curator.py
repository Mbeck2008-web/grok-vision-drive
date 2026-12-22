"""Spec-derived offline + real-clip tests for python.tools.clip_curator."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.tools.clip_curator import (
    BYTES_PER_GB,
    CANONICAL_8_CAMS,
    ClipScore,
    ScoringWeights,
    discover_clip_dirs,
    format_plan_text,
    main as cli_main,
    measure_dir_bytes,
    _portfolio_objective,
    plan_box_cache_rotation,
    score_clip_dir,
)

REAL_CLIP_000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
REAL_CLIP_015 = Path("/workspace/rv-preview/v2src/clip015")


def _make_synthetic_clip(
    root: Path,
    *,
    cams: dict[str, int] | None = None,
    rows: list[dict] | None = None,
    tags: dict | None = None,
    write_cameras_json: bool = True,
    write_state_jsonl: bool = True,
    raw_lines_extra: list[str] | None = None,
    sharded: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if write_cameras_json:
        (root / "cameras.json").write_text(json.dumps({"cameras": {}}), encoding="utf-8")
    if tags is not None:
        (root / "clip_tags.json").write_text(json.dumps(tags), encoding="utf-8")
    if cams is not None:
        for cam, cnt in cams.items():
            cdir = root / "raw" / cam / ("000" if sharded else "")
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(cnt):
                (cdir / f"{i:06d}.png").write_bytes(b"PNG" + bytes([i % 256]) * 16)
    if write_state_jsonl:
        lines = [json.dumps(r) for r in (rows or [])]
        if raw_lines_extra:
            lines.extend(raw_lines_extra)
        (root / "state.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return root


def _make_clip_score(
    clip_id: str,
    *,
    disk_gb: float,
    quality_score: float,
    map_name: str = "west_coast_usa",
    edge_case: str = "lane_keep",
    speed_bins: dict[str, float] | None = None,
    left_turn_frac: float = 0.0,
    right_turn_frac: float = 0.0,
    sharp_turn_frac: float = 0.0,
    traffic_frame_frac: float = 0.0,
    max_traffic_count: int = 0,
    stopped_car_present: bool = False,
    tunnel_overpass_present: bool = False,
    has_all_8_cams: bool = True,
    valid: bool = True,
) -> ClipScore:
    disk_bytes = int(round(disk_gb * BYTES_PER_GB))
    return ClipScore(
        clip_id=clip_id,
        path=f"/fake/{clip_id}",
        valid=valid,
        invalid_reasons=() if valid else ("missing_state_jsonl",),
        disk_bytes=disk_bytes,
        disk_gb=round(disk_bytes / BYTES_PER_GB, 4),
        map_name=map_name,
        edge_case=edge_case,
        duration_s=45.0,
        frame_rows=200,
        malformed_rows=0,
        present_cams=CANONICAL_8_CAMS if has_all_8_cams else CANONICAL_8_CAMS[:6],
        missing_cams=() if has_all_8_cams else CANONICAL_8_CAMS[6:],
        cam_frame_counts={c: (200 if (has_all_8_cams or i < 6) else 0) for i, c in enumerate(CANONICAL_8_CAMS)},
        has_all_8_cams=has_all_8_cams,
        has_cameras_json=True,
        has_state_jsonl=valid,
        has_gt_jsonl=False,
        has_depth=False,
        has_sem=False,
        speed_bins=speed_bins or {"stopped": 0.0, "low": 0.0, "mid": 0.5, "high": 0.5},
        speed_min_mps=8.0,
        speed_median_mps=15.0,
        speed_max_mps=22.0,
        left_turn_frac=left_turn_frac,
        right_turn_frac=right_turn_frac,
        sharp_turn_frac=sharp_turn_frac,
        max_abs_yaw_rate=0.3 if sharp_turn_frac > 0 else 0.05,
        traffic_frame_frac=traffic_frame_frac,
        max_traffic_count=max_traffic_count,
        stopped_car_frames=10 if stopped_car_present else 0,
        stopped_car_present=stopped_car_present,
        elevation_span_m=15.0 if tunnel_overpass_present else 1.0,
        max_abs_grade=0.06 if tunnel_overpass_present else 0.005,
        tunnel_overpass_signals=("tag:tunnel",) if tunnel_overpass_present else (),
        tunnel_overpass_present=tunnel_overpass_present,
        cam_completeness_score=1.0 if has_all_8_cams else 0.525,
        speed_coverage_score=quality_score,
        turn_diversity_score=quality_score,
        traffic_score=quality_score,
        tunnel_overpass_score=1.0 if tunnel_overpass_present else 0.0,
        quality_score=quality_score,
    )


def test_cam_completeness_and_layout() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rows = [{"i": i, "t": i * 0.2, "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, float(i), 0.0]}} for i in range(10)]

        # 1) All 8 cameras balanced -> 1.0
        c_full = _make_synthetic_clip(
            tmp / "full8",
            cams={c: 10 for c in CANONICAL_8_CAMS},
            rows=rows,
            sharded=True,
        )
        # Drop a non-frame file in raw/main to verify extension filter.
        (c_full / "raw" / "main" / "notes.txt").write_text("ignore", encoding="utf-8")
        s_full = score_clip_dir(c_full)
        assert s_full.valid is True
        assert s_full.has_all_8_cams is True
        assert s_full.missing_cams == ()
        assert s_full.cam_frame_counts["main"] == 10
        assert abs(s_full.cam_completeness_score - 1.0) < 1e-6

        # 2) All 8 cameras unbalanced (10 vs 2) -> 0.70 + 0.30 * 0.20 = 0.76
        unbal = {c: (10 if i < 3 else 2) for i, c in enumerate(CANONICAL_8_CAMS)}
        c_unbal = _make_synthetic_clip(tmp / "unbal8", cams=unbal, rows=rows, sharded=False)
        s_unbal = score_clip_dir(c_unbal)
        assert s_unbal.has_all_8_cams is True
        assert abs(s_unbal.cam_completeness_score - 0.76) < 1e-4

        # 3) Missing 2 cameras -> 0.70 * (6/8) = 0.525, balance_ratio = 0.0
        part = {c: 10 for c in CANONICAL_8_CAMS[:6]}
        c_part = _make_synthetic_clip(tmp / "part6", cams=part, rows=rows)
        s_part = score_clip_dir(c_part)
        assert s_part.has_all_8_cams is False
        assert s_part.missing_cams == ("repeatR", "rear")
        assert abs(s_part.cam_completeness_score - 0.525) < 1e-4


def test_speed_and_turn_scoring() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cams = {c: 5 for c in CANONICAL_8_CAMS}

        # Rich speed (all 4 regimes) + balanced left/right + sharp turns
        rich_rows = []
        speeds = [0.2] * 5 + [4.0] * 5 + [12.0] * 5 + [22.0] * 5
        yaws = [0.35, 0.20, 0.12, 0.0, -0.12, -0.20, -0.35, 0.0, 0.30, -0.30] * 2
        for i, (sp, yr) in enumerate(zip(speeds, yaws)):
            rich_rows.append({"i": i, "t": i * 0.2, "ego": {"speed_mps": sp, "yaw_rate": yr, "pos": [0.0, float(i * 2), 0.0]}})
        s_rich = score_clip_dir(_make_synthetic_clip(tmp / "rich", cams=cams, rows=rich_rows))
        assert s_rich.speed_coverage_score > 0.95
        assert s_rich.turn_diversity_score > 0.90
        assert s_rich.left_turn_frac > 0.2 and s_rich.right_turn_frac > 0.2 and s_rich.sharp_turn_frac > 0.2

        # Flat single speed + straight-only -> low speed score, zero turn score
        flat_rows = [
            {"i": i, "t": i * 0.2, "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, float(i), 0.0]}}
            for i in range(20)
        ]
        s_flat = score_clip_dir(_make_synthetic_clip(tmp / "flat", cams=cams, rows=flat_rows))
        assert s_flat.speed_coverage_score < 0.25
        assert s_flat.turn_diversity_score == 0.0

        # Left-only turns must score strictly below balanced left+right turns
        left_only_rows = [
            {"i": i, "t": i * 0.2, "ego": {"vel": [0.0, 10.0, 0.0], "yaw_rate": 0.30, "pos": [0.0, float(i), 0.0]}}
            for i in range(20)
        ]
        s_left = score_clip_dir(_make_synthetic_clip(tmp / "left_only", cams=cams, rows=left_only_rows))
        assert s_left.speed_median_mps == 10.0  # vel fallback worked
        assert s_left.left_turn_frac == 1.0 and s_left.right_turn_frac == 0.0
        assert 0.0 < s_left.turn_diversity_score < s_rich.turn_diversity_score

        # Steer-angle fallback when yaw_rate is missing
        steer_rows = [
            {
                "i": i,
                "t": i * 0.2,
                "ego": {"speed_mps": 8.0, "pos": [0.0, float(i), 0.0]},
                "wheel": {"steer_angle_deg": -55.0 if i % 2 == 0 else 55.0},
            }
            for i in range(20)
        ]
        s_steer = score_clip_dir(_make_synthetic_clip(tmp / "steer_fb", cams=cams, rows=steer_rows))
        assert s_steer.turn_diversity_score > 0.70


def test_traffic_stopped_car_and_tunnel_overpass() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cams = {c: 4 for c in CANONICAL_8_CAMS}

        # Nearby stopped car (20m away, 0.2 m/s) + explicit tunnel tag -> high traffic & tunnel=1.0
        rows_near = [
            {
                "i": i,
                "t": i * 0.2,
                "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, float(i * 2), 0.0]},
                "traffic": [
                    {"id": 1, "pos": [0.0, float(i * 2 + 20.0), 0.0], "vel": [0.0, 0.2, 0.0]},
                    {"id": 2, "pos": [3.5, float(i * 2 + 12.0), 0.0], "vel": [0.0, 11.0, 0.0]},
                ],
                "road": {"is_tunnel": True},
            }
            for i in range(10)
        ]
        s_near = score_clip_dir(
            _make_synthetic_clip(tmp / "clip_tunnel_stop", cams=cams, rows=rows_near, tags={"map": "italy", "edge_case": "stopped_car"})
        )
        assert s_near.stopped_car_present is True
        assert s_near.stopped_car_frames == 10
        assert s_near.traffic_score >= 0.80
        assert s_near.tunnel_overpass_present is True
        assert s_near.tunnel_overpass_score == 1.0
        assert any("tunnel" in sig for sig in s_near.tunnel_overpass_signals)

        # Far-away stopped car (150m away) must NOT count as stopped_car_present
        rows_far = [
            {
                "i": i,
                "t": i * 0.2,
                "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, float(i * 2), 0.0]},
                "traffic": [{"id": 1, "pos": [0.0, float(i * 2 + 150.0), 0.0], "vel": [0.0, 0.0, 0.0]}],
            }
            for i in range(10)
        ]
        s_far = score_clip_dir(_make_synthetic_clip(tmp / "clip_far", cams=cams, rows=rows_far))
        assert s_far.stopped_car_present is False
        assert s_far.stopped_car_frames == 0
        assert s_far.traffic_score < s_near.traffic_score

        # Elevation ramp proxy (z climbs 12m over 150m, grade 0.08) -> present=True, score in (0, 0.75]
        rows_ramp = [
            {
                "i": i,
                "t": i * 0.2,
                "ego": {"speed_mps": 15.0, "yaw_rate": 0.0, "pos": [0.0, float(i * 10.0), float(i * 0.8)]},
            }
            for i in range(16)
        ]
        s_ramp = score_clip_dir(_make_synthetic_clip(tmp / "clip_ramp", cams=cams, rows=rows_ramp))
        assert s_ramp.tunnel_overpass_present is True
        assert 0.30 < s_ramp.tunnel_overpass_score <= 0.75
        assert s_ramp.elevation_span_m >= 11.5
        assert s_ramp.max_abs_grade >= 0.075

        # Flat clip with no tags -> tunnel_overpass_present=False, score=0.0
        rows_flat = [
            {"i": i, "t": i * 0.2, "ego": {"speed_mps": 12.0, "yaw_rate": 0.0, "pos": [0.0, float(i * 5.0), 10.0]}}
            for i in range(10)
        ]
        s_flat = score_clip_dir(_make_synthetic_clip(tmp / "clip_flat", cams=cams, rows=rows_flat))
        assert s_flat.tunnel_overpass_present is False
        assert s_flat.tunnel_overpass_score == 0.0


def test_malformed_missing_and_validation() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Missing directory
        s_miss = score_clip_dir(tmp / "does_not_exist")
        assert s_miss.valid is False
        assert "missing_clip_dir" in s_miss.invalid_reasons
        assert s_miss.quality_score == 0.0

        # Malformed JSONL lines + NaN/Inf values skipped safely
        c_corrupt = _make_synthetic_clip(
            tmp / "corrupt_rows",
            cams={c: 3 for c in CANONICAL_8_CAMS},
            rows=[
                {"i": 0, "t": 0.0, "ego": {"speed_mps": float("nan"), "yaw_rate": float("inf"), "pos": [0.0, 0.0, 0.0]}},
                {"i": 1, "t": 0.2, "ego": {"speed_mps": 12.0, "yaw_rate": 0.1, "pos": [0.0, 2.0, 0.0]}},
            ],
            raw_lines_extra=["{not valid json", "12345", ""],
        )
        s_corrupt = score_clip_dir(c_corrupt)
        assert s_corrupt.valid is True
        assert s_corrupt.malformed_rows == 2
        assert s_corrupt.frame_rows == 2
        assert np.isfinite(s_corrupt.quality_score)

        # Missing cameras.json -> valid=False and quality penalized (0.25x)
        c_nocam = _make_synthetic_clip(
            tmp / "no_cam_json",
            cams={c: 3 for c in CANONICAL_8_CAMS},
            rows=[{"i": 0, "t": 0.0, "ego": {"speed_mps": 12.0, "yaw_rate": 0.0, "pos": [0.0, 0.0, 0.0]}}],
            write_cameras_json=False,
        )
        s_nocam = score_clip_dir(c_nocam)
        assert s_nocam.valid is False
        assert "missing_cameras_json" in s_nocam.invalid_reasons
        assert s_nocam.quality_score <= 0.25

        # Invalid weights & planner arguments raise ValueError
        for bad_kw in ({"cam_completeness": -0.1}, {"cam_completeness": float("nan")}, {"cam_completeness": True}):
            try:
                ScoringWeights(**bad_kw)  # type: ignore[arg-type]
                raise AssertionError(f"expected ValueError for {bad_kw}")
            except ValueError:
                pass
        try:
            ScoringWeights(0, 0, 0, 0, 0)
            raise AssertionError("expected ValueError for all-zero weights")
        except ValueError:
            pass
        for bad_budget in (-1.0, float("nan"), float("inf"), True):
            try:
                plan_box_cache_rotation([], budget_gb=bad_budget)  # type: ignore[arg-type]
                raise AssertionError(f"expected ValueError for budget={bad_budget}")
            except ValueError:
                pass
        for bad_div in (-0.1, 1.1, float("nan")):
            try:
                plan_box_cache_rotation([], budget_gb=1.0, diversity_weight=bad_div)
                raise AssertionError(f"expected ValueError for diversity_weight={bad_div}")
            except ValueError:
                pass


def test_rotation_planner_diversity_budget_and_determinism() -> None:
    # 3 identical highway clones (0.80 quality, 1.0 GiB each) + 1 diverse urban stopped-car tunnel clip (0.72 quality, 1.0 GiB)
    hw1 = _make_clip_score("hw_1", disk_gb=1.0, quality_score=0.80, map_name="west_coast_usa", edge_case="highway")
    hw2 = _make_clip_score("hw_2", disk_gb=1.0, quality_score=0.80, map_name="west_coast_usa", edge_case="highway")
    hw3 = _make_clip_score("hw_3", disk_gb=1.0, quality_score=0.80, map_name="west_coast_usa", edge_case="highway")
    urb = _make_clip_score(
        "urban_stop_tunnel",
        disk_gb=1.0,
        quality_score=0.72,
        map_name="italy",
        edge_case="stopped_car",
        speed_bins={"stopped": 0.3, "low": 0.4, "mid": 0.3, "high": 0.0},
        left_turn_frac=0.2,
        right_turn_frac=0.2,
        sharp_turn_frac=0.1,
        traffic_frame_frac=0.5,
        max_traffic_count=4,
        stopped_car_present=True,
        tunnel_overpass_present=True,
    )
    bad = _make_clip_score("invalid_x", disk_gb=0.2, quality_score=0.1, valid=False)
    inc = _make_clip_score("inc_6cam", disk_gb=0.2, quality_score=0.95, has_all_8_cams=False)

    plan = plan_box_cache_rotation(
        [hw1, hw2, hw3, urb, bad, inc],
        budget_gb=2.05,
        cached_clip_ids={"hw_1", "hw_2"},
        diversity_weight=0.45,
        require_8cam=True,
    )
    assert plan.dry_run is True
    assert plan.total_selected_bytes <= plan.budget_bytes
    sel = set(plan.selected_clip_ids())
    # Must pick urban_stop_tunnel + 1 highway clone (NOT two highway clones!)
    assert "urban_stop_tunnel" in sel
    assert len(sel) == 2
    assert "inc_6cam" not in sel and "invalid_x" not in sel
    assert len(plan.keep_on_box) == 1
    assert len(plan.sync_to_box) == 1 and plan.sync_to_box[0].clip_id == "urban_stop_tunnel"
    assert len(plan.evict_from_box) == 1
    assert plan.coverage_summary["has_stopped_car"] is True
    assert plan.coverage_summary["has_tunnel_overpass"] is True

    # Determinism: reversed candidate order yields identical JSON!
    plan_rev = plan_box_cache_rotation(
        [inc, bad, urb, hw3, hw2, hw1],
        budget_gb=2.05,
        cached_clip_ids={"hw_1", "hw_2"},
        diversity_weight=0.45,
        require_8cam=True,
    )
    assert plan.to_json() == plan_rev.to_json()

    # Single-best knapsack guard: one big high-value clip beats a tiny low-value clip
    tiny = _make_clip_score("tiny_dense", disk_gb=0.05, quality_score=0.60, map_name="gridmap_v2", edge_case="lane_keep", has_all_8_cams=True)
    big = _make_clip_score(
        "big_rich",
        disk_gb=0.98,
        quality_score=0.95,
        map_name="italy",
        edge_case="cut_in",
        speed_bins={"stopped": 0.2, "low": 0.3, "mid": 0.3, "high": 0.2},
        left_turn_frac=0.2,
        right_turn_frac=0.2,
        sharp_turn_frac=0.1,
        traffic_frame_frac=0.8,
        max_traffic_count=6,
        stopped_car_present=True,
        tunnel_overpass_present=True,
    )
    plan_k = plan_box_cache_rotation([tiny, big], budget_gb=1.0, diversity_weight=0.35)
    assert plan_k.selected_clip_ids() == ("big_rich",)

    # Pinned clip kept first even with lower quality
    plan_pin = plan_box_cache_rotation([hw1, urb], budget_gb=1.05, pinned_clip_ids={"hw_1"}, cached_clip_ids={"hw_1"})
    assert plan_pin.selected_clip_ids() == ("hw_1",)
    assert plan_pin.keep_on_box[0].reason == "pinned_on_box"


def test_readonly_and_isolation_ast_audit() -> None:
    src_path = REPO_ROOT / "python" / "tools" / "clip_curator.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_modules = {"torch", "cv2", "beamngpy", "shutil"}
    forbidden_attrs = {"remove", "unlink", "rmdir", "rmtree", "move", "rename", "replace", "write_text", "write_bytes", "mkdir"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden_modules, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in forbidden_modules, f"forbidden import: {node.module}"
            assert not node.module.startswith("python.control"), f"safety import: {node.module}"
            assert not node.module.startswith("python.runtime"), f"runtime import: {node.module}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"forbidden write/delete attr: .{node.attr}"

    # Verify running CLI on a temp clip directory never modifies any files.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cdir = _make_synthetic_clip(
            tmp / "clip_ro",
            cams={c: 2 for c in CANONICAL_8_CAMS},
            rows=[{"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, 0.0, 0.0]}}],
        )
        before = sorted((str(p.relative_to(cdir)), p.stat().st_size) for p in cdir.rglob("*") if p.is_file())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main([str(cdir), "--budget-gb", "0.0", "--cached", "clip_ro", "--format", "json"])
        parsed = json.loads(buf.getvalue())
        assert parsed["plan"]["dry_run"] is True
        assert rc == 0
        after = sorted((str(p.relative_to(cdir)), p.stat().st_size) for p in cdir.rglob("*") if p.is_file())
        assert before == after


def test_real_clips_readonly() -> None:
    require_real = "--require-real-clips" in sys.argv
    if not (REAL_CLIP_000.is_dir() and REAL_CLIP_015.is_dir()):
        if require_real:
            raise AssertionError("required real clips not found on disk")
        return

    found = discover_clip_dirs([REAL_CLIP_000, REAL_CLIP_015])
    assert len(found) == 2

    s0 = score_clip_dir(REAL_CLIP_000)
    s15 = score_clip_dir(REAL_CLIP_015)

    assert s0.valid is True and s15.valid is True
    assert s0.has_all_8_cams is True and s15.has_all_8_cams is True
    assert s0.disk_bytes > 400_000_000 and s15.disk_bytes > 200_000_000
    assert s0.map_name == "west_coast_usa" and s15.map_name == "west_coast_usa"
    assert s0.has_gt_jsonl is True and s0.has_depth is True and s0.has_sem is True
    assert s15.has_gt_jsonl is False
    # clip015 has 6 traffic vehicles + stopped car; clip_000 has 0 traffic
    assert s15.max_traffic_count >= 6
    assert s15.traffic_score > s0.traffic_score
    assert s15.stopped_car_present is True
    # clip_000 has sharper yaw rates and slower urban/low speeds
    assert s0.max_abs_yaw_rate > s15.max_abs_yaw_rate
    assert s0.elevation_span_m >= 10.0 and s15.elevation_span_m >= 10.0

    # Budget 1.0 GiB fits both; budget 0.4 GiB fits clip015 only and dry-run evicts clip_000
    p_both = plan_box_cache_rotation([s0, s15], budget_gb=1.0, cached_clip_ids={s0.clip_id})
    assert p_both.dry_run is True
    assert set(p_both.selected_clip_ids()) == {s0.clip_id, s15.clip_id}
    assert p_both.total_selected_bytes <= p_both.budget_bytes

    p_tight = plan_box_cache_rotation([s0, s15], budget_gb=0.4, cached_clip_ids={s0.clip_id})
    assert p_tight.selected_clip_ids() == (s15.clip_id,)
    assert len(p_tight.evict_from_box) == 1 and p_tight.evict_from_box[0].clip_id == s0.clip_id
    txt = format_plan_text(p_tight)
    txt.encode("cp1252")  # Windows console safe



# ---------------------------------------------------------------------------
# R2 regression tests (Skeptic 2 R1 verdict: 2 Major, 8 code Minors, 13 mutants)
# ---------------------------------------------------------------------------

import dataclasses
import os
import subprocess
import warnings


def _r2_rows(n: int = 5, **ego_kw) -> list[dict]:
    base = {"speed_mps": 10.0, "yaw_rate": 0.0}
    base.update(ego_kw)
    return [{"i": i, "t": i * 0.2, "ego": dict(base, pos=[0.0, float(i * 2), 0.0])} for i in range(n)]


def _r2_clip(root: Path, rows: list[dict] | None = None, **kw) -> Path:
    kw.setdefault("cams", {c: 3 for c in CANONICAL_8_CAMS})
    return _make_synthetic_clip(root, rows=_r2_rows() if rows is None else rows, **kw)


def _assert_strict_json_finite(obj) -> None:
    json.dumps(obj, allow_nan=False)

    def walk(o, where=""):
        if isinstance(o, float):
            assert math.isfinite(o), f"non-finite float at {where}: {o}"
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{where}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{where}[{i}]")
        elif isinstance(o, str):
            low = o.lower()
            assert "inf" not in low and "nan" not in low, f"non-finite text at {where}: {o}"

    walk(obj)


def _cli(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "python.tools.clip_curator", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        env=env,
        timeout=120,
    )


def test_r2_extreme_finite_values_stay_finite_strict_json() -> None:
    with tempfile.TemporaryDirectory() as td, warnings.catch_warnings():
        warnings.simplefilter("error")
        tmp = Path(td)
        # P1: ego.vel hypot overflow
        c1 = _r2_clip(tmp / "p1", rows=[
            {"i": 0, "t": 0.0, "ego": {"vel": [1.5e308, 1.5e308, 0.0], "pos": [0.0, 0.0, 0.0]}},
            {"i": 1, "t": 0.2, "ego": {"speed_mps": 10.0, "pos": [0.0, 2.0, 0.0]}},
        ])
        s1 = score_clip_dir(c1)
        _assert_strict_json_finite(s1.to_dict())
        assert s1.speed_max_mps >= 1e308  # scaled hypot keeps the huge but finite speed

        # P2: z span -1e308 .. +1e308
        c2 = _r2_clip(tmp / "p2", rows=[
            {"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 0.0, -1e308]}},
            {"i": 1, "t": 0.2, "ego": {"speed_mps": 10.0, "pos": [0.0, 10.0, 1e308]}},
        ])
        s2 = score_clip_dir(c2)
        _assert_strict_json_finite(s2.to_dict())
        assert s2.elevation_span_m > 1e308 and s2.tunnel_overpass_present is True

        # P3: accumulated |dz| overflow
        c3 = _r2_clip(tmp / "p3", rows=[
            {"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 0.0, 0.0]}},
            {"i": 1, "t": 0.2, "ego": {"speed_mps": 10.0, "pos": [0.0, 2.0, 1e308]}},
            {"i": 2, "t": 0.4, "ego": {"speed_mps": 10.0, "pos": [0.0, 4.0, 0.0]}},
            {"i": 3, "t": 0.6, "ego": {"speed_mps": 10.0, "pos": [0.0, 6.0, 1e308]}},
        ])
        s3 = score_clip_dir(c3)
        _assert_strict_json_finite(s3.to_dict())

        # xy overflow, extreme yaw, extreme sim_t span, extreme traffic vel
        c4 = _r2_clip(tmp / "p4", rows=[
            {"i": 0, "t": -1e308, "ego": {"speed_mps": 10.0, "yaw_rate": 1e308, "pos": [-1e308, -1e308, 0.0]},
             "traffic": [{"pos": [1e308, 1e308, 0.0], "vel": [1e308, 1e308, 0.0]}]},
            {"i": 1, "t": 1e308, "ego": {"speed_mps": 1e308, "yaw_rate": -1e308, "pos": [1e308, 1e308, 5.0]}},
        ])
        s4 = score_clip_dir(c4)
        _assert_strict_json_finite(s4.to_dict())

        plan = plan_box_cache_rotation([s1, s2, s3, s4], budget_gb=10.0)
        _assert_strict_json_finite(plan.to_dict())
        plan.to_json()

        # P14: CLI --format json on extreme clips is strict RFC 8259 JSON
        for c in (c1, c2, c3, c4):
            proc = _cli([str(c), "--format", "json"])
            assert proc.returncode == 0, proc.stderr
            out = proc.stdout.decode("utf-8")
            assert "Infinity" not in out and "NaN" not in out
            json.loads(out, parse_constant=lambda x: (_ for _ in ()).throw(AssertionError(x)))


def test_r2_duplicate_clip_id_dedup_is_input_order_invariant() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a = score_clip_dir(_r2_clip(tmp / "A" / "dup", rows=[{"ego": {"speed_mps": 10.0, "pos": [0, 0, 0]}}]))
        b = score_clip_dir(_r2_clip(
            tmp / "B" / "dup",
            rows=[{"ego": {"speed_mps": 20.0, "yaw_rate": 0.5, "pos": [0, 0, 0]}}],
            tags={"edge_case": "tunnel"},
        ))
        assert a.clip_id == b.clip_id == "dup" and a.path != b.path
        other = _make_clip_score("other", disk_gb=0.1, quality_score=0.5)
        for orders in (
            ([a, b], [b, a]),
            ([a, other, b], [b, other, a], [other, b, a], [b, a, other]),
        ):
            ref = plan_box_cache_rotation(orders[0], budget_gb=1.0).to_json()
            for order in orders[1:]:
                js = plan_box_cache_rotation(order, budget_gb=1.0).to_json()
                assert js == ref, f"plan depends on input order for {order}"
        kept_paths = {e.path for e in plan_box_cache_rotation([b, a], budget_gb=1.0).sync_to_box}
        assert kept_paths == {min(a.path, b.path)}


def test_r2_weights_overflow_normalized_by_scaling() -> None:
    w = ScoringWeights(1e308, 1e308, 0.0, 0.0, 0.0)
    norm = w.normalized()
    assert all(math.isfinite(v) for v in norm)
    assert abs(sum(norm) - 1.0) < 1e-12
    assert abs(norm[0] - 0.5) < 1e-12 and abs(norm[1] - 0.5) < 1e-12
    w2 = ScoringWeights(1e308, 5e307, 0.0, 0.0, 0.0).normalized()
    assert abs(w2[0] - 2.0 / 3.0) < 1e-12
    # default weights unchanged by scaling
    d = ScoringWeights().normalized()
    assert all(abs(x - y) < 1e-12 for x, y in zip(d, (0.25, 0.20, 0.20, 0.20, 0.15)))
    with tempfile.TemporaryDirectory() as td:
        c = _r2_clip(Path(td) / "w")
        q = score_clip_dir(c, weights=w).quality_score
        assert q > 0.0 and math.isfinite(q)


def test_r2_budget_overflow_raises_value_error() -> None:
    for bad in (1e308, 1.7e308, sys.float_info.max):
        try:
            plan_box_cache_rotation([], budget_gb=bad)
            raise AssertionError(f"expected ValueError for budget_gb={bad}")
        except ValueError:
            pass
    # large but representable budget still works
    assert plan_box_cache_rotation([], budget_gb=1e9).budget_bytes == int(round(1e9 * BYTES_PER_GB))


def test_r2_cli_bad_args_exit_2_without_traceback() -> None:
    with tempfile.TemporaryDirectory() as td:
        c = _r2_clip(Path(td) / "clip")
        for args in (
            ["--budget-gb", "-1"],
            ["--budget-gb", "nan"],
            ["--budget-gb", "inf"],
            ["--budget-gb", "1e308"],
            ["--diversity-weight", "2.0"],
            ["--diversity-weight", "nan"],
        ):
            proc = _cli([str(c), *args])
            err = proc.stderr.decode("utf-8", "replace")
            assert proc.returncode == 2, (args, proc.returncode, err)
            assert "error:" in err and "Traceback" not in err, (args, err)


def test_r2_utf8_bom_files_are_read() -> None:
    bom = b"\xef\xbb\xbf"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c = _r2_clip(tmp / "bom")
        (c / "state.jsonl").write_bytes(
            bom
            + b'{"i":0,"t":0.0,"ego":{"speed_mps":10.0,"pos":[0,0,0]}}\n'
            + b'{"i":1,"t":0.2,"ego":{"speed_mps":12.0,"pos":[0,2,0]}}\n'
        )
        (c / "clip_tags.json").write_bytes(
            bom + b'{"map":"italy","edge_case":"tunnel","traffic_placed":3,"duration_s":20.0}'
        )
        s = score_clip_dir(c)
        assert s.frame_rows == 2 and s.malformed_rows == 0
        assert s.map_name == "italy" and s.edge_case == "tunnel"
        assert s.max_traffic_count == 3 and s.duration_s == 20.0

        c2 = _r2_clip(tmp / "bom_collect", tags={"duration_s": -1.0})
        (c2 / "collect.json").write_bytes(bom + b'{"done_s": 33.0}')
        assert score_clip_dir(c2).duration_s == 33.0


def test_r2_negative_traffic_speed_not_stopped() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        neg = _r2_clip(tmp / "neg", rows=[
            {"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 0.0, 0.0]},
             "traffic": [{"id": 1, "speed_mps": -5.0, "pos": [0.0, 10.0, 0.0]}]},
        ])
        s = score_clip_dir(neg)
        assert s.stopped_car_frames == 0 and s.stopped_car_present is False
        zero = _r2_clip(tmp / "zero", rows=[
            {"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 0.0, 0.0]},
             "traffic": [{"id": 1, "speed_mps": 0.0, "pos": [0.0, 10.0, 0.0]}]},
        ])
        assert score_clip_dir(zero).stopped_car_present is True


def test_r2_negative_duration_ignored() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c = _r2_clip(tmp / "negdur", rows=[
            {"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 0.0, 0.0]}},
            {"i": 1, "t": 4.0, "ego": {"speed_mps": 10.0, "pos": [0.0, 2.0, 0.0]}},
        ], tags={"duration_s": -12.5})
        assert score_clip_dir(c).duration_s == 4.0  # recomputed from timestamps
        c2 = _r2_clip(tmp / "negdur2", tags={"duration_s": -12.5})
        (c2 / "collect.json").write_text(json.dumps({"done_s": 7.5}), encoding="utf-8")
        assert score_clip_dir(c2).duration_s == 7.5


def test_r2_text_output_cp1252_safe_for_unicode_clip_ids() -> None:
    with tempfile.TemporaryDirectory() as td:
        u = _r2_clip(Path(td) / "clip_\u00e9\u2192\u2603")
        for fmt in ("text", "json"):
            proc = _cli([str(u), "--format", fmt], {"PYTHONIOENCODING": "cp1252"})
            assert proc.returncode == 0, proc.stderr.decode("cp1252", "replace")
            proc.stdout.decode("cp1252")
        s = dataclasses.replace(score_clip_dir(u), clip_id="id_\u2192_\U0001f697")
        txt = format_plan_text(plan_box_cache_rotation([s], budget_gb=1.0))
        txt.encode("cp1252")
        assert "id_" in txt


def test_r2_cli_missing_root_exits_2() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c = _r2_clip(tmp / "ok")
        proc = _cli([str(tmp / "does_not_exist")])
        assert proc.returncode == 2
        assert b"root does not exist" in proc.stderr
        proc = _cli([str(c), str(tmp / "typo_root")])
        assert proc.returncode == 2
        f = tmp / "a_file"
        f.write_text("x", encoding="utf-8")
        assert _cli([str(f)]).returncode == 2
        assert _cli([str(c)]).returncode == 0


def test_r2_mutants_disk_speed_turn_traffic() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # M05: symlinked subdirectory contents are not counted
        c = _r2_clip(tmp / "m05")
        ext = tmp / "external"
        ext.mkdir()
        (ext / "big.bin").write_bytes(b"Z" * 100000)
        base_bytes = measure_dir_bytes(c)
        os.symlink(str(ext), str(c / "ext_dir_link"))
        assert measure_dir_bytes(c) < base_bytes + 100000
        assert measure_dir_bytes(c) - base_bytes < 1000

        # M08: 2 frames in a regime out of 100 < min_frames (3) -> regime not covered
        sp = [10.0] * 98 + [20.0] * 2
        rows = [{"i": i, "t": i * 0.2, "ego": {"speed_mps": v, "yaw_rate": 0.0, "pos": [0.0, float(i), 0.0]}} for i, v in enumerate(sp)]
        s_two = score_clip_dir(_r2_clip(tmp / "m08a", rows=rows))
        sp3 = [10.0] * 97 + [20.0] * 3
        rows3 = [{"i": i, "t": i * 0.2, "ego": {"speed_mps": v, "yaw_rate": 0.0, "pos": [0.0, float(i), 0.0]}} for i, v in enumerate(sp3)]
        s_three = score_clip_dir(_r2_clip(tmp / "m08b", rows=rows3))
        assert s_two.speed_coverage_score < 0.2
        assert s_three.speed_coverage_score > s_two.speed_coverage_score + 0.1

        # M10: curvature-only sharp turns (|yaw_rate|=0.1 < 0.25, speed 2 -> curv 0.05)
        rows = [{"i": i, "ego": {"speed_mps": 2.0, "yaw_rate": (0.1 if i % 2 else -0.1), "pos": [0.0, float(i), 0.0]}} for i in range(20)]
        s = score_clip_dir(_r2_clip(tmp / "m10", rows=rows))
        assert s.sharp_turn_frac == 1.0
        assert s.max_abs_yaw_rate < 0.25

        # M12: traffic_placed tag fallback when state has no traffic entries
        s = score_clip_dir(_r2_clip(tmp / "m12", tags={"traffic_placed": 4}))
        assert s.traffic_frame_frac == 0.15 and s.max_traffic_count == 4
        assert s.traffic_score > score_clip_dir(_r2_clip(tmp / "m12b")).traffic_score

        # M19: negative ego speed rejected
        rows = [{"i": i, "ego": {"speed_mps": -10.0, "pos": [0.0, float(i), 0.0]}} for i in range(5)]
        rows += [{"i": i, "ego": {"speed_mps": 10.0, "pos": [0.0, float(i), 0.0]}} for i in range(5, 10)]
        s = score_clip_dir(_r2_clip(tmp / "m19", rows=rows))
        assert s.speed_min_mps == 10.0
        assert s.speed_bins["stopped"] == 0.0

        # M20: dict-form traffic parsed
        for tr in (
            {"a": {"pos": [0.0, 5.0, 0.0], "vel": [0, 0, 0]}, "b": {"pos": [3.0, 0.0, 0.0], "vel": [0, 10, 0]}},
            {"veh_0": {"pos": [0.0, 5.0, 0.0], "speed_mps": 0.0}, "veh_1": {"pos": [3.0, 0.0, 0.0], "speed_mps": 10.0}},
        ):
            rows = [dict({"i": i, "ego": {"speed_mps": 10.0, "pos": [0.0, float(i * 10), 0.0]}}, traffic=tr) for i in range(5)]
            s = score_clip_dir(_r2_clip(tmp / f"m20_{len(tr)}", rows=rows))
            assert s.max_traffic_count == 2, tr
            assert s.stopped_car_present is True, tr


def test_r2_mutants_tunnel_grade_empty_discovery_override_diversity() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # M15: elevation/grade proxy capped at 0.75 without explicit tag
        rows = [{"i": i, "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "pos": [0.0, float(i * 6), float(i * 3.0)]}} for i in range(10)]
        s = score_clip_dir(_r2_clip(tmp / "m15", rows=rows))
        assert s.tunnel_overpass_score == 0.75

        # M16: isolated 0.5 m z spike over 1 m steps must not inflate grade (needs >= 5 m window)
        zs = [0.0] * 5 + [0.5] + [0.0] * 5
        rows = [{"i": i, "ego": {"speed_mps": 10.0, "pos": [0.0, float(i), z]}} for i, z in enumerate(zs)]
        s = score_clip_dir(_r2_clip(tmp / "m16", rows=rows, cams={}))
        assert abs(s.max_abs_grade - 0.1) < 1e-9
        # sustained ramp over >= 5 m still measured
        rows = [{"i": i, "ego": {"speed_mps": 10.0, "pos": [0.0, float(i), i * 0.05]}} for i in range(20)]
        assert abs(score_clip_dir(_r2_clip(tmp / "m16r", rows=rows)).max_abs_grade - 0.05) < 1e-9

        # M22: empty clip (0 cam frames, 0 state rows) is invalid
        s = score_clip_dir(_r2_clip(tmp / "m22", rows=[], cams={}))
        assert s.valid is False and "empty_clip" in s.invalid_reasons

        # M23: discovery never recurses into raw/
        r = tmp / "sess"
        (r / "raw" / "main" / "odd").mkdir(parents=True)
        (r / "raw" / "main" / "odd" / "cameras.json").write_text("{}", encoding="utf-8")
        assert discover_clip_dirs([r]) == []
        r2 = tmp / "sess2"
        (r2 / "raw").mkdir(parents=True)
        (r2 / "raw" / "cameras.json").write_text("{}", encoding="utf-8")
        assert discover_clip_dirs([r2]) == []
        clip_a = _r2_clip(tmp / "disc" / "clipA")
        nested = clip_a / "raw" / "main" / "nested_clip"
        nested.mkdir(parents=True, exist_ok=True)
        (nested / "state.jsonl").write_text("{}\n", encoding="utf-8")
        (nested / "cameras.json").write_text("{}", encoding="utf-8")
        assert [p.name for p in discover_clip_dirs([tmp / "disc"])] == ["clipA"]
        assert [p.name for p in discover_clip_dirs([clip_a])] == ["clipA"]

        # M24: identical / overlapping roots passed twice are deduplicated
        assert len(discover_clip_dirs([tmp / "disc" / "clipA", tmp / "disc" / "clipA"])) == 1
        assert len(discover_clip_dirs([tmp / "disc", tmp / "disc" / "clipA", tmp / "disc"])) == 1

        # M31: bool disk_bytes_override rejected
        for bad in (True, False):
            try:
                score_clip_dir(clip_a, disk_bytes_override=bad)
                raise AssertionError("expected ValueError for bool disk_bytes_override")
            except ValueError:
                pass

        # M32: concave diminishing-returns diversity
        base = score_clip_dir(_r2_clip(tmp / "m32"))
        a = dataclasses.replace(base, clip_id="a", disk_bytes=1000, quality_score=0.80, map_name="m1", edge_case="e1")
        b = dataclasses.replace(base, clip_id="b", disk_bytes=1000, quality_score=0.80, map_name="m1", edge_case="e1")
        d = dataclasses.replace(base, clip_id="d", disk_bytes=1000, quality_score=0.80, map_name="m2", edge_case="e2", stopped_car_present=True)
        obj = lambda sel: _portfolio_objective(sel, diversity_weight=1.0)
        gain_same_bucket = obj([a, b]) - obj([a])
        gain_new_bucket = obj([a, d]) - obj([a])
        assert gain_same_bucket < gain_new_bucket
        # second identical clip adds strictly less diversity than the first clip did
        assert gain_same_bucket < obj([a]) - obj([])


# ---------------------------------------------------------------------------
# R3 regression tests (Skeptic 2 R2 verdict: 2 code Minors, 4 surviving mutants)
# ---------------------------------------------------------------------------

_R3_BIG = "1" + "0" * 400
_R3_DEEP = "[" * 100000 + "]" * 100000


def _r3_write_clip(root: Path, state: str | None = None, tags: str | None = None, collect: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cameras.json").write_text("{}", encoding="utf-8")
    for cam in CANONICAL_8_CAMS:
        d = root / "raw" / cam
        d.mkdir(parents=True, exist_ok=True)
        (d / "000000.png").write_bytes(b"PNG")
    if state is not None:
        (root / "state.jsonl").write_text(state, encoding="utf-8")
    if tags is not None:
        (root / "clip_tags.json").write_text(tags, encoding="utf-8")
    if collect is not None:
        (root / "collect.json").write_text(collect, encoding="utf-8")
    return root


def test_r3_huge_json_integers_are_skipped_not_crashing() -> None:
    big = _R3_BIG
    cases = {
        "speed": dict(state='{"ego":{"speed_mps": ' + big + '}}\n'),
        "pos": dict(state='{"ego":{"speed_mps": 3, "pos": [' + big + ', 0, 0]}}\n'),
        "yaw": dict(state='{"ego":{"yaw_rate": ' + big + '}}\n'),
        "simt": dict(state='{"ego":{"sim_t": ' + big + '}}\n{"ego":{"sim_t": 1}}\n'),
        "traffic_speed": dict(state='{"ego":{"speed_mps":3,"pos":[0,0,0]},"traffic":[{"speed_mps": ' + big + '}]}\n'),
        "traffic_vel": dict(state='{"ego":{"speed_mps":3,"pos":[0,0,0]},"traffic":[{"vel": [' + big + ', 0, 0]}]}\n'),
        "steer": dict(state='{"ego":{"speed_mps":3},"wheel":{"steer_angle_deg": ' + big + '}}\n'),
        "tags_duration": dict(state='{"ego":{"speed_mps":3}}\n', tags='{"duration_s": ' + big + '}'),
        "collect_done": dict(state='{"ego":{"speed_mps":3}}\n', collect='{"done_s": ' + big + '}'),
        "traffic_placed": dict(state='{"ego":{"speed_mps":3}}\n', tags='{"traffic_placed": ' + big + '}'),
        "neg_traffic_placed": dict(state='{"ego":{"speed_mps":3}}\n', tags='{"traffic_placed": -' + big + '}'),
    }
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, kw in cases.items():
            c = _r3_write_clip(tmp / name, **kw)
            s = score_clip_dir(c)  # must not raise OverflowError
            _assert_strict_json_finite(s.to_dict())
            assert s.duration_s >= 0.0, name
            proc = _cli([str(c), "--format", "json"])
            assert proc.returncode == 0, (name, proc.stderr)
            json.dumps(json.loads(proc.stdout.decode("utf-8")), allow_nan=False)
        # huge traffic_placed is clamped, still treated as "traffic placed"
        s = score_clip_dir(tmp / "traffic_placed")
        assert s.max_traffic_count > 0
        assert score_clip_dir(tmp / "neg_traffic_placed").max_traffic_count == 0
        # huge speed literal is ignored as a speed sample (only the valid row counts)
        c = _r3_write_clip(tmp / "mixed", state='{"ego":{"speed_mps": ' + big + '}}\n{"ego":{"speed_mps": 7.0}}\n')
        s = score_clip_dir(c)
        assert s.speed_max_mps == 7.0 and s.speed_min_mps == 7.0


def test_r3_deeply_nested_json_is_malformed_not_recursion_error() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c1 = _r3_write_clip(tmp / "deep_state", state='{"ego":' + _R3_DEEP + '}\n{"ego":{"speed_mps": 5.0}}\n')
        s1 = score_clip_dir(c1)
        assert s1.malformed_rows == 1 and s1.frame_rows == 1
        c2 = _r3_write_clip(tmp / "deep_tags", state='{"ego":{"speed_mps": 5.0}}\n', tags='{"a":' + _R3_DEEP + '}')
        s2 = score_clip_dir(c2)
        assert s2.valid is True and s2.map_name == "unknown"
        c3 = _r3_write_clip(tmp / "deep_collect", state='{"ego":{"speed_mps": 5.0}}\n', collect='{"a":' + _R3_DEEP + '}')
        assert score_clip_dir(c3).valid is True
        for c in (c1, c2, c3):
            for fmt in ("json", "text"):
                proc = _cli([str(c), "--format", fmt])
                assert proc.returncode == 0, (c.name, fmt, proc.stderr[-300:])
                assert b"Traceback" not in proc.stderr


def test_r3_mutants_grade_cap_dedup_content_collect_duration_dist_none() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # R2_05: accumulated |dz| cap keeps max_abs_grade at ~2.996e307 (uncapped overflows to ~1.8e308)
        rows = [{"ego": {"speed_mps": 10.0, "pos": [0.0, float(i * 2), (1e308 if i % 2 else 0.0)]}} for i in range(6)]
        c = _r3_write_clip(tmp / "grade", state="".join(json.dumps(r) + "\n" for r in rows))
        s = score_clip_dir(c)
        assert math.isfinite(s.max_abs_grade)
        assert abs(s.max_abs_grade - 2.9961552247705263e307) <= 1e293, s.max_abs_grade
        assert s.max_abs_grade < 1e308

        # R2_12: same clip_id AND same path, different content -> order independent
        base = score_clip_dir(_r3_write_clip(tmp / "dd", state='{"ego":{"speed_mps": 10.0, "pos": [0, 0, 0]}}\n'))
        a = dataclasses.replace(base, clip_id="x", path="/same", quality_score=0.2)
        b = dataclasses.replace(base, clip_id="x", path="/same", quality_score=0.9)
        p1 = plan_box_cache_rotation([a, b], budget_gb=1.0)
        p2 = plan_box_cache_rotation([b, a], budget_gb=1.0)
        assert p1.to_json() == p2.to_json()
        q1 = [e.quality_score for e in (*p1.keep_on_box, *p1.sync_to_box)]
        q2 = [e.quality_score for e in (*p2.keep_on_box, *p2.sync_to_box)]
        assert q1 == q2

        # R2_23: negative collect.json done_s ignored
        c = _r3_write_clip(tmp / "cd", state='{"ego":{"speed_mps": 1.0}}\n', collect='{"done_s": -7.0}')
        assert score_clip_dir(c).duration_s == 0.0
        c = _r3_write_clip(
            tmp / "cd2",
            state='{"t": 0.0, "ego":{"speed_mps": 1.0}}\n{"t": 3.0, "ego":{"speed_mps": 1.0}}\n',
            collect='{"done_s": -7.0}',
        )
        assert score_clip_dir(c).duration_s == 3.0
        c = _r3_write_clip(tmp / "cd3", state='{"ego":{"speed_mps": 1.0}}\n', collect='{"done_s": 7.0}')
        assert score_clip_dir(c).duration_s == 7.0

        # R2_26: ego x=-1e308, stopped car x=+1e308 -> distance unknown/huge, NOT nearby stopped
        row = {"ego": {"speed_mps": 10.0, "pos": [-1e308, 0, 0]}, "traffic": [{"pos": [1e308, 0, 0], "speed_mps": 0.0}]}
        c = _r3_write_clip(tmp / "do", state=json.dumps(row) + "\n")
        s = score_clip_dir(c)
        assert s.stopped_car_present is False and s.stopped_car_frames == 0


def test_r4_huge_int_arguments_raise_value_error() -> None:
    """Kills R3_09: huge ints passed as weights/budget/diversity must raise ValueError, not OverflowError."""
    huge = 10**400
    cases = {
        "ScoringWeights": lambda: ScoringWeights(huge, 1, 1, 1, 1),
        "ScoringWeights_negative": lambda: ScoringWeights(-(10**400), 1, 1, 1, 1),
        "budget_gb": lambda: plan_box_cache_rotation([], budget_gb=huge),
        "diversity_weight": lambda: plan_box_cache_rotation([], budget_gb=1, diversity_weight=huge),
    }
    for name, fn in cases.items():
        try:
            fn()
        except ValueError as exc:
            assert type(exc) is ValueError, f"{name}: expected ValueError, got {type(exc).__name__}"
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{name}: expected ValueError, got {type(exc).__name__}: {exc}") from exc
        else:
            raise AssertionError(f"{name}: expected ValueError, nothing raised")

def main() -> int:
    tests = [
        test_cam_completeness_and_layout,
        test_speed_and_turn_scoring,
        test_traffic_stopped_car_and_tunnel_overpass,
        test_malformed_missing_and_validation,
        test_rotation_planner_diversity_budget_and_determinism,
        test_readonly_and_isolation_ast_audit,
        test_real_clips_readonly,
        test_r2_extreme_finite_values_stay_finite_strict_json,
        test_r2_duplicate_clip_id_dedup_is_input_order_invariant,
        test_r2_weights_overflow_normalized_by_scaling,
        test_r2_budget_overflow_raises_value_error,
        test_r2_cli_bad_args_exit_2_without_traceback,
        test_r2_utf8_bom_files_are_read,
        test_r2_negative_traffic_speed_not_stopped,
        test_r2_negative_duration_ignored,
        test_r2_text_output_cp1252_safe_for_unicode_clip_ids,
        test_r2_cli_missing_root_exits_2,
        test_r2_mutants_disk_speed_turn_traffic,
        test_r2_mutants_tunnel_grade_empty_discovery_override_diversity,
        test_r3_huge_json_integers_are_skipped_not_crashing,
        test_r3_deeply_nested_json_is_malformed_not_recursion_error,
        test_r3_mutants_grade_cap_dedup_content_collect_duration_dist_none,
        test_r4_huge_int_arguments_raise_value_error,
    ]
    for fn in tests:
        fn()
    print(f"test_clip_curator: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
