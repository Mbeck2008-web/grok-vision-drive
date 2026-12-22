"""Spec-derived offline + real-clip tests for python.tools.clip_curator."""

from __future__ import annotations

import ast
import contextlib
import io
import json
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


def main() -> int:
    tests = [
        test_cam_completeness_and_layout,
        test_speed_and_turn_scoring,
        test_traffic_stopped_car_and_tunnel_overpass,
        test_malformed_missing_and_validation,
        test_rotation_planner_diversity_budget_and_determinism,
        test_readonly_and_isolation_ast_audit,
        test_real_clips_readonly,
    ]
    for fn in tests:
        fn()
    print(f"test_clip_curator: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
