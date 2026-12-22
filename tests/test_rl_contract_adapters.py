"""Offline tests for ``python.rl.contract_adapters``."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.rl.contract_adapters import (
    ContractValidationError,
    adapt_flagger_event_387_to_388,
    adapt_flagger_events_batch,
    adapt_state_row_387_to_388,
    compute_masked_plan_error,
    extract_lane_gt,
    namespace_event_id,
    strip_plan_mask_tail,
    validate_ages,
    validate_causal_gru_metadata,
    validate_cond,
    validate_temporal_step_contract,
)


def test_adapt_387_flagger_event_to_388_and_clip_namespacing() -> None:
    raw = {
        "event_id": "ev_001",
        "reasons": ["cut_in_late_yield", "late_braking_lead_car"],
        "t_peak": 18.4,
        "frame_start_idx": 184,
        "severity": "bad",
        "meta": {"nested": [1, 2]},
    }
    raw_copy = copy.deepcopy(raw)
    out = adapt_flagger_event_387_to_388(raw, clip_id="clip_000")
    # Input not mutated and returned dict is deep-copied (kills E10).
    assert raw == raw_copy
    out["meta"]["nested"].append(99)
    assert raw["meta"]["nested"] == [1, 2]

    assert out["event_id"] == "clip_000:ev_001"
    assert out["clip_id"] == "clip_000"
    assert out["reason"] == "cut_in_late_yield"
    assert out["reasons"] == ["cut_in_late_yield", "late_braking_lead_car"]
    assert out["t_event"] == pytest.approx(18.4)
    assert out["frame_index"] == 184

    # Idempotent clip-namespacing (no double prefix).
    out2 = adapt_flagger_event_387_to_388(out, clip_id="clip_000")
    assert out2["event_id"] == "clip_000:ev_001"

    # Precedence: t_event beats t_peak (kills E3); t_start fallback works.
    ev_both_t = {
        "reasons": ["x"],
        "t_event": 10.0,
        "t_peak": 20.0,
        "t_start": 5.0,
        "frame_start_idx": 10,
    }
    assert adapt_flagger_event_387_to_388(ev_both_t, clip_id="c")["t_event"] == pytest.approx(10.0)
    ev_start_only = {"reasons": ["x"], "t_start": 7.5, "frame_idx": 33, "frame_end": 99}
    out_start = adapt_flagger_event_387_to_388(ev_start_only, clip_id="c")
    assert out_start["t_event"] == pytest.approx(7.5)
    # frame_idx fallback works and does not pick frame_end (kills E4).
    assert out_start["frame_index"] == 33

    # Same local event_id across two different clips stays distinct.
    id_a = namespace_event_id("clip_000", "ev_001", frame_index=10, reason="x")
    id_b = namespace_event_id("clip015", "ev_001", frame_index=10, reason="x")
    assert id_a != id_b


def test_adapt_event_segment_relative_rebasing_late_event_e2e() -> None:
    """Major 2: late event in a #387 exported segment rebases frame_index to positional index."""
    # Real #387 exported segment: context starts at i=250, 221 rows (i=250..470), event starts at i=400.
    segment_rows = [{"i": 250 + k, "t_s": 25.0 + 0.1 * k} for k in range(221)]
    raw_late = {
        "event_id": "evt_0001",
        "reasons": ["hard_brake"],
        "t_peak": 40.0,
        "frame_start_idx": 400,
        "context_frame_start_idx": 250,
    }
    adapted = adapt_flagger_event_387_to_388(raw_late, clip_id="clipA")
    assert adapted["frame_index"] == 150
    assert adapted["clip_frame_index"] == 400
    assert 0 <= adapted["frame_index"] < len(segment_rows)
    assert segment_rows[adapted["frame_index"]]["i"] == 400

    # Re-adapting an already-adapted event is idempotent (must NOT subtract 250 twice).
    re_adapted = adapt_flagger_event_387_to_388(adapted, clip_id="clipA")
    assert re_adapted["frame_index"] == 150
    assert re_adapted["clip_frame_index"] == 400

    # Explicit kwarg override works even when context_frame_start_idx is not on the event.
    no_ctx = {"reasons": ["hard_brake"], "t_peak": 40.0, "frame_start_idx": 400}
    adapted_kw = adapt_flagger_event_387_to_388(no_ctx, clip_id="clipA", context_frame_start_idx=250)
    assert adapted_kw["frame_index"] == 150
    assert adapted_kw["clip_frame_index"] == 400

    # frame_start_idx < context_frame_start_idx must raise ContractValidationError.
    bad_ctx = {"reasons": ["hard_brake"], "t_peak": 10.0, "frame_start_idx": 100, "context_frame_start_idx": 250}
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388(bad_ctx, clip_id="clipA")


def test_adapt_events_batch_dedup_no_collisions() -> None:
    # Synthesizes deterministic event_id when missing; batch deduplicates collisions.
    batch = adapt_flagger_events_batch(
        [
            {"reasons": ["lane_drift_left"], "t_peak": 5.0, "frame_start_idx": 50},
            {"reasons": ["lane_drift_left"], "t_peak": 5.0, "frame_start_idx": 50},
        ],
        clip_id="clip015",
    )
    assert batch[0]["event_id"] == "clip015:f50:lane_drift_left"
    assert batch[1]["event_id"] == "clip015:f50:lane_drift_left#1"

    # Minor 3: [e, e, e#1] must NOT collide on c:e#1.
    tricky = adapt_flagger_events_batch(
        [
            {"event_id": "e", "reasons": ["r"], "t_peak": 1.0, "frame_start_idx": 1},
            {"event_id": "e", "reasons": ["r"], "t_peak": 1.0, "frame_start_idx": 1},
            {"event_id": "e#1", "reasons": ["r"], "t_peak": 1.0, "frame_start_idx": 1},
        ],
        clip_id="c",
    )
    ids = [r["event_id"] for r in tricky]
    assert len(ids) == len(set(ids))
    assert ids == ["c:e", "c:e#2", "c:e#1"]


def test_adapt_event_validation_and_error_paths() -> None:
    # Non-mapping event (kills E14).
    for bad_ev in (None, ["not", "dict"], "str", 123):
        with pytest.raises(ContractValidationError):
            adapt_flagger_event_387_to_388(bad_ev, clip_id="c")  # type: ignore[arg-type]

    # Invalid clip_id (kills E15).
    for bad_cid in ("", "   ", None, 123):
        with pytest.raises(ContractValidationError):
            adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0, "frame_start_idx": 1}, clip_id=bad_cid)  # type: ignore[arg-type]

    # Missing timestamp or frame index.
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "frame_start_idx": 1}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": float("nan"), "frame_start_idx": 1}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0, "frame_start_idx": -2}, clip_id="c")

    # Bool and np.bool_ rejected as timestamps and frame indices (kills E12 & Minor 6).
    for bad_bool in (True, False, np.True_, np.False_):
        with pytest.raises(ContractValidationError):
            adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": bad_bool, "frame_start_idx": 1}, clip_id="c")
        with pytest.raises(ContractValidationError):
            adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0, "frame_start_idx": bad_bool}, clip_id="c")

    # Huge int 10**400 raises ContractValidationError, not raw OverflowError (Minor 4).
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 10**400, "frame_start_idx": 1}, clip_id="c")

    # Missing or invalid reasons raise ContractValidationError unless default_reason is explicit (Minor 8).
    for bad_reasons_ev in (
        {"t_peak": 1.0, "frame_start_idx": 1},
        {"reasons": [], "t_peak": 1.0, "frame_start_idx": 1},
        {"reasons": [123, None], "t_peak": 1.0, "frame_start_idx": 1},
        {"reasons": [""], "t_peak": 1.0, "frame_start_idx": 1},
        {"reasons": 42, "t_peak": 1.0, "frame_start_idx": 1},
        {"reason": "   ", "t_peak": 1.0, "frame_start_idx": 1},
    ):
        with pytest.raises(ContractValidationError):
            adapt_flagger_event_387_to_388(bad_reasons_ev, clip_id="c")

    # Explicit default_reason works when reasons/reason are absent.
    out_def = adapt_flagger_event_387_to_388(
        {"t_peak": 1.0, "frame_start_idx": 1}, clip_id="c", default_reason="fallback_reason"
    )
    assert out_def["reason"] == "fallback_reason"
    assert out_def["reasons"] == ["fallback_reason"]


def test_adapt_state_row_lifts_list_and_dict_tech_lane_gt() -> None:
    # Major 1: real #387/#388 tech.lane_gt is a LIST of slot offsets + lane_gt_valid + row key `i`.
    real_387_row = {
        "i": 250,
        "t_s": 25.0,
        "tech": {
            "lane_gt": [1.6, 0.0, 0.0, 1.6, 0, 0],
            "lane_gt_valid": [1, 1, 1, 1, 0, 0],
            "extra": {"tags": ["a"]},
        },
    }
    row_orig = copy.deepcopy(real_387_row)
    adapted = adapt_state_row_387_to_388(real_387_row, clip_id="clip_000")
    assert real_387_row == row_orig
    assert adapted["lane_gt"] == [1.6, 0.0, 0.0, 1.6, 0, 0]
    assert adapted["lane_gt_valid"] == [1, 1, 1, 1, 0, 0]
    assert adapted["frame_index"] == 250
    assert adapted["ts_s"] == pytest.approx(25.0)
    assert adapted["clip_id"] == "clip_000"

    # Returned list and nested dicts are deep-copied (kills L2 & L6).
    adapted["lane_gt"][0] = 99.0
    adapted["lane_gt_valid"][0] = 0
    adapted["tech"]["extra"]["tags"].append("mutated")
    assert real_387_row["tech"]["lane_gt"][0] == 1.6
    assert real_387_row["tech"]["lane_gt_valid"][0] == 1
    assert real_387_row["tech"]["extra"]["tags"] == ["a"]

    extracted_list = extract_lane_gt(real_387_row)
    assert extracted_list == [1.6, 0.0, 0.0, 1.6, 0, 0]
    assert isinstance(extracted_list, list)
    extracted_list[0] = -9.0
    assert real_387_row["tech"]["lane_gt"][0] == 1.6

    # Top-level list lane_gt also works.
    assert extract_lane_gt({"lane_gt": [0.5, -0.5]}) == [0.5, -0.5]

    # Legacy dict-shaped tech.lane_gt still supported and deep-copied (kills L2).
    row_dict = {"frame_idx": 42, "t_s": 4.2, "tech": {"lane_gt": {"offset_m": -0.35, "meta": [1]}}}
    adapted_dict = adapt_state_row_387_to_388(row_dict, clip_id="clip_000")
    assert adapted_dict["lane_gt"] == {"offset_m": -0.35, "meta": [1]}
    assert adapted_dict["frame_index"] == 42
    extracted_dict = extract_lane_gt(row_dict)
    assert isinstance(extracted_dict, dict)
    extracted_dict["meta"].append(99)
    assert row_dict["tech"]["lane_gt"]["meta"] == [1]

    # Missing returns None; huge int ts_s raises ContractValidationError (Minor 4).
    assert extract_lane_gt({"ego": {"speed": 10.0}}) is None
    with pytest.raises(ContractValidationError):
        adapt_state_row_387_to_388({"ts_s": 10**400})


def test_strip_plan_mask_tail_and_masked_plan_error() -> None:
    plan = np.array(
        [
            [0.0, 2.0],
            [0.1, 4.0],
            [0.2, 6.0],
            [0.3, 8.0],
            [0.4, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [float("nan"), 0.0],
        ],
        dtype=np.float64,
    )
    mask = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=np.float32)

    s = strip_plan_mask_tail(plan, mask)
    assert s.original_steps == 8
    assert s.valid_steps == 5
    assert s.stripped_tail_steps == 3
    assert s.is_contiguous is True
    assert len(s.runs) == 1
    assert s.waypoints.shape == (5, 2)
    assert np.allclose(s.waypoints[-1], [0.4, 10.0])

    # Threshold is >= (kills P6).
    s_thresh = strip_plan_mask_tail(plan[:2], [0.5, 0.49], mask_threshold=0.5)
    assert s_thresh.valid_steps == 1
    assert list(s_thresh.valid_indices) == [0]

    # Non-contiguous valid mask splits into 2 runs (anti-bow-tie).
    mask_gap = np.array([True, True, False, True, True, False, False, False])
    sg = strip_plan_mask_tail(plan, mask_gap)
    assert sg.is_contiguous is False
    assert len(sg.runs) == 2
    assert sg.runs[0].shape == (2, 2)
    assert sg.runs[1].shape == (2, 2)

    # Validation failures: NaN in valid step, NaN/Inf mask (P7), wrong mask length (P8), ragged plan (Minor 9), NaN threshold (Minor 10).
    bad_plan = plan.copy()
    bad_plan[2, 0] = float("nan")
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(bad_plan, mask)
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(plan[:2], [1.0, float("nan")])
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(plan[:2], [1.0, float("inf")])
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(plan, [1, 1, 1])
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail([[0.0, 1.0], [2.0]], [1, 1])  # ragged
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(plan[:2], [1.0, 1.0], mask_threshold=float("nan"))

    # All-false mask returns empty cleanly with stripped_tail_steps == T and is_contiguous == True (kills P9 & P10).
    s_empty = strip_plan_mask_tail(plan, np.zeros(8, dtype=bool))
    assert s_empty.valid_steps == 0
    assert s_empty.stripped_tail_steps == 8
    assert s_empty.is_contiguous is True
    assert s_empty.waypoints.shape == (0, 2)

    # Non-uniform 2D errors kill M1 (fde=last not first), M2 (ade=mean not max), M3 (max=max not mean), M6 (L2 not L1).
    gt = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [999.0, 999.0],
        ],
        dtype=np.float64,
    )
    pred = np.array(
        [
            [3.0, 4.0],  # L2 = 5.0 (L1 = 7.0)
            [0.0, 1.0],  # L2 = 1.0 (L1 = 1.0)
            [0.0, 3.0],  # L2 = 3.0 (L1 = 3.0)
            [0.0, 0.0],  # masked out
        ],
        dtype=np.float64,
    )
    err = compute_masked_plan_error(pred, gt, [1, 1, 1, 0])
    assert err.valid_steps == 3
    assert err.ade == pytest.approx(3.0)
    assert err.fde == pytest.approx(3.0)
    assert err.max_err == pytest.approx(5.0)

    # All-masked compute_masked_plan_error returns NaN, never 0.0 (Minor 7 & kills M4).
    err_empty = compute_masked_plan_error(pred, gt, [0, 0, 0, 0])
    assert err_empty.valid_steps == 0
    assert math.isnan(err_empty.ade)
    assert math.isnan(err_empty.fde)
    assert math.isnan(err_empty.max_err)

    # Dimension mismatch between pred and gt raises ContractValidationError (kills M5).
    with pytest.raises(ContractValidationError):
        compute_masked_plan_error(np.zeros((4, 2)), np.zeros((4, 3)), [1, 1, 1, 0])


def test_ages_cond_and_causal_gru_metadata_validation() -> None:
    ages_ok = np.array([0.0, 0.1, 0.5, 2.0, 15.0], dtype=np.float64)
    cond_ok = np.zeros((2, 16), dtype=np.float64)
    hs_ok = np.zeros((2, 2, 64), dtype=np.float64)
    rm_ok = np.array([0, 1], dtype=np.int32)
    gru_ok = {"causal": True, "hidden_dim": 64, "num_layers": 2, "seq_len": 8, "step_index": 3}

    res = validate_temporal_step_contract(
        ages_ok,
        cond_ok,
        gru_ok,
        max_age_s=60.0,
        expected_cond_dim=16,
        hidden_state=hs_ok,
        reset_mask=rm_ok,
        raise_on_error=True,
    )
    assert res.valid is True
    assert res.issues == ()

    # ages failures & edge cases (kills A4, A6, A7, A8 & Minor 10).
    assert validate_ages([-0.1, 0.5]).valid is False
    assert validate_ages([0.0, 75.0], max_age_s=60.0).valid is False
    assert validate_ages([0.0, 2.0, 1.0], require_monotonic_nondecreasing=True).valid is False
    assert validate_ages([0.0, float("nan")]).valid is False
    assert validate_ages([]).valid is False  # A6
    assert validate_ages(np.zeros((1, 2, 3))).valid is False  # A7
    assert validate_ages([0.0, 1.0], expected_len=3).valid is False  # A8
    assert validate_ages([0.0, 1.0], expected_len=2).valid is True
    # 2D monotonic along last axis (-1), NOT axis 0 (kills A4).
    assert validate_ages([[5.0, 6.0], [1.0, 2.0]], require_monotonic_nondecreasing=True).valid is True
    assert validate_ages([[1.0, 0.5], [2.0, 3.0]], require_monotonic_nondecreasing=True).valid is False
    # Non-finite max_age_s rejected (Minor 10).
    assert validate_ages([0.0, 1.0], max_age_s=float("nan")).valid is False
    assert validate_ages([0.0, 1.0], max_age_s=float("inf")).valid is False

    # cond failures & edge cases (kills C4 & Minor 10).
    assert validate_cond(cond_ok, expected_dim=32).valid is False
    assert validate_cond([1.0, float("inf")]).valid is False
    assert validate_cond([1e9], max_abs=1e6).valid is False
    assert validate_cond([]).valid is False  # C4
    assert validate_cond(np.zeros((1, 2, 3))).valid is False
    assert validate_cond([1.0], max_abs=float("nan")).valid is False
    assert validate_cond([1.0], max_abs=float("inf")).valid is False

    # causal-GRU failures & edge cases (kills G1, G3, G4, G5, G7, G10-G13, Minor 5, Nit 12-14).
    assert validate_causal_gru_metadata({"causal": False, "hidden_dim": 64}).valid is False
    assert validate_causal_gru_metadata({"causal": 1, "hidden_dim": 64}).valid is False  # G1
    assert validate_causal_gru_metadata({"causal": "true", "hidden_dim": 64}).valid is False  # G1
    for bad_bidir in (True, np.True_, 1, "yes", "true", "false"):
        assert validate_causal_gru_metadata({"causal": True, "bidirectional": bad_bidir, "hidden_dim": 64}).valid is False
    assert validate_causal_gru_metadata({"causal": True, "bidirectional": False, "hidden_dim": 64}).valid is True
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": True}).valid is False  # G3
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": 0}).valid is False  # G4
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": -4}).valid is False  # G4
    assert validate_causal_gru_metadata(gru_ok, hidden_state=np.zeros((2, 64))).valid is False  # G5 (2D)
    assert validate_causal_gru_metadata(gru_ok, hidden_state=np.zeros((1, 2, 64))).valid is False  # G6
    assert validate_causal_gru_metadata(gru_ok, hidden_state=np.zeros((2, 2, 32))).valid is False  # G7
    hs_nan = hs_ok.copy()
    hs_nan[0, 0, 0] = float("nan")
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_nan).valid is False
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=[0, 2]).valid is False
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=[0, 1, 0]).valid is False  # G10
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=np.zeros((2, 5))).valid is False  # G11
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=np.zeros((2, 8))).valid is True
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=np.zeros((2, 8, 1))).valid is False  # G12
    assert validate_causal_gru_metadata({**gru_ok, "step_index": -1}).valid is False  # G13
    # Nit 14: step_index >= seq_len rejected.
    assert validate_causal_gru_metadata({**gru_ok, "step_index": 8}).valid is False
    assert validate_causal_gru_metadata({**gru_ok, "step_index": 9}).valid is False
    # Nit 12: numeric-string reset_mask rejected.
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=["0", "1"]).valid is False
    # Nit 13: integral numpy ints accepted for GRU dims.
    gru_np = {
        "causal": True,
        "hidden_dim": np.int64(64),
        "num_layers": np.int32(2),
        "seq_len": np.int64(8),
        "step_index": np.int64(3),
    }
    assert validate_causal_gru_metadata(gru_np, hidden_state=hs_ok, reset_mask=rm_ok).valid is True

    # Temporal aggregation & pass-through tests (kills T1, T2, T5, T6).
    assert validate_temporal_step_contract([-1.0], cond_ok, gru_ok, raise_on_error=False).valid is False  # T1
    assert validate_temporal_step_contract(ages_ok, [float("nan")], gru_ok, raise_on_error=False).valid is False  # T2
    assert (
        validate_temporal_step_contract([0.0, 10.0], cond_ok, gru_ok, max_age_s=5.0, raise_on_error=False).valid
        is False
    )  # T5
    assert (
        validate_temporal_step_contract(ages_ok, cond_ok, gru_ok, expected_cond_dim=32, raise_on_error=False).valid
        is False
    )  # T6
    with pytest.raises(ContractValidationError):
        validate_temporal_step_contract(
            ages_ok, cond_ok, {"causal": False, "hidden_dim": 64}, raise_on_error=True
        )



def test_r2_new_guard_edge_cases() -> None:
    # String reasons (valid vs blank) and non-mapping state_row.
    out_str = adapt_flagger_event_387_to_388({"reasons": "cut_in", "t_peak": 1.0, "frame_start_idx": 1}, clip_id="c")
    assert out_str["reason"] == "cut_in"
    assert out_str["reasons"] == ["cut_in"]
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": "   ", "t_peak": 1.0, "frame_start_idx": 1}, clip_id="c")
    with pytest.raises(ContractValidationError):
        extract_lane_gt(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        adapt_state_row_387_to_388("not_a_mapping")  # type: ignore[arg-type]

    # Negative / bool bounds rejected in validate_ages, validate_cond, and strip_plan_mask_tail.
    assert validate_ages([0.0, 1.0], max_age_s=-1.0).valid is False
    assert validate_ages([0.0, 1.0], max_age_s=True).valid is False  # type: ignore[arg-type]
    assert validate_cond([0.5], max_abs=-1.0).valid is False
    assert validate_cond([0.5], max_abs=True).valid is False  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail([[0.0, 1.0]], [1], mask_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail([[0.0, 1.0]], ["bad_mask"])  # type: ignore[arg-type]

    # Ragged / non-numeric hidden_state and reset_mask return valid=False cleanly.
    gru = {"causal": True, "hidden_dim": 4, "num_layers": 1, "seq_len": 4}
    assert validate_causal_gru_metadata(gru, hidden_state="bad").valid is False  # type: ignore[arg-type]
    assert validate_causal_gru_metadata(gru, reset_mask=[[1], [1, 2]]).valid is False  # type: ignore[arg-type]
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": 4, "num_layers": True}).valid is False
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": 4, "seq_len": 0}).valid is False


def test_r3_kill_all_25_surviving_mutants() -> None:
    """Tests-only R3: kills R1 E4, E15 and all 23 R2 non-equivalent survivors."""
    from fractions import Fraction

    # E4: frame_start_idx=5 with frame_end_idx=9 must yield frame_index=5 (not 9).
    out_e4 = adapt_flagger_event_387_to_388(
        {"event_id": "e4", "frame_start_idx": 5, "frame_end_idx": 9, "t_peak": 1.0, "reasons": ["r"]},
        clip_id=" c ",
    )
    assert out_e4["frame_index"] == 5
    # E15: clip_id padding stripped in output clip_id field.
    assert out_e4["clip_id"] == "c"

    # N03: nested tuple lane_gt is preserved as list (not dropped).
    row_tuple = {"i": 0, "t_sec": 0.0, "tech": {"lane_gt": (1.0, 2.0, 3.0), "lane_gt_valid": True}}
    assert extract_lane_gt(row_tuple) == [1.0, 2.0, 3.0]

    # N04: nested list-of-lists lane_gt is deep-copied (mutating output does not mutate input).
    nested_src = [[1.0, 2.0], [3.0, 4.0]]
    row_nested = {"i": 0, "t_sec": 0.0, "tech": {"lane_gt": nested_src}}
    adapted_nested = adapt_state_row_387_to_388(row_nested)
    adapted_nested["lane_gt"][0][0] = 999.0
    assert nested_src[0][0] == 1.0

    # N07: existing top-level lane_gt_valid wins over nested tech.lane_gt_valid.
    row_top_valid = {"i": 0, "t_sec": 0.0, "lane_gt_valid": False, "tech": {"lane_gt": [1.0], "lane_gt_valid": True}}
    assert adapt_state_row_387_to_388(row_top_valid)["lane_gt_valid"] is False

    # N62: top-level lane_gt_valid=None falls back to nested tech.lane_gt_valid.
    row_none_valid = {"i": 0, "t_sec": 0.0, "lane_gt_valid": None, "tech": {"lane_gt": [1.0], "lane_gt_valid": True}}
    assert adapt_state_row_387_to_388(row_none_valid)["lane_gt_valid"] is True

    # N12: kwarg context_frame_start_idx overrides event context_frame_start_idx.
    out_n12 = adapt_flagger_event_387_to_388(
        {"event_id": "e12", "frame_start_idx": 20, "context_frame_start_idx": 2, "t_peak": 1.0, "reasons": ["r"]},
        clip_id="c",
        context_frame_start_idx=10,
    )
    assert out_n12["frame_index"] == 10

    # N14: frame_start_idx == context_frame_start_idx yields frame_index == 0 (does not raise).
    out_n14 = adapt_flagger_event_387_to_388(
        {"event_id": "e14", "frame_start_idx": 10, "t_peak": 1.0, "reasons": ["r"]},
        clip_id="c",
        context_frame_start_idx=10,
    )
    assert out_n14["frame_index"] == 0

    # N16: invalid clip_frame_index on re-adapt raises ContractValidationError; valid re-adapt preserves it.
    adapted_n16 = adapt_flagger_event_387_to_388(
        {
            "event_id": "e16",
            "frame_start_idx": 400,
            "context_frame_start_idx": 250,
            "t_peak": 1.0,
            "reasons": ["r"],
        },
        clip_id="c",
    )
    assert adapted_n16["clip_frame_index"] == 400
    re_adapted_n16 = adapt_flagger_event_387_to_388(dict(adapted_n16), clip_id="c")
    assert re_adapted_n16["clip_frame_index"] == 400
    bad_n16_neg = dict(adapted_n16)
    bad_n16_neg["clip_frame_index"] = -1
    with pytest.raises(ContractValidationError, match="clip_frame_index"):
        adapt_flagger_event_387_to_388(bad_n16_neg, clip_id="c")
    bad_n16_str = dict(adapted_n16)
    bad_n16_str["clip_frame_index"] = "abc"
    with pytest.raises(ContractValidationError, match="clip_frame_index"):
        adapt_flagger_event_387_to_388(bad_n16_str, clip_id="c")

    # N19 & N21: batch dedup on [e, e, e] produces unique #1 and #2 suffixes.
    ev_dup = {"event_id": "e", "frame_start_idx": 1, "t_peak": 1.0, "reasons": ["r"]}
    batch_dup = adapt_flagger_events_batch([ev_dup, ev_dup, ev_dup], clip_id="c")
    assert [x["event_id"] for x in batch_dup] == ["c:e", "c:e#1", "c:e#2"]

    # N27: non-sequence reasons=42 still raises even when default_reason is given.
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388(
            {"event_id": "e27", "frame_start_idx": 1, "t_peak": 1.0, "reasons": 42},
            clip_id="c",
            default_reason="fb",
        )

    # N28: blank or non-str default_reason raises ContractValidationError.
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388(
            {"event_id": "e28a", "frame_start_idx": 1, "t_peak": 1.0},
            clip_id="c",
            default_reason="   ",
        )
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388(
            {"event_id": "e28b", "frame_start_idx": 1, "t_peak": 1.0},
            clip_id="c",
            default_reason=123,  # type: ignore[arg-type]
        )

    # N31: disjoint primary reason="z" + reasons=["a"] inserts "z" at front -> ["z", "a"].
    out_n31 = adapt_flagger_event_387_to_388(
        {"event_id": "e31", "frame_start_idx": 1, "t_peak": 1.0, "reason": "z", "reasons": ["a"]},
        clip_id="c",
    )
    assert out_n31["reason"] == "z"
    assert out_n31["reasons"] == ["z", "a"]

    # N33: Fraction(10**400) frame_start_idx raises ContractValidationError (not OverflowError).
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388(
            {"event_id": "e33", "frame_start_idx": Fraction(10**400), "t_peak": 1.0, "reasons": ["r"]},
            clip_id="c",
        )

    # N36 & N38: bidirectional=0 rejected; bidirectional=np.False_ accepted.
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": 4, "bidirectional": 0}).valid is False
    assert validate_causal_gru_metadata({"causal": True, "hidden_dim": 4, "bidirectional": np.False_}).valid is True

    # N53: validate_cond rejects np.bool_ max_abs.
    assert validate_cond([0.5], max_abs=np.False_).valid is False  # type: ignore[arg-type]
    assert validate_cond([0.5], max_abs=np.True_).valid is False  # type: ignore[arg-type]

    # N54: negative max_age_s triggers the ">= 0" parameter check (not the "exceeds" branch).
    res_n54 = validate_ages([0.0, 1.0], max_age_s=-1.0)
    assert res_n54.valid is False
    assert any(">= 0" in msg for msg in res_n54.issues)

    # N57 & N58: batch forwards context_frame_start_idx and default_reason.
    batch_57 = adapt_flagger_events_batch(
        [{"event_id": "e57", "frame_start_idx": 50, "t_peak": 1.0}],
        clip_id="c",
        context_frame_start_idx=20,
        default_reason="fb",
    )
    assert batch_57[0]["frame_index"] == 30
    assert batch_57[0]["reason"] == "fb"

    # N59: explicit context_frame_start_idx kwarg on an already-adapted event rebases again.
    adapted_base = adapt_flagger_event_387_to_388(
        {"event_id": "e59", "frame_start_idx": 30, "t_peak": 1.0, "reasons": ["r"]},
        clip_id="c",
    )
    rebased_59 = adapt_flagger_event_387_to_388(adapted_base, clip_id="c", context_frame_start_idx=10)
    assert rebased_59["frame_index"] == 20

    # N60: preserve_extra=False drops unknown extra fields.
    out_n60 = adapt_flagger_event_387_to_388(
        {"event_id": "e60", "frame_start_idx": 1, "t_peak": 1.0, "reasons": ["r"], "extra_key": 123},
        clip_id="c",
        preserve_extra=False,
    )
    assert "extra_key" not in out_n60

    # N61: synthesized event_id uses rebased frame_index (10, not 50).
    out_n61 = adapt_flagger_event_387_to_388(
        {"frame_start_idx": 50, "t_peak": 1.0, "reasons": ["r"]},
        clip_id="c",
        context_frame_start_idx=40,
    )
    assert out_n61["event_id"] == "c:f10:r"

    # N63: reasons=None with default_reason (or reason) succeeds cleanly.
    out_n63a = adapt_flagger_event_387_to_388(
        {"event_id": "e63a", "frame_start_idx": 1, "t_peak": 1.0, "reasons": None},
        clip_id="c",
        default_reason="fb",
    )
    assert out_n63a["reasons"] == ["fb"]
    out_n63b = adapt_flagger_event_387_to_388(
        {"event_id": "e63b", "frame_start_idx": 1, "t_peak": 1.0, "reason": "r", "reasons": None},
        clip_id="c",
    )
    assert out_n63b["reasons"] == ["r"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-W", "error"]))
