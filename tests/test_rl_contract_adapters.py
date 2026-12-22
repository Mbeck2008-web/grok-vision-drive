"""Offline tests for ``python.rl.contract_adapters``."""

from __future__ import annotations

import copy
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
    }
    raw_copy = copy.deepcopy(raw)
    out = adapt_flagger_event_387_to_388(raw, clip_id="clip_000")
    # Input not mutated.
    assert raw == raw_copy
    assert out["event_id"] == "clip_000:ev_001"
    assert out["clip_id"] == "clip_000"
    assert out["reason"] == "cut_in_late_yield"
    assert out["reasons"] == ["cut_in_late_yield", "late_braking_lead_car"]
    assert out["t_event"] == pytest.approx(18.4)
    assert out["frame_index"] == 184

    # Idempotent clip-namespacing (no double prefix).
    out2 = adapt_flagger_event_387_to_388(out, clip_id="clip_000")
    assert out2["event_id"] == "clip_000:ev_001"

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

    # Same local event_id across two different clips stays distinct!
    id_a = namespace_event_id("clip_000", "ev_001", frame_index=10, reason="x")
    id_b = namespace_event_id("clip015", "ev_001", frame_index=10, reason="x")
    assert id_a != id_b

    # Missing timestamp or frame index raises ContractValidationError.
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "frame_start_idx": 1}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": float("nan"), "frame_start_idx": 1}, clip_id="c")
    with pytest.raises(ContractValidationError):
        adapt_flagger_event_387_to_388({"reasons": ["x"], "t_peak": 1.0, "frame_start_idx": -2}, clip_id="c")


def test_adapt_state_row_lifts_nested_tech_lane_gt() -> None:
    row_nested = {
        "frame_idx": 42,
        "t_s": 4.2,
        "tech": {"lane_gt": {"offset_m": -0.35, "lane_width_m": 3.6}},
    }
    row_orig = copy.deepcopy(row_nested)
    adapted = adapt_state_row_387_to_388(row_nested, clip_id="clip_000")
    assert row_nested == row_orig
    assert adapted["lane_gt"] == {"offset_m": -0.35, "lane_width_m": 3.6}
    assert adapted["frame_index"] == 42
    assert adapted["ts_s"] == pytest.approx(4.2)
    assert adapted["clip_id"] == "clip_000"

    # Already top-level lane_gt works identically; missing returns None.
    assert extract_lane_gt({"lane_gt": {"offset_m": 0.1}}) == {"offset_m": 0.1}
    assert extract_lane_gt({"ego": {"speed": 10.0}}) is None


def test_strip_plan_mask_tail_and_masked_plan_error() -> None:
    # 5 valid waypoints followed by 3 zero-padded tail points (and even NaN in masked-out tail).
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

    # Non-contiguous valid mask splits into 2 runs (anti-bow-tie).
    mask_gap = np.array([True, True, False, True, True, False, False, False])
    sg = strip_plan_mask_tail(plan, mask_gap)
    assert sg.is_contiguous is False
    assert len(sg.runs) == 2
    assert sg.runs[0].shape == (2, 2)
    assert sg.runs[1].shape == (2, 2)

    # NaN inside a valid masked-IN entry must fail validation.
    bad_plan = plan.copy()
    bad_plan[2, 0] = float("nan")
    with pytest.raises(ContractValidationError):
        strip_plan_mask_tail(bad_plan, mask)

    # All-false mask returns empty cleanly.
    s_empty = strip_plan_mask_tail(plan, np.zeros(8, dtype=bool))
    assert s_empty.valid_steps == 0
    assert s_empty.waypoints.shape == (0, 2)

    # Masked ADE/FDE ignores padded tail zeros completely!
    gt = plan.copy()
    gt[5:] = 999.0  # garbage in masked-out tail
    pred = plan.copy()
    pred[:5, 0] += 1.0  # constant 1.0 m error on valid steps
    pred[5:] = 0.0
    err = compute_masked_plan_error(pred, gt, mask)
    assert err.valid_steps == 5
    assert err.ade == pytest.approx(1.0)
    assert err.fde == pytest.approx(1.0)
    assert err.max_err == pytest.approx(1.0)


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

    # ages failures: negative, exceeding max_age_s, non-monotonic, NaN.
    assert validate_ages([-0.1, 0.5]).valid is False
    assert validate_ages([0.0, 75.0], max_age_s=60.0).valid is False
    assert validate_ages([0.0, 2.0, 1.0], require_monotonic_nondecreasing=True).valid is False
    assert validate_ages([0.0, float("nan")]).valid is False

    # cond failures: wrong dim, NaN, overflow.
    assert validate_cond(cond_ok, expected_dim=32).valid is False
    assert validate_cond([1.0, float("inf")]).valid is False
    assert validate_cond([1e9], max_abs=1e6).valid is False

    # causal-GRU failures: causal=False, bidirectional=True, hidden_state shape/NaN, bad reset_mask.
    assert validate_causal_gru_metadata({"causal": False, "hidden_dim": 64}).valid is False
    assert validate_causal_gru_metadata({"causal": True, "bidirectional": True, "hidden_dim": 64}).valid is False
    assert validate_causal_gru_metadata(gru_ok, hidden_state=np.zeros((1, 2, 64))).valid is False
    hs_nan = hs_ok.copy()
    hs_nan[0, 0, 0] = float("nan")
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_nan).valid is False
    assert validate_causal_gru_metadata(gru_ok, hidden_state=hs_ok, reset_mask=[0, 2]).valid is False

    with pytest.raises(ContractValidationError):
        validate_temporal_step_contract(
            ages_ok, cond_ok, {"causal": False, "hidden_dim": 64}, raise_on_error=True
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-W", "error"]))
