"""Integration contract adapters and validators for GVD's offline RL pipeline.

Bridges real schema mismatches discovered during the 5-stage offline RL run:
1. PR #387 mistake-flagger events (``reasons``, ``t_peak``, ``frame_start_idx``,
   nested ``tech.lane_gt``) -> PR #388 hindsight-relabeler schema (``reason``,
   ``t_event``, ``frame_index``, clip-namespaced ``event_id``, flat ``lane_gt``).
2. ``plan_mask`` tail-zero stripping and masked error scoring so zero-padded
   invalid tail waypoints never leak into overlays or ADE/FDE metrics.
3. Explicit ``ages``, ``cond``, and causal-GRU metadata validation to prevent
   silent NaN/shape/future-leakage bugs in temporal RL and inference.

Pure stdlib + numpy only (torch-free, beamngpy-free, cv2-free, 0 VRAM, Windows-safe).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Errors & validation result
# ---------------------------------------------------------------------------


class ContractValidationError(ValueError):
    """Raised when an RL integration contract check fails."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues: tuple[str, ...] = tuple(str(i) for i in issues)
        super().__init__("; ".join(self.issues))


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of a contract validation check."""

    valid: bool
    issues: tuple[str, ...]
    normalized: dict[str, Any]

    def raise_if_invalid(self) -> None:
        if not self.valid:
            raise ContractValidationError(self.issues)


# ---------------------------------------------------------------------------
# 1. PR #387 -> PR #388 event & state adapters
# ---------------------------------------------------------------------------


def _require_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ContractValidationError([f"{name} must be a non-empty string, got {val!r}"])
    return val.strip()


def _coerce_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ContractValidationError([f"{name} must be a finite float, got {val!r}"])
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError([f"{name} must be a finite float, got {val!r}"]) from exc
    if not math.isfinite(f):
        raise ContractValidationError([f"{name} must be finite, got {val!r}"])
    return f


def _coerce_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ContractValidationError([f"{name} must be a non-negative int, got {val!r}"])
    if isinstance(val, int):
        if val < 0:
            raise ContractValidationError([f"{name} must be >= 0, got {val!r}"])
        return val
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError([f"{name} must be a non-negative int, got {val!r}"]) from exc
    if not math.isfinite(f) or f < 0.0 or not f.is_integer():
        raise ContractValidationError([f"{name} must be a non-negative integer, got {val!r}"])
    return int(f)


def namespace_event_id(clip_id: str, raw_event_id: str | None, *, frame_index: int, reason: str) -> str:
    """Return an idempotently clip-namespaced event ID ``<clip_id>:<local_id>``."""
    cid = _require_nonempty_str(clip_id, "clip_id")
    prefix = f"{cid}:"
    if isinstance(raw_event_id, str) and raw_event_id.strip():
        cleaned = raw_event_id.strip()
        if cleaned.startswith(prefix):
            return cleaned
        return f"{prefix}{cleaned}"
    return f"{prefix}f{frame_index}:{reason}"


def adapt_flagger_event_387_to_388(
    event: Mapping[str, Any],
    *,
    clip_id: str,
    default_reason: str = "unknown",
    preserve_extra: bool = True,
) -> dict[str, Any]:
    """Adapt a PR #387 mistake-flagger event into the PR #388 hindsight-relabeler schema.

    Bridges:
    - ``reasons`` (list[str]) -> ``reason`` (primary str) + preserved ``reasons`` tuple/list
    - ``t_peak`` -> ``t_event`` (fallback: ``t_event``, ``t_start``)
    - ``frame_start_idx`` -> ``frame_index`` (fallback: ``frame_index``, ``frame_idx``)
    - ``event_id`` -> clip-namespaced ``<clip_id>:<event_id>`` (idempotent)
    """
    if not isinstance(event, Mapping):
        raise ContractValidationError([f"event must be a mapping, got {type(event).__name__}"])
    cid = _require_nonempty_str(clip_id, "clip_id")

    # Resolve reason(s).
    reasons_list: list[str] = []
    raw_reasons = event.get("reasons")
    if isinstance(raw_reasons, str) and raw_reasons.strip():
        reasons_list = [raw_reasons.strip()]
    elif isinstance(raw_reasons, Sequence) and not isinstance(raw_reasons, (bytes, bytearray)):
        reasons_list = [str(r).strip() for r in raw_reasons if isinstance(r, str) and r.strip()]

    raw_reason = event.get("reason")
    if isinstance(raw_reason, str) and raw_reason.strip():
        primary_reason = raw_reason.strip()
        if primary_reason not in reasons_list:
            reasons_list.insert(0, primary_reason)
    elif reasons_list:
        primary_reason = reasons_list[0]
    else:
        primary_reason = _require_nonempty_str(default_reason, "default_reason")
        reasons_list = [primary_reason]

    # Resolve t_event (prefer #387 t_peak if t_event missing).
    if "t_event" in event and event["t_event"] is not None:
        t_event = _coerce_finite_float(event["t_event"], "t_event")
    elif "t_peak" in event and event["t_peak"] is not None:
        t_event = _coerce_finite_float(event["t_peak"], "t_peak")
    elif "t_start" in event and event["t_start"] is not None:
        t_event = _coerce_finite_float(event["t_start"], "t_start")
    else:
        raise ContractValidationError(["event missing timestamp: expected t_event, t_peak, or t_start"])

    # Resolve frame_index (prefer #387 frame_start_idx if frame_index missing).
    if "frame_index" in event and event["frame_index"] is not None:
        frame_index = _coerce_nonneg_int(event["frame_index"], "frame_index")
    elif "frame_start_idx" in event and event["frame_start_idx"] is not None:
        frame_index = _coerce_nonneg_int(event["frame_start_idx"], "frame_start_idx")
    elif "frame_idx" in event and event["frame_idx"] is not None:
        frame_index = _coerce_nonneg_int(event["frame_idx"], "frame_idx")
    else:
        raise ContractValidationError(
            ["event missing frame index: expected frame_index, frame_start_idx, or frame_idx"]
        )

    ev_id = namespace_event_id(
        cid,
        event.get("event_id") if isinstance(event.get("event_id"), str) else None,
        frame_index=frame_index,
        reason=primary_reason,
    )

    out: dict[str, Any] = copy.deepcopy(dict(event)) if preserve_extra else {}
    out["event_id"] = ev_id
    out["clip_id"] = cid
    out["reason"] = primary_reason
    out["reasons"] = reasons_list
    out["t_event"] = t_event
    out["frame_index"] = frame_index
    return out


def adapt_flagger_events_batch(
    events: Sequence[Mapping[str, Any]],
    *,
    clip_id: str,
    default_reason: str = "unknown",
    preserve_extra: bool = True,
) -> list[dict[str, Any]]:
    """Adapt a sequence of PR #387 events and guarantee unique clip-namespaced event IDs."""
    adapted: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    for ev in events:
        row = adapt_flagger_event_387_to_388(
            ev,
            clip_id=clip_id,
            default_reason=default_reason,
            preserve_extra=preserve_extra,
        )
        base_id = row["event_id"]
        count = seen_ids.get(base_id, 0)
        if count > 0:
            row["event_id"] = f"{base_id}#{count}"
        seen_ids[base_id] = count + 1
        adapted.append(row)
    return adapted


def extract_lane_gt(state_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract ``lane_gt`` from either top-level ``lane_gt`` or nested ``tech.lane_gt``."""
    if not isinstance(state_row, Mapping):
        raise ContractValidationError([f"state_row must be a mapping, got {type(state_row).__name__}"])
    top = state_row.get("lane_gt")
    if isinstance(top, Mapping):
        return copy.deepcopy(dict(top))
    tech = state_row.get("tech")
    if isinstance(tech, Mapping):
        nested = tech.get("lane_gt")
        if isinstance(nested, Mapping):
            return copy.deepcopy(dict(nested))
    return None


def adapt_state_row_387_to_388(
    state_row: Mapping[str, Any],
    *,
    clip_id: str | None = None,
) -> dict[str, Any]:
    """Normalize a PR #387 state row so ``lane_gt``, ``frame_index``, and ``ts_s`` are top-level."""
    if not isinstance(state_row, Mapping):
        raise ContractValidationError([f"state_row must be a mapping, got {type(state_row).__name__}"])
    out: dict[str, Any] = copy.deepcopy(dict(state_row))

    lane_gt = extract_lane_gt(state_row)
    if lane_gt is not None:
        out["lane_gt"] = lane_gt

    if "frame_index" not in out or out["frame_index"] is None:
        for alt in ("frame_idx", "frame_start_idx"):
            if alt in out and out[alt] is not None:
                out["frame_index"] = _coerce_nonneg_int(out[alt], alt)
                break
    else:
        out["frame_index"] = _coerce_nonneg_int(out["frame_index"], "frame_index")

    if "ts_s" not in out or out["ts_s"] is None:
        for alt in ("t_s", "t", "timestamp_s"):
            if alt in out and out[alt] is not None:
                out["ts_s"] = _coerce_finite_float(out[alt], alt)
                break
    else:
        out["ts_s"] = _coerce_finite_float(out["ts_s"], "ts_s")

    if clip_id is not None:
        out["clip_id"] = _require_nonempty_str(clip_id, "clip_id")
    return out


# ---------------------------------------------------------------------------
# 2. plan_mask tail-zero stripping & masked error scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrippedPlan:
    """Result of stripping invalid masked tail waypoints from a trajectory plan."""

    waypoints: np.ndarray  # shape (K, D), all valid entries (tail zeros removed)
    valid_indices: np.ndarray  # shape (K,) int64 indices into original plan
    runs: tuple[np.ndarray, ...]  # contiguous valid runs (each shape (R_i, D)) for anti-bow-tie overlays
    original_steps: int
    valid_steps: int
    stripped_tail_steps: int
    is_contiguous: bool


@dataclass(frozen=True)
class MaskedPlanError:
    """Trajectory error metrics computed strictly over valid ``plan_mask`` steps."""

    valid_steps: int
    ade: float
    fde: float
    max_err: float


def strip_plan_mask_tail(
    plan: np.ndarray | Sequence[Sequence[float]],
    plan_mask: np.ndarray | Sequence[bool | int | float],
    *,
    mask_threshold: float = 0.5,
) -> StrippedPlan:
    """Strip masked-out tail waypoints (e.g. trailing ``(0, 0)`` padding) using ``plan_mask``.

    Validates that every masked-IN waypoint is finite while safely ignoring
    NaN/Inf or zero-padded values in masked-OUT positions. Also splits non-contiguous
    valid runs so overlays never connect across invalid gaps.
    """
    arr = np.asarray(plan, dtype=np.float64)
    if arr.ndim != 2:
        raise ContractValidationError([f"plan must be 2D (T, D), got shape {arr.shape}"])
    mask_raw = np.asarray(plan_mask)
    if mask_raw.ndim != 1 or mask_raw.shape[0] != arr.shape[0]:
        raise ContractValidationError(
            [f"plan_mask must be 1D of length {arr.shape[0]}, got shape {mask_raw.shape}"]
        )

    if mask_raw.dtype == np.bool_:
        valid_mask = mask_raw.copy()
    else:
        mf = mask_raw.astype(np.float64, copy=False)
        if not np.all(np.isfinite(mf)):
            raise ContractValidationError(["plan_mask contains non-finite values"])
        valid_mask = mf >= float(mask_threshold)

    t_total = int(arr.shape[0])
    valid_idx = np.flatnonzero(valid_mask).astype(np.int64)
    if valid_idx.size == 0:
        return StrippedPlan(
            waypoints=np.zeros((0, arr.shape[1]), dtype=np.float64),
            valid_indices=valid_idx,
            runs=(),
            original_steps=t_total,
            valid_steps=0,
            stripped_tail_steps=t_total,
            is_contiguous=True,
        )

    valid_pts = arr[valid_idx]
    if not np.all(np.isfinite(valid_pts)):
        raise ContractValidationError(["plan contains NaN or Inf inside valid plan_mask positions"])

    last_valid = int(valid_idx[-1])
    stripped_tail = t_total - 1 - last_valid

    # Split into contiguous index runs (prevents bow-tie segments across gaps).
    splits = np.where(np.diff(valid_idx) > 1)[0] + 1
    run_idx_groups = np.split(valid_idx, splits)
    runs = tuple(arr[g].copy() for g in run_idx_groups)
    is_contiguous = len(runs) == 1

    return StrippedPlan(
        waypoints=valid_pts.copy(),
        valid_indices=valid_idx,
        runs=runs,
        original_steps=t_total,
        valid_steps=int(valid_idx.size),
        stripped_tail_steps=stripped_tail,
        is_contiguous=is_contiguous,
    )


def compute_masked_plan_error(
    pred_plan: np.ndarray | Sequence[Sequence[float]],
    gt_plan: np.ndarray | Sequence[Sequence[float]],
    plan_mask: np.ndarray | Sequence[bool | int | float],
    *,
    mask_threshold: float = 0.5,
) -> MaskedPlanError:
    """Compute ADE, FDE, and max L2 error strictly on valid ``plan_mask`` waypoints."""
    pred_s = strip_plan_mask_tail(pred_plan, plan_mask, mask_threshold=mask_threshold)
    gt_s = strip_plan_mask_tail(gt_plan, plan_mask, mask_threshold=mask_threshold)
    if pred_s.waypoints.shape != gt_s.waypoints.shape:
        raise ContractValidationError(
            [f"pred_plan shape {pred_s.waypoints.shape} != gt_plan shape {gt_s.waypoints.shape}"]
        )
    if pred_s.valid_steps == 0:
        return MaskedPlanError(valid_steps=0, ade=0.0, fde=0.0, max_err=0.0)

    diffs = pred_s.waypoints - gt_s.waypoints
    dists = np.linalg.norm(diffs, axis=1)
    return MaskedPlanError(
        valid_steps=pred_s.valid_steps,
        ade=float(np.mean(dists)),
        fde=float(dists[-1]),
        max_err=float(np.max(dists)),
    )


# ---------------------------------------------------------------------------
# 3. Explicit ages / cond / causal-GRU metadata validators
# ---------------------------------------------------------------------------


def validate_ages(
    ages: np.ndarray | Sequence[float],
    *,
    max_age_s: float = 60.0,
    expected_len: int | None = None,
    require_monotonic_nondecreasing: bool = False,
) -> ValidationResult:
    """Validate temporal memory ``ages`` (finite, non-negative, bounded <= ``max_age_s``)."""
    issues: list[str] = []
    try:
        arr = np.asarray(ages, dtype=np.float64)
    except (TypeError, ValueError):
        return ValidationResult(False, ("ages could not be converted to float64 array",), {})

    if arr.ndim not in (1, 2):
        issues.append(f"ages must be 1D or 2D, got ndim={arr.ndim} shape={arr.shape}")
    if arr.size == 0:
        issues.append("ages must be non-empty")
    if expected_len is not None and arr.ndim >= 1 and arr.shape[-1] != expected_len:
        issues.append(f"ages trailing length {arr.shape[-1]} != expected_len {expected_len}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        issues.append("ages contains NaN or Inf")
    elif arr.size > 0:
        if float(np.min(arr)) < 0.0:
            issues.append(f"ages contains negative value min={float(np.min(arr)):.4g}")
        if float(np.max(arr)) > float(max_age_s):
            issues.append(f"ages exceeds max_age_s={max_age_s}: max={float(np.max(arr)):.4g}")
        if require_monotonic_nondecreasing and arr.shape[-1] >= 2:
            diffs = np.diff(arr, axis=-1)
            if np.any(diffs < -1e-9):
                issues.append("ages is not monotonically non-decreasing along last axis")

    norm = {"shape": tuple(arr.shape), "min": float(np.min(arr)) if (arr.size > 0 and np.all(np.isfinite(arr))) else None, "max": float(np.max(arr)) if (arr.size > 0 and np.all(np.isfinite(arr))) else None}
    return ValidationResult(len(issues) == 0, tuple(issues), norm)


def validate_cond(
    cond: np.ndarray | Sequence[float],
    *,
    expected_dim: int | None = None,
    max_abs: float = 1e6,
) -> ValidationResult:
    """Validate conditioning tensor ``cond`` (1D or 2D finite, expected dim, bounded magnitude)."""
    issues: list[str] = []
    try:
        arr = np.asarray(cond, dtype=np.float64)
    except (TypeError, ValueError):
        return ValidationResult(False, ("cond could not be converted to float64 array",), {})

    if arr.ndim not in (1, 2):
        issues.append(f"cond must be 1D or 2D, got ndim={arr.ndim} shape={arr.shape}")
    if arr.size == 0:
        issues.append("cond must be non-empty")
    if expected_dim is not None and arr.ndim >= 1 and arr.shape[-1] != expected_dim:
        issues.append(f"cond dim {arr.shape[-1]} != expected_dim {expected_dim}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        issues.append("cond contains NaN or Inf")
    elif arr.size > 0:
        peak = float(np.max(np.abs(arr)))
        if peak > float(max_abs):
            issues.append(f"cond max abs {peak:.4g} exceeds max_abs={max_abs}")

    norm = {"shape": tuple(arr.shape)}
    return ValidationResult(len(issues) == 0, tuple(issues), norm)


def validate_causal_gru_metadata(
    meta: Mapping[str, Any],
    *,
    hidden_state: np.ndarray | None = None,
    reset_mask: np.ndarray | Sequence[bool | int] | None = None,
) -> ValidationResult:
    """Validate causal-GRU metadata and optional hidden state / reset mask."""
    issues: list[str] = []
    if not isinstance(meta, Mapping):
        return ValidationResult(False, (f"gru metadata must be a mapping, got {type(meta).__name__}",), {})

    # Strict causality check: bidirectional / non-causal GRU leaks future frames!
    if meta.get("causal") is not True:
        issues.append(f"causal-GRU metadata requires causal=True, got {meta.get('causal')!r}")
    if meta.get("bidirectional") is True:
        issues.append("causal-GRU metadata forbids bidirectional=True")

    hidden_dim = meta.get("hidden_dim")
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        issues.append(f"hidden_dim must be a positive int, got {hidden_dim!r}")

    num_layers = meta.get("num_layers", 1)
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        issues.append(f"num_layers must be a positive int, got {num_layers!r}")

    seq_len = meta.get("seq_len", 1)
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        issues.append(f"seq_len must be a positive int, got {seq_len!r}")

    step_index = meta.get("step_index")
    if step_index is not None:
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            issues.append(f"step_index must be a non-negative int, got {step_index!r}")

    batch_size: int | None = None
    if hidden_state is not None:
        hs = np.asarray(hidden_state, dtype=np.float64)
        if hs.ndim != 3:
            issues.append(f"hidden_state must be 3D (num_layers, batch, hidden_dim), got shape {hs.shape}")
        else:
            batch_size = int(hs.shape[1])
            if isinstance(num_layers, int) and not isinstance(num_layers, bool) and hs.shape[0] != num_layers:
                issues.append(f"hidden_state layers {hs.shape[0]} != num_layers {num_layers}")
            if isinstance(hidden_dim, int) and not isinstance(hidden_dim, bool) and hs.shape[2] != hidden_dim:
                issues.append(f"hidden_state dim {hs.shape[2]} != hidden_dim {hidden_dim}")
        if hs.size > 0 and not np.all(np.isfinite(hs)):
            issues.append("hidden_state contains NaN or Inf")

    if reset_mask is not None:
        rm = np.asarray(reset_mask)
        if rm.ndim not in (1, 2):
            issues.append(f"reset_mask must be 1D (batch,) or 2D (batch, seq_len), got shape {rm.shape}")
        else:
            if batch_size is not None and rm.shape[0] != batch_size:
                issues.append(f"reset_mask batch {rm.shape[0]} != hidden_state batch {batch_size}")
            if rm.ndim == 2 and isinstance(seq_len, int) and not isinstance(seq_len, bool) and rm.shape[1] != seq_len:
                issues.append(f"reset_mask seq_len {rm.shape[1]} != meta seq_len {seq_len}")
        if rm.dtype != np.bool_:
            rm_f = rm.astype(np.float64, copy=False)
            if not np.all(np.isfinite(rm_f)) or not np.all((rm_f == 0.0) | (rm_f == 1.0)):
                issues.append("reset_mask must contain only boolean or 0/1 values")

    norm = {
        "causal": True if meta.get("causal") is True else False,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "seq_len": seq_len,
        "step_index": step_index,
        "batch_size": batch_size,
    }
    return ValidationResult(len(issues) == 0, tuple(issues), norm)


def validate_temporal_step_contract(
    ages: np.ndarray | Sequence[float],
    cond: np.ndarray | Sequence[float],
    gru_meta: Mapping[str, Any],
    *,
    max_age_s: float = 60.0,
    expected_cond_dim: int | None = None,
    hidden_state: np.ndarray | None = None,
    reset_mask: np.ndarray | Sequence[bool | int] | None = None,
    raise_on_error: bool = True,
) -> ValidationResult:
    """Validate ``ages``, ``cond``, and causal-GRU metadata together as one contract gate."""
    r_ages = validate_ages(ages, max_age_s=max_age_s)
    r_cond = validate_cond(cond, expected_dim=expected_cond_dim)
    r_gru = validate_causal_gru_metadata(gru_meta, hidden_state=hidden_state, reset_mask=reset_mask)
    all_issues = r_ages.issues + r_cond.issues + r_gru.issues
    res = ValidationResult(
        valid=len(all_issues) == 0,
        issues=all_issues,
        normalized={"ages": r_ages.normalized, "cond": r_cond.normalized, "gru": r_gru.normalized},
    )
    if raise_on_error:
        res.raise_if_invalid()
    return res
