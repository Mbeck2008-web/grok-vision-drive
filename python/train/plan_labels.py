"""OpenPilot-style 10 s trajectory plan labels and lat/long action helpers. Torch-free.

Coordinate convention matches GVD ego frame (python.collect.signal_labels.world_to_ego):
  - x: lateral right [m] (left negative, right positive)
  - y: longitudinal forward [m]
  - yaw: relative heading [rad] in (-pi, pi], CCW positive (left turn > 0, matches ego.yaw_rate)
  - speed: horizontal speed [m/s]

Time grid: 33 points over [0, 10] s with quadratic spacing 10 * (i / 32)^2 (finer near t=0).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from python.collect.signal_labels import world_to_ego

PLAN_STEPS = 33
PLAN_HORIZON_S = 10.0
PLAN_T_IDXS: tuple[float, ...] = tuple(
    PLAN_HORIZON_S * (i / float(PLAN_STEPS - 1)) ** 2 for i in range(PLAN_STEPS)
)
PLAN_FIELDS: tuple[str, ...] = ("x", "y", "yaw", "speed")
PLAN_FEAT = len(PLAN_FIELDS)
PLAN_OUTPUT_FIELDS: tuple[str, ...] = ("plan_traj", "plan_action", "plan_curvature")

DEFAULT_STEER_LOOKAHEAD_S = 0.3
DEFAULT_ACCEL_LOOKAHEAD_S = 0.5
DEFAULT_MAX_GAP_S = 1.0
DEFAULT_MIN_SPEED_MPS = 1.0
_F32_MAX = float(np.finfo(np.float32).max)


def _f32_finite(*vals: float) -> bool:
    return all(math.isfinite(v) and abs(v) <= _F32_MAX for v in vals)


def wrap_yaw(angle: Any) -> Any:
    """Wrap angle(s) in radians to (-pi, pi]."""
    if isinstance(angle, (int, float, np.floating)):
        f = float(angle)
        if not math.isfinite(f):
            return float("nan")
        a = math.atan2(math.sin(f), math.cos(f))
        return math.pi if a <= -math.pi else a
    arr = np.asarray(angle, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        wrapped = np.arctan2(np.sin(arr), np.cos(arr))
    return np.where(wrapped <= -math.pi, math.pi, wrapped)


def curvature_to_lat_accel(curvature: Any, speed: Any) -> Any:
    """Lateral acceleration a_lat = v^2 * kappa (works on floats, numpy, or torch)."""
    return (speed * speed) * curvature


def lat_accel_to_curvature(
    a_lat: Any,
    speed: Any,
    min_speed_mps: float = DEFAULT_MIN_SPEED_MPS,
) -> Any:
    """Desired curvature kappa = a_lat / max(|v|, min_speed_mps)^2.

    Safe at zero/low speed (never divides by zero or explodes). Works on Python
    floats, numpy arrays, and PyTorch tensors (preserving autograd).
    """
    floor = float(min_speed_mps)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"min_speed_mps must be finite and > 0, got {min_speed_mps}")
    if hasattr(speed, "clamp") and hasattr(speed, "abs"):
        v_eff = speed.abs().clamp(min=floor)
        return a_lat / (v_eff * v_eff)
    if isinstance(speed, (int, float, np.floating)) and isinstance(a_lat, (int, float, np.floating)):
        v_eff = max(abs(float(speed)), floor)
        return float(a_lat) / (v_eff * v_eff)
    v_arr = np.maximum(np.abs(np.asarray(speed, dtype=np.float64)), floor)
    return np.asarray(a_lat, dtype=np.float64) / (v_arr * v_arr)


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        x, y = _num(value.get("x")), _num(value.get("y"))
        return None if x is None or y is None else (x, y)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        x, y = _num(value[0]), _num(value[1])
        return None if x is None or y is None else (x, y)
    return None


def _parse_row(row: Mapping[str, Any]) -> tuple[float | None, tuple[float, float] | None, float | None, float | None, Any]:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else row
    sim_t = _num(ego.get("sim_t"))
    if sim_t is None:
        sim_t = _num(row.get("sim_t"))
    pos = _xy(ego.get("pos"))
    if pos is None:
        pos = _xy(ego.get("position"))

    theta: float | None = None
    direction = _xy(ego.get("dir"))
    if direction is not None:
        norm = math.hypot(direction[0], direction[1])
        if norm >= 1e-6:
            theta = wrap_yaw(math.atan2(direction[1], direction[0]))
    if theta is None:
        raw_yaw = _num(ego.get("yaw"))
        if raw_yaw is None:
            raw_yaw = _num(ego.get("heading_rad"))
        if raw_yaw is not None:
            theta = wrap_yaw(raw_yaw)

    speed = _num(ego.get("speed_mps"))
    if speed is None:
        speed = _num(ego.get("speed"))
    if speed is None:
        vel = _xy(ego.get("vel"))
        if vel is not None:
            speed = math.hypot(vel[0], vel[1])

    segment = row.get("segment")
    return sim_t, pos, theta, speed, segment


def extract_plan_labels(
    rows: Sequence[Mapping[str, Any]],
    *,
    t_idxs: Sequence[float] = PLAN_T_IDXS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ego-frame 10 s trajectory labels from recorded GVD row dicts.

    Returns (plan, mask):
      - plan: float32 (N, K, 4) for (x, y, yaw, speed) in GVD ego frame.
      - mask: float32 (N, K) with 1.0 where valid, 0.0 where masked.
    Masked entries are always 0.0 (zero NaNs).
    """
    n = len(rows)
    k = len(t_idxs)
    if n == 0:
        return np.zeros((0, k, PLAN_FEAT), dtype=np.float32), np.zeros((0, k), dtype=np.float32)

    sim_t = np.full((n,), np.nan, dtype=np.float64)
    pos = np.full((n, 2), np.nan, dtype=np.float64)
    yaw = np.full((n,), np.nan, dtype=np.float64)
    speed = np.full((n,), np.nan, dtype=np.float64)
    segments: list[Any] = [None] * n
    has_segment = False

    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        t_i, p_i, th_i, sp_i, seg_i = _parse_row(row)
        if t_i is not None:
            sim_t[i] = t_i
        if p_i is not None:
            pos[i, 0], pos[i, 1] = p_i
        if th_i is not None:
            yaw[i] = th_i
        if sp_i is not None:
            speed[i] = sp_i
        segments[i] = seg_i
        if seg_i is not None:
            has_segment = True

    return extract_plan_labels_from_arrays(
        sim_t=sim_t,
        pos=pos,
        yaw=yaw,
        speed=speed,
        segment=segments if has_segment else None,
        t_idxs=t_idxs,
        max_gap_s=max_gap_s,
    )


def _check_t_grid(t_grid: np.ndarray) -> None:
    """Reject non-finite / negative / non-strictly-increasing ``t_idxs``."""
    g = np.asarray(t_grid, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(g)):
        raise ValueError("t_idxs must be finite")
    if np.any(g < 0.0):
        raise ValueError("t_idxs must be >= 0")
    if g.size > 1 and not np.all(np.diff(g) > 0.0):
        raise ValueError("t_idxs must be strictly increasing (no duplicates)")


def _check_plan_grid(t_grid: np.ndarray, max_gap_s: Any) -> None:
    """Reject malformed label grids: non-finite / negative / not strictly increasing ``t_idxs``,
    and non-finite or <= 0 ``max_gap_s`` (which would otherwise silently mask or bridge frames)."""
    _check_t_grid(t_grid)
    try:
        gap = float(max_gap_s)
    except (TypeError, ValueError):
        raise ValueError(f"max_gap_s must be a finite number > 0, got {max_gap_s!r}") from None
    if not math.isfinite(gap) or gap <= 0.0:
        raise ValueError(f"max_gap_s must be a finite number > 0, got {max_gap_s!r}")


def extract_plan_labels_from_arrays(
    *,
    sim_t: Any,
    pos: Any,
    direction: Any = None,
    yaw: Any = None,
    speed: Any = None,
    vel: Any = None,
    segment: Sequence[Any] | None = None,
    t_idxs: Sequence[float] = PLAN_T_IDXS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ego-frame trajectory labels (x, y, yaw, speed) + valid mask from arrays."""
    t_grid = np.asarray(t_idxs, dtype=np.float64)
    _check_plan_grid(t_grid, max_gap_s)
    k = int(t_grid.shape[0])
    t_arr = np.asarray(sim_t, dtype=np.float64).reshape(-1)
    n = int(t_arr.shape[0])
    plan = np.zeros((n, k, PLAN_FEAT), dtype=np.float32)
    mask = np.zeros((n, k), dtype=np.float32)
    if n == 0 or k == 0:
        return plan, mask

    pos_arr = np.asarray(pos, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[0] != n or pos_arr.shape[1] < 2:
        raise ValueError(f"pos must have shape ({n}, >=2), got {pos_arr.shape}")
    pos_xy = pos_arr[:, :2]

    theta = np.full((n,), np.nan, dtype=np.float64)
    if yaw is not None:
        yaw_arr = np.asarray(yaw, dtype=np.float64).reshape(-1)
        if yaw_arr.shape[0] != n:
            raise ValueError(f"yaw length {yaw_arr.shape[0]} != {n}")
        finite_y = np.isfinite(yaw_arr)
        theta[finite_y] = wrap_yaw(yaw_arr[finite_y])
    elif direction is not None:
        dir_arr = np.asarray(direction, dtype=np.float64)
        if dir_arr.ndim != 2 or dir_arr.shape[0] != n or dir_arr.shape[1] < 2:
            raise ValueError(f"direction must have shape ({n}, >=2), got {dir_arr.shape}")
        dx, dy = dir_arr[:, 0], dir_arr[:, 1]
        norm = np.hypot(dx, dy)
        ok_d = np.isfinite(dx) & np.isfinite(dy) & (norm >= 1e-6)
        theta[ok_d] = wrap_yaw(np.arctan2(dy[ok_d], dx[ok_d]))
    else:
        raise ValueError("either direction or yaw must be provided")

    if speed is not None:
        sp_arr = np.asarray(speed, dtype=np.float64).reshape(-1)
        if sp_arr.shape[0] != n:
            raise ValueError(f"speed length {sp_arr.shape[0]} != {n}")
    elif vel is not None:
        vel_arr = np.asarray(vel, dtype=np.float64)
        if vel_arr.ndim != 2 or vel_arr.shape[0] != n or vel_arr.shape[1] < 2:
            raise ValueError(f"vel must have shape ({n}, >=2), got {vel_arr.shape}")
        sp_arr = np.hypot(vel_arr[:, 0], vel_arr[:, 1])
    else:
        raise ValueError("either speed or vel must be provided")

    valid_frame = (
        np.isfinite(t_arr)
        & np.isfinite(pos_xy[:, 0])
        & np.isfinite(pos_xy[:, 1])
        & np.isfinite(theta)
        & np.isfinite(sp_arr)
    )

    gap_limit = float(max_gap_s)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not valid_frame[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and valid_frame[j + 1]:
            dt = float(t_arr[j + 1] - t_arr[j])
            if dt <= 0.0 or dt > gap_limit:  # duplicate timestamps (dt == 0) split the run cleanly
                break
            if segment is not None and segment[j + 1] != segment[j]:
                break
            j += 1
        runs.append((i, j))
        i = j + 1

    for run_start, run_end in runs:
        run_t = t_arr[run_start : run_end + 1]
        run_len = run_end - run_start + 1
        t_last = float(run_t[-1])

        for local_i in range(run_len):
            idx = run_start + local_i
            t0 = float(t_arr[idx])
            p0 = (float(pos_xy[idx, 0]), float(pos_xy[idx, 1]))
            th0 = float(theta[idx])
            dir0 = (math.cos(th0), math.sin(th0))

            for step_k in range(k):
                dt_h = float(t_grid[step_k])
                if dt_h < 0.0:
                    continue
                t_target = t0 + dt_h
                if t_target > t_last + 1e-12:
                    break
                if dt_h == 0.0:
                    sp0 = float(sp_arr[idx])
                    if not _f32_finite(sp0):
                        continue
                    plan[idx, step_k, 0] = 0.0
                    plan[idx, step_k, 1] = 0.0
                    plan[idx, step_k, 2] = 0.0
                    plan[idx, step_k, 3] = sp0
                    mask[idx, step_k] = 1.0
                    continue

                rel = int(np.searchsorted(run_t[local_i:], t_target, side="right")) - 1
                rel = max(0, min(rel, run_len - 1 - local_i))
                lo = run_start + local_i + rel
                hi = min(lo + 1, run_end)
                t_lo = float(t_arr[lo])
                t_hi = float(t_arr[hi])
                if hi == lo or t_hi <= t_lo:
                    alpha = 0.0
                else:
                    alpha = max(0.0, min(1.0, (t_target - t_lo) / (t_hi - t_lo)))

                wx = (1.0 - alpha) * float(pos_xy[lo, 0]) + alpha * float(pos_xy[hi, 0])
                wy = (1.0 - alpha) * float(pos_xy[lo, 1]) + alpha * float(pos_xy[hi, 1])
                ego_xy = world_to_ego((wx, wy), p0, dir0)
                if ego_xy is None:
                    continue
                dth = float(wrap_yaw(float(theta[hi]) - float(theta[lo])))
                th_interp = float(wrap_yaw(float(theta[lo]) + alpha * dth))
                yaw_rel = float(wrap_yaw(th_interp - th0))
                sp_interp = (1.0 - alpha) * float(sp_arr[lo]) + alpha * float(sp_arr[hi])

                ex, ey = float(ego_xy[0]), float(ego_xy[1])
                if not _f32_finite(ex, ey, yaw_rel, sp_interp):
                    continue
                plan[idx, step_k, 0] = ex
                plan[idx, step_k, 1] = ey
                plan[idx, step_k, 2] = yaw_rel
                plan[idx, step_k, 3] = sp_interp
                mask[idx, step_k] = 1.0

    return plan, mask


def _bracket_t(t_grid: np.ndarray, t_query: float) -> tuple[int, int] | None:
    if not math.isfinite(t_query) or t_grid.size < 2:
        return None
    if t_query <= float(t_grid[0]) or t_query > float(t_grid[-1]) + 1e-12:
        return None
    hi = int(np.searchsorted(t_grid, t_query, side="left"))
    hi = max(1, min(hi, int(t_grid.size) - 1))
    lo = hi - 1
    return lo, hi


def extract_lookahead_action(
    plan_xyys: Any,
    plan_mask: Any,
    steer_lookahead_s: float = DEFAULT_STEER_LOOKAHEAD_S,
    accel_lookahead_s: float = DEFAULT_ACCEL_LOOKAHEAD_S,
    *,
    t_idxs: Sequence[float] = PLAN_T_IDXS,
    min_speed_mps: float = DEFAULT_MIN_SPEED_MPS,
) -> dict[str, float]:
    """Extract desired (a_lat, a_lon, curvature) from a single (K, 4) plan + mask."""
    plan = np.asarray(plan_xyys, dtype=np.float64)
    mask = np.asarray(plan_mask, dtype=np.float64).reshape(-1)
    t_grid = np.asarray(t_idxs, dtype=np.float64).reshape(-1)
    _check_t_grid(t_grid)
    if plan.ndim != 2 or plan.shape[0] != t_grid.shape[0] or plan.shape[1] < PLAN_FEAT:
        raise ValueError(f"plan_xyys must have shape ({t_grid.shape[0]}, >=4), got {plan.shape}")
    if mask.shape[0] != t_grid.shape[0]:
        raise ValueError(f"plan_mask length {mask.shape[0]} != {t_grid.shape[0]}")

    a_lat = 0.0
    curvature = 0.0
    valid_lat = 0.0
    b_lat = _bracket_t(t_grid, float(steer_lookahead_s))
    if b_lat is not None:
        lo, hi = b_lat
        dt = float(t_grid[hi] - t_grid[lo])
        if (
            dt > 1e-9
            and mask[lo] >= 0.5
            and mask[hi] >= 0.5
            and np.isfinite(plan[lo, 2])
            and np.isfinite(plan[hi, 2])
            and np.isfinite(plan[lo, 3])
            and np.isfinite(plan[hi, 3])
        ):
            dyaw = float(wrap_yaw(float(plan[hi, 2]) - float(plan[lo, 2])))
            yaw_rate = dyaw / dt
            alpha = max(0.0, min(1.0, (float(steer_lookahead_s) - float(t_grid[lo])) / dt))
            v_at = (1.0 - alpha) * float(plan[lo, 3]) + alpha * float(plan[hi, 3])
            a_lat_c = v_at * yaw_rate
            curv_c = float(lat_accel_to_curvature(a_lat_c, v_at, min_speed_mps=min_speed_mps))
            if math.isfinite(a_lat_c) and math.isfinite(curv_c):
                a_lat = a_lat_c
                curvature = curv_c
                valid_lat = 1.0

    a_lon = 0.0
    valid_lon = 0.0
    b_lon = _bracket_t(t_grid, float(accel_lookahead_s))
    if b_lon is not None:
        lo, hi = b_lon
        dt = float(t_grid[hi] - t_grid[lo])
        if (
            dt > 1e-9
            and mask[lo] >= 0.5
            and mask[hi] >= 0.5
            and np.isfinite(plan[lo, 3])
            and np.isfinite(plan[hi, 3])
        ):
            a_lon_c = (float(plan[hi, 3]) - float(plan[lo, 3])) / dt
            if math.isfinite(a_lon_c):
                a_lon = a_lon_c
                valid_lon = 1.0

    return {
        "a_lat": float(a_lat),
        "a_lon": float(a_lon),
        "curvature": float(curvature),
        "valid_lat": float(valid_lat),
        "valid_lon": float(valid_lon),
    }


def _clip_key(row: Mapping[str, Any]) -> tuple[str, str]:
    """Session-level clip key (same convention as laplace_loss._row_clip_key: ``segment`` excluded)."""
    from pathlib import Path as _Path

    root = str(row.get("source_root") or row.get("clip_root") or row.get("root") or "")
    sess = str(
        row.get("session")
        or row.get("session_id")
        or row.get("clip")
        or row.get("clip_id")
        or row.get("run")
        or ""
    )
    if not root and not sess:
        for path_key in ("strip", "frame", "image", "path", "state_path"):
            val = row.get(path_key)
            if isinstance(val, str) and val:
                root = str(_Path(val).parent)
                break
    return (root, sess)


def _row_anchor_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    t = _num(ego.get("sim_t"))
    if t is None:
        t = _num(row.get("sim_t"))
    if t is None:
        t = _num(row.get("t"))
    return (*_clip_key(row), row.get("i"), None if t is None else round(float(t), 6))


def attach_plan_targets(
    state_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[Any],
    *,
    t_idxs: Sequence[float] = PLAN_T_IDXS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
    steer_lookahead_s: float = DEFAULT_STEER_LOOKAHEAD_S,
    accel_lookahead_s: float = DEFAULT_ACCEL_LOOKAHEAD_S,
) -> dict[str, int]:
    """Attach opt-in ``--plan-head`` targets to training ``rows`` (only called when the plan head is on).

    Writes ``plan_traj`` (K, 4) float32, ``plan_mask`` (K,) float32, ``plan_action`` (a_lat, a_lon)
    float32 and ``plan_action_valid`` (valid_lat, valid_lon) float32 on each dict row. Plans are
    extracted per clip from ``state_rows`` (the full recording, so dropped training frames still
    fill the future) and matched to training rows by clip + ``i`` + ego time. Rows with no match
    get an all-zero mask (no pull).
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for srow in state_rows:
        if isinstance(srow, Mapping):
            groups.setdefault(_clip_key(srow), []).append(srow)
    table: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    k = len(t_idxs)
    valid_steps = 0
    for clip_rows in groups.values():
        plan, mask = extract_plan_labels(clip_rows, t_idxs=t_idxs, max_gap_s=max_gap_s)
        for idx, srow in enumerate(clip_rows):
            act = extract_lookahead_action(
                plan[idx], mask[idx], steer_lookahead_s=steer_lookahead_s, accel_lookahead_s=accel_lookahead_s, t_idxs=t_idxs
            )
            table[_row_anchor_key(srow)] = (
                plan[idx].astype(np.float32),
                mask[idx].astype(np.float32),
                np.asarray([act["a_lat"], act["a_lon"]], dtype=np.float32),
                np.asarray([act["valid_lat"], act["valid_lon"]], dtype=np.float32),
            )
    attached = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        hit = table.get(_row_anchor_key(row))
        if hit is None:
            hit = (
                np.zeros((k, PLAN_FEAT), dtype=np.float32),
                np.zeros((k,), dtype=np.float32),
                np.zeros((2,), dtype=np.float32),
                np.zeros((2,), dtype=np.float32),
            )
        else:
            attached += 1
            valid_steps += int((hit[1] > 0.5).sum())
        row["plan_traj"], row["plan_mask"], row["plan_action"], row["plan_action_valid"] = (a.copy() for a in hit)
    return {"rows": len(rows), "attached": attached, "valid_steps": valid_steps}
