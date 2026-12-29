"""Corridor closing-speed and TTC consumer from 3D scene-flow velocity (vel_3d).

Breakthrough P6 PR 2: reads live ego-frame 3D relative velocities (vel_3d) and
dynamic probabilities (p_dyn) inside the forward driving corridor to estimate
closing speed, TTC, and conservative AEB severity.

Pure NumPy/stdlib module: zero imports of rv_far_view/rvcomp/pixlean or torch,
keeping safety-path isolation intact while leaving checksum-pinned cipv.py untouched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

_AEB_RANK = {None: -1, "off": 0, "warn": 1, "brake": 2}


@dataclass(frozen=True)
class CorridorClosingEstimate:
    """Closing-speed and TTC estimate derived from 3D scene flow inside the corridor."""

    closing_speed_mps: float | None
    range_m: float | None
    ttc_s: float | None
    aeb: str | None  # off | warn | brake; None when ego_speed_mps is unknown
    n_points: int
    source: str = "sceneflow_vel3d"


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def estimate_corridor_closing_speed(
    pts_ego: np.ndarray,
    vel_3d_ego: np.ndarray,
    *,
    p_dyn: np.ndarray | None = None,
    ego_speed_mps: float | None,
    p_dyn_thresh: float = 0.5,
    path_width: float = 2.0,
    margin_m: float = 0.4,
    min_y: float = 4.0,
    max_y: float = 100.0,
    z_min_m: float = 0.15,
    z_max_m: float = 3.5,
    min_points: int = 8,
    min_closing_mps: float = 0.05,
    near_band_m: float = 3.0,
    ttc_warn_s: float = 2.5,
    ttc_brake_s: float = 1.2,
) -> CorridorClosingEstimate:
    """Estimate closing speed and TTC from ego-frame 3D points and relative velocities.

    GVD ego frame: +X right, +Y forward, +Z up.
    vel_3d_ego is relative velocity of the observed point wrt ego (m/s), so a
    closing lead or cut-in vehicle has negative radial velocity along its ray
    (closing_mps = -dot(vel_3d_ego, ray_hat) > 0).
    """
    if isinstance(p_dyn_thresh, bool) or not (0.0 < float(p_dyn_thresh) < 1.0):
        raise ValueError(f"p_dyn_thresh must be in (0, 1), got {p_dyn_thresh!r}")
    pts = np.asarray(pts_ego, dtype=np.float64).reshape(-1, 3)
    vel = np.asarray(vel_3d_ego, dtype=np.float64).reshape(-1, 3)
    if pts.shape != vel.shape:
        raise ValueError(f"pts_ego shape {pts.shape} disagrees with vel_3d_ego shape {vel.shape}")

    ego_v = _finite_float(ego_speed_mps)
    if pts.shape[0] == 0:
        return CorridorClosingEstimate(
            closing_speed_mps=None,
            range_m=None,
            ttc_s=None,
            aeb=None if ego_v is None else "off",
            n_points=0,
            source="none",
        )

    valid = np.all(np.isfinite(pts), axis=1) & np.all(np.isfinite(vel), axis=1)
    if p_dyn is not None:
        pd = np.asarray(p_dyn).reshape(-1)
        if pd.shape[0] != pts.shape[0]:
            raise ValueError(f"p_dyn length {pd.shape[0]} disagrees with pts_ego length {pts.shape[0]}")
        if np.issubdtype(pd.dtype, np.floating):
            valid &= np.isfinite(pd) & (pd > float(p_dyn_thresh))
        else:
            valid &= pd.astype(bool)

    half = float(path_width) / 2.0 + float(margin_m)
    in_corridor = (
        valid
        & (np.abs(pts[:, 0]) <= half)
        & (pts[:, 1] >= float(min_y))
        & (pts[:, 1] <= float(max_y))
        & (pts[:, 2] >= float(z_min_m))
        & (pts[:, 2] <= float(z_max_m))
    )
    n_pts = int(in_corridor.sum())
    if n_pts < int(min_points):
        return CorridorClosingEstimate(
            closing_speed_mps=None,
            range_m=None,
            ttc_s=None,
            aeb=None if ego_v is None else "off",
            n_points=n_pts,
            source="none",
        )

    c_pts = pts[in_corridor]
    c_vel = vel[in_corridor]
    # Focus on the closest in-corridor object face (10th percentile of forward Y)
    y_near = float(np.percentile(c_pts[:, 1], 10.0))
    near_mask = c_pts[:, 1] <= (y_near + float(near_band_m))
    if int(near_mask.sum()) >= max(1, int(min_points) // 2):
        c_pts = c_pts[near_mask]
        c_vel = c_vel[near_mask]

    norms = np.linalg.norm(c_pts, axis=1, keepdims=True)
    rays = c_pts / np.maximum(norms, 1e-9)
    closing_arr = -np.sum(c_vel * rays, axis=1)
    closing_med = float(np.median(closing_arr))

    # Unknown ego speed: never invent TTC or AEB state.
    if ego_v is None:
        return CorridorClosingEstimate(
            closing_speed_mps=closing_med if closing_med > float(min_closing_mps) else None,
            range_m=y_near,
            ttc_s=None,
            aeb=None,
            n_points=n_pts,
            source="sceneflow_vel3d",
        )
    # Near-zero measured ego speed: no invented TTC/AEB (matches cipv.py).
    if ego_v <= 0.05:
        return CorridorClosingEstimate(
            closing_speed_mps=closing_med if closing_med > float(min_closing_mps) else None,
            range_m=y_near,
            ttc_s=None,
            aeb="off",
            n_points=n_pts,
            source="sceneflow_vel3d",
        )
    if closing_med <= float(min_closing_mps):
        return CorridorClosingEstimate(
            closing_speed_mps=0.0,
            range_m=y_near,
            ttc_s=None,
            aeb="off",
            n_points=n_pts,
            source="sceneflow_vel3d",
        )

    ttc = float(y_near / closing_med)
    aeb = "off"
    if ttc < float(ttc_brake_s):
        aeb = "brake"
    elif ttc < float(ttc_warn_s):
        aeb = "warn"
    return CorridorClosingEstimate(
        closing_speed_mps=closing_med,
        range_m=y_near,
        ttc_s=ttc,
        aeb=aeb,
        n_points=n_pts,
        source="sceneflow_vel3d",
    )


def fuse_cipv_and_sceneflow(
    cipv_ttc: float | None,
    cipv_aeb: str | None,
    sf_est: CorridorClosingEstimate | None,
) -> tuple[float | None, str | None]:
    """Strictly conservative fusion of CIPV and scene-flow closing estimates.

    Never relaxes AEB severity (brake > warn > off) and never increases TTC.
    When cipv_aeb is None (unknown ego speed), preserves (None, None).
    """
    if cipv_aeb is None:
        return None, None
    if sf_est is None or sf_est.aeb is None:
        return cipv_ttc, cipv_aeb

    base_rank = _AEB_RANK.get(cipv_aeb, 0)
    sf_rank = _AEB_RANK.get(sf_est.aeb, 0)
    eff_aeb = sf_est.aeb if sf_rank > base_rank else cipv_aeb

    c_ttc = _finite_float(cipv_ttc)
    s_ttc = _finite_float(sf_est.ttc_s)
    if c_ttc is None:
        eff_ttc = s_ttc
    elif s_ttc is None:
        eff_ttc = c_ttc
    else:
        eff_ttc = min(c_ttc, s_ttc)
    return eff_ttc, eff_aeb


__all__ = [
    "CorridorClosingEstimate",
    "estimate_corridor_closing_speed",
    "fuse_cipv_and_sceneflow",
]
