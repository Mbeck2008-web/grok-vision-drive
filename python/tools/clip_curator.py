"""Read-only 8-camera BeamNG clip quality & diversity scorer + box-cache rotation planner.

Design guarantees:
- Pure stdlib + NumPy (zero torch, cv2, beamngpy, or safety-path imports).
- Strictly read-only on clip directories: never deletes, moves, or modifies any clip files.
  Rotation plans are always dry-run JSON/text recommendations for syncing when Desktop-IQU45
  is online.
- NaN/Inf/malformed-JSONL safe: corrupt rows are counted and skipped without crashing.
- Deterministic: identical inputs produce bit-identical scores and rotation plans.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence, AbstractSet

import numpy as np

CANONICAL_8_CAMS: tuple[str, ...] = (
    "main",
    "narrow",
    "wide",
    "pillarL",
    "pillarR",
    "repeatL",
    "repeatR",
    "rear",
)

FRAME_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".npy"}
)

TUNNEL_OVERPASS_KEYWORDS: tuple[str, ...] = (
    "tunnel",
    "overpass",
    "underpass",
    "bridge",
    "viaduct",
    "interchange",
    "skyway",
)

BYTES_PER_GB: float = float(1024 ** 3)  # GiB for exact disk-budget math

_SPEED_STOPPED_MAX_MPS = 1.0
_SPEED_LOW_MAX_MPS = 8.0
_SPEED_MID_MAX_MPS = 18.0

_YAW_TURN_RAD_S = 0.08
_YAW_SHARP_RAD_S = 0.25
_CURV_SHARP_INV_M = 0.025

_STOPPED_TRAFFIC_MAX_MPS = 1.0
_STOPPED_TRAFFIC_MAX_DIST_M = 80.0

_ELEVATION_OVERPASS_SPAN_M = 6.0
_ELEVATION_HIGH_SPAN_M = 14.0
_GRADE_OVERPASS_MIN = 0.04


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError, TypeError):
        # e.g. a 400-digit JSON integer literal: too large for a float -> invalid value.
        return False


def _safe_float(val: Any) -> float | None:
    if _is_finite_number(val):
        try:
            return float(val)
        except (OverflowError, ValueError, TypeError):
            return None
    return None


def _safe_vec3(val: Any) -> tuple[float, float, float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 3:
        return None
    x = _safe_float(val[0])
    y = _safe_float(val[1])
    z = _safe_float(val[2])
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


_MAX_FINITE = sys.float_info.max
_MAX_TRAFFIC_PLACED = 1_000_000_000


def _finite_or(x: float, fallback: float = 0.0) -> float:
    """Return x as float when finite, else fallback (never leaks NaN/Inf)."""
    try:
        xf = float(x)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return xf if math.isfinite(xf) else fallback


def _safe_hypot(x: float, y: float) -> float | None:
    """hypot that never overflows: falls back to scaled computation, None if not finite."""
    h = math.hypot(x, y)
    if math.isfinite(h):
        return h
    m = max(abs(x), abs(y))
    if not math.isfinite(m) or m == 0.0:
        return None
    h = m * math.hypot(x / m, y / m)
    # True magnitude may exceed the float range: clamp to the largest finite float.
    return h if math.isfinite(h) else _MAX_FINITE


def _cp1252_safe(text: str) -> str:
    """Escape characters not representable in cp1252 so Windows consoles never raise."""
    return text.encode("cp1252", errors="backslashreplace").decode("cp1252")


@dataclass(frozen=True)
class ScoringWeights:
    """Component weights for composite clip quality score (auto-normalized to sum to 1)."""

    cam_completeness: float = 0.25
    speed_coverage: float = 0.20
    turn_diversity: float = 0.20
    traffic_stopped: float = 0.20
    tunnel_overpass: float = 0.15

    def __post_init__(self) -> None:
        vals = (
            self.cam_completeness,
            self.speed_coverage,
            self.turn_diversity,
            self.traffic_stopped,
            self.tunnel_overpass,
        )
        for name, v in zip(
            ("cam_completeness", "speed_coverage", "turn_diversity", "traffic_stopped", "tunnel_overpass"),
            vals,
        ):
            if not _is_finite_number(v) or float(v) < 0.0:
                raise ValueError(f"weight {name} must be finite and >= 0, got {v!r}")
        total = float(sum(vals))
        if total <= 0.0:
            raise ValueError("at least one scoring weight must be > 0")

    def normalized(self) -> tuple[float, float, float, float, float]:
        vals = (
            float(self.cam_completeness),
            float(self.speed_coverage),
            float(self.turn_diversity),
            float(self.traffic_stopped),
            float(self.tunnel_overpass),
        )
        # Scale by the max weight first so huge finite weights (e.g. 1e308) never overflow the sum.
        m = max(vals)
        scaled = tuple(v / m for v in vals)
        s = sum(scaled)
        return (scaled[0] / s, scaled[1] / s, scaled[2] / s, scaled[3] / s, scaled[4] / s)


@dataclass(frozen=True)
class ClipScore:
    """Read-only quality, diversity, and disk-footprint assessment of one BeamNG clip."""

    clip_id: str
    path: str
    valid: bool
    invalid_reasons: tuple[str, ...]
    disk_bytes: int
    disk_gb: float
    map_name: str
    edge_case: str
    duration_s: float
    frame_rows: int
    malformed_rows: int
    present_cams: tuple[str, ...]
    missing_cams: tuple[str, ...]
    cam_frame_counts: dict[str, int]
    has_all_8_cams: bool
    has_cameras_json: bool
    has_state_jsonl: bool
    has_gt_jsonl: bool
    has_depth: bool
    has_sem: bool
    speed_bins: dict[str, float]
    speed_min_mps: float
    speed_median_mps: float
    speed_max_mps: float
    left_turn_frac: float
    right_turn_frac: float
    sharp_turn_frac: float
    max_abs_yaw_rate: float
    traffic_frame_frac: float
    max_traffic_count: int
    stopped_car_frames: int
    stopped_car_present: bool
    elevation_span_m: float
    max_abs_grade: float
    tunnel_overpass_signals: tuple[str, ...]
    tunnel_overpass_present: bool
    cam_completeness_score: float
    speed_coverage_score: float
    turn_diversity_score: float
    traffic_score: float
    tunnel_overpass_score: float
    quality_score: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["invalid_reasons"] = list(self.invalid_reasons)
        d["present_cams"] = list(self.present_cams)
        d["missing_cams"] = list(self.missing_cams)
        d["tunnel_overpass_signals"] = list(self.tunnel_overpass_signals)
        return d


@dataclass(frozen=True)
class RotationEntry:
    """One clip decision inside a dry-run box-cache rotation plan."""

    clip_id: str
    path: str
    action: str  # "keep" | "sync" | "evict" | "skip"
    disk_bytes: int
    disk_gb: float
    quality_score: float
    marginal_gain: float
    reason: str


@dataclass(frozen=True)
class RotationPlan:
    """Dry-run box-cache rotation plan (never deletes or modifies any files)."""

    dry_run: bool
    budget_gb: float
    budget_bytes: int
    diversity_weight: float
    require_8cam: bool
    total_selected_bytes: int
    total_selected_gb: float
    transfer_in_bytes: int
    transfer_in_gb: float
    reclaim_bytes: int
    reclaim_gb: float
    portfolio_score: float
    keep_on_box: tuple[RotationEntry, ...]
    sync_to_box: tuple[RotationEntry, ...]
    evict_from_box: tuple[RotationEntry, ...]
    skipped: tuple[RotationEntry, ...]
    coverage_summary: dict[str, Any] = field(default_factory=dict)

    def selected_clip_ids(self) -> tuple[str, ...]:
        return tuple(e.clip_id for e in (*self.keep_on_box, *self.sync_to_box))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "budget_gb": self.budget_gb,
            "budget_bytes": self.budget_bytes,
            "diversity_weight": self.diversity_weight,
            "require_8cam": self.require_8cam,
            "total_selected_bytes": self.total_selected_bytes,
            "total_selected_gb": self.total_selected_gb,
            "transfer_in_bytes": self.transfer_in_bytes,
            "transfer_in_gb": self.transfer_in_gb,
            "reclaim_bytes": self.reclaim_bytes,
            "reclaim_gb": self.reclaim_gb,
            "portfolio_score": self.portfolio_score,
            "keep_on_box": [asdict(e) for e in self.keep_on_box],
            "sync_to_box": [asdict(e) for e in self.sync_to_box],
            "evict_from_box": [asdict(e) for e in self.evict_from_box],
            "skipped": [asdict(e) for e in self.skipped],
            "coverage_summary": dict(self.coverage_summary),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)


def measure_dir_bytes(root: Path) -> int:
    """Read-only exact disk size in bytes under ``root`` (does not follow symlinks)."""
    total = 0
    if not root.exists():
        return 0
    if root.is_file() or root.is_symlink():
        try:
            return int(root.lstat().st_size)
        except OSError:
            return 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if os.path.isfile(fp) or os.path.islink(fp):
                total += int(st.st_size)
    return total


def _count_cam_frames(cam_dir: Path) -> int:
    if not cam_dir.is_dir():
        return 0
    count = 0
    for _dirpath, _dirnames, filenames in os.walk(cam_dir, followlinks=False):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext in FRAME_EXTENSIONS:
                count += 1
    return count


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, json.JSONDecodeError, ValueError, RecursionError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _extract_keywords(text: str) -> list[str]:
    low = text.lower()
    return [kw for kw in TUNNEL_OVERPASS_KEYWORDS if kw in low]


def _score_speed_coverage(speeds: np.ndarray) -> tuple[float, dict[str, float], float, float, float]:
    empty_bins = {"stopped": 0.0, "low": 0.0, "mid": 0.0, "high": 0.0}
    if speeds.size == 0:
        return 0.0, empty_bins, 0.0, 0.0, 0.0
    n = float(speeds.size)
    c_stop = int(np.sum(speeds < _SPEED_STOPPED_MAX_MPS))
    c_low = int(np.sum((speeds >= _SPEED_STOPPED_MAX_MPS) & (speeds < _SPEED_LOW_MAX_MPS)))
    c_mid = int(np.sum((speeds >= _SPEED_LOW_MAX_MPS) & (speeds < _SPEED_MID_MAX_MPS)))
    c_high = int(np.sum(speeds >= _SPEED_MID_MAX_MPS))
    bins = {
        "stopped": round(c_stop / n, 4),
        "low": round(c_low / n, 4),
        "mid": round(c_mid / n, 4),
        "high": round(c_high / n, 4),
    }
    min_frames = max(1, min(3, int(math.ceil(0.03 * n))))
    covered_bins = sum(1 for c in (c_stop, c_low, c_mid, c_high) if c >= min_frames)
    bin_cov = covered_bins / 4.0
    with np.errstate(over="ignore", invalid="ignore"):
        p05, p50, p95 = (float(v) for v in np.percentile(speeds, [5.0, 50.0, 95.0]))
    p05 = _finite_or(p05, float(np.min(speeds)))
    p50 = _finite_or(p50, float(np.min(speeds)))
    p95 = _finite_or(p95, float(np.max(speeds)))
    spread = p95 - p05
    if not math.isfinite(spread):
        spread = 20.0  # overflowed spread is certainly >= 20 m/s
    range_norm = _clamp01(spread / 20.0)
    score = _clamp01(0.65 * bin_cov + 0.35 * range_norm)
    return (
        round(score, 4),
        bins,
        round(_finite_or(float(np.min(speeds))), 3),
        round(_finite_or(p50), 3),
        round(_finite_or(float(np.max(speeds))), 3),
    )


def _score_turn_diversity(
    yaw_rates: np.ndarray,
    speeds: np.ndarray,
    steer_angles_deg: np.ndarray,
) -> tuple[float, float, float, float, float]:
    if yaw_rates.size == 0 and steer_angles_deg.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    if yaw_rates.size > 0:
        n = float(yaw_rates.size)
        left_mask = yaw_rates > _YAW_TURN_RAD_S
        right_mask = yaw_rates < -_YAW_TURN_RAD_S
        left_frac = float(np.sum(left_mask)) / n
        right_frac = float(np.sum(right_mask)) / n
        abs_yr = np.abs(yaw_rates)
        max_abs_yr = float(np.max(abs_yr))
        p95_yr = float(np.percentile(abs_yr, 95.0))
        if speeds.size == yaw_rates.size:
            denom = np.maximum(speeds, 2.0)
            curv = abs_yr / denom
            sharp_mask = (abs_yr >= _YAW_SHARP_RAD_S) | ((speeds >= 1.0) & (curv >= _CURV_SHARP_INV_M))
        else:
            sharp_mask = abs_yr >= _YAW_SHARP_RAD_S
        sharp_frac = float(np.sum(sharp_mask)) / n
    else:
        n = float(steer_angles_deg.size)
        left_frac = float(np.sum(steer_angles_deg < -12.0)) / n
        right_frac = float(np.sum(steer_angles_deg > 12.0)) / n
        sharp_frac = float(np.sum(np.abs(steer_angles_deg) >= 45.0)) / n
        max_abs_yr = 0.0
        p95_yr = min(0.6, float(np.percentile(np.abs(steer_angles_deg), 95.0)) / 90.0)

    # Reward both directions (left + right turns) and sharp curvature exposure.
    has_left = _clamp01(left_frac / 0.05)
    has_right = _clamp01(right_frac / 0.05)
    lr_cov = 0.5 * (has_left + has_right)
    sharp_cov = _clamp01(sharp_frac / 0.05)
    p95_norm = _clamp01(p95_yr / 0.35)
    score = _clamp01(0.40 * lr_cov + 0.35 * sharp_cov + 0.25 * p95_norm)
    return (
        round(score, 4),
        round(left_frac, 4),
        round(right_frac, 4),
        round(sharp_frac, 4),
        round(max_abs_yr, 4),
    )


def _score_traffic(
    n_rows: int,
    traffic_frames: int,
    max_traffic_count: int,
    stopped_car_frames: int,
    tag_traffic_placed: int,
    edge_case: str,
) -> tuple[float, float, int, int, bool]:
    eff_max_traffic = max(max_traffic_count, max(0, tag_traffic_placed))
    traffic_frac = (float(traffic_frames) / float(n_rows)) if n_rows > 0 else 0.0
    if traffic_frames == 0 and tag_traffic_placed > 0:
        # Metadata reports traffic placed even when state.jsonl traffic field wasn't populated.
        traffic_frac = 0.15
    stopped_present = stopped_car_frames > 0 or ("stopped" in edge_case.lower())
    frac_term = _clamp01(traffic_frac / 0.30)
    count_term = _clamp01(float(eff_max_traffic) / 6.0)
    stopped_bonus = 0.35 if stopped_present else 0.0
    score = _clamp01(0.40 * frac_term + 0.25 * count_term + stopped_bonus)
    return (
        round(score, 4),
        round(traffic_frac, 4),
        int(eff_max_traffic),
        int(stopped_car_frames),
        bool(stopped_present),
    )


def _score_tunnel_overpass(
    z_values: np.ndarray,
    xy_positions: np.ndarray,
    explicit_signals: list[str],
) -> tuple[float, float, float, tuple[str, ...], bool]:
    signals: list[str] = sorted(set(explicit_signals))
    z_span = 0.0
    max_grade = 0.0
    if z_values.size >= 2:
        with np.errstate(over="ignore", invalid="ignore"):
            z_span = float(np.max(z_values) - np.min(z_values))
        if not math.isfinite(z_span):
            # e.g. z=-1e308 .. +1e308: the true span overflows; clamp to the largest finite float.
            z_span = _MAX_FINITE if z_span > 0.0 else 0.0
        if xy_positions.shape[0] == z_values.size:
            with np.errstate(over="ignore", invalid="ignore"):
                dxy = np.diff(xy_positions, axis=0)
                ds = np.hypot(dxy[:, 0], dxy[:, 1])
                dz = np.abs(np.diff(z_values))
            # Aggregate over >= 5m horizontal windows to avoid single-frame suspension bounce.
            acc_s = 0.0
            acc_z = 0.0
            for s_i, z_i in zip(ds, dz):
                if not (math.isfinite(float(s_i)) and math.isfinite(float(z_i))):
                    continue
                acc_s = min(acc_s + float(s_i), _MAX_FINITE)
                acc_z = min(acc_z + float(z_i), _MAX_FINITE)
                if acc_s >= 5.0:
                    g = acc_z / acc_s
                    if math.isfinite(g) and g > max_grade:
                        max_grade = g
                    elif not math.isfinite(g):
                        max_grade = _MAX_FINITE
                    acc_s = 0.0
                    acc_z = 0.0

    has_explicit = len(signals) > 0
    if z_span >= _ELEVATION_OVERPASS_SPAN_M:
        signals.append(f"elevation_span:{z_span:.1f}m")
    if max_grade >= _GRADE_OVERPASS_MIN:
        signals.append(f"grade:{max_grade:.3f}")

    if has_explicit:
        score = 1.0
    else:
        span_term = _clamp01((z_span - 2.0) / (_ELEVATION_HIGH_SPAN_M - 2.0)) if z_span > 2.0 else 0.0
        grade_term = _clamp01(max_grade / 0.10) if max_grade >= _GRADE_OVERPASS_MIN else 0.0
        # Elevation/grade alone is a proxy for ramps/overpasses, capped below explicit tag confirmation.
        score = _clamp01(min(0.75, 0.50 * span_term + 0.35 * grade_term))

    present = has_explicit or (z_span >= _ELEVATION_OVERPASS_SPAN_M) or (max_grade >= _GRADE_OVERPASS_MIN)
    return (
        round(score, 4),
        round(z_span, 3),
        round(max_grade, 4),
        tuple(signals),
        bool(present),
    )


def score_clip_dir(
    clip_dir: Path | str,
    *,
    weights: ScoringWeights | None = None,
    clip_id: str | None = None,
    disk_bytes_override: int | None = None,
) -> ClipScore:
    """Inspect a BeamNG clip directory strictly read-only and compute quality + diversity scores."""
    w = weights if weights is not None else ScoringWeights()
    root = Path(clip_dir)
    cid = clip_id if (clip_id is not None and clip_id.strip()) else root.name

    invalid_reasons: list[str] = []
    if not root.is_dir():
        invalid_reasons.append("missing_clip_dir")
        return ClipScore(
            clip_id=cid,
            path=str(root),
            valid=False,
            invalid_reasons=tuple(invalid_reasons),
            disk_bytes=0,
            disk_gb=0.0,
            map_name="unknown",
            edge_case="unknown",
            duration_s=0.0,
            frame_rows=0,
            malformed_rows=0,
            present_cams=(),
            missing_cams=CANONICAL_8_CAMS,
            cam_frame_counts={c: 0 for c in CANONICAL_8_CAMS},
            has_all_8_cams=False,
            has_cameras_json=False,
            has_state_jsonl=False,
            has_gt_jsonl=False,
            has_depth=False,
            has_sem=False,
            speed_bins={"stopped": 0.0, "low": 0.0, "mid": 0.0, "high": 0.0},
            speed_min_mps=0.0,
            speed_median_mps=0.0,
            speed_max_mps=0.0,
            left_turn_frac=0.0,
            right_turn_frac=0.0,
            sharp_turn_frac=0.0,
            max_abs_yaw_rate=0.0,
            traffic_frame_frac=0.0,
            max_traffic_count=0,
            stopped_car_frames=0,
            stopped_car_present=False,
            elevation_span_m=0.0,
            max_abs_grade=0.0,
            tunnel_overpass_signals=(),
            tunnel_overpass_present=False,
            cam_completeness_score=0.0,
            speed_coverage_score=0.0,
            turn_diversity_score=0.0,
            traffic_score=0.0,
            tunnel_overpass_score=0.0,
            quality_score=0.0,
        )

    if disk_bytes_override is not None:
        if isinstance(disk_bytes_override, bool) or not isinstance(disk_bytes_override, (int, np.integer)) or int(disk_bytes_override) < 0:
            raise ValueError(f"disk_bytes_override must be non-negative int, got {disk_bytes_override!r}")
        disk_bytes = int(disk_bytes_override)
    else:
        disk_bytes = measure_dir_bytes(root)
    disk_gb = round(disk_bytes / BYTES_PER_GB, 4)

    has_cameras_json = (root / "cameras.json").is_file()
    has_state_jsonl = (root / "state.jsonl").is_file()
    has_gt_jsonl = (root / "gt.jsonl").is_file()
    if not has_cameras_json:
        invalid_reasons.append("missing_cameras_json")
    if not has_state_jsonl:
        invalid_reasons.append("missing_state_jsonl")

    raw_dir = root / "raw"
    cam_counts: dict[str, int] = {}
    present_cams: list[str] = []
    missing_cams: list[str] = []
    for cam in CANONICAL_8_CAMS:
        cnt = _count_cam_frames(raw_dir / cam) if raw_dir.is_dir() else 0
        cam_counts[cam] = cnt
        if cnt > 0:
            present_cams.append(cam)
        else:
            missing_cams.append(cam)

    has_depth = False
    has_sem = False
    if raw_dir.is_dir():
        try:
            for entry in raw_dir.iterdir():
                if entry.is_dir():
                    if entry.name.endswith("_depth"):
                        has_depth = True
                    elif entry.name.endswith("_sem"):
                        has_sem = True
        except OSError:
            pass

    has_all_8 = len(present_cams) == len(CANONICAL_8_CAMS)
    max_cam_frames = max(cam_counts.values()) if cam_counts else 0
    min_cam_frames = min(cam_counts.values()) if cam_counts else 0
    balance_ratio = (float(min_cam_frames) / float(max_cam_frames)) if (has_all_8 and max_cam_frames > 0) else 0.0
    cam_score = round(_clamp01(0.70 * (len(present_cams) / float(len(CANONICAL_8_CAMS))) + 0.30 * balance_ratio), 4)

    tags = _read_json_dict(root / "clip_tags.json")
    collect = _read_json_dict(root / "collect.json")
    map_name = str(tags.get("map") or "").strip() or "unknown"
    edge_case = str(tags.get("edge_case") or "").strip() or "unknown"
    tag_dur = _safe_float(tags.get("duration_s"))
    collect_dur = _safe_float(collect.get("done_s"))
    # Negative durations are invalid metadata: ignore and fall through / recompute from timestamps.
    if tag_dur is not None and tag_dur < 0.0:
        tag_dur = None
    if collect_dur is not None and collect_dur < 0.0:
        collect_dur = None
    duration_s = tag_dur or collect_dur or 0.0
    tag_traffic_placed = 0
    tp_raw = tags.get("traffic_placed")
    if isinstance(tp_raw, (int, np.integer)) and not isinstance(tp_raw, bool) and tp_raw > 0:
        # Huge integer literals are clamped so later float conversions cannot overflow.
        tag_traffic_placed = min(int(tp_raw), _MAX_TRAFFIC_PLACED)

    explicit_to_signals: list[str] = []
    for kw in _extract_keywords(cid):
        explicit_to_signals.append(f"name:{kw}")
    for key in ("edge_case", "spawn_kind", "edge_case_note", "map"):
        val = tags.get(key)
        if isinstance(val, str):
            for kw in _extract_keywords(val):
                explicit_to_signals.append(f"tag:{kw}")

    speeds_list: list[float] = []
    yaw_rates_list: list[float] = []
    steer_deg_list: list[float] = []
    z_list: list[float] = []
    xy_list: list[tuple[float, float]] = []
    sim_times: list[float] = []
    frame_rows = 0
    malformed_rows = 0
    traffic_frames = 0
    max_traffic_count = 0
    stopped_car_frames = 0

    if has_state_jsonl:
        try:
            with (root / "state.jsonl").open("r", encoding="utf-8-sig", errors="replace") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        malformed_rows += 1
                        continue
                    if not isinstance(row, dict):
                        malformed_rows += 1
                        continue
                    frame_rows += 1

                    if map_name == "unknown" and isinstance(row.get("map"), str) and row["map"].strip():
                        map_name = row["map"].strip()

                    ego = row.get("ego")
                    ego_pos: tuple[float, float, float] | None = None
                    if isinstance(ego, dict):
                        st = _safe_float(ego.get("sim_t"))
                        if st is None:
                            st = _safe_float(row.get("t"))
                        if st is not None:
                            sim_times.append(st)

                        spd = _safe_float(ego.get("speed_mps"))
                        if spd is None:
                            vel = _safe_vec3(ego.get("vel"))
                            if vel is not None:
                                spd = _safe_hypot(vel[0], vel[1])
                        if spd is not None and math.isfinite(spd) and spd >= 0.0:
                            speeds_list.append(spd)

                        yr = _safe_float(ego.get("yaw_rate"))
                        if yr is not None:
                            yaw_rates_list.append(yr)

                        ego_pos = _safe_vec3(ego.get("pos"))
                        if ego_pos is not None:
                            xy_list.append((ego_pos[0], ego_pos[1]))
                            z_list.append(ego_pos[2])

                    wheel = row.get("wheel")
                    if isinstance(wheel, dict):
                        sa = _safe_float(wheel.get("steer_angle_deg"))
                        if sa is not None:
                            steer_deg_list.append(sa)

                    road = row.get("road")
                    if isinstance(road, dict):
                        for rk, rv in road.items():
                            if isinstance(rv, bool) and rv:
                                for kw in _extract_keywords(rk):
                                    explicit_to_signals.append(f"road:{kw}")
                            elif isinstance(rv, str):
                                for kw in _extract_keywords(rv):
                                    explicit_to_signals.append(f"road:{kw}")

                    tr = row.get("traffic")
                    items: list[Any] = []
                    if isinstance(tr, list):
                        items = tr
                    elif isinstance(tr, dict):
                        items = list(tr.values())
                    veh_dicts = [it for it in items if isinstance(it, dict)]
                    if veh_dicts:
                        traffic_frames += 1
                        if len(veh_dicts) > max_traffic_count:
                            max_traffic_count = len(veh_dicts)
                        frame_has_stopped = False
                        for vd in veh_dicts:
                            vspd = _safe_float(vd.get("speed_mps"))
                            if vspd is None:
                                vvel = _safe_vec3(vd.get("vel"))
                                if vvel is not None:
                                    vspd = _safe_hypot(vvel[0], vvel[1])
                            # Negative speeds are invalid, same as ego speed handling.
                            if vspd is None or not math.isfinite(vspd) or vspd < 0.0 or vspd > _STOPPED_TRAFFIC_MAX_MPS:
                                continue
                            vpos = _safe_vec3(vd.get("pos"))
                            if ego_pos is not None and vpos is not None:
                                dist = _safe_hypot(vpos[0] - ego_pos[0], vpos[1] - ego_pos[1])
                                if dist is None or dist > _STOPPED_TRAFFIC_MAX_DIST_M:
                                    continue
                            frame_has_stopped = True
                            break
                        if frame_has_stopped:
                            stopped_car_frames += 1
        except OSError:
            invalid_reasons.append("unreadable_state_jsonl")

    if duration_s <= 0.0 and len(sim_times) >= 2:
        with np.errstate(over="ignore", invalid="ignore"):
            span = float(max(sim_times) - min(sim_times))
        if math.isfinite(span) and span > 0.0:
            duration_s = round(span, 3)

    if frame_rows == 0 and max_cam_frames == 0:
        invalid_reasons.append("empty_clip")

    speeds_arr = np.asarray(speeds_list, dtype=np.float64)
    yr_arr = np.asarray(yaw_rates_list, dtype=np.float64)
    steer_arr = np.asarray(steer_deg_list, dtype=np.float64)
    z_arr = np.asarray(z_list, dtype=np.float64)
    xy_arr = np.asarray(xy_list, dtype=np.float64) if xy_list else np.zeros((0, 2), dtype=np.float64)

    speed_score, speed_bins, sp_min, sp_med, sp_max = _score_speed_coverage(speeds_arr)
    turn_score, left_frac, right_frac, sharp_frac, max_yr = _score_turn_diversity(yr_arr, speeds_arr, steer_arr)
    traffic_score, tr_frac, max_tr, st_frames, st_present = _score_traffic(
        frame_rows,
        traffic_frames,
        max_traffic_count,
        stopped_car_frames,
        tag_traffic_placed,
        edge_case,
    )
    to_score, z_span, max_grade, to_signals, to_present = _score_tunnel_overpass(
        z_arr, xy_arr, explicit_to_signals
    )

    w_cam, w_spd, w_trn, w_trf, w_to = w.normalized()
    raw_quality = (
        w_cam * cam_score
        + w_spd * speed_score
        + w_trn * turn_score
        + w_trf * traffic_score
        + w_to * to_score
    )
    valid = len(invalid_reasons) == 0
    quality = round(_clamp01(raw_quality if valid else raw_quality * 0.25), 4)

    speed_bins = {k: _finite_or(v) for k, v in speed_bins.items()}
    sp_min, sp_med, sp_max = _finite_or(sp_min), _finite_or(sp_med), _finite_or(sp_max)
    left_frac, right_frac = _finite_or(left_frac), _finite_or(right_frac)
    sharp_frac, max_yr = _finite_or(sharp_frac), _finite_or(max_yr)
    tr_frac = _finite_or(tr_frac)
    z_span, max_grade = _finite_or(z_span), _finite_or(max_grade)
    duration_s = _finite_or(duration_s)
    cam_score, speed_score, turn_score = _finite_or(cam_score), _finite_or(speed_score), _finite_or(turn_score)
    traffic_score, to_score, quality = _finite_or(traffic_score), _finite_or(to_score), _finite_or(quality)
    disk_gb = _finite_or(disk_gb)
    to_signals = tuple(sig for sig in to_signals if "inf" not in sig.lower() and "nan" not in sig.lower())

    return ClipScore(
        clip_id=cid,
        path=str(root),
        valid=valid,
        invalid_reasons=tuple(invalid_reasons),
        disk_bytes=disk_bytes,
        disk_gb=disk_gb,
        map_name=map_name,
        edge_case=edge_case,
        duration_s=round(float(duration_s), 3),
        frame_rows=frame_rows,
        malformed_rows=malformed_rows,
        present_cams=tuple(present_cams),
        missing_cams=tuple(missing_cams),
        cam_frame_counts=cam_counts,
        has_all_8_cams=has_all_8,
        has_cameras_json=has_cameras_json,
        has_state_jsonl=has_state_jsonl,
        has_gt_jsonl=has_gt_jsonl,
        has_depth=has_depth,
        has_sem=has_sem,
        speed_bins=speed_bins,
        speed_min_mps=sp_min,
        speed_median_mps=sp_med,
        speed_max_mps=sp_max,
        left_turn_frac=left_frac,
        right_turn_frac=right_frac,
        sharp_turn_frac=sharp_frac,
        max_abs_yaw_rate=max_yr,
        traffic_frame_frac=tr_frac,
        max_traffic_count=max_tr,
        stopped_car_frames=st_frames,
        stopped_car_present=st_present,
        elevation_span_m=z_span,
        max_abs_grade=max_grade,
        tunnel_overpass_signals=to_signals,
        tunnel_overpass_present=to_present,
        cam_completeness_score=cam_score,
        speed_coverage_score=speed_score,
        turn_diversity_score=turn_score,
        traffic_score=traffic_score,
        tunnel_overpass_score=to_score,
        quality_score=quality,
    )


def discover_clip_dirs(roots: Sequence[Path | str]) -> list[Path]:
    """Read-only discovery of BeamNG clip directories under one or more search roots."""
    found: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        p = Path(r)
        if not p.is_dir():
            continue
        # If the root itself is a clip dir, include it directly without recursing into raw/.
        if (p / "state.jsonl").is_file() or (p / "cameras.json").is_file():
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                found.append(p)
            continue
        for dirpath, dirnames, filenames in os.walk(p, followlinks=False):
            # Never recurse into raw/ frame trees.
            dirnames[:] = [d for d in dirnames if d != "raw"]
            dirnames.sort()
            if "state.jsonl" in filenames or "cameras.json" in filenames:
                dp = Path(dirpath)
                key = str(dp.resolve())
                if key not in seen:
                    seen.add(key)
                    found.append(dp)
                dirnames[:] = []
    found.sort(key=lambda x: str(x))
    return found


def _clip_diversity_features(clip: ClipScore) -> dict[str, float]:
    """Feature vector of scenario/regime coverage for submodular portfolio diversity."""
    feats: dict[str, float] = {}
    if clip.map_name and clip.map_name != "unknown":
        feats[f"map:{clip.map_name}"] = 1.0
    if clip.edge_case and clip.edge_case != "unknown":
        feats[f"edge:{clip.edge_case}"] = 1.0
    for bname, frac in clip.speed_bins.items():
        if frac >= 0.03:
            feats[f"speed:{bname}"] = min(1.0, frac / 0.15)
    if clip.left_turn_frac >= 0.03:
        feats["turn:left"] = min(1.0, clip.left_turn_frac / 0.10)
    if clip.right_turn_frac >= 0.03:
        feats["turn:right"] = min(1.0, clip.right_turn_frac / 0.10)
    if clip.sharp_turn_frac >= 0.02:
        feats["turn:sharp"] = min(1.0, clip.sharp_turn_frac / 0.08)
    if clip.traffic_frame_frac > 0.0 or clip.max_traffic_count > 0:
        feats["traffic:present"] = 1.0
    if clip.stopped_car_present:
        feats["traffic:stopped_car"] = 1.25
    if clip.tunnel_overpass_present:
        feats["geom:tunnel_overpass"] = 1.15
    if clip.has_all_8_cams:
        feats["cams:8cam_complete"] = 0.75
    return feats


def _portfolio_objective(
    selected: Sequence[ClipScore],
    *,
    diversity_weight: float,
) -> float:
    """Submodular portfolio objective: sum of quality + diminishing-returns feature coverage."""
    if not selected:
        return 0.0
    q_sum = sum(c.quality_score for c in selected)
    # Concave diminishing-returns coverage across all diversity features: sum_f (1 - exp(-sum_c w_cf))
    feat_acc: dict[str, float] = {}
    for c in selected:
        for fk, fv in _clip_diversity_features(c).items():
            feat_acc[fk] = feat_acc.get(fk, 0.0) + fv
    div_sum = sum(1.0 - math.exp(-v) for v in feat_acc.values())
    return float((1.0 - diversity_weight) * q_sum + diversity_weight * div_sum)


def _summarize_coverage(selected: Sequence[ClipScore]) -> dict[str, Any]:
    maps = sorted({c.map_name for c in selected if c.map_name != "unknown"})
    edge_cases = sorted({c.edge_case for c in selected if c.edge_case != "unknown"})
    speed_covered = sorted(
        {b for c in selected for b, f in c.speed_bins.items() if f >= 0.03}
    )
    return {
        "selected_count": len(selected),
        "all_8cam_count": sum(1 for c in selected if c.has_all_8_cams),
        "maps": maps,
        "edge_cases": edge_cases,
        "speed_regimes_covered": speed_covered,
        "has_stopped_car": any(c.stopped_car_present for c in selected),
        "has_tunnel_overpass": any(c.tunnel_overpass_present for c in selected),
        "has_sharp_turns": any(c.sharp_turn_frac >= 0.02 for c in selected),
    }


def plan_box_cache_rotation(
    candidates: Sequence[ClipScore],
    *,
    budget_gb: float,
    cached_clip_ids: AbstractSet[str] = frozenset(),
    pinned_clip_ids: AbstractSet[str] = frozenset(),
    diversity_weight: float = 0.35,
    require_8cam: bool = False,
) -> RotationPlan:
    """Recommend an optimal fixed-GB subset of clips to keep/sync onto the box (dry-run only).

    Uses greedy submodular marginal-gain-per-GB selection with a single-best-clip knapsack
    guard so neither small clips nor a single high-value clip can starve the optimal subset.
    Never deletes, moves, or touches any files on disk.
    """
    if not _is_finite_number(budget_gb) or float(budget_gb) < 0.0:
        raise ValueError(f"budget_gb must be finite and >= 0, got {budget_gb!r}")
    if not _is_finite_number(diversity_weight) or not (0.0 <= float(diversity_weight) <= 1.0):
        raise ValueError(f"diversity_weight must be in [0, 1], got {diversity_weight!r}")

    budget_gb_f = float(budget_gb)
    budget_prod = budget_gb_f * BYTES_PER_GB
    if not math.isfinite(budget_prod):
        raise ValueError(f"budget_gb is too large to convert to bytes, got {budget_gb!r}")
    try:
        budget_bytes = int(round(budget_prod))
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"budget_gb is too large to convert to bytes, got {budget_gb!r}") from exc
    div_w = float(diversity_weight)

    # Deduplicate by clip_id deterministically: sort by a stable content key first, so the
    # kept duplicate never depends on input order.
    def _dedup_key(c: ClipScore) -> tuple[str, str, str]:
        return (c.clip_id, c.path, json.dumps(c.to_dict(), sort_keys=True, default=str))

    by_id: dict[str, ClipScore] = {}
    for c in sorted(candidates, key=_dedup_key):
        if c.clip_id not in by_id:
            by_id[c.clip_id] = c
    all_clips = [by_id[k] for k in sorted(by_id.keys())]

    eligible: list[ClipScore] = []
    ineligible_reason: dict[str, str] = {}
    for c in all_clips:
        if not c.valid:
            ineligible_reason[c.clip_id] = "invalid_clip:" + ",".join(c.invalid_reasons)
            continue
        if require_8cam and not c.has_all_8_cams:
            ineligible_reason[c.clip_id] = "incomplete_8cam"
            continue
        if c.disk_bytes > budget_bytes:
            ineligible_reason[c.clip_id] = "exceeds_total_budget"
            continue
        eligible.append(c)

    # 1. Place pinned eligible clips first (deterministic order by clip_id).
    pinned_selected: list[ClipScore] = []
    used_bytes = 0
    remaining: list[ClipScore] = []
    for c in eligible:
        if c.clip_id in pinned_clip_ids and (used_bytes + c.disk_bytes) <= budget_bytes:
            pinned_selected.append(c)
            used_bytes += c.disk_bytes
        else:
            remaining.append(c)

    # 2. Greedy submodular marginal-gain-per-GB selection.
    greedy_selected: list[ClipScore] = list(pinned_selected)
    greedy_used = used_bytes
    greedy_gains: dict[str, float] = {c.clip_id: 0.0 for c in pinned_selected}
    base_obj = _portfolio_objective(greedy_selected, diversity_weight=div_w)

    pool = list(remaining)
    while pool:
        best_clip: ClipScore | None = None
        best_density = -1.0
        best_gain = -1.0
        for c in pool:
            if greedy_used + c.disk_bytes > budget_bytes:
                continue
            new_obj = _portfolio_objective([*greedy_selected, c], diversity_weight=div_w)
            gain = max(0.0, new_obj - base_obj)
            size_gb = max(c.disk_bytes / BYTES_PER_GB, 1e-6)
            density = gain / size_gb
            if (
                best_clip is None
                or density > best_density + 1e-12
                or (
                    abs(density - best_density) <= 1e-12
                    and (gain > best_gain + 1e-12 or (abs(gain - best_gain) <= 1e-12 and c.clip_id < best_clip.clip_id))
                )
            ):
                best_clip = c
                best_density = density
                best_gain = gain
        if best_clip is None:
            break
        greedy_selected.append(best_clip)
        greedy_used += best_clip.disk_bytes
        greedy_gains[best_clip.clip_id] = round(best_gain, 4)
        base_obj = _portfolio_objective(greedy_selected, diversity_weight=div_w)
        pool = [c for c in pool if c.clip_id != best_clip.clip_id]

    greedy_obj = _portfolio_objective(greedy_selected, diversity_weight=div_w)

    # 3. Single-best knapsack safeguard (when no pinned clips constrain the set).
    final_selected = greedy_selected
    final_obj = greedy_obj
    final_gains = greedy_gains
    if not pinned_selected and eligible:
        best_single: ClipScore | None = None
        best_single_obj = -1.0
        for c in eligible:
            if c.disk_bytes <= budget_bytes:
                obj = _portfolio_objective([c], diversity_weight=div_w)
                if best_single is None or obj > best_single_obj + 1e-12:
                    best_single = c
                    best_single_obj = obj
        if best_single is not None and best_single_obj > greedy_obj + 1e-12:
            final_selected = [best_single]
            final_obj = best_single_obj
            final_gains = {best_single.clip_id: round(best_single_obj, 4)}

    selected_ids = {c.clip_id for c in final_selected}
    keep_entries: list[RotationEntry] = []
    sync_entries: list[RotationEntry] = []
    evict_entries: list[RotationEntry] = []
    skip_entries: list[RotationEntry] = []

    for c in final_selected:
        gain = final_gains.get(c.clip_id, round(c.quality_score, 4))
        is_pinned = c.clip_id in pinned_clip_ids
        if c.clip_id in cached_clip_ids:
            keep_entries.append(
                RotationEntry(
                    clip_id=c.clip_id,
                    path=c.path,
                    action="keep",
                    disk_bytes=c.disk_bytes,
                    disk_gb=c.disk_gb,
                    quality_score=c.quality_score,
                    marginal_gain=gain,
                    reason="pinned_on_box" if is_pinned else "selected_already_cached",
                )
            )
        else:
            sync_entries.append(
                RotationEntry(
                    clip_id=c.clip_id,
                    path=c.path,
                    action="sync",
                    disk_bytes=c.disk_bytes,
                    disk_gb=c.disk_gb,
                    quality_score=c.quality_score,
                    marginal_gain=gain,
                    reason="pinned_sync" if is_pinned else "selected_high_value_density",
                )
            )

    for c in all_clips:
        if c.clip_id in selected_ids:
            continue
        reason = ineligible_reason.get(c.clip_id, "lower_marginal_value_or_budget_full")
        if c.clip_id in cached_clip_ids:
            evict_entries.append(
                RotationEntry(
                    clip_id=c.clip_id,
                    path=c.path,
                    action="evict",
                    disk_bytes=c.disk_bytes,
                    disk_gb=c.disk_gb,
                    quality_score=c.quality_score,
                    marginal_gain=0.0,
                    reason=f"dry_run_evict:{reason}",
                )
            )
        else:
            skip_entries.append(
                RotationEntry(
                    clip_id=c.clip_id,
                    path=c.path,
                    action="skip",
                    disk_bytes=c.disk_bytes,
                    disk_gb=c.disk_gb,
                    quality_score=c.quality_score,
                    marginal_gain=0.0,
                    reason=reason,
                )
            )

    total_sel_bytes = sum(c.disk_bytes for c in final_selected)
    transfer_in_bytes = sum(e.disk_bytes for e in sync_entries)
    reclaim_bytes = sum(e.disk_bytes for e in evict_entries)

    return RotationPlan(
        dry_run=True,
        budget_gb=round(budget_gb_f, 4),
        budget_bytes=budget_bytes,
        diversity_weight=round(div_w, 4),
        require_8cam=bool(require_8cam),
        total_selected_bytes=total_sel_bytes,
        total_selected_gb=round(total_sel_bytes / BYTES_PER_GB, 4),
        transfer_in_bytes=transfer_in_bytes,
        transfer_in_gb=round(transfer_in_bytes / BYTES_PER_GB, 4),
        reclaim_bytes=reclaim_bytes,
        reclaim_gb=round(reclaim_bytes / BYTES_PER_GB, 4),
        portfolio_score=round(final_obj, 4),
        keep_on_box=tuple(keep_entries),
        sync_to_box=tuple(sync_entries),
        evict_from_box=tuple(evict_entries),
        skipped=tuple(skip_entries),
        coverage_summary=_summarize_coverage(final_selected),
    )


def format_plan_text(plan: RotationPlan) -> str:
    """Render a concise ASCII/cp1252-safe dry-run rotation report."""
    lines = [
        f"GVD Clip Curator Dry-Run Plan (dry_run={plan.dry_run})",
        f"Budget: {plan.total_selected_gb:.3f} / {plan.budget_gb:.3f} GiB | "
        f"Transfer in: {plan.transfer_in_gb:.3f} GiB | Reclaim: {plan.reclaim_gb:.3f} GiB | "
        f"Portfolio score: {plan.portfolio_score:.4f}",
        f"Coverage: selected={plan.coverage_summary.get('selected_count', 0)}, "
        f"8cam={plan.coverage_summary.get('all_8cam_count', 0)}, "
        f"maps={plan.coverage_summary.get('maps', [])}, "
        f"stopped_car={plan.coverage_summary.get('has_stopped_car', False)}, "
        f"tunnel_overpass={plan.coverage_summary.get('has_tunnel_overpass', False)}",
    ]
    for title, group in (
        ("KEEP ON BOX", plan.keep_on_box),
        ("SYNC TO BOX", plan.sync_to_box),
        ("EVICT FROM BOX (DRY-RUN ONLY)", plan.evict_from_box),
        ("SKIPPED", plan.skipped),
    ):
        lines.append(f"  [{title}] ({len(group)})")
        for e in group:
            lines.append(
                f"    - {e.clip_id}: {e.disk_gb:.3f} GiB, q={e.quality_score:.3f}, "
                f"gain={e.marginal_gain:.3f} ({e.reason})"
            )
    return _cp1252_safe("\n".join(lines))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only GVD 8-camera clip scorer and dry-run box-cache rotation planner."
    )
    parser.add_argument(
        "roots",
        nargs="+",
        help="Clip directories or parent roots to scan read-only.",
    )
    parser.add_argument(
        "--budget-gb",
        type=float,
        default=10.0,
        help="Fixed GiB budget for box-cache subset selection.",
    )
    parser.add_argument(
        "--cached",
        nargs="*",
        default=(),
        help="Clip IDs currently cached on the box.",
    )
    parser.add_argument(
        "--pinned",
        nargs="*",
        default=(),
        help="Clip IDs to pin on the box when within budget.",
    )
    parser.add_argument(
        "--diversity-weight",
        type=float,
        default=0.35,
        help="Balance between per-clip quality and portfolio diversity in [0, 1].",
    )
    parser.add_argument(
        "--require-8cam",
        action="store_true",
        help="Require all 8 canonical cameras to be present.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (text or json).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    for r in args.roots:
        rp = Path(r)
        if not rp.exists():
            parser.error(_cp1252_safe(f"root does not exist: {r}"))
        if not rp.is_dir():
            parser.error(_cp1252_safe(f"root is not a directory: {r}"))

    try:
        clip_dirs = discover_clip_dirs(args.roots)
        scores = [score_clip_dir(d) for d in clip_dirs]
        plan = plan_box_cache_rotation(
            scores,
            budget_gb=args.budget_gb,
            cached_clip_ids=frozenset(args.cached),
            pinned_clip_ids=frozenset(args.pinned),
            diversity_weight=args.diversity_weight,
            require_8cam=args.require_8cam,
        )
        if args.format == "json":
            payload = {
                "scores": [s.to_dict() for s in scores],
                "plan": plan.to_dict(),
            }
            out = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        else:
            out = format_plan_text(plan)
    except (ValueError, OverflowError, RecursionError) as exc:
        parser.error(_cp1252_safe(f"{type(exc).__name__}: {exc}"))
    print(_cp1252_safe(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
