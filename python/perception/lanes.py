"""OpenCV lanes in the ego frame. Forward cameras keep the windshield map.

Side and rear cameras use each camera's pose so a pixel lands on the ground
beside or behind the car.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import cv2
import numpy as np

_LOG = logging.getLogger("gvd.perception.lanes")
# One warning per failure text. A fit that fails every tick must not flood the console.
_lane_fit_logged: set[str] = set()
# A later piece joins a chain only when its near end still lies on that chain.
# The live kink steps about 2.6 m sideways between y=10 m and y=12 m, so it
# stays its own polyline. Pieces of one curve stay under this miss.
_JOIN_LATERAL_M = 0.9


@dataclass
class LaneResult:
    conf: float
    lanes_bev: list[list[dict[str, float]]]  # polylines in ego frame
    curvature: float  # 1/m approx


LANE_FIT_METRICS_ENV = "GVD_LANE_FIT_METRICS"


def _mark_lane_fit(result: LaneResult, source: str) -> LaneResult:
    # A private attribute keeps the public dataclass and its serialized form unchanged.
    result._lane_fit = source
    return result


def lane_fit_path(result: Any) -> str:
    """Forward Hough fit: adaptive, fallback, or none (including non-Hough results)."""
    if result is None or not getattr(result, "lanes_bev", None):
        return "none"
    return getattr(result, "_lane_fit", "none")


def lane_fit_metrics_enabled(enabled: bool | None = None) -> bool:
    if enabled is not None:
        return bool(enabled)
    return os.environ.get(LANE_FIT_METRICS_ENV, "") == "1"


def add_lane_fit_metrics(metrics: dict, result: Any, enabled: bool | None = None) -> dict:
    if lane_fit_metrics_enabled(enabled):
        metrics["lane_fit"] = lane_fit_path(result)
    return metrics


def hough_segments(lines: Any) -> list[tuple[int, int, int, int]]:
    """Normalize HoughLinesP rows to ``(x1, y1, x2, y2)``.

    OpenCV 4 returns ``(N, 1, 4)``. OpenCV 5 returns ``(N, 4)``. Indexing
    ``lines[:, 0]`` on the OpenCV 5 layout yields scalars; ``row[1]`` then
    raises ``IndexError``. ``estimate_lanes`` used to swallow that and report
    ``lane_conf`` 0 on a frame that already had lane paint.
    """
    if lines is None:
        return []
    arr = np.asarray(lines)
    if arr.size == 0:
        return []
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.ndim != 2 or arr.shape[1] < 4:
        return []
    out: list[tuple[int, int, int, int]] = []
    for row in arr[:, :4]:
        out.append((int(row[0]), int(row[1]), int(row[2]), int(row[3])))
    return out


# cam_main maps the top of the frame to about 35 m. The blue path runs to
# 36 m, so a stitch fit uses a longer scale: the same horizon row lands
# past that path. The join rule is unchanged.
_MAIN_FAR_M = 35.0
STITCH_LANE_FAR_M = 70.0
# The wide camera feeds the lane fit only in the near field. Its pixel is ~3x
# main's angle (labels_v4: 2 cm ground precision to 5.5 m on wide vs 17.3 m on
# main), and on a 96 px sector one row past ~8.4 m jumps to 9.415, 10.7,
# 12.522, 15.1, 19.283, 26.9 m.
# Main and narrow own the far road. Wide owns the 22-37.5 deg side gap between
# main (+-22.2) and the pillars (+-37.5 and out), 2-9 m ahead, where the near
# lane edge and curb sit (the stop-sign frames that need it use 2.2-8.4 m ahead,
# up to 4.5 m to the side). Lateral stays the 5 m cap every posed lane point has.
WIDE_NEAR_MAX_Y_M = 9.0
WIDE_NEAR_MAX_X_M = 5.0


def estimate_lanes(
    bgr: np.ndarray | None,
    *,
    far_m: float = _MAIN_FAR_M,
    roi_top: float = 0.40,
    x_spans: tuple[tuple[int, int], ...] | None = None,
) -> LaneResult:
    """Fit ego-lane paint on one image.

    White and yellow stripes are masked against the local road, so a hazy
    yellow line that grayscale Canny misses can still clear the engage gate.
    An empty or undecodable frame is ``lane_conf`` 0. A Hough row-layout ``IndexError``
    (OpenCV 5 ``(N, 4)`` indexed as OpenCV 4 ``(N, 1, 4)``) is logged and
    re-raised so it cannot look like an empty road. Other fit errors
    (``cv2.error``, ``ValueError``, ``TypeError``) log once and return 0.
    ``far_m`` is the ego distance of the top row. The default is the
    cam_main scale.
    """
    if bgr is None or bgr.size == 0:
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)
    try:
        return _estimate_lanes_impl(
            bgr,
            far_m=float(far_m),
            roi_top=float(roi_top),
            x_spans=x_spans,
        )
    except IndexError as exc:
        _LOG.error(
            "estimate_lanes Hough/layout IndexError (%s); refusing lane_conf=0",
            exc,
        )
        raise
    except (cv2.error, ValueError, TypeError) as exc:
        _log_lane_fit_failure(exc)
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)


def _log_lane_fit_failure(exc: BaseException) -> None:
    key = f"{type(exc).__name__}:{exc}"
    if key in _lane_fit_logged:
        return
    _lane_fit_logged.add(key)
    _LOG.warning(
        "estimate_lanes failed (%s: %s); reporting lane_conf=0",
        type(exc).__name__,
        exc,
    )


def _as_bgr(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.shape[2] > 3:
        return np.ascontiguousarray(bgr[:, :, :3])
    return bgr


# Two-sided ridge filter. A stripe is brighter than the road on both sides
# across at least one direction; a uniform road or a broad shadow step is not.
# Offsets are in pixels at 640 px width.
_PAINT_REF_W = 640
_PAINT_OFFSETS: tuple[tuple[int, int], ...] = (
    (8, 0), (0, 8), (6, 6), (6, -6),
    (18, 0), (0, 18), (13, 13), (13, -13),
)
# Contrast scales down on dark roads. On bright roads it stays at 10: wet,
# overexposed white paint is only slightly brighter than the road.
_PAINT_CUT = np.clip(
    np.rint(np.arange(256, dtype=np.float32) * 0.08), 6, 10
).astype(np.uint8)


@lru_cache(maxsize=16)
def _paint_offsets(width: int) -> tuple[tuple[int, int], ...]:
    if width == _PAINT_REF_W:
        return _PAINT_OFFSETS
    scale = max(0.25, width / float(_PAINT_REF_W))
    out: list[tuple[int, int]] = []
    for dx, dy in _PAINT_OFFSETS:
        x = int(np.sign(dx)) * max(1, int(round(abs(dx) * scale))) if dx else 0
        y = int(np.sign(dy)) * max(1, int(round(abs(dy) * scale))) if dy else 0
        if (x, y) not in out:
            out.append((x, y))
    return tuple(out)


def _local_road(ch: np.ndarray, offsets: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Lowest across-stripe background. Each pair takes its brighter side, so
    a step edge (one bright side) is not a ridge."""
    h, w = ch.shape
    d = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
    p = cv2.copyMakeBorder(ch, d, d, d, d, cv2.BORDER_REPLICATE)
    bg: np.ndarray | None = None
    for dx, dy in offsets:
        a = p[d + dy : d + dy + h, d + dx : d + dx + w]
        b = p[d - dy : d - dy + h, d - dx : d - dx + w]
        pair = cv2.max(a, b)
        bg = pair if bg is None else cv2.min(bg, pair, dst=bg)
    assert bg is not None
    return bg


def _drop_speckles(mask: np.ndarray) -> np.ndarray:
    """Drop isolated texture responses. Road grain is often a few pixels;
    a painted stripe covers most of a small neighbourhood along its length."""
    support = cv2.blur(mask, (5, 5))
    return cv2.bitwise_and(mask, cv2.compare(support, 127, cv2.CMP_GE))


def lane_paint_mask(bgr: np.ndarray) -> np.ndarray:
    """White and yellow road paint, relative to the local road brightness.

    OpenCV HSV: H 0–180. Yellow sits near 15–35. A fixed brightness cut marks
    sunlit concrete and wet, overexposed road as paint. Here a pixel must
    stand out from the road on both sides of it, which adapts to sun, rain
    and shadow. A uniform frame is never paint.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if hsv.dtype != np.uint8 or hsv.shape[0] < 3 or hsv.shape[1] < 3:
        return np.zeros(hsv.shape[:2], dtype=np.uint8)
    sat = cv2.extractChannel(hsv, 1)
    val = cv2.GaussianBlur(cv2.extractChannel(hsv, 2), (3, 3), 0)
    offsets = _paint_offsets(int(hsv.shape[1]))
    bg = _local_road(val, offsets)
    contrast = cv2.subtract(val, bg)
    bright = cv2.compare(contrast, cv2.LUT(bg, _PAINT_CUT), cv2.CMP_GE)
    white = cv2.bitwise_and(bright, cv2.compare(sat, 110, cv2.CMP_LE))
    # West-coast center paint in the ecf5d35 frames is hazy yellow, about
    # HSV 19,33–38,210. Saturation 40 dropped it. Sky in the same frames is
    # about HSV 15,24–26, so 28 still leaves the sky out.
    yellow_col = cv2.inRange(hsv, (8, 28, 80), (42, 255, 255))
    if cv2.countNonZero(yellow_col) == 0:
        return _drop_speckles(white)
    sat_contrast = cv2.subtract(sat, _local_road(sat, offsets))
    yellow = cv2.bitwise_and(
        yellow_col,
        cv2.bitwise_or(cv2.compare(sat_contrast, 10, cv2.CMP_GE), bright),
    )
    return _drop_speckles(cv2.bitwise_or(white, yellow))


def lane_roi_mask(height: int, width: int, top_frac: float = 0.40) -> np.ndarray:
    """Forward-cam trapezoid. Top sits above mid-frame so hood-cam lines that
    converge near the horizon are still inside the mask.
    """
    h, w = int(height), int(width)
    top = int(max(0.0, min(0.95, float(top_frac))) * h)
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array(
        [[
            (int(0.05 * w), h - 1),
            (int(0.36 * w), top),
            (int(0.64 * w), top),
            (int(0.95 * w), h - 1),
        ]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, poly, 255)
    return mask


@lru_cache(maxsize=16)
def _lane_roi_interior(height: int, width: int, top_frac: float = 0.40) -> np.ndarray:
    """ROI eroded by 3 px. Edges are cut with this after they are detected,
    so the trapezoid border itself never reaches Hough. Do not modify."""
    roi = lane_roi_mask(height, width, top_frac)
    if roi.size == 0:
        return roi
    inner = cv2.erode(
        roi,
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    inner.setflags(write=False)
    return inner


def _span_of(
    x: float,
    spans: tuple[tuple[int, int], ...] | None,
) -> tuple[int, int] | None:
    """Sector that contains ``x``. A gap pixel uses the nearest sector."""
    if not spans:
        return None
    best: tuple[int, int] | None = None
    best_d = 1e9
    for x0, x1 in spans:
        if x0 <= x < x1:
            return (x0, x1)
        d = min(abs(x - x0), abs(x - (x1 - 1)))
        if d < best_d:
            best, best_d = (x0, x1), d
    return best


def _ego_x(
    x: float,
    width: float,
    x_spans: tuple[tuple[int, int], ...] | None = None,
) -> float | None:
    """Lateral meters. One camera is ±3 m across its own width.

    Image-right is +x. A windshield band is several cameras side by side.
    Scaling the whole band as one camera squeezes a real lane under a meter.
    Each painted sector keeps the single-camera scale, so 0.9 m is still a
    road distance. The ede174a ground-truth run's first samples were within
    0.2 m of the road center, so this map is not the later positive bias.
    """
    span = _span_of(float(x), x_spans)
    if span is None:
        u = float(x) / float(width)
    else:
        x0, x1 = span
        u = (float(x) - x0) / float(max(1, x1 - x0))
    # The sector edge is exactly ±3 m. That is the scale running out, not a
    # lane. The ecf5d35 run logged det_left_x at +2.8..+3.0 on every early
    # tick. Drop the pixel instead of publishing the clamp.
    if u <= 0.04 or u >= 0.96:
        return None
    return (u - 0.5) * 6.0


def _ego_point(
    x: float,
    y: float,
    width: float,
    height: float,
    far_m: float = _MAIN_FAR_M,
    x_spans: tuple[tuple[int, int], ...] | None = None,
) -> dict[str, float] | None:
    """Crude pixel → ego meters (x right, y forward). None on a sector edge."""
    ex = _ego_x(x, width, x_spans)
    if ex is None:
        return None
    ey = max(2.0, float(far_m) * (1.0 - float(y) / float(height)))
    return {"x": float(ex), "y": float(ey), "z": 0.0}


def _ordered_ego_segment(
    seg: tuple,
    width: float,
    height: float,
    far_m: float = _MAIN_FAR_M,
    x_spans: tuple[tuple[int, int], ...] | None = None,
) -> tuple[dict[str, float], dict[str, float]] | None:
    x1, y1, x2, y2 = seg[0], seg[1], seg[2], seg[3]
    a = _ego_point(x1, y1, width, height, far_m, x_spans)
    b = _ego_point(x2, y2, width, height, far_m, x_spans)
    if a is None or b is None:
        return None
    if a["y"] <= b["y"]:
        return a, b
    return b, a


def _lateral_miss(
    a: dict[str, float],
    b: dict[str, float],
    pt: dict[str, float],
) -> float:
    """Meters of sideways error if `pt` is read off the line through `a` and `b`."""
    dy = b["y"] - a["y"]
    dx = b["x"] - a["x"]
    if abs(dy) < 1e-4:
        return abs(pt["x"] - b["x"])
    pred = b["x"] + (dx / dy) * (pt["y"] - b["y"])
    return abs(pt["x"] - pred)


def chain_lane_segments(
    segs: list,
    width: int,
    height: int,
    far_m: float = _MAIN_FAR_M,
    x_spans: tuple[tuple[int, int], ...] | None = None,
    project: Callable[[float, float], dict[str, float] | None] | None = None,
) -> list[list[dict[str, float]]]:
    """Polylines for one slope group. Pieces that do not meet stay apart.

    Up to eight Hough segments are mapped with the same ego scale as before,
    unless ``project`` is set. A pose projector is how a side or rear pixel
    becomes a ground point. It is not the forward-camera map. A piece is
    appended only when its nearer end lies within ``_JOIN_LATERAL_M`` of a
    segment already on that chain. A sideways jump starts a new polyline
    instead of kinking the one in hand. Each returned line is ordered by
    increasing forward distance, which is negative behind the car.
    """
    pieces: list[tuple[dict[str, float], dict[str, float]]] = []
    for seg in segs[:8]:
        if project is None:
            ordered = _ordered_ego_segment(seg, width, height, far_m, x_spans)
            if ordered is None:
                continue
            pieces.append(ordered)
            continue
        a = project(float(seg[0]), float(seg[1]))
        b = project(float(seg[2]), float(seg[3]))
        if a is None or b is None:
            continue
        pieces.append((a, b) if a["y"] <= b["y"] else (b, a))
    pieces.sort(key=lambda ab: (ab[0]["y"], ab[0]["x"], ab[1]["y"]))
    chains: list[list[tuple[dict[str, float], dict[str, float]]]] = []
    for near, far in pieces:
        best_i: int | None = None
        best_miss: float | None = None
        for i, chain in enumerate(chains):
            miss = min(_lateral_miss(a, b, near) for a, b in chain)
            if miss <= _JOIN_LATERAL_M and (best_miss is None or miss < best_miss):
                best_i = i
                best_miss = miss
        if best_i is None:
            chains.append([(near, far)])
        else:
            chains[best_i].append((near, far))
    out: list[list[dict[str, float]]] = []
    for chain in chains:
        pts: list[dict[str, float]] = []
        for near, far in chain:
            pts.extend((near, far))
        pts.sort(key=lambda p: (p["y"], p["x"]))
        deduped: list[dict[str, float]] = []
        for p in pts:
            if (
                deduped
                and abs(deduped[-1]["y"] - p["y"]) < 1e-3
                and abs(deduped[-1]["x"] - p["x"]) < 1e-3
            ):
                continue
            deduped.append(p)
        if len(deduped) >= 2:
            out.append(deduped)
    return out


@dataclass(frozen=True)
class CameraPose:
    cam_id: str
    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float
    fov_v_deg: float
    width: int
    height: int


# Pillar, repeater, and rear. Forward cameras stay on ``_ego_point``.
SIDE_REAR_CAM_IDS = ("pillarL", "pillarR", "repeatL", "repeatR", "rear")

_POSES: dict[str, CameraPose] | None = None
_POSES_MODEL: str | None = None
_POSE_MISSING: tuple[str, ...] = ()


def _pose_from_spec(cid: str, spec: dict[str, Any]) -> CameraPose | None:
    pos = spec.get("pos_m")
    res = spec.get("live_res")
    yaw = spec.get("yaw_deg")
    pitch = spec.get("pitch_deg")
    fov = spec.get("fov_v")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None
    if yaw is None or pitch is None or fov is None:
        return None
    if not isinstance(res, (list, tuple)) or len(res) < 2:
        return None
    try:
        return CameraPose(
            cam_id=cid,
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            yaw_deg=float(yaw),
            pitch_deg=float(pitch),
            fov_v_deg=float(fov),
            width=int(res[0]),
            height=int(res[1]),
        )
    except (TypeError, ValueError):
        return None


def camera_poses() -> dict[str, CameraPose]:
    """Poses from ``config/cameras.yaml`` for the attached car's rig. A camera with no pose is named and skipped."""
    global _POSES, _POSES_MODEL, _POSE_MISSING
    from python.sensors.rig_overrides import active_model, active_rig

    model = active_model()
    if _POSES is not None and _POSES_MODEL == model:
        return _POSES
    from python.sensors.cameras import CAM_IDS

    cfg = active_rig()
    by_id: dict[str, dict[str, Any]] = {}
    for spec in cfg.get("cameras") or []:
        if isinstance(spec, dict) and spec.get("id"):
            by_id[str(spec["id"])] = spec
    found: dict[str, CameraPose] = {}
    missing: list[str] = []
    for cid in CAM_IDS:
        pose = _pose_from_spec(cid, by_id.get(cid) or {})
        if pose is None:
            missing.append(cid)
            continue
        found[cid] = pose
    _POSES = found
    _POSES_MODEL = model
    _POSE_MISSING = tuple(missing)
    return found


def missing_pose_ids() -> tuple[str, ...]:
    camera_poses()
    return _POSE_MISSING


def camera_pose(cid: str) -> CameraPose | None:
    return camera_poses().get(cid)


# Per (pose, width, height) camera basis for project_pose_pixel. The pose is a
# frozen dataclass, so its value is the key; a pose that is not hashable is
# computed without caching. Bounded: cleared when it reaches 256 entries.
_POSE_BASIS: dict[tuple[Any, Any, Any], tuple[float, ...] | None] = {}
_POSE_BASIS_MAX = 256
_BASIS_MISS: Any = object()


def _pose_basis(
    pose: CameraPose,
    width: int | None,
    height: int | None,
) -> tuple[float, ...] | None:
    """Image-size and orientation terms of project_pose_pixel; None when it returns None.

    Same expressions, in the same order, as the original per-call code.
    """
    from python.sensors.cameras import yaw_pitch_to_dir_up

    try:
        key = (pose, width, height)
        cached = _POSE_BASIS.get(key, _BASIS_MISS)
    except TypeError:
        key = None
        cached = _BASIS_MISS
    if cached is not _BASIS_MISS:
        return cached
    w = float(width or pose.width)
    h = float(height or pose.height)
    basis: tuple[float, ...] | None = None
    if not (w < 2.0 or h < 2.0 or pose.z <= 0.05):
        fov_v = math.radians(float(pose.fov_v_deg))
        if not (fov_v <= 1e-3 or fov_v >= math.pi - 1e-3):
            fov_h = 2.0 * math.atan(math.tan(fov_v * 0.5) * (w / h))
            forward, up = yaw_pitch_to_dir_up(pose.yaw_deg, pose.pitch_deg)
            fx, fy, fz = forward
            ux, uy, uz = up
            basis = (
                (w - 1.0) * 0.5,
                (h - 1.0) * 0.5,
                w * 0.5,
                h * 0.5,
                math.tan(fov_h * 0.5),
                math.tan(fov_v * 0.5),
                fx, fy, fz, ux, uy, uz,
                fy * uz - fz * uy,
                fz * ux - fx * uz,
                fx * uy - fy * ux,
            )
    if key is not None:
        if len(_POSE_BASIS) >= _POSE_BASIS_MAX:
            _POSE_BASIS.clear()
        _POSE_BASIS[key] = basis
    return basis


def project_pose_pixel(
    pose: CameraPose,
    u: float,
    v: float,
    *,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, float] | None:
    """Pixel on this camera to ego ground (x right, y forward, z up).

    The ray uses the camera position, yaw, pitch, vertical fov, and the
    image size. Image-right is camera-right. Image-down is camera-down.
    A ray that does not meet the ground in front of the lens is omitted.
    This is not the forward-camera map: y is not forced to at least 2 m
    and x is not forced into ±3 m.
    """
    basis = _pose_basis(pose, width, height)
    if basis is None:
        return None
    (
        wc, hc, w_half, h_half, tan_h, tan_v,
        fx, fy, fz, ux, uy, uz, r0, r1, r2,
    ) = basis
    nx = (float(u) - wc) / w_half
    ny = (float(v) - hc) / h_half
    rx = nx * tan_h
    ry = ny * tan_v
    rz = 1.0
    vx = rz * fx + rx * r0 - ry * ux
    vy = rz * fy + rx * r1 - ry * uy
    vz = rz * fz + rx * r2 - ry * uz
    if vz >= -1e-5:
        return None
    travel = -float(pose.z) / vz
    if travel <= 0.0:
        return None
    return {
        "x": float(pose.x + travel * vx),
        "y": float(pose.y + travel * vy),
        "z": 0.0,
    }


def pose_pixel_of_ground(
    pose: CameraPose,
    x: float,
    y: float,
    *,
    width: int | None = None,
    height: int | None = None,
) -> tuple[float, float] | None:
    """Ego ground point (x right, y forward, z 0) to a pixel on this camera.

    The inverse of :func:`project_pose_pixel`, same basis and fov. A point at
    or behind the lens plane is omitted; a pixel off the image is returned.
    """
    from python.sensors.cameras import yaw_pitch_to_dir_up

    w = float(width or pose.width)
    h = float(height or pose.height)
    fov_v = math.radians(float(pose.fov_v_deg))
    if w < 2.0 or h < 2.0 or fov_v <= 1e-3 or fov_v >= math.pi - 1e-3:
        return None
    fov_h = 2.0 * math.atan(math.tan(fov_v * 0.5) * (w / h))
    forward, up = yaw_pitch_to_dir_up(pose.yaw_deg, pose.pitch_deg)
    fx, fy, fz = forward
    ux, uy, uz = up
    right = (fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux)
    d = (float(x) - pose.x, float(y) - pose.y, -float(pose.z))
    depth = d[0] * fx + d[1] * fy + d[2] * fz
    if depth <= 1e-3:
        return None
    rx = (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) / depth
    ry = -(d[0] * ux + d[1] * uy + d[2] * uz) / depth
    u = rx / math.tan(fov_h * 0.5) * (w * 0.5) + (w - 1.0) * 0.5
    v = ry / math.tan(fov_v * 0.5) * (h * 0.5) + (h - 1.0) * 0.5
    return float(u), float(v)


def _full_stitch(bgr: np.ndarray) -> bool:
    from python.perception.stitch360 import GAP_PX, SECTOR_H, SECTOR_W, STITCH_ORDER

    if not isinstance(bgr, np.ndarray) or bgr.ndim < 2:
        return False
    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    expect_w = len(STITCH_ORDER) * SECTOR_W + (len(STITCH_ORDER) - 1) * GAP_PX
    return height == SECTOR_H and width == expect_w


def _stitch_sector(bgr: np.ndarray, cam_id: str) -> np.ndarray | None:
    from python.perception.stitch360 import GAP_PX, SECTOR_W, STITCH_ORDER

    if cam_id not in STITCH_ORDER:
        return None
    index = STITCH_ORDER.index(cam_id)
    x0 = index * (SECTOR_W + GAP_PX)
    return np.ascontiguousarray(bgr[:, x0 : x0 + SECTOR_W])


def _side_rear_paint_mask(bgr: np.ndarray) -> np.ndarray:
    """Paint on side and rear cameras.

    Keep the previous colour cut here. Side and rear lines can complete the
    lane pair the planner needs, and without a route the planner drops even
    a detected stop sign. The adaptive filter fixes the forward-camera view.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 185), (180, 18, 255))
    yellow = cv2.inRange(hsv, (8, 28, 80), (42, 255, 255))
    return cv2.bitwise_or(white, yellow)


def posed_lanes_from_image(bgr: np.ndarray, cam_id: str) -> list[list[dict[str, float]]]:
    """Lane pieces on one side or rear camera, in ego meters.

    Forward cameras are not accepted here. A camera with no pose is skipped.
    """
    from python.sensors.cameras import frame_is_unrendered

    if cam_id not in SIDE_REAR_CAM_IDS:
        return []
    pose = camera_pose(cam_id)
    if pose is None or bgr is None or frame_is_unrendered(bgr):
        return []
    image = _as_bgr(bgr)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    paint = _side_rear_paint_mask(image)
    grad = cv2.morphologyEx(paint, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    near = cv2.dilate(paint, np.ones((3, 3), np.uint8))
    roi = np.zeros((height, width), dtype=np.uint8)
    roi[int(0.12 * height) :, :] = 255
    crop = cv2.bitwise_and(cv2.bitwise_or(cv2.bitwise_and(edges, near), grad), roi)
    min_len = max(12, int(0.22 * max(height, width)))
    lines = cv2.HoughLinesP(
        crop, 1, np.pi / 180, threshold=20, minLineLength=min_len, maxLineGap=40
    )
    segs: list[tuple[int, int, int, int, float]] = []
    for x1, y1, x2, y2 in hough_segments(lines):
        if x1 == x2 and y1 == y2:
            continue
        if x1 == x2:
            slope = 1.0e6
        else:
            slope = (y2 - y1) / float(x2 - x1)
        # A pillar or repeater looks across the car, so a lane beside it
        # runs across the frame. A rear lane does the same. Keep that line.
        segs.append((x1, y1, x2, y2, slope))
    if not segs:
        return []

    def project(x: float, y: float) -> dict[str, float] | None:
        # Sector pixels back into the camera's own resolution, then the pose.
        u = (float(x) + 0.5) * float(pose.width) / float(width) - 0.5
        v = (float(y) + 0.5) * float(pose.height) / float(height) - 0.5
        return project_pose_pixel(pose, u, v)

    return chain_lane_segments(segs, width, height, project=project)


def lanes_from_view(
    main_bgr: np.ndarray | None,
    stitch_bgr: np.ndarray | None = None,
) -> LaneResult:
    """Windshield band on the forward map, plus side and rear pose points.

    An image that is not the eight-camera strip is still the windshield fit.
    An empty windshield band falls back to ``cam_main``. Pillar, repeater,
    and rear sectors on a full strip become their own polylines. They are
    not run through ``_ego_point``. A camera with no pose is skipped.
    """
    from python.perception.stitch360 import forward_lane_view, windshield_x_spans
    from python.sensors.cameras import frame_is_unrendered

    forward: LaneResult | None = None
    posed: list[list[dict[str, float]]] = []
    if stitch_bgr is not None and not frame_is_unrendered(stitch_bgr):
        if _full_stitch(stitch_bgr):
            band = forward_lane_view(stitch_bgr)
            if not frame_is_unrendered(band):
                forward = estimate_lanes(
                    band,
                    far_m=STITCH_LANE_FAR_M,
                    x_spans=windshield_x_spans(band),
                )
            for cid in SIDE_REAR_CAM_IDS:
                if camera_pose(cid) is None:
                    continue
                sector = _stitch_sector(stitch_bgr, cid)
                if sector is None or frame_is_unrendered(sector):
                    continue
                for poly in posed_lanes_from_image(sector, cid):
                    for point in poly:
                        point["src"] = "side"
                    posed.append(poly)
        else:
            forward = estimate_lanes(
                stitch_bgr,
                far_m=STITCH_LANE_FAR_M,
                x_spans=windshield_x_spans(stitch_bgr),
            )
    if forward is None:
        forward = estimate_lanes(main_bgr)
    if not posed:
        return forward
    conf = float(forward.conf)
    if forward.lanes_bev:
        conf = min(1.0, conf + 0.15)
    else:
        conf = max(conf, 0.4)
    return _mark_lane_fit(LaneResult(
        conf=conf,
        lanes_bev=[*forward.lanes_bev, *posed],
        curvature=forward.curvature,
    ), lane_fit_path(forward))


def _lane_stripe_mask(bgr: np.ndarray) -> np.ndarray:
    """Thin yellow and white stripes. A sunlit sheet is not a lane line.

    ``lane_paint_mask`` formerly used a fixed cut that marked bright gray.
    On the ecf5d35 main camera that same cut painted the sunlit
    asphalt (S under 18, V about 185–210). Hough then followed the edge of
    that sheet into the yellow stripe and the fit never saw the white dash.
    A stripe is paint that is more saturated, or brighter, than the pixels
    around it.
    """
    hsv = cv2.cvtColor(_as_bgr(bgr), cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    yellow = cv2.inRange(hsv, (8, 28, 80), (42, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 185), (180, 18, 255))
    out = np.zeros(yellow.shape, dtype=np.uint8)
    # The stripe test reads the medians only where yellow or white is set, and a
    # pixel the colour cuts reject stays 0 whatever its median is. A 15x15 median
    # at (r, c) reads rows r-7..r+7 and cols c-7..c+7 (replicated past the image
    # edge), so the medians of the candidate box computed on that box grown by 7,
    # clipped to the image, are the full-image medians there. No candidate at all
    # means an all-zero mask, and the medians are not needed. Only uint8 HSV with
    # pixels takes this path: anything else (float32 HSV, an empty image) goes
    # through the original full-image calls so it fails exactly as before.
    if (
        hsv.dtype == np.uint8
        and yellow.dtype == np.uint8
        and sat.ndim == 2
        and sat.shape[0] > 0
        and sat.shape[1] > 0
    ):
        cand = cv2.bitwise_or(yellow, white)
        rows = cand.any(axis=1)
        if not rows.any():
            return out
        cols = cand.any(axis=0)
        h, w = sat.shape
        ri = rows.view(np.uint8)
        ci = cols.view(np.uint8)
        top = int(ri.argmax())
        bot = h - int(ri[::-1].argmax())
        left = int(ci.argmax())
        right = w - int(ci[::-1].argmax())
        y0 = top - _STRIPE_MEDIAN_R if top > _STRIPE_MEDIAN_R else 0
        x0 = left - _STRIPE_MEDIAN_R if left > _STRIPE_MEDIAN_R else 0
        y1 = bot + _STRIPE_MEDIAN_R if bot + _STRIPE_MEDIAN_R < h else h
        x1 = right + _STRIPE_MEDIAN_R if right + _STRIPE_MEDIAN_R < w else w
        if not (y0 == 0 and x0 == 0 and y1 == h and x1 == w):
            sat_med = cv2.medianBlur(np.ascontiguousarray(sat[y0:y1, x0:x1]), 15)
            val_med = cv2.medianBlur(np.ascontiguousarray(val[y0:y1, x0:x1]), 15)
            box = (slice(top, bot), slice(left, right))
            mbox = (slice(top - y0, bot - y0), slice(left - x0, right - x0))
            yel = (yellow[box] > 0) & (
                sat[box].astype(np.int16) - sat_med[mbox].astype(np.int16) >= 12
            )
            wht = (white[box] > 0) & (
                val[box].astype(np.int16) - val_med[mbox].astype(np.int16) >= 18
            )
            out[box][yel | wht] = 255
            return out
    sat_med = cv2.medianBlur(sat, 15)
    val_med = cv2.medianBlur(val, 15)
    yel = (yellow > 0) & (sat.astype(np.int16) - sat_med.astype(np.int16) >= 12)
    wht = (white > 0) & (val.astype(np.int16) - val_med.astype(np.int16) >= 18)
    out[yel | wht] = 255
    return out


# Half of the 15 px median window in the stripe mask.
_STRIPE_MEDIAN_R = 7


def _sector_roi(height: int, width: int) -> np.ndarray:
    """Full width of one camera, below the sky.

    ``lane_roi_mask`` is a trapezoid on the whole windshield band. At the
    horizon it keeps only 36–64% of that band, so the left edge of ``main``
    (the white dash in the ecf5d35 start frame) is outside the mask.
    """
    h, w = int(height), int(width)
    top = int(0.28 * h)
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array(
        [[
            (0, h - 1),
            (max(0, int(0.02 * w)), top),
            (min(w - 1, int(0.98 * w)), top),
            (w - 1, h - 1),
        ]],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, poly, 255)
    return mask


# np.linspace(0.0, 1.0, 24) as plain floats, computed once.
_TRIM_T: tuple[float, ...] = tuple(float(t) for t in np.linspace(0.0, 1.0, 24))


def _trim_to_interior(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float,
) -> tuple[float, float, float, float] | None:
    """Drop the part of a segment that sits on the ±3 m sector edge.

    The kept piece is the measured interior. It is not moved onto the limit.
    """
    # Same samples as np.linspace(0.0, 1.0, 24) (_TRIM_T), same order and the
    # same float arithmetic. Only the first and last kept sample are used, so
    # they are tracked directly instead of building the list, and y is only
    # computed for kept samples. y1/y2 are converted once, at the same point of
    # the evaluation order as origin/main (after x1, width and x2), so a
    # non-numeric y raises the same exception even when no sample is kept.
    fx1 = float(x1)
    w = float(width)
    in1 = 0.05 < fx1 / w < 0.95
    fx2 = float(x2)
    in2 = 0.05 < fx2 / w < 0.95
    if in1 and in2:
        return fx1, float(y1), fx2, float(y2)
    fy1 = float(y1)
    dy = float(y2) - fy1
    dx = fx2 - fx1
    first: tuple[float, float] | None = None
    last: tuple[float, float] | None = None
    for t in _TRIM_T:
        x = fx1 + dx * t
        if 0.05 < x / w < 0.95:
            pt = (x, fy1 + dy * t)
            if first is None:
                first = pt
            last = pt
    if first is None or last is first:
        return None
    ax, ay = first
    bx, by = last
    if abs(ax - bx) + abs(ay - by) < 4.0:
        return None
    return ax, ay, bx, by


def _ground_projector(cam_id: str, width: int, height: int):
    """Pixel on a windshield sector → ego ground, using that camera's pose.

    The linear map ``far_m * (1 - row/height)`` put y=8 m on the bottom row
    of a 96 px sector. That row is about 4 m in front of the bumper. The
    yellow line there sits on the right edge, so the sample came out positive
    while the center 8 m ahead was to the left (gt_run5, r=−0.40).
    """
    pose = camera_pose(cam_id)
    if pose is None:
        return None

    def project(x: float, y: float) -> dict[str, float] | None:
        hit = project_pose_pixel(
            pose, float(x), float(y), width=int(width), height=int(height),
        )
        if hit is None:
            return None
        if hit["y"] < 1.5 or hit["y"] > 40.0:
            return None
        if abs(hit["x"]) > 5.0:
            return None
        return hit

    return project


def _fit_sector(
    bgr: np.ndarray,
    far_m: float,
    cam_id: str | None = None,
) -> list[list[dict[str, float]]]:
    """Lane pieces in one windshield camera."""
    image = _as_bgr(bgr)
    height, width = image.shape[:2]
    stripe = _lane_stripe_mask(image)
    thin = cv2.dilate(stripe, np.ones((3, 3), np.uint8))
    grad = cv2.morphologyEx(stripe, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    crop = cv2.bitwise_and(cv2.bitwise_or(thin, grad), _sector_roi(height, width))
    # A 96 px sector. minLineLength 40 is half the frame and drops the dash.
    lines = cv2.HoughLinesP(
        crop, 1, np.pi / 180, threshold=8, minLineLength=8, maxLineGap=14
    )
    projector = _ground_projector(cam_id, width, height) if cam_id else None
    pieces: list[tuple[float, float, float, float, float, float, float]] = []
    for x1, y1, x2, y2 in hough_segments(lines):
        if x1 == x2 and y1 == y2:
            continue
        if x1 == x2:
            slope = 1.0e6
        else:
            slope = (y2 - y1) / float(x2 - x1)
            # 0.3 was tuned on a 480 px frame. On a 96 px sector a real
            # lane is shallower, but a flat horizon is still under 0.2.
            if abs(slope) < 0.20:
                continue
        trimmed = _trim_to_interior(x1, y1, x2, y2, width)
        if trimmed is None:
            continue
        tx1, ty1, tx2, ty2 = trimmed
        if projector is None:
            e1 = _ego_x(tx1, width, None)
            e2 = _ego_x(tx2, width, None)
        else:
            a = projector(tx1, ty1)
            b = projector(tx2, ty2)
            e1 = None if a is None else float(a["x"])
            e2 = None if b is None else float(b["x"])
        if e1 is None or e2 is None:
            continue
        # One segment that runs from the left dash to the yellow stripe is
        # the sunlit sheet, not a boundary. Both ends stay on one side.
        if min(e1, e2) < -0.15 and max(e1, e2) > 0.15:
            continue
        if abs(e1 - e2) > 2.4:
            continue
        length = math.hypot(tx2 - tx1, ty2 - ty1)
        pieces.append((length, tx1, ty1, tx2, ty2, slope, (e1 + e2) * 0.5))
    out: list[list[dict[str, float]]] = []
    # chain_lane_segments keeps eight pieces. Take the longest on each side
    # so a short dash is not pushed out by the yellow stripe.
    for side in (
        [p for p in pieces if p[6] < 0.0],
        [p for p in pieces if p[6] >= 0.0],
    ):
        if not side:
            continue
        longest = sorted(side, key=lambda p: p[0], reverse=True)[:8]
        packed = [(p[1], p[2], p[3], p[4], p[5]) for p in longest]
        out.extend(
            chain_lane_segments(
                packed, width, height, far_m, None, project=projector,
            )
        )
    return out


def _estimate_span_lanes(
    bgr: np.ndarray,
    far_m: float,
    x_spans: tuple[tuple[int, int], ...],
    gate_wide: bool = True,
) -> LaneResult:
    """Fit wide, main, and narrow separately, then stack the polylines.

    Wide points past ``WIDE_NEAR_MAX_Y_M`` ahead or ``WIDE_NEAR_MAX_X_M`` to
    the side are dropped (``gate_wide``); a wide piece left with < 2 points is
    dropped whole.

    One Hough on the whole band treats three cameras as one image. The left
    edge of each camera falls outside the shared trapezoid, and a line that
    ends on a sector boundary becomes exactly ±3 m.
    """
    lanes: list[list[dict[str, float]]] = []
    saw_left = False
    saw_right = False
    width = int(bgr.shape[1])
    names = ("wide", "main", "narrow")
    for index, (x0, x1) in enumerate(x_spans):
        if x1 - x0 < 8 or x0 >= width:
            continue
        crop = np.ascontiguousarray(bgr[:, int(x0) : int(min(width, x1))])
        if crop.size == 0 or int(crop.max()) == 0:
            continue
        cam_id = names[index] if index < len(names) else None
        for poly in _fit_sector(crop, far_m, cam_id=cam_id):
            if gate_wide and cam_id == "wide":
                poly = [
                    p for p in poly
                    if float(p["y"]) <= WIDE_NEAR_MAX_Y_M and abs(float(p["x"])) <= WIDE_NEAR_MAX_X_M
                ]
                if len(poly) < 2:
                    continue
            # Do not copy a far pixel's x down to y=8. That row is a different
            # distance, and the copy pinned lane_x on the wrong side of the car.
            for point in poly:
                point["src"] = cam_id or ""
            mean_x = sum(float(p["x"]) for p in poly) / float(len(poly))
            if mean_x < 0.0:
                saw_left = True
            else:
                saw_right = True
            lanes.append(poly)
    conf = 0.0
    if saw_left:
        conf += 0.4
    if saw_right:
        conf += 0.4
    if saw_left and saw_right:
        conf = min(1.0, conf + 0.15)
    return LaneResult(conf=float(conf), lanes_bev=lanes, curvature=0.0)


def _estimate_lanes_impl(
    bgr: np.ndarray,
    far_m: float = _MAIN_FAR_M,
    roi_top: float = 0.40,
    x_spans: tuple[tuple[int, int], ...] | None = None,
) -> LaneResult:
    bgr = _as_bgr(bgr)
    if x_spans:
        span = _estimate_span_lanes(bgr, far_m, x_spans)
        return _mark_lane_fit(span, "adaptive" if span.lanes_bev else "none")
    result = _fit_forward_lanes(bgr, far_m, roi_top, legacy=False)
    _mark_lane_fit(result, "adaptive" if result.lanes_bev else "none")
    if len(result.lanes_bev) >= 2 and _has_lane_route(result):
        # Fail closed on gained routes: only trust an adaptive route when the
        # high-recall legacy fit also corroborates a planner route. Otherwise
        # fall back to the legacy fit (main 20ba050 behavior).
        fallback = _fit_forward_lanes(bgr, far_m, roi_top, legacy=True)
        if not _has_lane_route(fallback):
            return _mark_lane_fit(fallback, "fallback")
        # When both fits have a route, if they disagree by at least 0.35 m at
        # 10 m and the adaptive route is farther from center, keep legacy.
        if _prefer_legacy_center(result, fallback):
            return _mark_lane_fit(fallback, "fallback")
        if _same_paint_but_adaptive_bends_more(bgr, result, fallback, roi_top):
            return _mark_lane_fit(fallback, "fallback")
        return result
    # Overexposed rain or sun can leave no contrast between paint and road.
    # Retry with the previous fit, including when the adaptive fit found
    # lines but the planner cannot build a lane pair from them.
    fallback = _fit_forward_lanes(bgr, far_m, roi_top, legacy=True)
    if _has_lane_route(fallback):
        return _mark_lane_fit(fallback, "fallback")
    # Adaptive lines that do not form a planner route are not a route.
    # Returning them with conf > 0 lets engage drive a centered path.
    # Fail closed to the legacy fit, which is main 20ba050 on this frame.
    return _mark_lane_fit(fallback, "fallback" if fallback.lanes_bev else "none")



def _route_x_at(result: LaneResult, y_m: float = 10.0) -> float | None:
    from python.planning.path_predictor import predict_path

    plan = predict_path(
        lanes_bev=result.lanes_bev,
        lane_conf=result.conf,
        curvature=result.curvature,
        tracks=[],
        ego_speed_mps=8.0,
    )
    if not (plan.drivable and plan.path_ego):
        return None
    pts = sorted((float(p["y"]), float(p["x"])) for p in plan.path_ego)
    if not pts or y_m < pts[0][0] - 1e-6 or y_m > pts[-1][0] + 1e-6:
        return None
    ys = np.array([p[0] for p in pts])
    xs = np.array([p[1] for p in pts])
    return float(np.interp(y_m, ys, xs))


def _prefer_legacy_center(adaptive: LaneResult, legacy: LaneResult) -> bool:
    adaptive_x = _route_x_at(adaptive)
    legacy_x = _route_x_at(legacy)
    if adaptive_x is None or legacy_x is None:
        return False
    return abs(adaptive_x - legacy_x) >= 0.35 and abs(adaptive_x) > abs(legacy_x)


def _same_paint_but_adaptive_bends_more(bgr: np.ndarray, adaptive: LaneResult, legacy: LaneResult, roi_top: float) -> bool:
    """Keep main's route when the adaptive fit mostly retraces the same paint but bends more.

    The adaptive mask helps by removing broad false paint or finding paint the
    legacy mask misses. When both masks cover mostly the same pixels, changing
    the detected stripe edges can add curvature to a straight lane.
    """
    from python.planning.path_predictor import predict_path

    def curvature(res: LaneResult) -> float:
        return float(predict_path(
            lanes_bev=res.lanes_bev, lane_conf=res.conf, curvature=res.curvature,
            tracks=[], ego_speed_mps=8.0,
        ).curvature)

    if abs(curvature(adaptive)) <= abs(curvature(legacy)):
        return False
    a = lane_paint_mask(bgr)
    b = _side_rear_paint_mask(bgr)
    h, w = a.shape[:2]
    roi = lane_roi_mask(h, w, float(roi_top))
    a = cv2.bitwise_and(a, roi)
    b = cv2.bitwise_and(b, roi)
    shared = cv2.countNonZero(cv2.bitwise_and(a, b))
    different = cv2.countNonZero(cv2.bitwise_xor(a, b))
    # Shared paint is at least half of the union.
    return shared > 0 and shared >= different


def _has_lane_route(result: LaneResult) -> bool:
    if not result.lanes_bev or result.conf <= 0.0:
        return False
    from python.planning.path_predictor import predict_path

    plan = predict_path(
        lanes_bev=result.lanes_bev,
        lane_conf=result.conf,
        curvature=result.curvature,
        tracks=[],
        ego_speed_mps=8.0,
    )
    return bool(plan.drivable and plan.path_ego)


def _fit_forward_lanes(
    bgr: np.ndarray,
    far_m: float,
    roi_top: float,
    *,
    legacy: bool,
) -> LaneResult:
    bgr = _as_bgr(bgr)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    paint = _side_rear_paint_mask(bgr) if legacy else lane_paint_mask(bgr)
    # Boundary of a solid stripe. A low-gradient yellow line has almost no Canny edge.
    grad = cv2.morphologyEx(paint, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    # Canny only on the paint. A sky/road wedge is not a stripe, so that
    # silhouette cannot score a left lane and a right lane.
    near = cv2.dilate(paint, np.ones((3, 3), np.uint8))
    crop = cv2.bitwise_and(
        cv2.bitwise_or(cv2.bitwise_and(edges, near), grad),
        lane_roi_mask(h, w, float(roi_top)) if legacy else _lane_roi_interior(h, w, float(roi_top)),
    )
    lines = cv2.HoughLinesP(crop, 1, np.pi / 180, threshold=40, minLineLength=40, maxLineGap=80)
    left, right = [], []
    for x1, y1, x2, y2 in hough_segments(lines):
        if x2 == x1:
            continue
        slope = (y2 - y1) / float(x2 - x1)
        if abs(slope) < 0.3:
            continue
        (left if slope < 0 else right).append((x1, y1, x2, y2, slope))
    conf = 0.0
    lanes_bev: list[list[dict[str, float]]] = []
    curv = 0.0
    if left:
        lanes_bev.extend(chain_lane_segments(left, w, h, far_m))
        conf += 0.4
    if right:
        lanes_bev.extend(chain_lane_segments(right, w, h, far_m))
        conf += 0.4
    if left and right:
        # crude curvature from mean slope asymmetry
        ls = np.mean([s[-1] for s in left])
        rs = np.mean([s[-1] for s in right])
        curv = float(np.clip((ls + rs) * 0.02, -0.05, 0.05))
        conf = min(1.0, conf + 0.15)
    return LaneResult(conf=float(conf), lanes_bev=lanes_bev, curvature=curv)
