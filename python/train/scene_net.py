"""One scene net for the 2272×192 strip.

The net predicts lanes, curbs, cars, signs, and lights. It has an optional ctl head (offline only).
``predict_path`` turns the scene into the path. The same weights take whatever
step time the recorder stored: each forward consumes the real seconds since
the previous strip. FP32 on compute capability older than 7.0 (Pascal 6.1).
Automatic mixed precision at 7.0 and newer. The exported ONNX graph is FP32
either way.

Memory is 15 seconds of real time. It is not a fixed step count. A short
skip adds the recent tokens whose age is still inside ``RESIDUAL_S`` seconds.
That skip is not a fixed 8 steps, and it is not a second model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from python.data.strip_writer import CANVAS_H, CANVAS_W, SECTORS, STRIP_ORDER
from python.debug.lane_targets import LANE_GT_DIM, lane_gt_from_record

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None
    nn = None

MEMORY_S = 15.0
STEM_CHANNELS = (32, 64, 128, 128)
SECTOR_FEAT = 64
TOKEN_DIM = 512
GRU_HIDDEN = 512
# The skip covers this many seconds of real time, not a fixed step count.
RESIDUAL_S = 1.5
# The ring is sized for a 60 Hz step so a faster-than-5 Hz strip still fits
# the whole span. Slower steps simply leave more of the ring unused.
RESIDUAL_MIN_DT = 1.0 / 60.0
RESIDUAL_TOKENS = int(math.ceil(RESIDUAL_S / RESIDUAL_MIN_DT))
# Dropout on the vector that enters the GRU. Not on the hidden state.
GRU_IN_DROPOUT = 0.1
# GroupNorm groups for every stem width. 32, 64, and 128 all divide by 8.
STEM_GROUPS = 8
# Bins across the sector width. Averaging the whole map made a lane on the
# left and a lane on the right the same 64 floats, so the head stayed a constant.
HORIZ_BINS = 8
N_LANES = 6
LANE_POINTS = 16
N_CURBS = 2
N_OBJECTS = 16
OBJECT_FEAT = 8
N_SIGNS = 8
SIGN_FEAT = 4

# Columns of objects[16, 8]: x, y, yaw, length, width, speed, partial, unseen_s.
# Length and width are not labels. A missing size stays 0, and the loss
# ignores those two columns (object_feature_keep). 4.5 m x 1.8 m was a filler.
# Columns of signs[8, 4]: x, y, misses, seen fraction.
# Recorder/labels v2 (Michael, 2026-11-23): no people class. Five classes, so
# object_class_head is N_OBJECTS * 5 = 80 outputs. A pre-v2 checkpoint or ONNX
# has 96 (six classes); ``check_object_class_head`` refuses it by name.
OBJECT_CLASSES = ("vehicle", "car", "truck", "bus", "bike")
OBJECT_CLASSES_PRE_V2 = 6
OBJECT_SIZE_COLS = (3, 4)
SIGN_CLASSES = ("stop_sign", "yield", "traffic_light", "speed_limit")
LAMP_STATES = ("unknown", "red", "yellow", "green")


class ObjectClassCountError(ValueError):
    """A checkpoint / output built for a different object class list."""


def _object_class_message(got: int, where: str) -> str:
    want = N_OBJECTS * len(OBJECT_CLASSES)
    old = N_OBJECTS * OBJECT_CLASSES_PRE_V2
    why = (
        f" {got} = {N_OBJECTS} slots x {OBJECT_CLASSES_PRE_V2} classes is the pre-v2 list that still had "  # gvd-allow-pedestrian-word
        "'pedestrian'; that class was removed, so these weights cannot be mapped onto the new head. Retrain."  # gvd-allow-pedestrian-word
        if got == old
        else ""
    )
    return (
        f"{where}: object_class has {got} outputs, this build expects {want} "
        f"({N_OBJECTS} x {len(OBJECT_CLASSES)} classes {OBJECT_CLASSES}).{why}"
    )


def check_object_class_head(weights: Mapping[str, Any], where: str = "checkpoint") -> None:
    """Refuse weights whose object_class_head is not N_OBJECTS * len(OBJECT_CLASSES) wide."""
    want = N_OBJECTS * len(OBJECT_CLASSES)
    for key in ("object_class_head.weight", "object_class_head.bias"):
        if key not in weights:
            continue
        shape = getattr(weights[key], "shape", None)
        if shape is None:
            shape = np.shape(np.asarray(weights[key]))
        rows = int(shape[0]) if len(shape) else 0
        if rows != want:
            raise ObjectClassCountError(_object_class_message(rows, f"{where} {key}"))


def object_feature_keep(n: int = OBJECT_FEAT) -> np.ndarray:
    """1 on supervised object columns. Length and width stay 0."""
    keep = np.ones((int(n),), dtype=np.float64)
    for col in OBJECT_SIZE_COLS:
        if 0 <= int(col) < keep.shape[0]:
            keep[int(col)] = 0.0
    return keep


def _fold_object_yaw(objects: np.ndarray) -> np.ndarray:
    """Keep yaw in (-pi, pi] after the float32 cast.

    ``atan2`` returns -pi on one side of the cut; the label uses +pi.
    ``float32(pi)`` is one ulp above pi, so the cast itself leaves the
    interval. Both become the greatest float32 that is still <= pi.
    """
    if objects.ndim != 2 or objects.shape[0] == 0 or objects.shape[-1] < 3:
        return objects
    yaw = objects[:, 2]
    # Compare in float64. A float32 compare casts pi down to float32(pi),
    # which hides the ulp the cast just added.
    yaw64 = yaw.astype(np.float64)
    cap = np.nextafter(np.float32(math.pi), np.float32(0.0))
    pos = np.float32(math.pi)
    neg = np.float32(-math.pi)
    on_pos = (yaw == pos) & (yaw64 > math.pi)
    on_neg = (yaw == neg) & (yaw64 <= -math.pi)
    objects[:, 2] = np.where(on_pos | on_neg, cap, yaw)
    return objects


_CLASS_ALIASES = {
    "stop": "stop_sign",
    "yield_sign": "yield",
    "light": "traffic_light",
    "trafficlight": "traffic_light",
    "speed": "speed_limit",
    "speed_sign": "speed_limit",
    "amber": "yellow",
    "r": "red",
    "g": "green",
    "y": "yellow",
}

# Keyword names of python.planning.path_predictor.predict_path.
# There is no curb argument and no steer argument. A valid curb is one more
# polyline in lanes_bev, which is the road-line list that planner already pairs.
PREDICT_PATH_ARGS = (
    "lanes_bev",
    "lane_conf",
    "curvature",
    "tracks",
    "signs",
    "ego_speed_mps",
    "prior_lanes",
    "length_m",
    "step_m",
    "lane_track",
    "remember",
)

OUTPUT_FIELDS = (
    "lanes",
    "lane_valid",
    "curbs",
    "curb_valid",
    "objects",
    "object_class",
    "object_valid",
    "signs",
    "sign_class",
    "sign_state",
    "sign_valid",
    "lane_gt",
)

LOSS_TERMS = ("points", "class", "lamps", "valid", "lane_gt")
HEAD_NAMES = ("lanes", "curbs", "objects", "signs", "lane_gt")
# Optional control head (``--heads lane_gt,ctl``, offline only). Not in
# OUTPUT_FIELDS / LOSS_TERMS / HEAD_NAMES, so a default net, its export and
# its loss are unchanged.
from python.train.ctl_targets import CTL_FIELDS, CTL_HORIZONS_S, CTL_OUTPUT_FIELDS  # noqa: E402,F401
from python.train.plan_labels import (  # noqa: E402,F401
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_FEAT,
    PLAN_OUTPUT_FIELDS,
    PLAN_STEPS,
    lat_accel_to_curvature,
)

CTL_K = len(CTL_HORIZONS_S)
CTL_BETA = 0.1
# --ctl-loss: huber is the smooth-L1 above on all three channels (the default);
# l1 (B'2) puts steer and throttle on L1, the same error the eval's MAE measures; per-row
# masked mean over horizons. Brake stays smooth-L1.
CTL_LOSSES = ("huber", "l1")

# Torch-free pieces the live supervisor needs live in scene_live (run_vision must
# not import torch at startup); re-exported here for the trainer and the tests.
from python.train.scene_live import _BAD_REASONS, _has_labels, live_strip_fields  # noqa: E402,F401

SCENE_ONNX_NAME = "e2e_scene.onnx"


def scene_head_sizes() -> tuple[tuple[str, int], ...]:
    """Linear heads on the GRU hidden state. Names match the exported net."""
    return (
        ("lane_head", N_LANES * LANE_POINTS * 2),
        ("lane_valid_head", N_LANES),
        ("curb_head", N_CURBS * LANE_POINTS * 2),
        ("curb_valid_head", N_CURBS),
        ("object_head", N_OBJECTS * OBJECT_FEAT),
        ("object_class_head", N_OBJECTS * len(OBJECT_CLASSES)),
        ("object_valid_head", N_OBJECTS),
        ("sign_head", N_SIGNS * SIGN_FEAT),
        ("sign_class_head", N_SIGNS * len(SIGN_CLASSES)),
        ("sign_state_head", N_SIGNS * len(LAMP_STATES)),
        ("sign_valid_head", N_SIGNS),
        ("lane_gt_head", LANE_GT_DIM),
    )


def conv2d_parameter_count(
    in_channels: int,
    out_channels: int,
    kernel: int = 3,
    *,
    bias: bool = True,
) -> int:
    """Weights in one conv. Bias adds one value per output channel."""
    weights = int(out_channels) * int(in_channels) * int(kernel) * int(kernel)
    if bias:
        weights += int(out_channels)
    return weights


def linear_parameter_count(in_features: int, out_features: int, *, bias: bool = True) -> int:
    """Weights in one linear layer."""
    weights = int(out_features) * int(in_features)
    if bias:
        weights += int(out_features)
    return weights


def gru_parameter_count(
    input_size: int,
    hidden_size: int,
    num_layers: int = 1,
    *,
    bias: bool = True,
    bidirectional: bool = False,
) -> int:
    """Weights in a PyTorch GRU.

    Each layer has three gates. ``weight_ih`` is ``3H x input``, ``weight_hh``
    is ``3H x H``, and bias adds two vectors of length ``3H`` when enabled.
    """
    directions = 2 if bidirectional else 1
    total = 0
    hidden = int(hidden_size)
    for layer in range(int(num_layers)):
        layer_in = int(input_size) if layer == 0 else hidden * directions
        gates = 3 * hidden
        per_direction = gates * layer_in + gates * hidden
        if bias:
            per_direction += gates + gates
        total += per_direction * directions
    return total


def groupnorm_parameter_count(num_channels: int) -> int:
    """Affine GroupNorm: one scale and one shift per channel. Groups add none."""
    return 2 * int(num_channels)


def _validate_stem_channels(channels: Any) -> tuple[int, ...]:
    widths: list[int] = []
    for cout in channels:
        if isinstance(cout, bool) or not isinstance(cout, int):
            raise ValueError(f"stem width must be a positive integer, got {cout!r}")
        if cout <= 0:
            raise ValueError(f"stem width {cout} must be positive")
        if cout % STEM_GROUPS != 0:
            raise ValueError(f"stem width {cout} is not divisible by {STEM_GROUPS} groups")
        widths.append(cout)
    if not widths:
        raise ValueError("stem_channels must not be empty")
    return tuple(widths)


def stem_spec(channels: tuple[int, ...] | None = None) -> tuple[tuple[str, int, int], ...]:
    """Shared stem as Conv, GroupNorm, ReLU for each width.

    BatchNorm is not in this stack. A batch of one strip is a legal step.
    ``channels`` defaults to ``STEM_CHANNELS``, which is the exported net.
    """
    rows: list[tuple[str, int, int]] = []
    cin = 3
    widths = STEM_CHANNELS if channels is None else _validate_stem_channels(channels)
    for width in widths:
        rows.append(("conv", cin, width))
        rows.append(("groupnorm", STEM_GROUPS, width))
        rows.append(("relu", 0, width))
        cin = width
    return tuple(rows)


def architecture_parameter_count() -> int:
    """Trainable weights of the exported scene net, from the layer sizes.

    The stem is shared, so it is counted once. GroupNorm adds its affine
    scale and shift. ReLU, the residual, and the sigmoids add no weights.
    This is the count before any tensor exists.
    """
    total = 0
    for kind, left, right in stem_spec():
        if kind == "conv":
            total += conv2d_parameter_count(left, right, 3, bias=True)
        elif kind == "groupnorm":
            total += groupnorm_parameter_count(right)
    total += linear_parameter_count(STEM_CHANNELS[-1] * HORIZ_BINS, SECTOR_FEAT, bias=True)
    total += gru_parameter_count(TOKEN_DIM + 1, GRU_HIDDEN, num_layers=1, bias=True)
    for _name, out in scene_head_sizes():
        total += linear_parameter_count(GRU_HIDDEN, out, bias=True)
    return total


def checkpoint_arch(cams: tuple[str, ...] | None = None) -> str:
    """Stem identity stored in a pause file.

    A file from the conv-relu stem has no tag, or a different count, and
    must not load into this GroupNorm stem. A camera subset adds its names
    so an eight-camera pause is not loaded into a main-only net.
    """
    base = f"groupnorm-stem:{architecture_parameter_count()}"
    if cams and tuple(cams) != tuple(STRIP_ORDER):
        return base + ":cams=" + ",".join(cams)
    return base


def count_module_parameters(module: Any) -> int:
    """Sum trainable parameter elements on a built module."""
    total = 0
    for param in module.parameters():
        if not bool(getattr(param, "requires_grad", True)):
            continue
        total += int(param.numel())
    return total


def default_onnx_path() -> Path:
    """FP32 export. Lives on the data disk, not in the repo."""
    from python.data.data_root import models_dir

    return models_dir() / SCENE_ONNX_NAME


def torch_ready() -> bool:
    return torch is not None


def split_capability(capability: Any) -> tuple[int, int] | None:
    """Parse a compute capability. ``None`` means there is no GPU capability."""
    if capability is None:
        return None
    if isinstance(capability, str):
        capability = float(capability.strip())
    if isinstance(capability, (tuple, list)):
        if len(capability) < 2:
            return None
        return int(capability[0]), int(capability[1])
    value = float(capability)
    if not math.isfinite(value):
        return None
    major = int(math.floor(value + 1e-9))
    minor = int(round((value - major) * 10.0))
    if minor >= 10:
        major += 1
        minor -= 10
    if minor < 0:
        minor = 0
    return major, minor


def amp_enabled(capability: Any) -> bool:
    """True only for compute capability 7.0 or newer.

    Pascal (6.1) and anything older stay FP32. A missing capability stays FP32.
    """
    parts = split_capability(capability)
    if parts is None:
        return False
    return parts >= (7, 0)


def precision_for_capability(capability: Any) -> str:
    """``amp`` at compute 7.0+, otherwise ``fp32``."""
    return "amp" if amp_enabled(capability) else "fp32"


def letterbox_rect(
    src_w: int,
    src_h: int,
    dst_w: int = 256,
    dst_h: int = CANVAS_H,
) -> tuple[int, int, int, int]:
    """Fitted width, height, and top-left pad for a letterbox into ``dst``."""
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    nw = max(1, min(dst_w, int(round(src_w * scale))))
    nh = max(1, min(dst_h, int(round(src_h * scale))))
    x0 = (dst_w - nw) // 2
    y0 = (dst_h - nh) // 2
    return nw, nh, x0, y0


def step_dt(dt_s: float | None) -> float:
    """Seconds the GRU consumes. The first strip has no previous step.

    The value is the recorded gap. It is not rewritten to 0.2 s.
    """
    if dt_s is None:
        return 0.0
    return float(dt_s)


def residual_ages(
    dts: list[float],
    span_s: float = RESIDUAL_S,
    capacity: int = RESIDUAL_TOKENS,
) -> list[float]:
    """Age of each ring slot after consuming the real step times.

    Empty slots start older than ``span_s``. Each step ages the ring by that
    step's seconds, drops the oldest slot, and appends the new token at age 0.
    """
    empty = float(span_s) + 1.0
    ages = [empty] * int(capacity)
    for dt in dts:
        step = float(dt)
        ages = [age + step for age in ages]
        ages = ages[1:] + [0.0]
    return ages


def residual_keep_count(
    dts: list[float],
    span_s: float = RESIDUAL_S,
    capacity: int = RESIDUAL_TOKENS,
) -> int:
    """How many ring slots are still inside the skip span."""
    return sum(1 for age in residual_ages(dts, span_s, capacity) if age <= float(span_s))


def memory_windows(rows: list[Mapping[str, Any]], memory_s: float = MEMORY_S) -> list[list[Mapping[str, Any]]]:
    """Group strips into windows of at most ``memory_s`` real seconds.

    Every row is kept. Nothing is inserted or dropped to hit a fixed rate.
    A row that would push the window past ``memory_s`` starts the next window.
    """
    if not rows:
        return []
    windows: list[list[Mapping[str, Any]]] = []
    cur: list[Mapping[str, Any]] = [rows[0]]
    t0 = float(rows[0]["t"])
    for row in rows[1:]:
        t = float(row["t"])
        if t - t0 > float(memory_s):
            windows.append(cur)
            cur = [row]
            t0 = t
        else:
            cur.append(row)
    windows.append(cur)
    return windows


def _finite(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _marked_bad(blob: Any) -> bool:
    if not isinstance(blob, dict):
        return False
    if blob.get("bad") is True:
        return True
    for key in ("override", "reason", "disengage_reason"):
        reason = str(blob.get(key) or "").strip().lower()
        if reason in _BAD_REASONS:
            return True
    return False


def moment_ok(wheel: Any, pedals: Any) -> bool:
    """False when wheel or pedals mark a bad moment.

    In-range controls are kept. These channels are a gate, not a loss target.
    """
    if wheel is None:
        wheel = {}
    if pedals is None:
        pedals = {}
    if not isinstance(wheel, dict) or not isinstance(pedals, dict):
        return False
    if _marked_bad(wheel) or _marked_bad(pedals):
        return False
    steer = None
    for key in ("steer", "steering_input", "steering"):
        if key in wheel and wheel[key] is not None:
            steer = _finite(wheel[key])
            if steer is None:
                return False
            break
    if steer is not None and abs(steer) > 1.0:
        return False
    for key in ("throttle", "brake"):
        if key not in pedals or pedals[key] is None:
            continue
        val = _finite(pedals[key])
        if val is None or val < 0.0 or val > 1.0:
            return False
    return True


def loss_mask(row: Mapping[str, Any]) -> bool:
    """True when this strip contributes scene loss. Wheel and pedals are the gate."""
    if not moment_ok(row.get("wheel"), row.get("pedals")):
        return False
    tech = row.get("tech")
    return isinstance(tech, dict) and bool(tech)


def _class_index(value: Any, table: tuple[str, ...]) -> int | None:
    if isinstance(value, str):
        key = _CLASS_ALIASES.get(value.strip().lower(), value.strip().lower())
        try:
            return table.index(key)
        except ValueError:
            return None
    try:
        idx = int(value)
    except (TypeError, ValueError):
        return None
    if idx < 0 or idx >= len(table):
        return None
    return idx


def _resample_poly(poly: Any, n: int = LANE_POINTS) -> np.ndarray | None:
    pts: list[tuple[float, float]] = []
    for p in poly or []:
        if isinstance(p, dict):
            x, y = p.get("x"), p.get("y")
        else:
            try:
                x, y = p[0], p[1]
            except (TypeError, IndexError):
                continue
        if x is None or y is None:
            continue
        try:
            pts.append((float(x), float(y)))
        except (TypeError, ValueError):
            continue
    if len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    src = np.linspace(0.0, 1.0, len(arr))
    dst = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(dst, src, arr[:, 0]), np.interp(dst, src, arr[:, 1])], axis=1)


def _as_point_array(value: Any, n_slots: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(points [n,16,2], valid [n])`` when ``value`` is already that tensor."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 3 and arr.shape[1] == LANE_POINTS and arr.shape[2] == 2:
        out = np.zeros((n_slots, LANE_POINTS, 2), dtype=np.float64)
        valid = np.zeros((n_slots,), dtype=np.float64)
        n = min(n_slots, arr.shape[0])
        out[:n] = arr[:n]
        valid[:n] = 1.0
        return out, valid
    return None


def _polys_to_slots(value: Any, n_slots: int) -> tuple[np.ndarray, np.ndarray]:
    packed = _as_point_array(value, n_slots)
    if packed is not None and not isinstance(value, (list, tuple)):
        return packed
    if packed is not None and isinstance(value, np.ndarray):
        return packed
    points = np.zeros((n_slots, LANE_POINTS, 2), dtype=np.float64)
    valid = np.zeros((n_slots,), dtype=np.float64)
    # A list of polylines, or a numeric array that was not already [n,16,2].
    if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[1:] == (LANE_POINTS, 2):
        return packed if packed is not None else (points, valid)
    polys = value if isinstance(value, (list, tuple)) else []
    slot = 0
    for poly in polys:
        if slot >= n_slots:
            break
        sampled = _resample_poly(poly, LANE_POINTS)
        if sampled is None:
            continue
        points[slot] = sampled
        valid[slot] = 1.0
        slot += 1
    return points, valid


def _apply_valid(valid: np.ndarray, given: Any) -> np.ndarray:
    if given is None:
        return valid
    arr = np.asarray(given, dtype=np.float64).reshape(-1)
    out = np.zeros_like(valid)
    n = min(len(out), len(arr))
    out[:n] = arr[:n]
    return out


def _optional_metric(obj: Mapping[str, Any], *keys: str) -> float | None:
    """A finite measurement, or None when the key was not stored.

    Missing length/width must not become the 4.5 m x 1.8 m filler. That pair
    is not a label.
    """
    for key in keys:
        if key not in obj:
            continue
        value = obj[key]
        if value is None or isinstance(value, bool):
            continue
        try:
            out = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(out):
            return out
    return None


def _object_matrix(value: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.zeros((N_OBJECTS, OBJECT_FEAT), dtype=np.float64)
    classes = np.zeros((N_OBJECTS,), dtype=np.int64)
    valid = np.zeros((N_OBJECTS,), dtype=np.float64)
    if value is None:
        return points, classes, valid
    arr = None
    try:
        candidate = np.asarray(value, dtype=np.float64)
        if candidate.ndim == 2 and candidate.shape[1] >= OBJECT_FEAT and np.issubdtype(np.asarray(value).dtype, np.number):
            arr = candidate
    except (TypeError, ValueError):
        arr = None
    if arr is not None:
        n = min(N_OBJECTS, arr.shape[0])
        points[:n] = arr[:n, :OBJECT_FEAT]
        valid[:n] = 1.0
        return points, classes, valid
    slot = 0
    for obj in value or []:
        if slot >= N_OBJECTS:
            break
        if not isinstance(obj, dict):
            continue
        cls = _class_index(obj.get("cls", obj.get("class", "vehicle")), OBJECT_CLASSES)
        if cls is None:
            continue
        partial = obj.get("partial", 0.0)
        if isinstance(partial, bool):
            partial = 1.0 if partial else 0.0
        speed = obj.get("speed_mps", obj.get("speed", 0.0))
        length = _optional_metric(obj, "length", "length_m")
        width = _optional_metric(obj, "width", "width_m")
        points[slot] = (
            float(obj.get("x", 0.0)),
            float(obj.get("y", 0.0)),
            float(obj.get("yaw", obj.get("heading", 0.0))),
            0.0 if length is None else length,
            0.0 if width is None else width,
            float(speed or 0.0),
            float(partial or 0.0),
            float(obj.get("unseen_s", 0.0) or 0.0),
        )
        classes[slot] = cls
        valid[slot] = 1.0
        slot += 1
    return points, classes, valid


def _sign_matrix(value: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points = np.zeros((N_SIGNS, SIGN_FEAT), dtype=np.float64)
    classes = np.zeros((N_SIGNS,), dtype=np.int64)
    states = np.zeros((N_SIGNS,), dtype=np.int64)
    valid = np.zeros((N_SIGNS,), dtype=np.float64)
    if value is None:
        return points, classes, states, valid
    arr = None
    try:
        candidate = np.asarray(value, dtype=np.float64)
        if candidate.ndim == 2 and candidate.shape[1] >= SIGN_FEAT and np.issubdtype(np.asarray(value).dtype, np.number):
            arr = candidate
    except (TypeError, ValueError):
        arr = None
    if arr is not None:
        n = min(N_SIGNS, arr.shape[0])
        points[:n] = arr[:n, :SIGN_FEAT]
        valid[:n] = 1.0
        return points, classes, states, valid
    slot = 0
    for sign in value or []:
        if slot >= N_SIGNS:
            break
        if not isinstance(sign, dict):
            continue
        cls = _class_index(sign.get("cls", sign.get("class", "")), SIGN_CLASSES)
        if cls is None:
            continue
        state = _class_index(sign.get("state") or "unknown", LAMP_STATES)
        if state is None:
            state = 0
        seen = sign.get("seen_fraction", sign.get("seen", 1.0))
        points[slot] = (
            float(sign.get("x", 0.0)),
            float(sign.get("y", 0.0)),
            float(sign.get("misses", 0.0) or 0.0),
            float(1.0 if seen is None else seen),
        )
        classes[slot] = cls
        states[slot] = state
        valid[slot] = 1.0
        slot += 1
    return points, classes, states, valid


def _index_vector(value: Any, table: tuple[str, ...], n: int, fallback: np.ndarray) -> np.ndarray:
    if value is None:
        return fallback
    if isinstance(value, np.ndarray) and value.ndim == 2:
        idx = np.argmax(value, axis=-1).astype(np.int64)
        out = np.zeros((n,), dtype=np.int64)
        m = min(n, len(idx))
        out[:m] = idx[:m]
        return out
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
        out = fallback.copy()
        for i, item in enumerate(value[:n]):
            parsed = _class_index(item, table)
            if parsed is not None:
                out[i] = parsed
        return out
    try:
        arr = np.asarray(value).reshape(-1)
    except (TypeError, ValueError):
        return fallback
    out = fallback.copy()
    for i, item in enumerate(arr[:n]):
        if isinstance(item, str):
            parsed = _class_index(item, table)
        else:
            parsed = _class_index(int(item), table) if np.ndim(item) == 0 else None
            if parsed is None:
                try:
                    parsed = int(item)
                except (TypeError, ValueError):
                    parsed = None
                if parsed is None or parsed < 0 or parsed >= len(table):
                    parsed = None
        if parsed is not None:
            out[i] = parsed
    return out


# Human-confirmed annotation names that may become curb polylines.
# Empty until someone copies a name out of a real sem_classes.json.
# A string that merely looks like a curb ("CURB", "kerb", "guardrail") is not proof.
CURB_NAME_ALLOWLIST: frozenset[str] = frozenset()


def _palette_names(sem_classes: Mapping[str, Any] | None) -> list[str]:
    """Annotation names from a ``sem_classes.json`` payload, id order, skipping 0."""
    if not isinstance(sem_classes, Mapping):
        return []
    classes = sem_classes.get("classes")
    if not isinstance(classes, Mapping):
        return []
    named: list[tuple[int, str]] = []
    for key, name in classes.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        if idx <= 0 or not isinstance(name, str):
            continue
        text = name.strip()
        if not text or text.lower() == "unknown":
            continue
        named.append((idx, text))
    named.sort()
    return [name for _idx, name in named]


def confirmed_curb_names(
    sem_classes: Mapping[str, Any] | None,
    allowlist: frozenset[str] | None = None,
) -> tuple[str, ...]:
    """Palette names a human copied onto the curb allowlist.

    The default allowlist is empty. Matching is the exact string from
    ``sem_classes.json``, not a guess from the letters in the name.
    """
    allowed = CURB_NAME_ALLOWLIST if allowlist is None else frozenset(allowlist)
    if not allowed:
        return ()
    return tuple(name for name in _palette_names(sem_classes) if name in allowed)


def curb_targets(
    sem_classes: Mapping[str, Any] | None = None,
    *,
    points: Any = None,
    allowlist: frozenset[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(curbs [N_CURBS, LANE_POINTS, 2], curb_valid [N_CURBS])``.

    Point labels are written only after palette proof. Without a confirmed
    name both arrays stay zero, including when ``points`` holds road-edge
    xs. This function does not read ``road_edge`` or ``lane_gt``.
    """
    zeros = np.zeros((N_CURBS, LANE_POINTS, 2), dtype=np.float32)
    valid = np.zeros((N_CURBS,), dtype=np.float32)
    if not confirmed_curb_names(sem_classes, allowlist=allowlist) or points is None:
        return zeros, valid
    packed, flags = _polys_to_slots(points, N_CURBS)
    return packed.astype(np.float32), flags.astype(np.float32)


def _read_curb_palette(root: Path | str | None) -> dict[str, Any] | None:
    """``sem_classes.json`` for the curb gate. Missing or invalid → no proof."""
    if root is None:
        return None
    from python.train.sensor_aux import AuxTargetError, read_sem_classes

    try:
        payload = read_sem_classes(root)
    except AuxTargetError:
        return None
    return dict(payload) if payload else None


def curb_palette_for_training(roots: Any) -> Mapping[str, Any] | None:
    """One palette when every recording has a confirmed curb name, else None.

    An explicit ``--heads curbs`` checks this palette. An empty ``--heads``
    still omits ``curbs``: a name match does not label a curb.
    """
    if not roots:
        return None
    chosen: Mapping[str, Any] | None = None
    for root in roots:
        payload = _read_curb_palette(root)
        if not confirmed_curb_names(payload):
            return None
        chosen = payload
    return chosen


def labels_from_tech(tech: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    """Fixed-shape scene labels from a Tech dict, or zeros when labels are absent."""
    tech = tech or {}
    lanes, lane_valid = _polys_to_slots(tech.get("lanes", tech.get("lanes_bev")), N_LANES)
    curbs, curb_valid = _polys_to_slots(tech.get("curbs"), N_CURBS)
    if "lane_valid" in tech:
        lane_valid = _apply_valid(lane_valid, tech.get("lane_valid"))
    if "curb_valid" in tech:
        curb_valid = _apply_valid(curb_valid, tech.get("curb_valid"))
    objects, object_class, object_valid = _object_matrix(tech.get("objects", tech.get("tracks")))
    if "object_class" in tech:
        object_class = _index_vector(tech.get("object_class"), OBJECT_CLASSES, N_OBJECTS, object_class)
    if "object_valid" in tech:
        object_valid = _apply_valid(object_valid, tech.get("object_valid"))
    signs, sign_class, sign_state, sign_valid = _sign_matrix(tech.get("signs"))
    if "sign_class" in tech:
        sign_class = _index_vector(tech.get("sign_class"), SIGN_CLASSES, N_SIGNS, sign_class)
    if "sign_state" in tech:
        sign_state = _index_vector(tech.get("sign_state"), LAMP_STATES, N_SIGNS, sign_state)
    if "sign_valid" in tech:
        sign_valid = _apply_valid(sign_valid, tech.get("sign_valid"))
    return {
        "lanes": lanes.astype(np.float32),
        "lane_valid": lane_valid.astype(np.float32),
        "curbs": curbs.astype(np.float32),
        "curb_valid": curb_valid.astype(np.float32),
        "objects": _fold_object_yaw(objects.astype(np.float32)),
        "object_class": object_class.astype(np.int64),
        "object_valid": object_valid.astype(np.float32),
        "signs": signs.astype(np.float32),
        "sign_class": sign_class.astype(np.int64),
        "sign_state": sign_state.astype(np.int64),
        "sign_valid": sign_valid.astype(np.float32),
    }


def labels_for_row(
    row: Mapping[str, Any] | None,
    *,
    root: Path | str | None = None,
    aux_depth: bool = False,
    aux_sem: bool = False,
    road_edge: bool = False,
    aux_cache: Any = None,
    stop_line: bool = False,
    brake_light_head: bool | None = None,
    depth_hires: bool = False,
) -> dict[str, np.ndarray]:
    """Scene labels plus the ground-truth lane vector when the row has one.

    Old strips without ``lane_gt`` still train the polyline heads. Invalid
    geometry is NaN and its mask is clear, so that term does not pull.
    ``road_edge`` is attached as a separate vector (never copied into paint).
    ``stop_line`` is the training-only ``(y_m, valid)`` scalar. It is not
    written into ``lane_gt``. Depth/sem aux load only when ``root`` is set
    and the matching flag is on.
    A row with ``traffic`` replaces object slots from that probe (ego frame).
    ``brake_light_head`` opens the mask only for a finite brake_lights value.
    A null (failed Electrics attach) stays masked, and the flag adds no ONNX output.
    """
    from pathlib import Path as _Path

    from python.train.sensor_aux import attach_aux_to_labels, road_edge_from_record

    row = row or {}
    tech = row.get("tech") if isinstance(row.get("tech"), Mapping) else row
    labels = labels_from_tech(tech if isinstance(tech, Mapping) else None)
    values, mask = lane_gt_from_record(tech if isinstance(tech, Mapping) else None)
    labels["lane_gt"] = values
    labels["lane_gt_valid"] = mask
    # Curbs are a semantic boundary, not a copy of the mapped road edge or of paint.
    # A palette name on CURB_NAME_ALLOWLIST is not a polyline. Nothing here sets
    # curb_valid from that class id, so stuffed tech curbs stay off.
    curbs, curb_valid = curb_targets(None)
    labels["curbs"] = curbs
    labels["curb_valid"] = curb_valid
    # ctl targets exist only on rows the trainer attached them to (--heads ...,ctl).
    if "ctl" in row and "ctl_valid" in row:
        labels["ctl"] = np.asarray(row["ctl"], dtype=np.float32).reshape(3, CTL_K)
        labels["ctl_valid"] = np.asarray(row["ctl_valid"], dtype=np.float32).reshape(3, CTL_K)
    if "lead_valid" in row and "lead_values" in row:
        from python.train.laplace_loss import LEAD_FEAT, LEAD_K

        labels["lead_valid"] = np.asarray(row["lead_valid"], dtype=np.float32).reshape(LEAD_K)
        labels["lead_values"] = np.asarray(row["lead_values"], dtype=np.float32).reshape(LEAD_K, LEAD_FEAT)
        if "lead_mask" in row:
            labels["lead_mask"] = np.asarray(row["lead_mask"], dtype=np.float32).reshape(LEAD_K, LEAD_FEAT)
    # Opt-in --plan-head targets exist only on rows attach_plan_targets wrote them to.
    if "plan_traj" in row and "plan_mask" in row:
        plan_arr = np.asarray(row["plan_traj"], dtype=np.float32)
        labels["plan_traj"] = plan_arr.reshape(-1, PLAN_FEAT)
        labels["plan_mask"] = np.asarray(row["plan_mask"], dtype=np.float32).reshape(-1)
        if "plan_action" in row:
            labels["plan_action"] = np.asarray(row["plan_action"], dtype=np.float32).reshape(2)
        if "plan_action_valid" in row:
            labels["plan_action_valid"] = np.asarray(row["plan_action_valid"], dtype=np.float32).reshape(2)
    qc_masked = bool(row.get("clip_qc_masked")) or bool(row.get("driving_target_masked"))
    labels["driving_target_valid"] = np.float32(0.0 if qc_masked else 1.0)
    if qc_masked:
        labels["lane_gt_valid"] = np.zeros_like(labels["lane_gt_valid"])
        if "ctl_valid" in labels:
            labels["ctl_valid"] = np.zeros_like(labels["ctl_valid"])
        if "lead_valid" in labels:
            labels["lead_valid"] = np.full_like(labels["lead_valid"], np.nan)
        if "lead_mask" in labels:
            labels["lead_mask"] = np.zeros_like(labels["lead_mask"])
        if "plan_mask" in labels:
            labels["plan_mask"] = np.zeros_like(labels["plan_mask"])
        if "plan_action_valid" in labels:
            labels["plan_action_valid"] = np.zeros_like(labels["plan_action_valid"])
    # Separate road-edge capability only when the head is requested. Not paint.
    if road_edge:
        record: dict[str, Any] = {}
        if isinstance(tech, Mapping):
            record.update(tech)
        record.update(row)
        re_v, re_m = road_edge_from_record(record)
        labels["road_edge"] = re_v
        labels["road_edge_valid"] = re_m
    if stop_line:
        from python.train.intersection_labels import stop_line_arrays

        stop_y, stop_m = stop_line_arrays(row if isinstance(row, Mapping) else None)
        labels["stop_line"] = stop_y
        labels["stop_line_valid"] = stop_m
    if root is not None and (aux_depth or aux_sem) and row.get("i") is not None:
        labels = attach_aux_to_labels(
            labels,
            root=_Path(root),
            index=int(row["i"]),
            row=row,
            want_depth=bool(aux_depth),
            want_sem=bool(aux_sem),
            want_road_edge=False,
            aux_cache=aux_cache,
            want_depth_hires=bool(depth_hires),
        )
    from python.train.vehicle_labels import traffic_object_labels

    labels.update(traffic_object_labels(row, brake_light_head=brake_light_head))
    return labels


def _field(scene: Any, name: str, default: Any = None) -> Any:
    if isinstance(scene, dict):
        return scene.get(name, default)
    return getattr(scene, name, default)


def _numpy(value: Any) -> np.ndarray:
    if torch is not None and torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _slot_name(value: Any, table: tuple[str, ...]) -> str:
    if isinstance(value, str):
        key = _CLASS_ALIASES.get(value.strip().lower(), value.strip().lower())
        if key in table:
            return key
        return table[0]
    arr = _numpy(value)
    if arr.ndim == 0:
        idx = int(arr)
    else:
        idx = int(np.argmax(arr))
    idx = max(0, min(len(table) - 1, idx))
    return table[idx]


def _poly_dicts(points: np.ndarray) -> list[dict[str, float]]:
    out = []
    for x, y in np.asarray(points, dtype=np.float64).reshape(-1, 2):
        out.append({"x": float(x), "y": float(y), "z": 0.0})
    return out


def scene_to_predict_kwargs(scene: Any, *, ego_speed_mps: float = 0.0) -> dict[str, Any]:
    """Map scene tensors onto ``predict_path`` keywords.

    The returned keys are a subset of ``PREDICT_PATH_ARGS``. Curbs are extra
    polylines in ``lanes_bev``. Steering is unchanged because this dict is not
    a steer command and ``predict_path`` does not take one.
    """
    lanes = _numpy(_field(scene, "lanes"))
    lane_valid = _numpy(_field(scene, "lane_valid")).reshape(-1)
    curbs = _numpy(_field(scene, "curbs"))
    curb_valid = _numpy(_field(scene, "curb_valid")).reshape(-1)
    objects = _numpy(_field(scene, "objects"))
    object_class = _numpy(_field(scene, "object_class"))
    if object_class.ndim >= 2 and int(object_class.shape[-1]) != len(OBJECT_CLASSES):
        raise ObjectClassCountError(
            _object_class_message(int(object_class.shape[-1]) * N_OBJECTS, "scene output")
        )
    object_valid = _numpy(_field(scene, "object_valid")).reshape(-1)
    signs = _numpy(_field(scene, "signs"))
    sign_class = _field(scene, "sign_class")
    sign_state = _field(scene, "sign_state")
    sign_valid_raw = _field(scene, "sign_valid", None)
    sign_valid = (
        np.ones((signs.shape[0],), dtype=np.float64)
        if sign_valid_raw is None
        else _numpy(sign_valid_raw).reshape(-1)
    )

    polylines: list[list[dict[str, float]]] = []
    for i, flag in enumerate(lane_valid):
        if float(flag) <= 0.5:
            continue
        polylines.append(_poly_dicts(lanes[i]))
    for i, flag in enumerate(curb_valid):
        if float(flag) <= 0.5:
            continue
        polylines.append(_poly_dicts(curbs[i]))

    tracks = []
    for i, flag in enumerate(object_valid):
        if float(flag) <= 0.5:
            continue
        row = objects[i]
        tracks.append(
            {
                "id": int(i),
                "cls": _slot_name(object_class[i], OBJECT_CLASSES),
                "x": float(row[0]),
                "y": float(row[1]),
                "yaw": float(row[2]),
                "length": float(row[3]),
                "width": float(row[4]),
                "speed_mps": float(row[5]),
                "partial": bool(float(row[6]) >= 0.5),
                "unseen_s": float(row[7]),
            }
        )

    sign_rows = []
    for i, flag in enumerate(sign_valid):
        if float(flag) <= 0.5:
            continue
        row = signs[i]
        sign_rows.append(
            {
                "cls": _slot_name(sign_class[i], SIGN_CLASSES),
                "x": float(row[0]),
                "y": float(row[1]),
                "misses": int(round(max(0.0, float(row[2])))),
                "seen_fraction": float(row[3]),
                "state": _slot_name(sign_state[i], LAMP_STATES),
            }
        )

    conf = float(np.mean(np.asarray(lane_valid, dtype=np.float64))) if lane_valid.size else 0.0
    kwargs = {
        "lanes_bev": polylines,
        "lane_conf": conf,
        "tracks": tracks,
        "signs": sign_rows,
        "ego_speed_mps": float(ego_speed_mps),
    }
    extra = set(kwargs) - set(PREDICT_PATH_ARGS)
    if extra:
        raise RuntimeError(f"scene adapter emitted unknown planner args: {sorted(extra)}")
    return kwargs


def assign_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment. Each row and each column is used at most once.

    Rectangular costs assign ``min(rows, cols)`` pairs. Pairs are ``(row, col)``
    in the original matrix. A non-finite cost never enters the search: NaN does
    not compare as less-than, and an all-NaN matrix would not return.
    """
    matrix = np.array(cost, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or matrix.size == 0:
        return []
    finite = np.isfinite(matrix)
    if not bool(finite.any()):
        return []
    if not bool(finite.all()):
        finite_vals = matrix[finite]
        span = float(np.max(finite_vals) - np.min(finite_vals))
        penalty = float(np.max(finite_vals)) + span + 1.0
        if not np.isfinite(penalty):
            return []
        matrix[~finite] = penalty
    n_rows, n_cols = matrix.shape
    transposed = False
    work = matrix
    if n_rows > n_cols:
        work = matrix.T.copy()
        n_rows, n_cols = work.shape
        transposed = True
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    parent = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    for i in range(1, n_rows + 1):
        parent[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(parent[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if used[j]:
                    continue
                cur = work[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = float(minv[j])
                    j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[parent[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if parent[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            parent[j0] = parent[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if parent[j] == 0:
            continue
        row = int(parent[j] - 1)
        col = j - 1
        if transposed:
            pairs.append((col, row))
        else:
            pairs.append((row, col))
    return pairs


@dataclass
class ScenePrediction:
    lanes: Any
    lane_valid: Any
    curbs: Any
    curb_valid: Any
    objects: Any
    object_class: Any
    object_valid: Any
    signs: Any
    sign_class: Any
    sign_state: Any
    sign_valid: Any
    lane_gt: Any = None
    # Only a ctl net fills these: (K,) per channel, (B, K) in a batch.
    ctl_steer: Any = None
    ctl_throttle: Any = None
    ctl_brake: Any = None
    # Training-only aux / road_edge (never default ONNX outputs).
    aux_depth: Any = None
    # depth_hires only: (B, 1, 48, 64) far/sky logit beside the 48x64 aux_depth.
    aux_depth_far: Any = None
    aux_sem_logits: Any = None
    # Opt-in B36 LaneDrivableHead logits: (B, 3, 48, 64) off SharedStem pyramid (default OFF).
    lane_drivable_logits: Any = None
    road_edge: Any = None
    # Training-only stop-line scalar (y_m, valid). Not an ONNX output.
    stop_line: Any = None
    # Opt-in OpenPilot-style 10 s trajectory plan + lat/long action head (default OFF, not in OUTPUT_FIELDS).
    plan_traj: Any = None
    plan_action: Any = None
    plan_curvature: Any = None
    # Opt-in Laplace uncertainty scales & lead forecast (default OFF; not ONNX outputs).
    lanes_scale: Any = None
    lane_gt_scale: Any = None
    objects_scale: Any = None
    lead_prob: Any = None
    lead_mu: Any = None
    lead_scale: Any = None

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in OUTPUT_FIELDS}


@dataclass
class SceneState:
    """GRU hidden plus a residual ring.

    ``mask`` stores each token's age in seconds. A slot older than
    ``RESIDUAL_S`` is left out of the skip. The ring length is only the
    storage cap.
    """

    h: Any
    tokens: Any
    mask: Any


def _lane_gt_present(pred: ScenePrediction, target: Mapping[str, Any]) -> bool:
    """True when this batch has a lane_gt term at all: torch, a head output, and a target."""
    return (
        torch is not None
        and getattr(pred, "lane_gt", None) is not None
        and "lane_gt" in target
        and "lane_gt_valid" in target
    )


def _lane_gt_parts(
    functional: Any,
    pred: ScenePrediction,
    target: Mapping[str, Any],
    device: Any,
    dtype: Any,
    zero: Any = None,
    *,
    lane_loss: str = "huber",
    use_laplace: bool = False,
) -> tuple[Any, Any] | None:
    """``(conf_bce, lane_reg)``: BCE on the confidence, smooth-L1 on the rest.

    ``None`` when there is no lane_gt term (torch missing, no head output, or
    no target): the caller decides what "absent" is, so nobody multiplies a
    placeholder ``zero`` by ``conf_weight``. ``zero`` is accepted and unused.
    The confidence slot is a probability already (sigmoid in the head).
    """
    if not _lane_gt_present(pred, target):
        return None
    pred_v = pred.lane_gt.to(device=device, dtype=dtype).reshape(-1, LANE_GT_DIM)
    goal = target["lane_gt"].to(device=device, dtype=dtype).reshape(-1, LANE_GT_DIM)
    mask = target["lane_gt_valid"].to(device=device, dtype=dtype).reshape(-1, LANE_GT_DIM)
    conf = pred_v[:, -1].clamp(1e-6, 1.0 - 1e-6)
    if "driving_target_valid" in target:
        drive_valid = target["driving_target_valid"].to(device=device, dtype=dtype).reshape(-1)
        bce_per = functional.binary_cross_entropy(conf, goal[:, -1], reduction="none") * drive_valid
        bce = bce_per.sum() / drive_valid.sum().clamp(min=1.0)
    else:
        bce = functional.binary_cross_entropy(conf, goal[:, -1])
    # A slot is supervised only when its mask is on AND its stored goal is finite.
    # A NaN goal under mask 1 is a corrupt record, not "a lane at 0 m": it leaves
    # the mean. The goal is swapped to 0 only so the masked slot's (zeroed)
    # gradient cannot turn into NaN * 0. The prediction is NOT sanitised: a NaN
    # head output stays a NaN loss instead of being hidden as a finite number.
    goal_raw = goal[:, :-1]
    goal_ok = torch.isfinite(goal_raw)
    values = pred_v[:, :-1]
    goal_v = torch.where(goal_ok, goal_raw, torch.zeros_like(goal_raw))
    value_mask = mask[:, :-1] * goal_ok.to(dtype)
    denom = value_mask.sum().clamp(min=1.0)
    if use_laplace and getattr(pred, "lane_gt_scale", None) is not None:
        from python.train.laplace_loss import laplace_nll

        scale_v = pred.lane_gt_scale.to(device=device, dtype=dtype).reshape(-1, LANE_GT_DIM - 1)
        return bce, laplace_nll(values, scale_v, goal_raw, mask=value_mask, scale_is_positive=True)
    kind = str(lane_loss or "huber").strip().lower()
    if kind in ("mse", "l2"):
        residual = functional.mse_loss(values, goal_v, reduction="none")
    elif kind == "l1":
        residual = functional.l1_loss(values, goal_v, reduction="none")
    else:
        # Huber. Smooth-L1 is that loss: quadratic near zero, linear past 1.
        residual = functional.smooth_l1_loss(values, goal_v, reduction="none")
    # Masked slots stay out of the mean. A stored NaN is not a real zero.
    residual = torch.where(value_mask > 0.5, residual, torch.zeros_like(residual))
    return bce, residual.sum() / denom


def _lane_gt_loss(
    functional: Any,
    pred: ScenePrediction,
    target: Mapping[str, Any],
    device: Any,
    dtype: Any,
    zero: Any,
    *,
    lane_loss: str = "huber",
    conf_weight: float = 1.0,
) -> Any:
    """``conf_weight`` x confidence BCE plus the lookahead regression.

    No lane_gt term: ``zero`` comes back unchanged and unweighted. No
    arithmetic touches it, so a placeholder (or a tensor) is returned as is.
    """
    parts = _lane_gt_parts(functional, pred, target, device, dtype, lane_loss=lane_loss)
    if parts is None:
        return zero
    bce, reg = parts
    return float(conf_weight) * bce + reg


def has_lane_gt(labels: Mapping[str, Any] | None) -> bool:
    """True when a row's labels carry at least one valid ``lane_gt`` slot."""
    if not labels or "lane_gt_valid" not in labels:
        return False
    mask = labels["lane_gt_valid"]
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    return bool(np.any(np.asarray(mask, dtype=np.float32) > 0.5))


class LaneGtMissingError(RuntimeError):
    """The ``lane_gt`` head is on, but no batch in an epoch had a lane_gt target."""


class LaneGtCoverage:
    """Count training batches without a ``lane_gt`` target, one epoch at a time.

    A batch is missing lane_gt when none of its supervised rows has a valid
    lane_gt slot; ``_lane_gt_loss`` returns ``zero`` for those rows. A mixed
    epoch only logs the share. An epoch where every batch is missing it, with
    the lane_gt head on, raises ``LaneGtMissingError``: that run would train
    nothing on the head it reports.
    """

    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.reset()

    def reset(self) -> None:
        self.batches = 0
        self.missing = 0

    def note(self, has_target: bool) -> None:
        self.batches += 1
        if not has_target:
            self.missing += 1

    def close_epoch(self, epoch: int, planned: int = 0) -> dict[str, Any]:
        """Log and reset. ``planned`` is the epoch's train window count.

        Zero counted batches with ``planned`` windows and the head on means
        no step carried a supervised lane_gt row at all: that raises too. A
        paused or empty epoch passes ``planned=0`` and only resets.
        """
        batches, missing = int(self.batches), int(self.missing)
        share = (missing / batches) if batches else None
        summary = {"epoch": int(epoch), "batches": batches, "missing": missing, "share": share}
        self.reset()
        if batches:
            print(
                f"[GVD] lane_gt missing epoch={int(epoch)} batches={missing}/{batches} "
                f"share={share:.1%}" + ("" if self.enabled else " (lane_gt head off)"),
                flush=True,
            )
        if self.enabled and not batches and int(planned) > 0:
            print(f"[GVD] lane_gt missing epoch={int(epoch)} batches=0/0 planned={int(planned)}", flush=True)
            raise LaneGtMissingError(
                f"epoch {int(epoch)}: {int(planned)} training windows ran zero lane_gt steps, but the "
                "lane_gt head is on. No window had a supervised row; check the recording's lane_gt fields."
            )
        if self.enabled and batches and missing == batches:
            raise LaneGtMissingError(
                f"epoch {int(epoch)}: all {batches} training batches have no lane_gt target, but the "
                "lane_gt head is on. The recording has no lane_gt / lane_offset_m fields; re-collect, "
                "or pass --heads without lane_gt."
            )
        return summary


def head_names(heads: tuple[str, ...] | list[str] | None) -> frozenset[str]:
    """Which scene heads contribute loss. ``None`` means every default head.

    An empty tuple or list trains none of the named scene heads (``aux_depth`` /
    ``aux_sem`` still pull when their weights are > 0). Used by ``--recipe trainer2``
    stage 1 (depth/sem only).
    """
    from python.train.cam_strip import parse_heads

    if heads is None:
        return frozenset(HEAD_NAMES)
    if len(tuple(heads)) == 0:
        return frozenset()
    return frozenset(parse_heads(",".join(str(name) for name in heads)))


def resolve_train_heads(
    text: str | None,
    sem_classes: Mapping[str, Any] | None = None,
    *,
    allowlist: frozenset[str] | None = None,
) -> tuple[str, ...]:
    """Loss heads for a ``--heads`` string.

    ``ctl`` and ``road_edge`` are included only when named. An empty string
    trains every default head except ``curbs``. A palette name on
    ``CURB_NAME_ALLOWLIST`` does not put ``curbs`` back: no labeler sets
    ``curb_valid`` from that class id, and an all-zero mask must not be the
    BCE target for ticks that were never labeled.

    An explicit ``curbs`` (``--heads curbs`` or ``lane_gt,curbs``) raises
    ``ValueError`` until a labeler sets ``curb_valid`` from a
    ``CURB_NAME_ALLOWLIST`` class id. A name match is not that labeler, so
    the zero mask is not a BCE target for "never a curb".
    """
    from python.train.cam_strip import parse_heads

    names = parse_heads(text)
    explicit = bool(str(text or "").strip())
    if explicit and "curbs" in names:
        confirmed = confirmed_curb_names(sem_classes, allowlist=allowlist)
        matched = ", ".join(confirmed) if confirmed else "none"
        raise ValueError(
            "refusing --heads curbs until a labeler sets curb_valid from a "
            f"CURB_NAME_ALLOWLIST class id (match: {matched})"
        )
    # Empty --heads never restores curbs on a name match. There is no labeler
    # that writes curb_valid from the allowlisted class id.
    if not explicit:
        names = tuple(name for name in names if name != "curbs")
    return names


def _ctl_loss(pred: Any, goal: Any, valid: Any, kind: str = "huber") -> Any:
    """Sum over steer / throttle / brake of the masked-mean smooth-L1 (beta 0.1).

    ``kind="l1"`` (B'2) uses the masked-mean |pred - goal| on steer and throttle
    instead; brake keeps smooth-L1.

    ``pred``, ``goal`` and ``valid`` are ``(..., 3, K)``. A masked slot does
    not pull (its goal may be anything, NaN included); a channel with no
    valid slot adds 0.
    """
    import torch.nn.functional as functional

    goal = goal.to(device=pred.device, dtype=pred.dtype).reshape(pred.shape)
    on = valid.to(device=pred.device).reshape(pred.shape) > 0.5
    # A valid slot whose target is NaN / +-inf is treated as masked (as _plan_loss does),
    # so one corrupt ctl label cannot poison the loss or the gradients.
    on = on & torch.isfinite(goal)
    safe = torch.where(on, goal, pred.detach())
    if kind not in CTL_LOSSES:
        raise ValueError(f"ctl loss {kind!r} is not one of {CTL_LOSSES}")
    per = functional.smooth_l1_loss(pred, safe, reduction="none", beta=CTL_BETA)
    if kind == "l1":
        per = torch.cat([(pred - safe).abs()[..., :2, :], per[..., 2:, :]], dim=-2)
    per = torch.where(on, per, torch.zeros_like(per))
    chan = per.transpose(0, -2).reshape(3, -1).sum(dim=1) if per.dim() > 2 else per.sum(dim=-1)
    count = on.transpose(0, -2).reshape(3, -1).sum(dim=1) if on.dim() > 2 else on.sum(dim=-1)
    return (chan / count.clamp(min=1).to(per.dtype)).sum()


def _ctl_stack(pred: ScenePrediction) -> Any:
    """``(..., 3, K)`` from the three ctl outputs, or None for a net without the head."""
    parts = [getattr(pred, name, None) for name in CTL_OUTPUT_FIELDS]
    if any(part is None for part in parts):
        return None
    return torch.stack(parts, dim=-2)


def _plan_loss(functional: Any, pred: ScenePrediction, target: Mapping[str, Any], device: Any, dtype: Any) -> Any:
    """Masked Huber (smooth-L1, beta 1) on plan_traj (K, 4) and plan_action (a_lat, a_lon).

    Missing targets, or an all-zero mask, give a differentiable 0. Non-finite
    predictions or targets are masked out (no NaN in the total).
    """
    pt = pred.plan_traj.to(device=device, dtype=dtype)
    pa = pred.plan_action.to(device=device, dtype=dtype)
    zero = (pt.sum() + pa.sum()) * 0.0
    if "plan_traj" not in target or "plan_mask" not in target:
        return zero
    gt = torch.as_tensor(target["plan_traj"], device=device, dtype=dtype).reshape(-1, PLAN_FEAT)
    mask = torch.as_tensor(target["plan_mask"], device=device, dtype=dtype).reshape(-1)
    pt2 = pt.reshape(-1, PLAN_FEAT)
    steps = min(int(pt2.shape[0]), int(gt.shape[0]), int(mask.shape[0]))
    pt2, gt, mask = pt2[:steps], gt[:steps], mask[:steps]
    finite = torch.isfinite(pt2).all(dim=-1) & torch.isfinite(gt).all(dim=-1) & torch.isfinite(mask)
    m = torch.where(finite & (mask > 0.5), torch.ones_like(mask), torch.zeros_like(mask))
    gt_safe = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    pt_safe = torch.where(torch.isfinite(pt2), pt2, torch.zeros_like(pt2))
    per = functional.smooth_l1_loss(pt_safe, gt_safe, reduction="none").mean(dim=-1)
    traj_term = (per * m).sum() / m.sum().clamp(min=1.0)
    act_term = zero
    if "plan_action" in target:
        ga = torch.as_tensor(target["plan_action"], device=device, dtype=dtype).reshape(2)
        if "plan_action_valid" in target:
            va = torch.as_tensor(target["plan_action_valid"], device=device, dtype=dtype).reshape(2)
        else:
            va = torch.ones(2, device=device, dtype=dtype)
        pa2 = pa.reshape(-1)[:2]
        ok = torch.isfinite(pa2) & torch.isfinite(ga) & torch.isfinite(va) & (va > 0.5)
        ma = torch.where(ok, torch.ones_like(va), torch.zeros_like(va))
        per_a = functional.smooth_l1_loss(
            torch.where(torch.isfinite(pa2), pa2, torch.zeros_like(pa2)),
            torch.where(torch.isfinite(ga), ga, torch.zeros_like(ga)),
            reduction="none",
        )
        act_term = (per_a * ma).sum() / ma.sum().clamp(min=1.0)
    return traj_term + act_term


def _scene_loss_body(
    pred: ScenePrediction,
    target: Mapping[str, Any],
    heads: tuple[str, ...] | list[str] | None = None,
    *,
    lane_loss: str = "huber",
    conf_weight: float = 1.0,
    ctl_weight: float = 1.0,
    ctl_loss: str = "huber",
    aux_depth_weight: float = 0.0,
    aux_sem_weight: float = 0.0,
    road_edge_weight: float = 1.0,
    laplace_uncert: bool = False,
    lead_weight: float = 1.0,
    plan_weight: float = 1.0,
    lane_drivable_weight: float = 1.0,
) -> dict[str, Any]:
    if torch is None:
        raise ImportError("PyTorch is not installed")
    try:
        plan_weight_value = float(plan_weight)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"plan_weight must be a finite number >= 0, got {plan_weight!r}") from exc
    if not math.isfinite(plan_weight_value) or plan_weight_value < 0.0:
        raise ValueError(f"plan_weight must be a finite number >= 0, got {plan_weight!r}")
    plan_weight = plan_weight_value
    import torch.nn.functional as functional

    device = pred.lanes.device
    dtype = torch.float32
    zero = torch.zeros((), device=device, dtype=dtype)
    wanted = head_names(heads)
    lane_points = zero.clone()
    curb_points = zero.clone()
    obj_points = zero.clone()
    sign_points = zero.clone()
    classes = zero.clone()
    lamps = zero.clone()
    lane_valid = zero.clone()
    curb_valid = zero.clone()
    obj_valid = zero.clone()
    sign_valid = zero.clone()

    def bce(score: Any, goal: Any) -> Any:
        # Valid scores are probabilities. Cast out of autocast so the loss stays FP32.
        return functional.binary_cross_entropy(
            score.float().clamp(1e-6, 1.0 - 1e-6), goal.float()
        )

    if "lanes" in wanted:
        lane_v = target["lane_valid"].to(device=device, dtype=dtype).reshape(-1)
        lane_valid = lane_valid + bce(pred.lane_valid, lane_v)
        lane_on = lane_v > 0.5
        if bool(lane_on.any()):
            gt_lanes = target["lanes"].to(device=device, dtype=dtype)
            if laplace_uncert and getattr(pred, "lanes_scale", None) is not None:
                from python.train.laplace_loss import laplace_nll

                lane_points = lane_points + laplace_nll(
                    pred.lanes[lane_on].float(),
                    pred.lanes_scale[lane_on].float(),
                    gt_lanes[lane_on],
                    scale_is_positive=True,
                )
            else:
                lane_points = lane_points + functional.smooth_l1_loss(pred.lanes[lane_on].float(), gt_lanes[lane_on])

    if "curbs" in wanted:
        curb_v = target["curb_valid"].to(device=device, dtype=dtype).reshape(-1)
        curb_valid = curb_valid + bce(pred.curb_valid, curb_v)
        curb_on = curb_v > 0.5
        if bool(curb_on.any()):
            gt_curbs = target["curbs"].to(device=device, dtype=dtype)
            curb_points = curb_points + functional.smooth_l1_loss(pred.curbs[curb_on].float(), gt_curbs[curb_on])

    if "objects" in wanted:
        # Size is not supervised. Traffic rows also pass object_feat_keep,
        # which zeros partial and unseen_s. x, y, yaw, and speed still train.
        if "object_feat_keep" in target:
            feature_keep = target["object_feat_keep"].to(device=device, dtype=dtype)
        else:
            feature_keep = torch.as_tensor(
                object_feature_keep(int(pred.objects.shape[-1])),
                device=device,
                dtype=dtype,
            )
        obj_points, classes, obj_valid = _match_continuous(
            functional,
            pred.objects,
            pred.object_class,
            pred.object_valid,
            target["objects"].to(device=device, dtype=torch.float32),
            target["object_class"].to(device=device, dtype=torch.long),
            target["object_valid"].to(device=device, dtype=dtype).reshape(-1),
            obj_points,
            classes,
            obj_valid,
            bce,
            state_logits=None,
            gt_state=None,
            lamps=None,
            feature_keep=feature_keep,
            pred_scale=(pred.objects_scale if laplace_uncert else None),
        )
    if "signs" in wanted:
        sign_points, classes, sign_valid, lamps = _match_continuous(
            functional,
            pred.signs,
            pred.sign_class,
            pred.sign_valid,
            target["signs"].to(device=device, dtype=torch.float32),
            target["sign_class"].to(device=device, dtype=torch.long),
            target["sign_valid"].to(device=device, dtype=dtype).reshape(-1),
            sign_points,
            classes,
            sign_valid,
            bce,
            state_logits=pred.sign_state,
            gt_state=target["sign_state"].to(device=device, dtype=torch.long),
            lamps=lamps,
        )
    if "lane_gt" in wanted:
        parts = _lane_gt_parts(
            functional, pred, target, device, dtype, lane_loss=lane_loss, use_laplace=bool(laplace_uncert)
        )
    else:
        parts = None
    if parts is not None:
        conf_bce, lane_reg = parts
        lane_gt_term = float(conf_weight) * conf_bce + lane_reg
    else:
        conf_bce, lane_reg = zero.clone(), zero.clone()
        lane_gt_term = zero.clone()
    points = lane_points + curb_points + obj_points + sign_points
    valid = lane_valid + curb_valid + obj_valid + sign_valid
    ctl_stack = _ctl_stack(pred) if "ctl" in wanted else None
    if ctl_stack is not None and "ctl" in target and "ctl_valid" in target:
        ctl_term = _ctl_loss(ctl_stack, target["ctl"], target["ctl_valid"], ctl_loss)
    else:
        ctl_term = zero.clone()
    # A lane-only run (with or without ctl) must not backprop the other heads.
    # Those zeros are fresh tensors, not a slice of the polyline or the match loss.
    if wanted - {"ctl", "road_edge", "stop_line"} == frozenset({"lane_gt"}):
        points = zero.detach().clone()
        classes = zero.detach().clone()
        lamps = zero.detach().clone()
        valid = zero.detach().clone()
        total = lane_gt_term
    else:
        total = points + classes + lamps + valid + lane_gt_term
    if "ctl" in wanted:
        total = total + float(ctl_weight) * ctl_term
    # road_edge: separate from paint; masked smooth-L1; opt-in via heads.
    road_edge_term = zero.clone()
    if "road_edge" in wanted and getattr(pred, "road_edge", None) is not None and "road_edge" in target and "road_edge_valid" in target:
        pred_re = pred.road_edge.to(device=device, dtype=dtype).reshape(-1, pred.road_edge.shape[-1])
        goal_re = target["road_edge"].to(device=device, dtype=dtype).reshape(-1, pred_re.shape[-1])
        mask_re = target["road_edge_valid"].to(device=device, dtype=dtype).reshape(-1, pred_re.shape[-1])
        if bool((mask_re > 0.5).any()):
            diff = functional.smooth_l1_loss(pred_re, torch.nan_to_num(goal_re, nan=0.0), reduction="none")
            road_edge_term = (diff * mask_re).sum() / mask_re.sum().clamp(min=1.0)
        total = total + float(road_edge_weight) * road_edge_term
    # stop_line: training-only (y_m, valid). Mask 0 (missing sidecar or a mask
    # bar) adds nothing. Not an OUTPUT_FIELDS entry.
    stop_line_term = zero.clone()
    if (
        "stop_line" in wanted
        and getattr(pred, "stop_line", None) is not None
        and "stop_line" in target
        and "stop_line_valid" in target
    ):
        from python.train.intersection_labels import stop_line_loss

        stop_line_term = stop_line_loss(pred.stop_line, target["stop_line"], target["stop_line_valid"])
        total = total + stop_line_term
    # Opt-in lead-vehicle forecast head (default OFF; 0 when head or targets absent).
    lead_term = zero.clone()
    if (
        float(lead_weight) > 0.0
        and getattr(pred, "lead_prob", None) is not None
        and getattr(pred, "lead_mu", None) is not None
        and "lead_valid" in target
        and "lead_values" in target
    ):
        from python.train.laplace_loss import LEAD_FEAT, LEAD_K, lead_forecast_loss

        lead_p = pred.lead_prob.reshape(-1, LEAD_K)
        lead_m = pred.lead_mu.reshape(-1, LEAD_K, LEAD_FEAT)
        lead_s = getattr(pred, "lead_scale", None)
        if lead_s is not None:
            lead_s = lead_s.reshape(-1, LEAD_K, LEAD_FEAT)
        lead_v_t = target["lead_valid"].reshape(-1, LEAD_K)
        lead_val_t = target["lead_values"].reshape(-1, LEAD_K, LEAD_FEAT)
        lead_msk_t = target.get("lead_mask")
        if lead_msk_t is not None:
            if lead_msk_t.ndim >= 2 and lead_msk_t.shape[-1] == LEAD_FEAT:
                lead_msk_t = lead_msk_t.reshape(-1, LEAD_K, LEAD_FEAT)
            else:
                lead_msk_t = lead_msk_t.reshape(-1, LEAD_K)
        lead_parts = lead_forecast_loss(
            lead_p,
            lead_m,
            lead_s,
            lead_v_t,
            lead_val_t,
            target_mask=lead_msk_t,
            use_laplace=True,
        )
        lead_term = lead_parts["total"]
        total = total + float(lead_weight) * lead_term
    # Opt-in --plan-head: masked Huber on the 10 s plan trajectory + lookahead (a_lat, a_lon).
    # Default OFF (no plan outputs -> no key, total unchanged); 0 when plan targets are absent.
    plan_on = getattr(pred, "plan_traj", None) is not None and getattr(pred, "plan_action", None) is not None
    plan_term = zero.clone()
    if plan_on and float(plan_weight) > 0.0:
        plan_term = _plan_loss(functional, pred, target, device, dtype)
        total = total + float(plan_weight) * plan_term
    # Dense aux (depth/sem): weight 0 keeps default totals identical.
    aux_depth_term = zero.clone()
    aux_sem_term = zero.clone()
    if float(aux_depth_weight) > 0.0 and getattr(pred, "aux_depth", None) is not None and "aux_depth" in target and "aux_depth_valid" in target:
        from python.train.sensor_aux import AuxTargetError

        if getattr(pred, "aux_depth_far", None) is not None:
            # depth_hires: log-metre smooth-L1 on valid cells + far/sky BCE (python/train/depth_hires.py).
            from python.train.depth_hires import depth_hires_loss

            if "aux_depth_far" not in target or "aux_depth_far_valid" not in target:
                raise AuxTargetError("depth_hires prediction needs aux_depth_far / aux_depth_far_valid targets")
            try:
                depth_part, far_part = depth_hires_loss(
                    pred.aux_depth.to(device=device, dtype=dtype), pred.aux_depth_far.to(device=device, dtype=dtype), target
                )
            except ValueError as exc:
                raise AuxTargetError(str(exc)) from exc
            aux_depth_term = depth_part + far_part
        else:
            pd = pred.aux_depth.to(device=device, dtype=dtype)
            gd = target["aux_depth"].to(device=device, dtype=dtype)
            md = target["aux_depth_valid"].to(device=device, dtype=dtype)
            # Depth head is N1HW. _prediction_at drops N, leaving 1HW.
            # Labeler targets are HW (or NHW when stacked). Align all three to NHW.
            if pd.dim() >= 3 and pd.shape[-3] == 1:
                pd = pd.squeeze(-3)
            if gd.dim() >= 3 and gd.shape[-3] == 1:
                gd = gd.squeeze(-3)
            if md.dim() >= 3 and md.shape[-3] == 1:
                md = md.squeeze(-3)
            if pd.dim() == 2:
                pd = pd.unsqueeze(0)
            if gd.dim() == 2:
                gd = gd.unsqueeze(0)
            if md.dim() == 2:
                md = md.unsqueeze(0)
            if tuple(pd.shape) != tuple(gd.shape) or tuple(pd.shape) != tuple(md.shape):
                raise AuxTargetError(
                    f"aux_depth shape mismatch pred={tuple(pd.shape)} goal={tuple(gd.shape)} mask={tuple(md.shape)}"
                )
            if bool((md > 0.5).any()):
                aux_depth_term = (functional.smooth_l1_loss(pd, gd, reduction="none") * md).sum() / md.sum().clamp(min=1.0)
        total = total + float(aux_depth_weight) * aux_depth_term
    if float(aux_sem_weight) > 0.0 and getattr(pred, "aux_sem_logits", None) is not None and "aux_sem" in target and "aux_sem_valid" in target:
        from python.train.sensor_aux import AuxTargetError

        logits = pred.aux_sem_logits.to(device=device)
        goal = target["aux_sem"].to(device=device, dtype=torch.long)
        mv = target["aux_sem_valid"].to(device=device, dtype=dtype)
        # Trainer _prediction_at drops the batch axis; restore NCHW / NHW for CE.
        if logits.dim() == 3:
            logits = logits.unsqueeze(0)
        if goal.dim() == 2:
            goal = goal.unsqueeze(0)
        if mv.dim() == 2:
            mv = mv.unsqueeze(0)
        if tuple(logits.shape[-2:]) != tuple(goal.shape[-2:]) or tuple(logits.shape[-2:]) != tuple(mv.shape[-2:]):
            raise AuxTargetError(
                f"aux_sem shape mismatch logits={tuple(logits.shape)} goal={tuple(goal.shape)} mask={tuple(mv.shape)}"
            )
        on = mv.reshape(-1) > 0.5
        if bool(on.any()):
            ce = functional.cross_entropy(
                logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1])[on],
                goal.reshape(-1)[on],
                reduction="mean",
            )
            aux_sem_term = ce
        total = total + float(aux_sem_weight) * aux_sem_term
    lane_drivable_term = zero.clone()
    if (
        float(lane_drivable_weight) > 0.0
        and getattr(pred, "lane_drivable_logits", None) is not None
        and "lane_drivable" in target
        and "lane_drivable_valid" in target
    ):
        from python.train.lane_drivable import lane_drivable_loss

        ld_parts = lane_drivable_loss(
            pred.lane_drivable_logits.to(device=device, dtype=dtype), target
        )
        lane_drivable_term = ld_parts["total"]
        total = total + float(lane_drivable_weight) * lane_drivable_term
    out = {
        "points": points,
        "class": classes,
        "lamps": lamps,
        "valid": valid,
        "lane_gt": lane_gt_term,
        # Always present; 0 unless the ctl head is on. Not in LOSS_TERMS.
        "ctl": ctl_term,
        "road_edge": road_edge_term,
        "stop_line": stop_line_term,
        "aux_depth": aux_depth_term,
        "aux_sem": aux_sem_term,
        "lane_drivable": lane_drivable_term,
        "total": total,
        # Unweighted parts of lane_gt, for the val line. Not in LOSS_TERMS.
        "lane_reg": lane_reg,
        "conf_bce": conf_bce,
    }
    if getattr(pred, "lead_prob", None) is not None:
        out["lead_forecast"] = lead_term
    if plan_on:
        out["plan"] = plan_term
    if set(LOSS_TERMS) - set(out):
        raise RuntimeError("scene loss is missing a term")
    return out


def _match_continuous(
    functional: Any,
    pred_cont: Any,
    pred_class: Any,
    pred_valid: Any,
    gt_cont: Any,
    gt_class: Any,
    gt_valid: Any,
    points: Any,
    classes: Any,
    valid: Any,
    bce: Any,
    *,
    state_logits: Any,
    gt_state: Any,
    lamps: Any,
    feature_keep: Any = None,
    pred_scale: Any = None,
) -> tuple[Any, Any, Any] | tuple[Any, Any, Any, Any]:
    if torch is None:
        raise ImportError("PyTorch is not installed")
    device = pred_cont.device
    dtype = pred_cont.dtype
    gt_on = torch.where(gt_valid > 0.5)[0]
    pred_xy = pred_cont[:, :2].detach().cpu().numpy()
    pairs: list[tuple[int, int]] = []
    if int(gt_on.numel()) > 0:
        gt_xy = gt_cont[gt_on][:, :2].detach().cpu().numpy()
        cost = np.abs(pred_xy[:, None, :] - gt_xy[None, :, :]).sum(axis=-1)
        pairs = assign_min_cost(cost)
    target_valid = torch.zeros(pred_cont.shape[0], device=device, dtype=dtype)
    if pairs:
        pred_i = torch.tensor([p for p, _g in pairs], device=device, dtype=torch.long)
        local_g = torch.tensor([g for _p, g in pairs], device=device, dtype=torch.long)
        gt_i = gt_on[local_g]
        target_valid[pred_i] = 1
        pred_f = pred_cont[pred_i].float()
        gt_f = gt_cont[gt_i].float()
        if pred_scale is not None:
            from python.train.laplace_loss import laplace_nll

            scale_f = pred_scale[pred_i].float()
            if feature_keep is None:
                points = points + laplace_nll(pred_f, scale_f, gt_f, scale_is_positive=True)
            else:
                keep = feature_keep.to(device=pred_f.device, dtype=pred_f.dtype)
                keep_m = keep.reshape(1, -1).expand_as(pred_f) if keep.ndim == 1 else keep[gt_i]
                points = points + laplace_nll(pred_f, scale_f, gt_f, mask=keep_m, scale_is_positive=True)
        elif feature_keep is None:
            points = points + functional.smooth_l1_loss(pred_f, gt_f)
        else:
            per = functional.smooth_l1_loss(pred_f, gt_f, reduction="none")
            keep = feature_keep.to(device=per.device, dtype=per.dtype)
            if keep.ndim == 1:
                keep = keep.reshape(1, -1)
                per = per * keep
                denom = keep.sum() * per.shape[0]
            else:
                # (slot, feature) mask, indexed by the matched ground-truth slot.
                keep = keep[gt_i]
                per = per * keep
                denom = keep.sum()
            points = points + per.sum() / denom.clamp(min=1.0)
        classes = classes + functional.cross_entropy(pred_class[pred_i].float(), gt_class[gt_i])
        if state_logits is not None and gt_state is not None and lamps is not None:
            # LAMP_STATES[0] is unknown. Lamp CE is only red / yellow / green.
            # The sign stays valid so position loss still runs.
            known = gt_state[gt_i] > 0
            if bool(known.any()):
                lamps = lamps + functional.cross_entropy(
                    state_logits[pred_i][known].float(), gt_state[gt_i][known]
                )
    valid = valid + bce(pred_valid, target_valid)
    if lamps is None:
        return points, classes, valid
    return points, classes, valid, lamps


def scene_loss(
    pred: ScenePrediction,
    target: Mapping[str, Any],
    heads: tuple[str, ...] | list[str] | None = None,
    *,
    lane_loss: str = "huber",
    conf_weight: float = 1.0,
    ctl_weight: float = 1.0,
    ctl_loss: str = "huber",
    aux_depth_weight: float = 0.0,
    aux_sem_weight: float = 0.0,
    road_edge_weight: float = 1.0,
    laplace_uncert: bool = False,
    lead_weight: float = 1.0,
    plan_weight: float = 1.0,
    lane_drivable_weight: float = 1.0,
) -> dict[str, Any]:
    """Smooth-L1 on points, cross-entropy on class and lamps, match on objects and signs.

    ``heads`` limits which of those terms are non-zero. ``lane_loss`` is
    ``huber`` (smooth-L1, the default), ``l1``, or ``mse``. The forward pass
    and the export still carry every head. Wheel and pedals are terms only
    for the opt-in ``ctl`` head: ``total = ... + ctl_weight * ctl``; ``ctl_loss`` is
    ``huber`` (the default) or ``l1`` (steer and throttle only, see ``_ctl_loss``).
    Opt-in ``road_edge`` is a separate masked regression (not paint). Dense
    ``aux_depth`` / ``aux_sem`` pull only when their weights are > 0.
    """
    return _scene_loss_body(
        pred,
        target,
        heads,
        lane_loss=lane_loss,
        conf_weight=conf_weight,
        ctl_weight=ctl_weight,
        ctl_loss=ctl_loss,
        aux_depth_weight=aux_depth_weight,
        aux_sem_weight=aux_sem_weight,
        road_edge_weight=road_edge_weight,
        laplace_uncert=laplace_uncert,
        lead_weight=lead_weight,
        plan_weight=plan_weight,
        lane_drivable_weight=lane_drivable_weight,
    )


if torch is not None:

    class SharedStem(nn.Module):
        """Shared stride-2 stem: Conv, GroupNorm, ReLU, then 64 floats.

        GroupNorm, not BatchNorm. A batch of one strip is a legal step.
        Height is averaged. Width is kept as ``HORIZ_BINS`` so a lane offset
        still changes the vector.
        """

        def __init__(self, channels: tuple[int, ...] | None = None, *, with_fc: bool = True) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            spec = stem_spec() if channels is None else stem_spec(channels)
            for kind, left, right in spec:
                if kind == "conv":
                    layers.append(nn.Conv2d(left, right, kernel_size=3, stride=2, padding=1, bias=True))
                elif kind == "groupnorm":
                    layers.append(nn.GroupNorm(left, right))
                elif kind == "relu":
                    layers.append(nn.ReLU(inplace=False))
                else:
                    raise RuntimeError(f"stem has no {kind} layer")
            self.conv = nn.Sequential(*layers)
            self.out_channels = STEM_CHANNELS[-1] if channels is None else int(tuple(channels)[-1])
            self.fc = nn.Linear(self.out_channels * HORIZ_BINS, SECTOR_FEAT) if with_fc else None

        def features(self, x: Any) -> Any:
            """Spatial stem map (C x H x W) before the sector token pool."""
            return self.conv(x)

        def embed(self, feat: Any) -> Any:
            import torch.nn.functional as functional

            horiz = feat.mean(dim=2)
            if self.fc is None:
                raise RuntimeError("SharedStem was built with with_fc=False (sector_tokens handles projection)")
            pooled = functional.adaptive_avg_pool1d(horiz, HORIZ_BINS)
            return self.fc(pooled.flatten(1))

        def forward(self, x: Any) -> Any:
            return self.embed(self.features(x))

    class SceneNet(nn.Module):
        """Strip in, planner tensors out. Hidden size 512. Optional ctl head (offline only)."""

        def __init__(
            self,
            cams: tuple[str, ...] | None = None,
            scale: float = 1.0,
            cam_age: bool = False,
            ctl: bool = False,
            cond_dim: int = 0,
            aux_sensors: bool = False,
            road_edge: bool = False,
            stop_line: bool = False,
            route_cond: bool = False,
            *,
            depth_hires: bool = False,
            lane_drivable: bool = False,
            sector_tokens: Any = None,
            plan_head: bool = False,
            plan_steps: int = PLAN_STEPS,
            stem_channels: tuple[int, ...] | None = None,
            gru_hidden: int | None = None,
            preset: str = "small",
            laplace_uncert: bool = False,
            lead_forecast: bool = False,
        ) -> None:
            super().__init__()
            from python.data.cam_hold import CAM_AGE_N
            from python.train.cam_strip import parse_cams, scaled_layout

            self.cams = parse_cams(",".join(cams) if cams else "")
            try:
                scale_value = float(scale)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"scale must be a finite number in (0, 1], got {scale!r}") from exc
            if not math.isfinite(scale_value) or not 0.0 < scale_value <= 1.0:
                raise ValueError(f"scale must be a finite number in (0, 1], got {scale!r}")
            self.scale = 1.0 if scale_value >= 0.999 else scale_value
            self.sectors, self.canvas_h, self.canvas_w = scaled_layout(self.cams, self.scale)
            from python.train.sector_tokens import SectorTokenProjector, parse_sector_tokens

            self.sector_tokens_cfg = parse_sector_tokens(sector_tokens, self.cams)
            self.sector_tokens = self.sector_tokens_cfg is not None
            if self.sector_tokens:
                sector_dim = int(self.sector_tokens_cfg.total_dim)
            else:
                sector_dim = len(self.sectors) * SECTOR_FEAT
                if self.cams == tuple(STRIP_ORDER) and sector_dim != TOKEN_DIM:
                    raise RuntimeError("8 sector features must concatenate to the 512-d token")
            # --cam-age: the 8 per-camera hold ages (cam_hold.CAM_AGE_ORDER) are
            # appended to the token. The stem is unchanged.
            self.cam_age = bool(cam_age)
            # --grad-ckpt: recompute the per-tick encoder (``_token``) in backward
            # instead of keeping its activations. Training only; eval, export and
            # the weights are unchanged. Off by default.
            self.grad_ckpt = False
            self.token_dim = sector_dim + (CAM_AGE_N if self.cam_age else 0)
            if self.cam_age:
                self.pause_arch = checkpoint_arch(self.cams) + f":cam_age={CAM_AGE_N}"
            # ctl: Linear(512 + cond_dim, 3 * K) on the fused feature, viewed (B, 3, K).
            # cond_dim > 0 (B'1, --ctl-cond): the t-dt row's controls, see ctl_targets.build_cond.
            self.ctl = bool(ctl)
            self.cond_dim = int(cond_dim) if self.ctl else 0
            if self.ctl:
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams)) + f":ctl=3x{CTL_K}"
                self.pause_arch = arch + (f":cond={self.cond_dim}" if self.cond_dim else "")
            self.preset = str(preset or "small")
            if gru_hidden is None:
                self.gru_hidden = GRU_HIDDEN
            else:
                if isinstance(gru_hidden, bool) or not isinstance(gru_hidden, int):
                    raise ValueError(f"gru_hidden must be a positive integer, got {gru_hidden!r}")
                if gru_hidden <= 0:
                    raise ValueError(f"gru_hidden must be positive, got {gru_hidden}")
                self.gru_hidden = gru_hidden
            resolved_stem = None if stem_channels is None else _validate_stem_channels(stem_channels)
            self.stem = (
                SharedStem(with_fc=not self.sector_tokens)
                if resolved_stem is None
                else SharedStem(resolved_stem, with_fc=not self.sector_tokens)
            )
            if self.sector_tokens:
                self.sector_token_proj = SectorTokenProjector(self.stem.out_channels, self.sector_tokens_cfg)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + self.sector_tokens_cfg.arch_token()
            # The dropped tensor is the GRU input. ``state.h`` is not dropped.
            self.gru_in_drop = nn.Dropout(p=GRU_IN_DROPOUT)
            self.gru = nn.GRU(self.token_dim + 1, self.gru_hidden, num_layers=1, batch_first=True)
            # Eight cameras make a 512-d token, the same width as the GRU.
            # A subset is narrower. The skip has to land in hidden space or
            # ``gru_out + residual`` raises before the first step.
            self.skip = None if self.token_dim == self.gru_hidden else nn.Linear(self.token_dim, self.gru_hidden)
            hidden = self.gru_hidden
            for name, out in scene_head_sizes():
                setattr(self, name, nn.Linear(hidden, out))
            if self.ctl:
                self.ctl_head = nn.Linear(hidden + self.cond_dim, 3 * CTL_K)
            # Training-only dense aux on the main-sector stem map (not exported).
            from python.train.sensor_aux import AUX_H, AUX_W, ROAD_EDGE_DIM, SEM_CLASS_MAX

            self.aux_sensors = bool(aux_sensors)
            self.road_edge = bool(road_edge)
            self.aux_h = int(AUX_H)
            self.aux_w = int(AUX_W)
            self.sem_class_max = int(SEM_CLASS_MAX)
            # Trainer 2.0 Reality View: a 48x64 depth + far FPN decoder replaces the
            # 1x1 12x16 depth head. Needs aux_sensors (--aux-depth). Off by default.
            self.depth_hires = bool(depth_hires)
            if self.depth_hires and not self.aux_sensors:
                raise ValueError("depth_hires needs aux_sensors (--aux-depth)")
            if self.aux_sensors:
                cin = int(getattr(self.stem, "out_channels", STEM_CHANNELS[-1]))
                if self.depth_hires:
                    from python.train.depth_hires import ARCH_TOKEN, build_depth_hires_head

                    stage_channels = tuple(int(m.out_channels) for m in self.stem.conv if isinstance(m, nn.Conv2d))
                    self.depth_hires_head = build_depth_hires_head(stage_channels)
                else:
                    self.aux_depth_head = nn.Conv2d(cin, 1, kernel_size=1, bias=True)
                self.aux_sem_head = nn.Conv2d(cin, self.sem_class_max, kernel_size=1, bias=True)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":aux={self.aux_h}x{self.aux_w}"
                if self.depth_hires:
                    self.pause_arch += ARCH_TOKEN
            # Opt-in B36 LaneDrivableHead on SharedStem pyramid (default OFF).
            self.lane_drivable = bool(lane_drivable)
            if self.lane_drivable:
                from python.train.lane_drivable import ARCH_TOKEN as LD_ARCH_TOKEN, build_lane_drivable_head

                ld_stage_channels = tuple(int(m.out_channels) for m in self.stem.conv if isinstance(m, nn.Conv2d))
                self.lane_drivable_head = build_lane_drivable_head(ld_stage_channels)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + LD_ARCH_TOKEN
            if self.road_edge:
                self.road_edge_head = nn.Linear(hidden, int(ROAD_EDGE_DIM))
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":road_edge={int(ROAD_EDGE_DIM)}"
            # Training-only (y_m, valid). Off unless --heads names stop_line.
            # Not exported: _OnnxScene returns OUTPUT_FIELDS only.
            self.stop_line = bool(stop_line)
            if self.stop_line:
                self.stop_line_head = nn.Linear(hidden, 2)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + ":stop_line=2"
            # --route-cond: additive nav-command embedding. Off by default so
            # old checkpoints load unchanged. This is not --ctl-cond.
            self.route_cond = bool(route_cond)
            if self.route_cond:
                from python.train.route_cond import ROUTE_COND_DIM

                self.route_proj = nn.Linear(int(ROUTE_COND_DIM), hidden)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":route_cond={int(ROUTE_COND_DIM)}"
            # Opt-in 10 s trajectory plan + lat/long action head on the shared 512-d GRU state.
            # Default OFF: zero extra params/buffers/keys when plan_head=False.
            self.plan_head = bool(plan_head)
            self.plan_steps = int(plan_steps)
            if self.plan_head:
                if self.plan_steps < 1:
                    raise ValueError(f"plan_steps must be >= 1, got {self.plan_steps}")
                self.plan_traj_head = nn.Sequential(
                    nn.Linear(hidden, 256),
                    nn.ReLU(),
                    nn.Linear(256, self.plan_steps * PLAN_FEAT),
                )
                self.plan_action_head = nn.Sequential(
                    nn.Linear(hidden + 2, 128),
                    nn.ReLU(),
                    nn.Linear(128, 2),
                )
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":plan={self.plan_steps}x{PLAN_FEAT}"
            expected_stem = STEM_CHANNELS
            expected_gru = GRU_HIDDEN
            if self.preset not in ("", "small"):
                from python.train.model_size import PRESETS

                preset_cfg = PRESETS.get(self.preset)
                if preset_cfg is not None:
                    expected_stem = preset_cfg.stem or STEM_CHANNELS
                    expected_gru = preset_cfg.gru or GRU_HIDDEN
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":preset={self.preset}"
            actual_stem = STEM_CHANNELS if resolved_stem is None else resolved_stem
            if actual_stem != expected_stem or self.gru_hidden != expected_gru:
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                stem_tag = "x".join(str(c) for c in actual_stem)
                self.pause_arch = arch + f":stem={stem_tag}:gru={self.gru_hidden}"
            # Opt-in Laplace uncertainty scale heads (default OFF).
            self.laplace_uncert = bool(laplace_uncert)
            if self.laplace_uncert:
                self.lane_scale_head = nn.Linear(hidden, N_LANES * LANE_POINTS * 2)
                self.lane_gt_scale_head = nn.Linear(hidden, LANE_GT_DIM - 1)
                self.object_scale_head = nn.Linear(hidden, N_OBJECTS * OBJECT_FEAT)
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + ":laplace_uncert=1"
            # Opt-in lead-in-path forecast head on shared 8-cam GRU state (default OFF).
            self.lead_forecast = bool(lead_forecast)
            if self.lead_forecast:
                from python.train.laplace_loss import LEAD_FEAT, LEAD_HEAD_DIM, LEAD_K

                self.lead_forecast_head = nn.Linear(hidden, int(LEAD_HEAD_DIM))
                arch = getattr(self, "pause_arch", checkpoint_arch(self.cams))
                self.pause_arch = arch + f":lead_forecast={int(LEAD_K)}x{int(LEAD_FEAT)}"

        def initial_state(self, device: Any = None, dtype: Any = None, batch: int = 1) -> SceneState:
            device = device or torch.device("cpu")
            dtype = dtype or torch.float32
            width = max(1, int(batch))
            empty_age = float(RESIDUAL_S) + 1.0
            return SceneState(
                h=torch.zeros(1, width, self.gru_hidden, device=device, dtype=dtype),
                tokens=torch.zeros(width, RESIDUAL_TOKENS, self.token_dim, device=device, dtype=dtype),
                mask=torch.full((width, RESIDUAL_TOKENS), empty_age, device=device, dtype=dtype),
            )

        def forward(
            self,
            strip: Any,
            dt: Any,
            state: SceneState,
            ages: Any = None,
            cond: Any = None,
            route: Any = None,
            steer_lookahead_s: Any = None,
            accel_lookahead_s: Any = None,
        ) -> tuple[ScenePrediction, SceneState]:
            """One strip, seconds since the previous strip, and the GRU state.

            Planner tensors have no batch dimension. A training batch uses
            ``forward_batch`` and keeps the leading dimension. A ``cam_age``
            net needs ``ages`` (8 floats, ``cam_hold.CAM_AGE_ORDER``). A
            ``cond_dim`` net needs ``cond`` (``ctl_targets.COND_FIELDS``).
            """
            image = _strip_nchw(strip, width=self.canvas_w, height=self.canvas_h)
            pred, new_state = self._forward_batched(
                image, dt, state, ages, cond, route, steer_lookahead_s, accel_lookahead_s
            )
            return _prediction_at(pred, 0), new_state

        def forward_batch(
            self,
            strip: Any,
            dt: Any,
            state: SceneState,
            ages: Any = None,
            cond: Any = None,
            route: Any = None,
            steer_lookahead_s: Any = None,
            accel_lookahead_s: Any = None,
        ) -> tuple[ScenePrediction, SceneState]:
            """Several strips in one step. Outputs keep the batch dimension."""
            image = _strip_nchw(strip, allow_batch=True, width=self.canvas_w, height=self.canvas_h)
            return self._forward_batched(
                image, dt, state, ages, cond, route, steer_lookahead_s, accel_lookahead_s
            )

        def forward_window(
            self,
            strips: Any,
            dts: Any,
            state: SceneState,
            ages: Any = None,
            cond: Any = None,
            route: Any = None,
            steer_lookahead_s: Any = None,
            accel_lookahead_s: Any = None,
        ) -> tuple[ScenePrediction, SceneState, SceneState]:
            """One stem launch and one GRU over T ticks.

            ``strips`` is (B, T, H, W, 3) or (B, T, 3, H, W). Predictions are
            flattened to batch ``B*T`` in row-major order (tick t of window b
            is index ``b * T + t``). Returns ``(pred, end_state, end_state)``
            so callers that used to keep a mid-window stride mark can take the
            final state when every train window starts from a reset.

            Dropout uses a fresh train-mode mask per tick (``GRU_IN_DROPOUT``),
            matching T separate ``forward_batch`` calls. A single (B, T, D)
            dropout would be a different regularizer. Eval and
            ``gru_in_drop.p = 0`` match the loop as well.
            """
            if not torch.is_tensor(strips):
                strips = torch.from_numpy(np.ascontiguousarray(strips))
            if strips.dim() != 5:
                raise ValueError(f"window strips must be B,T,H,W,C or B,T,C,H,W, got {tuple(strips.shape)}")
            if int(strips.shape[-1]) == 3:
                batch, ticks = int(strips.shape[0]), int(strips.shape[1])
                flat = strips.reshape(batch * ticks, *strips.shape[2:])
            elif int(strips.shape[2]) == 3:
                batch, ticks = int(strips.shape[0]), int(strips.shape[1])
                flat = strips.reshape(batch * ticks, *strips.shape[2:])
            else:
                raise ValueError(f"window strips must have 3 channels, got {tuple(strips.shape)}")
            image = _strip_nchw(flat, allow_batch=True, width=self.canvas_w, height=self.canvas_h)
            if ticks < 1:
                raise ValueError("forward_window needs T >= 1")
            cond = _window_cond(self, cond, image, batch, ticks)
            ages_col = _window_ages(self, ages, image, batch, ticks)
            route = _window_route(self, route, image, batch, ticks)
            lookahead = _window_lookahead(self, steer_lookahead_s, accel_lookahead_s, image, batch, ticks)
            state = _state_on(state, image[:batch] if batch > 0 else image)
            token, main_feat = self._encode(image)
            token = token.reshape(batch, ticks, 1, token.shape[-1]).squeeze(2)
            if self.cam_age:
                token = torch.cat([token, ages_col], dim=-1)
            elif ages is not None:
                raise ValueError("this scene net has no cam-age input; ages were given")
            if not torch.is_tensor(dts):
                try:
                    dts = torch.as_tensor(np.asarray(dts, dtype=np.float32))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"dt must be a finite number >= 0, got {dts!r}") from exc
            dts = dts.to(device=image.device, dtype=image.dtype).reshape(batch, ticks)
            if not bool((torch.isfinite(dts) & (dts >= 0.0)).all()):
                raise ValueError("dt must be a finite number >= 0")
            dropped = torch.stack(
                [self.gru_in_drop(token[:, tick]) for tick in range(ticks)],
                dim=1,
            )
            gru_in = torch.cat([dropped, dts.unsqueeze(-1)], dim=-1)
            gru_out, h_new = self.gru(gru_in, state.h)
            tokens_ring = state.tokens
            mask_ring = state.mask
            feats = []
            zeros = torch.zeros(batch, 1, device=image.device, dtype=image.dtype)
            for tick in range(ticks):
                dt_col = dts[:, tick].reshape(batch, 1)
                aged = mask_ring + dt_col
                mask_ring = torch.cat([aged[:, 1:], zeros], dim=1)
                tokens_ring = torch.cat([tokens_ring[:, 1:], token[:, tick : tick + 1]], dim=1)
                in_span = (mask_ring <= float(RESIDUAL_S)).to(dtype=image.dtype)
                denom = in_span.sum(dim=1, keepdim=True).clamp(min=1.0)
                residual = (tokens_ring * in_span.unsqueeze(-1)).sum(dim=1) / denom
                if self.skip is not None:
                    residual = self.skip(residual)
                feats.append(gru_out[:, tick, :] + residual)
            feat = torch.stack(feats, dim=1).reshape(batch * ticks, -1)
            feat = _apply_route(self, feat, route)
            pred = _heads_batch(self, feat, cond, lookahead)
            if bool(getattr(self, "aux_sensors", False)) and main_feat is not None:
                _aux_dense(self, main_feat, pred)
            if bool(getattr(self, "lane_drivable", False)) and main_feat is not None:
                pred.lane_drivable_logits = self.lane_drivable_head(main_feat)
            end_state = SceneState(h=h_new, tokens=tokens_ring, mask=mask_ring)
            return pred, end_state, end_state

        def _forward_batched(
            self,
            image: Any,
            dt: Any,
            state: SceneState,
            ages: Any = None,
            cond: Any = None,
            route: Any = None,
            steer_lookahead_s: Any = None,
            accel_lookahead_s: Any = None,
        ) -> tuple[ScenePrediction, SceneState]:
            cond = _cond_rows(self, cond, image)
            route = _route_rows(self, route, image)
            lookahead = _lookahead_rows(self, steer_lookahead_s, accel_lookahead_s, image)
            state = _state_on(state, image)
            token, main_feat = self._encode(image)
            if self.cam_age:
                token = torch.cat([token, _ages_column(ages, image)], dim=-1)
            elif ages is not None:
                raise ValueError("this scene net has no cam-age input; ages were given")
            dt_col = _dt_column(dt, image)
            # The step time is the value that arrived. It is not rewritten to a fixed period.
            # Dropout is on the token. dt and the recurrent state are not dropped.
            dropped = self.gru_in_drop(token)
            gru_out, h_new = self.gru(torch.cat([dropped, dt_col], dim=-1), state.h)
            # Same ring update as residual_ages: age by this dt, drop the oldest, append age 0.
            width = int(image.shape[0])
            aged = state.mask + dt_col.reshape(width, 1)
            zeros = torch.zeros(width, 1, device=image.device, dtype=image.dtype)
            new_mask = torch.cat([aged[:, 1:], zeros], dim=1)
            new_tokens = torch.cat([state.tokens[:, 1:], token], dim=1)
            in_span = (new_mask <= float(RESIDUAL_S)).to(dtype=image.dtype)
            denom = in_span.sum(dim=1, keepdim=True).clamp(min=1.0)
            residual = (new_tokens * in_span.unsqueeze(-1)).sum(dim=1) / denom
            if self.skip is not None:
                residual = self.skip(residual)
            feat = gru_out[:, 0, :] + residual
            feat = _apply_route(self, feat, route)
            pred = _heads_batch(self, feat, cond, lookahead)
            if bool(getattr(self, "aux_sensors", False)) and main_feat is not None:
                _aux_dense(self, main_feat, pred)
            if bool(getattr(self, "lane_drivable", False)) and main_feat is not None:
                pred.lane_drivable_logits = self.lane_drivable_head(main_feat)
            return pred, SceneState(h=h_new, tokens=new_tokens, mask=new_mask)

        def _encode(self, image: Any) -> Any:
            """``_token``, under ``torch.utils.checkpoint`` when ``grad_ckpt`` is on and gradients flow.

            The stem is Conv/GroupNorm/ReLU/Linear (no BatchNorm, no dropout), so
            the recompute in backward gives the same activations and touches no
            buffer.
            """
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                return checkpoint(self._token, image, use_reentrant=False)
            return self._token(image)

        def _token(self, image: Any) -> tuple[Any, Any]:
            parts = []
            main_feat = None
            for sec in self.sectors:
                crop = image[:, :, :, sec.x0 : sec.x1]
                if sec.wide:
                    narrow = 256 if self.scale >= 0.999 else max(1, int(round(256 * self.scale)))
                    crop = _letterbox_wide(crop, self.canvas_h, narrow)
                if (bool(getattr(self, "aux_sensors", False)) or bool(getattr(self, "lane_drivable", False))) and str(sec.cam_id) == "main":
                    if bool(getattr(self, "depth_hires", False)) or bool(getattr(self, "lane_drivable", False)):
                        from python.train.depth_hires import stem_pyramid

                        # Same ops as stem.features; every stage kept for shared FPN decoders.
                        main_feat = stem_pyramid(self.stem, crop)
                        feat_map = main_feat[-1]
                    else:
                        feat_map = self.stem.features(crop)
                        main_feat = feat_map
                    if self.sector_tokens:
                        parts.append(self.sector_token_proj.project_sector(str(sec.cam_id), feat_map).flatten(1))
                    else:
                        parts.append(self.stem.embed(feat_map))
                elif self.sector_tokens:
                    feat_map = self.stem.features(crop)
                    parts.append(self.sector_token_proj.project_sector(str(sec.cam_id), feat_map).flatten(1))
                else:
                    parts.append(self.stem(crop))
            return torch.cat(parts, dim=-1).unsqueeze(1), main_feat

    def _aux_dense(net: SceneNet, main_feat: Any, pred: ScenePrediction) -> None:
        """Training-only dense heads on the main-sector stem: depth (12x16, or 48x64 + far) and 12x16 sem."""
        import torch.nn.functional as functional

        if bool(getattr(net, "depth_hires", False)):
            depth, far = net.depth_hires_head(main_feat)
            pred.aux_depth = depth
            pred.aux_depth_far = far
            top = main_feat[-1]
        else:
            top = main_feat[-1] if isinstance(main_feat, (list, tuple)) else main_feat
            pred.aux_depth = functional.adaptive_avg_pool2d(net.aux_depth_head(top), (net.aux_h, net.aux_w))
        pred.aux_sem_logits = functional.adaptive_avg_pool2d(net.aux_sem_head(top), (net.aux_h, net.aux_w))

    def _lane_gt_output(net: SceneNet, feat: Any) -> Any:
        raw = net.lane_gt_head(feat)
        conf = torch.sigmoid(raw[:, -1:])
        return torch.cat([raw[:, :-1], conf], dim=-1)

    def _road_edge_output(net: SceneNet, feat: Any) -> Any:
        if not bool(getattr(net, "road_edge", False)):
            return None
        return net.road_edge_head(feat)

    def _stop_line_output(net: SceneNet, feat: Any) -> Any:
        """``(B, 2)`` metres and a valid probability. None when the head is off."""
        if not bool(getattr(net, "stop_line", False)):
            return None
        raw = net.stop_line_head(feat)
        return torch.cat([raw[..., :1], torch.sigmoid(raw[..., 1:])], dim=-1)

    def _apply_route(net: SceneNet, feat: Any, route: Any) -> Any:
        if not bool(getattr(net, "route_cond", False)):
            return feat
        return feat + net.route_proj(route)

    def _route_rows(net: SceneNet, route: Any, image: Any) -> Any:
        """``(B, 5)`` nav command, or None when the net has no route input. Missing route is follow."""
        if not bool(getattr(net, "route_cond", False)):
            if route is not None:
                raise ValueError("this scene net has no route-cond input; route was given")
            return None
        from python.train.route_cond import ROUTE_COND_DIM, encode_route

        dim = int(ROUTE_COND_DIM)
        width = int(image.shape[0])
        if route is None:
            follow = encode_route("follow", None)
            route = torch.as_tensor(follow, device=image.device, dtype=image.dtype).reshape(1, dim)
            return route.expand(width, dim).contiguous()
        if not torch.is_tensor(route):
            route = torch.as_tensor(np.asarray(route, dtype=np.float32))
        route = route.to(device=image.device, dtype=image.dtype).reshape(-1, dim)
        if int(route.shape[0]) == 1 and width != 1:
            route = route.expand(width, dim)
        if int(route.shape[0]) != width:
            raise ValueError(f"route batch {int(route.shape[0])} does not match strips {width}")
        return route

    def _window_route(net: SceneNet, route: Any, image: Any, batch: int, ticks: int) -> Any:
        if not bool(getattr(net, "route_cond", False)):
            if route is not None:
                raise ValueError("this scene net has no route-cond input; route was given")
            return None
        from python.train.route_cond import ROUTE_COND_DIM, encode_route

        dim = int(ROUTE_COND_DIM)
        if route is None:
            follow = encode_route("follow", None)
            route = torch.as_tensor(follow, device=image.device, dtype=image.dtype).reshape(1, 1, dim)
            return route.expand(batch, ticks, dim).reshape(batch * ticks, dim).contiguous()
        if not torch.is_tensor(route):
            route = torch.as_tensor(np.asarray(route, dtype=np.float32))
        route = route.to(device=image.device, dtype=image.dtype).reshape(batch, ticks, dim)
        return route.reshape(batch * ticks, dim)

    def _cond_rows(net: SceneNet, cond: Any, image: Any) -> Any:
        """``(B, cond_dim)`` on the image's device, or None for a net without cond. Missing cond is an error."""
        dim = int(getattr(net, "cond_dim", 0) or 0)
        if not dim:
            if cond is not None:
                raise ValueError("this scene net has no ctl cond input; cond was given")
            return None
        if cond is None:
            raise ValueError(f"this scene net was trained with --ctl-cond and needs cond ({dim} floats from t-dt)")
        width = int(image.shape[0])
        if not torch.is_tensor(cond):
            cond = torch.as_tensor(np.asarray(cond, dtype=np.float32))
        cond = cond.to(device=image.device, dtype=image.dtype).reshape(-1, dim)
        if int(cond.shape[0]) != width:
            raise ValueError(f"cond batch {int(cond.shape[0])} does not match strips {width}")
        return cond

    def _as_lookahead_col(value: Any, default: float, width: int, image: Any, name: str) -> Any:
        if value is None:
            return torch.full((width, 1), float(default), device=image.device, dtype=image.dtype)
        if torch.is_tensor(value):
            t = value.to(device=image.device, dtype=image.dtype)
        else:
            t = torch.as_tensor(np.asarray(value, dtype=np.float32), device=image.device, dtype=image.dtype)
        t = t.reshape(-1)
        if int(t.shape[0]) == 1 and width != 1:
            t = t.expand(width)
        if int(t.shape[0]) != width:
            raise ValueError(f"{name} batch {int(t.shape[0])} does not match strips {width}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} must be finite")
        return t.reshape(width, 1)

    def _lookahead_rows(net: SceneNet, steer_la: Any, accel_la: Any, image: Any) -> Any:
        if not bool(getattr(net, "plan_head", False)):
            if steer_la is not None or accel_la is not None:
                raise ValueError("this scene net has no plan head; lookahead was given")
            return None
        width = int(image.shape[0])
        s_col = _as_lookahead_col(steer_la, DEFAULT_STEER_LOOKAHEAD_S, width, image, "steer_lookahead_s")
        a_col = _as_lookahead_col(accel_la, DEFAULT_ACCEL_LOOKAHEAD_S, width, image, "accel_lookahead_s")
        return torch.cat([s_col, a_col], dim=-1)

    def _window_lookahead(net: SceneNet, steer_la: Any, accel_la: Any, image: Any, batch: int, ticks: int) -> Any:
        if not bool(getattr(net, "plan_head", False)):
            if steer_la is not None or accel_la is not None:
                raise ValueError("this scene net has no plan head; lookahead was given")
            return None
        total = int(batch) * int(ticks)

        def _win_col(val: Any, default: float, name: str) -> Any:
            if val is None:
                return torch.full((total, 1), float(default), device=image.device, dtype=image.dtype)
            if torch.is_tensor(val):
                t = val.to(device=image.device, dtype=image.dtype)
            else:
                t = torch.as_tensor(np.asarray(val, dtype=np.float32), device=image.device, dtype=image.dtype)
            if t.numel() == 1:
                t = t.reshape(1).expand(total)
            elif t.numel() == int(batch) and int(ticks) > 1:
                t = t.reshape(int(batch), 1).expand(int(batch), int(ticks)).reshape(total)
            elif t.numel() == total:
                t = t.reshape(total)
            else:
                raise ValueError(f"{name} elements {t.numel()} do not match window {batch}x{ticks}")
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} must be finite")
            return t.reshape(total, 1)

        s_col = _win_col(steer_la, DEFAULT_STEER_LOOKAHEAD_S, "steer_lookahead_s")
        a_col = _win_col(accel_la, DEFAULT_ACCEL_LOOKAHEAD_S, "accel_lookahead_s")
        return torch.cat([s_col, a_col], dim=-1)

    def _plan_outputs(net: SceneNet, feat: Any, lookahead: Any = None) -> dict[str, Any]:
        if not bool(getattr(net, "plan_head", False)):
            return {}
        width = int(feat.shape[0])
        if lookahead is None:
            lookahead = torch.tensor(
                [DEFAULT_STEER_LOOKAHEAD_S, DEFAULT_ACCEL_LOOKAHEAD_S],
                device=feat.device,
                dtype=feat.dtype,
            ).reshape(1, 2).expand(width, 2)
        traj = net.plan_traj_head(feat).view(width, int(net.plan_steps), PLAN_FEAT)
        action = net.plan_action_head(torch.cat([feat, lookahead], dim=-1))
        curvature = lat_accel_to_curvature(action[:, 0], traj[:, 0, 3])
        return {
            "plan_traj": traj,
            "plan_action": action,
            "plan_curvature": curvature,
        }

    def _heads_batch(net: SceneNet, feat: Any, cond: Any = None, lookahead: Any = None) -> ScenePrediction:
        width = int(feat.shape[0])
        return ScenePrediction(
            lanes=net.lane_head(feat).view(width, N_LANES, LANE_POINTS, 2),
            lane_valid=torch.sigmoid(net.lane_valid_head(feat)).view(width, N_LANES),
            curbs=net.curb_head(feat).view(width, N_CURBS, LANE_POINTS, 2),
            curb_valid=torch.sigmoid(net.curb_valid_head(feat)).view(width, N_CURBS),
            objects=net.object_head(feat).view(width, N_OBJECTS, OBJECT_FEAT),
            object_class=net.object_class_head(feat).view(width, N_OBJECTS, len(OBJECT_CLASSES)),
            object_valid=torch.sigmoid(net.object_valid_head(feat)).view(width, N_OBJECTS),
            signs=net.sign_head(feat).view(width, N_SIGNS, SIGN_FEAT),
            sign_class=net.sign_class_head(feat).view(width, N_SIGNS, len(SIGN_CLASSES)),
            sign_state=net.sign_state_head(feat).view(width, N_SIGNS, len(LAMP_STATES)),
            sign_valid=torch.sigmoid(net.sign_valid_head(feat)).view(width, N_SIGNS),
            lane_gt=_lane_gt_output(net, feat),
            road_edge=_road_edge_output(net, feat),
            stop_line=_stop_line_output(net, feat),
            **_ctl_outputs(net, feat, cond),
            **_plan_outputs(net, feat, lookahead),
            **_laplace_outputs(net, feat),
            **_lead_forecast_outputs(net, feat),
        )

    def _laplace_outputs(net: SceneNet, feat: Any) -> dict[str, Any]:
        if not bool(getattr(net, "laplace_uncert", False)):
            return {}
        from python.train.laplace_loss import laplace_scale

        width = int(feat.shape[0])
        return {
            "lanes_scale": laplace_scale(net.lane_scale_head(feat)).view(width, N_LANES, LANE_POINTS, 2),
            "lane_gt_scale": laplace_scale(net.lane_gt_scale_head(feat)).view(width, LANE_GT_DIM - 1),
            "objects_scale": laplace_scale(net.object_scale_head(feat)).view(width, N_OBJECTS, OBJECT_FEAT),
        }

    def _lead_forecast_outputs(net: SceneNet, feat: Any) -> dict[str, Any]:
        if not bool(getattr(net, "lead_forecast", False)):
            return {}
        from python.train.laplace_loss import split_lead_head

        prob, mu, scale = split_lead_head(net.lead_forecast_head(feat))
        return {"lead_prob": prob, "lead_mu": mu, "lead_scale": scale}

    def _ctl_outputs(net: SceneNet, feat: Any, cond: Any = None) -> dict[str, Any]:
        """tanh steer, sigmoid throttle and brake, each ``(B, K)``. Empty for a net without the head.

        Only the ctl head sees ``cond`` (the other heads read ``feat`` alone).
        """
        if not bool(getattr(net, "ctl", False)):
            return {}
        width = int(feat.shape[0])
        if net.cond_dim:
            feat = torch.cat([feat, cond], dim=-1)
        raw = net.ctl_head(feat).view(width, 3, CTL_K)
        return {
            "ctl_steer": torch.tanh(raw[:, 0]),
            "ctl_throttle": torch.sigmoid(raw[:, 1]),
            "ctl_brake": torch.sigmoid(raw[:, 2]),
        }

    def _prediction_at(pred: ScenePrediction, index: int) -> ScenePrediction:
        extra = {name: getattr(pred, name)[index] for name in CTL_OUTPUT_FIELDS if getattr(pred, name) is not None}
        for name in (
            "aux_depth",
            "aux_depth_far",
            "aux_sem_logits",
            "lane_drivable_logits",
            "road_edge",
            "stop_line",
            "lanes_scale",
            "lane_gt_scale",
            "objects_scale",
            "lead_prob",
            "lead_mu",
            "lead_scale",
            *PLAN_OUTPUT_FIELDS,
        ):
            value = getattr(pred, name, None)
            if value is not None:
                extra[name] = value[index]
        return ScenePrediction(**{name: getattr(pred, name)[index] for name in OUTPUT_FIELDS}, **extra)

    def _letterbox_wide(crop: Any, out_h: int = CANVAS_H, out_w: int = 256) -> Any:
        import torch.nn.functional as functional

        _b, _c, src_h, src_w = crop.shape
        nw, nh, x0, y0 = letterbox_rect(int(src_w), int(src_h), int(out_w), int(out_h))
        resized = functional.interpolate(crop, size=(nh, nw), mode="bilinear", align_corners=False)
        out = crop.new_zeros(crop.shape[0], crop.shape[1], int(out_h), int(out_w))
        out[:, :, y0 : y0 + nh, x0 : x0 + nw] = resized
        return out

    def _strip_nchw(
        strip: Any,
        *,
        allow_batch: bool = False,
        width: int = CANVAS_W,
        height: int = CANVAS_H,
    ) -> Any:
        canvas_w = int(width)
        canvas_h = int(height)
        if not torch.is_tensor(strip):
            strip = torch.from_numpy(np.ascontiguousarray(strip))
        if strip.dim() == 3 and strip.shape[0] == 3:
            strip = strip.unsqueeze(0)
        elif strip.dim() == 3 and strip.shape[-1] == 3:
            strip = strip.permute(2, 0, 1).unsqueeze(0)
        elif strip.dim() == 4 and strip.shape[-1] == 3:
            strip = strip.permute(0, 3, 1, 2)
        spatial_ok = strip.dim() == 4 and int(strip.shape[1]) == 3 and tuple(strip.shape[-2:]) == (canvas_h, canvas_w)
        batch_n = int(strip.shape[0]) if strip.dim() == 4 else 0
        batch_ok = batch_n == 1 if not allow_batch else batch_n >= 1
        if not spatial_ok or not batch_ok:
            want = f"Bx3x{canvas_h}x{canvas_w}" if allow_batch else f"1x3x{canvas_h}x{canvas_w}"
            raise ValueError(f"strip must be {want}, got {tuple(strip.shape)}")
        if strip.dtype == torch.uint8:
            strip = strip.float() / 255.0
        else:
            strip = strip.float()
            if float(strip.detach().max()) > 1.5:
                strip = strip / 255.0
        if not bool(torch.isfinite(strip).all()):
            raise ValueError("strip pixels must be finite")
        return strip

    def _window_ages(net: SceneNet, ages: Any, image: Any, batch: int, ticks: int) -> Any:
        """``(B, T, 8)`` ages, or None when the net has no cam-age input."""
        if not net.cam_age:
            if ages is not None:
                raise ValueError("this scene net has no cam-age input; ages were given")
            return None
        from python.data.cam_hold import CAM_AGE_N

        if ages is None:
            raise ValueError("this scene net was trained with --cam-age and needs the 8 per-camera ages")
        if not torch.is_tensor(ages):
            ages = torch.as_tensor(np.asarray(ages, dtype=np.float32))
        ages = ages.to(device=image.device, dtype=image.dtype).reshape(batch, ticks, CAM_AGE_N)
        return ages

    def _window_cond(net: SceneNet, cond: Any, image: Any, batch: int, ticks: int) -> Any:
        """``(B*T, cond_dim)`` matching flattened window predictions."""
        dim = int(getattr(net, "cond_dim", 0) or 0)
        if not dim:
            if cond is not None:
                raise ValueError("this scene net has no ctl cond input; cond was given")
            return None
        if cond is None:
            raise ValueError(f"this scene net was trained with --ctl-cond and needs cond ({dim} floats from t-dt)")
        if not torch.is_tensor(cond):
            cond = torch.as_tensor(np.asarray(cond, dtype=np.float32))
        cond = cond.to(device=image.device, dtype=image.dtype).reshape(batch, ticks, dim)
        return cond.reshape(batch * ticks, dim)

    def _ages_column(ages: Any, image: Any) -> Any:
        """``(B, 1, 8)`` ages on the image's device. Missing ages are an error."""
        from python.data.cam_hold import CAM_AGE_N

        width = int(image.shape[0])
        if ages is None:
            raise ValueError("this scene net was trained with --cam-age and needs the 8 per-camera ages")
        if not torch.is_tensor(ages):
            ages = torch.as_tensor(np.asarray(ages, dtype=np.float32))
        ages = ages.to(device=image.device, dtype=image.dtype).reshape(-1, CAM_AGE_N)
        if int(ages.shape[0]) == 1 and width != 1:
            ages = ages.expand(width, CAM_AGE_N)
        if int(ages.shape[0]) != width:
            raise ValueError(f"ages batch {int(ages.shape[0])} does not match strips {width}")
        return ages.reshape(width, 1, CAM_AGE_N)

    def _dt_column(dt: Any, image: Any) -> Any:
        width = int(image.shape[0])
        if not torch.is_tensor(dt):
            if isinstance(dt, (list, tuple)):
                try:
                    dt = torch.tensor(list(dt), device=image.device, dtype=image.dtype)
                except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"dt must be a finite number >= 0, got {dt!r}") from exc
            else:
                try:
                    value = 0.0 if dt is None else float(dt)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"dt must be a finite number >= 0, got {dt!r}") from exc
                try:
                    dt = torch.full((width,), value, device=image.device, dtype=image.dtype)
                except RuntimeError as exc:  # e.g. a finite double too large for float32
                    raise ValueError(f"dt must be a finite number >= 0, got {dt!r}") from exc
        else:
            dt = dt.to(device=image.device, dtype=image.dtype)
        dt = dt.reshape(-1)
        if int(dt.numel()) == 1 and width != 1:
            dt = dt.expand(width)
        if int(dt.numel()) != width:
            raise ValueError(f"dt length {int(dt.numel())} does not match batch {width}")
        if not bool((torch.isfinite(dt) & (dt >= 0.0)).all()):
            raise ValueError("dt must be a finite number >= 0")
        return dt.reshape(width, 1, 1)

    def _state_on(state: SceneState, image: Any) -> SceneState:
        width = int(image.shape[0])
        moved = SceneState(
            h=state.h.to(device=image.device, dtype=image.dtype),
            tokens=state.tokens.to(device=image.device, dtype=image.dtype),
            mask=state.mask.to(device=image.device, dtype=image.dtype),
        )
        if int(moved.h.shape[1]) != width or int(moved.tokens.shape[0]) != width or int(moved.mask.shape[0]) != width:
            raise ValueError(f"state batch does not match strips {width}")
        return moved

    class _OnnxScene(nn.Module):
        def __init__(self, net: SceneNet) -> None:
            super().__init__()
            self.net = net

        def forward(self, strip: Any, dt: Any, h: Any, tokens: Any, mask: Any, *extra: Any) -> tuple[Any, ...]:
            state_in = SceneState(h=h, tokens=tokens, mask=mask)
            # Extra inputs in order: ages (cam_age net), then cond (cond_dim net).
            # Other nets (the pretrained one) keep the 3-argument call.
            extra = list(extra)
            ages = extra.pop(0) if bool(getattr(self.net, "cam_age", False)) else None
            cond = extra.pop(0) if int(getattr(self.net, "cond_dim", 0) or 0) else None
            route = extra.pop(0) if bool(getattr(self.net, "route_cond", False)) else None
            if extra:
                raise ValueError(f"unexpected extra ONNX inputs: {len(extra)}")
            if ages is None and cond is None and route is None:
                pred, state = self.net(strip, dt, state_in)
            else:
                pred, state = self.net(strip, dt, state_in, ages, cond, route)
            fields = tuple(getattr(pred, name) for name in OUTPUT_FIELDS)
            if bool(getattr(self.net, "ctl", False)):
                fields = fields + tuple(getattr(pred, name).reshape(1, CTL_K) for name in CTL_OUTPUT_FIELDS)
            return fields + (state.h, state.tokens, state.mask)

    def _trace_scene_onnx(model: Any, args: tuple[Any, ...], path_str: str) -> None:
        """Trace the FP32 graph. The module and ``args`` are already on CPU.

        A ``cam_age`` net takes a sixth input, ``ages`` (1x8). A ``cond_dim`` net then
        takes ``cond`` (1 x cond_dim).
        """
        wrapper = _OnnxScene(model).eval()
        ctl_names = list(CTL_OUTPUT_FIELDS) if bool(getattr(model, "ctl", False)) else []
        output_names = list(OUTPUT_FIELDS) + ctl_names + ["h", "tokens", "mask"]
        input_names = ["strip", "dt", "h", "tokens", "mask"]
        if bool(getattr(model, "cam_age", False)):
            input_names.append("ages")
        if int(getattr(model, "cond_dim", 0) or 0):
            input_names.append("cond")
        if bool(getattr(model, "route_cond", False)):
            input_names.append("route")
        export_kwargs = dict(
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
        )
        try:
            torch.onnx.export(wrapper, args, path_str, dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, args, path_str, **export_kwargs)

else:

    class SceneNet:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise ImportError("PyTorch is not installed")

        def forward(self, *_args: Any, **_kwargs: Any) -> Any:
            raise ImportError("PyTorch is not installed")

        def forward_batch(self, *_args: Any, **_kwargs: Any) -> Any:
            raise ImportError("PyTorch is not installed")

    def _trace_scene_onnx(model: Any, args: tuple[Any, ...], path_str: str) -> None:
        raise ImportError("PyTorch is not installed")


_SCENE_COUNT: tuple[int, bool] | None = None


def scene_parameter_count(net: Any = None) -> tuple[int, bool]:
    """Return ``(trainable count, approximate)`` for the exported scene net.

    A built module is summed, and that count is exact. With no module and no
    PyTorch, the count is ``architecture_parameter_count`` and approximate is
    True, because the weights do not exist yet.
    """
    global _SCENE_COUNT
    if net is not None:
        return count_module_parameters(net), False
    if _SCENE_COUNT is None:
        if torch is not None:
            _SCENE_COUNT = (count_module_parameters(SceneNet()), False)
        else:
            _SCENE_COUNT = (architecture_parameter_count(), True)
    return _SCENE_COUNT


def cpu_export_inputs(net: Any, zeros: Any) -> tuple[Any, tuple[Any, ...]]:
    """Move ``net`` to CPU and build the tracer examples on CPU.

    Training may have left the module on CUDA. The tracer is given CPU
    examples, so the module has to be on CPU too or the export raises.
    """
    model = net.to("cpu")
    model = model.eval()
    strip = zeros(
        1,
        3,
        int(getattr(net, "canvas_h", CANVAS_H)),
        int(getattr(net, "canvas_w", CANVAS_W)),
        device="cpu",
    )
    dt = zeros(1, device="cpu")
    state = model.initial_state(device="cpu")
    args: tuple[Any, ...] = (strip, dt, state.h, state.tokens, state.mask)
    if bool(getattr(model, "cam_age", False)):
        from python.data.cam_hold import CAM_AGE_N

        args = args + (zeros(1, CAM_AGE_N, device="cpu"),)
    cond_dim = int(getattr(model, "cond_dim", 0) or 0)
    if cond_dim:
        args = args + (zeros(1, cond_dim, device="cpu"),)
    if bool(getattr(model, "route_cond", False)):
        from python.train.route_cond import ROUTE_COND_DIM

        args = args + (zeros(1, int(ROUTE_COND_DIM), device="cpu"),)
    return model, args


def export_scene_onnx(
    path: Path | str,
    net: Any = None,
    *,
    zeros: Any = None,
    trace: Any = None,
    cams: tuple[str, ...] | None = None,
    heads: tuple[str, ...] | None = None,
    cam_age: bool = False,
    gt_frame: Mapping[str, str] | None = None,
) -> Path:
    """Write the FP32 graph. Mixed precision does not change this file.

    The module and the example inputs are moved to CPU before the tracer runs.
    ``zeros`` and ``trace`` default to PyTorch. A test can pass both and skip
    a GPU.
    """
    path = Path(path)
    if net is None or zeros is None or trace is None:
        if torch is None:
            raise ImportError("PyTorch is not installed")
    if net is None:
        net = SceneNet(cams=cams, cam_age=bool(cam_age)) if cams else SceneNet(cam_age=bool(cam_age))
    if zeros is None:
        zeros = torch.zeros
    if bool(getattr(net, "ctl", False)) and path.exists():
        # A ctl export is create-only: it never replaces a file.
        raise FileExistsError(f"ctl export refuses to replace {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    model, args = cpu_export_inputs(net, zeros)
    if trace is None:
        trace = _trace_scene_onnx
    trace(model, args, str(path))
    from python.train.cam_strip import gt_frame_props, metadata_dict, stamp_onnx_metadata

    used = tuple(getattr(net, "cams", ()) or ())
    height = int(getattr(net, "canvas_h", CANVAS_H))
    width = int(getattr(net, "canvas_w", CANVAS_W))
    props = (
        metadata_dict(used, heads, height=height, width=width, cam_age=bool(getattr(net, "cam_age", False)),
                      cond_dim=int(getattr(net, "cond_dim", 0) or 0))
        if used
        else {}
    )
    # E0: every export records its label frame; no rows given is ``unknown``.
    props.update(gt_frame if gt_frame is not None else gt_frame_props(()))
    stamp_onnx_metadata(str(path), props)
    return path
