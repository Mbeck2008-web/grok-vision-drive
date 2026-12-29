"""B37 PR1: SharedStemDetHead, a CenterNet-style detection head on SceneNet.SharedStem.

Scaffold only. The head is opt-in (enabled=False by default) and lives in this
module: SceneNet, its checkpoints and detect.py are not changed, and
yolox_nano stays the live detector. One shared encoder: the head reads the
stem pyramid of the SceneNet's own SharedStem (stride-8 P3 and stride-16 P4
of the main sector) and owns no backbone.

Outputs at stride 8 (CenterNet / Objects as Points):
  heatmap  (B, C, h, w) class logits; decode applies sigmoid
  size     (B, 2, h, w) box width and height in input pixels, softplus
  offset   (B, 2, h, w) sub-cell centre offset in cells, sigmoid
  range    (B, 1, h, w) metric ego range in metres, softplus

Range target is the contact-point ground truth of issue #474: the forward
distance from the ego origin to the nearest bottom corner of the traffic
vehicle's oriented box, minus the ego front overhang (bumper gap).

Losses: CenterNet penalty-reduced focal loss on the heatmap, L1 on size and
offset at the object centres, smooth-L1 on range at the object centres.
"""
from __future__ import annotations

import json
import os
import sys
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DET_HEAD_DEFAULT = False
DET_CLASSES: tuple[str, ...] = ("vehicle",)
DET_STRIDE = 8
TOWER_WIDTH = 64
RANGE_BETA_M = 1.0
EGO_FRONT_M = 2.3  # ego origin to front bumper, as in the P23 bumper-gap GT
NEAR_FIELD_M = 30.0
HEAD_PREFIX = "det_head."
OUTPUT_KEYS: tuple[str, ...] = ("heatmap", "size", "offset", "range")

__all__ = [
    "DET_CLASSES",
    "DET_HEAD_DEFAULT",
    "DET_STRIDE",
    "DetHeadModel",
    "build_det_head",
    "contact_point_range_m",
    "decode_detections",
    "det_head_loss",
    "det_head_metadata",
    "encode_targets",
    "evaluate_detections",
    "focal_heatmap_loss",
    "frame_label_status",
    "gaussian_radius",
    "main_sector_tensor",
    "project_ego_point",
    "traffic_box_labels",
    "train_det_head",
]


_FLAG_OFF = frozenset({"", "0", "false", "off", "no"})
_FLAG_ON = frozenset({"1", "true", "on", "yes"})


def parse_det_head_flag(value: Any) -> bool:
    """Opt-in flag. None (unset), False, and '', '0', 'false', 'off', 'no' are OFF.

    True and '1', 'true', 'on', 'yes' are ON. Strings are case-insensitive and
    stripped. Anything else raises ValueError.
    """
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, str):
        key = value.strip().casefold()
        if key in _FLAG_OFF:
            return False
        if key in _FLAG_ON:
            return True
    raise ValueError(f"det head flag must be a bool or a known on/off string, got {value!r}")


def _vec3(value: Any) -> np.ndarray | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        out = np.array([float(value[0]), float(value[1]), float(value[2])], dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if np.all(np.isfinite(out)) else None


def _ego_basis(ego: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """(origin, basis) with basis columns right, forward, up. Ego frame: +X right, +Y forward, +Z up."""
    pos = _vec3(ego.get("pos"))
    fwd = _vec3(ego.get("dir"))
    up = _vec3(ego.get("up"))
    if pos is None or fwd is None or up is None:
        return None
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-9:
        return None
    fwd = fwd / fn
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-9:
        return None
    right = right / rn
    upv = np.cross(right, fwd)
    return pos, np.stack([right, fwd, upv], axis=1)


def frame_label_status(row: Mapping[str, Any] | None) -> str:
    """'labeled' (traffic list with vehicles), 'empty' (traffic == []), or 'unlabeled'.

    The recorder writes traffic: null on the off-ticks of its probe. That is
    unknown, not an empty road, so it is never scored as an empty frame.
    """
    if not isinstance(row, Mapping):
        return "unlabeled"
    traffic = row.get("traffic")
    if not isinstance(traffic, list):
        return "unlabeled"
    return "labeled" if traffic else "empty"


def _camera_model(cam: Mapping[str, Any], rig: Mapping[str, Any] | None) -> dict[str, Any] | None:
    src: dict[str, Any] = dict(rig or {})
    src.update({k: v for k, v in dict(cam or {}).items() if v is not None})
    intr = src.get("intrinsics")
    if isinstance(intr, Mapping):
        fx, fy, cx, cy = intr.get("fx"), intr.get("fy"), intr.get("cx"), intr.get("cy")
    elif isinstance(src.get("K"), (list, tuple)) and len(src["K"]) == 4:
        fx, fy, cx, cy = src["K"]
    else:
        return None
    pos = _vec3(src.get("pos_m"))
    fwd = _vec3(src.get("direction"))
    up = _vec3(src.get("up"))
    try:
        fx, fy, cx, cy = float(fx), float(fy), float(cx), float(cy)
    except (TypeError, ValueError):
        return None
    if pos is None or fwd is None or up is None or not (fx > 0 and fy > 0):
        return None
    res = src.get("resolution") or [640, 480]
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "pos": pos, "fwd": fwd, "up": up,
            "w": int(res[0]), "h": int(res[1])}


def project_ego_point(point_ego: Sequence[float], cam_model: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Ego-frame point -> (u, v, planar depth) in recorded camera pixels. None behind the lens."""
    fwd = np.asarray(cam_model["fwd"], float)
    fwd = fwd / np.linalg.norm(fwd)
    up = np.asarray(cam_model["up"], float)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    upv = np.cross(right, fwd)
    rot = np.stack([right, upv, fwd])
    c = rot @ (np.asarray(point_ego, float) - np.asarray(cam_model["pos"], float))
    if c[2] <= 0.05:
        return None
    u = c[0] / c[2] * cam_model["fx"] + cam_model["cx"] - 0.5
    v = -c[1] / c[2] * cam_model["fy"] + cam_model["cy"] - 0.5
    return float(u), float(v), float(c[2])


def _obb_corners_ego(
    vehicle: Mapping[str, Any], origin: np.ndarray, basis: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """(bottom centre, 8 corners) of the traffic OBB in the ego frame. pos is the bottom centre."""
    pos = _vec3(vehicle.get("pos"))
    direction = _vec3(vehicle.get("dir"))
    if pos is None or direction is None:
        return None
    try:
        length = float(vehicle.get("length_m"))
        width = float(vehicle.get("width_m"))
        height = float(vehicle.get("height_m"))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) and x > 0 for x in (length, width, height)):
        return None
    centre = basis.T @ (pos - origin)
    fwd = basis.T @ direction
    fwd = np.array([fwd[0], fwd[1], 0.0])  # footprint heading
    n = float(np.linalg.norm(fwd))
    if n < 1e-9:
        return None
    fwd = fwd / n
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    corners = []
    for sl in (-0.5, 0.5):
        for sw in (-0.5, 0.5):
            for sh in (0.0, 1.0):
                corners.append(centre + sl * length * fwd + sw * width * right + sh * height * up)
    return centre, np.array(corners)


def contact_point_range_m(bottom_corners_ego: np.ndarray, ego_front_m: float = EGO_FRONT_M) -> float:
    """Bumper-gap contact-point GT: nearest bottom-corner forward distance minus the ego front overhang."""
    pts = np.asarray(bottom_corners_ego, dtype=np.float64)
    return float(max(0.0, float(np.min(pts[:, 1])) - float(ego_front_m)))


def traffic_box_labels(
    row: Mapping[str, Any],
    *,
    out_w: int,
    out_h: int,
    rig_main: Mapping[str, Any] | None = None,
    ego_front_m: float = EGO_FRONT_M,
) -> list[dict[str, Any]] | None:
    """Visible traffic vehicles of one state row as 2D boxes on an out_w x out_h main image.

    Returns None when the row is unlabeled (traffic null or missing). Boxes are
    clipped to the image; a vehicle with less than half its box inside, or
    behind the camera, is dropped.
    """
    if frame_label_status(row) == "unlabeled":
        return None
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    eb = _ego_basis(ego)
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    cam = _camera_model(cams.get("main") or {}, rig_main)
    if eb is None or cam is None:
        return None
    origin, basis = eb
    sx, sy = float(out_w) / cam["w"], float(out_h) / cam["h"]
    out: list[dict[str, Any]] = []
    for vehicle in row.get("traffic") or []:
        if not isinstance(vehicle, Mapping):
            continue
        got = _obb_corners_ego(vehicle, origin, basis)
        if got is None:
            continue
        centre, corners = got
        uv = [project_ego_point(p, cam) for p in corners]
        if any(p is None for p in uv):
            continue
        us = [p[0] * sx for p in uv]
        vs = [p[1] * sy for p in uv]
        x1, y1, x2, y2 = min(us), min(vs), max(us), max(vs)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(out_w), x2), min(float(out_h), y2)
        inside = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        if area <= 1.0 or inside < 0.5 * area:
            continue
        bottom = corners[0::2]  # sh = 0 corners (ground footprint), in construction order
        rng = contact_point_range_m(bottom, ego_front_m)
        out.append({
            "cls": 0,
            "box": (cx1, cy1, cx2, cy2),
            "range_m": rng,
            "lateral_m": float(centre[0]),
            "centre_forward_m": float(centre[1]),
            "id": vehicle.get("id"),
        })
    return out


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    """CenterNet gaussian radius for a box (corner-overlap derivation)."""
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4 * a1 * c1))) / 2
    a2 = 4.0
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 4 * a2 * c2))) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4 * a3 * c3))) / 2
    return max(0.0, min(r1, r2, r3))


def _draw_gaussian(heat: np.ndarray, cx: int, cy: int, radius: int) -> None:
    radius = max(1, int(radius))
    sigma = (2 * radius + 1) / 6.0
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = heat.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    if right <= -left or bottom <= -top:
        return
    patch = heat[cy - top:cy + bottom, cx - left:cx + right]
    gp = g[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(patch, gp, out=patch)


def encode_targets(
    labels: Sequence[Mapping[str, Any]] | None,
    out_h: int,
    out_w: int,
    stride: int = DET_STRIDE,
    num_classes: int = len(DET_CLASSES),
    max_objects: int = 64,
) -> dict[str, np.ndarray]:
    """CenterNet targets on the stride grid. labels=None (unlabeled) masks every loss."""
    gh, gw = int(math.ceil(out_h / stride)), int(math.ceil(out_w / stride))
    t: dict[str, np.ndarray] = {
        "heatmap": np.zeros((num_classes, gh, gw), np.float32),
        "size": np.zeros((max_objects, 2), np.float32),
        "offset": np.zeros((max_objects, 2), np.float32),
        "range": np.zeros((max_objects,), np.float32),
        "index": np.zeros((max_objects,), np.int64),
        "reg_mask": np.zeros((max_objects,), np.float32),
        "frame_mask": np.float32(0.0 if labels is None else 1.0),
    }
    if labels is None:
        return t
    k = 0
    for lab in labels:
        if k >= max_objects:
            break
        x1, y1, x2, y2 = (float(v) / stride for v in lab["box"])
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < gw and 0 <= iy < gh):
            continue
        cls = int(lab.get("cls", 0))
        radius = gaussian_radius(bh, bw)
        _draw_gaussian(t["heatmap"][cls], ix, iy, int(radius))
        t["heatmap"][cls, iy, ix] = 1.0
        t["size"][k] = (bw * stride, bh * stride)
        t["offset"][k] = (cx - ix, cy - iy)
        t["range"][k] = float(lab["range_m"])
        t["index"][k] = iy * gw + ix
        t["reg_mask"][k] = 1.0
        k += 1
    return t


def build_det_head(
    in_p3: int = 128, in_p4: int = 128, width: int = TOWER_WIDTH, num_classes: int = len(DET_CLASSES)
) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    class _Tower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv2d(width, width, 3, padding=1, groups=width)
            self.pw = nn.Conv2d(width, width, 1)
            self.norm = nn.GroupNorm(8, width)

        def forward(self, x: Any) -> Any:
            return functional.relu(self.norm(self.pw(self.dw(x))))

    class SharedStemDetHead(nn.Module):
        """CenterNet-style head on SharedStem P3 (stride 8) + upsampled P4 (stride 16)."""

        def __init__(self) -> None:
            super().__init__()
            self.lat3 = nn.Conv2d(int(in_p3), width, 1)
            self.lat4 = nn.Conv2d(int(in_p4), width, 1)
            self.cls_tower = _Tower()
            self.reg_tower = _Tower()
            self.heatmap = nn.Conv2d(width, int(num_classes), 1)
            self.size = nn.Conv2d(width, 2, 1)
            self.offset = nn.Conv2d(width, 2, 1)
            self.range = nn.Conv2d(width, 1, 1)
            # CenterNet prior: sigmoid(-2.19) ~ 0.1 at the start.
            nn.init.constant_(self.heatmap.bias, -2.19)

        def forward(self, p3: Any, p4: Any) -> dict[str, Any]:
            feat = self.lat3(p3)
            up = functional.interpolate(self.lat4(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
            feat = functional.relu(feat + up)
            cls = self.cls_tower(feat)
            reg = self.reg_tower(feat)
            return {
                "heatmap": self.heatmap(cls),
                "size": functional.softplus(self.size(reg)),
                "offset": torch.sigmoid(self.offset(reg)),
                "range": functional.softplus(self.range(reg)),
            }

    return SharedStemDetHead()


def main_sector_tensor(bgr: np.ndarray, out_w: int = 256, out_h: int = 192) -> np.ndarray:
    """Recorded main BGR frame -> RGB float32 CHW in [0, 1] at the training sector size."""
    import cv2

    img = cv2.resize(np.asarray(bgr), (int(out_w), int(out_h)), interpolation=cv2.INTER_AREA)
    rgb = img[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


class DetHeadModel:
    """SceneNet plus an optional SharedStemDetHead on its own SharedStem.

    enabled=False (default): no head exists, forward returns exactly the
    SceneNet result, and state_dict is the SceneNet state dict.
    """

    def __init__(self, scene: Any, enabled: bool = DET_HEAD_DEFAULT, main_cam: str = "main") -> None:
        self.scene = scene
        self.enabled = parse_det_head_flag(enabled)
        self.main_cam = str(main_cam)
        self.det_head = None
        if self.enabled:
            convs = [m for m in scene.stem.conv if m.__class__.__name__ == "Conv2d"]
            chans = [int(m.out_channels) for m in convs]
            if len(chans) < 4:
                raise ValueError(f"det head needs a 4-stage SharedStem, got {len(chans)} stages")
            self.det_head = build_det_head(chans[2], chans[3])

    def state_dict(self) -> dict[str, Any]:
        sd = dict(self.scene.state_dict())
        if self.enabled and self.det_head is not None:
            for key, value in self.det_head.state_dict().items():
                sd[HEAD_PREFIX + key] = value
        return sd

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.scene(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def stem_pyramid_main(self, main_image: Any) -> list[Any]:
        from python.train.depth_hires import stem_pyramid

        return stem_pyramid(self.scene.stem, main_image)

    def detect_features(self, main_image: Any) -> dict[str, Any]:
        """Head outputs for a main-sector batch (B, 3, H, W). Raises when the flag is off."""
        if not self.enabled or self.det_head is None:
            raise RuntimeError("det head is off (opt-in flag disabled)")
        maps = self.stem_pyramid_main(main_image)
        return self.det_head(maps[2], maps[3])


def functional_softplus(x: Any) -> Any:
    import torch.nn.functional as functional

    return functional.softplus(x)


def focal_heatmap_loss(logits: Any, target: Any, frame_mask: Any = None) -> Any:
    """CenterNet penalty-reduced focal loss, averaged over positive cells."""
    import torch

    logits = logits.float()
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    # log(sigmoid(x)) = -softplus(-x); log(1 - sigmoid(x)) = -softplus(x): finite for extreme logits.
    log_p = -functional_softplus(-logits)
    log_1mp = -functional_softplus(logits)
    pos = target.eq(1).to(pred.dtype)
    neg = target.lt(1).to(pred.dtype)
    pos_loss = log_p * (1 - pred).pow(2) * pos
    neg_loss = log_1mp * pred.pow(2) * (1 - target).pow(4) * neg
    if frame_mask is not None:
        m = frame_mask.to(pred.dtype).reshape(-1, 1, 1, 1)
        pos_loss, neg_loss, pos = pos_loss * m, neg_loss * m, pos * m
    n_pos = pos.sum()
    loss = -(pos_loss.sum() + neg_loss.sum())
    return loss / n_pos.clamp(min=1.0)


def _gather(feat: Any, index: Any) -> Any:
    b, c = feat.shape[0], feat.shape[1]
    flat = feat.reshape(b, c, -1).permute(0, 2, 1)
    idx = index.unsqueeze(2).expand(index.shape[0], index.shape[1], c)
    return flat.gather(1, idx)


def _reg_l1(pred: Any, target: Any, index: Any, mask: Any, smooth: bool = False) -> Any:
    import torch
    import torch.nn.functional as functional

    got = _gather(pred, index)
    m = mask.unsqueeze(2).expand_as(got)
    if smooth:
        err = functional.smooth_l1_loss(got, target, reduction="none", beta=RANGE_BETA_M)
    else:
        err = torch.abs(got - target)
    return (err * m).sum() / m.sum().clamp(min=1.0)


def det_head_loss(
    pred: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    heatmap_weight: float = 1.0,
    size_weight: float = 0.1,
    offset_weight: float = 1.0,
    range_weight: float = 1.0,
) -> dict[str, Any]:
    """Total and parts. target holds batched tensors from encode_targets.

    Raises ValueError on a non-finite target, a non-finite prediction, or a
    negative or non-finite weight. Empty targets give a finite loss (0 where
    defined). Extreme logits stay finite (stable log-sigmoid form).
    """
    import torch

    for name, value in (("heatmap_weight", heatmap_weight), ("size_weight", size_weight),
                        ("offset_weight", offset_weight), ("range_weight", range_weight)):
        try:
            w = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"det_head {name} must be a finite number >= 0, got {value!r}") from None
        if isinstance(value, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"det_head {name} must be finite and >= 0, got {value!r}")
    for group, keys in (("pred", ("heatmap", "size", "offset", "range")),
                        ("target", ("heatmap", "size", "offset", "range", "reg_mask", "frame_mask"))):
        src = pred if group == "pred" else target
        for key in keys:
            if key not in src or src[key] is None:
                continue
            t = torch.as_tensor(src[key])
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                raise ValueError(f"det_head {group} {key} contains non-finite values")
    heat = focal_heatmap_loss(pred["heatmap"], target["heatmap"], target.get("frame_mask"))
    fm = target.get("frame_mask")
    mask = target["reg_mask"]
    if fm is not None:
        mask = mask * fm.to(mask.dtype).reshape(-1, 1)
    size = _reg_l1(pred["size"], target["size"], target["index"], mask)
    offset = _reg_l1(pred["offset"], target["offset"], target["index"], mask)
    rng = _reg_l1(pred["range"], target["range"].unsqueeze(2), target["index"], mask, smooth=True)
    total = (float(heatmap_weight) * heat + float(size_weight) * size
             + float(offset_weight) * offset + float(range_weight) * rng)
    return {"total": total, "heatmap": heat, "size": size, "offset": offset, "range": rng}


def decode_detections(
    pred: Mapping[str, Any], topk: int = 20, thresh: float = 0.3, stride: int = DET_STRIDE
) -> list[list[dict[str, Any]]]:
    """Per-image detections: 3x3 max-pool peaks of the sigmoid heatmap, top-k.

    Fails closed: a bad output (see head_output_problem) gives no detections.
    A peak with score < thresh (min_conf) is dropped.
    """
    import torch
    import torch.nn.functional as functional

    if head_output_problem(pred) is not None:
        return [[] for _ in range(_batch_of(pred))]
    pred = {k: (pred[k] if torch.is_tensor(pred[k]) else torch.as_tensor(np.asarray(pred[k]))) for k in OUTPUT_KEYS}
    heat = torch.sigmoid(pred["heatmap"].float())
    keep = (functional.max_pool2d(heat, 3, stride=1, padding=1) == heat).to(heat.dtype)
    heat = heat * keep
    b, c, h, w = heat.shape
    out: list[list[dict[str, Any]]] = []
    k = min(int(topk), h * w)
    for bi in range(b):
        scores, inds = heat[bi].reshape(-1).topk(k)
        dets = []
        for score, flat in zip(scores.tolist(), inds.tolist()):
            if not score >= thresh:
                continue
            cls, cell = divmod(flat, h * w)
            iy, ix = divmod(cell, w)
            ox = float(pred["offset"][bi, 0, iy, ix])
            oy = float(pred["offset"][bi, 1, iy, ix])
            bw = float(pred["size"][bi, 0, iy, ix])
            bh = float(pred["size"][bi, 1, iy, ix])
            cx, cy = (ix + ox) * stride, (iy + oy) * stride
            dets.append({
                "cls": cls,
                "score": float(score),
                "box": (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
                "range_m": float(pred["range"][bi, 0, iy, ix]),
            })
        out.append(dets)
    return out


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def evaluate_detections(
    frames: Iterable[tuple[str, Sequence[Mapping[str, Any]] | None, Sequence[Mapping[str, Any]]]],
    iou_thr: float = 0.5,
    near_m: float = NEAR_FIELD_M,
) -> dict[str, Any]:
    """Recall, near-field recall, empty-frame FA and range MAE vs contact-point GT.

    frames yields (status, gt_labels or None, detections). Unlabeled frames are
    skipped. Empty-frame FA is None when no labeled empty frame exists.
    """
    gt_all = hit_all = gt_near = hit_near = 0
    empty = empty_fa = 0
    unlabeled = 0
    errs: list[float] = []
    for status, labels, dets in frames:
        if status == "unlabeled" or labels is None:
            unlabeled += 1
            continue
        if status == "empty" or len(labels) == 0:
            empty += 1
            if len(dets) > 0:
                empty_fa += 1
            continue
        used: set[int] = set()
        for lab in labels:
            best, best_iou = -1, iou_thr
            for j, det in enumerate(dets):
                if j in used or int(det.get("cls", 0)) != int(lab.get("cls", 0)):
                    continue
                v = _iou(lab["box"], det["box"])
                if v >= best_iou:
                    best, best_iou = j, v
            near = float(lab["range_m"]) <= near_m
            gt_all += 1
            gt_near += int(near)
            if best >= 0:
                used.add(best)
                hit_all += 1
                hit_near += int(near)
                errs.append(abs(float(dets[best]["range_m"]) - float(lab["range_m"])))
    return {
        "gt": gt_all,
        "matched": hit_all,
        "recall": (hit_all / gt_all) if gt_all else None,
        "near_gt": gt_near,
        "near_matched": hit_near,
        "near_recall": (hit_near / gt_near) if gt_near else None,
        "empty_frames": empty,
        "empty_frame_fa": (empty_fa / empty) if empty else None,
        "range_mae_m": (float(np.mean(errs)) if errs else None),
        "range_n": len(errs),
        "unlabeled_skipped": unlabeled,
    }


def det_head_metadata(model: DetHeadModel | None = None) -> dict[str, Any]:
    """Strict-JSON metadata (no NaN/Inf)."""
    meta: dict[str, Any] = {
        "name": "SharedStemDetHead",
        "item": "B37",
        "pr": 1,
        "enabled_default": DET_HEAD_DEFAULT,
        "classes": list(DET_CLASSES),
        "stride": DET_STRIDE,
        "outputs": list(OUTPUT_KEYS),
        "range_target": "contact_point_bumper_gap_m",
        "ego_front_m": EGO_FRONT_M,
        "live_detector": "yolox_nano",
    }
    if model is not None and model.det_head is not None:
        meta["head_params"] = int(sum(p.numel() for p in model.det_head.parameters()))
    json.dumps(meta, allow_nan=False)
    return meta


def _collate(targets: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for key in ("heatmap", "size", "offset", "range", "index", "reg_mask"):
        out[key] = torch.from_numpy(np.stack([t[key] for t in targets]))
    out["frame_mask"] = torch.from_numpy(np.array([float(t["frame_mask"]) for t in targets], np.float32))
    return out


def train_det_head(
    model: DetHeadModel,
    samples: Sequence[tuple[np.ndarray, Sequence[Mapping[str, Any]] | None]],
    steps: int = 50,
    lr: float = 1e-3,
    batch: int = 4,
    seed: int = 0,
    train_stem: bool = True,
) -> list[float]:
    """Tiny CPU training loop over (main CHW float image, labels or None). Returns per-step total loss."""
    import torch

    if not model.enabled or model.det_head is None:
        raise RuntimeError("det head is off (opt-in flag disabled)")
    if not samples:
        raise ValueError("no training samples")
    torch.manual_seed(int(seed))
    params = list(model.det_head.parameters())
    if train_stem:
        params += list(model.scene.stem.parameters())
    opt = torch.optim.Adam(params, lr=float(lr))
    rng = np.random.default_rng(int(seed))
    history: list[float] = []
    model.det_head.train()
    for _ in range(int(steps)):
        pick = rng.integers(0, len(samples), size=min(int(batch), len(samples)))
        imgs = torch.from_numpy(np.stack([samples[i][0] for i in pick]))
        h, w = imgs.shape[-2:]
        tgt = _collate([encode_targets(samples[i][1], h, w) for i in pick])
        pred = model.detect_features(imgs)
        loss = det_head_loss(pred, tgt)["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return history


# --------------------------------------------------------------------------
# Runtime validation and fallback (fail closed to the old yolox_nano path)
# --------------------------------------------------------------------------

MIN_CONF = 0.3
OLD_PATH = "yolox_nano"


def _batch_of(pred: Any) -> int:
    try:
        return int(pred["heatmap"].shape[0])
    except Exception:  # noqa: BLE001
        return 1


def _tensor_problem(name: str, value: Any) -> str | None:
    import torch

    if value is None:
        return f"{name} is None"
    if not torch.is_tensor(value):
        try:
            arr = np.asarray(value)
        except Exception:  # noqa: BLE001
            return f"{name} is not a tensor"
        if arr.dtype.kind == "c":
            return f"{name} is complex"
        if arr.dtype.kind != "f":
            return f"{name} is not floating point"
        if arr.size == 0:
            return f"{name} is empty"
        if not bool(np.isfinite(arr).all()):
            return f"{name} has NaN or inf"
        return None
    if value.is_complex():
        return f"{name} is complex"
    if not value.is_floating_point():
        return f"{name} is not floating point"
    if value.numel() == 0:
        return f"{name} is empty"
    if not bool(torch.isfinite(value).all()):
        return f"{name} has NaN or inf"
    return None


def head_output_problem(pred: Any) -> str | None:
    """None when the head output is usable, else a short reason.

    Rejects: not a mapping, a missing key, empty, NaN/inf, non-float, complex,
    heatmap probability outside [0, 1], negative size or range, offset outside
    [0, 1], mismatched shapes.
    """
    import torch

    if not isinstance(pred, Mapping):
        return "output is not a mapping"
    for key in OUTPUT_KEYS:
        if key not in pred:
            return f"missing {key}"
        why = _tensor_problem(key, pred[key])
        if why is not None:
            return why
    tensors = {k: (pred[k] if torch.is_tensor(pred[k]) else torch.as_tensor(np.asarray(pred[k]))) for k in OUTPUT_KEYS}
    shapes = {k: tuple(v.shape) for k, v in tensors.items()}
    if any(len(s) != 4 for s in shapes.values()):
        return "outputs must be (B, C, H, W)"
    b, h, w = shapes["heatmap"][0], shapes["heatmap"][2], shapes["heatmap"][3]
    if shapes["heatmap"][1] != len(DET_CLASSES):
        return "heatmap class count"
    if shapes["size"] != (b, 2, h, w) or shapes["offset"] != (b, 2, h, w) or shapes["range"] != (b, 1, h, w):
        return "output shapes disagree"
    prob = torch.sigmoid(tensors["heatmap"].float())
    if bool(((prob < 0.0) | (prob > 1.0)).any()):
        return "heatmap outside [0, 1]"
    if bool((tensors["size"] < 0).any()):
        return "negative size"
    if bool((tensors["range"] < 0).any()):
        return "negative range"
    off = tensors["offset"]
    if bool(((off < 0.0) | (off > 1.0)).any()):
        return "offset outside [0, 1]"
    return None


def detect_with_fallback(
    model: "DetHeadModel",
    main_image: Any,
    fallback: Any,
    *,
    min_conf: float = MIN_CONF,
) -> dict[str, Any]:
    """Head detections when the flag is on and the output is valid, else the old path.

    fallback() is the old yolox_nano detector call. It runs when the flag is
    off, when the head raises, or when its output is rejected. A valid output
    with no peak at or above min_conf is a valid empty result, not a fallback.
    """
    if not getattr(model, "enabled", False) or getattr(model, "det_head", None) is None:
        return {"source": OLD_PATH, "detections": fallback(), "reason": "flag off"}
    try:
        pred = model.detect_features(main_image)
    except Exception as exc:  # noqa: BLE001
        return {"source": OLD_PATH, "detections": fallback(), "reason": f"head raised {type(exc).__name__}"}
    why = head_output_problem(pred)
    if why is not None:
        return {"source": OLD_PATH, "detections": fallback(), "reason": why}
    dets = decode_detections(pred, thresh=float(min_conf))
    return {"source": "det_head", "detections": dets, "reason": None}


# --------------------------------------------------------------------------
# Warm start from an older checkpoint
# --------------------------------------------------------------------------


def warm_start_det_head(model: "DetHeadModel", weights: Mapping[str, Any]) -> dict[str, Any]:
    """Load an older SceneNet checkpoint into a flag-on DetHeadModel.

    Every non-head key of the model must be in the checkpoint, else KeyError.
    Head keys (det_head.*) may be missing and keep their init. Unexpected keys
    raise KeyError. Returns counts: copied, expected, missing_optional.
    """
    import torch

    current = model.state_dict()
    extra = [k for k in weights if k not in current]
    if extra:
        raise KeyError(f"warm-start checkpoint has unexpected key {extra[0]}")
    missing = [k for k in current if k not in weights]
    missing_required = [k for k in missing if not k.startswith(HEAD_PREFIX)]
    if missing_required:
        raise KeyError(f"warm-start checkpoint is missing required key {missing_required[0]}")
    expected = [k for k in current if k in weights]
    copied = 0
    new_scene = {}
    new_head = {}
    for k in expected:
        ref = current[k]
        val = weights[k]
        t = val.detach() if torch.is_tensor(val) else torch.as_tensor(np.asarray(val))
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"warm-start shape mismatch for {k}: {tuple(t.shape)} != {tuple(ref.shape)}")
        t = t.to(dtype=ref.dtype, device=ref.device).clone()
        if k.startswith(HEAD_PREFIX):
            new_head[k[len(HEAD_PREFIX):]] = t
        else:
            new_scene[k] = t
        copied += 1
    model.scene.load_state_dict(new_scene, strict=True)
    if new_head and model.det_head is not None:
        model.det_head.load_state_dict(new_head, strict=False)
    return {
        "copied": copied,
        "expected": len(expected),
        "missing_optional": sorted(missing),
    }


# --------------------------------------------------------------------------
# Strict JSON and atomic output
# --------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Non-finite floats become None (null); numpy scalars become Python scalars."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, complex):
        return None
    return value


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(_json_safe(obj), allow_nan=False, sort_keys=True)


def write_json_atomic(path: Any, obj: Any) -> Path:
    """Write strict JSON to a temp file in the same folder, then os.replace."""
    import os
    import tempfile

    text = strict_json_dumps(obj)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name + ".", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return dest


# --------------------------------------------------------------------------
# Eval clip allowlist
# --------------------------------------------------------------------------

EVAL_CLIP_ALLOWLIST: tuple[str, ...] = ("clip015", "clip_003", "clip_005_rain_italy")


def eval_clip_allowed(clip: Any) -> bool:
    """True only when the clip directory's own name is on the allowlist (case-insensitive).

    The name is the last path component after dropping trailing separators.
    '..' components are rejected. A symlink is judged by the name it resolves
    to as well, so a link named clip015 that points at another clip is rejected.
    Inner folders such as raw or raw/main are not clip names and are rejected.
    """
    import os

    if clip is None:
        return False
    text = os.fspath(clip) if isinstance(clip, (str, os.PathLike)) else None
    if not isinstance(text, str) or not text.strip():
        return False
    parts = [p for p in text.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return False
    name = parts[-1].casefold()
    allowed = {a.casefold() for a in EVAL_CLIP_ALLOWLIST}
    if name not in allowed:
        return False
    try:
        real = os.path.realpath(text)
    except (OSError, ValueError):
        return False
    real_parts = [p for p in real.replace("\\", "/").split("/") if p not in ("", ".")]
    if not real_parts or real_parts[-1].casefold() not in allowed:
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Eval clip selection CLI: det_head CLIP [CLIP ...].

    Exit 2 with no args. Exit 1 when any clip is rejected (including when all
    are). Exit 0 only when every given clip is allowed.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: det_head CLIP [CLIP ...] (allowed: " + ", ".join(EVAL_CLIP_ALLOWLIST) + ")")
        return 2
    rejected = 0
    for clip in args:
        ok = eval_clip_allowed(clip)
        if not ok:
            rejected += 1
        print(("ACCEPT " if ok else "REJECT ") + str(clip))
    if rejected:
        print(f"rejected {rejected} of {len(args)} clips")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
