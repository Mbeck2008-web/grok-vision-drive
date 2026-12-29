"""B36 LaneDrivableHead: lightweight FPN lane + drivable-area head on SceneNet.SharedStem.

One shared encoder rule: this head attaches directly to SceneNet.SharedStem's
feature pyramid (stride 16 -> 8 -> 4 via stem_pyramid) with zero extra
backbone FLOPs and never instantiates a standalone backbone.

Architecture (P24 recipe, ~46.1 KB FP32 / 11,811 params on full 32..128 stem):
  - Top-down bilinear FPN: lat4(c4->32), lat3(c3->32), lat2(c2->32) -> (48, 64)
  - Depthwise-separable 3x3 + 1x1 refine + GroupNorm(8, 32) + ReLU -> 3 logits
    (ch0 = drivable_area, ch1 = lane_left, ch2 = lane_right).

Opt-in only (default OFF). Not exported to default ONNX outputs in PR1.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

LANE_DRIV_H = 48
LANE_DRIV_W = 64
DECODER_WIDTH = 32
OUT_CHANNELS = 3
ARCH_TOKEN = f":lane_drivable={LANE_DRIV_H}x{LANE_DRIV_W}x{OUT_CHANNELS}"
HEAD_PREFIX = "lane_drivable_head."

LANE_PAINT_POS_WEIGHT = 6.0
LANE_PAINT_LOSS_WEIGHT = 0.5
KENDALL_LOG_VAR_MIN = -4.0
KENDALL_LOG_VAR_MAX = 4.0

CHASE_CAM_META_DIRS = ("raw/chase", "raw/chase_depth", "raw/chase_sem")

__all__ = [
    "ARCH_TOKEN",
    "CHASE_CAM_META_DIRS",
    "DECODER_WIDTH",
    "HEAD_PREFIX",
    "KENDALL_LOG_VAR_MAX",
    "KENDALL_LOG_VAR_MIN",
    "LANE_DRIV_H",
    "LANE_DRIV_W",
    "LANE_PAINT_LOSS_WEIGHT",
    "LANE_PAINT_POS_WEIGHT",
    "OUT_CHANNELS",
    "KendallMultiTaskLoss",
    "build_lane_drivable_head",
    "check_chase_cam_clip",
    "decode_lane_drivable_to_result",
    "default_d_ground",
    "empty_targets",
    "lane_drivable_loss",
    "load_stem_warm_start",
    "nontraj_lane_drivable_targets",
]


def empty_targets() -> dict[str, Any]:
    """All-masked targets (nothing is invented when no supervision exists)."""
    import numpy as np

    z = np.zeros((LANE_DRIV_H, LANE_DRIV_W), dtype=np.float32)
    return {
        "lane_drivable": z.copy(),
        "lane_drivable_valid": z.copy(),
        "lane_left": z.copy(),
        "lane_right": z.copy(),
        "lane_boundary_valid": z.copy(),
    }


def build_lane_drivable_head(
    stem_channels: tuple[int, ...],
    *,
    width: int = DECODER_WIDTH,
    out_hw: tuple[int, int] = (LANE_DRIV_H, LANE_DRIV_W),
    out_ch: int = OUT_CHANNELS,
) -> Any:
    """Top-down FPN decoder off SharedStem pyramid (c2, c3, c4) -> (B, out_ch, 48, 64)."""
    import torch.nn as nn
    import torch.nn.functional as functional

    chans = tuple(int(c) for c in stem_channels)
    if len(chans) < 3:
        raise ValueError(f"lane_drivable needs >= 3 stem stages, got {chans}")
    c2_ch, c3_ch, c4_ch = chans[-3], chans[-2], chans[-1]
    w = int(width)
    gn_groups = 8 if w % 8 == 0 else (4 if w % 4 == 0 else 1)

    class LaneDrivableHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.out_hw = (int(out_hw[0]), int(out_hw[1]))
            self.out_ch = int(out_ch)
            self.lat4 = nn.Conv2d(c4_ch, w, kernel_size=1)
            self.lat3 = nn.Conv2d(c3_ch, w, kernel_size=1)
            self.lat2 = nn.Conv2d(c2_ch, w, kernel_size=1)
            self.refine = nn.Sequential(
                nn.Conv2d(w, w, kernel_size=3, padding=1, groups=w, bias=False),
                nn.Conv2d(w, w, kernel_size=1, bias=False),
                nn.GroupNorm(gn_groups, w),
                nn.ReLU(inplace=False),
                nn.Conv2d(w, self.out_ch, kernel_size=1, bias=True),
            )

        def forward(self, pyramid: list[Any]) -> Any:
            if len(pyramid) < 3:
                raise ValueError(f"lane_drivable pyramid needs >= 3 feature maps, got {len(pyramid)}")
            c2, c3, c4 = pyramid[-3], pyramid[-2], pyramid[-1]
            p = self.lat4(c4)
            p = functional.interpolate(p, size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat3(c3)
            p = functional.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(c2)
            if tuple(p.shape[-2:]) != self.out_hw:
                p = functional.interpolate(p, size=self.out_hw, mode="bilinear", align_corners=False)
            return self.refine(p)

    return LaneDrivableHead()


def _as_nchw(logits: Any) -> Any:
    if logits.dim() == 3:
        return logits.unsqueeze(0)
    if logits.dim() != 4:
        raise ValueError(f"lane_drivable logits must be (B,C,H,W) or (C,H,W), got {tuple(logits.shape)}")
    return logits


def _as_nhw(t: Any) -> Any:
    if t.dim() >= 3 and t.shape[-3] == 1:
        t = t.squeeze(-3)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.dim() != 3:
        raise ValueError(f"lane_drivable target must be (B,H,W) or (H,W), got {tuple(t.shape)}")
    return t


def lane_drivable_loss(
    logits: Any,
    target: Mapping[str, Any],
    *,
    pos_weight: float = LANE_PAINT_POS_WEIGHT,
    boundary_weight: float = LANE_PAINT_LOSS_WEIGHT,
) -> dict[str, Any]:
    """Masked BCE + Dice on drivable area + weighted BCE on lane_left/lane_right."""
    import torch
    import torch.nn.functional as functional

    for name, value in (("pos_weight", pos_weight), ("boundary_weight", boundary_weight)):
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"lane_drivable {name} must be finite and >= 0, got {value}")

    pred = _as_nchw(logits)
    if pred.shape[1] < 1:
        raise ValueError(f"lane_drivable logits need >= 1 channel, got {tuple(pred.shape)}")
    if not bool(torch.isfinite(pred).all()):
        raise ValueError("lane_drivable logits contain non-finite values")

    b, c, h, w = pred.shape
    driv_logit = pred[:, 0]
    g_driv = _as_nhw(torch.as_tensor(target["lane_drivable"], device=pred.device, dtype=pred.dtype))
    m_driv = _as_nhw(torch.as_tensor(target["lane_drivable_valid"], device=pred.device, dtype=pred.dtype))
    for name, t in (("lane_drivable", g_driv), ("lane_drivable_valid", m_driv)):
        if tuple(t.shape) != (b, h, w):
            raise ValueError(f"lane_drivable {name} shape {tuple(t.shape)} != pred {(b, h, w)}")

    if not bool(torch.isfinite(g_driv).all()):
        raise ValueError("lane_drivable target contains non-finite values")
    if not bool(torch.isfinite(m_driv).all()):
        raise ValueError("lane_drivable_valid mask contains non-finite values")
    if not bool(((g_driv >= 0.0) & (g_driv <= 1.0)).all()):
        raise ValueError("lane_drivable target values must be in [0, 1]")

    zero = pred.sum() * 0.0
    driv_bce = zero
    driv_dice = zero
    if bool((m_driv > 0.5).any()):
        bce_map = functional.binary_cross_entropy_with_logits(driv_logit, g_driv, reduction="none")
        driv_bce = (bce_map * m_driv).sum() / m_driv.sum().clamp(min=1.0)
        probs = torch.sigmoid(driv_logit) * m_driv
        gt_m = g_driv * m_driv
        inter = (probs * gt_m).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + gt_m.sum(dim=(1, 2)) + 1.0
        driv_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()

    bound_bce = zero
    if c >= 3 and "lane_left" in target and "lane_right" in target and "lane_boundary_valid" in target:
        g_left = _as_nhw(torch.as_tensor(target["lane_left"], device=pred.device, dtype=pred.dtype))
        g_right = _as_nhw(torch.as_tensor(target["lane_right"], device=pred.device, dtype=pred.dtype))
        m_bnd = _as_nhw(torch.as_tensor(target["lane_boundary_valid"], device=pred.device, dtype=pred.dtype))
        for name, t in (("lane_left", g_left), ("lane_right", g_right), ("lane_boundary_valid", m_bnd)):
            if tuple(t.shape) != (b, h, w):
                raise ValueError(f"lane_drivable {name} shape {tuple(t.shape)} != pred {(b, h, w)}")
        for name, t in (("lane_left", g_left), ("lane_right", g_right), ("lane_boundary_valid", m_bnd)):
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"lane_drivable {name} contains non-finite values")
        # Left and right boundary targets are binary/probability masks for BCE.
        for name, t in (("lane_left", g_left), ("lane_right", g_right)):
            if not bool(((t >= 0.0) & (t <= 1.0)).all()):
                raise ValueError(f"lane_drivable {name} target values must be in [0, 1]")
        if bool((m_bnd > 0.5).any()):
            pw = torch.tensor(float(pos_weight), device=pred.device, dtype=pred.dtype)
            l_bce = functional.binary_cross_entropy_with_logits(pred[:, 1], g_left, pos_weight=pw, reduction="none")
            r_bce = functional.binary_cross_entropy_with_logits(pred[:, 2], g_right, pos_weight=pw, reduction="none")
            denom_b = m_bnd.sum().clamp(min=1.0)
            bound_bce = float(boundary_weight) * 0.5 * ((l_bce * m_bnd).sum() + (r_bce * m_bnd).sum()) / denom_b

    total = driv_bce + driv_dice + bound_bce
    return {
        "total": total,
        "drivable_bce": driv_bce,
        "drivable_dice": driv_dice,
        "boundary_bce": bound_bce,
    }


try:
    import torch as _torch
    import torch.nn as _nn
except ImportError:  # pragma: no cover
    _torch = None
    _nn = None


if _nn is not None:

    class KendallMultiTaskLoss(_nn.Module):
        """Homoscedastic uncertainty weighting (Kendall et al., CVPR 2018)."""

        def __init__(self) -> None:
            super().__init__()
            self.log_var_depth = _nn.Parameter(_torch.zeros(1))
            self.log_var_lane = _nn.Parameter(_torch.zeros(1))

        def forward(self, l_lane: Any, l_depth: Any | None = None) -> Any:
            sl = self.log_var_lane.clamp(KENDALL_LOG_VAR_MIN, KENDALL_LOG_VAR_MAX)
            total = 0.5 * _torch.exp(-sl) * l_lane + 0.5 * sl
            if l_depth is not None:
                sd = self.log_var_depth.clamp(KENDALL_LOG_VAR_MIN, KENDALL_LOG_VAR_MAX)
                total = total + 0.5 * _torch.exp(-sd) * l_depth + 0.5 * sd
            return total.squeeze()

else:

    class KendallMultiTaskLoss:  # type: ignore[no-redef]
        def __init__(self) -> None:
            raise ImportError("PyTorch is required for KendallMultiTaskLoss")


def default_d_ground(
    h: int = LANE_DRIV_H,
    w: int = LANE_DRIV_W,
    *,
    cam_height_m: float = 1.35,
    vfov_deg: float = 52.0,
    horizon_frac: float = 0.42,
) -> Any:
    """Analytic pinhole flat-ground distance grid (metres) for a (48, 64) grid."""
    import numpy as np

    fy = (0.5 * h) / math.tan(math.radians(0.5 * vfov_deg))
    v0 = float(horizon_frac) * h
    vs = np.arange(h, dtype=np.float32) + 0.5
    dv = np.maximum(vs - v0, 0.25)
    y_m = np.where(vs > v0, cam_height_m * fy / dv, 80.0).astype(np.float32)
    y_m = np.clip(y_m, 1.0, 80.0)
    return np.repeat(y_m[:, None], w, axis=1)


def nontraj_lane_drivable_targets(
    bgr: Any,
    *,
    d_gt: Any | None = None,
    d_ground: Any | None = None,
) -> dict[str, Any]:
    """Non-trajectory pseudo-labels (appearance + optional GT planar depth).

    Zero ego future trajectory is used. Masks outer 4 px ROI border against #467.
    """
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)

    seed = lab[int(0.78 * h) : int(0.94 * h), int(0.38 * w) : int(0.62 * w)]
    seed_med = np.median(seed.reshape(-1, 3), axis=0)
    de = np.linalg.norm(lab - seed_med[None, None, :], axis=2)

    driv = np.zeros((h, w), dtype=np.uint8)
    cand = (de < 22.0) & (hsv[:, :, 1] < 55)
    cand[: int(0.42 * h), :] = False
    _num, labels = cv2.connectedComponents(cand.astype(np.uint8))
    seed_lbls = set(np.unique(labels[int(0.80 * h) : int(0.95 * h), int(0.38 * w) : int(0.62 * w)])) - {0}
    for sl in seed_lbls:
        driv[labels == sl] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    driv = cv2.morphologyEx(driv, cv2.MORPH_CLOSE, k)

    driv_dil = cv2.dilate(driv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    white_m = (hls[:, :, 1] > 185) & (hls[:, :, 2] < 45)
    yellow_m = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 120)
    paint = ((white_m | yellow_m) & (driv_dil > 0)).astype(np.uint8)
    paint[: int(0.42 * h), :] = 0
    paint[:4, :] = 0
    paint[-4:, :] = 0
    paint[:, :4] = 0
    paint[:, -4:] = 0

    driv_48 = (cv2.resize(driv, (LANE_DRIV_W, LANE_DRIV_H), interpolation=cv2.INTER_AREA) > 0.35).astype(np.float32)
    paint_48 = (cv2.resize(paint.astype(np.float32), (LANE_DRIV_W, LANE_DRIV_H), interpolation=cv2.INTER_AREA) > 0.08).astype(np.float32)

    if d_gt is not None and d_ground is not None:
        valid_g = (d_gt >= 1.0) & (d_gt <= 40.0)
        planar = valid_g & ((np.abs(d_gt - d_ground) / np.maximum(d_ground, 1.0)) < 0.18)
        driv_48 = np.maximum(driv_48, planar.astype(np.float32) * (d_ground <= 30.0).astype(np.float32))

    left_48 = np.zeros_like(paint_48)
    right_48 = np.zeros_like(paint_48)
    mid_u = LANE_DRIV_W // 2
    left_48[:, :mid_u] = paint_48[:, :mid_u]
    right_48[:, mid_u:] = paint_48[:, mid_u:]
    ones = np.ones((LANE_DRIV_H, LANE_DRIV_W), dtype=np.float32)
    return {
        "lane_drivable": driv_48,
        "lane_drivable_valid": ones.copy(),
        "lane_left": left_48,
        "lane_right": right_48,
        "lane_boundary_valid": ones.copy(),
    }


CHASE_CAM_META_FILES = (
    "clip_tags.json", "collect.json", "meta.json", "metadata.json",
    "clip.json", "clip_meta.json", "clip_metadata.json",
)
_CHASE_CLIP_ID = re.compile(r"clip_?000(?:$|[^0-9].*)", re.IGNORECASE)
_CLIP_ID_KEYS = {
    "clip", "clip_id", "clip_name", "clip_dir", "clip_path",
    "source_clip", "source_clip_id", "source_clip_name", "source_dir", "source_path",
    "original_clip", "original_clip_id", "original_clip_name", "original_dir", "original_path",
}
_CAMERA_VIEW_KEYS = {
    "camera", "camera_type", "camera_mode", "camera_view",
    "view", "view_type", "main_camera", "main_camera_type", "primary_camera",
}
_CHASE_VIEWS = {"chase", "chase_cam", "chase-cam", "chase_camera", "chasecam", "third_person", "third-person"}


def _is_known_chase_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return any(_CHASE_CLIP_ID.fullmatch(part) is not None for part in re.split(r"[/\\]+", value))


def _dir_entries(path: Path) -> list[Path]:
    try:
        return list(path.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []


def _metadata_is_chase(data: Any) -> bool:
    if isinstance(data, list):
        return any(_metadata_is_chase(item) for item in data)
    if not isinstance(data, dict):
        return False
    for key, value in data.items():
        k = str(key).casefold()
        if k in _CLIP_ID_KEYS and _is_known_chase_id(value):
            return True
        if k in _CAMERA_VIEW_KEYS and isinstance(value, str) and value.strip().casefold() in _CHASE_VIEWS:
            return True
        if k in {"is_chase_cam", "main_is_chase_cam"}:
            if isinstance(value, str):
                if value.strip().casefold() not in {"", "false", "0", "no", "off"}:
                    return True
            elif value:
                return True
        if k == "argv" and isinstance(value, list):
            # --chase-cam only records an additional camera and is also used by dashcam clips.
            for i, arg in enumerate(value):
                if not isinstance(arg, str):
                    continue
                if arg == "--out" and i + 1 < len(value) and _is_known_chase_id(value[i + 1]):
                    return True
                if arg.startswith("--out=") and _is_known_chase_id(arg[len("--out="):]):
                    return True
        if isinstance(value, (dict, list)) and _metadata_is_chase(value):
            return True
    return False


def _chase_identity_or_metadata(cdir: Path) -> bool:
    lexical = cdir.absolute()
    resolved = cdir.resolve()
    if any(_is_known_chase_id(part) for path in (lexical, resolved) for part in path.parts):
        return True

    roots: list[Path] = []
    for path in (cdir, lexical, resolved):
        cur = path
        while True:
            if cur not in roots:
                roots.append(cur)
            name = cur.name.casefold()
            parent = cur.parent.name.casefold()
            internal = (
                name == "raw"
                or parent == "raw"
                or name in {"main", "chase", "chase_depth", "chase_sem"}
                or (name.isdigit() and cur.parent.parent.name.casefold() == "raw")
            )
            if not internal or cur.parent == cur:
                break
            cur = cur.parent

    markers = {d.split("/", 1)[1].casefold() for d in CHASE_CAM_META_DIRS}
    for base in roots:
        entries = _dir_entries(base)
        raw_dirs = [e for e in entries if e.name.casefold() == "raw"]
        if base.name.casefold() == "raw":
            raw_dirs.append(base)
        for raw in raw_dirs:
            # Any filesystem entry with a chase-camera marker is enough to reject.
            if any(e.name.casefold() in markers for e in _dir_entries(raw)):
                return True
        for entry in entries:
            if entry.name.casefold() in CHASE_CAM_META_FILES:
                try:
                    data = json.loads(entry.read_text(encoding="utf-8-sig"))
                except (OSError, UnicodeError, ValueError):
                    # Unreadable collector metadata cannot establish that this is dashcam data.
                    return True
                if _metadata_is_chase(data):
                    return True
    return False


def check_chase_cam_clip(clip_dir: Path | str) -> dict[str, Any]:
    """Reject third-person chase-cam clips (e.g. clip_000) via clip identity, metadata + visual ROI."""
    cdir = Path(clip_dir)
    meta_hit = _chase_identity_or_metadata(cdir)
    vis_hit = False
    vis_frac = 0.0
    med_chroma = 0.0

    img_paths = sorted(cdir.rglob("main/000/*.png")) or sorted(cdir.rglob("main/*.png"))
    if img_paths and not meta_hit:
        try:
            import cv2
            import numpy as np

            sample = img_paths[:: max(1, len(img_paths) // 20)]
            hits = 0
            fracs: list[float] = []
            for p in sample:
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                h, w = im.shape[:2]
                patch = im[int(0.52 * h) : int(0.85 * h), int(0.36 * w) : int(0.64 * w)]
                if patch.size == 0:
                    continue
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                cf = float((hsv[:, :, 1] > 55).mean())
                fracs.append(cf)
                if cf > 0.08:
                    hits += 1
            if fracs:
                vis_frac = hits / len(fracs)
                med_chroma = float(np.median(fracs))
                vis_hit = vis_frac >= 0.50
        except ImportError:
            pass

    return {
        "clip": cdir.name,
        "meta_reject": bool(meta_hit),
        "visual_reject": bool(vis_hit),
        "visual_hit_frame_frac": round(float(vis_frac), 4),
        "visual_median_chroma_frac": round(float(med_chroma), 4),
        "rejected": bool(meta_hit or vis_hit),
    }


def decode_lane_drivable_to_result(
    driv_prob: Any,
    *,
    d_ground: Any | None = None,
    prob_thresh: float = 0.50,
    min_row_width_px: int = 4,
    min_valid_rows: int = 4,
    corridor_half_width_m: float = 1.85,
    f_u: float = 45.7,
) -> Any:
    """Project (48, 64) drivable probability map to untouched LaneResult(conf, lanes_bev, curvature)."""
    import numpy as np

    from python.perception.lanes import LaneResult

    original = np.asarray(driv_prob)
    if original.ndim != 2 or original.shape != (LANE_DRIV_H, LANE_DRIV_W):
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)
    # Probabilities must be real floating-point values in [0, 1]; check before casting.
    if original.dtype.kind != "f":
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)
    if not bool(np.isfinite(original).all()) or bool(((original < 0.0) | (original > 1.0)).any()):
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)
    arr = np.asarray(original, dtype=np.float32)

    dg = default_d_ground() if d_ground is None else np.asarray(d_ground, dtype=np.float32)
    if dg.shape != (LANE_DRIV_H, LANE_DRIV_W) or not bool(np.isfinite(dg).all()):
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)

    left_pts: list[dict[str, float]] = []
    right_pts: list[dict[str, float]] = []
    row_confs: list[float] = []
    mid_col = LANE_DRIV_W // 2

    for v in range(LANE_DRIV_H - 3, 21, -2):
        y_m = float(dg[v, mid_col])
        if not math.isfinite(y_m) or y_m < 3.0 or y_m > 22.0:
            continue
        xs = np.where(arr[v] >= float(prob_thresh))[0]
        if len(xs) < int(min_row_width_px):
            continue
        splits = np.where(np.diff(xs) > 1)[0] + 1
        segs = np.split(xs, splits)
        best_seg = min(segs, key=lambda s: abs(0.5 * (float(s[0]) + float(s[-1])) - mid_col) - 0.15 * len(s))
        if len(best_seg) < int(min_row_width_px):
            continue
        u_mid = 0.5 * (float(best_seg[0]) + float(best_seg[-1]))
        x_center_m = (u_mid - float(mid_col)) * y_m / float(f_u)
        x_l = x_center_m - float(corridor_half_width_m)
        x_r = x_center_m + float(corridor_half_width_m)
        if not (math.isfinite(x_l) and math.isfinite(x_r)):
            continue
        left_pts.append({"x": round(x_l, 3), "y": round(y_m, 3)})
        right_pts.append({"x": round(x_r, 3), "y": round(y_m, 3)})
        row_confs.append(float(arr[v, best_seg].mean()))

    if len(left_pts) < int(min_valid_rows):
        return LaneResult(conf=0.0, lanes_bev=[], curvature=0.0)

    conf = float(np.clip(float(np.mean(row_confs)), 0.0, 1.0))
    ys = np.array([p["y"] for p in left_pts], dtype=np.float64)
    xc = np.array([0.5 * (l["x"] + r["x"]) for l, r in zip(left_pts, right_pts)], dtype=np.float64)
    if len(ys) >= 5 and float(np.ptp(ys)) > 1e-3:
        curv = float(2.0 * np.polyfit(ys, xc, 2)[0])
        if not math.isfinite(curv):
            curv = 0.0
    else:
        curv = 0.0
    curv = float(np.clip(curv, -0.15, 0.15))
    return LaneResult(conf=conf, lanes_bev=[left_pts, right_pts], curvature=curv)


def load_stem_warm_start(net: Any, weights: Mapping[str, Any]) -> dict[str, Any]:
    """Warm-start a lane_drivable=True SceneNet from an older checkpoint without the head.

    Copies every matching tensor (stem + existing heads). Refuses any unexpected
    extra key or missing non-optional key so mismatches are never silently swallowed.
    """
    import numpy as np
    import torch

    current = net.state_dict()
    extra = [k for k in weights if k not in current]
    if extra:
        raise KeyError(f"warm-start checkpoint has unexpected key {extra[0]}")
    missing = [k for k in current if k not in weights]
    missing_required = [k for k in missing if not k.startswith(HEAD_PREFIX)]
    if missing_required:
        raise KeyError(f"warm-start checkpoint is missing required key {missing_required[0]}")
    mapped = {}
    for k, ref in current.items():
        if k in weights:
            val = weights[k]
            arr = val.detach().cpu().numpy() if torch.is_tensor(val) else np.array(val, copy=True)
            if tuple(arr.shape) != tuple(ref.shape):
                raise ValueError(f"warm-start shape mismatch for {k}: {tuple(arr.shape)} != {tuple(ref.shape)}")
            mapped[k] = torch.tensor(arr, dtype=ref.dtype, device=ref.device)
        else:
            mapped[k] = ref
    net.load_state_dict(mapped)
    return {
        "loaded": len(weights),
        "missing_optional": sorted(missing),
    }
