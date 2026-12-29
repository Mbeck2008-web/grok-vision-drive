"""Higher-resolution depth for Reality View: a light FPN decoder off the SharedStem.

Trainer 2.0 add-on (Michael 2026-11-26 12:50 AM): replace the 12x16
``aux_depth`` grid with a ``DEPTH_HI_H x DEPTH_HI_W`` (48x64) map from a small
top-down decoder over the main-sector stem pyramid (stride 16 -> 8 -> 4), plus
a sky/far class. Opt-in: ``train_scene --aux-depth --heads ...,depth_hires``.

* Supervision is BeamNG ``main_depth`` (uint16 planar-z cm), **training labels
  only**. Runtime stays camera-only: the head reads only the camera stem map.
* Depth cells: area mean of the valid metres (``0 < cm < FAR_CLASS_M``); a cell
  is valid when >= half its pixels are valid near depth. Far cells (sky / far
  plane / clamp): >= half the pixels at or past ``FAR_CLASS_M`` (250 m; main
  far plane is 300 m). Far cells get no metric target; the far logit learns them.
* Loss: smooth-L1 on log metres over valid cells + ``FAR_LOSS_WEIGHT`` x BCE on
  the far logit over cells that are mostly valid-or-far. ``FAR_CLASS_M``,
  ``FAR_LOSS_WEIGHT`` and the decoder width are spec proposals.

Not exported to ONNX in this PR (like the 12x16 head); the live Reality View
path picks it up in its own PR. ``scripts/bench_depth_hires.py`` measures the
decoder's CPU ms and parameter / activation memory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEPTH_HI_H = 48
DEPTH_HI_W = 64
FAR_CLASS_M = 250.0
MIN_DEPTH_M = 0.1
FAR_LOSS_WEIGHT = 0.5
DECODER_WIDTH = 32
ARCH_TOKEN = f":depth_hi={DEPTH_HI_H}x{DEPTH_HI_W}"
HEAD_PREFIX = "depth_hires_head."
# Full-HD main depth and larger take the in-place target path (see depth_hires_targets).
_INPLACE_MIN_PIXELS = 1920 * 1080

__all__ = [
    "ARCH_TOKEN",
    "DECODER_WIDTH",
    "DEPTH_HI_H",
    "DEPTH_HI_W",
    "FAR_CLASS_M",
    "FAR_LOSS_WEIGHT",
    "HEAD_PREFIX",
    "MIN_DEPTH_M",
    "build_depth_hires_head",
    "ground_plane_prior",
    "depth_hires_loss",
    "depth_hires_targets",
    "empty_targets",
    "stem_pyramid",
]


def empty_targets() -> dict[str, np.ndarray]:
    """All-masked targets (no file: nothing is invented)."""
    z = np.zeros((DEPTH_HI_H, DEPTH_HI_W), np.float32)
    return {"depth_m": z.copy(), "depth_valid": z.copy(), "far": z.copy(), "far_valid": z.copy()}


def depth_hires_targets(depth_cm: np.ndarray) -> dict[str, np.ndarray]:
    """``DEPTH_HI_H x DEPTH_HI_W`` metres, valid mask, far label and far mask from uint16 cm."""
    import cv2

    if depth_cm.ndim != 2 or depth_cm.dtype != np.uint16:
        raise ValueError(f"depth must be uint16 HxW cm, got {depth_cm.dtype} {getattr(depth_cm, 'shape', None)}")
    if depth_cm.size >= _INPLACE_MIN_PIXELS:
        # Same values as ``cm = depth_cm.astype(np.float32)`` followed by the float
        # compares: every uint16 value is exact in float32, so comparing the uint16
        # cm directly gives the same masks. ``metres`` reuses the one float32 copy
        # in place (scale, then zero the invalid pixels) instead of building
        # ``cm / 100.0`` and ``np.where`` temporaries. Below the threshold the
        # in-place form measured slower, so smaller maps keep the original path.
        far_b = depth_cm >= FAR_CLASS_M * 100.0
        near_b = (depth_cm > 0) & ~far_b
        far_px = far_b.astype(np.float32)
        near_px = near_b.astype(np.float32)
        metres = depth_cm.astype(np.float32)
        metres /= 100.0
        metres[~near_b] = 0.0
    else:
        cm = depth_cm.astype(np.float32)
        far_px = (cm >= FAR_CLASS_M * 100.0).astype(np.float32)
        near_px = ((cm > 0.0) & (far_px < 0.5)).astype(np.float32)
        metres = np.where(near_px > 0.5, cm / 100.0, 0.0).astype(np.float32)
    size = (DEPTH_HI_W, DEPTH_HI_H)
    d = cv2.resize(metres, size, interpolation=cv2.INTER_AREA)
    v = cv2.resize(near_px, size, interpolation=cv2.INTER_AREA)
    f = cv2.resize(far_px, size, interpolation=cv2.INTER_AREA)
    mean = np.where(v > 1e-6, d / np.maximum(v, 1e-6), 0.0).astype(np.float32)
    far = (f >= 0.5).astype(np.float32)
    valid = ((v >= 0.5) & (far < 0.5)).astype(np.float32)
    far_valid = ((v + f) >= 0.5).astype(np.float32)
    return {"depth_m": mean, "depth_valid": valid, "far": far, "far_valid": far_valid}


def stem_pyramid(stem: Any, x: Any) -> list[Any]:
    """Every ReLU output of ``SharedStem.conv`` (strides 2, 4, 8, 16), same math as ``stem.features``."""
    import torch.nn as nn

    maps = []
    for layer in stem.conv:
        x = layer(x)
        if isinstance(layer, nn.ReLU):
            maps.append(x)
    return maps


# P18 PR1 (B24): ground-plane log-residual depth. Buffers come from the clip's
# cameras.json main camera; when uncalibrated, the nominal main camera is used.
NOMINAL_H_CAM_M = 1.26
NOMINAL_F_PX = 785.0
NOMINAL_PITCH_DEG = -6.0
NOMINAL_SIZE = (640, 480)  # (width, height)
GROUND_MIN_DOWN = 0.015  # rays closer to the horizon than this get the far value
GROUND_FAR_M = 80.0
GROUND_CLIP_M = (1.5, 80.0)
LOG_DG_CLIP_M = (0.5, 240.0)
GEOM_LOG_SCALE = 4.5
LOG_RESIDUAL_BOUND = 2.5
MAX_DEPTH_M = 245.0


def _nominal_main_camera() -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """(K, R_cam_from_ego, h_cam, width, height) of the nominal main camera (pitch -6 deg, yaw 0)."""
    pitch = np.deg2rad(NOMINAL_PITCH_DEG)
    fwd = np.array([0.0, np.cos(pitch), np.sin(pitch)])
    up = np.array([0.0, -np.sin(pitch), np.cos(pitch)])
    right = np.cross(fwd, up)
    rot = np.stack([right, -up, fwd], axis=0)
    w, h = NOMINAL_SIZE
    k = np.array([[NOMINAL_F_PX, 0.0, w / 2.0], [0.0, NOMINAL_F_PX, h / 2.0], [0.0, 0.0, 1.0]])
    return k, rot, NOMINAL_H_CAM_M, w, h


def _main_camera_model(cameras: Any) -> tuple[np.ndarray, np.ndarray, float, int, int] | None:
    """Parse the main camera of a cameras.json (path, clip dir, or parsed dict); None if unusable."""
    import json
    from pathlib import Path

    try:
        if isinstance(cameras, (str, Path)):
            path = Path(cameras)
            if path.is_dir():
                path = path / "cameras.json"
            cameras = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cameras, dict):
            return None
        main = next((c for c in cameras.get("cameras", []) if isinstance(c, dict) and c.get("id") == "main"), None)
        if main is None:
            return None
        k = np.asarray(main["intrinsics"]["K"], dtype=np.float64)
        pos = np.asarray(main["pos_m"], dtype=np.float64)
        fwd = np.asarray(main["direction"], dtype=np.float64)
        up = np.asarray(main["up"], dtype=np.float64)
        w, h = int(main["resolution"][0]), int(main["resolution"][1])
        if k.shape != (3, 3) or pos.shape != (3,) or fwd.shape != (3,) or up.shape != (3,) or w <= 0 or h <= 0:
            return None
        if not (np.isfinite(k).all() and np.isfinite(pos).all() and np.isfinite(fwd).all() and np.isfinite(up).all()):
            return None
        if k[0, 0] <= 0.0 or k[1, 1] <= 0.0 or np.linalg.norm(fwd) < 1e-9:
            return None
        fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-9:
            return None
        right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)
        rot = np.stack([right, -up, fwd], axis=0)  # rows: camera +x right, +y down, +z forward
        h_cam = float(pos[2])
        if not h_cam > 0.0:
            return None
        return k, rot, h_cam, w, h
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def ground_plane_prior(cameras: Any = None) -> np.ndarray:
    """Analytical pinhole ground-plane planar depth (48x64, float32) from cameras.json only (no GT).

    ``cameras`` is a cameras.json path, a clip directory, or the parsed dict. ``None`` or an
    unusable calibration falls back to the nominal main camera (h=1.26 m, f=785 px, pitch -6 deg).
    """
    model = _main_camera_model(cameras) if cameras is not None else None
    if model is None:
        model = _nominal_main_camera()
    k, rot, h_cam, w, h = model
    u = (np.arange(DEPTH_HI_W, dtype=np.float64) + 0.5) * (w / DEPTH_HI_W)
    v = (np.arange(DEPTH_HI_H, dtype=np.float64) + 0.5) * (h / DEPTH_HI_H)
    uu, vv = np.meshgrid(u, v)
    rays_c = np.einsum("ij,hwj->hwi", np.linalg.inv(k), np.stack([uu, vv, np.ones_like(uu)], axis=-1))
    rays_e = np.einsum("ij,hwj->hwi", rot.T, rays_c)
    down = -rays_e[..., 2]
    d_ground = np.where(down > GROUND_MIN_DOWN, h_cam / np.maximum(down, GROUND_MIN_DOWN), GROUND_FAR_M)
    return np.clip(d_ground, GROUND_CLIP_M[0], GROUND_CLIP_M[1]).astype(np.float32)


def build_depth_hires_head(
    stem_channels: tuple[int, ...],
    width: int = DECODER_WIDTH,
    *,
    cameras: Any = None,
    detach_stem: bool = True,
) -> Any:
    """Top-down FPN over the last three stem maps -> (metres, far logit) at 48x64.

    P18 PR1: the decoder sees 3 geometry channels ``(u_norm, v_norm, log(d_ground)/4.5)``
    and predicts a bounded log-residual around the ground-plane prior:
    ``depth_m = exp(clamp(log(d_ground) + 2.5 * tanh(delta), log(0.1), log(245)))``.
    ``self.out`` is zero-initialised, so an untrained head outputs the prior.
    ``detach_stem=True`` (default) stops depth gradients at the stem maps.
    """
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    chans = tuple(int(c) for c in stem_channels)
    if len(chans) < 3:
        raise ValueError(f"depth_hires needs >= 3 stem stages, got {chans}")
    d_ground = ground_plane_prior(cameras)

    class DepthHiresHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lat = nn.ModuleList([nn.Conv2d(c, int(width), kernel_size=1) for c in chans[-3:]])
            self.smooth = nn.Conv2d(int(width) + 3, int(width), kernel_size=3, padding=1)
            self.norm = nn.GroupNorm(4 if int(width) % 4 == 0 else 1, int(width))
            self.out = nn.Conv2d(int(width), 2, kernel_size=1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            self.detach_stem = bool(detach_stem)
            self.last_delta = None
            log_dg = np.log(np.clip(d_ground, LOG_DG_CLIP_M[0], LOG_DG_CLIP_M[1])).astype(np.float32)
            u_n = np.linspace(-1.0, 1.0, DEPTH_HI_W, dtype=np.float32)[None, :].repeat(DEPTH_HI_H, axis=0)
            v_n = np.linspace(-1.0, 1.0, DEPTH_HI_H, dtype=np.float32)[:, None].repeat(DEPTH_HI_W, axis=1)
            geom = np.stack([u_n, v_n, log_dg / GEOM_LOG_SCALE], axis=0)[None, ...]
            self.register_buffer("geom_full", torch.from_numpy(geom))  # (1, 3, 48, 64)
            self.register_buffer("log_dg_full", torch.from_numpy(log_dg[None, None, ...]))  # (1, 1, 48, 64)

        def check_checkpoint(self, state_dict: Any, prefix: str = "") -> None:
            # Reject a legacy softplus head before copying any tensor.
            present = [k for k in state_dict if isinstance(k, str) and k.startswith(prefix)]
            if not present:
                return  # an absent head is left to load_state_dict(strict=...)
            missing = [n for n in ("geom_full", "log_dg_full") if prefix + n not in state_dict]
            smooth = state_dict.get(prefix + "smooth.weight")
            want = tuple(self.smooth.weight.shape)
            got = tuple(smooth.shape) if smooth is not None and hasattr(smooth, "shape") else None
            if missing or (got is not None and got != want):
                raise RuntimeError(
                    f"incompatible depth_hires checkpoint at '{prefix or '<head>'}': "
                    "expected the ground-plane log-residual DepthHiresHead, found an old or incomplete head "
                    f"(missing={missing}, smooth.weight shape={got}, expected={want}); "
                    "retrain the depth_hires head, the old softplus weights cannot be loaded"
                )

        def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            self.check_checkpoint(state_dict, prefix)
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

        def forward(self, pyramid: list[Any]) -> tuple[Any, Any]:
            c2, c3, c4 = pyramid[-3:]
            if self.detach_stem:
                c2, c3, c4 = c2.detach(), c3.detach(), c4.detach()
            p = self.lat[2](c4)
            p = functional.interpolate(p, size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat[1](c3)
            p = functional.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False) + self.lat[0](c2)
            geom = functional.interpolate(self.geom_full, size=p.shape[-2:], mode="bilinear", align_corners=False)
            geom = geom.expand(p.shape[0], -1, -1, -1)
            p = torch.relu(self.norm(self.smooth(torch.cat([p, geom], dim=1))))
            out = self.out(p)
            if tuple(out.shape[-2:]) != (DEPTH_HI_H, DEPTH_HI_W):
                out = functional.interpolate(out, size=(DEPTH_HI_H, DEPTH_HI_W), mode="bilinear", align_corners=False)
            delta = LOG_RESIDUAL_BOUND * torch.tanh(out[:, :1])
            # P18 PR2 prior regularization reads the log-residual of the last forward.
            self.last_delta = delta
            log_d = (self.log_dg_full + delta).clamp(
                math.log(MIN_DEPTH_M), math.log(MAX_DEPTH_M)
            )
            depth_m = torch.exp(log_d)
            return depth_m, out[:, 1:2]

    return DepthHiresHead()


def _nhw(t: Any) -> Any:
    if t.dim() >= 3 and t.shape[-3] == 1:
        t = t.squeeze(-3)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    return t


def depth_hires_loss(
    depth_m: Any,
    far_logit: Any,
    target: dict[str, Any],
    *,
    edge_near: bool = False,
    delta: Any = None,
) -> tuple[Any, Any]:
    """(depth term, far term). Masked means; a mask with no cells gives a zero term.

    ``edge_near=False`` (default) is the original loss: smooth-L1 on log metres
    (beta 1.0) over valid cells, every valid cell weighted equally.

    ``edge_near=True`` (P18 PR2, opt-in) returns the edge-aware, near-field-weighted
    depth term instead:
    * smooth-L1 on log metres with ``beta=0.15``, each valid cell weighted by
      ``1.0 + 1.5 * (gt <= 20 m)``, normalised by the sum of weights;
    * plus ``0.45 * grad_loss``: valid-pair log-depth gradient matching in x and y
      at full resolution, plus 0.5x the same at 2x average-pooled resolution
      (a pooled cell is valid when > 0.75 of its mask is valid);
    * plus ``0.03 * mean(delta**2)``, where ``delta`` is the head's bounded
      log-residual (``head.last_delta``), keeping unlabelled regions near the prior.
    The far term is unchanged.
    """
    import torch
    import torch.nn.functional as functional

    pd, pf = _nhw(depth_m), _nhw(far_logit)
    gd, md = _nhw(target["aux_depth"]).to(pd), _nhw(target["aux_depth_valid"]).to(pd)
    gf, mf = _nhw(target["aux_depth_far"]).to(pd), _nhw(target["aux_depth_far_valid"]).to(pd)
    for name, t in (("depth goal", gd), ("depth mask", md), ("far goal", gf), ("far mask", mf), ("far logit", pf)):
        if tuple(t.shape) != tuple(pd.shape):
            raise ValueError(f"depth_hires {name} shape {tuple(t.shape)} != pred {tuple(pd.shape)}")
    zero = pd.sum() * 0.0
    if edge_near:
        depth_term, far_term = _edge_near_terms(pd, pf, gd, md, gf, mf, delta, zero)
        return depth_term, far_term
    depth_term = zero
    if bool((md > 0.5).any()):
        err = functional.smooth_l1_loss(
            torch.log(pd.clamp(min=MIN_DEPTH_M)), torch.log(gd.clamp(min=MIN_DEPTH_M)), reduction="none"
        )
        depth_term = (err * md).sum() / md.sum().clamp(min=1.0)
    far_term = zero
    if bool((mf > 0.5).any()):
        bce = functional.binary_cross_entropy_with_logits(pf, gf, reduction="none")
        far_term = FAR_LOSS_WEIGHT * (bce * mf).sum() / mf.sum().clamp(min=1.0)
    return depth_term, far_term


# P18 PR2 (B25): edge-aware, near-field-weighted depth loss. Opt-in via edge_near=True.
NEAR_FIELD_M = 20.0
NEAR_FIELD_EXTRA_WEIGHT = 1.5
EDGE_NEAR_BETA = 0.15
EDGE_GRAD_WEIGHT = 0.45
EDGE_GRAD_SCALE2_WEIGHT = 0.5
EDGE_GRAD_POOL_VALID = 0.75
PRIOR_REG_WEIGHT = 0.03


def _pair_grad_term(log_p: Any, log_g: Any, mask: Any, dim: int) -> Any:
    """Mean |diff of adjacent log-depth gradients| over pairs valid at both ends (0 if none)."""
    if dim == -1:
        gp = log_p[:, :, 1:] - log_p[:, :, :-1]
        gg = log_g[:, :, 1:] - log_g[:, :, :-1]
        m = mask[:, :, 1:] * mask[:, :, :-1]
    else:
        gp = log_p[:, 1:, :] - log_p[:, :-1, :]
        gg = log_g[:, 1:, :] - log_g[:, :-1, :]
        m = mask[:, 1:, :] * mask[:, :-1, :]
    if not bool((m > 0).any()):
        return log_p.sum() * 0.0
    return (abs(gp - gg) * m).sum() / m.sum().clamp(min=1.0)


def _edge_near_terms(
    pd: Any, pf: Any, gd: Any, md: Any, gf: Any, mf: Any, delta: Any, zero: Any
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as functional

    if delta is None:
        raise ValueError("depth_hires edge_near loss needs delta (the head log-residual, head.last_delta)")
    log_p = torch.log(pd.clamp(min=MIN_DEPTH_M))
    log_g = torch.log(gd.clamp(min=MIN_DEPTH_M))
    w = md * (1.0 + NEAR_FIELD_EXTRA_WEIGHT * (gd <= NEAR_FIELD_M).to(md.dtype))
    depth_term = zero
    if bool((w > 0).any()):
        err = functional.smooth_l1_loss(log_p, log_g, reduction="none", beta=EDGE_NEAR_BETA)
        depth_term = (err * w).sum() / w.sum().clamp(min=1.0)

    grad_loss = _pair_grad_term(log_p, log_g, md, -1) + _pair_grad_term(log_p, log_g, md, -2)
    if bool((md > 0).any()):
        lp2 = functional.avg_pool2d(log_p.unsqueeze(1), 2).squeeze(1)
        lg2 = functional.avg_pool2d(log_g.unsqueeze(1), 2).squeeze(1)
        m2 = (functional.avg_pool2d(md.unsqueeze(1), 2).squeeze(1) > EDGE_GRAD_POOL_VALID).to(md.dtype)
        grad_loss = grad_loss + EDGE_GRAD_SCALE2_WEIGHT * (
            _pair_grad_term(lp2, lg2, m2, -1) + _pair_grad_term(lp2, lg2, m2, -2)
        )

    reg = PRIOR_REG_WEIGHT * (delta ** 2).mean()
    depth_term = depth_term + EDGE_GRAD_WEIGHT * grad_loss + reg

    far_term = zero
    if bool((mf > 0.5).any()):
        bce = functional.binary_cross_entropy_with_logits(pf, gf, reduction="none")
        far_term = FAR_LOSS_WEIGHT * (bce * mf).sum() / mf.sum().clamp(min=1.0)
    return depth_term, far_term
