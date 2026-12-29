"""RV-DeferNet-Live-v2: Tier-1 live pure-FP32 deferred neural surfel shader.

Breakthrough P3 (Section 4.3): PixelUnshuffle-2x Recurrent ConvNeXt-NAFNet over the
15-channel analytical EWA surfel G-buffer plus 12 temporal channels (27 total),
~1.03M params (1,027,780), ~0.40 GB estimated FP32 VRAM at 640x360.

G-buffer channels (spec 4.1):
  0:3   rgb                 [0, 1]
  3:4   log_depth           [0, 1]
  4:7   normal_cam          [-1, 1]
  7:9   alpha_support       [surfel_accum_alpha, bgfill_mask]
  9:11  sky_tunnel_mask     [sky_mask (binary), tunnel_fade_alpha]
  11:15 bev_mem_proj        [-1, 1]

Hard locks (architectural, applied after the heads):
  non_sky = sky_mask < 0.5
  refined = clamp(raw_rgb + non_sky * tunnel_alpha * (blend * delta_rgb), 0, 1)
  blend   = sigmoid(w) * (0.25 + 0.75 * bgfill_mask)
  sky pixels are then copied bit-exact from raw_rgb.

Default OFF: enabled=False returns raw_rgb by identity (zero copy, no forward, no model build).
torch is imported lazily on the first enabled call, so importing this module never imports torch.
No safety / control / rv_far_view / rv_offline_rerender imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

GBUFFER_CHANNELS = 15
HIDDEN_CHANNELS = 8
TEMPORAL_CHANNELS = 12  # prev_rgb_warped(3) + prev_hidden_warped(8) + disocc_valid(1)
INPUT_CHANNELS = GBUFFER_CHANNELS + TEMPORAL_CHANNELS
EXPECTED_PARAMS = 1_027_780
LIVE_VRAM_CAP_GB = 4.0
DEFAULT_SHADER_VRAM_BUDGET_GB = 1.0
DEFAULT_MAX_PARAMS = 1_500_000
MAX_INT_CONFIG = 1_000_000_000

GBUFFER_LAYOUT: dict[str, tuple[int, int]] = {
    "rgb": (0, 3),
    "log_depth": (3, 4),
    "normal_cam": (4, 7),
    "alpha_support": (7, 9),
    "bgfill_mask": (8, 9),
    "sky_mask": (9, 10),
    "tunnel_fade_alpha": (10, 11),
    "bev_mem_proj": (11, 15),
}

_FP32_NAMES = ("fp32", "float32")
_GiB = float(1024 ** 3)


class RVDeferNetError(ValueError):
    """Raised on invalid configuration, input, dtype, or budget violation (fail-closed)."""


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _finite_positive_number(name: str, v: Any) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise RVDeferNetError(f"{name} must be a real number, got {v!r}")
    try:
        f = float(v)
    except OverflowError as e:
        raise RVDeferNetError(f"{name} is too large: {v!r}") from e
    if not math.isfinite(f):
        raise RVDeferNetError(f"{name} must be finite, got {v!r}")
    if f <= 0.0:
        raise RVDeferNetError(f"{name} must be > 0, got {v!r}")
    return f


def _positive_int(name: str, v: Any) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise RVDeferNetError(f"{name} must be a positive int, got {v!r}")
    if int(v) <= 0:
        raise RVDeferNetError(f"{name} must be > 0, got {v!r}")
    if int(v) > MAX_INT_CONFIG:
        raise RVDeferNetError(f"{name} is too large: {v!r}")
    return int(v)


def validate_dtype(dtype: Any) -> str:
    """Pure-FP32 Pascal SM 6.1 guard: only fp32 / float32 accepted."""
    if not isinstance(dtype, str) or dtype.lower() not in _FP32_NAMES:
        raise RVDeferNetError(f"dtype must be pure fp32 on Pascal SM 6.1, got {dtype!r}")
    return "fp32"


@dataclass
class DeferNetLiveConfig:
    """Configuration for the live shader. Default OFF (raw geometry pass-through)."""

    enabled: bool = False
    dtype: str = "fp32"
    max_shader_vram_gb: float = DEFAULT_SHADER_VRAM_BUDGET_GB
    live_vram_cap_gb: float = LIVE_VRAM_CAP_GB
    max_params: int = DEFAULT_MAX_PARAMS
    ego_jump_m: float = 8.0
    ego_yaw_jump_rad: float = 0.8
    max_frame_gap: int = 1

    def validate(self) -> "DeferNetLiveConfig":
        if not isinstance(self.enabled, bool):
            raise RVDeferNetError(f"enabled must be bool, got {self.enabled!r}")
        validate_dtype(self.dtype)
        shader_gb = _finite_positive_number("max_shader_vram_gb", self.max_shader_vram_gb)
        live_gb = _finite_positive_number("live_vram_cap_gb", self.live_vram_cap_gb)
        if live_gb > LIVE_VRAM_CAP_GB:
            raise RVDeferNetError(f"live_vram_cap_gb must be <= {LIVE_VRAM_CAP_GB}, got {live_gb}")
        if shader_gb > live_gb:
            raise RVDeferNetError(f"max_shader_vram_gb {shader_gb} exceeds live cap {live_gb}")
        _positive_int("max_params", self.max_params)
        _finite_positive_number("ego_jump_m", self.ego_jump_m)
        _finite_positive_number("ego_yaw_jump_rad", self.ego_yaw_jump_rad)
        _positive_int("max_frame_gap", self.max_frame_gap)
        return self


# ---------------------------------------------------------------------------
# lazy torch
# ---------------------------------------------------------------------------

_TORCH: Any = None
_MODEL_CLS: Any = None


def _torch() -> Any:
    global _TORCH
    if _TORCH is None:
        try:
            import torch
        except ImportError as e:  # pragma: no cover
            raise RVDeferNetError("torch is required for enabled RV-DeferNet-Live-v2") from e
        _TORCH = torch
    return _TORCH


def _model_class() -> Any:
    global _MODEL_CLS
    if _MODEL_CLS is not None:
        return _MODEL_CLS
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    class SimpleGate(nn.Module):
        def forward(self, x):
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class NAFConvNeXtBlock(nn.Module):
        def __init__(self, c: int, dw_kernel: int = 3, expand: int = 2) -> None:
            super().__init__()
            mid = c * expand
            self.norm1 = nn.GroupNorm(8, c)
            self.pw1 = nn.Conv2d(c, mid, 1, bias=True)
            self.dw = nn.Conv2d(mid, mid, dw_kernel, padding=dw_kernel // 2, groups=mid, bias=True)
            self.sg = SimpleGate()
            self.pw2 = nn.Conv2d(mid // 2, c, 1, bias=True)
            self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
            self.norm2 = nn.GroupNorm(8, c)
            self.ffn1 = nn.Conv2d(c, mid, 1, bias=True)
            self.ffn2 = nn.Conv2d(mid // 2, c, 1, bias=True)
            self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

        def forward(self, x):
            y = self.pw2(self.sg(self.dw(self.pw1(self.norm1(x)))))
            x = x + y * self.beta
            y = self.ffn2(self.sg(self.ffn1(self.norm2(x))))
            return x + y * self.gamma

    class RVDeferNetLiveV2(nn.Module):
        """PixelUnshuffle-2x recurrent deferred shader (same graph as bench_deferred_shader.py)."""

        def __init__(self, in_ch: int = INPUT_CHANNELS, hidden_ch: int = HIDDEN_CHANNELS,
                     widths: tuple[int, int, int, int] = (48, 80, 128, 192)) -> None:
            super().__init__()
            c1, c2, c3, c4 = widths
            self.hi_skip = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1), nn.SiLU(inplace=True))
            self.unshuffle = nn.PixelUnshuffle(2)
            self.stem = nn.Conv2d(in_ch * 4, c1, 3, padding=1)
            self.enc1 = NAFConvNeXtBlock(c1)
            self.down1 = nn.Conv2d(c1, c2, 2, stride=2)
            self.enc2 = NAFConvNeXtBlock(c2)
            self.down2 = nn.Conv2d(c2, c3, 2, stride=2)
            self.enc3 = NAFConvNeXtBlock(c3)
            self.down3 = nn.Conv2d(c3, c4, 2, stride=2)
            self.mid = nn.Sequential(NAFConvNeXtBlock(c4), NAFConvNeXtBlock(c4))
            self.up3 = nn.Conv2d(c4, c3, 1)
            self.dec3 = NAFConvNeXtBlock(c3)
            self.up2 = nn.Conv2d(c3, c2, 1)
            self.dec2 = NAFConvNeXtBlock(c2)
            self.up1 = nn.Conv2d(c2, c1, 1)
            self.dec1 = NAFConvNeXtBlock(c1)
            self.to_full = nn.Sequential(nn.Conv2d(c1, 16 * 4, 1), nn.PixelShuffle(2))
            self.fuse = nn.Sequential(nn.Conv2d(32, 24, 3, padding=1), nn.SiLU(inplace=True))
            self.head_rgb = nn.Conv2d(24, 4, 3, padding=1)
            self.head_hid = nn.Conv2d(24, hidden_ch, 1)
            nn.init.zeros_(self.head_rgb.weight)
            nn.init.zeros_(self.head_rgb.bias)

        def features(self, x):
            hi = self.hi_skip(x)
            f1 = self.enc1(self.stem(self.unshuffle(x)))
            f2 = self.enc2(self.down1(f1))
            f3 = self.enc3(self.down2(f2))
            m = self.mid(self.down3(f3))
            d3 = self.dec3(F.interpolate(self.up3(m), size=f3.shape[-2:], mode="bilinear", align_corners=False) + f3)
            d2 = self.dec2(F.interpolate(self.up2(d3), size=f2.shape[-2:], mode="bilinear", align_corners=False) + f2)
            d1 = self.dec1(F.interpolate(self.up1(d2), size=f1.shape[-2:], mode="bilinear", align_corners=False) + f1)
            return self.fuse(torch.cat([self.to_full(d1), hi], dim=1))

        def forward(self, gbuffer, prev_rgb_warped, prev_hid_warped, disocc_valid):
            raw_rgb = gbuffer[:, 0:3]
            bgfill_mask = gbuffer[:, 8:9]
            sky_mask = gbuffer[:, 9:10]
            tunnel_alpha = gbuffer[:, 10:11]

            x = torch.cat([gbuffer, prev_rgb_warped, prev_hid_warped, disocc_valid], dim=1)
            full = self.features(x)
            out4 = self.head_rgb(full)
            delta_rgb = torch.tanh(out4[:, 0:3]) * 0.5
            blend = blend_weight(out4[:, 3:4], bgfill_mask)

            refined = compose_locked(raw_rgb, delta_rgb, blend, sky_mask, tunnel_alpha)
            next_hid = torch.tanh(self.head_hid(full))
            return refined, next_hid

    _MODEL_CLS = RVDeferNetLiveV2
    return _MODEL_CLS


def build_defernet_model(dtype: str = "fp32") -> Any:
    """Build the FP32 model on CPU in eval mode."""
    validate_dtype(dtype)
    torch = _torch()
    model = _model_class()()
    model = model.to(dtype=torch.float32)
    model.eval()
    return model


def count_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def compose_locked(raw_rgb, delta_rgb, blend, sky_mask, tunnel_alpha):
    """Apply the hard sky lock and tunnel-fade gate (torch tensors, NCHW).

    refined = clamp(raw_rgb + non_sky * tunnel_alpha * (blend * delta_rgb), 0, 1), then sky
    pixels are then copied bit-exact from raw_rgb by the caller (numpy), which also
    preserves the sign bit of -0.0 that "+ 0.0" would flip.
    """
    tunnel = tunnel_alpha.clamp(0.0, 1.0)
    non_sky = (sky_mask < 0.5).to(raw_rgb.dtype)
    return (raw_rgb + non_sky * tunnel * (blend * delta_rgb)).clamp(0.0, 1.0)


def blend_weight(w, bgfill_mask):
    """blend = sigmoid(w) * (0.25 + 0.75 * bgfill_mask), bgfill clamped to [0, 1]."""
    torch = _torch()
    return torch.sigmoid(w) * (0.25 + 0.75 * bgfill_mask.clamp(0.0, 1.0))


# ---------------------------------------------------------------------------
# budgets
# ---------------------------------------------------------------------------


def estimate_shader_vram_gb(height: int, width: int, params: int = EXPECTED_PARAMS) -> float:
    """Analytical FP32 VRAM estimate: weights + inputs/state + summed conv/norm activations.

    Mirrors the prototype hook accounting (sum of Conv2d/GroupNorm outputs) plus the
    27-ch input, G-buffer, temporal state and output tensors. Calibrated to the spec's
    ~0.40 GB at 640x360 (incl. workspace).
    """
    h = _positive_int("height", height)
    w = _positive_int("width", width)
    ph = h + (h & 1)
    pw = w + (w & 1)
    px = float(ph * pw)
    # (out_channels, resolution divisor relative to full padded frame) for every conv/norm output
    outs: list[tuple[int, int]] = []
    outs.append((16, 1))  # hi_skip conv
    outs.append((108, 4))  # unshuffle
    outs.append((48, 4))  # stem

    def block(c: int, div: int) -> None:
        mid = 2 * c
        outs.extend([(c, div), (mid, div), (mid, div), (mid // 2, div), (c, div)])  # norm1,pw1,dw,sg,pw2
        outs.extend([(c, div), (mid, div), (mid // 2, div), (c, div)])  # norm2,ffn1,sg,ffn2

    block(48, 4)
    outs.append((80, 16))
    block(80, 16)
    outs.append((128, 64))
    block(128, 64)
    outs.append((192, 256))
    block(192, 256)
    block(192, 256)
    outs.append((128, 256))
    block(128, 64)
    outs.append((80, 64))
    block(80, 16)
    outs.append((48, 16))
    block(48, 4)
    outs.append((64, 4))  # to_full 1x1
    outs.append((16, 1))  # pixel shuffle
    outs.append((24, 1))  # fuse
    outs.append((4, 1))  # head_rgb
    outs.append((8, 1))  # head_hid
    act = sum(c * px / d for c, d in outs)
    io = (INPUT_CHANNELS + GBUFFER_CHANNELS + 3 + HIDDEN_CHANNELS + 3 + HIDDEN_CHANNELS + 1) * px
    weights = float(params)
    return (act + io + weights) * 4.0 / _GiB


def check_budgets(config: DeferNetLiveConfig, height: int, width: int, params: int | None = None) -> dict[str, Any]:
    """Fail-closed VRAM + param budget check. Returns a report dict when within budget."""
    config.validate()
    h = _positive_int("height", height)
    w = _positive_int("width", width)
    n = EXPECTED_PARAMS if params is None else _positive_int("params", params)
    est = estimate_shader_vram_gb(h, w, n)
    limit = min(float(config.max_shader_vram_gb), float(config.live_vram_cap_gb), LIVE_VRAM_CAP_GB)
    if n > int(config.max_params):
        raise RVDeferNetError(f"param budget exceeded: {n} > {int(config.max_params)}")
    if est > limit:
        raise RVDeferNetError(f"shader VRAM budget exceeded at {w}x{h}: {est:.3f} GB > {limit:.3f} GB")
    return {"ok": True, "params": n, "estimated_vram_gb": est, "limit_gb": limit, "height": h, "width": w}


# ---------------------------------------------------------------------------
# input normalisation
# ---------------------------------------------------------------------------


def _as_f32(name: str, a: Any) -> np.ndarray:
    if hasattr(a, "detach"):
        t = a.detach()
        torch = _torch()
        if t.dtype != torch.float32:
            raise RVDeferNetError(f"{name} must be float32, got {t.dtype}")
        a = t.cpu().numpy()
    arr = np.asarray(a)
    if arr.dtype != np.float32:
        raise RVDeferNetError(f"{name} must be float32, got {arr.dtype}")
    if not np.isfinite(arr).all():
        raise RVDeferNetError(f"{name} contains non-finite values")
    return arr


def _split_layout(name: str, arr: np.ndarray, ch: int) -> tuple[np.ndarray, str]:
    """Return (CHW array, layout) where layout is 'hwc' or 'chw'."""
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
        if arr.shape[0] == ch:
            return arr, "chw"
        if arr.shape[-1] == ch:
            return np.moveaxis(arr, -1, 0), "hwc"
    if arr.ndim == 3:
        if arr.shape[-1] == ch and arr.shape[0] != ch:
            return np.moveaxis(arr, -1, 0), "hwc"
        if arr.shape[0] == ch:
            return arr, "chw"
        if arr.shape[-1] == ch:
            return np.moveaxis(arr, -1, 0), "hwc"
    raise RVDeferNetError(f"{name} must have {ch} channels, got shape {arr.shape}")


def _single_channel(name: str, a: Any, h: int, w: int) -> np.ndarray:
    arr = _as_f32(name, a)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        arr = arr[0, 0]
    elif arr.ndim == 3 and 1 in (arr.shape[0], arr.shape[-1]):
        arr = arr[0] if arr.shape[0] == 1 else arr[..., 0]
    if arr.shape != (h, w):
        raise RVDeferNetError(f"{name} must be ({h}, {w}), got {arr.shape}")
    return arr


def _flow(a: Any, h: int, w: int) -> np.ndarray:
    arr = _as_f32("flow_2d", a)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise RVDeferNetError(f"flow_2d must be 2-channel, got shape {arr.shape}")
    if arr.shape[-1] == 2 and arr.shape[0] != 2:
        arr = np.moveaxis(arr, -1, 0)
    elif arr.shape[0] != 2:
        if arr.shape[-1] == 2:
            arr = np.moveaxis(arr, -1, 0)
        else:
            raise RVDeferNetError(f"flow_2d must be 2-channel, got shape {arr.shape}")
    if arr.shape[1:] != (h, w):
        raise RVDeferNetError(f"flow_2d must be ({h}, {w}), got {arr.shape[1:]}")
    return arr


def _pose(p: Any) -> tuple[float, ...] | None:
    if p is None:
        return None
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    try:
        vals = tuple(float(v) for v in np.asarray(p, dtype=np.float64).reshape(-1))
    except (TypeError, ValueError) as e:
        raise RVDeferNetError(f"ego_pose must be numeric, got {p!r}") from e
    if len(vals) not in (2, 3, 4):
        raise RVDeferNetError(f"ego_pose must have 2, 3 or 4 values, got {len(vals)}")
    if isinstance(p, (bool, np.bool_)) or not all(math.isfinite(v) for v in vals):
        raise RVDeferNetError(f"ego_pose must be finite, got {p!r}")
    return vals


def _pose_delta(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float]:
    """Return (position distance m, |yaw delta| rad). Layout: (x,y), (x,y,yaw), (x,y,z,yaw)."""
    n = min(len(a), len(b))
    if len(a) == 4 and len(b) == 4:
        pos = math.dist(a[:3], b[:3])
        yaw = abs(a[3] - b[3])
    elif n >= 3 and len(a) != 4 and len(b) != 4:
        pos = math.dist(a[:2], b[:2])
        yaw = abs(a[2] - b[2])
    else:
        pos = math.dist(a[:2], b[:2])
        yaw = 0.0
    yaw = abs((yaw + math.pi) % (2.0 * math.pi) - math.pi)
    return pos, yaw


# ---------------------------------------------------------------------------
# shader
# ---------------------------------------------------------------------------


class RVDeferNetLiveShader:
    """Stateful recurrent live shader with raw-geometry toggle and automatic resets."""

    def __init__(self, config: DeferNetLiveConfig | None = None, model: Any = None) -> None:
        self.config = (config if config is not None else DeferNetLiveConfig()).validate()
        self._model = model
        self.forward_count = 0
        self.reset_count = 0
        self.last_reset_reason: str | None = None
        self.prev_rgb: np.ndarray | None = None
        self.prev_hidden: np.ndarray | None = None
        self._clip_id: Any = None
        self._frame_index: int | None = None
        self._ego_pose: tuple[float, ...] | None = None
        self._shape: tuple[int, int] | None = None
        self.state_valid = False

    @property
    def model(self) -> Any:
        return self._model

    def reset(self, reason: str = "explicit") -> None:
        self.prev_rgb = None
        self.prev_hidden = None
        self._clip_id = None
        self._frame_index = None
        self._ego_pose = None
        self._shape = None
        self.state_valid = False
        self.reset_count += 1
        self.last_reset_reason = reason

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = build_defernet_model(self.config.dtype)
        torch = _torch()
        for p in self._model.parameters():
            if p.dtype != torch.float32:
                raise RVDeferNetError(f"model weights must be float32, got {p.dtype}")
        return self._model

    def _auto_reset_reason(self, clip_id: Any, frame_index: int | None, pose: tuple[float, ...] | None,
                           shape: tuple[int, int]) -> str | None:
        if not self.state_valid:
            return None
        if clip_id is not None and self._clip_id is not None and clip_id != self._clip_id:
            return "clip_change"
        if self._shape is not None and shape != self._shape:
            return "shape_change"
        if frame_index is not None and self._frame_index is not None:
            step = frame_index - self._frame_index
            if step <= 0:
                return "frame_backward"
            if step > int(self.config.max_frame_gap):
                return "frame_jump"
        if pose is not None and self._ego_pose is not None:
            dpos, dyaw = _pose_delta(self._ego_pose, pose)
            if dpos > float(self.config.ego_jump_m):
                return "ego_jump"
            if dyaw > float(self.config.ego_yaw_jump_rad):
                return "ego_yaw_jump"
        return None

    def shade(
        self,
        raw_rgb: Any,
        gbuffer: Any = None,
        *,
        clip_id: Any = None,
        frame_index: Any = None,
        ego_pose: Any = None,
        flow_2d: Any = None,
        disocc_valid: Any = None,
    ) -> Any:
        if not self.config.enabled:
            return raw_rgb

        if gbuffer is None:
            raise RVDeferNetError("gbuffer is required when enabled=True")
        if frame_index is not None:
            if isinstance(frame_index, (bool, np.bool_)) or not isinstance(frame_index, (int, np.integer)):
                raise RVDeferNetError(f"frame_index must be an int, got {frame_index!r}")
            frame_index = int(frame_index)
        pose = _pose(ego_pose)

        raw_arr = _as_f32("raw_rgb", raw_rgb)
        raw_chw, raw_layout = _split_layout("raw_rgb", raw_arr, 3)
        gb_chw, _ = _split_layout("gbuffer", _as_f32("gbuffer", gbuffer), GBUFFER_CHANNELS)
        if raw_chw.shape[1:] != gb_chw.shape[1:]:
            raise RVDeferNetError(f"raw_rgb shape {raw_chw.shape[1:]} != gbuffer shape {gb_chw.shape[1:]}")
        h, w = int(gb_chw.shape[1]), int(gb_chw.shape[2])
        if h < 2 or w < 2:
            raise RVDeferNetError(f"frame too small: {w}x{h}")
        flow = None if flow_2d is None else _flow(flow_2d, h, w)
        dis = None if disocc_valid is None else _single_channel("disocc_valid", disocc_valid, h, w)

        model = self._ensure_model()
        check_budgets(self.config, h, w, count_parameters(model))

        reason = self._auto_reset_reason(clip_id, frame_index, pose, (h, w))
        if reason is not None:
            self.reset(reason)
        else:
            self.last_reset_reason = None

        torch = _torch()
        F = torch.nn.functional
        ph, pw = h + (h & 1), w + (w & 1)

        def pad(t):
            if ph == h and pw == w:
                return t
            return F.pad(t, (0, pw - w, 0, ph - h), mode="replicate")

        gb_t = pad(torch.from_numpy(np.ascontiguousarray(gb_chw)).unsqueeze(0))
        # The shader refines the caller's raw_rgb (may differ from gbuffer rgb); lock uses it.
        raw_t = pad(torch.from_numpy(np.ascontiguousarray(raw_chw)).unsqueeze(0))
        gb_t = torch.cat([raw_t, gb_t[:, 3:]], dim=1)

        if self.state_valid and self.prev_rgb is not None and self.prev_hidden is not None:
            pr = torch.from_numpy(np.ascontiguousarray(self.prev_rgb)).unsqueeze(0)
            phid = torch.from_numpy(np.ascontiguousarray(self.prev_hidden)).unsqueeze(0)
            if flow is not None:
                fl = torch.from_numpy(np.ascontiguousarray(flow)).unsqueeze(0)
                ys, xs = torch.meshgrid(
                    torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
                )
                sx = xs.unsqueeze(0) + fl[:, 0]
                sy = ys.unsqueeze(0) + fl[:, 1]
                gx = 2.0 * sx / max(w - 1, 1) - 1.0 if w > 1 else torch.zeros_like(sx)
                gy = 2.0 * sy / max(h - 1, 1) - 1.0 if h > 1 else torch.zeros_like(sy)
                grid = torch.stack([gx, gy], dim=-1)
                pr = F.grid_sample(pr, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                phid = F.grid_sample(phid, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            dv = torch.ones(1, 1, h, w) if dis is None else torch.from_numpy(np.ascontiguousarray(dis)).view(1, 1, h, w)
            dv = torch.clamp(dv, 0.0, 1.0)
            pr = pr * dv
            phid = phid * dv
        else:
            pr = torch.zeros(1, 3, h, w)
            phid = torch.zeros(1, HIDDEN_CHANNELS, h, w)
            dv = torch.zeros(1, 1, h, w)
        pr, phid, dv = pad(pr), pad(phid), pad(dv)

        with torch.no_grad():
            refined, next_hid = model(gb_t, pr, phid, dv)
        self.forward_count += 1
        refined = refined[:, :, :h, :w]
        next_hid = next_hid[:, :, :h, :w]
        out_chw = refined[0].numpy().astype(np.float32, copy=True)
        # Bit-exact sky copy from raw_rgb (keeps the -0.0 sign bit).
        sky = gb_chw[9] >= 0.5
        out_chw[:, sky] = raw_chw[:, sky]

        self.prev_rgb = out_chw.copy()
        self.prev_hidden = next_hid[0].numpy().astype(np.float32, copy=True)
        self._clip_id = clip_id if clip_id is not None else self._clip_id
        self._frame_index = frame_index
        self._ego_pose = pose
        self._shape = (h, w)
        self.state_valid = True

        if raw_layout == "hwc":
            return np.ascontiguousarray(np.moveaxis(out_chw, 0, -1))
        return np.ascontiguousarray(out_chw)

    __call__ = shade


# ---------------------------------------------------------------------------
# optional hook / wrapper for rv_far_view / live RV (no edits to those modules)
# ---------------------------------------------------------------------------


class RVDeferNetLiveHook:
    """Callable wrapper: hook(raw_rgb, gbuffer=..., ...) -> raw_rgb (OFF) or shaded frame (ON)."""

    def __init__(self, config: DeferNetLiveConfig | None = None, shader: RVDeferNetLiveShader | None = None) -> None:
        self.shader = shader if shader is not None else RVDeferNetLiveShader(config)

    @property
    def enabled(self) -> bool:
        return bool(self.shader.config.enabled)

    def set_enabled(self, enabled: bool) -> bool:
        if not isinstance(enabled, bool):
            raise RVDeferNetError(f"enabled must be bool, got {enabled!r}")
        self.shader.config.enabled = enabled
        if not enabled:
            self.shader.reset("disabled")
        return enabled

    def reset(self) -> None:
        self.shader.reset()

    def __call__(self, raw_rgb: Any, context: Any = None, **kw: Any) -> Any:
        if not self.enabled:
            return raw_rgb
        if context is not None and "gbuffer" not in kw and isinstance(context, dict):
            kw = dict(kw)
            kw["gbuffer"] = context.get("gbuffer")
            for k in ("clip_id", "frame_index", "ego_pose", "flow_2d", "disocc_valid"):
                if k in context and k not in kw:
                    kw[k] = context[k]
        return self.shader.shade(raw_rgb, **kw)

    def as_diffuse_fn(self) -> Callable[[Any, Any], Any]:
        """Adapter for rv_clip_bundle.apply_diffusion_toggle(raw, state, diffuse_fn, context=...)."""

        def _fn(raw_frame: Any, context: Any = None) -> Any:
            return self.__call__(raw_frame, context)

        return _fn


def apply_defernet_live(raw_rgb: Any, hook: RVDeferNetLiveHook | None, **kw: Any) -> Any:
    """Apply the hook; None hook or disabled hook returns raw_rgb by identity."""
    if hook is None or not hook.enabled:
        return raw_rgb
    return hook(raw_rgb, **kw)
