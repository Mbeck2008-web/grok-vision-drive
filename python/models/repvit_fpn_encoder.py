"""RepViT-M1.1 (reparam) + 96-ch FPN + Stride-4 Metric Depth + Spatial-Token Temporal GRU.

Opt-in Breakthrough P4 Phase 1 vision encoder for Grok Vision Drive.
Architecture based on RepViT-M1.1 (CVPR 2024, Apache-2.0 upstream design),
implemented cleanly in pure PyTorch for Pascal SM 6.1 (GTX 1080 Ti) pure-FP32
live execution (<= 0.60 GB perception VRAM, <= 4.0 GB total live hard cap).

License: Repository license (PolyForm Noncommercial 1.0.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PYTORCH_CTX_AND_ALLOC_MB: float = 280.0
BYTES_PER_FP32: int = 4
BYTES_PER_MB: float = 1024.0 * 1024.0
MB_PER_GB: float = 1024.0


@dataclass(frozen=True)
class RepViTFPNConfig:
    """Configuration for RepViT-M1.1 + 96-ch FPN + Stride-4 Depth + Temporal GRU."""

    in_channels: int = 3
    dims: tuple[int, int, int, int] = (64, 128, 256, 512)
    depths: tuple[int, int, int, int] = (2, 2, 12, 2)
    fpn_channels: int = 96
    depth_hidden_channels: int = 48
    min_depth_m: float = 0.5
    max_depth_m: float = 120.0
    token_grid_h: int = 4
    token_grid_w: int = 8
    token_dim: int = 64
    gru_hidden_dim: int = 128
    use_fp16: bool = False
    use_bf16: bool = False
    use_flash_attn: bool = False
    sanitize_nonfinite: bool = False
    live_vram_budget_gb: float = 0.60
    hard_vram_cap_gb: float = 4.00

    def __post_init__(self) -> None:
        if self.use_fp16:
            raise ValueError("Pascal SM 6.1 forbids use_fp16=True (1/64th FP16 throughput); use pure FP32.")
        if self.use_bf16:
            raise ValueError("Pascal SM 6.1 forbids use_bf16=True (no hardware BF16); use pure FP32.")
        if self.use_flash_attn:
            raise ValueError("Pascal SM 6.1 forbids use_flash_attn=True (requires SM 8.0+).")
        if self.in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {self.in_channels}.")
        if len(self.dims) != 4 or any(d <= 0 for d in self.dims):
            raise ValueError(f"dims must be 4 positive ints, got {self.dims}.")
        if self.dims[0] % 2 != 0:
            raise ValueError(f"dims[0] must be even for two-stage stem, got {self.dims[0]}.")
        if len(self.depths) != 4 or any(d <= 0 for d in self.depths):
            raise ValueError(f"depths must be 4 positive ints, got {self.depths}.")
        if self.fpn_channels <= 0 or self.depth_hidden_channels <= 0:
            raise ValueError("fpn_channels and depth_hidden_channels must be positive.")
        if not (math.isfinite(self.min_depth_m) and math.isfinite(self.max_depth_m)):
            raise ValueError("min_depth_m and max_depth_m must be finite.")
        if self.min_depth_m <= 0.0 or self.max_depth_m <= self.min_depth_m:
            raise ValueError(
                f"Depth bounds must satisfy 0 < min_depth_m < max_depth_m, "
                f"got [{self.min_depth_m}, {self.max_depth_m}]."
            )
        if self.token_grid_h < 2 or self.token_grid_w < 2:
            raise ValueError(
                f"token_grid_h and token_grid_w must both be >= 2 to preserve 2D spatial structure, "
                f"got ({self.token_grid_h}, {self.token_grid_w})."
            )
        if self.token_dim <= 0 or self.gru_hidden_dim <= 0:
            raise ValueError("token_dim and gru_hidden_dim must be positive.")
        if not (
            math.isfinite(self.live_vram_budget_gb)
            and math.isfinite(self.hard_vram_cap_gb)
            and self.live_vram_budget_gb > 0.0
            and self.hard_vram_cap_gb > 0.0
        ):
            raise ValueError("VRAM budgets must be finite and positive.")
        if self.live_vram_budget_gb > self.hard_vram_cap_gb:
            raise ValueError("live_vram_budget_gb cannot exceed hard_vram_cap_gb.")


@dataclass(frozen=True)
class VramBudgetReport:
    """Parameter and FP32 VRAM budget telemetry for Pascal SM 6.1."""

    height: int
    width: int
    batch_size: int
    backbone_params: int
    fpn_params: int
    depth_params: int
    temporal_params: int
    total_params: int
    param_mb: float
    peak_activation_mb: float
    estimated_vram_gb: float
    live_vram_budget_gb: float
    hard_vram_cap_gb: float
    within_live_budget: bool
    within_hard_cap: bool


@dataclass
class RepViTFPNOutput:
    """Structured forward output of RepViTFPNEncoder."""

    pyramid: dict[str, torch.Tensor]
    depth_m: torch.Tensor | None
    sky_logit: torch.Tensor | None
    spatial_tokens: torch.Tensor
    temporal_tokens: torch.Tensor
    hidden_state: torch.Tensor


def assert_pascal_fp32(
    x: torch.Tensor,
    *,
    expected_channels: int = 3,
    sanitize_nonfinite: bool = False,
) -> torch.Tensor:
    """Validate input tensor for strict Pascal SM 6.1 pure-FP32 execution.

    Rejects non-tensors, non-float32 dtypes, non-4D shapes, H/W < 32 or not
    divisible by 16, and non-finite (NaN/Inf) entries unless sanitize_nonfinite=True.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor input, got {type(x).__name__}.")
    if x.dtype != torch.float32:
        raise ValueError(f"Pascal SM 6.1 requires torch.float32 input, got {x.dtype}.")
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}.")
    b, c, h, w = x.shape
    if b < 1:
        raise ValueError(f"Batch size must be >= 1, got {b}.")
    if c != expected_channels:
        raise ValueError(f"Expected {expected_channels} input channels, got {c}.")
    if h < 32 or w < 32 or (h % 16) != 0 or (w % 16) != 0:
        raise ValueError(
            f"Input H and W must be >= 32 and divisible by 16 (Tier C 720x960 & stride-16 alignment), got ({h}, {w})."
        )
    if not torch.isfinite(x).all():
        if sanitize_nonfinite:
            return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        raise ValueError("Input tensor contains NaN or Inf values (set sanitize_nonfinite=True to zero-clamp).")
    return x


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold BatchNorm2d into Conv2d weights and bias in FP32."""
    w = conv.weight.detach().to(torch.float32)
    b0 = (
        conv.bias.detach().to(torch.float32)
        if conv.bias is not None
        else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
    )
    gamma = bn.weight.detach().to(torch.float32)
    beta = bn.bias.detach().to(torch.float32)
    mean = bn.running_mean.detach().to(torch.float32)  # type: ignore[union-attr]
    var = bn.running_var.detach().to(torch.float32)  # type: ignore[union-attr]
    scale = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b_fused = (b0 - mean) * scale + beta
    return w_fused, b_fused


def _fold_identity_bn(dim: int, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Represent a depthwise identity + BatchNorm2d branch as a 3x3 depthwise kernel + bias."""
    gamma = bn.weight.detach().to(torch.float32)
    beta = bn.bias.detach().to(torch.float32)
    mean = bn.running_mean.detach().to(torch.float32)  # type: ignore[union-attr]
    var = bn.running_var.detach().to(torch.float32)  # type: ignore[union-attr]
    scale = gamma / torch.sqrt(var + bn.eps)
    w_id = torch.zeros(dim, 1, 3, 3, device=gamma.device, dtype=torch.float32)
    w_id[:, 0, 1, 1] = scale
    b_id = -mean * scale + beta
    return w_id, b_id


class ConvBN(nn.Module):
    """Conv2d + BatchNorm2d block supporting exact in-place fusion into a single Conv2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn: nn.BatchNorm2d | None = nn.BatchNorm2d(out_channels)
        self.is_fused: bool = False

    def folded_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (weight, bias) folded with BN (or raw conv weights if already fused)."""
        if self.is_fused or self.bn is None:
            w = self.conv.weight.detach().to(torch.float32)
            b = (
                self.conv.bias.detach().to(torch.float32)
                if self.conv.bias is not None
                else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
            )
            return w, b
        return _fold_conv_bn(self.conv, self.bn)

    def fuse(self) -> "ConvBN":
        """Fold BatchNorm2d into Conv2d in place (idempotent)."""
        if self.is_fused or self.bn is None:
            self.is_fused = True
            return self
        w_fused, b_fused = _fold_conv_bn(self.conv, self.bn)
        fused_conv = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
            bias=True,
        ).to(device=w_fused.device, dtype=torch.float32)
        with torch.no_grad():
            fused_conv.weight.copy_(w_fused)
            assert fused_conv.bias is not None
            fused_conv.bias.copy_(b_fused)
        self.conv = fused_conv
        self.bn = None
        self.is_fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        if self.bn is not None:
            y = self.bn(y)
        return y


class RepViTTokenMixer(nn.Module):
    """RepViT multi-branch depthwise token mixer (3x3 + 1x1 + identity) with structural fusion."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.dw3: ConvBN | None = ConvBN(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.dw1: ConvBN | None = ConvBN(dim, dim, kernel_size=1, padding=0, groups=dim)
        self.bn_id: nn.BatchNorm2d | None = nn.BatchNorm2d(dim)
        self.fused_dw: nn.Conv2d | None = None
        self.is_fused: bool = False

    def fuse(self) -> "RepViTTokenMixer":
        """Algebraically merge 3x3 + 1x1 + identity branches into a single 3x3 depthwise Conv2d."""
        if self.is_fused:
            return self
        assert self.dw3 is not None and self.dw1 is not None and self.bn_id is not None
        w3, b3 = self.dw3.folded_weights()
        w1, b1 = self.dw1.folded_weights()
        w_id, b_id = _fold_identity_bn(self.dim, self.bn_id)

        w1_pad = F.pad(w1, (1, 1, 1, 1))
        w_total = w3 + w1_pad + w_id
        b_total = b3 + b1 + b_id

        fused = nn.Conv2d(
            self.dim,
            self.dim,
            kernel_size=3,
            padding=1,
            groups=self.dim,
            bias=True,
        ).to(device=w_total.device, dtype=torch.float32)
        with torch.no_grad():
            fused.weight.copy_(w_total)
            assert fused.bias is not None
            fused.bias.copy_(b_total)

        self.fused_dw = fused
        self.dw3 = None
        self.dw1 = None
        self.bn_id = None
        self.is_fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fused:
            assert self.fused_dw is not None
            return self.fused_dw(x)
        assert self.dw3 is not None and self.dw1 is not None and self.bn_id is not None
        return self.dw3(x) + self.dw1(x) + self.bn_id(x)


class RepViTBlock(nn.Module):
    """RepViT block: reparameterizable DW token mixer + optional SE + 2x 1x1 FFN."""

    def __init__(self, dim: int, use_se: bool = False) -> None:
        super().__init__()
        self.token_mixer = RepViTTokenMixer(dim)
        self.use_se = use_se
        if use_se:
            se_ch = max(dim // 4, 8)
            self.se: nn.Module | None = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, se_ch, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(se_ch, dim, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            self.se = None
        self.fc1 = ConvBN(dim, dim * 2, kernel_size=1)
        self.act = nn.GELU()
        self.fc2 = ConvBN(dim * 2, dim, kernel_size=1)
        self.is_fused: bool = False

    def fuse(self) -> "RepViTBlock":
        """Fuse token mixer and channel FFN BatchNorm layers in place."""
        self.token_mixer.fuse()
        self.fc1.fuse()
        self.fc2.fuse()
        self.is_fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.token_mixer(x)
        if self.se is not None:
            y = y * self.se(y)
        y = y + self.fc2(self.act(self.fc1(y)))
        return y


class RepViTM11Backbone(nn.Module):
    """Pure-PyTorch RepViT-M1.1 hierarchical backbone (strides 4, 8, 16, 32)."""

    def __init__(
        self,
        in_channels: int = 3,
        dims: tuple[int, int, int, int] = (64, 128, 256, 512),
        depths: tuple[int, int, int, int] = (2, 2, 12, 2),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.dims = dims
        self.depths = depths
        self.is_fused: bool = False

        self.stem = nn.Sequential(
            ConvBN(in_channels, dims[0] // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            ConvBN(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.down = nn.ModuleList([nn.Identity()])
        for i in range(3):
            self.down.append(
                nn.Sequential(
                    ConvBN(dims[i], dims[i], kernel_size=3, stride=2, padding=1, groups=dims[i]),
                    ConvBN(dims[i], dims[i + 1], kernel_size=1),
                    nn.GELU(),
                )
            )
        self.stages = nn.ModuleList(
            [
                nn.Sequential(*[RepViTBlock(dims[i], use_se=(j % 2 == 0)) for j in range(depths[i])])
                for i in range(4)
            ]
        )

    def fuse(self) -> "RepViTM11Backbone":
        """Structurally reparameterize all ConvBN and RepViTTokenMixer layers (idempotent)."""
        if self.is_fused:
            return self
        for mod in self.modules():
            if mod is self:
                continue
            if isinstance(mod, (RepViTBlock, RepViTTokenMixer, ConvBN)):
                mod.fuse()
        self.is_fused = True
        return self

    def reparameterize(self) -> "RepViTM11Backbone":
        """Alias for fuse()."""
        return self.fuse()

    def load_timm_weights(
        self,
        model_name: str = "repvit_m1_1.dist_in1k",
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Optionally load matching weights from timm (lazy import; never required offline)."""
        try:
            import timm  # type: ignore[import-not-found]
        except Exception as exc:
            raise ImportError(
                f"Optional dependency 'timm' is required to load '{model_name}' weights."
            ) from exc
        src = timm.create_model(model_name, pretrained=True)
        src_sd = src.state_dict()
        dst_sd = self.state_dict()
        compatible = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        missing, unexpected = self.load_state_dict(compatible, strict=strict)
        return {
            "model_name": model_name,
            "loaded_keys": len(compatible),
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        outs: list[torch.Tensor] = []
        for i in range(4):
            x = self.down[i](x)
            x = self.stages[i](x)
            outs.append(x)
        return outs


class FPN96Neck(nn.Module):
    """Lightweight 96-channel FPN neck over strides 4, 8, 16, 32."""

    def __init__(
        self,
        in_dims: tuple[int, int, int, int] = (64, 128, 256, 512),
        fpn_channels: int = 96,
    ) -> None:
        super().__init__()
        self.in_dims = in_dims
        self.fpn_channels = fpn_channels
        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_channels, kernel_size=1) for c in in_dims])
        self.smooth = nn.ModuleList(
            [nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, groups=fpn_channels) for _ in range(3)]
        )
        self.pw = nn.ModuleList([nn.Conv2d(fpn_channels, fpn_channels, kernel_size=1) for _ in range(3)])

    def forward(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        if len(feats) != 4:
            raise ValueError(f"Expected 4 backbone feature maps, got {len(feats)}.")
        p = [lat(f) for lat, f in zip(self.lat, feats)]
        for i in range(2, -1, -1):
            up = F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="nearest")
            p[i] = self.pw[i](self.smooth[i](p[i] + up))
        return {"p2": p[0], "p3": p[1], "p4": p[2], "p5": p[3]}


class Stride4MetricDepthHead(nn.Module):
    """Stride-4 metric depth head predicting strictly bounded positive finite depth in meters."""

    def __init__(
        self,
        fpn_channels: int = 96,
        hidden_channels: int = 48,
        min_depth_m: float = 0.5,
        max_depth_m: float = 120.0,
    ) -> None:
        super().__init__()
        if not (math.isfinite(min_depth_m) and math.isfinite(max_depth_m)):
            raise ValueError("Depth bounds must be finite.")
        if min_depth_m <= 0.0 or max_depth_m <= min_depth_m:
            raise ValueError("Depth bounds must satisfy 0 < min_depth_m < max_depth_m.")
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self._log_min = math.log(self.min_depth_m)
        self._log_span = math.log(self.max_depth_m) - self._log_min
        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, kernel_size=1),
        )

    def forward(self, p2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.head(p2)
        depth_logit = raw[:, 0:1]
        sky_logit = raw[:, 1:2]
        log_depth = self._log_min + self._log_span * torch.sigmoid(depth_logit)
        depth_m = torch.exp(log_depth).clamp(min=self.min_depth_m, max=self.max_depth_m)
        return depth_m, sky_logit


class SpatialTokenTemporalGRU(nn.Module):
    """2D spatial-token temporal GRU preserving vertical and horizontal grid structure."""

    def __init__(
        self,
        fpn_channels: int = 96,
        grid_h: int = 4,
        grid_w: int = 8,
        token_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_tokens = grid_h * grid_w
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim
        self.proj = nn.Sequential(
            nn.Conv2d(fpn_channels * 4, token_dim, kernel_size=1),
            nn.GELU(),
        )
        self.gru_cell = nn.GRUCell(token_dim, hidden_dim)

    def reset_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Create a fresh zero FP32 hidden state of shape (B, num_tokens, hidden_dim)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        return torch.zeros(
            batch_size,
            self.num_tokens,
            self.hidden_dim,
            dtype=torch.float32,
            device=device,
        )

    def forward(
        self,
        pyramid: dict[str, torch.Tensor],
        hidden_state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = [
            F.adaptive_avg_pool2d(pyramid[k], (self.grid_h, self.grid_w))
            for k in ("p2", "p3", "p4", "p5")
        ]
        fused = torch.cat(pooled, dim=1)
        # (B, token_dim, grid_h, grid_w) -> (B, num_tokens, token_dim)
        spatial_tokens = self.proj(fused).flatten(2).transpose(1, 2).contiguous()
        b, n, d = spatial_tokens.shape

        if hidden_state is None:
            h_prev = self.reset_state(b, device=spatial_tokens.device)
        else:
            if not isinstance(hidden_state, torch.Tensor):
                raise TypeError(f"hidden_state must be a Tensor, got {type(hidden_state).__name__}.")
            if hidden_state.dtype != torch.float32:
                raise ValueError(f"hidden_state must be torch.float32, got {hidden_state.dtype}.")
            if hidden_state.shape != (b, self.num_tokens, self.hidden_dim):
                raise ValueError(
                    f"hidden_state shape mismatch: expected {(b, self.num_tokens, self.hidden_dim)}, "
                    f"got {tuple(hidden_state.shape)}."
                )
            if not torch.isfinite(hidden_state).all():
                raise ValueError("hidden_state contains NaN or Inf values.")
            h_prev = hidden_state

        if reset_mask is not None:
            if not isinstance(reset_mask, torch.Tensor):
                raise TypeError(f"reset_mask must be a Tensor, got {type(reset_mask).__name__}.")
            if reset_mask.dtype != torch.bool or reset_mask.shape != (b,):
                raise ValueError(
                    f"reset_mask must be a bool tensor of shape {(b,)}, "
                    f"got dtype={reset_mask.dtype} shape={tuple(reset_mask.shape)}."
                )
            keep = (~reset_mask).to(dtype=torch.float32, device=h_prev.device).view(b, 1, 1)
            h_prev = h_prev * keep

        h_next = self.gru_cell(
            spatial_tokens.reshape(b * n, d),
            h_prev.reshape(b * n, self.hidden_dim),
        ).reshape(b, n, self.hidden_dim)
        return spatial_tokens, h_next, h_next


def estimate_vram_budget(
    model: "RepViTFPNEncoder",
    height: int,
    width: int,
    batch_size: int = 1,
) -> VramBudgetReport:
    """Estimate exact parameter count and Pascal SM 6.1 FP32 peak live VRAM."""
    if height < 32 or width < 32 or (height % 16) != 0 or (width % 16) != 0:
        raise ValueError(f"height and width must be >= 32 and divisible by 16, got ({height}, {width}).")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    fpn_params = sum(p.numel() for p in model.fpn.parameters())
    depth_params = sum(p.numel() for p in model.depth_head.parameters())
    temporal_params = sum(p.numel() for p in model.temporal_gru.parameters())
    total_params = backbone_params + fpn_params + depth_params + temporal_params
    param_mb = (total_params * BYTES_PER_FP32) / BYTES_PER_MB

    cfg = model.config
    # Peak single-op FP32 activation across stem (s2), stages (s4/s8/s16/s32 incl. 2x FFN), FPN (s4), depth (s4)
    candidate_elems = [
        batch_size * (cfg.dims[0] // 2) * (height // 2) * (width // 2),
        batch_size * (cfg.dims[0] * 2) * (height // 4) * (width // 4),
        batch_size * (cfg.dims[1] * 2) * (height // 8) * (width // 8),
        batch_size * (cfg.dims[2] * 2) * (height // 16) * (width // 16),
        batch_size * (cfg.dims[3] * 2) * math.ceil(height / 32) * math.ceil(width / 32),
        batch_size * cfg.fpn_channels * (height // 4) * (width // 4),
        batch_size * cfg.depth_hidden_channels * (height // 4) * (width // 4),
    ]
    peak_act_mb = (max(candidate_elems) * BYTES_PER_FP32) / BYTES_PER_MB
    total_vram_mb = param_mb + peak_act_mb * 2.5 + PYTORCH_CTX_AND_ALLOC_MB
    estimated_vram_gb = total_vram_mb / MB_PER_GB

    return VramBudgetReport(
        height=height,
        width=width,
        batch_size=batch_size,
        backbone_params=backbone_params,
        fpn_params=fpn_params,
        depth_params=depth_params,
        temporal_params=temporal_params,
        total_params=total_params,
        param_mb=round(param_mb, 3),
        peak_activation_mb=round(peak_act_mb, 3),
        estimated_vram_gb=round(estimated_vram_gb, 4),
        live_vram_budget_gb=cfg.live_vram_budget_gb,
        hard_vram_cap_gb=cfg.hard_vram_cap_gb,
        within_live_budget=estimated_vram_gb <= cfg.live_vram_budget_gb,
        within_hard_cap=estimated_vram_gb <= cfg.hard_vram_cap_gb,
    )


class RepViTFPNEncoder(nn.Module):
    """Full Breakthrough P4 Phase 1 stack: RepViT-M1.1 + 96-ch FPN + Stride-4 Depth + Temporal GRU."""

    def __init__(self, config: RepViTFPNConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else RepViTFPNConfig()
        self.backbone = RepViTM11Backbone(
            in_channels=self.config.in_channels,
            dims=self.config.dims,
            depths=self.config.depths,
        )
        self.fpn = FPN96Neck(
            in_dims=self.config.dims,
            fpn_channels=self.config.fpn_channels,
        )
        self.depth_head = Stride4MetricDepthHead(
            fpn_channels=self.config.fpn_channels,
            hidden_channels=self.config.depth_hidden_channels,
            min_depth_m=self.config.min_depth_m,
            max_depth_m=self.config.max_depth_m,
        )
        self.temporal_gru = SpatialTokenTemporalGRU(
            fpn_channels=self.config.fpn_channels,
            grid_h=self.config.token_grid_h,
            grid_w=self.config.token_grid_w,
            token_dim=self.config.token_dim,
            hidden_dim=self.config.gru_hidden_dim,
        )

    @property
    def is_fused(self) -> bool:
        return self.backbone.is_fused

    def fuse(self) -> "RepViTFPNEncoder":
        """Structurally reparameterize backbone for branch-free inference (idempotent)."""
        self.backbone.fuse()
        return self

    def reparameterize(self) -> "RepViTFPNEncoder":
        """Alias for fuse()."""
        return self.fuse()

    def load_timm_weights(
        self,
        model_name: str = "repvit_m1_1.dist_in1k",
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Delegate optional timm weight loading to the RepViT-M1.1 backbone."""
        return self.backbone.load_timm_weights(model_name=model_name, strict=strict)

    def estimate_vram_budget(
        self,
        height: int,
        width: int,
        batch_size: int = 1,
    ) -> VramBudgetReport:
        """Return parameter count and Pascal SM 6.1 FP32 live VRAM telemetry."""
        return estimate_vram_budget(self, height=height, width=width, batch_size=batch_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        hidden_state: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        run_depth: bool = True,
    ) -> RepViTFPNOutput:
        x = assert_pascal_fp32(
            x,
            expected_channels=self.config.in_channels,
            sanitize_nonfinite=self.config.sanitize_nonfinite,
        )
        feats = self.backbone(x)
        pyramid = self.fpn(feats)
        if run_depth:
            depth_m, sky_logit = self.depth_head(pyramid["p2"])
        else:
            depth_m, sky_logit = None, None
        spatial_tokens, temporal_tokens, next_state = self.temporal_gru(
            pyramid,
            hidden_state=hidden_state,
            reset_mask=reset_mask,
        )
        return RepViTFPNOutput(
            pyramid=pyramid,
            depth_m=depth_m,
            sky_logit=sky_logit,
            spatial_tokens=spatial_tokens,
            temporal_tokens=temporal_tokens,
            hidden_state=next_state,
        )
