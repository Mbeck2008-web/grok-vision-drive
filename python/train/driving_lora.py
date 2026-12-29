"""Small FP32 LoRA adapters for the GVD driving model (B6).

The base driving model is frozen; only the low-rank adapters (A, B) train, always in FP32.
`--model tiny` is the small CPU stand-in used by offline tests; `--model scene` wraps the
repo's SceneNet (python.train.scene_net) control-relevant Linear / Conv2d layers.

Adapter math follows the usual LoRA form: y = W x + (alpha / rank) * B A x, with B zero-init so
the adapted model starts identical to the base. Checkpoints hold adapter tensors only and are
written atomically (tmp file + os.replace). Export is FP32 only.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

ADAPTER_MARK = ".lora_"
MODELS = ("tiny", "scene")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return self.base(x) + self.scale * ((x @ self.lora_a.t()) @ self.lora_b.t())


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float):
        super().__init__()
        if base.groups != 1:
            raise ValueError("LoRA conv adapters support groups=1 only")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        kh, kw = base.kernel_size
        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_channels, kh, kw, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_channels, self.rank, 1, 1, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.base
        down = nn.functional.conv2d(x.float(), self.lora_a, stride=b.stride, padding=b.padding,
                                    dilation=b.dilation)
        return b(x) + self.scale * nn.functional.conv2d(down, self.lora_b)


class TinyDrivingNet(nn.Module):
    """Tiny CPU stand-in for the driving model: small conv stem + linear head -> (steer, throttle, brake)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.head = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv1(x.float()))
        h = torch.relu(self.conv2(h))
        h = h.mean(dim=(2, 3))
        return torch.tanh(self.head(h))


def build_model(name: str = "tiny", base_ckpt: str | None = None) -> nn.Module:
    if name == "tiny":
        model: nn.Module = TinyDrivingNet()
    elif name == "scene":
        from python.train.scene_net import SceneNet  # heavy import kept lazy
        model = SceneNet()
    else:
        raise ValueError(f"unknown driving model {name!r}; choose one of {list(MODELS)}")
    if base_ckpt:
        _load_base(model, base_ckpt)
    return model.float()


def _load_base(model: nn.Module, path: str) -> None:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"base checkpoint {path} is not a file")
    if p.suffix == ".npz":
        import numpy as np
        with np.load(p, allow_pickle=False) as z:
            sd = {k: torch.from_numpy(z[k]) for k in z.files}
    else:
        obj = torch.load(p, map_location="cpu", weights_only=True)
        sd = obj.get("model", obj.get("state_dict", obj)) if isinstance(obj, dict) else obj
    if not isinstance(sd, dict):
        raise ValueError(f"base checkpoint {path} does not hold a state dict")
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in sd.items()
                                                 if isinstance(v, torch.Tensor)}, strict=False)
    if len(unexpected) == len(sd):
        raise ValueError(f"base checkpoint {path} matches no driving-model parameter")
    del missing


def is_adapter_param(name: str) -> bool:
    return ADAPTER_MARK in name


def inject_lora(model: nn.Module, rank: int, alpha: float, include_conv: bool = True) -> int:
    """Freeze the base and wrap Linear (and Conv2d) children with LoRA adapters. Returns wrapped count."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be an int >= 1, got {rank!r}")
    if not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be a positive finite number, got {alpha!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    count = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv2d)):
                continue
            if isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, rank, alpha))
                count += 1
            elif include_conv and isinstance(child, nn.Conv2d) and child.groups == 1:
                setattr(parent, child_name, LoRAConv2d(child, rank, alpha))
                count += 1
    model.float()
    return count


def adapter_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if is_adapter_param(n)]


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().to(torch.float32).contiguous()
            for n, p in model.named_parameters() if is_adapter_param(n)}


def check_fp32(state: dict[str, torch.Tensor]) -> None:
    if not state:
        raise ValueError("refusing to export an empty adapter")
    bad = {k: str(v.dtype) for k, v in state.items() if v.dtype != torch.float32}
    if bad:
        raise ValueError(f"LoRA export is fp32 only; non-fp32 tensors: {bad}")


def save_adapter(path: str | Path, state: dict[str, torch.Tensor], meta: dict[str, Any] | None = None) -> Path:
    """Write {'adapter', 'dtype': 'fp32', **meta} atomically (tmp + os.replace). FP32 only."""
    check_fp32(state)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    payload = {"adapter": {k: v.detach().cpu().contiguous() for k, v in state.items()}, "dtype": "fp32"}
    if meta:
        payload.update(meta)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_adapter(path: str | Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    sd = obj["adapter"] if isinstance(obj, dict) and "adapter" in obj else obj
    check_fp32(sd)
    return sd
