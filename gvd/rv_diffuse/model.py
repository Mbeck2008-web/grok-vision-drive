"""RVSmoother: pretrained few-step diffusion img2img that smooths Reality View renders.

ONLY FEW-STEP DISTILLED BASES are allowed (SDXS / LCM / SD-Turbo-style ADD; checkpoints.json entries
carry few_step: true): 1-4 UNet evaluations per frame, so the live budget (<= 4 GB VRAM on a 1080 Ti,
1-4 steps) is reachable. Default: IDKiro/sdxs-512-dreamshaper (1-step SDXS, TAESD VAE, openrail++).
Fallback: sd15-inpaint-lcm (SD1.5 inpainting UNet + LCM-LoRA, 4 steps). Selectable by checkpoint id.

Conditioning on (rv, valid):
  * init = rv with UNKNOWN px pre-filled by OpenCV TELEA inpaint, VAE-encoded (z_rv), noised to the
    img2img strength, then denoised in K steps (DDIM eta=0, trailing spacing, seeded => deterministic).
  * condition channels into the UNet: a 9-channel inpaint UNet gets its native [z_t, mask, masked z]
    (mask = UNKNOWN fraction per latent px). A 4-channel UNet (SDXS) gets conv_in widened by
    enable_condition() to [z_t | valid/2, z_rv] through a zero-initialised, trainable side conv
    (CondConvIn): zero-shot it is the plain model; the LoRA fine-tune learns to use rv + valid.
  * 3D conditioning (CHANGE 7:52, Michael): GEO_CHANNELS more zero-init conv_in channels carry per-pixel
    depth from the fused render + a BEV crop aligned to the render (gvd.rv_diffuse.geometry). They are a
    separate weight slice computed as its own conv, so with zero weight they add exactly 0.0: step-0 output
    is bit-identical to the model without them. Missing depth / BEV -> zero planes -> also exactly 0.
  * pixel rules after decoding (see gvd.rv_diffuse): strict=True (DEFAULT): only true holes (UNKNOWN) may change;
    every VALID, MEMORY and sky (layer 4) px is copied from rv bit-exact. strict=False (legacy opt-in; default is strict=True):
    VALID px keep rv's low band only (8x8 block means), MEMORY / UNKNOWN px are free -> visibly smears
    a frame whose valid px are mostly MEMORY (the zero-shot smear on clip015).
    (strict=True is the smooth() default on #361 and here; strict=False is only a legacy opt-in.)

Backbone interface (nn.Module): pad_multiple, alphas_cumprod (1-D), encode(x[-1,1]) -> z,
decode(z) -> x[-1,1], predict_eps(z, t, cond=None) -> eps, lora_root() -> module for LoRA,
cond_mode in {None, "inpaint9", "widened"}. DiffusersBackbone needs the optional extra
gvd/rv_diffuse/optional_extra.txt; TinyBackbone is a pure-torch stand-in for tests (no weights).
"""
from __future__ import annotations

import gc
import time
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import VALID
from . import fallback as FB
from .consistency import check_rv, keep_non_holes, prefill, project_lowband, to_uint8, tri_state
from .geometry import GEO_CHANNELS, GEO_CONFIG, geo_planes

MAX_STEPS = 4          # documented budget: 1-4 steps (few-step distilled bases, live 1-4 steps)
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


# ------------------------------------------------------------------ LoRA (hand-rolled, no peft)
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / rank) * up(down(x)); base frozen, up zero-init (starts as identity)."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float | None = None):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        base.requires_grad_(False)
        self.scale = float(alpha if alpha is not None else rank) / rank
        self.lora_down = nn.Linear(base.in_features, rank, bias=False,
                                   device=base.weight.device, dtype=base.weight.dtype)
        self.lora_up = nn.Linear(rank, base.out_features, bias=False,
                                 device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def inject_lora(root: nn.Module, rank: int = 4, targets: tuple[str, ...] = LORA_TARGETS) -> list[str]:
    """Freeze every non-adapter parameter under root, wrap matching nn.Linear children in LoRALinear."""
    root.requires_grad_(False)
    hits = []
    for name, parent in list(root.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full == t or full.endswith("." + t) for t in targets):
                setattr(parent, child_name, LoRALinear(child, rank))
                hits.append(full)
    if not hits:
        raise ValueError(f"no nn.Linear matched LoRA targets {targets}")
    for n, p in root.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    return hits


class CondConvIn(nn.Module):
    """conv_in widened for extra condition channels: base(x[:, :n]) + lora_cond(x[:, n:]).

    base frozen; lora_cond zero-initialised (so the widened model starts identical) and trainable.
    split (channel counts summing to extra, e.g. (5, GEO_CHANNELS)): each group is convolved with its own
    slice of lora_cond.weight and the results summed, so an all-zero group adds exactly 0.0 (a zero-init
    group is bit-exact to the model without it, not just close). Input may omit whole trailing groups
    (= zero planes for them); any other channel count fails in the conv.
    """

    def __init__(self, base: nn.Conv2d, extra: int, split: tuple[int, ...] | None = None):
        super().__init__()
        split = tuple(int(c) for c in (split or (extra,)))
        if sum(split) != extra or min(split) < 1:
            raise ValueError(f"split {split} must be positive and sum to {extra}")
        self.split = split
        self.base = base
        base.requires_grad_(False)
        self.n_base = base.in_channels
        self.lora_cond = nn.Conv2d(extra, base.out_channels, base.kernel_size, padding=base.padding, bias=False,
                                   device=base.weight.device, dtype=base.weight.dtype)
        nn.init.zeros_(self.lora_cond.weight)
        self.in_channels = base.in_channels + extra

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x[:, :self.n_base])
        if len(self.split) == 1:
            return out + self.lora_cond(x[:, self.n_base:])
        c = self.lora_cond
        have = x.shape[1] - self.n_base
        a = 0
        for k in self.split:
            if a == have:   # trailing groups absent (e.g. no 3D planes passed): they would add exactly 0
                break
            out = out + F.conv2d(x[:, self.n_base + a:self.n_base + a + k], c.weight[:, a:a + k].contiguous(), None,
                                 c.stride, c.padding, c.dilation, c.groups)
            a += k
        return out


class LoRAConv2d(nn.Module):
    """Optional conv_in adapter: y = base(x) + up(down(x)); down is base's kernel with rank out channels, up is 1x1.

    base frozen; up zero-init, so wrapping changes nothing until trained.
    """

    def __init__(self, base: nn.Conv2d, rank: int = 8):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        base.requires_grad_(False)
        kw = dict(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_down = nn.Conv2d(base.in_channels, rank, base.kernel_size, stride=base.stride, padding=base.padding,
                                   bias=False, **kw)
        self.lora_up = nn.Conv2d(rank, base.out_channels, 1, bias=False, **kw)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.in_channels, self.out_channels = base.in_channels, base.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


def inject_lora_conv_in(root: nn.Module, rank: int = 8) -> str:
    """LoRA on the UNet's pretrained conv_in (the widened CondConvIn's base conv when present)."""
    holder = root["conv_in"] if isinstance(root, nn.ModuleDict) else getattr(root, "conv_in", None)
    if holder is None:
        raise ValueError("backbone has no conv_in to adapt")
    if isinstance(holder, CondConvIn):
        if isinstance(holder.base, LoRAConv2d):
            raise ValueError("conv_in already has a LoRA")
        holder.base = LoRAConv2d(holder.base, rank)
    elif isinstance(holder, nn.Conv2d):
        wrapped = LoRAConv2d(holder, rank)
        if isinstance(root, nn.ModuleDict):
            root["conv_in"] = wrapped
        else:
            root.conv_in = wrapped
    else:
        raise ValueError(f"conv_in is a {type(holder).__name__}, not a Conv2d")
    for n, q in root.named_parameters():
        if "conv_in" in n and "lora_" in n:
            q.requires_grad_(True)
    return "conv_in"


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in module.named_parameters() if ".lora_" in n or n.startswith("lora_")]


def lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items() if "lora_" in k}


def load_lora(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load adapter weights; the key set must match the model's adapter keys exactly (a missing key would
    silently leave that adapter at its zero init, an unexpected key is not an adapter of this model)."""
    want = set(lora_state_dict(module))
    got = set(state)
    if got != want:
        raise ValueError(f"LoRA key mismatch: missing {sorted(want - got)[:3]}, unexpected {sorted(got - want)[:3]}")
    module.load_state_dict(state, strict=False)


def sd_alphas_cumprod(beta_start: float = 0.00085, beta_end: float = 0.012, n: int = 1000) -> torch.Tensor:
    betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, n, dtype=torch.float64) ** 2
    return torch.cumprod(1.0 - betas, 0).float()


# ------------------------------------------------------------------ backbones
class _TinyAttn(nn.Module):
    """Per-pixel channel mixing with diffusers-style names (to_q/to_k/to_v/to_out.0) for LoRA tests."""

    def __init__(self, c: int):
        super().__init__()
        self.to_q, self.to_k, self.to_v = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)
        self.to_out = nn.ModuleList([nn.Linear(c, c)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, c, hh, ww = h.shape
        x = h.permute(0, 2, 3, 1)
        gate = torch.sigmoid(self.to_q(x) * self.to_k(x))
        return h + self.to_out[0](gate * self.to_v(x)).permute(0, 3, 1, 2)


class TinyBackbone(nn.Module):
    """Pure-torch stand-in (random init) with the backbone interface. Not a smoother by itself."""

    cond_mode = None

    def __init__(self, width: int = 32, latent: int = 4, scale: int = 4, seed: int = 0):
        super().__init__()
        g = torch.random.fork_rng()
        with g:
            torch.manual_seed(seed)
            self.pad_multiple = scale
            self.enc = nn.Conv2d(3, latent, scale, stride=scale)
            self.dec = nn.ConvTranspose2d(latent, 3, scale, stride=scale)
            self.unet = nn.ModuleDict({
                "conv_in": nn.Conv2d(latent + 1, width, 3, padding=1),
                "attn1": _TinyAttn(width),
                "attn2": _TinyAttn(width),
                "conv_out": nn.Conv2d(width, latent, 3, padding=1),
            })
        self.register_buffer("alphas_cumprod", sd_alphas_cumprod(), persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def predict_eps(self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        tt = (t.float() / 1000.0).view(-1, 1, 1, 1).expand(z.shape[0], 1, *z.shape[2:])
        x = torch.cat([z, tt] + ([cond] if self.cond_mode and cond is not None else []), 1)
        h = F.silu(self.unet["conv_in"](x))
        h = self.unet["attn2"](self.unet["attn1"](h))
        return self.unet["conv_out"](h)

    def lora_root(self) -> nn.Module:
        return self.unet

    def widen(self, extra: int, split: tuple[int, ...] | None = None, mode: str = "widened") -> None:
        self.unet["conv_in"] = CondConvIn(self.unet["conv_in"], extra, split)
        self.cond_mode = mode


class DiffusersBackbone(nn.Module):
    """SD-style diffusers checkpoint (UNet2DConditionModel + AutoencoderKL or AutoencoderTiny/TAESD).

    Prompt fixed (default ""): the text encoder runs once to embed it and is then freed (CFG off).
    Needs the optional extra (diffusers, transformers, safetensors) and a weight dir verified by
    scripts/rv_diffuse_fetch.py.
    """

    def __init__(self, weights_dir: str | Path, *, dtype: torch.dtype = torch.float32, prompt: str = "",
                 variant: str | None = None, pad_multiple: int = 64, lcm_lora_dir: str | Path | None = None):
        super().__init__()
        import diffusers  # optional extra
        from transformers import CLIPTextModel, CLIPTokenizer

        d = Path(weights_dir)
        self.pad_multiple = int(pad_multiple)
        sched = json.loads((d / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
        if sched.get("beta_schedule", "scaled_linear") != "scaled_linear":
            raise ValueError(f"unsupported beta_schedule {sched.get('beta_schedule')}")
        self.prediction_type = sched.get("prediction_type", "epsilon")
        if self.prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(f"unsupported prediction_type {self.prediction_type}")
        self.register_buffer("alphas_cumprod", sd_alphas_cumprod(sched.get("beta_start", 0.00085),
                                                                 sched.get("beta_end", 0.012),
                                                                 sched.get("num_train_timesteps", 1000)),
                             persistent=False)
        tok = CLIPTokenizer.from_pretrained(d / "tokenizer")
        te = CLIPTextModel.from_pretrained(d / "text_encoder", variant=variant, torch_dtype=dtype)
        with torch.no_grad():
            ids = tok([prompt], padding="max_length", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids
            emb = te(ids)[0].to(dtype)
        del te, tok
        gc.collect()
        self.register_buffer("prompt_embeds", emb, persistent=False)
        vae_cls = json.loads((d / "vae" / "config.json").read_text(encoding="utf-8"))["_class_name"]
        self.vae = getattr(diffusers, vae_cls).from_pretrained(d / "vae", variant=variant, torch_dtype=dtype)
        self.unet = diffusers.UNet2DConditionModel.from_pretrained(d / "unet", variant=variant, torch_dtype=dtype)
        if lcm_lora_dir is not None:  # fallback checkpoint; diffusers needs peft for this
            self.unet.load_lora_adapter(str(lcm_lora_dir), weight_name="pytorch_lora_weights.safetensors",
                                        prefix="unet")
            self.unet.fuse_lora()
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.scaling = float(getattr(self.vae.config, "scaling_factor", 1.0))
        self.cond_mode = "inpaint9" if self.unet.config.in_channels == 9 else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.vae.encode(x.to(self.vae.dtype))
        z = enc.latent_dist.mean if hasattr(enc, "latent_dist") else enc.latents
        return z.float() * self.scaling

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode((z / self.scaling).to(self.vae.dtype)).sample.float()

    def predict_eps(self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.prompt_embeds.expand(z.shape[0], -1, -1)
        x = torch.cat([z, cond], 1) if (self.cond_mode and cond is not None) else z
        out = self.unet(x.to(self.unet.dtype), t, encoder_hidden_states=emb).sample.float()
        if self.prediction_type == "v_prediction":
            a = self.alphas_cumprod[t].view(-1, 1, 1, 1)
            out = a.sqrt() * out + (1 - a).sqrt() * z
        return out

    def lora_root(self) -> nn.Module:
        return self.unet

    def widen(self, extra: int, split: tuple[int, ...] | None = None, mode: str = "widened") -> None:
        self.unet.conv_in = CondConvIn(self.unet.conv_in, extra, split)
        self.cond_mode = mode


# ------------------------------------------------------------------ smoother
class RVSmoother(nn.Module):
    """smooth(rv HxWx3 uint8, valid HxW 0/1/2, steps=K) -> HxWx3 uint8. See the module docstring."""

    def __init__(self, backbone: nn.Module, *, strength: float = 0.5, seed: int = 0):
        super().__init__()
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        self.backbone = backbone
        self.strength = float(strength)
        self.seed = int(seed)
        self.n_geo = 0          # 3D condition planes in conv_in (GEO_CHANNELS after enable_condition(geo=True))
        self.last_smooth_status: dict | None = None
        self.smooth_stats: dict[str, int] = FB.new_object_stats()

    @classmethod
    def from_pretrained(cls, name: str | None = None, *, weights_root=None, lora: str | Path | None = None,
                        lora_rank: int = 4, condition: bool = True, geo: bool | None = None,
                        dtype: torch.dtype = torch.float32, **kw) -> "RVSmoother":
        """Load a pinned checkpoint from the weight cache (never downloads; run the fetch script)."""
        from .weights import checkpoint_dir, load_manifest, verify

        manifest = load_manifest()
        name = name or manifest["default"]
        ck = manifest["checkpoints"][name]
        problems = verify(name, weights_root, manifest, hash_files=False)
        if problems:
            raise FileNotFoundError(f"{name} weights incomplete ({problems[:3]}); run scripts/rv_diffuse_fetch.py --name {name}")
        base = checkpoint_dir(name, weights_root, manifest)
        lcm = next((base / s["subdir"] for s in ck["sources"] if s.get("subdir") == "lcm_lora"), None)
        bb = DiffusersBackbone(base, dtype=dtype, variant=ck.get("variant"), pad_multiple=ck.get("pad_multiple", 64),
                               lcm_lora_dir=lcm)
        kw.setdefault("strength", ck.get("strength", 0.5))
        model = cls(bb, **kw)
        state = meta = None
        if lora is not None and str(lora).endswith(".safetensors"):
            from .lora_io import load_lora_file
            state, meta = load_lora_file(lora)
            ck_geo = int(meta.get("geo_channels", "0")) > 0   # pre-3D checkpoints have no geo slice
            if geo is not None and bool(geo) != ck_geo:
                raise ValueError(f"geo={geo} but {Path(lora).name} was trained with geo={ck_geo}")
            geo = ck_geo
            mb = meta.get("backbone")
            aliases = {name, str(ck.get("repo", "")), Path(str(base)).name}
            if mb is not None and mb != "tiny" and mb not in aliases:
                raise ValueError(f"{Path(lora).name} was trained on backbone {mb!r}, not {name!r}")
            if "geo_config" in meta and json.loads(meta["geo_config"]) != dict(GEO_CONFIG):
                raise ValueError(f"{Path(lora).name} was trained with GEO_CONFIG {meta['geo_config']}, "
                                 f"current {json.dumps(dict(GEO_CONFIG), sort_keys=True)}")
        if geo is None:
            geo = True
        if condition:
            model.enable_condition(geo=geo)
        if lora is not None:
            if meta is not None:
                lora_rank = int(meta.get("rank", lora_rank))
                inject_lora(model.backbone.lora_root(), lora_rank)
                if meta.get("lora_conv_in") == "true":
                    inject_lora_conv_in(model.backbone.lora_root(), lora_rank)
            else:
                state = torch.load(lora, map_location="cpu", weights_only=True)
                inject_lora(model.backbone.lora_root(), lora_rank)
            load_lora(model.backbone, state)
        return model.eval()

    def enable_condition(self, geo: bool = True) -> None:
        """Feed rv + valid (+ the 3D planes when geo) to a 4-ch UNet through zero-init side conv slices; a 9-ch
        inpaint UNet keeps its native channels and gets only the zero-init 3D slice."""
        g = GEO_CHANNELS if geo else 0
        if self.backbone.cond_mode is None:
            self.backbone.widen(5 + g, (5, g) if g else None)
        elif self.backbone.cond_mode == "inpaint9" and g:
            self.backbone.widen(g, None, mode="inpaint9")
        self.n_geo = g

    def geo_tensor(self, depth, bev, shape: tuple[int, int]) -> torch.Tensor | None:
        """1xGxHxW (unpadded) 3D planes, or None when the model has no 3D channels (then 3D inputs are refused)."""
        if not self.n_geo:
            if depth is not None or bev is not None:
                raise ValueError("this model has no 3D conditioning channels (enable_condition(geo=True))")
            return None
        return torch.from_numpy(geo_planes(depth, bev, shape)).permute(2, 0, 1)[None]

    def condition(self, z_rv: torch.Tensor, tri: torch.Tensor, x_init: torch.Tensor,
                  geo: torch.Tensor | None = None) -> torch.Tensor | None:
        """Condition channels at latent res. tri: Bx1xHxW float in {0,1,2}; geo: BxGxHxW 3D planes (both padded
        like x); geo None on a 3D model = zero planes (no 3D info)."""
        mode = self.backbone.cond_mode
        if mode is None:
            return None
        size = z_rv.shape[-2:]
        if mode == "inpaint9":
            hole = F.adaptive_avg_pool2d((tri == 0).float(), size)
            z_masked = self.backbone.encode(x_init * (tri != 0).float())
            parts = [hole, z_masked]
        else:
            parts = [F.adaptive_avg_pool2d(tri / 2.0, size), z_rv]
        if self.n_geo:
            parts.append(F.adaptive_avg_pool2d(geo.float(), size) if geo is not None else
                         z_rv.new_zeros((z_rv.shape[0], self.n_geo) + tuple(size)))
        return torch.cat(parts, 1)

    # timesteps: trailing spacing inside the img2img strength, e.g. strength .5: K=1 [499], K=2 [499, 249]
    def timesteps(self, steps: int) -> list[int]:
        if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be an int in 1..{MAX_STEPS}")
        n = len(self.backbone.alphas_cumprod)
        t0 = max(1, int(round(self.strength * n)))
        ts = [max(0, int(round(t0 - i * t0 / steps)) - 1) for i in range(steps)]
        if len(set(ts)) != len(ts):
            raise ValueError(f"steps={steps} too many for strength={self.strength}")
        return ts

    def denoise_x0(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        a = self.backbone.alphas_cumprod[t].view(-1, 1, 1, 1)
        eps = self.backbone.predict_eps(z_t, t, cond)
        return (z_t - (1 - a).sqrt() * eps) / a.sqrt()

    def noised(self, z0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.backbone.alphas_cumprod[t].view(-1, 1, 1, 1)
        return a.sqrt() * z0 + (1 - a).sqrt() * eps

    def sample(self, z0: torch.Tensor, steps: int, generator: torch.Generator,
               cond: torch.Tensor | None = None) -> torch.Tensor:
        ts = self.timesteps(steps)
        eps = torch.randn(z0.shape, generator=generator, dtype=torch.float32).to(z0)
        b = z0.shape[0]
        z = self.noised(z0, torch.full((b,), ts[0], dtype=torch.long), eps)
        for i, t in enumerate(ts):
            tt = torch.full((b,), t, dtype=torch.long)
            x0 = self.denoise_x0(z, tt, cond)
            if i == len(ts) - 1:
                return x0
            a = self.backbone.alphas_cumprod[t]
            eps_hat = (z - a.sqrt() * x0) / (1 - a).sqrt()
            z = self.noised(x0, torch.full((b,), ts[i + 1], dtype=torch.long), eps_hat)
        return z

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = x.shape[-2:]
        m = int(self.backbone.pad_multiple)
        ph, pw = (-h) % m, (-w) % m
        return (F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x), (h, w)

    @staticmethod
    def to_tensor(img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float() / 127.5 - 1.0

    @staticmethod
    def tri_tensor(tri: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(tri)).float()[None, None]

    @torch.no_grad()
    def generate(self, rv: np.ndarray, tri: np.ndarray, steps: int, seed: int, *, depth=None, bev=None) -> np.ndarray:
        """Raw model output (float HxWx3 in 0..255) before the valid-pixel rules."""
        x, (h, w) = self.pad(self.to_tensor(prefill(rv, tri)))
        tt, _ = self.pad(self.tri_tensor(tri))
        geo = self.geo_tensor(depth, bev, rv.shape[:2])
        dev = next(self.backbone.parameters()).device
        x, tt = x.to(dev), tt.to(dev)
        if geo is not None:
            geo = self.pad(geo)[0].to(dev)
        g = torch.Generator().manual_seed(int(seed))
        z0 = self.backbone.encode(x)
        z = self.sample(z0, steps, g, self.condition(z0, tt, x, geo))
        img = self.backbone.decode(z)[0, :, :h, :w].clamp(-1, 1)
        return ((img.permute(1, 2, 0).cpu().double().numpy() + 1.0) * 127.5)

    def smooth(self, rv: np.ndarray, valid: np.ndarray, steps: int = 1, *, depth: np.ndarray | None = None,
               bev: np.ndarray | None = None, binary_mask: bool = False, strict: bool = True, feather_px: int = 0,
               seed: int | None = None, fallback: bool = True, timeout_s: float | None = FB.DEFAULT_TIMEOUT_S,
               rss_limit_mb: float | None = FB.DEFAULT_RSS_LIMIT_MB, return_status: bool = False):
        """Runtime fallback (gvd.rv_diffuse.fallback): if the model path raises, finishes after timeout_s, or the
        process RSS is over rss_limit_mb, rv is returned unchanged (bit-exact), logged and counted. Input validation
        errors still raise. fallback=False re-raises instead.
        timeout_s is per caller (pass your own value); the 10 s default is kept on purpose, not raised, so slow CPU frames stay visible as timeout fallbacks.
        Returns an ndarray. return_status=True returns (out, status) instead, status = {"applied", "fallback",
        "reason": None | "exception" | "timeout" | "rss", "error"}; the same status is kept in last_smooth_status and
        counted in smooth_stats on this smoother (Skeptic N1: the caller can tell a fallback from a real result).
        strict=True (default): only UNKNOWN (true hole) px may differ from rv; VALID, MEMORY and sky are copied
        bit-exact. feather_px is legacy (it fed MEMORY px): with only holes editable it has no effect.
        strict=False: legacy low-band mode (VALID low band locked, MEMORY / UNKNOWN free).
        depth HxW float metres / bev HxWx4 float (gvd.rv_diffuse.geometry): optional 3D conditioning."""
        self.last_smooth_status = None     # a call that raises leaves no stale status from the previous call
        out, status = self._smooth_with_status(rv, valid, steps, binary_mask=binary_mask, strict=strict,
                                               feather_px=feather_px, seed=seed, fallback=fallback,
                                               timeout_s=timeout_s, rss_limit_mb=rss_limit_mb, depth=depth, bev=bev)
        return (out, status) if return_status else out

    def _note_status(self, reason: str | None, error: str | None = None) -> dict:
        st = FB.make_status(reason, error)
        self.last_smooth_status = st
        self.smooth_stats["calls"] += 1
        if reason is None:
            self.smooth_stats["applied"] += 1
        else:
            self.smooth_stats[reason] += 1
            self.smooth_stats["fallbacks"] += 1
        return st

    def _smooth_with_status(self, rv, valid, steps, *, binary_mask, strict, feather_px, seed, fallback, timeout_s,
                            rss_limit_mb, depth=None, bev=None):
        rv = check_rv(rv)
        tri = tri_state(valid, rv.shape[:2], binary_mask)
        if depth is not None or bev is not None:
            geo_planes(depth, bev, rv.shape[:2])          # validate before spending a forward pass
            if not self.n_geo:
                raise ValueError("this model has no 3D conditioning channels (enable_condition(geo=True)); "
                                 "depth/bev given: caller error, not a runtime failure to fall back from")
        self.timesteps(steps)          # caller error (bad steps) raises; it is not a runtime failure to fall back from
        if not fallback:
            res = self._smooth_checked(rv, tri, steps, strict, seed, depth, bev)
            return res, self._note_status(None)
        t0 = time.perf_counter()
        if FB.rss_exceeded(rss_limit_mb):
            d = f"before the call: RSS {FB.current_rss_mb():.0f} MB > {rss_limit_mb} MB"
            FB.record("rss", d)
            return FB.unchanged(rv), self._note_status("rss", d)
        try:
            res = self._smooth_checked(rv, tri, steps, strict, seed, depth, bev)
        except FB.InvalidOutput as e:
            d = str(e)
            FB.record("invalid_output", d)
            return FB.unchanged(rv), self._note_status("invalid_output", d)
        except Exception as e:  # noqa: BLE001  (any model failure -> renderer's own rv)
            d = f"{type(e).__name__}: {e}"
            FB.record("exception", d)
            return FB.unchanged(rv), self._note_status("exception", d)
        dt = time.perf_counter() - t0
        if timeout_s is not None and dt > timeout_s:
            d = f"{dt:.3f} s > {timeout_s} s"
            FB.record("timeout", d)
            return FB.unchanged(rv), self._note_status("timeout", d)
        if FB.rss_exceeded(rss_limit_mb):
            d = f"after the call: RSS {FB.current_rss_mb():.0f} MB > {rss_limit_mb} MB"
            FB.record("rss", d)
            return FB.unchanged(rv), self._note_status("rss", d)
        return res, self._note_status(None)

    def _smooth_checked(self, rv: np.ndarray, tri: np.ndarray, steps: int, strict: bool, seed: int | None,
                        depth: np.ndarray | None = None, bev: np.ndarray | None = None) -> np.ndarray:
        was = self.training
        self.eval()
        try:
            out = self.generate(rv, tri, steps, self.seed if seed is None else seed, depth=depth, bev=bev)
        finally:
            self.train(was)
        FB.check_output(out)           # NaN / inf / outside [0, 255] -> InvalidOutput -> fallback "invalid_output"
        if strict:
            out = keep_non_holes(out, rv, tri)
        else:
            out = project_lowband(out, rv, tri == VALID)
        return to_uint8(out)

    def forward(self, rv: np.ndarray, valid: np.ndarray, steps: int = 1, **kw) -> np.ndarray:
        return self.smooth(rv, valid, steps, **kw)
