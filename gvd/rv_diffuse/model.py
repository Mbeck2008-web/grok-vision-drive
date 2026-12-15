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
  * pixel rules after decoding (see gvd.rv_diffuse): VALID px keep rv's low band (exact 8x8 masked
    block means; sigma=4 Gaussian band pulled to rv), MEMORY / UNKNOWN px are free. strict=True copies
    VALID px from rv bit-exact instead.

Backbone interface (nn.Module): pad_multiple, alphas_cumprod (1-D), encode(x[-1,1]) -> z,
decode(z) -> x[-1,1], predict_eps(z, t, cond=None) -> eps, lora_root() -> module for LoRA,
cond_mode in {None, "inpaint9", "widened"}. DiffusersBackbone needs the optional extra
requirements-rv-diffuse.txt; TinyBackbone is a pure-torch stand-in for tests (no weights).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import VALID
from .consistency import check_rv, hard_blend, prefill, project_lowband, to_uint8, tri_state

MAX_STEPS = 8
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
    """

    def __init__(self, base: nn.Conv2d, extra: int):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        self.n_base = base.in_channels
        self.lora_cond = nn.Conv2d(extra, base.out_channels, base.kernel_size, padding=base.padding, bias=False,
                                   device=base.weight.device, dtype=base.weight.dtype)
        nn.init.zeros_(self.lora_cond.weight)
        self.in_channels = base.in_channels + extra

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x[:, :self.n_base]) + self.lora_cond(x[:, self.n_base:])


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
    missing = set(state) - set(module.state_dict())
    if missing:
        raise ValueError(f"LoRA keys not in model: {sorted(missing)[:3]}")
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

    def widen(self, extra: int) -> None:
        self.unet["conv_in"] = CondConvIn(self.unet["conv_in"], extra)
        self.cond_mode = "widened"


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

    def widen(self, extra: int) -> None:
        self.unet.conv_in = CondConvIn(self.unet.conv_in, extra)
        self.cond_mode = "widened"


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

    @classmethod
    def from_pretrained(cls, name: str | None = None, *, weights_root=None, lora: str | Path | None = None,
                        lora_rank: int = 4, condition: bool = True, dtype: torch.dtype = torch.float32,
                        **kw) -> "RVSmoother":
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
        if condition:
            model.enable_condition()
        if lora is not None:
            if str(lora).endswith(".safetensors"):
                from .lora_io import load_lora_file
                state, meta = load_lora_file(lora)
                lora_rank = int(meta.get("rank", lora_rank))
                inject_lora(model.backbone.lora_root(), lora_rank)
                if meta.get("lora_conv_in") == "true":
                    inject_lora_conv_in(model.backbone.lora_root(), lora_rank)
            else:
                state = torch.load(lora, map_location="cpu", weights_only=True)
                inject_lora(model.backbone.lora_root(), lora_rank)
            load_lora(model.backbone, state)
        return model.eval()

    def enable_condition(self) -> None:
        """Feed rv + valid to a 4-ch UNet through a zero-init side conv (no-op for a 9-ch inpaint UNet)."""
        if self.backbone.cond_mode is None:
            self.backbone.widen(5)

    def condition(self, z_rv: torch.Tensor, tri: torch.Tensor, x_init: torch.Tensor) -> torch.Tensor | None:
        """Condition channels at latent res. tri: Bx1xHxW float in {0,1,2} (padded like x)."""
        mode = self.backbone.cond_mode
        if mode is None:
            return None
        size = z_rv.shape[-2:]
        if mode == "inpaint9":
            hole = F.adaptive_avg_pool2d((tri == 0).float(), size)
            z_masked = self.backbone.encode(x_init * (tri != 0).float())
            return torch.cat([hole, z_masked], 1)
        return torch.cat([F.adaptive_avg_pool2d(tri / 2.0, size), z_rv], 1)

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
    def generate(self, rv: np.ndarray, tri: np.ndarray, steps: int, seed: int) -> np.ndarray:
        """Raw model output (float HxWx3 in 0..255) before the valid-pixel rules."""
        x, (h, w) = self.pad(self.to_tensor(prefill(rv, tri)))
        tt, _ = self.pad(self.tri_tensor(tri))
        dev = next(self.backbone.parameters()).device
        x, tt = x.to(dev), tt.to(dev)
        g = torch.Generator().manual_seed(int(seed))
        z0 = self.backbone.encode(x)
        z = self.sample(z0, steps, g, self.condition(z0, tt, x))
        img = self.backbone.decode(z)[0, :, :h, :w].clamp(-1, 1)
        return ((img.permute(1, 2, 0).cpu().double().numpy() + 1.0) * 127.5)

    def smooth(self, rv: np.ndarray, valid: np.ndarray, steps: int = 1, *, binary_mask: bool = False,
               strict: bool = False, feather_px: int = 0, seed: int | None = None) -> np.ndarray:
        rv = check_rv(rv)
        tri = tri_state(valid, rv.shape[:2], binary_mask)
        was = self.training
        self.eval()
        try:
            out = self.generate(rv, tri, steps, self.seed if seed is None else seed)
        finally:
            self.train(was)
        if strict:
            out = hard_blend(out, rv, tri, feather_px)
        else:
            out = project_lowband(out, rv, tri == VALID)
        return to_uint8(out)

    def forward(self, rv: np.ndarray, valid: np.ndarray, steps: int = 1, **kw) -> np.ndarray:
        return self.smooth(rv, valid, steps, **kw)
