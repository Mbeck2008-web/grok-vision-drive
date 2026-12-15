"""LoRA fine-tune of the RV smoother's UNet on (rv, valid, target) pairs. CPU-capable, seeded.

Only adapters train: LoRA (rank 4-8 on to_q/to_k/to_v/to_out.0) plus the zero-init condition conv
(CondConvIn.lora_cond, rv + valid into a 4-ch UNet); the pretrained UNet / VAE / text encoder stay
frozen. Loss: img2img restoration in latent space. For a pair, z_init = VAE(prefill(rv)),
z_tgt = VAE(target); pick an inference timestep t (from the 1-4 step schedules), noise z_init to t,
predict x0 and take MSE(x0_hat, z_tgt). That is exactly the first sampler step's job.

Data: synthetic pairs (gvd.rv_diffuse.data) until real pairs land; real pairs only with a frozen,
sha256-pinned split manifest (train split only; val clips never trained on). Checkpoints (LoRA
weights only) go to a scratch dir outside the repo.

    python -m gvd.rv_diffuse.train --backbone sdxs-512-dreamshaper --steps 3 --crop 128 --out /scratch/dir
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .consistency import prefill
from .data import iter_split, load_split_manifest, synth_pair
from .model import RVSmoother, TinyBackbone, inject_lora, lora_parameters, lora_state_dict
from .weights import ROOT

CROPS = (64, 128)
# Tracer's frozen split (gvd/rv-diff-pairs @ f6f1cf3, data/rv_diffuse_split.json). Changes when a new
# split version is frozen: pass --manifest-sha then.
DEFAULT_SPLIT_SHA = "651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8"


def peak_rss_mb() -> float | None:
    """Peak resident set of this process (ru_maxrss; None where the resource module is missing)."""
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform != "darwin" else r / (1024.0 * 1024.0)


def mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 ** 2)
    except OSError:
        return None
    return None


def check_out_dir(out: str | Path) -> Path:
    p = Path(out).resolve()
    if p == ROOT or ROOT in p.parents:
        raise ValueError(f"checkpoint dir {p} is inside the repo; use a scratch dir outside it")
    return p


def param_digest(params) -> str:
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().float().numpy().tobytes())
    return h.hexdigest()


def train_timesteps(smoother: RVSmoother, max_steps: int = 4) -> list[int]:
    return sorted({t for k in range(1, max_steps + 1) for t in smoother.timesteps(k)})


def _crop(rng: np.random.Generator, pair: dict, size: int) -> dict:
    h, w = pair["rv"].shape[:2]
    if h < size or w < size:
        raise ValueError(f"pair {h}x{w} smaller than crop {size}")
    y, x = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return {k: pair[k][y:y + size, x:x + size] for k in ("rv", "valid", "tri", "target")}


def synthetic_batch(rng: np.random.Generator, batch: int, size: int) -> list[dict]:
    return [synth_pair(int(rng.integers(0, 2 ** 31 - 1)), size, size) for _ in range(batch)]


def batch_tensors(smoother: RVSmoother, pairs: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_init = torch.cat([smoother.to_tensor(prefill(p["rv"], p.get("tri", p["valid"]))) for p in pairs])
    x_tgt = torch.cat([smoother.to_tensor(p["target"]) for p in pairs])
    tri = torch.cat([smoother.tri_tensor(p.get("tri", p["valid"])) for p in pairs])
    return smoother.pad(x_init)[0], smoother.pad(x_tgt)[0], smoother.pad(tri)[0]


def finetune_loss(smoother: RVSmoother, pairs: list[dict], g: torch.Generator, ts: list[int]) -> torch.Tensor:
    bb = smoother.backbone
    x_init, x_tgt, tri = batch_tensors(smoother, pairs)
    with torch.no_grad():
        z_init, z_tgt = bb.encode(x_init), bb.encode(x_tgt)
        cond = smoother.condition(z_init, tri, x_init)
    idx = torch.randint(0, len(ts), (z_init.shape[0],), generator=g)
    t = torch.tensor(ts, dtype=torch.long)[idx]
    eps = torch.randn(z_init.shape, generator=g)
    x0 = smoother.denoise_x0(smoother.noised(z_init, t, eps), t, cond)
    return F.mse_loss(x0.float(), z_tgt.float())


def build(backbone: str, *, weights_root=None, rank: int = 4, seed: int = 0, strength: float | None = None,
          min_free_gb: float = 4.0) -> RVSmoother:
    """'tiny' (pure-torch stand-in) or a checkpoint id; condition channels on; LoRA injected."""
    torch.manual_seed(seed)
    kw = {"seed": seed} if strength is None else {"seed": seed, "strength": strength}
    if backbone == "tiny":
        sm = RVSmoother(TinyBackbone(seed=seed), **kw)
        sm.enable_condition()
    else:
        free = mem_available_gb()
        if free is not None and free < min_free_gb:
            raise MemoryError(f"only {free:.1f} GB RAM available, need {min_free_gb} GB to load {backbone}")
        sm = RVSmoother.from_pretrained(backbone, weights_root=weights_root, **kw)
    sm.backbone.requires_grad_(False)
    for n, p in sm.backbone.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    inject_lora(sm.backbone.lora_root(), rank)
    return sm


def train(*, backbone: str = "tiny", steps: int = 10, batch: int = 2, crop: int = 64, lr: float = 1e-4,
          rank: int = 4, seed: int = 0, out: str | Path | None = None, pairs: str | None = None,
          manifest: str | None = None, manifest_sha: str = DEFAULT_SPLIT_SHA, weights_root=None,
          minutes: float | None = None, log_every: int = 1, fixed_batch: bool = False,  # fixed_batch: overfit probe
          smoother: RVSmoother | None = None) -> dict:
    """Run the LoRA fine-tune; returns a summary (losses, timings, peak RSS, frozen/changed checks)."""
    out_dir = check_out_dir(out) if out is not None else None
    if crop not in CROPS and not 64 <= crop <= 128:
        raise ValueError("crop must be 64..128 px")
    if pairs and not (manifest and manifest_sha):
        raise ValueError("real pairs need --manifest and --manifest-sha (frozen split by clip)")
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    sm = smoother or build(backbone, weights_root=weights_root, rank=rank, seed=seed)
    root = sm.backbone
    lora = lora_parameters(root)
    frozen = [p for n, p in root.named_parameters() if "lora_" not in n]
    if not lora or any(p.requires_grad for p in frozen):
        raise RuntimeError("LoRA setup broken: base weights must be frozen and LoRA present")
    base_before = param_digest(frozen)
    lora_before = [p.detach().clone() for p in lora]
    opt = torch.optim.AdamW(lora, lr=lr, weight_decay=0.0)
    ts = train_timesteps(sm)
    pool = None
    if pairs:
        pool = list(iter_split(pairs, load_split_manifest(manifest, manifest_sha), "train"))
        if not pool:
            raise ValueError("no train-split pairs")
    fixed = None
    losses, t_start = [], time.perf_counter()
    sm.train()
    for step in range(steps):
        if minutes is not None and time.perf_counter() - t_start > minutes * 60:
            break
        if fixed_batch and fixed is not None:
            items = fixed
        elif pool is not None:
            items = [_crop(rng, pool[int(rng.integers(0, len(pool)))], crop) for _ in range(batch)]
        else:
            items = synthetic_batch(rng, batch, crop)
        fixed = items
        if fixed_batch:  # same batch AND same timesteps / noise every step (overfit probe)
            g.manual_seed(seed)
        loss = finetune_loss(sm, items, g, ts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step % log_every == 0):
            print(json.dumps({"step": step, "loss": round(float(loss), 6),
                              "s": round(time.perf_counter() - t_start, 2), "rss_mb": peak_rss_mb()}), flush=True)
    sm.eval()
    ckpt = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = out_dir / f"lora_{backbone}_r{rank}_s{len(losses)}.pt"
        torch.save(lora_state_dict(root), ckpt)
    return {
        "backbone": backbone, "steps": len(losses), "losses": losses,
        "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
        "seconds": time.perf_counter() - t_start, "peak_rss_mb": peak_rss_mb(),
        "base_frozen": param_digest(frozen) == base_before,
        "lora_changed": any(not torch.equal(a, b.detach()) for a, b in zip(lora_before, lora)),
        "lora_params": sum(p.numel() for p in lora), "base_params": sum(p.numel() for p in frozen),
        "ckpt": str(ckpt) if ckpt else None, "timesteps": ts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LoRA fine-tune of the RV smoother (CPU ok).")
    ap.add_argument("--backbone", default="tiny", help="'tiny' or a checkpoint name in checkpoints.json")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=None, help="wall-clock cap")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None, help="LoRA checkpoint dir (outside the repo)")
    ap.add_argument("--weights-root", default=None)
    ap.add_argument("--pairs", default=None, help="dir of NPZ pair shards (needs --manifest + --manifest-sha)")
    ap.add_argument("--manifest", default=None, help="frozen split manifest JSON (train/val by clip)")
    ap.add_argument("--manifest-sha", default=DEFAULT_SPLIT_SHA, help="pinned sha256 of the manifest")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--summary", default=None, help="write the JSON summary here")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    sm = None
    if args.backbone != "tiny":
        sm = build(args.backbone, weights_root=args.weights_root, rank=args.rank, seed=args.seed,
                   min_free_gb=args.min_free_gb)
    print(json.dumps({"loaded": args.backbone, "rss_mb": peak_rss_mb(), "mem_avail_gb": mem_available_gb()}), flush=True)
    s = train(backbone=args.backbone, steps=args.steps, batch=args.batch, crop=args.crop, lr=args.lr,
              rank=args.rank, seed=args.seed, out=args.out, pairs=args.pairs, manifest=args.manifest,
              manifest_sha=args.manifest_sha, minutes=args.minutes, smoother=sm, weights_root=args.weights_root)
    summary = {k: v for k, v in s.items() if k != "losses"}
    summary["losses"] = [round(x, 6) for x in s["losses"]]
    print(json.dumps(summary), flush=True)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ok = all(math.isfinite(x) for x in s["losses"]) and s["base_frozen"] and s["lora_changed"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
