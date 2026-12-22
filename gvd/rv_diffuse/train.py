"""LoRA fine-tune of the RV smoother's UNet on (rv, valid, target) pairs. CPU-capable, seeded, resumable.

Only adapters train: LoRA (default rank 8 on to_q/to_k/to_v/to_out.0 of the UNet attention, optional LoRA
on the UNet conv_in) plus the zero-init condition conv (CondConvIn.lora_cond: rv + valid + the 3D planes
(fused-render depth + aligned BEV crop, gvd.rv_diffuse.geometry) into a 4-ch UNet);
the pretrained UNet / VAE / text encoder stay frozen. Loss: img2img restoration in latent space. For a pair,
z_init = VAE(prefill(rv)), z_tgt = VAE(target); pick an inference timestep t (from the 1-4 step schedules),
noise z_init to t, predict x0 and take the MSE(x0_hat, z_tgt) over the pair's valid pixels only (pair mask
pooled to latent resolution). That is exactly the first sampler step's job. The pixel-space low-band guard
(consistency.project_lowband) lives in RVSmoother.smooth, i.e. in the eval forward path; training never
bypasses or edits it.

Data: synthetic pairs (gvd.rv_diffuse.data) until real pairs land; real pairs only with a frozen,
sha256-pinned split manifest (default: Tracer's split v2; train split only, streamed one shard at a time;
holdout is never read and raises). Per optimizer step: accum micro-batches of batch (default 1) random
crops (default 256 px); every random draw is a function of (seed, step, micro) so a resumed run is
bit-identical to an uninterrupted one. Checkpoint = LoRA weights only, .safetensors, outside the repo, plus a
small sidecar (<ckpt>.state.pt: optimizer state, step, config, ckpt sha256) used by --resume.

    python -m gvd.rv_diffuse.train --backbone sdxs-512-dreamshaper --steps 50 --out /scratch/dir \\
        --pairs /workspace/gvd-data/rv_diffuse/pairs --manifest split_v2.json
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
from .geometry import GEO_CONFIG
from .data import (LOW_COVERAGE_FRAC, PairStream, crop_pair, load_split_manifest, punch_synthetic_holes,
                            synth_pair)
from .lora_io import file_sha256, load_lora_file, save_lora_file
from .model import (RVSmoother, TinyBackbone, inject_lora, inject_lora_conv_in, load_lora, lora_parameters,
                    lora_state_dict)
from .weights import ROOT

CROPS = (64, 128, 256)
CROP_MIN, CROP_MAX = 64, 256
# Tracer's frozen split v2 (gvd/rv-diff-pairs @ d44248f, data/rv_diffuse_split_v2.json: train clip000, val
# clip015, holdout empty). Overridable: pass --manifest-sha when a new split version (v3 + holdout) is frozen.
DEFAULT_SPLIT_SHA = "b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a"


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
    return crop_pair(rng, pair, size)


def synthetic_batch(rng: np.random.Generator, batch: int, size: int) -> list[dict]:
    return [synth_pair(int(rng.integers(0, 2 ** 31 - 1)), size, size) for _ in range(batch)]


def batch_tensors(smoother: RVSmoother, pairs: list[dict]):
    """(x_init, x_tgt, tri, mask, geo), all padded to the backbone's multiple; mask = loss mask, zero-padded;
    geo = Bx GEO_CHANNELS 3D planes from the pair's depth / bev (zeros where a pair has none), or None when
    the model has no 3D channels."""
    x_init = torch.cat([smoother.to_tensor(prefill(p["rv"], p.get("tri", p["valid"]))) for p in pairs])
    x_tgt = torch.cat([smoother.to_tensor(p["target"]) for p in pairs])
    tri = torch.cat([smoother.tri_tensor(p.get("tri", p["valid"])) for p in pairs])
    mask = torch.cat([smoother.tri_tensor(p["loss_mask"]) if "loss_mask" in p else torch.ones_like(tri[:1])
                      for p in pairs])
    geo = None
    if smoother.n_geo:
        geo = smoother.pad(torch.cat([smoother.geo_tensor(p.get("depth"), p.get("bev"), p["rv"].shape[:2])
                                      for p in pairs]))[0]
    x_init = smoother.pad(x_init)[0]
    dev = next(smoother.backbone.parameters()).device
    if dev.type != "cpu":
        x_init, x_tgt, tri, mask = (t.to(dev) for t in (x_init, smoother.pad(x_tgt)[0], smoother.pad(tri)[0], mask))
        geo = None if geo is None else geo.to(dev)
        ph, pw = x_init.shape[-2] - mask.shape[-2], x_init.shape[-1] - mask.shape[-1]
        return x_init, x_tgt, tri, F.pad(mask, (0, pw, 0, ph)), geo
    ph, pw = x_init.shape[-2] - mask.shape[-2], x_init.shape[-1] - mask.shape[-1]
    return x_init, smoother.pad(x_tgt)[0], smoother.pad(tri)[0], F.pad(mask, (0, pw, 0, ph)), geo


def masked_latent_loss(x0: torch.Tensor, z_tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over valid pixels: mask (Bx1xHxW, 0..1, pixel res) is average-pooled to the latent grid, so a
    latent cell counts in proportion to its valid pixels. An empty mask gives 0 (not NaN)."""
    w = F.adaptive_avg_pool2d(mask.float(), z_tgt.shape[-2:])
    se = (x0.float() - z_tgt.float()) ** 2 * w
    return se.sum() / (w.sum() * z_tgt.shape[1]).clamp_min(1e-8)


def loss_breakdown(smoother: RVSmoother, pairs: list[dict], x0: torch.Tensor, z_tgt: torch.Tensor) -> dict:
    """Report-only losses (no grad): real px per layer 0 / 2 / 5, real {0,2,5}, synthetic-hole px; plus coverage.
    Real = loss px that are not synthetic holes. Pairs without layer count as real."""
    dev = x0.device

    def m_of(fn):
        ms = []
        for p in pairs:
            h, w = p["rv"].shape[:2]
            ms.append(smoother.tri_tensor(fn(p, h, w).astype(np.uint8)))
        m = torch.cat(ms)
        ph, pw = x0.shape[-2] * 1 - m.shape[-2], 0
        return m

    def parts(p, h, w):
        lm = np.asarray(p["loss_mask"], bool) if "loss_mask" in p else np.ones((h, w), bool)
        sh = np.asarray(p["synth_hole"], bool) if "synth_hole" in p else np.zeros((h, w), bool)
        return lm, sh

    def pad(m):
        return F.pad(m, (0, z_tgt.shape[-1] * 0, 0, 0))

    out = {}
    groups = {}
    for p in pairs:
        pass
    def group(name, fn):
        ms = []
        for p in pairs:
            h, w = p["rv"].shape[:2]
            ms.append(torch.from_numpy(fn(p).astype(np.float32))[None, None])
        m = torch.cat(ms).to(dev)
        cov = float(m.mean())                                   # pixel-resolution coverage
        out[name] = float(masked_latent_loss(x0, z_tgt, m)) if m.sum() > 0 else None
        out[name + "_cov"] = round(cov, 6)

    x_pad_shape = tuple(x0.shape[-2:])
    for lay in (0, 2, 5):
        group(f"layer{lay}", lambda p, lay=lay: (np.asarray(p["loss_mask"], bool) & (np.asarray(p["layer"]) == lay)
                                               & ~np.asarray(p["synth_hole"] if "synth_hole" in p else np.zeros(p["rv"].shape[:2], bool), bool))
              if "layer" in p and "loss_mask" in p else np.zeros(p["rv"].shape[:2], bool))
    group("real", lambda p: ((np.asarray(p["loss_mask"], bool) if "loss_mask" in p else np.ones(p["rv"].shape[:2], bool))
                             & ~np.asarray(p["synth_hole"] if "synth_hole" in p else np.zeros(p["rv"].shape[:2], bool), bool)))
    group("synth", lambda p: (np.asarray(p["synth_hole"], bool) if "synth_hole" in p else np.zeros(p["rv"].shape[:2], bool)))
    group("gate02", lambda p: (np.isin(np.asarray(p["layer"]), (0, 2)) & np.asarray(p["loss_mask"], bool))
          if "layer" in p and "loss_mask" in p else np.zeros(p["rv"].shape[:2], bool))
    return out


def finetune_loss(smoother: RVSmoother, pairs: list[dict], g: torch.Generator, ts: list[int]) -> torch.Tensor:
    bb = smoother.backbone
    x_init, x_tgt, tri, mask, geo = batch_tensors(smoother, pairs)
    with torch.no_grad():
        z_init, z_tgt = bb.encode(x_init), bb.encode(x_tgt)
        cond = smoother.condition(z_init, tri, x_init, geo)
    idx = torch.randint(0, len(ts), (z_init.shape[0],), generator=g)
    t = torch.tensor(ts, dtype=torch.long)[idx].to(z_init.device)
    eps = torch.randn(z_init.shape, generator=g).to(z_init.device)
    x0 = smoother.denoise_x0(smoother.noised(z_init, t, eps), t, cond)
    with torch.no_grad():
        finetune_loss.last_breakdown = loss_breakdown(smoother, pairs, x0, z_tgt)   # report-only, read by train()
    return masked_latent_loss(x0, z_tgt, mask)


finetune_loss.last_breakdown = None


def build(backbone: str, *, weights_root=None, rank: int = 8, seed: int = 0, strength: float | None = None,
          min_free_gb: float = 4.0, lora_conv_in: bool = False) -> RVSmoother:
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
    if lora_conv_in:
        inject_lora_conv_in(sm.backbone.lora_root(), rank)
    return sm


def _adapter_config(root) -> tuple[int, bool]:
    """(rank, has conv_in LoRA) read off the model, so a passed-in smoother cannot disagree with the ckpt."""
    ranks = {p.shape[0] for n, p in root.named_parameters() if n.endswith("lora_down.weight")}
    if len(ranks) != 1:
        raise RuntimeError(f"LoRA setup broken: ranks {sorted(ranks)}")
    return ranks.pop(), any("conv_in" in n and "lora_down" in n for n, _ in root.named_parameters())


def _micro_seed(seed: int, step: int, k: int) -> int:
    return (int(seed) * 1_000_003 + int(step)) * 1_009 + int(k)


def _sidecar(ckpt: Path) -> Path:
    return ckpt.with_suffix(".state.pt")


def train(*, backbone: str = "tiny", steps: int = 10, batch: int = 1, accum: int = 4, crop: int = 256, lr: float = 1e-4,
          rank: int = 8, lora_conv_in: bool = False, seed: int = 0, out: str | Path | None = None,
          pairs: str | None = None, manifest: str | None = None, manifest_sha: str = DEFAULT_SPLIT_SHA,
          weights_root=None, minutes: float | None = None, log_every: int = 1, fixed_batch: bool = False,
          resume: str | Path | None = None, save_every: int = 0,
          smoother: RVSmoother | None = None, synth_holes: bool = True,
          cond_dir: str | Path | None = None, device: str = "cpu",
          progress: "callable | None" = None) -> dict:
    """Run the LoRA fine-tune for steps optimizer steps (total, absolute when resuming); returns a summary.

    Each optimizer step averages the gradient of accum micro-batches of batch crops. fixed_batch (overfit
    probe): the first micro-batch and its noise are reused for every micro-batch of every step.
    resume: a .safetensors checkpoint written by an earlier run with the same config (its sidecar is checked).
    cond_dir: optional #370 conditioning export root (depth + bev joined onto each real pair by file name).
    device: "cpu" (default, unchanged) or "cuda" (GTX 1080 Ti; FP32). progress: optional callback(dict) after
    every optimizer step with a JSON-serializable {step, steps, loss, elapsed_s}.
    """
    out_dir = check_out_dir(out) if out is not None else None
    if not CROP_MIN <= crop <= CROP_MAX:
        raise ValueError(f"crop must be {CROP_MIN}..{CROP_MAX} px")
    if batch < 1 or accum < 1:
        raise ValueError("batch and accum must be >= 1")
    if pairs and not (manifest and manifest_sha):
        raise ValueError("real pairs need --manifest and --manifest-sha (frozen split by clip)")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    sm = smoother or build(backbone, weights_root=weights_root, rank=rank, seed=seed, lora_conv_in=lora_conv_in)
    if device == "cuda":
        sm.backbone.to("cuda")
    root = sm.backbone
    rank, lora_conv_in = _adapter_config(root)
    lora = lora_parameters(root)
    frozen = [p for n, p in root.named_parameters() if "lora_" not in n]
    if not lora or any(p.requires_grad for p in frozen) or not all(p.requires_grad for p in lora):
        raise RuntimeError("LoRA setup broken: base weights must be frozen and LoRA present")
    stream = None
    if pairs:
        stream = PairStream(pairs, load_split_manifest(manifest, manifest_sha), "train", cond_dir=cond_dir)
        if not len(stream):
            raise ValueError("no train-split pairs")
    config = {"backbone": backbone, "rank": rank, "lora_conv_in": lora_conv_in, "seed": seed, "crop": crop,
              "batch": batch, "accum": accum, "lr": lr, "manifest_sha": manifest_sha if pairs else None,
              "n_shards": len(stream) if stream is not None else None, "fixed_batch": fixed_batch,
              **({"cond": "cache"} if cond_dir is not None else {}), **({"device": device} if device != "cpu" else {}),
              "geo_channels": sm.n_geo}
    opt = torch.optim.AdamW(lora, lr=lr, weight_decay=0.0)
    start = 0
    if resume is not None:
        resume = Path(resume)
        side = _sidecar(resume)
        if not resume.is_file() or not side.is_file():
            raise ValueError(f"resume needs {resume} and its sidecar {side.name}")
        st = torch.load(side, map_location="cpu", weights_only=True)
        if st["ckpt_sha256"] != file_sha256(resume):
            raise ValueError(f"{resume.name} changed since its sidecar was written (sha256 mismatch)")
        if st["config"] != config:
            diff = sorted(k for k in config if st["config"].get(k) != config[k])
            raise ValueError(f"resume config mismatch on {diff}")
        state, _ = load_lora_file(resume)
        load_lora(root, state)
        opt.load_state_dict(st["opt"])
        start = int(st["step"])
        if start > steps:
            raise ValueError(f"checkpoint is at step {start}, past --steps {steps}")
    base_before = param_digest(frozen)
    lora_before = [p.detach().clone() for p in lora]
    ts = train_timesteps(sm)
    g = torch.Generator()
    fixed = None
    losses, t_start, micro = [], time.perf_counter(), 0
    bd_log: list[dict] = []
    low_cov = 0

    def save(step: int) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        ck = out_dir / f"lora_{backbone}_r{rank}_s{step}.safetensors"
        sha = save_lora_file(ck, lora_state_dict(root), {
            "format": "rv_diffuse_lora", "rank": str(rank), "lora_conv_in": str(lora_conv_in).lower(),
            "backbone": backbone, "step": str(step), "seed": str(seed), "geo_channels": str(sm.n_geo),
            "geo_config": json.dumps(dict(GEO_CONFIG), sort_keys=True),
            "split_sha": str(config["manifest_sha"] or DEFAULT_SPLIT_SHA)})
        tmp = _sidecar(ck).with_name(_sidecar(ck).name + ".tmp")
        torch.save({"step": step, "opt": opt.state_dict(), "ckpt_sha256": sha, "config": config,
                    "provenance": {"geo_config": dict(GEO_CONFIG), "split_sha": config["manifest_sha"] or DEFAULT_SPLIT_SHA}}, tmp)
        os.replace(tmp, _sidecar(ck))
        return ck

    sm.train()
    step = start
    ckpt = None
    for step in range(start, steps):
        if minutes is not None and time.perf_counter() - t_start > minutes * 60:
            break
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for k in range(accum):
            if fixed_batch and fixed is not None:
                items = fixed
            else:
                rng = np.random.default_rng([seed, step, k])
                items = [stream.sample(rng, crop) if stream is not None else
                         synthetic_batch(rng, 1, crop)[0] for _ in range(batch)]
            if stream is not None and synth_holes:
                hrng = np.random.default_rng([seed, step, k, 0x5A17])
                items = [punch_synthetic_holes(hrng, it) for it in items]
            fixed = items
            g.manual_seed(_micro_seed(seed, 0 if fixed_batch else step, 0 if fixed_batch else k))
            finetune_loss.last_breakdown = None
            loss = finetune_loss(sm, items, g, ts)
            bd = dict(finetune_loss.last_breakdown or {})
            bd_log.append(bd)
            if bd.get("gate02_cov", 0.0) < LOW_COVERAGE_FRAC and any("layer" in it for it in items):
                low_cov += 1
                print(json.dumps({"step": step, "micro": k, "low_coverage_02": bd.get("gate02_cov"),
                                  "note": "{0,2} px under 0.5% of the batch (logged, not skipped)"}), flush=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()     # unscaled; the sum is divided by accum once below (scaling inside backward
            total += float(loss.detach()) / accum   # re-rounds every op of the graph: Adam amplifies that noise
            micro += 1          # on near-zero grads, so accum=k of identical batches drifted from accum=1)
        if accum > 1:
            for q in lora:
                if q.grad is not None:
                    q.grad.div_(accum)
        opt.step()
        losses.append(total)
        if log_every and (step % log_every == 0):
            print(json.dumps({"step": step, "loss": round(total, 6), "s": round(time.perf_counter() - t_start, 2),
                              "rss_mb": peak_rss_mb()}), flush=True)
        if progress is not None:
            progress({"step": step + 1, "steps": steps, "loss": float(total),
                      "elapsed_s": round(time.perf_counter() - t_start, 3)})
        if out_dir is not None and save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            save(step + 1)
    sm.eval()
    done = start + len(losses)
    if out_dir is not None and losses:
        ckpt = save(done)
    secs = time.perf_counter() - t_start
    return {
        "backbone": backbone, "steps": len(losses), "start_step": start, "end_step": done, "losses": losses,
        "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
        "seconds": secs, "s_per_step": secs / len(losses) if losses else None, "micro_batches": micro,
        "accum": accum, "batch": batch, "crop": crop, "rank": rank, "lora_conv_in": lora_conv_in,
        "peak_rss_mb": peak_rss_mb(), "n_shards": len(stream) if stream is not None else None,
        "loss_breakdown_last": bd_log[-1] if bd_log else None, "low_coverage_02_batches": low_cov,
        "synth_holes": bool(synth_holes),
        "base_frozen": param_digest(frozen) == base_before,
        "lora_changed": any(not torch.equal(a, b.detach()) for a, b in zip(lora_before, lora)),
        "lora_params": sum(p.numel() for p in lora), "base_params": sum(p.numel() for p in frozen),
        "ckpt": str(ckpt) if ckpt else None, "timesteps": ts,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LoRA fine-tune of the RV smoother (CPU ok).")
    ap.add_argument("--backbone", default="tiny", help="'tiny' or a checkpoint name in checkpoints.json")
    ap.add_argument("--steps", type=int, default=10, help="optimizer steps in total (absolute when resuming)")
    ap.add_argument("--minutes", type=float, default=None, help="wall-clock cap")
    ap.add_argument("--batch", type=int, default=1, help="crops per micro-batch")
    ap.add_argument("--accum", type=int, default=4, help="micro-batches accumulated per optimizer step")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-conv-in", action="store_true", help="also put a LoRA on the UNet conv_in")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None, help="LoRA checkpoint dir (outside the repo)")
    ap.add_argument("--resume", default=None, help="a .safetensors checkpoint (+ its .state.pt sidecar) to continue")
    ap.add_argument("--save-every", type=int, default=0, help="also checkpoint every N optimizer steps")
    ap.add_argument("--weights-root", default=None, help="dir of fetched base weights (scripts/rv_diffuse_fetch.py)")
    ap.add_argument("--pairs", default=None, help="dir of NPZ pair shards (needs --manifest + --manifest-sha)")
    ap.add_argument("--manifest", default=None, help="frozen split manifest JSON (train/val by clip)")
    ap.add_argument("--manifest-sha", default=DEFAULT_SPLIT_SHA, help="pinned sha256 of the manifest (default: split v2)")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--summary", default=None, help="write the JSON summary here")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    sm = None
    if args.backbone != "tiny":
        sm = build(args.backbone, weights_root=args.weights_root, rank=args.rank, seed=args.seed,
                   min_free_gb=args.min_free_gb, lora_conv_in=args.lora_conv_in)
    print(json.dumps({"loaded": args.backbone, "rss_mb": peak_rss_mb(), "mem_avail_gb": mem_available_gb()}), flush=True)
    s = train(backbone=args.backbone, steps=args.steps, batch=args.batch, accum=args.accum, crop=args.crop, lr=args.lr,
              rank=args.rank, lora_conv_in=args.lora_conv_in, seed=args.seed, out=args.out, pairs=args.pairs,
              manifest=args.manifest, manifest_sha=args.manifest_sha, minutes=args.minutes, smoother=sm,
              weights_root=args.weights_root, resume=args.resume, save_every=args.save_every)
    summary = {k: v for k, v in s.items() if k != "losses"}
    summary["losses"] = [round(x, 6) for x in s["losses"]]
    print(json.dumps(summary), flush=True)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ok = all(math.isfinite(x) for x in s["losses"]) and s["base_frozen"] and s["lora_changed"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
