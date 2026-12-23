"""Training UI entrypoint for the Reality View diffusion LoRA fine-tune.

JSON-serializable config in, status JSON out, no log scraping needed by the caller:

    from gvd.rv_diffuse.lora_job import LoraTrainConfig, run_lora_job, describe_job
    cfg = LoraTrainConfig(input_dir="/data/pairs", output_dir="/scratch/lora", steps=200, tier="small")
    result = run_lora_job(cfg, progress=lambda st: None)

CLI (same config; flags override the --config JSON):
    python -m gvd.rv_diffuse.lora_job --config job.json
    python -m gvd.rv_diffuse.lora_job --input-dir DIR --output-dir DIR --steps 200 --lr 1e-4 --rank 8 --tier small

While running, <output_dir>/status.json is rewritten atomically after every optimizer step:
    {"state": "running"|"done"|"failed", "step", "steps", "loss", "elapsed_s", "config", "error", "result"}
The final summary is also written to <output_dir>/result.json.

Tiers (python.viz.rv_model_tiers names): small = sdxs-512-dreamshaper (live tier, <= 4 GB VRAM),
medium = sd15-inpaint-lcm (offline). "large" has no diffusion backbone here and is refused. "tiny" is the
pure-torch CPU stand-in for tests. A backbone id from checkpoints.json is accepted as-is.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable

TIER_BACKBONES = {"tiny": "tiny", "small": "sdxs-512-dreamshaper", "medium": "sd15-inpaint-lcm"}
STATUS_NAME = "status.json"
RESULT_NAME = "result.json"


@dataclass
class LoraTrainConfig:
    output_dir: str
    input_dir: str | None = None          # NPZ pair dir (None = synthetic pairs, smoke only)
    cond_dir: str | None = None           # #370 conditioning export root (depth + bev), joined by file name
    manifest: str | None = None           # frozen split manifest (required with input_dir)
    manifest_sha: str | None = None       # pinned sha256 (default: split v2 pin)
    tier: str = "small"                   # tiny | small | medium | backbone id
    steps: int = 10
    lr: float = 1e-4
    rank: int = 8
    batch: int = 1
    accum: int = 4
    crop: int = 256
    seed: int = 0
    device: str = "cpu"                   # cpu | cuda (cuda auto-falls back to cpu when unavailable if device="auto")
    weights_root: str | None = None
    resume: str | None = None
    save_every: int = 0
    minutes: float | None = None
    threads: int | None = None
    lora_conv_in: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LoraTrainConfig":
        names = {f.name for f in fields(cls)}
        if not isinstance(d, dict):
            raise ValueError(f"config must be a JSON object, got {type(d).__name__}")
        bad = sorted(set(d) - names)
        if bad:
            raise ValueError(f"unknown config keys {bad}; allowed {sorted(names)}")
        if not d.get("output_dir"):
            raise ValueError("output_dir is required")
        return cls(**d)


def resolve_backbone(tier: str) -> str:
    if tier in TIER_BACKBONES:
        return TIER_BACKBONES[tier]
    from gvd.rv_diffuse.weights import load_manifest  # local: keep import light
    cks = load_manifest()["checkpoints"]
    if tier in cks:
        return tier
    raise ValueError(f"tier must be one of {sorted(TIER_BACKBONES)} or a backbone id {sorted(cks)}, got {tier!r}")


def describe_job() -> dict[str, Any]:
    """JSON schema-ish description for the Training UI: fields, defaults, tier -> backbone map."""
    return {"fields": {f.name: (None if f.default is MISSING else f.default) for f in fields(LoraTrainConfig)},
            "required": [f.name for f in fields(LoraTrainConfig) if f.default is MISSING],
            "tiers": dict(TIER_BACKBONES), "status_file": STATUS_NAME, "result_file": RESULT_NAME,
            "devices": ["cpu", "cuda", "auto"]}


def _finite(o: Any) -> Any:
    """Copy of o with every non-finite float (NaN / +-inf) replaced by None, so strict JSON never carries NaN."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _dumps(obj: Any, **kw) -> str:
    return json.dumps(_finite(obj), allow_nan=False, **kw)


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _validate(cfg: LoraTrainConfig) -> None:
    if not cfg.output_dir:
        raise ValueError("output_dir is required")
    for name in ("steps", "rank", "batch", "accum", "crop"):
        v = getattr(cfg, name)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be an int >= 1, got {v!r}")
    if isinstance(cfg.lr, bool) or not isinstance(cfg.lr, (int, float)) or not (math.isfinite(cfg.lr) and cfg.lr > 0):
        raise ValueError(f"lr must be a positive finite number, got {cfg.lr!r}")
    if cfg.device not in ("cpu", "cuda", "auto"):
        raise ValueError(f"device must be cpu, cuda or auto, got {cfg.device!r}")
    if cfg.input_dir is not None and not Path(cfg.input_dir).is_dir():
        raise ValueError(f"input_dir {cfg.input_dir} is not a directory")
    if cfg.input_dir is not None and not cfg.manifest:
        raise ValueError("input_dir (real pairs) needs manifest (frozen split by clip)")
    if cfg.cond_dir is not None and cfg.input_dir is None:
        raise ValueError("cond_dir only applies to real pairs (input_dir)")
    if cfg.cond_dir is not None and not Path(cfg.cond_dir).is_dir():
        raise ValueError(f"cond_dir {cfg.cond_dir} is not a directory")
    if cfg.minutes is not None and (isinstance(cfg.minutes, bool) or not isinstance(cfg.minutes, (int, float))
                                    or not math.isfinite(cfg.minutes) or cfg.minutes <= 0):
        raise ValueError(f"minutes must be a positive finite number or None, got {cfg.minutes!r}")
    if cfg.threads is not None and (isinstance(cfg.threads, bool) or not isinstance(cfg.threads, int) or cfg.threads < 1):
        raise ValueError(f"threads must be an int >= 1 or None, got {cfg.threads!r}")
    if isinstance(cfg.save_every, bool) or not isinstance(cfg.save_every, int) or cfg.save_every < 0:
        raise ValueError(f"save_every must be an int >= 0, got {cfg.save_every!r}")
    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int) or cfg.seed < 0:
        raise ValueError(f"seed must be an int >= 0, got {cfg.seed!r}")
    if not isinstance(cfg.output_dir, (str, os.PathLike)):
        raise ValueError(f"output_dir must be a path string, got {cfg.output_dir!r}")


def run_lora_job(cfg: LoraTrainConfig | dict, progress: Callable[[dict], None] | None = None) -> dict:
    """Run one LoRA fine-tune job. Returns a JSON-serializable result dict (also written to result.json).

    Never raises for a training failure: state "failed" with "error" is returned and written to status.json.
    Bad config raises ValueError before anything is written.
    """
    if isinstance(cfg, dict):
        cfg = LoraTrainConfig.from_dict(cfg)
    _validate(cfg)
    backbone = resolve_backbone(cfg.tier)
    import torch

    from gvd.rv_diffuse import train as T

    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out = T.check_out_dir(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.threads:
        torch.set_num_threads(int(cfg.threads))
    cjd = cfg.to_dict() | {"backbone": backbone, "device_used": device}
    t0 = time.perf_counter()
    status = {"state": "running", "step": 0, "steps": cfg.steps, "loss": None, "elapsed_s": 0.0,
              "config": cjd, "error": None, "result": None}
    _write_json(out / STATUS_NAME, status)

    def on_step(ev: dict) -> None:
        status.update(_finite(ev))
        _write_json(out / STATUS_NAME, status)
        if progress is not None:
            progress(dict(status))

    try:
        sm = None
        if backbone != "tiny":
            sm = T.build(backbone, weights_root=cfg.weights_root, rank=cfg.rank, seed=cfg.seed,
                         lora_conv_in=cfg.lora_conv_in)
        kw = {}
        if cfg.manifest_sha:
            kw["manifest_sha"] = cfg.manifest_sha
        s = T.train(backbone=backbone, steps=cfg.steps, batch=cfg.batch, accum=cfg.accum, crop=cfg.crop, lr=cfg.lr,
                    rank=cfg.rank, lora_conv_in=cfg.lora_conv_in, seed=cfg.seed, out=str(out), pairs=cfg.input_dir,
                    manifest=cfg.manifest, weights_root=cfg.weights_root, minutes=cfg.minutes, smoother=sm,
                    resume=cfg.resume, save_every=cfg.save_every, cond_dir=cfg.cond_dir, device=device,
                    progress=on_step, **kw)
        res = {k: v for k, v in s.items() if k != "losses"}
        finite = all(math.isfinite(x) for x in s["losses"])
        res["losses"] = [round(float(x), 6) if math.isfinite(x) else None for x in s["losses"]]
        res["ok"] = bool(finite and s["base_frozen"] and s["lora_changed"])
        res["config"] = cjd
        res = _finite(json.loads(_dumps(res, default=str)))
        status.update(state="done" if res["ok"] else "failed", result=res,
                      error=None if res["ok"] else "non-finite loss, base changed, or LoRA unchanged")
    except Exception as e:  # report, never leave status "running"
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(), "config": cjd}
        status.update(state="failed", error=res["error"], result=res)
    status["elapsed_s"] = round(time.perf_counter() - t0, 3)
    _write_json(out / RESULT_NAME, res)
    _write_json(out / STATUS_NAME, status)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reality View diffusion LoRA job (Training UI entrypoint).")
    ap.add_argument("--config", default=None, help="JSON config file (LoraTrainConfig fields)")
    ap.add_argument("--describe", action="store_true", help="print the config description JSON and exit")
    for name in ("input-dir", "output-dir", "cond-dir", "manifest", "manifest-sha", "tier", "device",
                 "weights-root", "resume"):
        ap.add_argument(f"--{name}", default=None)
    for name in ("steps", "rank", "batch", "accum", "crop", "seed", "save-every", "threads"):
        ap.add_argument(f"--{name}", type=int, default=None)
    for name in ("lr", "minutes"):
        ap.add_argument(f"--{name}", type=float, default=None)
    ap.add_argument("--lora-conv-in", action="store_true", default=None)
    a = ap.parse_args(argv)
    if a.describe:
        print(_dumps(describe_job(), indent=2, sort_keys=True))
        return 0
    d = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else {}
    if not isinstance(d, dict):
        raise ValueError(f"--config must hold a JSON object, got {type(d).__name__}")
    for k, v in vars(a).items():
        if k not in ("config", "describe") and v is not None:
            d[k] = v
    res = run_lora_job(LoraTrainConfig.from_dict(d))
    print(_dumps({k: res.get(k) for k in ("ok", "ckpt", "steps", "loss_last", "error")}), flush=True)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as e:  # bad config: clean message, rc 2, no traceback
        print(_dumps({"ok": False, "error": f"ValueError: {e}"}), flush=True)
        raise SystemExit(2)
