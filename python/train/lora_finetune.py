"""LoRA fine-tune backend launched by the Trainer UI (#448): `python -m python.train.lora_finetune`.

Launch argv built by #448 build_lora_argv:
    --dataset DIR --target {driving_lora,rv_diffusion_lora} --rank N --alpha F --lr F --epochs N
    --batch-size N --dtype fp32 --max-vram-gb F [--output-dir DIR]

Targets:
    rv_diffusion_lora  runs python -m gvd.rv_diffuse.lora_job as a subprocess and reads its status files.
    driving_lora       small FP32 LoRA adapters on the driving model (python.train.driving_lora).

Validation contract (#448 R4): the UI runs the launch command with `--gvd-validate-only` inserted
right after the module name, with GVD_VALIDATE_FD (inherited pipe fd) and GVD_VALIDATE_NONCE in the
environment. This backend runs the full parser and every post-parse check; if valid it writes
exactly "GVD_VALIDATE_OK <nonce>" to that fd and exits 0, with no side effects (no file writes, no
model loads, no torch import, no subprocesses, no sockets). Invalid input exits nonzero and writes
nothing to the pipe.

Outputs in the run dir, in the shape the #448 monitor reads:
    status.json       {"state": starting|running|completed|failed, "step", "epoch", "loss", "latest_checkpoint"}
    metrics.jsonl     one {"step", "epoch", "loss"} row per optimizer step
    run_summary.json  {"state", "final_step", "final_epoch", "latest_checkpoint"}
Export is FP32 only. Checkpoints are written atomically (tmp file + rename).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TARGETS = ("driving_lora", "rv_diffusion_lora")
DTYPE = "fp32"
MAX_VRAM_GB_CAP = 11.0
VALIDATE_FLAG = "--gvd-validate-only"
VALIDATE_OK_PREFIX = "GVD_VALIDATE_OK "
VALIDATE_FD_ENV = "GVD_VALIDATE_FD"
VALIDATE_NONCE_ENV = "GVD_VALIDATE_NONCE"
DRIVING_MODELS = ("tiny", "scene")
RV_TIERS = ("tiny", "small", "medium")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
DEFAULT_ALPHA = 16.0  # default of this CLI and of the #448 Trainer UI


class ConfigError(ValueError):
    """Invalid arguments (post-parse check failed)."""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m python.train.lora_finetune",
                                 description="GVD LoRA fine-tune backend (driving model or RV diffusion).")
    ap.add_argument(VALIDATE_FLAG, dest="gvd_validate_only", action="store_true",
                    help="Validate arguments, report GVD_VALIDATE_OK <nonce> on GVD_VALIDATE_FD, and exit.")
    ap.add_argument("--dataset", required=True, help="Dataset directory")
    ap.add_argument("--target", default="driving_lora", help="driving_lora or rv_diffusion_lora")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate (main driving trainer stays 1e-3)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dtype", default=DTYPE, help="fp32 only (GTX 1080 Ti Pascal)")
    ap.add_argument("--max-vram-gb", type=float, default=MAX_VRAM_GB_CAP)
    ap.add_argument("--output-dir", default=None, help="Run directory (default: <dataset>_lora_<target> beside it)")
    ap.add_argument("--dry-run", action="store_true", help="Print the run plan as JSON and exit without writing")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--steps", type=int, default=None, help="Override optimizer steps (default: epochs x batches)")
    ap.add_argument("--seed", type=int, default=0)
    # driving_lora
    ap.add_argument("--model", default="tiny", choices=DRIVING_MODELS, help="driving_lora base model")
    ap.add_argument("--base-ckpt", default=None, help="driving_lora base checkpoint to load before adapting")
    # rv_diffusion_lora
    ap.add_argument("--tier", default="small", help="rv_diffusion_lora tier: tiny | small | medium")
    ap.add_argument("--manifest", default=None, help="rv_diffusion_lora frozen split manifest for real pairs")
    ap.add_argument("--synthetic-pairs", action="store_true",
                    help="rv_diffusion_lora: smoke run on synthetic pairs (ignores dataset contents)")
    return ap


def _pos_finite(v: Any, name: str, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ConfigError(f"{name} must be a positive finite number, got {v!r}")
    if hi is not None and v > hi:
        raise ConfigError(f"{name} must be <= {hi}, got {v!r}")
    return float(v)


def _int_range(v: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ConfigError(f"{name} must be an int in [{lo}, {hi}], got {v!r}")
    return v


def default_output_dir(dataset: str, target: str) -> str:
    ds = Path(dataset).resolve()
    return str(ds.parent / f"{ds.name}_lora_{target}")


def check_config(ns: argparse.Namespace) -> dict[str, Any]:
    """All post-parse checks. Pure: reads the filesystem for existence/type only, writes nothing."""
    if ns.target not in TARGETS:
        raise ConfigError(f"unsupported target {ns.target!r}; supported targets: {list(TARGETS)}")
    if not isinstance(ns.dtype, str) or ns.dtype.lower() != DTYPE:
        raise ConfigError(f"dtype must be 'fp32' (export is FP32 only), got {ns.dtype!r}")
    _int_range(ns.rank, "rank", 1, 256)
    _pos_finite(ns.alpha, "alpha", 1024.0)
    _pos_finite(ns.lr, "lr", 1.0)
    _int_range(ns.epochs, "epochs", 1, 10000)
    _int_range(ns.batch_size, "batch-size", 1, 256)
    _pos_finite(ns.max_vram_gb, "max-vram-gb", MAX_VRAM_GB_CAP)
    if ns.steps is not None:
        _int_range(ns.steps, "steps", 1, 10_000_000)
    _int_range(ns.seed, "seed", 0, 2**31 - 1)
    if "\x00" in ns.dataset:
        raise ConfigError("dataset path contains NUL")
    ds = Path(ns.dataset)
    if not ds.is_dir():
        raise ConfigError(f"dataset {ns.dataset} is not a directory")
    out = ns.output_dir if ns.output_dir else default_output_dir(ns.dataset, ns.target)
    if "\x00" in out:
        raise ConfigError("output-dir path contains NUL")
    if Path(out).exists() and not Path(out).is_dir():
        raise ConfigError(f"output-dir {out} exists and is not a directory")
    if ns.target == "rv_diffusion_lora":
        if ns.tier not in RV_TIERS:
            raise ConfigError(f"tier must be one of {list(RV_TIERS)}, got {ns.tier!r}")
        if ns.manifest is not None and not Path(ns.manifest).is_file():
            raise ConfigError(f"manifest {ns.manifest} is not a file")
        if float(ns.alpha) != DEFAULT_ALPHA:
            raise ConfigError(
                f"rv_diffusion_lora does not support custom --alpha (got {ns.alpha:g}); "
                f"its LoRA job uses a fixed alpha equal to --rank. Use the default --alpha {DEFAULT_ALPHA:g}")
        if not ns.synthetic_pairs and not _has_npz(ds):
            raise ConfigError(_no_npz_message(ns.dataset))
    else:
        if ns.base_ckpt is not None and not Path(ns.base_ckpt).is_file():
            raise ConfigError(f"base-ckpt {ns.base_ckpt} is not a file")
    return {
        "dataset": str(ds),
        "target": ns.target,
        "rank": ns.rank,
        "alpha": float(ns.alpha),
        "lr": float(ns.lr),
        "epochs": ns.epochs,
        "batch_size": ns.batch_size,
        "dtype": DTYPE,
        "max_vram_gb": float(ns.max_vram_gb),
        "output_dir": out,
        "device": ns.device,
        "steps": ns.steps,
        "seed": ns.seed,
        "model": ns.model,
        "base_ckpt": ns.base_ckpt,
        "tier": ns.tier,
        "manifest": ns.manifest,
        "synthetic_pairs": bool(ns.synthetic_pairs),
    }


def _no_npz_message(dataset: str) -> str:
    return (f"dataset {dataset} has no .npz RV diffusion pairs; "
            "pass a directory of NPZ pairs or pass --synthetic-pairs explicitly for a smoke run")


def _has_npz(d: Path) -> bool:
    try:
        for p in d.rglob("*.npz"):
            if p.is_file():
                return True
    except OSError:
        return False
    return False


def _report_validate(ok: bool) -> int:
    if not ok:
        return 2
    fd_s = os.environ.get(VALIDATE_FD_ENV)
    nonce = os.environ.get(VALIDATE_NONCE_ENV)
    if fd_s is None or nonce is None:
        print("lora_finetune: --gvd-validate-only needs GVD_VALIDATE_FD and GVD_VALIDATE_NONCE", file=sys.stderr)
        return 3
    try:
        fd = int(fd_s)
        os.write(fd, (VALIDATE_OK_PREFIX + nonce).encode("ascii"))
    except (OSError, ValueError, UnicodeEncodeError):
        return 3
    return 0


# ---------------------------------------------------------------------------------------------
# Monitor files
# ---------------------------------------------------------------------------------------------

def _finite(o: Any) -> Any:
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(_finite(obj), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


class Monitor:
    def __init__(self, out: Path, config: dict):
        self.out = out
        self.config = config
        self.rows = 0

    def status(self, state: str, step: int, epoch: int, loss: float | None, ckpt: str | None = None,
               error: str | None = None) -> None:
        write_json_atomic(self.out / "status.json", {
            "state": state, "step": int(step), "epoch": int(epoch), "loss": loss,
            "latest_checkpoint": ckpt, "target": self.config["target"], "error": error,
            "config": self.config})

    def metric(self, step: int, epoch: int, loss: float | None, ckpt: str | None = None) -> None:
        row = {"step": int(step), "epoch": int(epoch), "loss": _finite(loss)}
        if ckpt:
            row["checkpoint"] = ckpt
        with open(self.out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        self.rows += 1

    def summary(self, state: str, step: int, epoch: int, ckpt: str | None, error: str | None = None) -> None:
        write_json_atomic(self.out / "run_summary.json", {
            "state": state, "final_step": int(step), "final_epoch": int(epoch),
            "latest_checkpoint": ckpt, "target": self.config["target"], "error": error})


# ---------------------------------------------------------------------------------------------
# driving_lora dataset
# ---------------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln, parse_constant=lambda c: float("nan")))
    return rows


def _clip_samples(clip: Path) -> list[tuple[str, list[float]]]:
    states = _read_jsonl(clip / "state.jsonl")
    frames = sorted(p for p in (clip / "raw" / "main").rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    out = []
    for i, fr in enumerate(frames):
        if i >= len(states):
            break
        st = states[i]
        try:
            lab = [float(st["wheel"]["steer"]), float(st["pedals"]["throttle"]), float(st["pedals"]["brake"])]
        except (KeyError, TypeError, ValueError):
            continue
        if all(math.isfinite(v) for v in lab):
            out.append((str(fr), lab))
    return out


def driving_samples(dataset: str) -> list[tuple[str, list[float]]]:
    """(image path, [steer, throttle, brake]) from a samples.jsonl dataset, one clip, or a dir of clips."""
    ds = Path(dataset)
    if (ds / "samples.jsonl").is_file():
        out = []
        for r in _read_jsonl(ds / "samples.jsonl"):
            img = Path(r["image"])
            if not img.is_absolute():
                img = ds / img
            lab = [float(r["steer"]), float(r["throttle"]), float(r["brake"])]
            if img.is_file() and all(math.isfinite(v) for v in lab):
                out.append((str(img), lab))
        return out
    if (ds / "state.jsonl").is_file() and (ds / "raw" / "main").is_dir():
        return _clip_samples(ds)
    out = []
    for sub in sorted(p for p in ds.iterdir() if p.is_dir()):
        if (sub / "state.jsonl").is_file() and (sub / "raw" / "main").is_dir():
            out.extend(_clip_samples(sub))
    return out


def _load_image(path: str, size: tuple[int, int] = (64, 48)):
    import cv2
    import numpy as np
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    arr = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)).astype(np.float32) / 255.0
    return arr


# ---------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------

def _steps_for(cfg: dict, n: int) -> tuple[int, int]:
    per_epoch = max(1, math.ceil(n / cfg["batch_size"]))
    steps = cfg["steps"] if cfg["steps"] is not None else cfg["epochs"] * per_epoch
    return steps, per_epoch


def plan(cfg: dict) -> dict:
    p = dict(cfg, dry_run=True)
    if cfg["target"] == "driving_lora":
        n = len(driving_samples(cfg["dataset"]))
        p["samples"] = n
        p["planned_steps"] = _steps_for(cfg, n)[0] if n else 0
    else:
        p["delegate"] = "python -m gvd.rv_diffuse.lora_job"
        p["rv_effective_alpha"] = float(cfg["rank"])
        p["planned_steps"] = cfg["steps"] if cfg["steps"] is not None else cfg["epochs"]
    return p


def run_driving(cfg: dict) -> int:
    import torch

    from python.train import driving_lora as D

    samples = driving_samples(cfg["dataset"])
    if not samples:
        raise ConfigError(f"dataset {cfg['dataset']} has no driving samples (samples.jsonl or clip state.jsonl + raw/main)")
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mon = Monitor(out, cfg)
    mon.status("starting", 0, 0, None)
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device cuda requested but CUDA is not available")
    torch.manual_seed(cfg["seed"])
    model = D.build_model(cfg["model"], cfg["base_ckpt"])
    D.inject_lora(model, cfg["rank"], cfg["alpha"])
    model.to(device).float()
    params = D.adapter_parameters(model)
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    steps, per_epoch = _steps_for(cfg, len(samples))
    bs = cfg["batch_size"]
    ckpt_path = out / "driving_lora_adapter.pt"
    last_loss = None
    step = 0
    try:
        mon.status("running", 0, 0, None)
        for step in range(1, steps + 1):
            idx = [((step - 1) * bs + j) % len(samples) for j in range(bs)]
            import numpy as np
            x = torch.from_numpy(np.stack([_load_image(samples[i][0]) for i in idx])).to(device)
            y = torch.tensor([samples[i][1] for i in idx], dtype=torch.float32, device=device)
            pred = model(x).float()
            loss = torch.nn.functional.mse_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())
            if not math.isfinite(last_loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            epoch = (step - 1) // per_epoch
            D.save_adapter(ckpt_path, D.adapter_state_dict(model),
                           {"rank": cfg["rank"], "alpha": cfg["alpha"], "step": step, "model": cfg["model"]})
            mon.metric(step, epoch, last_loss, str(ckpt_path))
            mon.status("running", step, epoch, last_loss, str(ckpt_path))
    except BaseException as e:
        epoch = max(0, (step - 1) // per_epoch)
        ck = str(ckpt_path) if ckpt_path.is_file() else None
        mon.status("failed", step, epoch, last_loss, ck, f"{type(e).__name__}: {e}")
        mon.summary("failed", step, epoch, ck, f"{type(e).__name__}: {e}")
        raise
    epoch = (steps - 1) // per_epoch
    mon.status("completed", steps, epoch, last_loss, str(ckpt_path))
    mon.summary("completed", steps, epoch, str(ckpt_path))
    print(json.dumps({"ok": True, "target": "driving_lora", "steps": steps,
                      "loss_last": last_loss, "checkpoint": str(ckpt_path)}), flush=True)
    return 0


def _read_obj(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def rv_command(cfg: dict) -> list[str]:
    """CLI argv for the existing RV diffusion LoRA job, run as a separate process."""
    steps = cfg["steps"] if cfg["steps"] is not None else cfg["epochs"]
    cmd = [
        sys.executable, "-m", "gvd.rv_diffuse.lora_job",
        "--output-dir", str(Path(cfg["output_dir"])),
        "--tier", str(cfg["tier"]),
        "--steps", str(steps),
        "--lr", repr(float(cfg["lr"])),
        "--rank", str(cfg["rank"]),
        "--batch", str(cfg["batch_size"]),
        "--seed", str(cfg["seed"]),
        "--device", str(cfg["device"]),
    ]
    if not cfg["synthetic_pairs"]:
        if not _has_npz(Path(cfg["dataset"])):
            raise ConfigError(_no_npz_message(cfg["dataset"]))
        root = Path(__file__).resolve().parents[2]
        manifest = cfg["manifest"] or str(root / "data" / "rv_diffuse_split_v2.json")
        cmd += ["--input-dir", str(cfg["dataset"]), "--manifest", str(manifest)]
    return cmd


def run_rv(cfg: dict) -> int:
    cmd = rv_command(cfg)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mon = Monitor(out, cfg)
    # Do not reuse a previous run's result if this child fails before writing one.
    result_path = out / "result.json"

    def result_stamp():
        try:
            st = result_path.stat()
        except OSError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    old_result = result_stamp()
    mon.status("starting", 0, 0, None)
    seen = {"step": 0}

    def poll_status() -> None:
        st = _read_obj(out / "status.json")
        if not st:
            return
        step = st.get("step")
        if isinstance(step, int) and not isinstance(step, bool) and step > seen["step"]:
            seen["step"] = step
            mon.metric(step, 0, st.get("loss"))

    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop(VALIDATE_FD_ENV, None)
    env.pop(VALIDATE_NONCE_ENV, None)
    proc = None
    try:
        # Keep this backend's stdout to its final JSON line.
        proc = subprocess.Popen(cmd, shell=False, env=env, stdout=2)
        while proc.poll() is None:
            poll_status()
            time.sleep(0.2)
        poll_status()
        rc = proc.wait()
    except BaseException as e:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        err = f"{type(e).__name__}: {e}"
        mon.status("interrupted" if isinstance(e, KeyboardInterrupt) else "failed", seen["step"], 0, None, None, err)
        mon.summary("interrupted" if isinstance(e, KeyboardInterrupt) else "failed", seen["step"], 0, None, err)
        raise

    fresh = old_result is None or result_stamp() != old_result
    res = (_read_obj(result_path) or {}) if fresh else {}
    child = _read_obj(out / "status.json") or {}
    ok = bool(rc == 0 and res.get("ok") is True)
    done = res.get("steps") if isinstance(res.get("steps"), int) else seen["step"]
    losses = res.get("losses") or []
    if losses:
        # The child may finish several steps between polls; its final result has every loss.
        metric_path = out / "metrics.jsonl"
        rows = []
        if metric_path.exists():
            rows = metric_path.read_text(encoding="utf-8").splitlines(keepends=True)
        previous = rows[:len(rows) - mon.rows]
        current = [json.dumps({"step": i, "epoch": 0, "loss": _finite(lv)}, allow_nan=False) + "\n"
                   for i, lv in enumerate(losses, start=1)]
        tmp = metric_path.with_name(metric_path.name + ".tmp")
        tmp.write_text("".join(previous + current), encoding="utf-8")
        os.replace(tmp, metric_path)
        mon.rows = len(losses)
    ckpt = res.get("ckpt")
    ckpt = str(ckpt) if ckpt else None
    if ckpt and not Path(ckpt).is_absolute():
        ckpt = str(out / ckpt)
    loss_last = res.get("loss_last")
    state = "completed" if ok else "failed"
    err = None if ok else str(res.get("error") or child.get("error") or
                              f"rv diffusion lora job failed (exit {rc})")
    mon.status(state, done, 0, loss_last, ckpt, err)
    mon.summary(state, done, 0, ckpt, err)
    print(json.dumps(_finite({"ok": ok, "target": "rv_diffusion_lora", "steps": done,
                              "loss_last": loss_last, "checkpoint": ckpt, "error": err}), allow_nan=False),
          flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    ns = ap.parse_args(argv)
    try:
        cfg = check_config(ns)
    except ConfigError as e:
        print(f"lora_finetune: {e}", file=sys.stderr)
        if ns.gvd_validate_only:
            return 2
        return 2
    if ns.gvd_validate_only:
        return _report_validate(True)
    try:
        if ns.dry_run:
            p = plan(cfg)
            if cfg["target"] == "driving_lora" and p["samples"] == 0:
                raise ConfigError(f"dataset {cfg['dataset']} has no driving samples")
            print(json.dumps(_finite(p), sort_keys=True, allow_nan=False), flush=True)
            return 0
        if cfg["target"] == "driving_lora":
            return run_driving(cfg)
        return run_rv(cfg)
    except ConfigError as e:
        print(f"lora_finetune: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"lora_finetune: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
