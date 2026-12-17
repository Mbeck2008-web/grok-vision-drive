#!/usr/bin/env python3
"""Benchmark opt-in per-camera spatial tokens (--sector-tokens) vs baseline SceneNet.

Measures across all 8 cameras (2272x192 strip, batch 1, eval, FP32):
* parameter counts (baseline vs sector_tokens, and projector alone);
* CPU ms per frame (min and median of ``--reps``, interleaved A/B);
* exact FP32 weight + state-ring + projector activation delta bytes and total VRAM
  estimate against the GTX 1080 Ti <= 4.0 GB vision budget;
* peak process RSS against the <= 12.0 GB supervisor CPU budget;
* CUDA peak allocation when a GPU is available (else ``cuda: none``).

  python scripts/bench_sector_tokens.py [--presets tiny,small] [--spec default] [--reps 10] [--threads 4] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIVE_VRAM_BUDGET_GB = 4.0
SUPERVISOR_RSS_BUDGET_GB = 12.0
LIVE_FRAME_MS = 100.0


def _peak_rss_gb() -> float:
    # Linux ru_maxrss is in KiB; macOS is bytes.
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0**3)
    return raw / (1024.0**2)


def bench_preset(preset: str, spec: str, reps: int) -> dict[str, Any]:
    import torch

    from python.train.model_size import PRESETS, scene_net_kwargs
    from python.train.scene_net import RESIDUAL_TOKENS, SceneNet

    out: dict[str, Any] = {"preset": preset, "spec": spec}
    nets: dict[bool, Any] = {}
    for on in (False, True):
        torch.manual_seed(0)
        nets[on] = SceneNet(
            sector_tokens=(spec if on else False),
            **scene_net_kwargs(preset),
        ).eval()

    img = torch.rand(1, 3, nets[True].canvas_h, nets[True].canvas_w)
    with torch.no_grad():
        runs = {
            on: (lambda n=net, s=net.initial_state(batch=1): n.forward_batch(img, 0.1, s))
            for on, net in nets.items()
        }
        times: dict[bool, list[float]] = {False: [], True: []}
        for fn in runs.values():
            fn()  # warm-up
        for _ in range(max(1, int(reps))):
            for on, fn in runs.items():
                t0 = time.perf_counter()
                fn()
                times[on].append((time.perf_counter() - t0) * 1000.0)

    p_base = sum(int(p.numel()) for p in nets[False].parameters())
    p_st = sum(int(p.numel()) for p in nets[True].parameters())
    p_proj = sum(int(p.numel()) for p in nets[True].sector_token_proj.parameters())
    cfg = nets[True].sector_tokens_cfg

    # Exact FP32 delta bytes: extra weights + ring-buffer delta (batch 1) + per-frame token activations.
    delta_weight_bytes = max(0, p_st - p_base) * 4
    delta_ring_bytes = max(0, nets[True].token_dim - nets[False].token_dim) * RESIDUAL_TOKENS * 4
    proj_act_bytes = (cfg.total_tokens * (nets[True].stem.out_channels + 2 * cfg.token_dim)) * 4
    est_added_vram_gb = (delta_weight_bytes + delta_ring_bytes + proj_act_bytes) / (1024.0**3)
    base_vram_gb = float(PRESETS[preset].est_vram_gb)
    est_total_vram_gb = base_vram_gb + est_added_vram_gb
    peak_rss_gb = _peak_rss_gb()

    out.update(
        {
            "cams": list(cfg.cams),
            "total_tokens": int(cfg.total_tokens),
            "token_dim": int(cfg.token_dim),
            "frame_token_width": int(cfg.total_dim),
            "params_baseline": p_base,
            "params_sector_tokens": p_st,
            "params_delta": p_st - p_base,
            "params_projector": p_proj,
            "ms_baseline": float(statistics.median(times[False])),
            "ms_sector_tokens": float(statistics.median(times[True])),
            "min_ms_baseline": float(min(times[False])),
            "min_ms_sector_tokens": float(min(times[True])),
            "added_ms": float(statistics.median(times[True]) - statistics.median(times[False])),
            "added_min_ms": float(min(times[True]) - min(times[False])),
            "delta_weight_bytes": int(delta_weight_bytes),
            "delta_ring_bytes": int(delta_ring_bytes),
            "proj_activation_bytes": int(proj_act_bytes),
            "preset_est_vram_gb": base_vram_gb,
            "est_added_vram_gb": float(est_added_vram_gb),
            "est_total_vram_gb": float(est_total_vram_gb),
            "peak_rss_gb": float(peak_rss_gb),
            "within_vram_budget": bool(est_total_vram_gb <= LIVE_VRAM_BUDGET_GB),
            "within_rss_budget": bool(peak_rss_gb <= SUPERVISOR_RSS_BUDGET_GB),
        }
    )

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        gpu_net = nets[True].to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            gpu_net.forward_batch(img.to(dev), 0.1, gpu_net.initial_state(device=dev, batch=1))
        torch.cuda.synchronize(dev)
        out["cuda_peak_gb"] = float(torch.cuda.max_memory_allocated(dev) / (1024.0**3))
        out["cuda"] = str(torch.cuda.get_device_name(dev))
    else:
        out["cuda"] = "none"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--presets", default="tiny,small", help="Comma-separated presets (default: tiny,small)")
    ap.add_argument("--spec", default="default", help="sector_tokens spec (default: 'default')")
    ap.add_argument("--reps", type=int, default=10, help="Timed reps per arm (default: 10)")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads (default: 4)")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    presets = [p.strip() for p in str(args.presets).split(",") if p.strip()]
    rows = [bench_preset(preset, str(args.spec), int(args.reps)) for preset in presets]
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    payload = {
        "threads": int(args.threads),
        "reps": int(args.reps),
        "load_avg": [round(float(v), 2) for v in load],
        "budgets": {
            "vram_gb": LIVE_VRAM_BUDGET_GB,
            "rss_gb": SUPERVISOR_RSS_BUDGET_GB,
            "live_frame_ms": LIVE_FRAME_MS,
        },
        "results": rows,
    }
    for r in rows:
        print(
            f"[{r['preset']}] tokens={r['total_tokens']}x{r['token_dim']}={r['frame_token_width']} | "
            f"params {r['params_baseline']:,} -> {r['params_sector_tokens']:,} (+{r['params_delta']:,}) | "
            f"cpu_ms med {r['ms_baseline']:.1f} -> {r['ms_sector_tokens']:.1f} ({r['added_ms']:+.1f} ms), "
            f"min {r['min_ms_baseline']:.1f} -> {r['min_ms_sector_tokens']:.1f} | "
            f"est_vram {r['est_total_vram_gb']:.3f}/{LIVE_VRAM_BUDGET_GB:.1f} GB ({'OK' if r['within_vram_budget'] else 'OVER'}) | "
            f"rss {r['peak_rss_gb']:.3f}/{SUPERVISOR_RSS_BUDGET_GB:.1f} GB ({'OK' if r['within_rss_budget'] else 'OVER'}) | "
            f"cuda={r['cuda']}"
        )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
