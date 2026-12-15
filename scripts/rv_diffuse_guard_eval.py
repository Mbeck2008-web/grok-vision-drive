#!/usr/bin/env python3
"""Offline guard eval on real Tracer val pairs: how many locked / hole pixels the DEFAULT RVSmoother.smooth changes.

Locked (GVD ruling 9:24 AM CT) = layers 1 (observed), 3 (memory), 4 (sky). True holes for the hole ACs = layers 0
(unfilled) + 2 (renderer hole fill). Also reports pair valid>0 (drawn, includes layer 2) for the #362 lock comparison.

  python scripts/rv_diffuse_guard_eval.py [--pairs DIR] [--backbone tiny|sdxs-512-dreamshaper] [--limit N]

Default pairs: $GVD_RV_VAL_SNAPSHOT or /workspace/gvd-data/rv_diffuse/zeroshot/val_snapshot/val. If the directory is
absent the script prints SKIP and exits 0. --backbone tiny = random-weight TinyBackbone with the rv+valid side conv
given random weights (worst case, no downloads); a checkpoint name needs the optional extra + fetched weights.
Prints one JSON line. smooth() runs with timeout_s=None so a slow CPU frame is measured, not replaced by the timeout fallback; fallbacks counts any fallback that still happened. numpy + OpenCV (+ torch for the model).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_PAIRS = "/workspace/gvd-data/rv_diffuse/zeroshot/val_snapshot/val"
LOCKED_LAYERS = (1, 3, 4)
HOLE_LAYERS = (0, 2)


def build(backbone: str, seed: int = 5):
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    if backbone == "tiny":
        import torch
        m = RVSmoother(TinyBackbone(seed=seed), seed=seed)
        m.enable_condition()
        with torch.no_grad():
            w = m.backbone.unet["conv_in"].lora_cond.weight
            w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(seed)) * 0.05)
        return m
    return RVSmoother.from_pretrained(backbone)


def evaluate(pairs: Path, backbone: str, limit: int | None = None) -> dict:
    from gvd.rv_diffuse.data import iter_pairs
    m = build(backbone)
    files = sorted(pairs.glob("*.npz"))[: limit or None]
    c = {k: 0 for k in ("locked", "locked_changed", "holes02", "holes02_changed", "drawn", "drawn_changed", "layer2",
                        "layer2_changed", "layer5", "layer5_changed")}
    fallbacks = 0
    from gvd.rv_diffuse import fallback as FB
    FB.reset_fallback_stats()
    for f in files:
        (q,) = list(iter_pairs(f))
        if "layer" not in q:
            continue
        rv, layer = q["rv"], q["layer"]
        out = m.smooth(rv, q["tri"], steps=1, timeout_s=None)   # offline measurement: do not let the runtime timeout hide the guard
        ch = (out != rv).any(-1)
        for name, mask in (("locked", np.isin(layer, LOCKED_LAYERS)), ("holes02", np.isin(layer, HOLE_LAYERS)),
                           ("drawn", q["valid"] > 0), ("layer2", layer == 2), ("layer5", layer == 5)):
            c[name] += int(mask.sum())
            c[name + "_changed"] += int(ch[mask].sum())
    fallbacks = FB.fallback_stats()["total"]
    res = {"pairs": len(files), "backbone": backbone, "fallbacks": fallbacks}
    for name in ("locked", "holes02", "drawn", "layer2", "layer5"):
        res[name + "_px"] = c[name]
        res[name + "_changed"] = c[name + "_changed"]
        res[name + "_changed_frac"] = round(c[name + "_changed"] / c[name], 6) if c[name] else None
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default=os.environ.get("GVD_RV_VAL_SNAPSHOT", DEFAULT_PAIRS))
    ap.add_argument("--backbone", default="tiny")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    pairs = Path(a.pairs)
    if not pairs.is_dir() or not any(pairs.glob("*.npz")):
        print(f"SKIP rv_diffuse_guard_eval: pairs absent ({pairs})")
        return 0
    print(json.dumps(evaluate(pairs, a.backbone, a.limit)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
