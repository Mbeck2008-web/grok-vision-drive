#!/usr/bin/env python3
"""3D conditioning ablation on the 80 val pairs, per docs/rv_diffuse_3d_ablation_prereg.md (3D AC item 4).

Real conditioning = depth + bev from Tracer's #370 export cache (fused multi-camera 3D cloud), joined by file name.
Zeroed = no depth/bev. Metric: per-pair MSE vs target on real layers {0, 2} with target > 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gvd.rv_diffuse.data import LOCKED_LAYERS, load_pair  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="/workspace/gvd-data/rv_diffuse/pairs/val")
    ap.add_argument("--cond", default="/workspace/rv_cond_cache/val")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from gvd.rv_diffuse.model import RVSmoother

    sm = RVSmoother.from_pretrained(a.backbone, lora=a.lora, geo=True)
    files = sorted(Path(a.pairs).glob("*.npz"))
    rows, fb = [], {"real": {}, "zeroed": {}}
    locked_changed = 0
    t0 = time.perf_counter()
    for f in files:
        p = load_pair(f)[0]
        c = np.load(Path(a.cond) / f.name)
        depth = c["depth"].astype(np.float32)
        bev = c["bev"].astype(np.float32)
        m = np.isin(np.asarray(p["layer"]), (0, 2)) & (np.asarray(p["target"]) > 0).all(-1)
        lk = np.isin(np.asarray(p["layer"]), tuple(LOCKED_LAYERS))
        res = {}
        for arm, kw in (("real", dict(depth=depth, bev=bev)), ("zeroed", {})):
            out, st = sm.smooth(p["rv"], p["valid"], 1, seed=0, return_status=True, **kw)
            if st["fallback"]:
                fb[arm][st["reason"]] = fb[arm].get(st["reason"], 0) + 1
            locked_changed += int((np.asarray(out)[lk] != np.asarray(p["rv"])[lk]).any(-1).sum())
            res[arm] = (float(((np.asarray(out, np.float64) - np.asarray(p["target"], np.float64)) ** 2)[m].mean())
                        if m.any() else None, bool(st["fallback"]))
        rows.append({"pair": f.name, "gate_px": int(m.sum()), "real": res["real"], "zeroed": res["zeroed"]})
    paired = [r for r in rows if r["gate_px"] > 0 and not r["real"][1] and not r["zeroed"][1]]
    dr = np.array([r["real"][0] for r in paired])
    dz = np.array([r["zeroed"][0] for r in paired])
    diff = dz - dr
    rng = np.random.default_rng(0)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)]) if len(diff) else np.array([np.nan])
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(diff) else (None, None)
    helps = bool(len(diff) and dr.mean() < dz.mean() and lo > 0)
    summary = {
        "lora": a.lora, "label": "trained geo LoRA" if a.lora else "zero-shot, geo slice at zero init",
        "pairs": len(files), "paired_used": len(paired), "pairs_without_gate_px": sum(r["gate_px"] == 0 for r in rows),
        "mse_real_mean": float(dr.mean()) if len(diff) else None,
        "mse_zeroed_mean": float(dz.mean()) if len(diff) else None,
        "diff_zeroed_minus_real_mean": float(diff.mean()) if len(diff) else None,
        "bootstrap95": [lo, hi], "pairs_real_better": int((diff > 0).sum()),
        "fallbacks": fb, "locked_changed_px": locked_changed,
        "verdict": "conditioning helps" if helps else "conditioning not shown to help",
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
