#!/usr/bin/env python3
"""Compare one KD student and one no-KD student on the same holdout.

Requires identical holdout frame ids, seed, epochs, teacher-cache hash, and n.
A mismatch raises. A single seed is reported as 'hint, not win'.

    py -3 scripts/eval_kd_ab.py --kd <kd.json> --nokd <nokd.json> --out <report.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.train.trainer2_distill import KdAbRun, kd_ab_report


def _run(payload: dict, *, arm: str) -> KdAbRun:
    return KdAbRun(
        holdout_frames=tuple(payload["holdout_frames"]),
        seed=int(payload["seed"]),
        epochs=int(payload["epochs"]),
        teacher_cache_hash=str(payload["teacher_cache_hash"]),
        arm=str(payload.get("arm") or arm),
        rms_8m=float(payload["rms_8m"]),
        rms_20m=float(payload["rms_20m"]),
        n=int(payload["n"]),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kd", required=True, help="JSON with holdout_frames, seed, epochs, teacher_cache_hash, rms_8m, rms_20m, n")
    ap.add_argument("--nokd", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--n-seeds", type=int, default=1)
    args = ap.parse_args(argv)
    kd = _run(json.loads(Path(args.kd).read_text(encoding="utf-8")), arm="kd")
    nokd = _run(json.loads(Path(args.nokd).read_text(encoding="utf-8")), arm="nokd")
    report = kd_ab_report(kd, nokd, n_seeds=int(args.n_seeds))
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
