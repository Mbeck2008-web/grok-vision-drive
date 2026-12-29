#!/usr/bin/env python3
"""CLI for offline B36 LaneDrivableHead evaluation (strict JSON, cp1252-safe)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.eval_lane_drivable import evaluate_predictions, format_report_json
from python.train.lane_drivable import check_chase_cam_clip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline eval harness for B36 LaneDrivableHead (strict JSON).")
    ap.add_argument("--clip-dir", type=Path, action="append", default=[], help="Dashcam clip directory to check.")
    ap.add_argument("--prob-thresh", type=float, default=0.50, help="Drivable probability threshold.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write strict JSON report.")
    args = ap.parse_args(argv)

    rejected = []
    accepted = []
    for cdir in args.clip_dir:
        res = check_chase_cam_clip(cdir)
        if res["rejected"]:
            rejected.append(res)
        else:
            accepted.append(res)

    report = evaluate_predictions([], prob_thresh=args.prob_thresh)
    report["accepted_clips"] = [r["clip"] for r in accepted]
    report["rejected_clips"] = [r["clip"] for r in rejected]
    payload = format_report_json(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
