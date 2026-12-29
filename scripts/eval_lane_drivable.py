#!/usr/bin/env python3
"""CLI for offline B36 LaneDrivableHead evaluation (strict JSON, cp1252-safe)."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.eval_lane_drivable import evaluate_predictions, format_report_json
from python.train.lane_drivable import check_chase_cam_clip


def _write_report_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as fh:
            tmp = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Offline eval harness for B36 LaneDrivableHead (strict JSON).",
        epilog="Exit codes: 0 when all clips are accepted; 2 when any clip is rejected, a --clip-dir is not an existing directory, or no --clip-dir is given.",
    )
    ap.add_argument(
        "--clip-dir", type=Path, action="append", required=True,
        help="Dashcam clip directory to check (required; may be repeated).",
    )
    ap.add_argument("--prob-thresh", type=float, default=0.50, help="Drivable probability threshold.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write strict JSON report.")
    args = ap.parse_args(argv)
    for cdir in args.clip_dir:
        if not cdir.is_dir():
            ap.error(f"--clip-dir is not an existing directory: {cdir}")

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
        _write_report_atomic(args.out_json, payload + "\n")
    print(payload, flush=True)
    return 2 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
