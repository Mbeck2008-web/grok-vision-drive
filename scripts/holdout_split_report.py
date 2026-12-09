#!/usr/bin/env python3
"""Build the whole-clip holdout split of recording roots and write split + report (read-only on the data).

  python scripts/holdout_split_report.py --clips-dir <dir with clip_*/state.jsonl> --out <dir> \\
      [--holdout clip_026_long,clip_015_night] [--buffer-m 10] [--skip clip_025_junction]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    from python.train.holdout_split import DEFAULT_BUFFER_M, DEFAULT_HOLDOUT_CLIPS, split_by_clip, write_split
    from python.train.strip_sources import load_multi_source_rows

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--holdout", default=",".join(DEFAULT_HOLDOUT_CLIPS))
    ap.add_argument("--buffer-m", type=float, default=DEFAULT_BUFFER_M)
    ap.add_argument("--skip", default="", help="comma-separated clip folder prefixes to leave out (e.g. an incomplete clip)")
    args = ap.parse_args(argv)
    skip = tuple(s.strip() for s in args.skip.split(",") if s.strip())
    roots = sorted(p for p in args.clips_dir.iterdir()
                   if p.is_dir() and p.name.startswith("clip_") and (p / "state.jsonl").is_file()
                   and not any(p.name.startswith(s) for s in skip))
    if not roots:
        print(f"no clip_*/state.jsonl under {args.clips_dir}", file=sys.stderr)
        return 2
    rows, _meta = load_multi_source_rows(roots, holdout_source=roots[0])
    holdout = [h.strip() for h in args.holdout.split(",") if h.strip()]
    res = split_by_clip(rows, holdout, args.buffer_m)
    paths = write_split(res, rows, args.out)
    print(json.dumps({"roots": [r.name for r in roots], **res.report, "files": paths}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
