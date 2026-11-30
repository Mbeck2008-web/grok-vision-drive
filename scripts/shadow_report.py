#!/usr/bin/env python3
"""B4 shadow grader (report-only): score one --no-engage drive log against painted GT.

    py -3 scripts/shadow_report.py <GVD_DATA_DIR>/logs/shadow_<stamp>.jsonl --json report.json

Exit 0 with ``UNPROVEN (report-only)`` when scored; exit 2 with ``REFUSED``
lines when the log may not be scored. See ``python/debug/shadow_summary.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log", help="--drive-log file written with --drive-log-gt --no-engage")
    p.add_argument("--json", default="", help="Write the report here.")
    args = p.parse_args(argv)
    from python.debug import shadow_summary
    from python.debug.drive_log_report import load_jsonl

    rows, bad = load_jsonl(Path(args.log))
    rep = shadow_summary.grade(rows, is_descendant=shadow_summary.git_is_descendant)
    rep["bad_lines"] = bad
    print(shadow_summary.render(rep), flush=True)
    if bad:
        print(f"  unreadable lines: {bad}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return 2 if rep["refused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
