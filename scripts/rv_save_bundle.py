#!/usr/bin/env python3
"""Create or verify an offline 15 s Reality View bundle from a recorded drive."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ascii(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _reject(s):
    raise ValueError(f"non-finite JSON value {s}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Create or verify an offline 15 s Reality View bundle.")
    ap.add_argument("--enable", action="store_true", help="explicitly enable this offline producer")
    ap.add_argument("--clip", help="recorded clip directory")
    ap.add_argument("--out", help="new output bundle directory")
    ap.add_argument("--at-s", type=float, default=None,
                    help="spot time in simulation seconds from the first recorded frame; default: first full 15 s window")
    ap.add_argument("--cameras", default=None, help="comma-separated camera names; default: all recorded rig cameras")
    ap.add_argument("--stride", type=int, default=8, help="pixel sampling stride (default: 8)")
    ap.add_argument("--voxel-m", type=float, default=0.25, help="memory voxel size in metres (default: 0.25)")
    ap.add_argument("--max-points", type=int, default=200000, help="maximum saved points, up to 500000")
    ap.add_argument("--vehicle-jbeam", default=None, help="vehicle jbeam defining the reference node")
    ap.add_argument("--bev-snapshots", default=None,
                    help="optional JSONL file of #456 BEV snapshot v2 objects in world coordinates")
    ap.add_argument("--verify", default=None, help="verify and summarize an existing produced bundle")
    a = ap.parse_args(argv)
    try:
        if not a.enable:
            raise ValueError("RV bundle producer is opt-in; pass --enable")
        from python.viz import rv_bundle_producer as P

        if a.verify is not None:
            if a.clip or a.out or a.bev_snapshots:
                raise ValueError("--verify cannot be combined with --clip, --out or --bev-snapshots")
            b = P.load_produced_bundle(a.verify)
            result = P.summarize_bundle(b, a.verify, "verified")
        else:
            if not a.clip or not a.out:
                raise ValueError("--clip and --out are required")
            snaps = None
            if a.bev_snapshots:
                snaps = []
                with open(a.bev_snapshots, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            snaps.append(json.loads(line, parse_constant=_reject))
            result = P.produce_bundle(
                a.clip, a.out, enabled=True, at_s=a.at_s,
                cameras=None if a.cameras is None else a.cameras.split(","),
                stride=a.stride, voxel_m=a.voxel_m, max_points=a.max_points,
                vehicle_jbeam=a.vehicle_jbeam, bev_snapshots=snaps,
            )
        result["peak_rss_mib"] = P.peak_rss_mib()
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True))
        return 0
    except (ValueError, OSError, TypeError, KeyError) as exc:
        print(_ascii(f"error: {exc}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
