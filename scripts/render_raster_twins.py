#!/usr/bin/env python3
"""Render raster twins for every (clip, i, cam) pair (offline, CPU). Output goes outside the repo.

Per pair: ``<out>/<clip>/<cam>/<i:06d>.png`` (visible classes, flat colours, 192x108) and ``.npz`` (class-id plane,
traffic instance plane, twin depth, and the hidden planes kept for metrics only), plus ``<out>/<clip>/twins.jsonl``
with (clip, i, cam, episode, how, pose_shift_m, stats).

    python scripts/render_raster_twins.py --clips <dir> --out <dir outside the repo, e.g. /data/gvd_argus/twins> [--decals decals.json] \
        [--cams main,wide,narrow] [--only clip_008] [--every 1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.raster import pair as P  # noqa: E402
from python.raster import twin as T  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decals", default=None)
    ap.add_argument("--cams", default="main,wide,narrow")
    ap.add_argument("--only", default=None)
    ap.add_argument("--every", type=int, default=1, help="render every k-th row")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if ROOT in out.parents or out == ROOT:
        raise SystemExit("twins go outside the repo")
    mp = T.MapIndex.from_fixtures(decals_path=a.decals)
    cams = a.cams.split(",")
    clips = sorted(p for p in Path(a.clips).iterdir() if (p / "state.jsonl").is_file())
    if a.only:
        clips = [c for c in clips if any(k in c.name for k in a.only.split(","))]
    t0, n = time.time(), 0
    for clip in clips:
        cp = P.pair_clip(P.load_clip(clip), cams=cams)
        (out / clip.name).mkdir(parents=True, exist_ok=True)
        with open(out / clip.name / "twins.jsonl", "w") as log:
            for p in cp.pairs:
                if p.pos is None or p.i % a.every:
                    continue
                tw = T.render_pair(clip, p, mp)
                paths = T.write_twin(tw, out / clip.name / p.cam, f"{p.i:06d}")
                log.write(json.dumps({"clip": p.clip, "i": p.i, "cam": p.cam, "episode": p.episode, "how": p.how,
                                      "pose_shift_m": p.pose_shift_m, **paths, "stats": tw.stats}) + "\n")
                n += 1
        print(f"{clip.name}: {n} twins so far ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
