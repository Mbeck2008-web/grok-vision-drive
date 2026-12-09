"""Offline relabel: write a painted-lane label file beside state.jsonl.

Needs no BeamNG session: ego pos/dir come from state.jsonl and the paint
from each row's own level zip. A row is labelled only against the paint of
the map it was recorded on (``map``, else the ``segment`` prefix). A row
whose map has no paint source is skipped and counted, never labelled
against another map. gt.jsonl and an existing output are never touched.
Train with GVD_GT_FILE=<out>.

Label time is the main camera's capture time, not the state row's ``t``:
``cams.main.cap_est`` (the #299 per-camera capture stamp, on the perf or
sim_state clock of the ego reads) when the row has a usable stamp, else
``cams.main.t`` (wall clock, like ``t``). The ego pose is interpolated to
that time between the bracketing state rows: ``capture_stamp.ego_pose_at``
on the stamp's own clock for ``cap_est``, ``relabel_v103.frame_pose``
(bracket interpolation, else its back-extrapolation) for ``cams.main.t``.
Clocks are never converted. A row with no usable camera stamp keeps its own
pose. Each written row says which time it used (``tech.gt_time``), the
numeric capture time (``frame_t``) and the pose (``pose``).

    py -3 scripts/relabel_painted.py E:\\GVD_data\\scene_lanes --levels-dir D:\\BeamNG.tech\\...\\content\\levels
    py -3 scripts/relabel_painted.py ROOT --zip west_coast_usa=D:\\...\\west_coast_usa.zip --out gt_painted_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.data.capture_stamp import cam_stamp, ego_pose_at, stamp_clock_ok  # noqa: E402
from python.debug.lane_targets import lane_center_is_valid, tech_from_painted  # noqa: E402
from python.debug.painted_lanes import PaintedLanes, decals_from_level_zip, is_paint  # noqa: E402
from scripts.relabel_v103 import frame_pose  # noqa: E402

LABEL_CAM = "main"


def label_pose(
    rows: list[dict[str, Any]], k: int, cam: str = LABEL_CAM
) -> tuple[Any, Any, str, float | None, str, float | None]:
    """``(pos, dir, gt_time, frame_t, mode, alpha)`` for row ``k`` at camera ``cam``'s capture time.

    ``cap_est`` first (interpolated on the stamp's clock, never extrapolated,
    never converted), then ``cams.<cam>.t`` (relabel_v103 rule), then the row's
    own pose with ``gt_time`` ``state.t``.
    """
    row = rows[k]
    st = cam_stamp(row, cam)
    if st is not None and stamp_clock_ok(row, cam):
        pose = ego_pose_at(rows, k, st[1], st[3])
        if pose is not None:
            return pose["pos"], pose["dir"], f"cams.{cam}.cap_est", st[1], "interp", None
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams.get(cam), Mapping) else None
    tf = meta.get("t") if meta is not None else None
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    if (
        isinstance(tf, (int, float)) and not isinstance(tf, bool)
        and isinstance(ego.get("pos"), list) and isinstance(ego.get("dir"), list)
        and isinstance(row.get("t"), (int, float))
    ):
        try:
            pos, d, mode, al = frame_pose(rows, k, float(tf))
        except (KeyError, TypeError, ValueError, IndexError):
            pos = None
        if pos is not None:
            return pos, d, f"cams.{cam}.t", float(tf), mode, al
    return ego.get("pos"), ego.get("dir"), "state.t", None, "state", None


def map_of_row(row: Mapping[str, Any]) -> str:
    """Recorded map name, or ``""`` when the row does not say."""
    name = str(row.get("map") or "").strip()
    if name:
        return name
    seg = str(row.get("segment") or "").strip()
    return seg.split("#", 1)[0] if seg else ""


def zip_sources(pairs: list[str], levels_dir: str | None) -> dict[str, Path]:
    """``MAP=PATH`` (or a bare PATH named ``<map>.zip``) plus every zip in ``levels_dir``."""
    found: dict[str, Path] = {}
    if levels_dir:
        for path in sorted(Path(levels_dir).glob("*.zip")):
            found[path.stem] = path
    for item in pairs:
        name, sep, path = item.partition("=")
        if not sep:
            path, name = item, Path(item).stem
        found[name.strip()] = Path(path.strip())
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--zip", action="append", default=[], help="MAP=PATH to content/levels/<map>.zip; repeatable")
    ap.add_argument(
        "--levels-dir",
        default=None,
        help="Directory of level zips. Default $BNG_HOME/content/levels when BNG_HOME is set.",
    )
    ap.add_argument("--out", default="gt_painted.jsonl")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = root / args.out
    if out.name == "gt.jsonl" or out.exists():
        print(f"refusing to overwrite {out}", flush=True)
        return 2
    levels = args.levels_dir
    home = os.environ.get("BNG_HOME") or os.environ.get("BEAMNG_HOME")
    if levels is None and home:
        levels = str(Path(home) / "content" / "levels")
    sources = zip_sources(list(args.zip), levels)
    painted: dict[str, PaintedLanes | None] = {}

    def lanes_for(name: str) -> PaintedLanes | None:
        if name not in painted:
            path = sources.get(name)
            lanes = None
            if path is not None and path.is_file():
                lanes = PaintedLanes([d for d in decals_from_level_zip(path) if is_paint(d.get("material"))])
                if not lanes:
                    lanes = None
            painted[name] = lanes
            print(f"relabel map={name or '?'} paint_segments={0 if lanes is None else len(lanes.segs)}", flush=True)
        return painted[name]

    with open(root / "state.jsonl", encoding="utf-8") as src:
        rows = [json.loads(line) for line in src if line.strip()]

    n = good = 0
    skipped: Counter[str] = Counter()
    times: Counter[str] = Counter()
    with open(out, "x", encoding="utf-8") as dst:
        for k, row in enumerate(rows):
            n += 1
            name = map_of_row(row)
            lanes = lanes_for(name) if name else None
            if lanes is None:
                skipped[name or "<no map>"] += 1
                continue
            pos, direction, gt_time, frame_t, mode, al = label_pose(rows, k)
            times[gt_time] += 1
            tech = tech_from_painted(lanes.lane_at(pos, direction) if pos and direction else [])
            tech["gt_map"] = name
            tech["gt_time"] = gt_time
            good += int(lane_center_is_valid(tech["lane_gt_valid"]))
            rec = {"i": row.get("i"), "t": row.get("t"), "frame_t": frame_t,
                   "pose": {"mode": mode, "alpha": al, "pos": pos, "dir": direction}, "tech": tech}
            dst.write(json.dumps(rec) + "\n")
    print(
        f"relabel rows={n} labelled={n - sum(skipped.values())} valid_5_10m={good} "
        f"skipped_no_paint_source={sum(skipped.values())} {dict(skipped)} gt_time={dict(times)} -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
