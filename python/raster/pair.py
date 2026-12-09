"""(clip, i, cam) pairing, capture-stamp ego pose, respawn episodes and the coverage table.

Piece 1 of ``gvd-argus-raster-spec.md``. Offline only: nothing in ``run_vision``, ``perception``, ``planning``,
``control`` or ``runtime`` imports this, and it does not depend on ``raster/sim.py``.

Join. A recorded clip folder holds ``state.jsonl`` (one row per tick, with ``cams.<cam>`` entries for the colour
frame and ``<cam>_depth`` / ``<cam>_sem``), ``gt.jsonl`` (lane_gt per tick), and optionally ``cuts.jsonl`` and
``clip_tags.json``. One ``Pair`` is made per ``(clip, i, cam)`` for every colour cam that has a row. Rows join
on ``i`` and ``cam`` only; ``t`` is never a join key (a gt row with the right ``t`` and another ``i`` is an orphan).
A duplicate ``i`` in the state rows, or in the gt rows, raises ``DuplicateKeyError``: nothing silently picks one.

Pose. The pair's ego pose is the pose at the frame's capture stamp (``cap_est``, with the bracket's half width
as ``unc_m``), interpolated between the clip's own ego reads with ``capture_stamp.ego_pose_at``, not the pose at
row ``t``. In real clips the stamp runs 55-426 ms before row ``t``, so the two differ by up to 5.7 m. This is
``capture_stamp.pose_bracket`` with one change: ``pose_bracket`` looks only 2 rows back, which leaves frames whose
stamp is 3+ ticks old unstamped; here the row holding the stamp is found first (up to 12 rows back) and
``ego_pose_at`` is called there. Same rules otherwise: no extrapolation, no clock conversion, an unknown clock, a
missing stamp, or a stamp no pair of ego reads brackets gives the row's own pose, marked ``how="unstamped"``.

Episodes. A respawn teleports the car. ``segment`` does not change across a respawn in real clips (clip_026 is
``west_coast_usa#0`` throughout), so the signal is the pose: consecutive rows whose XY distance exceeds

    JUMP_BASE_M + JUMP_SPEED_MPS * min(dt, JUMP_DT_CAP_S)        (30 m + 70 m/s * min(dt, 1 s))

start a new episode. Measured on the 8 box clips (3580 rows): the largest ordinary step is 7.0 m (dt 0.14 s,
0.076-0.592 s overall); the two clip_026 respawns are 558.7 m (dt 194.6 s) and 1906.9 m (dt 58.9 s). The
``dt`` cap matters because a respawn takes tens of seconds: an allowance that grew with the gap (the
``speed * dt + 2 m`` rule in ``relabel_v103``) would reach 1242 m for the first one and miss it. A change of
``segment`` also starts an episode. Poses are never interpolated across an episode boundary (the first frame
after a respawn has a stamp from before the cut, so it is unstamped). ``cuts.jsonl`` (``action: "respawn"`` at the
last row before the jump) is a cross-check only: ``Episode.logged``.

Coverage. ``coverage_table`` gives one row per clip plus TOTAL: rows, span, core cams (``cam_rows`` in the json has
rows per cam, side cams included), pairs, episodes, ego-lane valid
at 5 m (``lane_gt_valid[0]``), paint and double-yellow (``line_yellowblack``) within 60 m of the pair pose (XY,
point to segment; needs a ``PaintIndex``, else null), traffic rows, stamped / unstamped frames, the row-t vs
stamp pose shift (p50 / p95 / max), missing cam rows, gt orphans, and gt rows whose ``t`` differs from the
state row's. ``write_coverage`` writes ``coverage.md`` and ``coverage.json``.

    python -m python.raster.pair CLIPS_DIR --out DIR [--paint FIXTURE.json.gz]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from python.data import capture_stamp as cs

JUMP_BASE_M = 30.0
JUMP_SPEED_MPS = 70.0
JUMP_DT_CAP_S = 1.0
PAINT_RADIUS_M = 60.0
STAMP_SEARCH_ROWS = 12
GT_T_TOL_S = 1e-6
# A cam seen on at least this fraction of rows is a core cam: a row without it is a missing cam row. Real clips
# render main / wide / narrow on every tick and the side cams (pillar*, repeat*, rear) on some ticks only, so a
# row without a side cam is not a gap. With an explicit ``cams=`` every named cam is core.
CORE_CAM_MIN_FRACTION = 0.5
DOUBLE_YELLOW_MATERIAL = "line_yellowblack"
EXTRA_SUFFIXES = ("_depth", "_sem")
DEFAULT_PAINT_FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "painted" / "west_coast_usa_v103_rows.json.gz"


class PairError(ValueError):
    """A clip that cannot be paired."""


class DuplicateKeyError(PairError):
    """Two rows share one join key."""


@dataclass
class ClipData:
    name: str
    state: list[dict[str, Any]]
    gt: list[dict[str, Any]] = field(default_factory=list)
    cuts: list[dict[str, Any]] = field(default_factory=list)
    quality: str | None = None


@dataclass(frozen=True)
class Episode:
    index: int
    i0: int
    i1: int
    rows: int
    start_reason: str  # "start" | "jump" | "segment"
    jump_m: float | None
    logged: bool | None  # jump only: cuts.jsonl has a respawn at the last row before it


@dataclass
class Pair:
    clip: str
    i: int
    cam: str
    episode: int
    t: float | None  # the row's t (never used to join)
    file: str | None
    depth_file: str | None
    sem_file: str | None
    how: str  # "stamped" | "unstamped" | "no_pose"
    pos: list[float] | None  # ego pose at the capture stamp (row pose when unstamped)
    dir: list[float] | None
    unc_m: float | None
    cap_est: float | None
    row_pos: list[float] | None
    pose_shift_m: float | None  # stamped only: XY distance between the stamp pose and the row-t pose
    has_gt: bool
    lane5_valid: bool | None


@dataclass
class ClipPairs:
    clip: str
    pairs: list[Pair]
    episodes: list[Episode]
    missing: list[tuple[int, str]]
    coverage: dict[str, Any]


# ----------------------------------------------------------------------------------------- loading
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)  # accepts the bare NaN the recorder writes in gt.jsonl
            except ValueError as exc:
                raise PairError(f"{path.name} line {number}: {exc}") from None
            if isinstance(obj, dict):
                out.append(obj)
    return out


def load_clip(path: Path | str) -> ClipData:
    """Read one clip folder. ``state.jsonl`` is required; ``gt.jsonl``, ``cuts.jsonl``, ``clip_tags.json`` are not."""
    root = Path(path)
    state = root / "state.jsonl"
    if not state.is_file():
        raise FileNotFoundError(f"{root}: no state.jsonl")
    gt = _read_jsonl(root / "gt.jsonl") if (root / "gt.jsonl").is_file() else []
    cuts = _read_jsonl(root / "cuts.jsonl") if (root / "cuts.jsonl").is_file() else []
    quality = None
    tags = root / "clip_tags.json"
    if tags.is_file():
        try:
            quality = json.loads(tags.read_text(encoding="utf-8")).get("quality")
        except (ValueError, AttributeError):
            quality = None
    return ClipData(name=root.name, state=_read_jsonl(state), gt=gt, cuts=cuts, quality=quality)


# ----------------------------------------------------------------------------------------- helpers
def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _row_index(row: Mapping[str, Any], clip: str, what: str) -> int:
    value = row.get("i")
    if isinstance(value, bool) or not isinstance(value, int):
        raise PairError(f"{clip}: a {what} row has no integer i: {value!r}")
    return value


def _sorted_unique(rows: Sequence[Mapping[str, Any]], clip: str, what: str) -> list[Mapping[str, Any]]:
    seen: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        i = _row_index(row, clip, what)
        if i in seen:
            raise DuplicateKeyError(f"{clip}: duplicate {what} row i={i}")
        seen[i] = row
    return [seen[i] for i in sorted(seen)]


def _row_xyz(row: Mapping[str, Any]) -> list[float] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    pos = ego.get("pos")
    if not isinstance(pos, Sequence) or len(pos) < 3:
        return None
    vals = [_finite(v) for v in pos[:3]]
    return None if any(v is None for v in vals) else [float(v) for v in vals]  # type: ignore[arg-type]


def _row_dir(row: Mapping[str, Any]) -> list[float] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    d = ego.get("dir")
    if not isinstance(d, Sequence) or len(d) < 3:
        return None
    vals = [_finite(v) for v in d[:3]]
    return None if any(v is None for v in vals) else [float(v) for v in vals]  # type: ignore[arg-type]


def _quantile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(math.ceil(p * len(ordered))) - 1))]


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    return {"n": len(values), "p50": round(_quantile(values, 0.5), 3), "p95": round(_quantile(values, 0.95), 3),
            "max": round(max(values), 3)}


# ----------------------------------------------------------------------------------------- episodes
def detect_episodes(
    rows: Sequence[Mapping[str, Any]], cuts: Iterable[Mapping[str, Any]] = (), clip: str = "clip"
) -> list[Episode]:
    """Split ordered rows at respawns (a pose jump, see the module docstring) or a ``segment`` change."""
    ordered = sorted(rows, key=lambda r: _row_index(r, clip, "state"))
    if not ordered:
        return []
    logged_at = {int(c["i"]) for c in cuts if c.get("action") == "respawn" and isinstance(c.get("i"), int)}
    starts: list[tuple[int, str, float | None, bool | None]] = [(0, "start", None, None)]
    for k in range(1, len(ordered)):
        a, b = ordered[k - 1], ordered[k]
        pa, pb = _row_xyz(a), _row_xyz(b)
        ta, tb = _finite(a.get("t")), _finite(b.get("t"))
        if pa is not None and pb is not None:
            dt = 0.0 if ta is None or tb is None else max(0.0, tb - ta)
            dist = math.dist(pa[:2], pb[:2])
            if dist > JUMP_BASE_M + JUMP_SPEED_MPS * min(dt, JUMP_DT_CAP_S):
                starts.append((k, "jump", dist, int(a["i"]) in logged_at))
                continue
        if a.get("segment") != b.get("segment"):
            starts.append((k, "segment", None, None))
    episodes = []
    for n, (k, reason, jump, logged) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(ordered)
        episodes.append(Episode(index=n, i0=int(ordered[k]["i"]), i1=int(ordered[end - 1]["i"]), rows=end - k,
                                start_reason=reason, jump_m=jump, logged=logged))
    return episodes


# ----------------------------------------------------------------------------------------- pose
def _pose_at(rows: Sequence[Mapping[str, Any]], k: int, t: float, clock: str) -> dict[str, Any] | None:
    """``capture_stamp.ego_pose_at`` at the row whose ego read most recently precedes ``t``."""
    for j in range(k, max(-1, k - STAMP_SEARCH_ROWS - 1), -1):
        s = cs.sample_time(rows[j], clock)
        if s is not None and s <= t:
            return cs.ego_pose_at(rows, j, t, clock)
    return None


def stamped_pose(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Poses over the frame's capture bracket within ``rows`` (one episode), or None (unstamped)."""
    row = rows[k]
    st = cs.cam_stamp(row, cam)
    if st is None or not cs.stamp_clock_ok(row, cam):
        return None
    lo, est, hi, clock = st
    pad = 0.0
    if clock == cs.CLOCK_PERF:
        win = cs.ego_window(row)
        if win is None:
            return None
        pad = 0.5 * (win[1] - win[0])
    poses = [_pose_at(rows, k, t, clock) for t in (lo - pad, est, hi + pad)]
    if any(p is None for p in poses):
        return None
    unc = 0.5 * math.dist(poses[0]["pos"][:2], poses[2]["pos"][:2])  # type: ignore[index]
    return {"pose": poses[1], "unc_m": unc, "est": est}


# ----------------------------------------------------------------------------------------- paint
class PaintIndex:
    """Painted-line segments (all paint, and the double-yellow band) for the coverage columns."""

    def __init__(self, all_paint: Any, double_yellow: Any) -> None:
        self._all = all_paint
        self._dy = double_yellow

    @classmethod
    def from_decals(cls, decals: Iterable[Mapping[str, Any]]) -> "PaintIndex":
        from python.debug.painted_lanes import PaintedLanes

        decals = [dict(d) for d in decals]
        return cls(PaintedLanes(decals), PaintedLanes([d for d in decals if d.get("material") == DOUBLE_YELLOW_MATERIAL]))

    @classmethod
    def from_fixture(cls, path: Path | str = DEFAULT_PAINT_FIXTURE) -> "PaintIndex":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return cls.from_decals(json.load(handle)["decals"])

    @staticmethod
    def _near(lanes: Any, pos: Sequence[float], radius: float) -> bool:
        import numpy as np

        segs = lanes.segs
        if not len(segs):
            return False
        x, y = float(pos[0]), float(pos[1])
        a, b = segs[:, :2], segs[:, 3:5]
        keep = ((np.minimum(a[:, 0], b[:, 0]) - radius <= x) & (np.maximum(a[:, 0], b[:, 0]) + radius >= x)
                & (np.minimum(a[:, 1], b[:, 1]) - radius <= y) & (np.maximum(a[:, 1], b[:, 1]) + radius >= y))
        if not keep.any():
            return False
        a, b = a[keep], b[keep]
        ab = b - a
        denom = np.maximum((ab * ab).sum(axis=1), 1e-12)
        u = np.clip(((np.asarray([x, y]) - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
        nearest = a + ab * u[:, None]
        return bool((np.hypot(nearest[:, 0] - x, nearest[:, 1] - y) <= radius).any())

    def paint_within(self, pos: Sequence[float], radius: float = PAINT_RADIUS_M) -> bool:
        return self._near(self._all, pos, radius)

    def double_yellow_within(self, pos: Sequence[float], radius: float = PAINT_RADIUS_M) -> bool:
        return self._near(self._dy, pos, radius)


# ----------------------------------------------------------------------------------------- pairing
def _cam_entry(row: Mapping[str, Any], cam: str) -> Mapping[str, Any] | None:
    cams = row.get("cams")
    entry = cams.get(cam) if isinstance(cams, Mapping) else None
    return entry if isinstance(entry, Mapping) else None


def _file(entry: Mapping[str, Any] | None) -> str | None:
    value = None if entry is None else entry.get("file")
    return value if isinstance(value, str) else None


def pair_clip(data: ClipData, cams: Sequence[str] | None = None, paint: PaintIndex | None = None) -> ClipPairs:
    """Pair every ``(clip, i, cam)``, with the capture-stamp pose, the episode, and the clip's coverage row."""
    clip = data.name
    rows = _sorted_unique(data.state, clip, "state")
    gt_rows = _sorted_unique(data.gt, clip, "gt")
    gt_by_i = {int(g["i"]): g for g in gt_rows}
    known = {int(r["i"]) for r in rows}
    gt_orphans = sum(1 for i in gt_by_i if i not in known)
    seen_rows: dict[str, int] = {}
    for row in rows:
        cam_map = row.get("cams")
        if not isinstance(cam_map, Mapping):
            continue
        for cam in cam_map:
            if not str(cam).endswith(EXTRA_SUFFIXES) and _cam_entry(row, str(cam)) is not None:
                seen_rows[str(cam)] = seen_rows.get(str(cam), 0) + 1
    if cams is None:
        cam_list = sorted(seen_rows)
        core = {c for c, n in seen_rows.items() if n >= CORE_CAM_MIN_FRACTION * len(rows)}
    else:
        cam_list = [str(c) for c in cams]
        core = set(cam_list)
    episodes = detect_episodes(rows, data.cuts, clip)
    pairs: list[Pair] = []
    missing: list[tuple[int, str]] = []
    gt_t_mismatch = lane5_rows = gt_joined = traffic_rows = 0
    paint_rows = dy_rows = 0
    spans: list[float] = []
    k_global = 0
    for ep in episodes:
        ep_rows = rows[k_global:k_global + ep.rows]
        for k, row in enumerate(ep_rows):
            i = int(row["i"])
            g = gt_by_i.get(i)
            lane5: bool | None = None
            if g is not None:
                gt_joined += 1
                gt_t, row_t = _finite(g.get("t")), _finite(row.get("t"))
                if gt_t is not None and row_t is not None and abs(gt_t - row_t) > GT_T_TOL_S:
                    gt_t_mismatch += 1
                tech = g.get("tech") if isinstance(g.get("tech"), Mapping) else {}
                valid = tech.get("lane_gt_valid")
                lane5 = bool(isinstance(valid, Sequence) and len(valid) > 0 and _finite(valid[0]) == 1.0)
                lane5_rows += int(lane5)
            if row.get("traffic"):
                traffic_rows += 1
            row_pos, row_dir = _row_xyz(row), _row_dir(row)
            row_pairs: list[Pair] = []
            for cam in cam_list:
                entry = _cam_entry(row, cam)
                if entry is None:
                    if cam in core:
                        missing.append((i, cam))
                    continue
                sp = stamped_pose(ep_rows, k, cam)
                if sp is not None:
                    pose = sp["pose"]
                    how, pos, direction, unc, est = "stamped", list(pose["pos"]), list(pose["dir"]), sp["unc_m"], sp["est"]
                    shift = None if row_pos is None else math.dist(pos[:2], row_pos[:2])
                elif row_pos is not None:
                    how, pos, direction, unc, est, shift = "unstamped", row_pos, row_dir, None, None, None
                else:
                    how, pos, direction, unc, est, shift = "no_pose", None, None, None, None, None
                row_pairs.append(Pair(
                    clip=clip, i=i, cam=cam, episode=ep.index, t=_finite(row.get("t")), file=_file(entry),
                    depth_file=_file(_cam_entry(row, cam + "_depth")), sem_file=_file(_cam_entry(row, cam + "_sem")),
                    how=how, pos=pos, dir=direction, unc_m=unc, cap_est=est, row_pos=row_pos, pose_shift_m=shift,
                    has_gt=g is not None, lane5_valid=lane5))
            pairs.extend(row_pairs)
            if paint is not None:
                where = next((p.pos for p in row_pairs if p.pos is not None), row_pos)
                if where is not None:
                    paint_rows += int(paint.paint_within(where))
                    dy_rows += int(paint.double_yellow_within(where))
        k_global += ep.rows
    times = [_finite(r.get("t")) for r in rows]
    times = [t for t in times if t is not None]
    spans = [max(times) - min(times)] if len(times) > 1 else [0.0]
    how_counts = {"stamped": 0, "unstamped": 0, "no_pose": 0}
    for p in pairs:
        how_counts[p.how] += 1
    coverage = {
        "clip": clip,
        "quality": data.quality,
        "rows": len(rows),
        "span_s": round(spans[0], 3),
        "cams": [c for c in cam_list if c in core],
        "cam_rows": {c: seen_rows.get(c, 0) for c in cam_list},
        "pairs": len(pairs),
        "missing_cam_rows": len(missing),
        "episodes": len(episodes),
        "respawn_jumps": sum(1 for e in episodes if e.start_reason == "jump"),
        "respawns_logged": sum(1 for e in episodes if e.logged),
        "gt_rows": gt_joined,
        "gt_orphans": gt_orphans,
        "gt_t_mismatch": gt_t_mismatch,
        "lane5_valid": lane5_rows,
        "paint_60m": None if paint is None else paint_rows,
        "double_yellow_60m": None if paint is None else dy_rows,
        "traffic_rows": traffic_rows,
        "how": how_counts,
        "pose_shift_m": _stats([p.pose_shift_m for p in pairs if p.pose_shift_m is not None]),
    }
    return ClipPairs(clip=clip, pairs=pairs, episodes=episodes, missing=missing, coverage=coverage)


# ----------------------------------------------------------------------------------------- coverage table
_SUM_KEYS = ("rows", "pairs", "missing_cam_rows", "episodes", "respawn_jumps", "respawns_logged", "gt_rows", "gt_orphans",
             "gt_t_mismatch", "lane5_valid", "traffic_rows")


def coverage_table(results: Sequence[ClipPairs]) -> list[dict[str, Any]]:
    """One coverage row per clip, then a TOTAL row (the pose-shift stats of TOTAL are over every stamped pair)."""
    table = [dict(r.coverage) for r in results]
    cam_rows: dict[str, int] = {}
    for r in table:
        for cam, n in r["cam_rows"].items():
            cam_rows[cam] = cam_rows.get(cam, 0) + int(n)
    total: dict[str, Any] = {"clip": "TOTAL", "quality": None, "span_s": round(sum(float(r["span_s"]) for r in table), 3),
                             "cams": sorted({c for r in table for c in r["cams"]}), "cam_rows": dict(sorted(cam_rows.items()))}
    for key in _SUM_KEYS:
        total[key] = sum(int(r[key]) for r in table)
    for key in ("paint_60m", "double_yellow_60m"):
        total[key] = None if any(r[key] is None for r in table) or not table else sum(int(r[key]) for r in table)
    total["how"] = {h: sum(int(r["how"][h]) for r in table) for h in ("stamped", "unstamped", "no_pose")}
    shifts = [p.pose_shift_m for r in results for p in r.pairs if p.pose_shift_m is not None]
    total["pose_shift_m"] = _stats(shifts)
    return table + [total]


def _cell(value: Any) -> str:
    return "n/a" if value is None else str(value)


def coverage_markdown(table: Sequence[Mapping[str, Any]]) -> str:
    header = ["clip", "rows", "span s", "cams", "episodes", "ego-lane @5 m", "paint <=60 m", "double-yellow <=60 m",
              "traffic rows", "stamped", "unstamped", "shift p50/p95/max m", "missing cam rows", "QC tag"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in table:
        s = r["pose_shift_m"]
        shift = "n/a" if s["n"] == 0 else f"{s['p50']}/{s['p95']}/{s['max']}"
        cells = [r["clip"], r["rows"], r["span_s"], ",".join(r["cams"]), r["episodes"], r["lane5_valid"], r["paint_60m"],
                 r["double_yellow_60m"], r["traffic_rows"], r["how"]["stamped"], r["how"]["unstamped"], shift,
                 r["missing_cam_rows"], r["quality"]]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def write_coverage(table: Sequence[Mapping[str, Any]], out_dir: Path | str) -> list[Path]:
    """Write ``coverage.md`` and ``coverage.json`` into ``out_dir`` (created if needed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md, js = out / "coverage.md", out / "coverage.json"
    md.write_text(coverage_markdown(table), encoding="utf-8")
    js.write_text(json.dumps(list(table), indent=2) + "\n", encoding="utf-8")
    return [md, js]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pair (clip, i, cam), stamp pose, respawn episodes, coverage table")
    parser.add_argument("clips", help="folder holding clip_* folders (or one clip folder)")
    parser.add_argument("--out", required=True, help="folder for coverage.md and coverage.json")
    parser.add_argument("--paint", default=str(DEFAULT_PAINT_FIXTURE), help="painted-decal fixture (.json.gz); 'none' skips paint columns")
    args = parser.parse_args(argv)
    root = Path(args.clips)
    dirs = [root] if (root / "state.jsonl").is_file() else sorted(p for p in root.glob("clip_*") if p.is_dir())
    if not dirs:
        parser.error(f"no clips under {root}")
    paint = None if str(args.paint).lower() == "none" else PaintIndex.from_fixture(args.paint)
    table = coverage_table([pair_clip(load_clip(d), paint=paint) for d in dirs])
    write_coverage(table, args.out)
    print(coverage_markdown(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
