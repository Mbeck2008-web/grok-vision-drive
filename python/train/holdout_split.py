"""Whole-clip holdout split with a spatial buffer (torch-free, numpy only).

Why: the #187 split holds out only the tail block of one source clip, so most of
that clip trains, and the tail can sit on the same road as other clips' train rows.

``split_by_clip(records, holdout_clips, buffer_m)``:

* every row of a holdout clip is eval (whole clip, no prefix in train);
* a row with no usable ego xy, or no clip id, is ``excluded`` (never train or eval);
* a train row within ``buffer_m`` of any eval row on the same map (``<=``) is
  dropped from train, counted, and never moved to eval. A row with no map is
  compared against every eval row, so a missing tag can only drop more, not leak.

Pure function of the rows: no RNG, and the result does not depend on row order.
Indices refer to the ``records`` list passed in.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_HOLDOUT_CLIPS: tuple[str, ...] = ("clip_026_long", "clip_015_night")
DEFAULT_BUFFER_M = 10.0
_CHUNK = 2048


@dataclass
class SplitResult:
    train: list[int] = field(default_factory=list)
    eval: list[int] = field(default_factory=list)
    excluded: list[int] = field(default_factory=list)
    dropped_buffer: list[int] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


def dir_label(full: str, map_: Any) -> str:
    """Clip name of a recording folder: the folder name without its ``_<map>`` suffix."""
    if map_ and full.endswith(f"_{map_}"):
        return full[: -len(str(map_)) - 1]
    return full


def root_clip_names(root: Path | str) -> tuple[str, str]:
    """``(label, full)`` of a strip root. The map comes from the first ``state.jsonl`` row (as the rows carry it)."""
    root = Path(root)
    map_ = None
    try:
        with open(root / "state.jsonl", encoding="utf-8") as fh:
            map_ = json.loads(fh.readline() or "{}").get("map")
    except (OSError, ValueError):
        pass
    return dir_label(root.name, map_), root.name


def check_holdout_roots(roots: Iterable[Path | str], holdout_clips: Iterable[str]) -> None:
    """Refuse, before any row is read, a holdout that names no strip root or leaves no train root."""
    wanted = {str(c) for c in holdout_clips}
    roots = [Path(r) for r in roots]
    names = [root_clip_names(r) for r in roots]
    missing = sorted(w for w in wanted if not any(w in pair for pair in names))
    if missing:
        raise ValueError(f"holdout clip(s) not in --strips: {', '.join(missing)}")
    if wanted and all(any(n in wanted for n in pair) for pair in names):
        raise ValueError("the holdout clips cover every --strips root: no train rows would be left")


def ensure_clip_ids(rows: Sequence[Mapping[str, Any]], roots: Iterable[Path | str] | None = None) -> list[Mapping[str, Any]]:
    """``rows`` with a clip identity on every row; the input rows are not changed.

    Multi-root loader rows already carry ``source_root``. Single-root rows from
    ``load_multi_source_rows`` carry no ``clip`` / ``source_root`` / ``source``: with exactly one strip root
    in ``roots`` their clip is that root. Anything else stays unlabelled (-> ``excluded`` / ``no_clip``).
    """
    out = list(rows)
    root_list = [Path(r) for r in (roots or ())]
    if len(root_list) != 1 or all(clip_label(r) for r in out):
        return out
    label, full = root_clip_names(root_list[0])
    for k, row in enumerate(out):
        if not clip_label(row):
            out[k] = dict(row, clip=label, clip_full=full)
    return out


def clip_names(row: Mapping[str, Any]) -> tuple[str, str]:
    """``(label, full)``: ``label`` is the clip name without the map suffix, ``full`` the folder name.

    Both are ``""`` when the row carries no clip identity.
    """
    explicit = row.get("clip")
    if explicit:
        return str(explicit), str(row.get("clip_full") or explicit)
    root = row.get("source_root")
    if root:
        full = Path(str(root)).name
        return dir_label(full, row.get("map")), full
    src = row.get("source")
    return (str(src), str(src)) if src else ("", "")


def clip_label(row: Mapping[str, Any]) -> str:
    return clip_names(row)[0]


def _xy(row: Mapping[str, Any]) -> tuple[float, float] | None:
    ego = row.get("ego")
    if not isinstance(ego, Mapping):
        return None
    for getter in (lambda: (ego["pos"][0], ego["pos"][1]), lambda: (ego["x"], ego["y"])):
        try:
            x, y = (float(v) for v in getter())
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None
    return None


def _min_dist(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Per point, the distance to the nearest of ``others`` (inf when ``others`` is empty)."""
    out = np.full(len(points), np.inf)
    if len(points) == 0 or len(others) == 0:
        return out
    if (
        points.ndim == 2
        and others.ndim == 2
        and points.shape[1] == 2
        and others.shape[1] == 2
        # Integer/bool differences stay integer, and the in-place ``dx *= dx`` would
        # overflow in that dtype, while ``(...) ** 2`` below promotes. Only a floating
        # difference dtype keeps the in-place squares the same as the original.
        and np.result_type(points.dtype, others.dtype).kind == "f"
    ):
        # Same expression per axis, without the (chunk, m, 2) broadcast temporary:
        # dx*dx + dy*dy is the same two squares summed in the same order as
        # ``(...) ** 2).sum(-1)``. The sqrt is taken once on the row minimum of the
        # squared distances; sqrt is monotone and correctly rounded, so this equals
        # ``sqrt(d2).min()``. Only the first path is used for the 2-D (x, y) inputs.
        px = points[:, 0]
        py = points[:, 1]
        ox = others[None, :, 0]
        oy = others[None, :, 1]
        for lo in range(0, len(points), _CHUNK):
            dx = px[lo : lo + _CHUNK, None] - ox
            dy = py[lo : lo + _CHUNK, None] - oy
            dx *= dx
            dy *= dy
            dx += dy
            out[lo : lo + _CHUNK] = np.sqrt(dx.min(axis=1))
        return out
    for lo in range(0, len(points), _CHUNK):
        blk = points[lo : lo + _CHUNK]
        d = np.sqrt(((blk[:, None, :] - others[None, :, :]) ** 2).sum(-1))
        out[lo : lo + _CHUNK] = d.min(axis=1)
    return out


def split_by_clip(
    records: Sequence[Mapping[str, Any]],
    holdout_clips: Iterable[str] = DEFAULT_HOLDOUT_CLIPS,
    buffer_m: float = DEFAULT_BUFFER_M,
) -> SplitResult:
    buffer_m = float(buffer_m)
    if not math.isfinite(buffer_m) or buffer_m < 0.0:
        raise ValueError(f"buffer_m must be a finite number >= 0, got {buffer_m!r}")
    wanted = {str(c) for c in holdout_clips}
    names = [clip_names(r) for r in records]
    if records and wanted:
        present = {n for pair in names for n in pair if n}
        missing = sorted(wanted - present)
        if missing:
            raise ValueError(f"holdout clip(s) not in the records: {', '.join(missing)}")

    res = SplitResult()
    reasons = {"no_pose": 0, "no_clip": 0}
    train_cand: list[int] = []
    eval_idx: list[int] = []
    pos: dict[int, tuple[float, float]] = {}
    per_clip: dict[str, dict[str, Any]] = {}

    def _clip_entry(label: str, is_hold: bool) -> dict[str, Any]:
        return per_clip.setdefault(
            label or "(none)",
            {"role": "holdout" if is_hold else "train", "rows": 0, "train": 0, "eval": 0, "dropped_buffer": 0, "excluded": 0},
        )

    for k, row in enumerate(records):
        label, full = names[k]
        is_hold = bool(label) and (label in wanted or full in wanted)
        entry = _clip_entry(label, is_hold)
        entry["rows"] += 1
        if not label:
            res.excluded.append(k)
            reasons["no_clip"] += 1
            entry["excluded"] += 1
            continue
        xy = _xy(row)
        if xy is None:
            res.excluded.append(k)
            reasons["no_pose"] += 1
            entry["excluded"] += 1
            continue
        pos[k] = xy
        (eval_idx if is_hold else train_cand).append(k)

    res.eval = list(eval_idx)
    maps = {k: str(records[k].get("map") or "") for k in pos}
    eval_by_map: dict[str, list[int]] = {}
    for e in eval_idx:
        eval_by_map.setdefault(maps[e], []).append(e)
    all_eval = np.array([pos[e] for e in eval_idx], dtype=float).reshape(-1, 2)

    raw_min: dict[int, float] = {}
    train_by_map: dict[str, list[int]] = {}
    for k in train_cand:
        train_by_map.setdefault(maps[k], []).append(k)
    for m, ks in train_by_map.items():
        if m == "":
            cand = all_eval
        else:
            sel = eval_by_map.get(m, []) + eval_by_map.get("", [])
            cand = np.array([pos[e] for e in sel], dtype=float).reshape(-1, 2)
        d = _min_dist(np.array([pos[k] for k in ks], dtype=float), cand)
        for k, dk in zip(ks, d):
            raw_min[k] = float(dk)
    for k in train_cand:
        (res.dropped_buffer if raw_min[k] <= buffer_m else res.train).append(k)

    for k in eval_idx:
        per_clip[clip_label(records[k]) or "(none)"]["eval"] += 1
    for k in res.train:
        per_clip[clip_label(records[k])]["train"] += 1
    for k in res.dropped_buffer:
        per_clip[clip_label(records[k])]["dropped_buffer"] += 1

    finite_raw = [v for v in raw_min.values() if math.isfinite(v)]
    kept_raw = [raw_min[k] for k in res.train if math.isfinite(raw_min[k])]
    res.report = {
        "buffer_m": buffer_m,
        "holdout_clips": sorted(wanted),
        "rows": len(records),
        "train": len(res.train),
        "eval": len(res.eval),
        "dropped_buffer": len(res.dropped_buffer),
        "excluded": len(res.excluded),
        "excluded_by_reason": reasons,
        "min_train_eval_dist_m": min(kept_raw) if kept_raw else None,
        "min_train_eval_dist_before_buffer_m": min(finite_raw) if finite_raw else None,
        "per_clip": {k: per_clip[k] for k in sorted(per_clip)},
    }
    return res


def _keys(records: Sequence[Mapping[str, Any]], idx: Iterable[int]) -> list[list[Any]]:
    out = []
    for k in idx:
        r = records[k]
        out.append([str(r.get("source") or ""), int(r["i"]) if "i" in r else int(k)])
    return out


def write_split(result: SplitResult, records: Sequence[Mapping[str, Any]], out_dir: Path | str) -> dict[str, str]:
    """Write ``holdout_split.json`` (row keys ``[source, i]``) and ``holdout_split_report.json`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_path = out / "holdout_split.json"
    report_path = out / "holdout_split_report.json"
    split = {
        "buffer_m": result.report.get("buffer_m"),
        "holdout_clips": result.report.get("holdout_clips"),
        "train": _keys(records, result.train),
        "eval": _keys(records, result.eval),
        "dropped_buffer": _keys(records, result.dropped_buffer),
        "excluded": _keys(records, result.excluded),
    }
    split_path.write_text(json.dumps(split, sort_keys=True), encoding="utf-8")
    report_path.write_text(json.dumps(result.report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return {"split": str(split_path), "report": str(report_path)}


def split_rows_by_clip(
    rows: Sequence[Mapping[str, Any]],
    holdout_clips: Iterable[str] = DEFAULT_HOLDOUT_CLIPS,
    buffer_m: float = DEFAULT_BUFFER_M,
    roots: Iterable[Path | str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], SplitResult]:
    """``(train_rows, holdout_rows, result)`` tagged with ``kind`` like ``split_tagged_rows``.

    ``roots`` (the strip roots) labels single-root rows; ``result`` indexes the input order.
    """
    rows = ensure_clip_ids(rows, roots)
    res = split_by_clip(rows, holdout_clips, buffer_m)
    train = [dict(rows[k], kind="train") for k in res.train]
    hold = [dict(rows[k], kind="holdout") for k in res.eval]
    return train, hold, res


def clip_holdout_plan(
    rows: Sequence[Mapping[str, Any]],
    length: int,
    stride: int,
    holdout_clips: Iterable[str],
    buffer_m: float = DEFAULT_BUFFER_M,
    *,
    roots: Iterable[Path | str] | None = None,
    memory_s: float | None = None,
    split: SplitResult | None = None,
) -> list[dict[str, Any]]:
    """``continual.pass_plan``-shaped plan for the whole-clip split: train chunks, then one holdout item per eval run.

    Same shape as the spatial ``cells`` plan: contiguous train runs are chunked train-only (no time holdout inside
    them), each eval run (one clip at a time) is a ``holdout`` item with ``incoming="reset"``. Buffer-dropped and
    excluded rows are in no item. ``split`` is a ``split_by_clip`` result on these exact rows (a caller that plans
    every epoch computes it once). Raises ``ValueError`` when no train row is left.
    """
    from python.train.continual import MEMORY_S, _train_only_plan

    mem = MEMORY_S if memory_s is None else float(memory_s)
    rows = ensure_clip_ids(rows, roots)
    res = split if split is not None else split_by_clip(rows, holdout_clips, buffer_m)
    if not res.train:
        raise ValueError(
            f"the holdout split leaves no train rows ({len(res.eval)} eval, {len(res.dropped_buffer)} dropped by the "
            f"{res.report.get('buffer_m')} m buffer, {len(res.excluded)} excluded)"
        )
    label = {k: "train" for k in res.train}
    label.update({k: "hold" for k in res.eval})
    pieces: list[tuple[str, list[Mapping[str, Any]]]] = []
    cur: list[Mapping[str, Any]] = []
    cur_key: tuple[str, str] | None = None
    for k, row in enumerate(rows):
        lab = label.get(k)
        key = None if lab is None else (lab, clip_label(row))
        if key != cur_key:
            if cur and cur_key is not None:
                pieces.append((cur_key[0], cur))
            cur, cur_key = [], key
        if key is not None:
            cur.append(row)
    if cur and cur_key is not None:
        pieces.append((cur_key[0], cur))
    plan: list[dict[str, Any]] = []
    for lab, part in pieces:
        if lab != "train":
            continue
        plain = [dict(r) for r in part]
        for r in plain:
            r.pop("segment", None)
        plan.extend(_train_only_plan(plain, length, stride, memory_s=mem))
    for lab, part in pieces:
        if lab == "hold":
            plan.append({"kind": "holdout", "rows": list(part), "incoming": "reset", "stride": 0, "grad_frames": 0})
    return plan
