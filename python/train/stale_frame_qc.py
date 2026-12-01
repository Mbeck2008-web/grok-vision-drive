"""Stale-frame detection and known label-grade flags (training / offline only).

Runtime (``run_vision.py``, ``perception/*``, ``planning/*``) must not import this
module. This never rewrites labels or sidecars; it only reports and, when the
caller applies clip-QC masks, marks rows in memory.

* Stale frames: sha256 of each of the eight rig cameras (``CAM_IDS``) is
  compared to the previous row of the same camera. The training mask is the
  **main** camera (the label image). Other cameras are reported, not used as
  the official mask (side/wide cameras can repeat for other reasons).
* Known not-label-grade recordings (clip000, clip015, measured 2026-12-01):
  row-pose vs RGB-D VO residual p95 > 0.25 m. Wording: "fails against VO",
  never "ground truth". Identified by (first state ``t``, row count), not by
  folder name alone. The loader always reports ``label_grade=False`` /
  ``clean=False`` for these; exclusion from training is opt-in
  (``require_label_grade``, default off).
* clip015 frames 99/102/105: unresolved pose-vs-VO intervals (possible stall).
  Masked through the same training-mask path when clip QC masks are applied.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

from python.sensors.cameras import CAM_IDS

# first state t at 6 decimal places, row count. clip000 and clip015 as measured
# on 2026-12-01. A different recording with a similar folder name will not match.
_NOT_LABEL_GRADE: dict[tuple[str, int], str] = {
    ("1795496803.805202", 269): "fails against VO",  # clip000
    ("1795583939.698087", 206): "fails against VO",  # clip015
}
# clip015 only: frame indices (state ``i``) whose pose-vs-VO interval is unresolved.
_UNRESOLVED_VO_STALL: dict[tuple[str, int], frozenset[int]] = {
    ("1795583939.698087", 206): frozenset({99, 102, 105}),
}

STALE_REASON = "stale_frame"
UNRESOLVED_VO_REASON = "unresolved_vo_stall"
NOT_LABEL_GRADE_REASON = "not_label_grade"


def recording_fingerprint(rows: Iterable[Mapping[str, Any]]) -> tuple[str, int] | None:
    rows = list(rows)
    if not rows:
        return None
    t = rows[0].get("t")
    try:
        return f"{float(t):.6f}", len(rows)
    except (TypeError, ValueError):
        return None


def label_grade_status(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether this recording is label-grade. Never reports clip000/clip015 as clean."""
    fp = recording_fingerprint(rows)
    reason = _NOT_LABEL_GRADE.get(fp) if fp is not None else None
    if reason:
        return {"label_grade": False, "clean": False, "reason": reason}
    return {"label_grade": True, "clean": True, "reason": None}


def unresolved_vo_stall_is(rows: Iterable[Mapping[str, Any]]) -> frozenset[int]:
    fp = recording_fingerprint(rows)
    if fp is None:
        return frozenset()
    return _UNRESOLVED_VO_STALL.get(fp, frozenset())


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_frame_path(clip_dir: Path | str | None, rel: str | None) -> Path | None:
    """Locate a state ``cams.*.file`` path under the clip directory (or a one-level subfolder)."""
    if not rel or clip_dir is None:
        return None
    root = Path(clip_dir)
    rel_p = Path(rel)
    candidates = [root / rel_p]
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                candidates.append(child / rel_p)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def stale_frame_report(clip_dir: Path | str | None, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-camera consecutive-hash report for all eight rig cameras.

    ``mask_is`` is the list of row ``i`` (else index) whose **main** image is
    byte-identical to the previous row's main image.
    """
    rows = list(rows)
    cameras: dict[str, dict[str, Any]] = {}
    for cam in CAM_IDS:
        present = hashed = missing_file = 0
        stale_is: list[int] = []
        prev: tuple[int, str] | None = None
        for idx, row in enumerate(rows):
            rec = (row.get("cams") or {}).get(cam) if isinstance(row.get("cams"), Mapping) else None
            if not isinstance(rec, Mapping) or not rec.get("file"):
                prev = None
                continue
            present += 1
            path = resolve_frame_path(clip_dir, str(rec.get("file")))
            if path is None:
                missing_file += 1
                prev = None
                continue
            digest = file_digest(path)
            hashed += 1
            if prev is not None and prev[0] == idx - 1 and prev[1] == digest:
                rid = row.get("i")
                stale_is.append(int(rid) if isinstance(rid, int) and not isinstance(rid, bool) else idx)
            prev = (idx, digest)
        cameras[cam] = {
            "present": present,
            "hashed": hashed,
            "missing_file": missing_file,
            "stale_is": stale_is,
            "stale_n": len(stale_is),
        }
    mask_is = list(cameras["main"]["stale_is"])
    return {"cameras": cameras, "mask_is": mask_is, "mask_n": len(mask_is)}


def _row_id(row: Mapping[str, Any], idx: int) -> int:
    rid = row.get("i")
    return int(rid) if isinstance(rid, int) and not isinstance(rid, bool) else idx


def _recompute_usable(analysis: dict[str, Any], n: int) -> None:
    masked = sum(1 for r in analysis["rows"] if r.get("masked"))
    analysis["masked_rows"] = int(masked)
    analysis["usable_train_rows"] = int(n - masked)
    span = float(analysis.get("span_s") or 0.0)
    dt_est = span / max(1, n - 1) if n >= 2 else 0.0
    analysis["usable_train_s"] = round(float(analysis["usable_train_rows"]) * dt_est, 3) if n >= 2 else 0.0


def apply_row_image_masks(
    analysis: dict[str, Any],
    clip_dir: Path | str | None,
    rows: Iterable[Mapping[str, Any]],
    *,
    include_unresolved_vo: bool = False,
) -> dict[str, Any]:
    """Add stale (and optional unresolved-VO) reasons to an ``analyze_rows`` result in place."""
    rows = list(rows)
    report = stale_frame_report(clip_dir, rows)
    analysis["stale_frames"] = report
    counts = analysis.setdefault("reason_counts", {})
    stale_set = set(report["mask_is"])
    vo_set = set(unresolved_vo_stall_is(rows)) if include_unresolved_vo else set()
    for idx, item in enumerate(analysis.get("rows") or []):
        rid = item.get("i")
        if not isinstance(rid, int) or isinstance(rid, bool):
            rid = _row_id(rows[idx], idx) if idx < len(rows) else idx
        reasons = list(item.get("reasons") or [])
        added = False
        if rid in stale_set and STALE_REASON not in reasons:
            reasons.append(STALE_REASON)
            added = True
        if rid in vo_set and UNRESOLVED_VO_REASON not in reasons:
            reasons.append(UNRESOLVED_VO_REASON)
            added = True
        if added:
            item["reasons"] = reasons
            item["masked"] = True
    counts[STALE_REASON] = sum(1 for r in analysis.get("rows") or [] if STALE_REASON in (r.get("reasons") or []))
    if include_unresolved_vo:
        counts[UNRESOLVED_VO_REASON] = sum(
            1 for r in analysis.get("rows") or [] if UNRESOLVED_VO_REASON in (r.get("reasons") or [])
        )
    _recompute_usable(analysis, len(rows))
    return report
