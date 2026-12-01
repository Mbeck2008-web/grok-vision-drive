"""Stale-frame detection (training / offline only).

Runtime (``run_vision.py``, ``perception/*``, ``planning/*``) must not import this
module. This never rewrites labels or sidecars; it only reports and, when the
caller applies clip-QC masks, marks rows in memory.

* sha256 of each of the eight rig cameras (``CAM_IDS``) is compared to the
  previous row of the same camera, and every camera is reported.
* The training mask is the **main** camera only (the label image). A duplicate on
  another camera is reported, not masked: side/wide cameras can repeat for other
  reasons and are not label images.
* ``frame_signature`` is the canonical duplicate signature: sha256 over the decoded
  pixel array (shape + dtype + bytes), not the file bytes, so a lossless re-save of a
  PNG cannot split a duplicate. Other code (e.g. the recorder capture stamp) should
  import it instead of keeping its own.
* The recorder writes colour as lossless PNG and depth/sem as ``.npy``
  (``python/data/raw_frames.py:636-672`` ``encode_cameras`` / ``_png_bytes``, PNG
  compression level 1), so a repeated BeamNG buffer has an identical pixel array.
  A frame that was lossily re-encoded (JPEG, video) afterwards has different pixels
  and is not detected.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from python.sensors.cameras import CAM_IDS

STALE_REASON = "stale_frame"


def frame_signature(source: "Path | str | np.ndarray") -> str:
    """Canonical duplicate signature of one camera frame.

    sha256 over ``shape`` + ``dtype`` + the pixel bytes of the decoded array
    (C order). ``source`` is a decoded array, an image path (PNG etc., decoded
    unchanged: no channel drop or conversion), or a ``.npy`` path. Two files that
    decode to the same pixels have the same signature even if their encoded bytes
    differ (PNG re-save, different compression level).

    A file that does not decode falls back to ``"bytes:"`` + sha256 of the file
    bytes, so one corrupt frame neither crashes QC nor matches a decoded frame.
    """
    if isinstance(source, np.ndarray):
        arr = source
    else:
        path = Path(source)
        arr = None
        if path.suffix.lower() == ".npy":
            try:
                arr = np.load(path, allow_pickle=False)
            except (OSError, ValueError):
                arr = None
        else:
            from python.data.raw_frames import read_image_file

            arr = read_image_file(path)
        if arr is None:
            return "bytes:" + hashlib.sha256(path.read_bytes()).hexdigest()
    arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(repr((tuple(int(v) for v in arr.shape), arr.dtype.str)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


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
            digest = frame_signature(path)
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
) -> dict[str, Any]:
    """Add the ``stale_frame`` reason (main camera only) to an ``analyze_rows`` result in place."""
    rows = list(rows)
    report = stale_frame_report(clip_dir, rows)
    analysis["stale_frames"] = report
    counts = analysis.setdefault("reason_counts", {})
    stale_set = set(report["mask_is"])
    for idx, item in enumerate(analysis.get("rows") or []):
        rid = item.get("i")
        if not isinstance(rid, int) or isinstance(rid, bool):
            rid = _row_id(rows[idx], idx) if idx < len(rows) else idx
        if rid in stale_set:
            reasons = list(item.get("reasons") or [])
            if STALE_REASON not in reasons:
                reasons.append(STALE_REASON)
            item["reasons"] = reasons
            item["masked"] = True
    counts[STALE_REASON] = sum(1 for r in analysis.get("rows") or [] if STALE_REASON in (r.get("reasons") or []))
    _recompute_usable(analysis, len(rows))
    return report
