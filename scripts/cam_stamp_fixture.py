"""Test helper (not a test): give synthetic state rows a capture stamp equal to their own pose read.

#297 Fix 1a labels every row at its camera's capture pose and marks rows without ``cams.main.cap_est``
not trainable. Geometry tests that are not about timing use this so the camera pose IS the row pose
(w=0), on one perf clock. Timing itself is tested in test_cam_pose_labels.py.
"""
from __future__ import annotations

import copy
from typing import Any


def stamped(rows: Any) -> Any:
    """A deep copy of one row (dict) or a list of rows, stamped at pose read k (perf 1000 + 0.1 k)."""
    one = isinstance(rows, dict)
    out = []
    for k, row in enumerate([rows] if one else rows):
        row = copy.deepcopy(row)
        ego = row.get("ego") if isinstance(row.get("ego"), dict) else {}
        if ego.get("pos") is None and row.get("pos") is not None:
            ego = dict(ego, pos=row["pos"], dir=row.get("dir", row.get("direction")))
        pc = round(1000.0 + 0.1 * k, 6)
        ego.update(pc_before=pc, pc_after=pc)
        row["ego"] = ego
        cams = row.get("cams") if isinstance(row.get("cams"), dict) else {}
        cams["main"] = dict(cams.get("main") or {}, cap_est=pc)
        row["cams"] = cams
        out.append(row)
    return out[0] if one else out
