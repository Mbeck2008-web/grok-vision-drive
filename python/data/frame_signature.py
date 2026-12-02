"""Frame signature: sha256 over repr((shape, dtype.str)) + pixel bytes. Dependency-free (hashlib + numpy only).

One definition for the recorder's stale-frame detection and the capture stamp. It is
``stale_frame_qc.frame_signature`` (origin/gvd/stale-frame-qc 399e655) byte for byte. It lives
here, not in python.train, so the live/safety import graph (live_hold -> raw_frames ->
capture_stamp) never reaches python.train; check_safety_path_static walks function-level
imports too, and stays unchanged.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

SIGNATURE_NAME = "python.data.frame_signature.frame_signature (sha256 repr((shape,dtype.str))+bytes)"


def frame_signature(frame: Any) -> str:
    arr = np.ascontiguousarray(frame)
    h = hashlib.sha256()
    h.update(repr((tuple(int(v) for v in arr.shape), arr.dtype.str)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()
