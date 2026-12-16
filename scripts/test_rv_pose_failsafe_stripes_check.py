#!/usr/bin/env python3
"""Stripes / veto checks F9-F11, split out of scripts/test_rv_pose_failsafe_check.py (F1-F8 stay there) so each file stays well under the
offline suite's per-script timeout (TIMEOUT_S = 300; on CI eaec17c test_rv_pose_failsafe_check.py timed out after 300 s). Same tests, same
assertions, same scenes; the helpers and the runtime cache are imported from that file. F11's worker subprocesses re-enter this file."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_rv_pose_failsafe_check as B  # noqa: E402


def main() -> None:
    if B.cv2 is None:
        B.skip_check("F9-F11", "cv2 not installed")
        return
    B._install_cache()
    B.f9_stripes_interior_alias_not_applied()
    B.f10_flag_only_when_coverage_gate_rejected_most_frames()
    B.f11_veto_only_property()
    print("test_rv_pose_failsafe_stripes_check: OK")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--f11-worker":
        B._f11_worker(sys.argv[2], sys.argv[3])
    else:
        main()
