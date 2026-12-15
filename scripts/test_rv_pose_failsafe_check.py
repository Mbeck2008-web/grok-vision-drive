#!/usr/bin/env python3
"""Offline checks for the run5b newer-frame fail-safe runner (scripts/rv_pose_failsafe_check.py; prereg 13; GVD AC amendment 11:08 AM CT, Dec 15).

F1 the runner's three preregistered cases (wide -0.380 / -0.270 / -0.220 s, fresh seeds) all hold: exit 0.
F2 (N3) the wrong-lag rule covers EVERY camera, not only wide: a table that applies a wrong lag to narrow or to narrowB, or leaves a graded camera
   unidentified, makes the case fail; the unpatched table passes.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import cv2  # noqa: E402,F401
except Exception:  # pragma: no cover
    cv2 = None
from gvd_test_env import skip_check  # noqa: E402


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def f1_runner_passes() -> None:
    import rv_pose_failsafe_check as F
    rc = _quiet(F.main, ["--workdir", tempfile.mkdtemp(prefix="rvpose_f1_")])
    assert rc == 0, rc
    print("F1 OK: run5b runner exit 0 on its three cases")


def _tampered(F, cam: str, **changes):
    real = F.T.build_table

    def fake(*a, **k):
        table, frames = real(*a, **k)
        cams = dict(table.cams)
        cams[cam] = dataclasses.replace(cams[cam], **changes)
        return dataclasses.replace(table, cams=cams), frames
    return real, fake


def f2_every_camera_checked() -> None:
    import rv_pose_failsafe_check as F
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f2_"))
    S.write_clip(tmp, {**F.OTHERS, "wide": F.CASES["A"]}, 46, seed=F.SEED)
    base = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
    assert base["ok"], base
    bad = [("narrow", {"lag_s": 0.120}),                                  # wrong applied lag on narrow (+0.057 injected)
           ("narrowB", {"lag_s": -0.010}),                                # wrong applied lag, wrong sign, on the chained camera
           ("narrow", {"identified": False, "lag_s": 0.0}),               # graded camera not identified: no recovery
           ("narrowB", {"identified": False, "lag_s": 0.0})]
    for cam, ch in bad:
        real, fake = _tampered(F, cam, **ch)
        F.T.build_table = fake
        try:
            r = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
        finally:
            F.T.build_table = real
        assert not r["ok"], (cam, ch, r)
    print("F2 OK: a wrong applied lag (or no identification) on narrow / narrowB fails the case")


def main() -> None:
    if cv2 is None:
        skip_check("F1-F2", "cv2 not installed")
        return
    f1_runner_passes()
    f2_every_camera_checked()
    print("test_rv_pose_failsafe_check: OK")


if __name__ == "__main__":
    main()
