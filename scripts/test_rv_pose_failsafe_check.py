#!/usr/bin/env python3
"""Offline checks for the run5b newer-frame fail-safe runner (scripts/rv_pose_failsafe_check.py; prereg 13; GVD AC amendment 11:08 AM CT, Dec 15).

F1 the runner's three preregistered cases (wide -0.380 / -0.270 / -0.220 s, fresh seeds) all hold: exit 0.
F3 wide tampered to identified (lag 0.0 or an applied lag) fails the case, and a failing run exits 3.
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


def f3_wide_tamper_and_exit_code() -> None:
    import rv_pose_failsafe_check as F
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f3_"))
    S.write_clip(tmp, {**F.OTHERS, "wide": F.CASES["A"]}, 46, seed=F.SEED)
    assert _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)["ok"]
    # wide claims to be identified at lag 0.0: the fail-safe flag is not set (c1), even though no lag is applied
    real, fake = _tampered(F, "wide", identified=True, lag_s=0.0)
    F.T.build_table = fake
    try:
        r = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
    finally:
        F.T.build_table = real
    assert not r["c1_failsafe_flag"] and not r["ok"], r
    # wide applies a lag: the case fails
    real, fake = _tampered(F, "wide", identified=True, lag_s=-0.38, ci_s=(-0.39, -0.37))
    F.T.build_table = fake
    try:
        r = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
        rc = _quiet(F.main, ["--workdir", tempfile.mkdtemp(prefix="rvpose_f3m_")])
    finally:
        F.T.build_table = real
    assert not r["ok"] and not r["c5_every_camera_no_wrong_applied_lag"], r
    assert rc == 3, rc  # a failing case makes the runner exit 3
    print("F3 OK: wide identified at lag 0 fails the flag check; wide applying a lag fails; a failing run exits 3")


def f4_negative_graded_lag_is_graded() -> None:
    # a camera injected in (-0.2, 0) is GRADED: correctly identified and recovered it must pass the every-camera rule (kills a threshold moved from -0.2 to 0)
    import rv_pose_failsafe_check as F
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f4_"))
    old = dict(F.OTHERS)
    F.OTHERS = {"narrow": -0.057, "narrowB": 0.067}
    try:
        S.write_clip(tmp, {**F.OTHERS, "wide": F.CASES["A"]}, 46, seed=F.SEED)
        r = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
    finally:
        F.OTHERS = old
    n = r["per_cam_wrong_lag_rule"]["narrow"]
    assert n["injected_s"] == -0.057 and n["identified"] and abs(n["applied_s"] + 0.057) <= r["recovery_bar_s"], n  # precondition: it really was recovered
    assert n["rule"].startswith("graded") and n["ok"] and r["c5_every_camera_no_wrong_applied_lag"], n
    print("F4 OK: narrow injected -0.057 s is graded and passes when recovered")


def f5_near_bar_and_threshold_boundary() -> None:
    # T1 (Skeptic 3e66e63): (a) a +0.02 s offset on the applied lag of a graded camera must fail (bar 0.01425 s);
    # (b) a camera injected at exactly -0.2 s is fail-safe and must apply no lag; (c) a camera injected at -0.19 s is graded.
    import rv_pose_failsafe_check as F
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f5a_"))
    S.write_clip(tmp, {**F.OTHERS, "wide": F.CASES["A"]}, 46, seed=F.SEED)
    base = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
    assert base["ok"] and abs(base["recovery_bar_s"] - 0.01425) < 1e-12, base["recovery_bar_s"]
    for cam, inj in F.OTHERS.items():
        real, fake = _tampered(F, cam, lag_s=inj + 0.02)
        F.T.build_table = fake
        try:
            r = _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)
        finally:
            F.T.build_table = real
        assert not r["ok"] and not r["per_cam_wrong_lag_rule"][cam]["ok"], (cam, r["per_cam_wrong_lag_rule"])
    # a +0.01 s offset is inside the bar and must still pass (the bar itself is not moved)
    real, fake = _tampered(F, "narrow", lag_s=F.OTHERS["narrow"] + 0.01)
    F.T.build_table = fake
    try:
        assert _quiet(F.judge_case, tmp, F.CASES["A"], log=lambda *_: None)["ok"]
    finally:
        F.T.build_table = real

    def judge_with_narrow(inj_narrow: float):
        d = Path(tempfile.mkdtemp(prefix="rvpose_f5_"))
        old = dict(F.OTHERS)
        F.OTHERS = {"narrow": inj_narrow, "narrowB": 0.067}
        try:
            S.write_clip(d, {**F.OTHERS, "wide": F.CASES["A"]}, 46, seed=F.SEED)
            return _quiet(F.judge_case, d, F.CASES["A"], log=lambda *_: None)
        finally:
            F.OTHERS = old

    rb = judge_with_narrow(-0.2)
    nb = rb["per_cam_wrong_lag_rule"]["narrow"]
    assert nb["injected_s"] == -0.2 and nb["rule"].startswith("fail-safe"), nb  # exactly -0.2 is fail-safe
    assert nb["applied_s"] == 0.0 and not nb["identified"] and nb["ok"], nb  # and it applies no lag
    rc_ = judge_with_narrow(-0.19)
    nc = rc_["per_cam_wrong_lag_rule"]["narrow"]
    assert nc["injected_s"] == -0.19 and nc["rule"].startswith("graded"), nc  # -0.19 is graded
    print(f"F5 OK: +0.02 s offset fails (bar {base['recovery_bar_s']}); narrow -0.2 -> {nb['rule']}, identified={nb['identified']}, applied {nb['applied_s']}; "
          f"narrow -0.19 -> {nc['rule']}, identified={nc['identified']}, applied {nc['applied_s']}, ok={nc['ok']}")


def main() -> None:
    if cv2 is None:
        skip_check("F1-F2", "cv2 not installed")
        return
    f1_runner_passes()
    f2_every_camera_checked()
    f3_wide_tamper_and_exit_code()
    f4_negative_graded_lag_is_graded()
    f5_near_bar_and_threshold_boundary()
    print("test_rv_pose_failsafe_check: OK")


if __name__ == "__main__":
    main()
