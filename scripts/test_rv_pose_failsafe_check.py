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
    # (c) F5(c) as adjusted by prereg 14.4 (GVD 2:05 PM ruling): graded means |lag| x speed <= 2.0 m. At 30 m/s: -0.06 s (1.8 m) is graded and recovered; -0.19 s (5.7 m) is ungraded (fail-safe, no lag applied).
    rc_ = judge_with_narrow(-0.06)
    nc = rc_["per_cam_wrong_lag_rule"]["narrow"]
    assert nc["injected_s"] == -0.06 and nc["rule"].startswith("graded") and nc["identified"] and nc["ok"], nc
    rd = judge_with_narrow(-0.19)
    nd = rd["per_cam_wrong_lag_rule"]["narrow"]
    assert nd["injected_s"] == -0.19 and nd["rule"].startswith("fail-safe") and nd["applied_s"] == 0.0 and not nd["identified"] and nd["ok"], nd
    # at 10 m/s -0.19 s is 1.9 m: graded again
    d10 = Path(tempfile.mkdtemp(prefix="rvpose_f5c10_"))
    S.write_clip(d10, {"narrow": -0.19, "narrowB": 0.067, "wide": F.CASES["A"]}, 46, seed=F.SEED, speed=10.0)
    old = dict(F.OTHERS)
    F.OTHERS = {"narrow": -0.19, "narrowB": 0.067}
    try:
        re_ = _quiet(F.judge_case, d10, F.CASES["A"], log=lambda *_: None, speed=10.0)
    finally:
        F.OTHERS = old
    ne = re_["per_cam_wrong_lag_rule"]["narrow"]
    assert ne["rule"].startswith("graded") and ne["identified"] and ne["ok"], ne
    # the classifier itself, on both sides of both limits
    assert F.failsafe(-0.2, 10.0) and not F.failsafe(-0.19, 10.0) and F.failsafe(-0.0668, 30.0) and not F.failsafe(-0.0666, 30.0) and not F.failsafe(0.9, 30.0) and not F.failsafe(0.0, 30.0) and not F.failsafe(-0.1, 20.0)  # exactly 2.0 m of travel is still graded (kills > -> >=)
    print(f"F5 OK: +0.02 s offset fails (bar {base['recovery_bar_s']}); narrow -0.2 -> {nb['rule']}, identified={nb['identified']}, applied {nb['applied_s']}; "
          f"30 m/s narrow -0.06 -> graded ok={nc['ok']} applied {nc['applied_s']:+.4f}; 30 m/s narrow -0.19 -> {nd['rule'][:9]} applied {nd['applied_s']}; 10 m/s narrow -0.19 -> graded ok={ne['ok']} applied {ne['applied_s']:+.4f}")


def _build(speed: float, lags: dict):
    import rv_pose_failsafe_check as F
    import rv_pose_synth as S
    import rv_pose_synth_check as C
    d = Path(tempfile.mkdtemp(prefix="rvpose_cov_"))
    S.write_clip(d, lags, 46, seed=F.SEED, speed=speed)
    clip = F.P.Clip(d)
    return _quiet(F.T.build_table, clip, None, C.CHAINS, scale=1, log=lambda *_: None, boot_seed=F.BOOT_SEED)


def f6_newer_lag_beyond_travel_falls_back_with_flag() -> None:
    # N1 (GVD 2:05 PM ruling): 30 m/s, narrow injected -0.10 s = 3.0 m of travel > 2.0 m: the reference leaves the image, the covered part of the curve holds no true minimum.
    # The camera must fall back to row poses WITH THE COVERAGE FLAG (reason "coverage gate...") and must never apply a lag; on 971b8d1 it fell back only by accident (CI width).
    from python.viz import rv_pose_time as PT
    table, frames = _build(30.0, {"narrow": -0.10})
    cl = table.cams["narrow"]
    assert not cl.identified and cl.lag_s == 0.0 and table.lag_s("narrow") == 0.0, cl
    assert cl.reason.startswith("coverage gate"), cl.reason
    assert sum(f["newer_uncovered"] for f in frames["narrow"]) >= 0.9 * len(frames["narrow"]), frames["narrow"][:2]  # the newer side of the search window is uncovered in (nearly) every frame: the cause the flag names
    assert any(f["why"].startswith("coverage gate") for f in frames["narrow"])  # and the per-frame coverage-edge gate fired (the rest are scattered aliases, rejected by the camera-level gates)
    print(f"F6 OK: 30 m/s narrow -0.10 s -> identified={cl.identified}, applied {table.lag_s('narrow')}, reason '{cl.reason}'")


def f7_slow_ego_negative_lag_still_recovers() -> None:
    # 10 m/s, narrow injected -0.19 s = 1.9 m of travel <= 2.0 m: graded, must still be identified and recovered within the 0.01425 s bar
    table, _ = _build(10.0, {"narrow": -0.19})
    cl = table.cams["narrow"]
    assert cl.identified and abs(table.lag_s("narrow") + 0.19) <= 0.01425, cl
    print(f"F7 OK: 10 m/s narrow -0.19 s -> identified={cl.identified}, applied {table.lag_s('narrow'):+.4f} (bar 0.01425)")


def f8_fit_lag_coverage_gate_unit() -> None:
    # unit (prereg 15.1): a fit whose +-0.005 s neighbourhood is not covered (minimum on the coverage edge) is rejected with reason "coverage gate"; the same minimum with coverage beyond it is kept;
    # an uncovered candidate is excluded, never scored (a NaN inside the window does not move the argmin)
    import numpy as np
    from python.viz import rv_pose_time as PT

    def curve(true_lag, depth, nan_below=None, nan_at=(), nan_above=None):
        def fn(lags):
            lags = np.asarray(lags, float)
            out = 40.0 + 6.0 * np.sin(lags * 23.0) - depth * np.exp(-((lags - true_lag) / 0.03) ** 2)
            if nan_below is not None:
                out = np.where(lags < nan_below, np.nan, out)
            if nan_above is not None:
                out = np.where(lags > nan_above, np.nan, out)
            for x in nan_at:
                out = np.where(np.abs(lags - x) < 1e-6, np.nan, out)
            return out
        return fn
    info = {}
    inner = PT.fit_lag(curve(0.10, 39.0, nan_below=-0.0499), -0.4, 1.0, 0.05, info=info)
    assert inner is not None and abs(inner[0] - 0.10) < 0.011 and info["why"] == "fitted" and info["newer_uncovered"], (inner, info)  # interior minimum, newer side truncated: accepted
    info = {}
    edge = PT.fit_lag(curve(-0.0667, 39.0, nan_below=-0.0725), -0.4, 1.0, 0.05, info=info)
    assert edge is not None and abs(edge[0] + 0.0667) < 0.006, (edge, info)  # 2.0 m: neighbourhood (-0.0717) still covered -> kept
    info = {}
    edge2 = PT.fit_lag(curve(-0.0725, 39.0, nan_below=-0.0725), -0.4, 1.0, 0.05, info=info)
    assert edge2 is None and info["why"].startswith("coverage gate"), (edge2, info)  # minimum on the coverage edge: 971b8d1 returned it
    info = {}
    full = PT.fit_lag(curve(-0.0725, 39.0), -0.4, 1.0, 0.05, info=info)
    assert full is not None and abs(full[0] + 0.0725) < 0.006 and not info["newer_uncovered"], (full, info)  # same minimum, coverage beyond it: kept
    hole = PT.fit_lag(curve(0.30, 39.0, nan_at=(0.35,)), -0.4, 1.0, 0.05)  # a NaN next to the minimum is excluded, not scored: the minimum is still found
    assert hole is not None and abs(hole[0] - 0.30) < 0.011, hole
    gone = curve(0.30, 39.0, nan_at=(0.30,))
    res = PT.fit_lag(gone, -0.4, 1.0, 0.05)  # the global minimum candidate itself is uncovered: the argmin lands on a covered candidate, never on the NaN
    assert res is None or (abs(res[0] - 0.30) > 1e-6 and np.isfinite(gone(np.array([res[0]]))).all() and np.isfinite(res[1])), res
    info = {}
    older = PT.fit_lag(curve(0.79, 39.0, nan_above=0.7919), -0.4, 1.0, 0.05, info=info)
    assert older is None and info["why"].startswith("coverage gate"), (older, info)  # the coverage edge on the OLDER side is gated too (both neighbours must be covered)
    assert (PT.MIN_COVER_PX, PT.COVER_RADIUS_S, PT.GRADED_NEWER_TRAVEL_M) == (100, 0.005, 2.0)  # the constants pinned in prereg 14.1 / 14.2 / 15.1
    print("F8 OK: fit_lag coverage gate: edge minimum rejected (coverage gate), 2.0 m minimum and fully covered curve kept, interior accepted")


def _stripes_clip(lags: dict, speed: float = 30.0):
    """Stripes scene (period 12 m along track, Skeptic finding 5) from the existing synth helpers: same geometry, depth and rows, only the ground texture differs."""
    import numpy as np
    import rv_pose_synth as S
    orig = S.render

    def render(cam, s, ref, speed=S.SPEED_MPS, phase=(0.0, 0.0, 0.0)):
        img, dep = orig(cam, s, ref, speed, phase)
        pos, d, up = S.pose_fn(s, speed)
        rot = PT_.ego_rot(d, up)
        cp, cd, cu = (np.asarray(x, float) for x in S.RIG[cam])
        org = (cp - np.asarray(ref, float)) @ rot + pos
        fwd = cd @ rot
        fwd /= np.linalg.norm(fwd)
        upw = cu @ rot
        right = np.cross(fwd, upw)
        right /= np.linalg.norm(right)
        upw = np.cross(right, fwd)
        ys, xs = np.mgrid[0:S.H, 0:S.W]
        ray = fwd[None, None] + ((xs + 0.5 - S.K[2]) / S.K[0])[..., None] * right - ((ys + 0.5 - S.K[3]) / S.K[1])[..., None] * upw
        ok = ray[..., 2] < -1e-3
        t = np.where(ok, -org[2] / np.where(ok, ray[..., 2], -1.0), np.nan)
        hit = org + t[..., None] * ray
        x, y = np.nan_to_num(hit[..., 0]), np.nan_to_num(hit[..., 1])
        im = np.stack([128.0 + 70.0 * np.sin(2.0 * np.pi * y / 12.0 + ph) + 12.0 * np.sin(0.7 * x + ch) for ch, ph in enumerate((0.0, 1.1, 2.3))], -1)
        return np.where(ok[..., None], im, 0.0), dep
    from python.viz import rv_pose_time as PT_
    d = Path(tempfile.mkdtemp(prefix="rvpose_stripes_"))
    S.render = render
    try:
        S.write_clip(d, lags, 46, speed=speed)
    finally:
        S.render = orig
    return d


def _table_of(d):
    import rv_pose_failsafe_check as F
    import rv_pose_synth_check as C
    clip = F.P.Clip(d)
    return _quiet(F.T.build_table, clip, None, C.CHAINS, scale=1, log=lambda *_: None, boot_seed=F.BOOT_SEED)


def f9_stripes_interior_alias_not_applied() -> None:
    # Skeptic e9a1bd2 finding 5: stripes (period 12 m), 30 m/s, newer lags beyond coverage. On e9a1bd2 narrow -0.10 / -0.15 / -0.19 were IDENTIFIED at the alias (+0.2967 / +0.2470 / +0.2070): a wrong applied lag.
    # Now: no lag may be applied (fallback), and the reason names the reverse-direction check.
    for inj in (-0.10, -0.15, -0.19):
        table, _ = _table_of(_stripes_clip({"narrow": inj}))
        cl = table.cams["narrow"]
        assert not cl.identified and table.lag_s("narrow") == 0.0, (inj, cl)
        assert "reverse-direction check" in cl.reason, (inj, cl.reason)
    for cam in ("wide", "narrowB"):
        table, _ = _table_of(_stripes_clip({cam: -0.10}))
        assert not table.cams[cam].identified and table.lag_s(cam) == 0.0, (cam, table.cams[cam])
    print("F9 OK: stripes 30 m/s newer lags -0.10/-0.15/-0.19 (narrow) and -0.10 (wide, narrowB): not identified, no lag applied, reverse-direction check named")


def f10_flag_only_when_coverage_gate_rejected_most_frames() -> None:
    # Skeptic e9a1bd2 findings 2 and 3: stripes narrow +0.057 is NOT identified because the constant-lag fit fails (0.77 of frames within +-0.02 s), while the newer side is uncovered in 45 of 46 frames and the coverage gate rejected 0.
    # The reason must NOT claim coverage (on e9a1bd2 it said "coverage gate: newer side uncovered or coverage-gated in 45 of 46 frames").
    table, frames = _table_of(_stripes_clip({"narrow": 0.057}))
    cl = table.cams["narrow"]
    f = frames["narrow"]
    assert not cl.identified and table.lag_s("narrow") == 0.0, cl
    assert sum(x["newer_uncovered"] for x in f) > len(f) / 2 and sum(x["why"].startswith("coverage gate") for x in f) * 2 <= len(f), "precondition: newer side uncovered in most frames, coverage gate rejected at most half"
    assert not cl.reason.startswith("coverage gate"), cl.reason
    print(f"F10 OK: stripes narrow +0.057 not identified for a non-coverage reason; reason '{cl.reason[:70]}'")


def main() -> None:
    if cv2 is None:
        skip_check("F1-F2", "cv2 not installed")
        return
    f1_runner_passes()
    f2_every_camera_checked()
    f3_wide_tamper_and_exit_code()
    f4_negative_graded_lag_is_graded()
    f5_near_bar_and_threshold_boundary()
    f6_newer_lag_beyond_travel_falls_back_with_flag()
    f7_slow_ego_negative_lag_still_recovers()
    f8_fit_lag_coverage_gate_unit()
    f9_stripes_interior_alias_not_applied()
    f10_flag_only_when_coverage_gate_rejected_most_frames()
    print("test_rv_pose_failsafe_check: OK")


if __name__ == "__main__":
    main()
