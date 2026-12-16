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


# Runtime only (no assertion changed): identical synthetic clips are rendered once and copied, and identical table builds
# (same clip bytes, same arguments, same build_table code) are computed once. Keyed by the clip content, so a different
# texture, seed, speed or lag is a different key. Cuts repeated renders/fits across F1-F12 so the file stays under the suite timeout.
import hashlib
import shutil

_CLIP_KEY: dict = {}
_RENDERED: dict = {}
_TABLES: dict = {}


def _dir_hash(d: Path) -> str:
    h = hashlib.sha1()
    for f in sorted(x for x in Path(d).rglob("*") if x.is_file()):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _install_cache() -> None:
    import rv_pose_synth as S
    import rv_pose_table as TB
    orig_write = S.write_clip

    def write_clip(out, lags, *a, **k):
        # texture-aware (Skeptic 8d67e4c finding 1): co_code of a closure does not hold its captured values (e.g. the stripe period),
        # so the key also carries co_consts, the closure cell values and an explicit texture id set on the render function.
        cells = []
        for c in (S.render.__closure__ or ()):
            try:
                v = c.cell_contents
            except ValueError:
                v = None
            cells.append(v.__code__.co_code if hasattr(v, "__code__") else repr(v))
        key = (repr(sorted(dict(lags).items())), repr(a), repr(sorted(k.items())), S.render.__code__.co_code, repr(S.render.__code__.co_consts),
               tuple(cells), getattr(S.render, "_texture_id", None))
        out = Path(out)
        if key in _RENDERED:
            shutil.copytree(_RENDERED[key], out, dirs_exist_ok=True)
            import json
            rows = [json.loads(x) for x in (out / "state.jsonl").read_text().splitlines()]
        else:
            rows = orig_write(out, lags, *a, **k)
            _RENDERED[key] = out
        _CLIP_KEY[str(out.resolve())] = key
        return rows
    S.write_clip = write_clip

    def memoize(fn):
        tag = fn.__code__.co_code

        def build_table(clip, *a, **k):
            d = str(Path(clip.dir).resolve())
            key = (_CLIP_KEY.get(d) or _dir_hash(d), d if d not in _CLIP_KEY else None, repr(a), repr(sorted((n, repr(v)) for n, v in k.items() if n != "log")), tag)
            if key not in _TABLES:
                _TABLES[key] = fn(clip, *a, **k)
            return _TABLES[key]
        return build_table
    TB.build_table = memoize(TB.build_table)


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
    assert n["rule"].startswith("graded") and n["ok"], n
    # prereg 16b (POST-HOC): narrowB +0.067 chained on narrow -0.057 is an accepted loss (reverse fit not identified -> fallback). It may fall back, but it must not apply a wrong lag.
    nb = r["per_cam_wrong_lag_rule"]["narrowB"]
    assert nb["ok"] or (nb["applied_s"] == 0.0 and not nb["identified"]), nb
    assert all(d["ok"] or (d["applied_s"] == 0.0 and not d["identified"]) for d in r["per_cam_wrong_lag_rule"].values()), r["per_cam_wrong_lag_rule"]
    print(f"F4 OK: narrow injected -0.057 s is graded and passes when recovered; narrowB applied {nb['applied_s']} (prereg 16b: fallback allowed, wrong lag not)")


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


def _stripes_clip(lags: dict, speed: float = 30.0, period: float = 12.0):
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
        im = np.stack([128.0 + 70.0 * np.sin(2.0 * np.pi * y / period + ph) + 12.0 * np.sin(0.7 * x + ch) for ch, ph in enumerate((0.0, 1.1, 2.3))], -1)
        return np.where(ok[..., None], im, 0.0), dep
    from python.viz import rv_pose_time as PT_
    skey = ("stripes", float(period), tuple(sorted(lags.items())), speed)
    if skey in _STRIPES:
        return _STRIPES[skey]
    d = Path(tempfile.mkdtemp(prefix="rvpose_stripes_"))
    render._texture_id = ("stripes", float(period))
    S.render = render
    try:
        S.write_clip(d, lags, 46, speed=speed)
    finally:
        S.render = orig
    _STRIPES[skey] = d
    return d


_STRIPES: dict = {}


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


def _forward_only_table(d):
    """The table the FORWARD fit alone would give: the reverse-direction check is switched off by making its trigger unreachable."""
    import rv_pose_table as TB
    src_path = Path(TB.__file__)
    src = src_path.read_text()
    key = "if cl.identified and per_frame and n_nu * 2 > len(per_frame):"
    assert key in src
    ns = dict(TB.__dict__)
    exec(compile(src.replace(key, "if False:", 1), str(src_path), "exec"), ns)
    import rv_pose_failsafe_check as F
    import rv_pose_synth_check as C
    clip = F.P.Clip(d)
    return _quiet(ns["build_table"], clip, None, C.CHAINS, scale=1, log=lambda *_: None, boot_seed=F.BOOT_SEED)


def _f11_parallel(scenes, workers: int = 6):
    """Run _f11_scene for every scene in up to 'workers' fresh subprocesses of this file (runtime only; results identical to serial)."""
    import pickle
    import subprocess
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f11_par_"))
    chunks = [list(range(i, len(scenes), workers)) for i in range(workers)]
    procs = []
    for w, idx in enumerate(chunks):
        if not idx:
            continue
        inp = tmp / f"in_{w}.pkl"
        inp.write_bytes(pickle.dumps([scenes[i] for i in idx]))
        procs.append((idx, tmp / f"out_{w}.pkl", subprocess.Popen([sys.executable, str(Path(__file__).resolve().with_name("test_rv_pose_failsafe_stripes_check.py")), "--f11-worker", str(inp), str(tmp / f"out_{w}.pkl")])))
    out = [None] * len(scenes)
    for idx, outp, pr in procs:
        rc = pr.wait()
        assert rc == 0, ("F11 worker failed", rc)
        for i, res in zip(idx, pickle.loads(outp.read_bytes())):
            out[i] = res
    return out


def _f11_worker(inp: str, outp: str) -> None:
    import pickle
    scenes = pickle.loads(Path(inp).read_bytes())
    Path(outp).write_bytes(pickle.dumps([_f11_scene(sc) for sc in scenes]))


def _f11_scene(scene):
    import rv_pose_synth as S
    name, tex, lags, speed = scene
    d = _stripes_clip(lags, speed) if tex == "stripes" else None
    if d is None:
        d = Path(tempfile.mkdtemp(prefix="rvpose_f11_"))
        S.write_clip(d, lags, 46, speed=speed)
    full, _ = _table_of(d)
    fwd, _ = _forward_only_table(d)
    return full, fwd


def f11_veto_only_property() -> None:
    # GVD ruling 6:30 AM condition (a): the veto may only remove an applied lag. For every camera of every scene: final lag in {forward lag, 0 / row-pose fallback}.
    import rv_pose_synth as S
    scenes = []
    scenes.append(("repo run5", None, {"narrow": 0.057, "wide": 0.325, "narrowB": 0.067}, 30.0))
    for lag in (-0.380, -0.270, -0.220):
        scenes.append((f"repo run5b {lag}", None, {"narrow": 0.057, "narrowB": 0.067, "wide": lag}, 30.0))
    for lag in (-0.08, -0.10, -0.15, -0.19, -0.20, -0.05, 0.10, 0.325):
        scenes.append((f"stripes narrow {lag}", "stripes", {"narrow": lag}, 30.0))
    scenes.append(("stripes wide -0.08", "stripes", {"wide": -0.08}, 30.0))
    scenes.append(("repo synth default", None, {"narrow": -0.043, "wide": 0.350, "narrowB": -0.080}, 30.0))
    scenes.append(("repo 10 m/s", None, {"narrow": -0.19}, 10.0))
    n_checked = 0
    results = _f11_parallel(scenes)
    for (name, tex, lags, speed), (full, fwd) in zip(scenes, results):
        for cam in ("narrow", "wide", "narrowB"):
            a, b = full.lag_s(cam), fwd.lag_s(cam)
            assert abs(a - b) < 1e-12 or a == 0.0, (name, cam, "final", a, "forward", b)
            if a == 0.0 and b != 0.0:
                assert not full.cams[cam].identified, (name, cam)
            n_checked += 1
    print(f"F11 OK: veto-only property holds for {n_checked} camera results over {len(scenes)} scenes: final lag in {{forward lag, 0}}")


def f12_reverse_unidentified_falls_back() -> None:
    # prereg 16b (GVD 6:30 AM, option b): stripes wide injected -0.08 s: forward fit identified at the alias +0.3167, reverse fit NOT identified, newer side uncovered in most frames.
    # The lag cannot be confirmed, so the camera must fall back to row poses with the flag set and the reason must name it. On 8d6223d the alias +0.3167 was applied.
    table, frames = _table_of(_stripes_clip({"wide": -0.08}))
    cl = table.cams["wide"]
    fwd, _ = _forward_only_table(_stripes_clip({"wide": -0.08}))
    assert fwd.cams["wide"].identified and abs(fwd.lag_s("wide") - 0.3167) < 0.01, fwd.cams["wide"]  # precondition: the forward fit alone applies the alias
    assert sum(x["newer_uncovered"] for x in frames["wide"]) * 2 > len(frames["wide"]), "precondition: newer side uncovered in most frames"
    assert not cl.identified and table.lag_s("wide") == 0.0, cl
    assert "reverse-direction check: not confirmed" in cl.reason, cl.reason
    print(f"F12 OK: stripes wide -0.08: forward alias {fwd.lag_s('wide'):+.4f} -> final identified={cl.identified}, applied {table.lag_s('wide')}, reason '{cl.reason[:90]}'")


def f13_render_cache_key_is_texture_aware() -> None:
    # Skeptic 8d67e4c finding 1: the test caches must tell stripe textures apart. Periods 12 m and 6 m, same lags and speed, must give different clips.
    d12 = _stripes_clip({"wide": -0.08}, 30.0, period=12.0)
    d6 = _stripes_clip({"wide": -0.08}, 30.0, period=6.0)
    assert d12 != d6 and _dir_hash(d12) != _dir_hash(d6), "stripe periods 12 m and 6 m produced the same cached clip (cache key ignores the stripe period)"
    # _stripes_clip renders into a fresh dir, so this goes through the render cache in write_clip as well as the _STRIPES dir cache.
    print("F13 OK: stripe periods 12 m and 6 m give different clips (clip cache and render cache are texture-aware)")


def f14_margin_pin_travel_vs_coverage() -> None:
    # GVD margin ruling 2026-12-16 9:05 AM CST, condition (b): pin the disclosed margin (0.0008 s at true lag -0.0667 s, 30 m/s) so a change to the travel
    # range or the coverage gate that shrinks it below 0 fails loudly. Test-only, no new tunable: uses the existing PT constants and the repo synth scene (default seed).
    # Margin = deepest coverage edge (lowest covered candidate lag over the frames, fully covered frames excluded) minus the neighbourhood edge (true - COVER_RADIUS_S);
    # positive = the neighbourhood of the true lag is still covered in the frames that reach furthest.
    import numpy as np
    import rv_pose_synth as S
    import rv_pose_table as T
    import rv_far_preview as P
    from python.viz import rv_pose_time as PT
    true = -PT.GRADED_NEWER_TRAVEL_M / 30.0  # -0.0667 s: 2.0 m of travel at 30 m/s
    nb = true - PT.COVER_RADIUS_S
    d = Path(tempfile.mkdtemp(prefix="rvpose_f14_"))
    S.write_clip(d, {"narrow": -0.0667}, 46)
    clip = P.Clip(d)
    track = PT.PoseTrack.from_rows(clip.rows, PT.CS.CLOCK_SIM)

    def c2w(cm, row, lag):
        c = clip.cams[cm]
        s = track.time_of_row(row) - lag
        rot, pos = track.at(s)
        return PT.cam_to_world(rot, pos, clip.ref, cam_pos_o=c["pos_m"], cam_dir_o=c["direction"], cam_up_o=c["up"])
    grid = np.round(np.arange(-0.12, -0.060 + 1e-9, 0.0005), 6)  # the coverage edge on this scene lies in this band; a frame covered at -0.080 would show as edge -0.080
    edges = []
    for j in range(len(clip.rows)):
        a, b = T.load_view(clip, None, "main", j, 1), T.load_view(clip, None, "narrow", j, 1)
        if a is None or b is None:
            continue
        c = np.asarray(PT.cross_cam_residuals(grid, a[1], a[0], a[2], b[0], b[1], b[2], c2w("main", j, 0.0), lambda m, j=j: c2w("narrow", j, m), min_px=PT.MIN_COVER_PX), float)
        idx = np.where(np.isfinite(c))[0]
        if len(idx) and grid[idx.min()] > -0.1199:  # covered at the band start = covered further out, not an edge in this band
            edges.append(float(grid[idx.min()]))
    deepest = min(edges)
    margin = nb - deepest
    assert margin >= 0.0, (margin, deepest, nb)  # the ruling's floor: the margin must not shrink below 0
    assert abs(margin - 0.0008) < 0.00025, (margin, deepest, nb)  # pins the disclosed 0.0008 s (grid step 0.0005 s)
    print(f"F14 OK: margin at true {true:+.4f} s: neighbourhood edge {nb:+.4f}, deepest coverage edge {deepest:+.4f}, margin {margin:.4f} s (pinned 0.0008)")


def main() -> None:
    if cv2 is None:
        skip_check("F1-F2", "cv2 not installed")
        return
    _install_cache()
    f1_runner_passes()
    f2_every_camera_checked()
    f3_wide_tamper_and_exit_code()
    f4_negative_graded_lag_is_graded()
    f5_near_bar_and_threshold_boundary()
    f6_newer_lag_beyond_travel_falls_back_with_flag()
    f7_slow_ego_negative_lag_still_recovers()
    f8_fit_lag_coverage_gate_unit()
    f12_reverse_unidentified_falls_back()
    f13_render_cache_key_is_texture_aware()
    f14_margin_pin_travel_vs_coverage()
    print("test_rv_pose_failsafe_check: OK")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--f11-worker":
        _f11_worker(sys.argv[2], sys.argv[3])
    else:
        main()
