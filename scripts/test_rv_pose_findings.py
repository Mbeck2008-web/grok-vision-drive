#!/usr/bin/env python3
"""Offline checks for Skeptic's static findings on #365 (rv-pose-at-capture, Tracer; prereg section 7.3 / 8). Synthetic data only. Each check runs on its own; a failing check
does not hide the others (the runner prints one line per check and exits 1 when any failed).

F1a chain through the builder CLI (narrowB <- narrow, known lags 0.043 / 0.030): the chained lag is the lag vs main (not the reference's lag added again), its CI contains it and is <= 0.04 s wide.
F1b a chain whose combined CI is wider than 0.04 s is NOT identified although each link is <= 0.04 s (absolute bar on the combined width).
F1c compose_chain: widths add, the point estimate is inside the CI, main as reference is the identity, unidentified links stay unidentified; an ASYMMETRIC reference CI shifts the interval the right way.
F1d real pipeline: a perturbed (off by +0.010 s) but honest reference estimate with an asymmetric CI still yields a chained CI that contains the true lag.
F1e a chained camera whose reference is not identified is not fitted at all (no per-frame fits, n = 0, reason names the reference).
F2  the builder exits 3 (table still written) when no camera other than the reference is identified.
F3  a bimodal per-frame lag distribution whose median CI is narrow is not identified; a clean one with a few outliers still is.
F4  from_json re-validates a hand-edited table (identified without CI / lag outside CI / wide CI / n < 30 / unidentified with a lag / wrong clock / reference with a lag).
F5  stamped lags: validity gate only (finite values, >= 30 stamped rows); per-frame-varying stamped lags are USED, not fallen back; < 30 stamped rows falls back to the table / the row pose.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

try:
    import cv2  # noqa: E402,F401
except Exception:  # pragma: no cover
    cv2 = None

CS = PT.CS
PY = sys.executable


def _build_cli(clip: Path, out: Path, chains: str):
    return subprocess.run([PY, str(ROOT / "scripts" / "rv_pose_table.py"), "--clip", str(clip), "--out", str(out), "--scale", "1", "--chains", chains],
                          capture_output=True, text=True, timeout=900)


def f1a_chain_cli() -> None:
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f1_"))
    S.write_clip(tmp / "clip", {"narrow": 0.043, "narrowB": 0.030}, 46)
    res = _build_cli(tmp / "clip", tmp / "t.json", "narrow:main,narrowB:narrow")
    assert res.returncode == 0, res.stdout + res.stderr
    t = json.loads((tmp / "t.json").read_text())
    n, b = t["cams"]["narrow"], t["cams"]["narrowB"]
    assert n["identified"] and abs(n["lag_s"] - 0.043) < 1e-3, n
    assert b["identified"], b
    assert abs(b["lag_s"] - 0.030) < 1e-3, ("chained lag must be the lag vs main (0.030), not 0.043 + 0.030", b)
    lo, hi = b["ci_s"]
    assert lo <= b["lag_s"] <= hi, ("the CI must contain the point estimate", b)
    assert lo <= 0.030 <= hi and hi - lo <= 0.04 + 1e-9, b


def f1b_wide_chain_not_identified() -> None:
    if cv2 is None:
        return skip_check("F1b", "cv2 not installed")
    import rv_pose_synth as S
    import rv_far_preview as P
    import rv_pose_table as T
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f1b_"))
    S.write_clip(tmp / "clip", {"narrow": 0.043, "narrowB": 0.030}, 8)
    calls = []
    orig = PT.fit_camera_lag

    def fake(v, **kw):  # each link alone is 0.03 s wide (<= 0.04): identified; together 0.06 s
        calls.append(1)
        return PT.CamLag(0.043, (0.028, 0.058), 40, True, "fitted") if len(calls) == 1 else PT.CamLag(0.030, (0.015, 0.045), 40, True, "fitted")

    PT.fit_camera_lag = fake
    try:
        corr, _ = T.build_table(P.Clip(tmp / "clip"), None, {"narrow": "main", "narrowB": "narrow"}, scale=1, log=lambda *_: None)
    finally:
        PT.fit_camera_lag = orig
    n, b = corr.cams["narrow"], corr.cams["narrowB"]
    assert n.identified and n.ci_s[0] <= n.lag_s <= n.ci_s[1], n
    assert not b.identified and b.lag_s == 0.0, ("combined CI 0.06 s > the 0.04 s bar must not be identified", b)
    assert b.ci_s is not None and b.ci_s[1] - b.ci_s[0] > 0.04, b


def f1c_compose_chain() -> None:
    ref = PT.CamLag(0.043, (0.040, 0.047), 45, True, "fitted")
    fit = PT.CamLag(0.030, (0.028, 0.032), 45, True, "fitted")
    c = PT.compose_chain(fit, ref, "narrow")
    assert c.identified and c.lag_s == 0.030, c
    assert c.ci_s[0] <= c.lag_s <= c.ci_s[1], c
    assert abs((c.ci_s[1] - c.ci_s[0]) - ((0.032 - 0.028) + (0.047 - 0.040))) < 1e-9, c  # widths add
    m = PT.compose_chain(fit, PT.CamLag(0.0, (0.0, 0.0), 0, True, "reference"), "main")
    assert m.identified and m.lag_s == 0.030 and m.ci_s == (0.028, 0.032), m  # main as the reference: identity
    assert not PT.compose_chain(fit, PT.CamLag(0.0, None, 0, False, "x"), "narrow").identified
    nr = PT.compose_chain(fit, PT.CamLag(0.0, (0.0, 0.01), 20, False, "n_frames 20 < 30"), "narrow")  # unidentified reference WITH a CI: still not identified
    assert not nr.identified and nr.lag_s == 0.0 and "not identified" in nr.reason, nr
    bad = PT.compose_chain(PT.CamLag(0.0, (0.0, 0.0), 10, False, "n_frames 10 < 30"), ref, "narrow")
    assert not bad.identified and bad.lag_s == 0.0 and "n_frames" in bad.reason, bad
    asy = PT.compose_chain(PT.CamLag(0.030, (0.028, 0.032), 45, True, "fitted"), PT.CamLag(0.043, (0.040, 0.055), 45, True, "fitted"), "narrow")
    # fit = true + (ref_est - ref_true), ref_true in [0.040, 0.055]: true in [0.028 - (0.043 - 0.040), 0.032 + (0.055 - 0.043)] = [0.025, 0.044]
    assert asy.identified and abs(asy.ci_s[0] - 0.025) < 1e-9 and abs(asy.ci_s[1] - 0.044) < 1e-9, asy
    wide = PT.compose_chain(PT.CamLag(0.03, (0.01, 0.04), 45, True, "fitted"), PT.CamLag(0.043, (0.03, 0.06), 45, True, "fitted"), "narrow")
    assert not wide.identified and "combined CI width" in wide.reason, wide


def f1d_perturbed_reference_real_pipeline() -> None:
    if cv2 is None:
        return skip_check("F1d", "cv2 not installed")
    import rv_pose_synth as S
    import rv_far_preview as P
    import rv_pose_table as T
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f1d_"))
    S.write_clip(tmp / "clip", {"narrow": 0.043, "narrowB": 0.030}, 46)
    orig, calls = PT.fit_camera_lag, []

    def fake(v, **kw):  # the reference (narrow) comes out 0.010 s too high, with an asymmetric CI that still covers the truth 0.043; the chained camera is fitted for real against it
        calls.append(1)
        if len(calls) == 1:
            return PT.CamLag(0.053, (0.040, 0.056), 45, True, "perturbed reference")
        return orig(v, **kw)

    PT.fit_camera_lag = fake
    try:
        corr, _ = T.build_table(P.Clip(tmp / "clip"), None, {"narrow": "main", "narrowB": "narrow"}, scale=1, log=lambda *_: None)
    finally:
        PT.fit_camera_lag = orig
    b = corr.cams["narrowB"]
    assert b.identified, b
    assert abs(b.lag_s - 0.040) < 2e-3, ("fit = true lag + the reference's error (0.030 + 0.010)", b)
    assert b.ci_s[0] <= 0.030 <= b.ci_s[1], ("the chained CI must contain the true lag 0.030", b)  # swapped offsets give [0.037, 0.053]


def f1e_unidentified_reference_not_fitted() -> None:
    if cv2 is None:
        return skip_check("F1e", "cv2 not installed")
    import rv_pose_synth as S
    import rv_far_preview as P
    import rv_pose_table as T
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f1e_"))
    S.write_clip(tmp / "clip", {"narrow": 0.043, "narrowB": 0.030}, 8)  # 8 rows: narrow has < 30 fitted frames -> not identified
    corr, frames = T.build_table(P.Clip(tmp / "clip"), None, {"narrow": "main", "narrowB": "narrow"}, scale=1, log=lambda *_: None)
    assert not corr.cams["narrow"].identified
    b = corr.cams["narrowB"]
    assert "narrow" in frames and "narrowB" not in frames, list(frames)  # nothing was fitted for the chained camera
    assert not b.identified and b.n == 0 and b.ci_s is None and b.reason == "reference narrow not identified", b


def f2_exit_nonzero_when_nothing_identified() -> None:
    import rv_pose_synth as S
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_f2_"))
    S.write_clip(tmp / "clip", {"narrow": 0.043}, 8)  # 8 rows: every camera has < 30 fitted frames -> none identified
    res = _build_cli(tmp / "clip", tmp / "t.json", "narrow:main,wide:main")
    assert res.returncode == 3, (res.returncode, res.stdout, res.stderr)
    assert "could be identified" in res.stderr, res.stderr
    t = json.loads((tmp / "t.json").read_text())  # the table is still written (nothing identified, every lag 0.0)
    assert not t["cams"]["narrow"]["identified"] and t["cams"]["narrow"]["lag_s"] == 0.0 and "n_frames" in t["cams"]["narrow"]["reason"], t["cams"]["narrow"]


def f3_bimodal_not_identified() -> None:
    rng = np.random.default_rng(11)
    v = rng.permutation(np.r_[np.zeros(42), np.full(18, 0.06)]) + rng.normal(0.0, 0.002, 60)  # exactly 70 % at 0.00, 30 % at 0.06, shuffled
    lo, hi = PT.block_bootstrap_ci(v)
    assert hi - lo <= 0.04, ("precondition: the median's CI alone would identify this camera", lo, hi)
    c = PT.fit_camera_lag(list(v))
    assert not c.identified and c.lag_s == 0.0 and "constant lag" in c.reason, c
    clean = list(0.02 + rng.normal(0.0, 0.002, 54)) + [0.3, -0.2, 0.4, 0.5, -0.3, 0.9]  # 10 % gross outliers: still a constant lag
    k = PT.fit_camera_lag(clean)
    assert k.identified and abs(k.lag_s - 0.02) < 2e-3, k
    mild = PT.fit_camera_lag(list(rng.permutation(np.r_[np.full(51, 0.02), np.full(9, 0.2)])))
    assert mild.identified, mild  # 85 % near the median: passes the 80 % gate
    two = PT.fit_camera_lag(list(rng.permutation(np.r_[np.zeros(30), np.full(30, 0.05)])))
    assert not two.identified, two


def f4_from_json_revalidates() -> None:
    def tab(**cam):
        base = {"lag_s": 0.03, "ci_s": [0.02, 0.04], "n": 45, "identified": True, "reason": "fitted"}
        base.update(cam)
        return {"kind": PT.TABLE_KIND, "version": PT.TABLE_VERSION, "ref_cam": "main", "clock": CS.CLOCK_SIM,
                "cams": {"main": {"lag_s": 0.0, "ci_s": [0.0, 0.0], "n": 0, "identified": True, "reason": "reference"}, "narrow": base}}
    ok = PT.PoseCorrection.from_json(tab())
    assert ok.lag_s("narrow") == 0.03 and ok.lag_s("main") == 0.0
    cases = {"identified without a CI": tab(ci_s=None), "lag outside its CI": tab(lag_s=0.2), "CI wider than 0.04 s": tab(ci_s=[-0.1, 0.1]),
             "n < 30": tab(n=5), "unidentified but a lag": tab(identified=False, lag_s=0.3), "NaN CI": tab(ci_s=[float("nan"), 0.04])}
    clk = tab()
    clk["clock"] = CS.CLOCK_PERF
    cases["clock is not the pose clock"] = clk
    ref = tab()
    ref["cams"]["main"]["lag_s"] = 0.1
    ref["cams"]["main"]["ci_s"] = [0.09, 0.11]
    cases["reference camera with a lag"] = ref
    for name, d in cases.items():
        try:
            PT.PoseCorrection.from_json(json.loads(json.dumps(d)))
        except ValueError:
            continue
        raise AssertionError(f"hand-edited table accepted: {name}")


def _stamped_rows(n: int, extra_fn) -> list[dict]:
    rows = []
    for j in range(n):
        s = 10.0 + 0.1 * j
        pos, d, up = [12.0 * np.sin(0.25 * s), 15.0 * s, 0.0], [3.0 * np.cos(0.25 * s), 15.0, 0.0], [0.0, 0.0, 1.0]
        p = s + 1000.0
        cams = {}
        for cam, extra in (("main", 0.0), ("narrow", extra_fn(j))):
            est = p - 0.12 - extra
            cams[cam] = {"cap_lo": est, "cap_est": est, "cap_hi": est, "cap_clock": CS.CLOCK_PERF, "cap_how": "first"}
        rows.append({"i": j, "t": 5000.0 + j, "ego": {"pos": pos, "dir": d, "up": up, "sim_t": s, "speed_mps": 15.0, "pc_before": p - 0.002, "pc_after": p + 0.002}, "cams": cams})
    return rows


def f5_stamped_gate() -> None:
    table = PT.PoseCorrection({"narrow": PT.CamLag(0.4, (0.39, 0.41), 40, True, "table")})
    rng = np.random.default_rng(5)
    good = PT.CapturePoses(_stamped_rows(40, lambda j: 0.25 + rng.normal(0, 0.003)), table)
    assert good.how("narrow", 15) == "stamped" and abs(good.lag_s("narrow", 15) - 0.25) < 0.02, (good.how("narrow", 15), good.lag_s("narrow", 15))
    ex = rng.uniform(0.05, 0.45, 60)  # a stamped lag that varies per frame by 0.4 s: exactly what stamps are for
    var = PT.CapturePoses(_stamped_rows(60, lambda j: float(ex[j])), table)
    for j in (7, 15, 33, 50):
        assert var.how("narrow", j) == "stamped" and abs(var.lag_s("narrow", j) - ex[j]) < 1e-9, (j, var.how("narrow", j), var.lag_s("narrow", j), ex[j])
    bi = rng.permutation(np.r_[np.ones(42, bool), np.zeros(18, bool)])
    bimodal = PT.CapturePoses(_stamped_rows(60, lambda j: 0.25 if bi[j] else 0.40), table)
    assert bimodal.how("narrow", 15) == "stamped" and abs(bimodal.lag_s("narrow", 15) - (0.25 if bi[15] else 0.40)) < 1e-9
    few = PT.CapturePoses(_stamped_rows(20, lambda j: 0.25), table)
    assert few.how("narrow", 10) == "table", few.how("narrow", 10)  # 20 stamped rows < 30: not identified
    assert good.how("main", 15) == "stamped" and good.lag_s("main", 15) == 0.0


TESTS = [f1a_chain_cli, f1b_wide_chain_not_identified, f1c_compose_chain, f1d_perturbed_reference_real_pipeline, f1e_unidentified_reference_not_fitted, f2_exit_nonzero_when_nothing_identified, f3_bimodal_not_identified, f4_from_json_revalidates, f5_stamped_gate]


def main() -> int:
    failed = 0
    for t in TESTS:
        if cv2 is None and t in (f1a_chain_cli, f2_exit_nonzero_when_nothing_identified):
            skip_check(t.__name__, "cv2 not installed")
            continue
        try:
            t()
            print(f"{t.__name__}: ok")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"{t.__name__}: FAIL {type(e).__name__}: {str(e)[:300]}")
            traceback.print_exc(limit=2)
    print("test_rv_pose_findings:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
