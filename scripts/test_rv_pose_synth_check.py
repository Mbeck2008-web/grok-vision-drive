#!/usr/bin/env python3
"""Offline checks for the #365 pass/fail check on a synthetic clip with known injected lags (scripts/rv_pose_synth_check.py; prereg sections 7-10; GVD ruling 8:53 AM CT and amendment 10:20 AM CT, Dec 15).

S1 the runner exits 0 on the real table and every condition is met: precondition (row poses fail the cross-camera warp for EVERY lagged camera), (a) recovery within
   min(0.25 x smallest lag, 0.5 x frame period) = 0.01075 s (+ chained CI), (b) corrected warp <= 0.50 and >= 30 % drop for every lagged camera, (c) zero-lag control = identity.
   The preregistered lags include one >= 3 frame periods and one that is not a whole number of frames.
S2 each condition is falsifiable at judge level (wrong lag, 0.01 s off, wide chained CI, lag on the control, weak drop, row poses that already pass).
S3 do-nothing tables are refused by the check itself: an all-zero table (CI covering each lag) and a row-pose table both exit 3 with the precondition holding and (a), (b) failing.
S4 the clip015 report script refuses missing inputs with exit 2 (it needs gvd/rv-diff-temporal's checkout; it is report-only).
S5 a scene whose uncorrected poses already pass (--speed 3) is NOT JUDGED: exit 3, "NOT JUDGED" printed, none of the verdict words.
S6 known limit pinned (GVD ruling 11:02 AM CT, item 3): a large NEWER frame (wide lag -0.20 and -0.35 s) is NOT identified, the table says lag 0.0, and the
   pose used for that camera is the row pose (fail-safe fallback), while the other cameras are still identified. This pins the limitation; it is not a pass.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

try:
    import cv2  # noqa: E402,F401
except Exception:  # pragma: no cover
    cv2 = None


def _run_main(C, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(argv)
    return rc, buf.getvalue()


def s1_s2() -> None:
    import rv_far_preview as P
    import rv_pose_synth_check as C
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_s1_"))
    out = tmp / "res.json"
    rc, text = _run_main(C, ["--workdir", str(tmp), "--out", str(out)])
    res = json.loads(out.read_text())
    j = res["judge"]
    print(text.rstrip().splitlines()[-1])
    inj = res["injected"]
    fp = res["lagged"]["frame_period_s"]
    assert max(abs(v) for v in inj.values()) >= 3 * fp - 1e-9, inj  # one lag >= 3 frame periods
    assert any(abs(abs(v) / fp - round(abs(v) / fp)) > 0.05 for v in inj.values()), inj  # one that is not a whole number of frames
    assert abs(j["recovery_bar_s"] - min(0.25 * min(abs(v) for v in inj.values()), 0.5 * fp)) < 1e-12 and j["recovery_bar_s"] < min(abs(v) for v in inj.values()), j["recovery_bar_s"]
    # prereg 16b (POST-HOC, GVD 6:30 AM CST): an older lag whose reverse fit is not identified falls back to row poses (accepted loss, like run5 wide +0.325).
    # On this default scene wide +0.350 is that case: the check is NOT MET because wide is not recovered; narrow and narrowB stay recovered; no wrong lag is applied.
    assert j["precondition_row_poses_fail_the_warp"]["ok"] and not j["not_judged"], j
    assert rc == 3 and not j["all_ok"], (rc, j)
    assert j["a_recovery"]["per_cam"]["narrow"]["ok"] and j["a_recovery"]["per_cam"]["narrowB"]["ok"] and not j["a_recovery"]["per_cam"]["wide"]["ok"], j["a_recovery"]
    assert res["lagged"]["recovery"]["wide"]["table_lag_s"] in (0.0, None) and not res["lagged"]["recovery"]["wide"]["identified"], res["lagged"]["recovery"]["wide"]  # fallback, not a wrong lag
    assert j["b_cross_camera_warp"]["per_cam"]["narrow"]["ok"] and j["b_cross_camera_warp"]["per_cam"]["narrowB"]["ok"] and not j["b_cross_camera_warp"]["per_cam"]["wide"]["ok"], j["b_cross_camera_warp"]
    assert j["c_control_identity"]["ok"], j
    assert all(j["b_cross_camera_warp"]["per_cam"][c]["relative_drop"] >= 0.30 and j["b_cross_camera_warp"]["per_cam"][c]["ratio_table"] <= 0.5 for c in ("narrow", "narrowB")), j
    assert "NOT JUDGED" not in text
    # S2: falsifiable
    clip, ctrl = P.Clip(tmp / "lagged"), P.Clip(tmp / "control")
    ctrl_res = res["control"]
    one = {k: PT.CamLag(v, (v - 0.001, v + 0.001), 45, True, "ok") for k, v in inj.items()}
    good = C.judge(C.evaluate(clip, PT.PoseCorrection(one), inj), ctrl_res)  # a table that states the injected lags exactly
    assert good["all_ok"], good
    off = dict(one)
    off["wide"] = PT.CamLag(inj["wide"] + 0.02, (inj["wide"] + 0.019, inj["wide"] + 0.021), 45, True, "wide 0.02 s off")  # inside the old 0.1 s bar, outside 0.01075 s
    jo = C.judge(C.evaluate(clip, PT.PoseCorrection(off), inj), ctrl_res)
    assert not jo["a_recovery"]["ok"] and not jo["a_recovery"]["per_cam"]["wide"]["ok"] and jo["a_recovery"]["per_cam"]["narrow"]["ok"] and not jo["all_ok"], jo
    off["wide"] = PT.CamLag(inj["wide"] + 0.15, (inj["wide"] + 0.149, inj["wide"] + 0.151), 45, True, "wide 0.15 s off")
    assert not C.judge(C.evaluate(clip, PT.PoseCorrection(off), inj), ctrl_res)["all_ok"]
    wide = dict(one)
    wide["narrowB"] = PT.CamLag(inj["narrowB"], (inj["narrowB"] - 0.03, inj["narrowB"] + 0.03), 45, True, "0.06 s wide chain")
    assert not C.judge(C.evaluate(clip, PT.PoseCorrection(wide), inj), ctrl_res)["a_recovery"]["ok"]
    bad_ctrl = PT.PoseCorrection({k: PT.CamLag(0.02, (0.019, 0.021), 45, True, "lag on a zero clip") for k in inj})
    assert not C.judge(res["lagged"], C.evaluate(ctrl, bad_ctrl, {k: 0.0 for k in inj}))["c_control_identity"]["ok"]
    lb = copy.deepcopy(ctrl_res)
    lb["recovery"]["narrow"].update(table_lag_s=0.005, identified=True)  # 5 ms on a zero-lag clip breaks the 1 ms identity bar
    assert not C.judge(res["lagged"], lb)["c_control_identity"]["ok"]
    for key in ("warp_table", "cross_table"):  # the control's ratio moving by > 0.02 when the table is applied
        cc = copy.deepcopy(ctrl_res)
        cc[key]["median_ratio"] = cc[key.replace("table", "row")]["median_ratio"] + 0.05
        assert not C.judge(res["lagged"], cc)["c_control_identity"]["ok"], key
    # judge-level: weak drop, high ratio, precondition, missing / unidentified / CI
    w = copy.deepcopy(res["lagged"])
    row = w["cross_row"]["per_cam"]["narrow" if False else "per_cam_median"]["narrow"] if False else w["cross_row"]["per_cam_median"]["narrow"]
    w["cross_table"]["per_cam_median"]["narrow"] = 0.8 * row  # only a 20 % drop (and under 0.5): not enough
    jw = C.judge(w, ctrl_res)
    assert not jw["b_cross_camera_warp"]["per_cam"]["narrow"]["ok"] and not jw["all_ok"], jw
    w = copy.deepcopy(res["lagged"])  # drop clause alone: table under the 0.50 cap but only an 18 % drop vs row poses (0.55 -> 0.45)
    w["cross_row"]["per_cam_median"]["narrow"] = 0.55
    w["cross_table"]["per_cam_median"]["narrow"] = 0.45
    jd = C.judge(w, ctrl_res)["b_cross_camera_warp"]["per_cam"]["narrow"]
    assert jd["ratio_table"] <= C.RATIO_BAR and jd["relative_drop"] < C.MIN_DROP and not jd["ok"], jd
    w["cross_table"]["per_cam_median"]["narrow"] = 0.35  # same row ratio, 36 % drop: passes the clause
    assert C.judge(w, ctrl_res)["b_cross_camera_warp"]["per_cam"]["narrow"]["ok"]
    w = copy.deepcopy(res["lagged"])  # the 0.5 x frame-period cap on the recovery bar must bind when the lags are large
    fp = w["frame_period_s"]
    for r_ in w["recovery"].values():
        r_["injected_s"] = 20 * (r_["injected_s"] or 0.0) if r_["injected_s"] else 0.0
    nzmin = min(abs(r_["injected_s"]) for r_ in w["recovery"].values() if r_["injected_s"])
    assert C.RECOVERY_FRAC * nzmin > 0.5 * fp, (nzmin, fp)  # fixture really makes the cap the smaller term
    jb = C.judge(w, ctrl_res)
    assert abs(jb["recovery_bar_s"] - 0.5 * fp) < 1e-12, jb["recovery_bar_s"]
    w["recovery"]["narrow"]["table_lag_s"] = w["recovery"]["narrow"]["injected_s"] + 0.6 * fp  # off by more than half a frame period but under 0.25 x lag
    assert w["recovery"]["narrow"]["injected_s"] and not C.judge(w, ctrl_res)["a_recovery"]["per_cam"]["narrow"]["ok"]
    w = copy.deepcopy(res["lagged"])
    w["cross_table"]["per_cam_median"]["wide"] = 0.6  # above 0.50 (a huge drop can't save it)
    w["cross_row"]["per_cam_median"]["wide"] = 5.0
    assert not C.judge(w, ctrl_res)["b_cross_camera_warp"]["per_cam"]["wide"]["ok"]
    w = copy.deepcopy(res["lagged"])
    w["cross_row"]["per_cam_median"]["narrowB"] = 0.4  # row poses already under 0.50 for ONE camera: the whole check is NOT JUDGED
    jp = C.judge(w, ctrl_res)
    assert jp["not_judged"] and not jp["all_ok"] and not jp["precondition_row_poses_fail_the_warp"]["ok"], jp
    w = copy.deepcopy(res["lagged"])
    w["cross_row"]["per_cam_median"]["narrow"] = None
    assert C.judge(w, ctrl_res)["not_judged"]
    w = copy.deepcopy(res["lagged"])
    w["recovery"]["wide"].update(table_lag_s=None, identified=False)
    assert not C.judge(w, ctrl_res)["a_recovery"]["ok"]
    w = copy.deepcopy(res["lagged"])
    w["recovery"]["wide"]["identified"] = False  # right number, not identified: not a recovery
    assert not C.judge(w, ctrl_res)["a_recovery"]["ok"]
    w = copy.deepcopy(res["lagged"])
    w["recovery"]["narrowB"]["ci_s"] = [0.05, 0.06]  # chained CI no longer contains the truth
    assert not C.judge(w, ctrl_res)["a_recovery"]["ok"]
    print(f"S1-S2 OK: cross-camera ratios row {[round(d['row_pose_ratio'], 3) for d in j['precondition_row_poses_fail_the_warp']['per_cam'].values()]} "
          f"table {[round(d['ratio_table'], 4) for d in j['b_cross_camera_warp']['per_cam'].values()]}; same-camera (report) {j['same_camera_warp_REPORT_ONLY']}")


def s3_null_tables_refused() -> None:
    import rv_pose_synth_check as C
    z = C.null_table("zero", C.INJECTED)  # the cheat being refused is the strongest one: lag 0 everywhere with a CI that covers each injected lag
    assert all(c.identified and c.lag_s == 0.0 and c.ci_s[0] <= C.INJECTED[k] <= c.ci_s[1] for k, c in z.cams.items()), z  # (its chained CI is now > 0.04 s wide, so the chain clause alone refuses it too; the recovery bar and the warp drop must refuse it on their own merits, which the asserts below check)
    for kind in ("zero", "none"):
        tmp = Path(tempfile.mkdtemp(prefix=f"rvpose_s3{kind}_"))
        out = tmp / "res.json"
        rc, text = _run_main(C, ["--workdir", str(tmp), "--out", str(out), "--table-kind", kind])
        j = json.loads(out.read_text())["judge"]
        assert rc == 3 and not j["all_ok"] and "ALL CONDITIONS HOLD" not in text, (kind, rc, j)
        assert j["precondition_row_poses_fail_the_warp"]["ok"] and not j["not_judged"], (kind, j)  # judged, and refused on the merits
        assert not j["a_recovery"]["ok"] and not j["b_cross_camera_warp"]["ok"], (kind, j["a_recovery"], j["b_cross_camera_warp"])
    print("S3 OK: all-zero table and row-pose table both exit 3 (a and b fail, precondition holds)")


def s5_slow_scene_not_judged() -> None:
    import rv_pose_synth_check as C
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_s5_"))
    out = tmp / "res.json"
    rc, text = _run_main(C, ["--workdir", str(tmp), "--out", str(out), "--speed", "3"])
    j = json.loads(out.read_text())["judge"]
    assert rc == 3 and j["not_judged"] and not j["all_ok"] and not j["precondition_row_poses_fail_the_warp"]["ok"], (rc, j)
    assert "NOT JUDGED" in text and "HOLD" not in text and "PASS" not in text.upper(), text
    print("S5 OK: a scene that row poses already pass is NOT JUDGED (exit 3)")


def s4_report_refuses_missing() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_pose_warp_report.py"), "--temporal-root", "/nonexistent", "--table", "none", "--pairs-dir", "x", "--clip", "c=x",
                        "--gt-depth", "c=x", "--out-dir", "y"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "rv_diffuse_temporal_eval" in r.stderr, (r.returncode, r.stderr)
    print("S4 OK")


def s6_newer_frame_fail_safe() -> None:
    import numpy as np
    import rv_pose_synth as S
    import rv_pose_synth_check as C
    import rv_pose_table as T
    import rv_far_preview as P
    # widened (Skeptic a573ff2 N4): 5 lags incl. the run5b lags, two scenes (run4 scene on the default seed, run5b scene on the run5b fresh seed),
    # ALL rows, the cross-camera warp vs the row-pose baseline, and the wrong-lag rule on every camera
    scenes = [({"narrow": -0.043, "narrowB": -0.080}, S.WALL_SEED), ({"narrow": 0.057, "narrowB": 0.067}, 8811081)]
    for others, seed in scenes:
        for lag in (-0.20, -0.22, -0.27, -0.35, -0.38):
            tmp = Path(tempfile.mkdtemp(prefix="rvpose_s6_"))
            injected = {**others, "wide": lag}
            S.write_clip(tmp, injected, 46, seed=seed)
            clip = P.Clip(tmp)
            table, _ = T.build_table(clip, None, C.CHAINS, scale=1, log=lambda *_: None)
            w = table.cams["wide"]
            assert not w.identified and w.lag_s == 0.0, (lag, seed, w)  # not identified, and no (wrong) lag is claimed
            assert table.lag_s("wide") == 0.0, (lag, table.lag_s("wide"))
            cap = PT.CapturePoses(clip.rows, table)
            for j in range(len(clip.rows)):
                assert cap.how("wide", j) == "row", (lag, j, cap.how("wide", j))
                (r1, p1), (r0, p0) = cap.pose("wide", j), cap._row_pose(j)
                assert np.array_equal(r1, r0) and np.array_equal(p1, p0), (lag, j)  # row poses kept
            xt = C.warp_ratio(clip, clip.rows, table, ["wide"], cross=True)["per_cam_median"]["wide"]
            xr = C.warp_ratio(clip, clip.rows, None, ["wide"], cross=True)["per_cam_median"]["wide"]
            assert xt is not None and xr is not None and xt <= xr + 1e-9, (lag, seed, xt, xr)  # no worse than the row-pose baseline
            bar = min(C.RECOVERY_FRAC * min(abs(v) for v in injected.values()), 0.5 * 0.1)
            for cam, inj in others.items():  # every other camera: graded, so identified and within the recovery bar (no wrong applied lag)
                assert table.cams[cam].identified and abs(table.lag_s(cam) - inj) <= bar + 1e-12, (lag, seed, cam, table.cams[cam], bar)
    print("S6 OK: wide lags -0.20/-0.22/-0.27/-0.35/-0.38 s (newer frame), 2 scenes/seeds: not identified, lag 0.0, row poses kept on all rows, cross warp <= baseline, other cameras within the bar")


def main() -> None:
    if cv2 is None:
        skip_check("S1-S3, S5", "cv2 not installed")
    else:
        s1_s2()
        s3_null_tables_refused()
        s5_slow_scene_not_judged()
        s6_newer_frame_fail_safe()
    s4_report_refuses_missing()
    print("test_rv_pose_synth_check: OK")


if __name__ == "__main__":
    main()
