#!/usr/bin/env python3
"""Offline checks for the #365 pass/fail check on a synthetic clip with known injected lags (scripts/rv_pose_synth_check.py; prereg sections 7-8; GVD ruling 8:53 AM CT Dec 15).

S1 the runner exits 0 on the real table: (a) every injected lag recovered within 1 frame period (and the chained camera's combined CI <= 0.04 s containing the truth),
   (b) same-camera warp ratio <= 0.50, (c) the zero-lag control is the identity, (d) post-hoc cross-camera warp ratio <= 0.50.
S2 each condition is falsifiable: no table, a table with a wrong lag, a too-wide chained CI, and a lag on the control each make the verdict fail (and the runner would exit 3).
S3 the table changes the warp where a lag is applied: the cross-camera ratio with the row poses is at least 5x the one with the table (the same-camera ratio cannot show it: a constant lag shifts both frames of a pair; reported).
S4 the clip015 report script refuses missing inputs with exit 2 (it needs gvd/rv-diff-temporal's checkout; it is report-only).
"""
from __future__ import annotations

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


def s1_to_s3() -> None:
    import rv_far_preview as P
    import rv_pose_synth_check as C
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_s1_"))
    out = tmp / "res.json"
    rc = C.main(["--workdir", str(tmp), "--out", str(out)])
    res = json.loads(out.read_text())
    j = res["judge"]
    assert rc == 0 and j["all_ok"], j
    assert j["a_recovery"]["ok"] and j["b_warp_le_0.50"]["ok"] and j["c_control_identity"]["ok"] and j["d_cross_camera_warp_le_0.50_POST_HOC"]["ok"], j
    assert set(res["injected"]) == {"narrow", "wide", "narrowB"} and all(r["identified"] for r in res["lagged"]["recovery"].values())
    # S2: falsifiable
    clip = P.Clip(tmp / "lagged")
    ctrl = P.Clip(tmp / "control")
    inj = res["injected"]
    zero = C.evaluate(clip, PT.PoseCorrection({}), inj)
    jz = C.judge(zero, res["control"])
    assert not jz["a_recovery"]["ok"] and not jz["all_ok"], jz  # no table: nothing identified
    assert jz["b_warp_le_0.50"]["ratio_table"] == jz["b_warp_le_0.50"]["ratio_row_poses"] and jz["d_cross_camera_warp_le_0.50_POST_HOC"]["ratio_table"] == jz["d_cross_camera_warp_le_0.50_POST_HOC"]["ratio_row_poses"], jz  # no table = row poses
    wrong = PT.PoseCorrection({k: PT.CamLag(v + 0.15, (v + 0.14, v + 0.16), 45, True, "wrong") for k, v in inj.items()})
    jw = C.judge(C.evaluate(clip, wrong, inj), res["control"])
    assert not jw["a_recovery"]["ok"] and not jw["all_ok"], jw  # 0.15 s off > 1 frame period
    one = {k: PT.CamLag(v, (v - 0.001, v + 0.001), 45, True, "ok") for k, v in inj.items()}
    one["narrow"] = PT.CamLag(inj["narrow"] + 0.15, (inj["narrow"] + 0.149, inj["narrow"] + 0.151), 45, True, "narrow 0.15 s off")  # a non-chained camera alone is off by > 1 frame period
    j1 = C.judge(C.evaluate(clip, PT.PoseCorrection(one), inj), res["control"])
    assert not j1["a_recovery"]["ok"] and not j1["a_recovery"]["per_cam"]["narrow"]["ok"] and j1["a_recovery"]["per_cam"]["wide"]["ok"], j1
    tab = {k: PT.CamLag(v, (v - 0.001, v + 0.001), 45, True, "ok") for k, v in inj.items()}
    tab["narrowB"] = PT.CamLag(inj["narrowB"], (inj["narrowB"] - 0.03, inj["narrowB"] + 0.03), 45, True, "wide chain")  # 0.06 s wide
    jc = C.judge(C.evaluate(clip, PT.PoseCorrection(tab), inj), res["control"])
    assert not jc["a_recovery"]["ok"] and not jc["all_ok"], jc
    bad_ctrl = PT.PoseCorrection({k: PT.CamLag(0.02, (0.019, 0.021), 45, True, "lag on a zero clip") for k in inj})
    jb = C.judge(res["lagged"], C.evaluate(ctrl, bad_ctrl, {k: 0.0 for k in inj}))
    assert not jb["c_control_identity"]["ok"] and not jb["all_ok"], jb
    import copy
    hi = copy.deepcopy(res["lagged"])
    hi["warp_table"]["median_ratio"] = 0.6  # ratio above the 0.50 bar
    assert not C.judge(hi, res["control"])["b_warp_le_0.50"]["ok"]
    hi = copy.deepcopy(res["lagged"])
    hi["cross_table"]["median_ratio"] = 0.6
    assert not C.judge(hi, res["control"])["d_cross_camera_warp_le_0.50_POST_HOC"]["ok"]
    for key in ("warp_table", "cross_table"):  # a control whose ratio moves by > 0.02 when the table is applied
        cc = copy.deepcopy(res["control"])
        cc[key]["median_ratio"] = cc[key.replace("table", "row")]["median_ratio"] + 0.05
        assert not C.judge(res["lagged"], cc)["c_control_identity"]["ok"], key
    miss = copy.deepcopy(res["lagged"])
    miss["recovery"]["wide"].update(table_lag_s=None, identified=False)  # a camera that is absent / unidentified is a failure, never a skip
    assert not C.judge(miss, res["control"])["a_recovery"]["ok"]
    lb = copy.deepcopy(res["control"])
    lb["recovery"]["narrow"].update(table_lag_s=0.005, identified=True)  # an identified 5 ms lag on a zero-lag clip (ratios unchanged) breaks the 1 ms identity bar
    assert not C.judge(res["lagged"], lb)["c_control_identity"]["ok"]
    un = copy.deepcopy(res["lagged"])
    un["recovery"]["wide"]["identified"] = False  # a lag that happens to be right but was not identified is not a recovery
    assert not C.judge(un, res["control"])["a_recovery"]["ok"]
    ci = copy.deepcopy(res["lagged"])
    ci["recovery"]["narrowB"]["ci_s"] = [0.05, 0.06]  # the chained camera's CI no longer contains the injected lag
    assert not C.judge(ci, res["control"])["a_recovery"]["ok"]
    # S3: the table moves the warp where a lag is applied
    d = j["d_cross_camera_warp_le_0.50_POST_HOC"]
    assert d["ratio_row_poses"] >= 5 * d["ratio_table"], d
    print(f"S1-S3 OK: same-camera ratio table {j['b_warp_le_0.50']['ratio_table']:.4f} row {j['b_warp_le_0.50']['ratio_row_poses']:.4f} (discriminating={j['same_camera_warp_discriminating']}); "
          f"cross-camera ratio table {d['ratio_table']:.4f} row {d['ratio_row_poses']:.4f}")


def s4_report_refuses_missing() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_pose_warp_report.py"), "--temporal-root", "/nonexistent", "--table", "none", "--pairs-dir", "x", "--clip", "c=x",
                        "--gt-depth", "c=x", "--out-dir", "y"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "rv_diffuse_temporal_eval" in r.stderr, (r.returncode, r.stderr)
    print("S4 OK")


def main() -> None:
    if cv2 is None:
        skip_check("S1-S3", "cv2 not installed")
    else:
        s1_to_s3()
    s4_report_refuses_missing()
    print("test_rv_pose_synth_check: OK")


if __name__ == "__main__":
    main()
