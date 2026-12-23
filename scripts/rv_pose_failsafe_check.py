#!/usr/bin/env python3
"""run5b (prereg 13; GVD AC amendment 11:08 AM CT, Dec 15): newer-frame fail-safe on lags in [-0.4, -0.2] s. Synthetic data only.
Bar per case, for the wide camera: (1) table says identified=false and lag 0.0; (2) every row: CapturePoses.how == "row" and pose bit-equal to the row pose;
(3) cross-camera warp (wide -> main) with the table <= row-pose baseline (+1e-9); (4) no row uses a table lag; (5) every camera: a graded camera (injected > -0.2 s) is identified and within the recovery bar, a camera injected <= -0.2 s applies no lag, no applied lag is wrong on any camera. Exit 0 iff all hold for all cases, else 3.
  python scripts/rv_pose_failsafe_check.py [--workdir DIR] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import rv_far_preview as P  # noqa: E402
import rv_pose_synth as S  # noqa: E402
import rv_pose_synth_check as C  # noqa: E402
import rv_pose_table as T  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

CASES = {"A": -0.380, "B": -0.270, "C": -0.220}  # prereg 13.1
SEED, BOOT_SEED = 8811081, 8811082  # prereg 13.2
OTHERS = {"narrow": 0.057, "narrowB": 0.067}
FRAME_PERIOD_S = 0.1
FAILSAFE_LAG_S = -0.2  # injected lag <= -0.2 s: ungraded known limit, must fall back to row poses (GVD 11:08)
GRADED_TRAVEL_M = PT.GRADED_NEWER_TRAVEL_M  # prereg 14.1 (GVD 2:05 PM ruling on N1): a newer lag is graded only while |lag| x speed <= 2.0 m


def failsafe(inj: float, speed: float) -> bool:
    """True iff an injected lag is ungraded: <= -0.2 s (11:08), or newer by more than GRADED_TRAVEL_M of ego travel (prereg 14.1)."""
    return inj <= FAILSAFE_LAG_S or (inj < 0.0 and abs(inj) * speed > GRADED_TRAVEL_M + 1e-9)


def judge_case(clip_dir: Path, lag: float, log=print, speed: float = S.SPEED_MPS) -> dict:
    clip = P.Clip(Path(clip_dir))
    table, _ = T.build_table(clip, None, C.CHAINS, scale=1, log=log, boot_seed=BOOT_SEED)
    w = table.cams["wide"]
    cap = PT.CapturePoses(clip.rows, table)
    hows = [cap.how("wide", j) for j in range(len(clip.rows))]
    equal = []
    for j in range(len(clip.rows)):
        (r1, p1), (r0, p0) = cap.pose("wide", j), cap._row_pose(j)
        equal.append(bool(np.array_equal(r1, r0) and np.array_equal(p1, p0)))
    xt = C.warp_ratio(clip, clip.rows, table, ["wide"], cross=True)["per_cam_median"]["wide"]
    xr = C.warp_ratio(clip, clip.rows, None, ["wide"], cross=True)["per_cam_median"]["wide"]
    c1 = (not w.identified) and w.lag_s == 0.0
    c2 = all(h == "row" for h in hows) and all(equal)
    c3 = xt is not None and xr is not None and xt <= xr + 1e-9
    c4 = ("table" not in hows) and table.lag_s("wide") == 0.0
    # N3 (Skeptic a573ff2): the wrong-lag rule covers EVERY camera. Graded cameras (injected lag > -0.2 s) must be identified and within the recovery bar
    # min(0.25 x smallest nonzero injected |lag| of the case, 0.5 x frame period); a camera injected <= -0.2 s must not apply any lag; an applied lag that is wrong is a FAIL on any camera.
    injected = {**OTHERS, "wide": lag}
    nz = [abs(v) for v in injected.values() if v != 0.0]
    bar = min(C.RECOVERY_FRAC * min(nz), 0.5 * FRAME_PERIOD_S)
    per_cam, c5 = {}, True
    for cam in sorted(set(injected) | (set(table.cams) - {"main"})):
        inj = injected.get(cam, 0.0)
        cl = table.cams.get(cam)
        applied = table.lag_s(cam)
        rows_how = [cap.how(cam, j) for j in range(len(clip.rows))]
        if failsafe(inj, speed) or inj == 0.0:
            ok = applied == 0.0 and "table" not in rows_how and (cl is None or not cl.identified or cl.lag_s == 0.0)
            why = "fail-safe: no lag may be applied" + ("" if inj == 0.0 else f" (injected {inj:+.3f} s: <= -0.2 s or {abs(inj) * speed:.1f} m of travel > {GRADED_TRAVEL_M} m)")
        else:
            ok = cl is not None and cl.identified and abs(applied - inj) <= bar + 1e-12
            why = "graded: identified and |applied - injected| <= bar"
        per_cam[cam] = {"injected_s": inj, "applied_s": applied, "identified": None if cl is None else cl.identified, "rule": why, "ok": bool(ok)}
        c5 &= bool(ok)
    return {"injected_wide_s": lag, "table_wide": {"identified": w.identified, "lag_s": w.lag_s, "ci_s": w.ci_s, "reason": w.reason},
            "how_counts": {h: hows.count(h) for h in sorted(set(hows))}, "rows_pose_equal_row_pose": sum(equal), "n_rows": len(hows),
            "cross_warp_table": xt, "cross_warp_row_poses": xr,
            "c1_failsafe_flag": bool(c1), "c2_row_poses_kept": bool(c2), "c3_warp_not_worse": bool(c3), "c4_no_wrong_applied_lag": bool(c4),
            "others_REPORT_ONLY": {c: {"identified": table.cams[c].identified, "lag_s": table.cams[c].lag_s} for c in OTHERS},
            "recovery_bar_s": bar, "c5_every_camera_no_wrong_applied_lag": bool(c5), "per_cam_wrong_lag_rule": per_cam,
            "ok": bool(c1 and c2 and c3 and c4 and c5)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="rvpose_failsafe_"))
    res = {"seed": SEED, "boot_seed": BOOT_SEED, "cases": {}}
    for name, lag in CASES.items():
        d = work / f"case{name}"
        S.write_clip(d, {**OTHERS, "wide": lag}, 46, seed=SEED)
        res["cases"][name] = judge_case(d, lag)
        r = res["cases"][name]
        print(f"case {name}: wide injected {lag:+.3f} -> table identified={r['table_wide']['identified']} lag {r['table_wide']['lag_s']} ci {r['table_wide']['ci_s']} ({r['table_wide']['reason']}); "
              f"how {r['how_counts']}; pose==row pose {r['rows_pose_equal_row_pose']}/{r['n_rows']}; cross warp table {r['cross_warp_table']} row poses {r['cross_warp_row_poses']}; "
              f"c1 {r['c1_failsafe_flag']} c2 {r['c2_row_poses_kept']} c3 {r['c3_warp_not_worse']} c4 {r['c4_no_wrong_applied_lag']}; others (report) {r['others_REPORT_ONLY']}")
    ok = all(r["ok"] for r in res["cases"].values())
    res["all_ok"] = ok
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for name, r in res["cases"].items():
        print(f"case {name}: every-camera wrong-lag rule ok={r['c5_every_camera_no_wrong_applied_lag']} (bar {r['recovery_bar_s']}): " + "; ".join(f"{c} inj {d['injected_s']:+.3f} applied {d['applied_s']:+.4f} ok {d['ok']}" for c, d in r["per_cam_wrong_lag_rule"].items()))
    print("RUN5B: ALL CONDITIONS HOLD" if ok else "RUN5B: NOT MET (exit 3)")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
