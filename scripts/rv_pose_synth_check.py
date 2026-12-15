#!/usr/bin/env python3
"""Pass/fail check for #365 (rv-pose-at-capture, Tracer): a synthetic clip with a KNOWN injected per-camera lag. Preregistered in
docs/rv_pose_at_capture_prereg.md section 7 (GVD ruling 8:53 AM CT, Dec 15, in /workspace/shared-cache/handoffs/rv_pose_at_capture_94e5004.md). Synthetic data only.

  (a) recovery: every injected camera is identified and |table lag - injected lag| <= 1 frame period; the chained camera's combined CI is <= 0.04 s wide and contains its injected lag
  (b) warp: median warped/unwarped residual ratio with the table's poses <= 0.50
  (c) identity on the zero-lag control: every identified lag |lag| <= 0.001 s and |ratio(table) - ratio(row poses)| <= 0.02 (same-camera and cross-camera)
  (d) POST-HOC (prereg section 8): cross-camera warp (camera -> main, same row) ratio with the table <= 0.50
  also printed, not a bar: the ratio with the ROW poses on the lagged clip (NON_DISCRIMINATING if that is already <= 0.50).
Exit 0 iff (a), (b), (c) and the post-hoc (d) hold, else 3.

  python scripts/rv_pose_synth_check.py [--workdir DIR] [--out result.json] [--n-rows 46]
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
import rv_pose_table as T  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

INJECTED = {"narrow": 0.043, "wide": -0.031, "narrowB": 0.030}  # prereg 7.2 (narrowB is chained: narrowB <- narrow)
CHAINS = {"narrow": "main", "wide": "main", "narrowB": "narrow"}
RATIO_BAR, CTRL_LAG_BAR_S, CTRL_RATIO_BAR, MAX_CI_S = 0.50, 0.001, 0.02, PT.MAX_CI_WIDTH_S
PAIR_STEP, PAIR_FIRST, PAIR_LAST_FROM_END, PAIR_GAP = 3, 3, 6, 2  # prereg 7.4: j = 3, 6, ... <= n_rows - 6, source row j + 2


def _trim_mean(d: np.ndarray, trim: float = 0.25) -> float:
    d = np.sort(d)
    return float(d[: max(1, int(round(len(d) * (1.0 - trim))))].mean())


def pair_residuals(clip: P.Clip, cap: PT.CapturePoses, cam: str, j: int, gap: int = PAIR_GAP, *, tgt_cam: str | None = None) -> tuple[float, float] | None:
    """(warped, unwarped) residual of source row j+gap (camera cam) warped into the view of target row j (camera tgt_cam, default cam: same-camera pair, prereg 7.4;
    tgt_cam="main" with gap 0 is the cross-camera pair of prereg section 8), with the poses of cap. Same pixels for both."""
    tc = tgt_cam or cam
    a, b = T.load_view(clip, None, tc, j, 1), T.load_view(clip, None, cam, j + gap, 1)
    if a is None or b is None:
        return None
    (ia, da, ka), (ib, db, kb) = a, b

    def c2w(row: int, cid: str) -> np.ndarray:
        c = clip.cams[cid]
        rot, pos = cap.pose(cid, row)
        return PT.cam_to_world(rot, pos, clip.ref, cam_pos_o=c["pos_m"], cam_dir_o=c["direction"], cam_up_o=c["up"])

    h, w = da.shape
    ok = np.isfinite(da) & (da >= 0.5) & (da <= 80.0)
    ys, xs = np.mgrid[0:h, 0:w]
    z = np.where(ok, da, 1.0)
    pc = np.stack([(xs + 0.5 - ka[2]) / ka[0] * z, (ys + 0.5 - ka[3]) / ka[1] * z, z], -1)[ok]
    ca = c2w(j, tc)
    pw = pc @ ca[:3, :3].T + ca[:3, 3]
    inv = np.linalg.inv(c2w(j + gap, cam))
    pb = pw @ inv[:3, :3].T + inv[:3, 3]
    fr = pb[:, 2] > 0.3
    zs = np.where(fr, pb[:, 2], 1.0)
    u, v = kb[0] * pb[:, 0] / zs + kb[2] - 0.5, kb[1] * pb[:, 1] / zs + kb[3] - 0.5
    ins = fr & (u >= 0) & (u <= w - 1.001) & (v >= 0) & (v <= h - 1.001)
    if ins.sum() < 200:
        return None
    u, v = u[ins], v[ins]
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx_, fy_ = (u - x0)[:, None], (v - y0)[:, None]
    smp = (ib[y0, x0] * (1 - fx_) + ib[y0, x0 + 1] * fx_) * (1 - fy_) + (ib[y0 + 1, x0] * (1 - fx_) + ib[y0 + 1, x0 + 1] * fx_) * fy_
    tgt = ia[ok][ins]
    same = ib[ok][ins]  # no warp: the source sampled at the target's own pixel position
    return _trim_mean(np.abs(smp - tgt).mean(-1)), _trim_mean(np.abs(same - tgt).mean(-1))


def warp_ratio(clip: P.Clip, rows: list[dict], table: PT.PoseCorrection | None, cams, *, cross: bool = False) -> dict:
    """cross=False: same-camera pairs (row j+2 -> row j), prereg 7.2 (b). cross=True: camera -> main at the same row, prereg section 8 (d)."""
    cap = PT.CapturePoses(rows, table)
    n = len(rows)
    per = {}
    for cam in cams:
        rs = []
        for j in range(PAIR_FIRST, n - PAIR_LAST_FROM_END + 1, PAIR_STEP):
            pr = pair_residuals(clip, cap, cam, j, 0, tgt_cam="main") if cross else pair_residuals(clip, cap, cam, j)
            if pr is not None and pr[1] > 0:
                rs.append(pr[0] / pr[1])
        per[cam] = rs
    allr = [x for v in per.values() for x in v]
    return {"median_ratio": float(np.median(allr)) if allr else None, "n_pairs": len(allr), "per_cam_median": {c: (float(np.median(v)) if v else None) for c, v in per.items()}}


def measure(clip_dir: Path, injected: dict[str, float], *, log=lambda *_: None) -> dict:
    """Build the table from the clip on disk and measure recovery + warp ratios (table poses and row poses)."""
    clip = P.Clip(Path(clip_dir))
    table, _ = T.build_table(clip, None, CHAINS, scale=1, log=log)
    return evaluate(clip, table, injected)


def evaluate(clip: P.Clip, table: PT.PoseCorrection, injected: dict[str, float]) -> dict:
    rows = clip.rows
    st = [r["ego"]["sim_t"] for r in rows]
    cams = list(injected)
    rec = {}
    for cam in cams:
        c = table.cams.get(cam)
        rec[cam] = {"injected_s": injected[cam], "table_lag_s": None if c is None else c.lag_s, "identified": bool(c and c.identified), "ci_s": None if c is None or c.ci_s is None else list(c.ci_s),
                    "n": 0 if c is None else c.n, "reason": "missing" if c is None else c.reason}
    return {"frame_period_s": float(np.median(np.diff(st))), "recovery": rec, "warp_table": warp_ratio(clip, rows, table, cams), "warp_row": warp_ratio(clip, rows, None, cams),
            "cross_table": warp_ratio(clip, rows, table, cams, cross=True), "cross_row": warp_ratio(clip, rows, None, cams, cross=True)}


def judge(lagged: dict, control: dict) -> dict:
    """The three preregistered conditions from the two measurements. Missing / unidentified / absent numbers are failures, never skips."""
    fp = lagged["frame_period_s"]
    a_detail, a_ok = {}, True
    for cam, r in lagged["recovery"].items():
        err = None if r["table_lag_s"] is None else abs(r["table_lag_s"] - r["injected_s"])
        ok = bool(r["identified"] and err is not None and err <= fp)
        if CHAINS.get(cam, "main") != "main":  # chained camera: the combined CI is absolute-bar checked and must contain the truth
            ci = r["ci_s"]
            ok = ok and ci is not None and (ci[1] - ci[0]) <= MAX_CI_S + 1e-9 and ci[0] <= r["injected_s"] <= ci[1]
        a_detail[cam] = {"abs_err_s": err, "ok": ok}
        a_ok &= ok
    wt = lagged["warp_table"]["median_ratio"]
    b_ok = wt is not None and wt <= RATIO_BAR
    c_ok = control["warp_table"]["median_ratio"] is not None and control["warp_row"]["median_ratio"] is not None
    c_detail = {"max_abs_ctrl_lag_s": 0.0, "ratio_table_minus_row": None, "cross_ratio_table_minus_row": None}
    cx = [control["cross_table"]["median_ratio"], control["cross_row"]["median_ratio"], lagged["cross_table"]["median_ratio"]]
    c_ok = c_ok and all(x is not None for x in cx)
    d_ok = cx[2] is not None and cx[2] <= RATIO_BAR
    if c_ok:
        lags = [abs(r["table_lag_s"]) for r in control["recovery"].values() if r["identified"] and r["table_lag_s"] is not None]
        c_detail["max_abs_ctrl_lag_s"] = max(lags, default=0.0)
        c_detail["ratio_table_minus_row"] = control["warp_table"]["median_ratio"] - control["warp_row"]["median_ratio"]
        c_detail["cross_ratio_table_minus_row"] = cx[0] - cx[1]
        c_ok = (c_detail["max_abs_ctrl_lag_s"] <= CTRL_LAG_BAR_S and abs(c_detail["ratio_table_minus_row"]) <= CTRL_RATIO_BAR
                and abs(c_detail["cross_ratio_table_minus_row"]) <= CTRL_RATIO_BAR)
    wr = lagged["warp_row"]["median_ratio"]
    return {"a_recovery": {"ok": bool(a_ok), "per_cam": a_detail}, "b_warp_le_0.50": {"ok": bool(b_ok), "ratio_table": wt, "ratio_row_poses": wr},
            "c_control_identity": {"ok": bool(c_ok), **c_detail},
            "d_cross_camera_warp_le_0.50_POST_HOC": {"ok": bool(d_ok), "ratio_table": cx[2], "ratio_row_poses": lagged["cross_row"]["median_ratio"]},
            "same_camera_warp_discriminating": bool(wr is not None and wr > RATIO_BAR),
            "cross_camera_warp_discriminating": bool(lagged["cross_row"]["median_ratio"] is not None and lagged["cross_row"]["median_ratio"] > RATIO_BAR),
            "all_ok": bool(a_ok and b_ok and c_ok and d_ok)}


def run(workdir: Path, n_rows: int = 46, log=print) -> dict:
    workdir = Path(workdir)
    S.write_clip(workdir / "lagged", INJECTED, n_rows)
    S.write_clip(workdir / "control", {}, n_rows)
    lagged = measure(workdir / "lagged", INJECTED, log=log)
    control = measure(workdir / "control", {c: 0.0 for c in INJECTED}, log=log)
    return {"injected": INJECTED, "lagged": lagged, "control": control, "judge": judge(lagged, control)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-rows", type=int, default=46)
    a = ap.parse_args(argv)
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="rvpose_synth_"))
    res = run(work, a.n_rows)
    j = res["judge"]
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for cam, r in res["lagged"]["recovery"].items():
        print(f"recovery {cam}: injected {r['injected_s']:+.4f} table {r['table_lag_s']} ci {r['ci_s']} identified={r['identified']} err {j['a_recovery']['per_cam'][cam]['abs_err_s']}")
    print(f"warp ratio lagged clip: table poses {j['b_warp_le_0.50']['ratio_table']}  row poses {j['b_warp_le_0.50']['ratio_row_poses']}  (bar <= {RATIO_BAR})")
    d = j["d_cross_camera_warp_le_0.50_POST_HOC"]
    print(f"cross-camera warp ratio (camera -> main, post-hoc): table poses {d['ratio_table']}  row poses {d['ratio_row_poses']}  (bar <= {RATIO_BAR})")
    print(f"control: max |lag| {j['c_control_identity']['max_abs_ctrl_lag_s']}  ratio(table)-ratio(row) same-cam {j['c_control_identity']['ratio_table_minus_row']} cross-cam {j['c_control_identity']['cross_ratio_table_minus_row']}")
    print(f"(a) recovery ok={j['a_recovery']['ok']}  (b) same-camera warp ok={j['b_warp_le_0.50']['ok']} discriminating={j['same_camera_warp_discriminating']}  "
          f"(c) control ok={j['c_control_identity']['ok']}  (d) cross-camera warp ok={d['ok']} discriminating={j['cross_camera_warp_discriminating']}")
    print("SYNTH CHECK: (a) (b) (c) and post-hoc (d) ALL HOLD" if j["all_ok"] else "SYNTH CHECK: NOT MET (exit 3)")
    return 0 if j["all_ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
