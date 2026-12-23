#!/usr/bin/env python3
"""Pass/fail check for #365 (rv-pose-at-capture, Tracer): a synthetic clip with a KNOWN injected per-camera lag. Preregistered in
docs/rv_pose_at_capture_prereg.md section 7 (GVD ruling 8:53 AM CT, Dec 15, in /workspace/shared-cache/handoffs/rv_pose_at_capture_94e5004.md). Synthetic data only.

GVD ruling amendment (10:20 AM CT, Dec 15; prereg section 10). Speed 30 m/s, injected lags narrow -0.043, wide +0.350 (3.5 frame periods), narrowB -0.080 (chained via narrow); prereg 11.3.
  precondition: the uncorrected ROW-pose cross-camera warp ratio (camera -> main, same row) is > 0.50 for EVERY lagged camera, else NOT JUDGED (exit 3): a check that row poses already pass proves nothing
  (a) recovery: every injected camera is identified and |table lag - injected lag| <= min(0.25 x smallest nonzero injected lag, 0.5 x frame period) = 0.01075 s; the chained camera's combined CI is <= 0.04 s wide and contains its injected lag
  (b) for every lagged camera: cross-camera warp ratio with the table <= 0.50 AND a >= 30 % relative drop vs the row poses
  (c) identity on the zero-lag control: every identified lag |lag| <= 0.001 s and |ratio(table) - ratio(row poses)| <= 0.02 (same-camera and cross-camera)
  reported only: the same-camera warp ratio (a constant lag shifts both frames of a pair, so it cannot tell a right table from none).
Exit 0 iff the precondition, (a), (b), (c) all hold; 3 for NOT MET and for NOT JUDGED.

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

INJECTED = {"narrow": -0.043, "wide": 0.350, "narrowB": -0.080}  # prereg 11.3: 0.43 frame periods, 3.5 frame periods (older than the row pose), 0.8 (chained: narrowB <- narrow)
CHAINS = {"narrow": "main", "wide": "main", "narrowB": "narrow"}
RATIO_BAR, CTRL_LAG_BAR_S, CTRL_RATIO_BAR, MAX_CI_S = 0.50, 0.001, 0.02, PT.MAX_CI_WIDTH_S
RECOVERY_FRAC, MIN_DROP = 0.25, 0.30  # prereg 10.2 (GVD ruling amendment 10:20 AM CT): bar = min(0.25 x smallest nonzero |lag|, 0.5 x frame period); the table must cut the row-pose ratio by >= 30 %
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


def null_table(kind: str, injected: dict[str, float]) -> PT.PoseCorrection:
    """Tables that do nothing, to prove the check refuses them: 'zero' = every camera 'identified' at lag 0.0 with a CI that covers its injected lag (the strongest cheat: it also
    satisfies the chained-CI clause of (a), so only the recovery bar and the warp drop can refuse it); 'none' = the empty table (row poses)."""
    if kind == "zero":
        return PT.PoseCorrection({c: PT.CamLag(0.0, (min(0.0, v) - 0.0005, max(0.0, v) + 0.0005), 45, True, "all-zero table (probe)") for c, v in injected.items()})
    return PT.PoseCorrection({})


def measure(clip_dir: Path, injected: dict[str, float], *, log=lambda *_: None, table_kind: str = "built", boot_seed: int = PT.BOOT_SEED) -> dict:
    """Build the table from the clip on disk (or use a null table, table_kind zero|none) and measure recovery + warp ratios (table poses and row poses)."""
    clip = P.Clip(Path(clip_dir))
    if table_kind == "built":
        table, _ = T.build_table(clip, None, CHAINS, scale=1, log=log, boot_seed=boot_seed)
    else:
        table = null_table(table_kind, injected)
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
    """The preregistered conditions of prereg 10.2 from the two measurements. Missing / unidentified / absent numbers are failures, never skips.
    A failed precondition makes the whole check NOT JUDGED (all_ok False, exit 3)."""
    inj = {c: r["injected_s"] for c, r in lagged["recovery"].items()}
    nz = [abs(v) for v in inj.values() if v != 0.0]
    fp = lagged["frame_period_s"]
    bar = min(RECOVERY_FRAC * min(nz), 0.5 * fp) if nz else 0.0  # |est - true| <= min(0.25 x smallest nonzero lag, 0.5 x frame period)
    xr, xt = lagged["cross_row"]["per_cam_median"], lagged["cross_table"]["per_cam_median"]
    pre_detail = {c: {"row_pose_ratio": xr.get(c), "ok": bool(xr.get(c) is not None and xr[c] > RATIO_BAR)} for c in inj}
    pre_ok = bool(inj) and all(d["ok"] for d in pre_detail.values())
    a_detail, a_ok = {}, True
    for cam, r in lagged["recovery"].items():
        err = None if r["table_lag_s"] is None else abs(r["table_lag_s"] - r["injected_s"])
        ok = bool(r["identified"] and err is not None and err <= bar)
        if CHAINS.get(cam, "main") != "main":  # chained camera: the combined CI is absolute-bar checked and must contain the truth
            ci = r["ci_s"]
            ok = ok and ci is not None and (ci[1] - ci[0]) <= MAX_CI_S + 1e-9 and ci[0] <= r["injected_s"] <= ci[1]
        a_detail[cam] = {"abs_err_s": err, "ok": ok}
        a_ok &= ok
    b_detail, b_ok = {}, True
    for cam in inj:
        t, r = xt.get(cam), xr.get(cam)
        drop = None if (t is None or r is None or r <= 0) else (r - t) / r
        ok = bool(t is not None and drop is not None and t <= RATIO_BAR and drop >= MIN_DROP)
        b_detail[cam] = {"ratio_table": t, "ratio_row_poses": r, "relative_drop": drop, "ok": ok}
        b_ok &= ok
    cx = [control["cross_table"]["median_ratio"], control["cross_row"]["median_ratio"]]
    sc = [control["warp_table"]["median_ratio"], control["warp_row"]["median_ratio"]]
    c_ok = all(x is not None for x in cx + sc)
    c_detail = {"max_abs_ctrl_lag_s": 0.0, "ratio_table_minus_row": None, "cross_ratio_table_minus_row": None}
    if c_ok:
        lags = [abs(r["table_lag_s"]) for r in control["recovery"].values() if r["identified"] and r["table_lag_s"] is not None]
        c_detail["max_abs_ctrl_lag_s"] = max(lags, default=0.0)
        c_detail["ratio_table_minus_row"] = sc[0] - sc[1]
        c_detail["cross_ratio_table_minus_row"] = cx[0] - cx[1]
        c_ok = (c_detail["max_abs_ctrl_lag_s"] <= CTRL_LAG_BAR_S and abs(c_detail["ratio_table_minus_row"]) <= CTRL_RATIO_BAR
                and abs(c_detail["cross_ratio_table_minus_row"]) <= CTRL_RATIO_BAR)
    return {"precondition_row_poses_fail_the_warp": {"ok": pre_ok, "per_cam": pre_detail}, "recovery_bar_s": bar,
            "a_recovery": {"ok": bool(a_ok), "per_cam": a_detail}, "b_cross_camera_warp": {"ok": bool(b_ok), "per_cam": b_detail},
            "c_control_identity": {"ok": bool(c_ok), **c_detail},
            "same_camera_warp_REPORT_ONLY": {"ratio_table": lagged["warp_table"]["median_ratio"], "ratio_row_poses": lagged["warp_row"]["median_ratio"]},
            "not_judged": not pre_ok, "all_ok": bool(pre_ok and a_ok and b_ok and c_ok)}


def run(workdir: Path, n_rows: int = 46, log=print, table_kind: str = "built", speed: float = S.SPEED_MPS, injected: dict[str, float] | None = None,
        seed: int = S.WALL_SEED, boot_seed: int = PT.BOOT_SEED) -> dict:
    workdir = Path(workdir)
    injected = dict(INJECTED if injected is None else injected)
    S.write_clip(workdir / "lagged", injected, n_rows, seed=seed, speed=speed)
    S.write_clip(workdir / "control", {}, n_rows, seed=seed, speed=speed)
    lagged = measure(workdir / "lagged", injected, log=log, table_kind=table_kind, boot_seed=boot_seed)
    control = measure(workdir / "control", {c: 0.0 for c in injected}, log=log, table_kind=table_kind, boot_seed=boot_seed)
    return {"injected": injected, "speed_mps": speed, "seed": seed, "boot_seed": boot_seed, "lagged": lagged, "control": control, "judge": judge(lagged, control)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-rows", type=int, default=46)
    ap.add_argument("--speed", type=float, default=S.SPEED_MPS, help="ego speed m/s (preregistered 30; a slower scene must come out NOT JUDGED)")
    ap.add_argument("--table-kind", choices=("built", "zero", "none"), default="built", help="zero / none = a do-nothing table the check must refuse (exit 3)")
    ap.add_argument("--seed", type=int, default=S.WALL_SEED, help="clip seed (prereg 12.2: a non-default seed also shifts the texture phases)")
    ap.add_argument("--boot-seed", type=int, default=PT.BOOT_SEED, help="block-bootstrap CI seed")
    ap.add_argument("--lags", default=None, help="injected lags, e.g. narrow=0.057,wide=0.325,narrowB=0.067 (default: the prereg 11.3 set)")
    a = ap.parse_args(argv)
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="rvpose_synth_"))
    inj = None if a.lags is None else {k: float(v) for k, v in (x.split("=") for x in a.lags.split(","))}
    res = run(work, a.n_rows, table_kind=a.table_kind, speed=a.speed, injected=inj, seed=a.seed, boot_seed=a.boot_seed)
    j = res["judge"]
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    pre = j["precondition_row_poses_fail_the_warp"]
    for cam, r in res["lagged"]["recovery"].items():
        print(f"recovery {cam}: injected {r['injected_s']:+.4f} table {r['table_lag_s']} ci {r['ci_s']} identified={r['identified']} err {j['a_recovery']['per_cam'][cam]['abs_err_s']} (bar {j['recovery_bar_s']})")
    for cam, d in j["b_cross_camera_warp"]["per_cam"].items():
        print(f"cross-camera warp {cam}: row poses {d['ratio_row_poses']}  table {d['ratio_table']}  relative drop {d['relative_drop']}  precondition(row > {RATIO_BAR}) {pre['per_cam'][cam]['ok']}")
    sc = j["same_camera_warp_REPORT_ONLY"]
    print(f"same-camera warp (report only, cannot discriminate a constant lag): table {sc['ratio_table']}  row poses {sc['ratio_row_poses']}")
    print(f"control: max |lag| {j['c_control_identity']['max_abs_ctrl_lag_s']}  ratio(table)-ratio(row) same-cam {j['c_control_identity']['ratio_table_minus_row']} cross-cam {j['c_control_identity']['cross_ratio_table_minus_row']}")
    print(f"precondition ok={pre['ok']}  (a) recovery ok={j['a_recovery']['ok']}  (b) cross-camera warp ok={j['b_cross_camera_warp']['ok']}  (c) control ok={j['c_control_identity']['ok']}")
    if j["not_judged"]:
        print("SYNTH CHECK: NOT JUDGED (exit 3): the uncorrected row poses do not fail the warp for every lagged camera, so the check cannot tell a table from none")
    else:
        print("SYNTH CHECK: ALL CONDITIONS HOLD" if j["all_ok"] else "SYNTH CHECK: NOT MET (exit 3)")
    return 0 if j["all_ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
