#!/usr/bin/env python3
"""Offline checks for pose-at-capture (python/viz/rv_pose_time.py, scripts/rv_pose_table.py, rv_far_preview --pose-table). Synthetic data only.

T0 cam_to_world agrees with an independently built camera frame; ego_rot / PoseTrack agree with scripts/rv_far_preview.
T1 a known per-camera lag is recovered within 1 ms (analytic textured ground plane, per-frame fit, median), for two different lags.
T2 lag 0 is the identity: the pose is the recorded row pose, bit for bit (no table, zero table, unidentified table).
T3 lags are applied per camera, not globally; an unidentified camera's lag is ignored.
T4 loader: no table = unchanged cam_pose; with a table only the lagged camera moves (and by exactly lag * speed).
T5 SLERP / lerp are exact on a constant-rate track; a pose is never extrapolated.
T6 clocks: the pose clock is sim_t (wall jitter is not); no sim_t -> refuse (no silent wall-clock fallback).
T7 stamped rows: the lag is the difference of two stamps in one clock; a stamp beats a table.
T8 a constant lag is invisible to a same-camera pair (why the table is fitted across cameras).
T9 estimator guards: flat / edge-minimum curves are not fitted, n < 30 or a wide CI is not identified, bootstrap is deterministic, table JSON round-trips and refuses bad files.
T10 the table builder CLI recovers a known lag from a synthetic clip on disk and marks the unrelated camera n/a.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_pose_time as PT  # noqa: E402

try:
    import cv2  # noqa: E402
except Exception:  # pragma: no cover
    cv2 = None

CS = PT.CS
REF = np.array([0.0, 0.4, 0.3])
W, H, FOV = 96, 72, 60.0
FX = (W / 2) / math.tan(math.radians(FOV / 2))
K = (FX, FX, W / 2, H / 2)
RIG = {  # id: (pos_m, direction, up) in the vehicle-origin frame (+X right, +Y forward, +Z up)
    "main": ((0.0, 1.2, 1.26), (0.0, 0.9945, -0.1045), (0.0, 0.1045, 0.9945)),
    "narrow": ((0.3, 1.2, 1.30), (0.08, 0.9903, -0.1130), (0.0, 0.1130, 0.9936)),
    "wide": ((-0.3, 1.2, 1.20), (-0.08, 0.9903, -0.1130), (0.0, 0.1130, 0.9936)),
    "pillarL": ((-0.9, 0.4, 1.18), (-0.97, 0.21, -0.10), (0.0, 0.10, 0.995)),
}


def pose_fn(s: float):
    """Analytic ego pose at sim time s: a curving path at ~15 m/s with a little roll (dir, up, pos)."""
    pos = np.array([12.0 * math.sin(0.25 * s), 15.0 * s, 0.0])
    d = np.array([3.0 * math.cos(0.25 * s), 15.0, 0.0])
    up = np.array([0.02 * math.sin(0.7 * s), 0.03 * math.cos(0.5 * s), 1.0])
    return pos, d / np.linalg.norm(d), up / np.linalg.norm(up)


def make_rows(n: int = 60, sim_dt: float = 0.1, *, jitter_wall: bool = True, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    wall = 5000.0
    rows = []
    for j in range(n):
        s = 10.0 + sim_dt * j
        pos, d, up = pose_fn(s)
        wall += float(rng.uniform(0.12, 0.34)) if jitter_wall else sim_dt
        rows.append({"i": j, "t": wall, "ego": {"pos": pos.tolist(), "dir": d.tolist(), "up": up.tolist(), "sim_t": s, "speed_mps": 15.0}, "cams": {}})
    return rows


def render(cam: str, s: float):
    """(image HxWx3 float, planar depth HxW m) of camera cam at sim time s: textured ground plane z = 0, rays built here from scratch."""
    pos, d, up = pose_fn(s)
    rot = PT.ego_rot(d, up)
    cp, cd, cu = (np.asarray(x, float) for x in RIG[cam])
    org = (cp - REF) @ rot + pos
    fwd = cd @ rot
    fwd /= np.linalg.norm(fwd)
    upw = cu @ rot
    right = np.cross(fwd, upw)
    right /= np.linalg.norm(right)
    upw = np.cross(right, fwd)
    ys, xs = np.mgrid[0:H, 0:W]
    ray = fwd[None, None] + ((xs + 0.5 - K[2]) / K[0])[..., None] * right - ((ys + 0.5 - K[3]) / K[1])[..., None] * upw
    ok = ray[..., 2] < -1e-3
    t = np.where(ok, -org[2] / np.where(ok, ray[..., 2], -1.0), np.nan)
    hit = org + t[..., None] * ray
    x, y = hit[..., 0], hit[..., 1]
    img = np.stack([128 + 50 * np.sin(0.9 * x + 0.35 * y) + 35 * np.sin(1.7 * x - 0.8 * y + 1.0) + 25 * np.sin(0.45 * y + 2.0 * x * 0.3 + p) for p in (0.0, 1.0, 2.0)], -1)
    return np.where(ok[..., None], img, 0.0), np.where(ok, t, np.nan)  # |ray . fwd| = 1, so t is the planar depth


def lag_fit_rows(rows, lag_true: float, cam: str = "narrow", rows_sel=range(6, 50, 3), corrupt: bool = False):
    tr = PT.PoseTrack.from_rows(rows, CS.CLOCK_SIM)
    ref = {c: dict(pos_m=RIG[c][0], direction=RIG[c][1], up=RIG[c][2]) for c in RIG}

    def c2w(c, s):
        rot, pos = tr.at(s)
        return PT.cam_to_world(rot, pos, REF, cam_pos_o=ref[c]["pos_m"], cam_dir_o=ref[c]["direction"], cam_up_o=ref[c]["up"])

    out = []
    for j in rows_sel:
        s = rows[j]["ego"]["sim_t"]
        ia, da = render("main", s)
        ib, db = render(cam, s - lag_true)  # the frame of cam was captured lag_true seconds BEFORE the row's pose time
        if corrupt:  # a "vehicle" / glare block in B: ~7 % of B pixels (14 % of the ground) are noise that no pose explains
            ib = ib.copy()
            ib[50:58, 34:58] = np.random.default_rng(j).uniform(0, 255, (8, 24, 3))
        fit = PT.fit_lag(lambda lags: PT.cross_cam_residuals(lags, da, ia, K, ib, db, K, c2w("main", s), lambda l: c2w(cam, s - l), min_px=200), -0.2, 0.2)
        out.append(None if fit is None else fit[0])
    return out


def t0_frames() -> None:
    import rv_far_preview as P
    rows = make_rows(12)
    tr = PT.PoseTrack.from_rows(rows)
    for j in (0, 5, 11):
        e = rows[j]["ego"]
        assert np.array_equal(tr.rot[j], P.ego_rot(e["dir"], e["up"])), j
    rot, pos = tr.at(rows[4]["ego"]["sim_t"])
    c = RIG["narrow"]
    m = PT.cam_to_world(rot, pos, REF, cam_pos_o=c[0], cam_dir_o=c[1], cam_up_o=c[2])
    fwd = np.asarray(c[1]) @ rot
    fwd /= np.linalg.norm(fwd)
    assert np.allclose(m[:3, 2], fwd, atol=1e-12) and np.allclose(m[:3, 3], (np.asarray(c[0]) - REF) @ rot + pos, atol=1e-12)
    assert np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-12) and abs(np.linalg.det(m[:3, :3]) - 1) < 1e-12
    print("T0 frames OK")


def t1_recover_lag() -> None:
    rows = make_rows(60, jitter_wall=True)
    for lag_true in (0.037, -0.021):
        got = lag_fit_rows(rows, lag_true)
        fit = [g for g in got if g is not None]
        assert len(fit) >= 12, (lag_true, len(fit), len(got))
        med = float(np.median(fit))
        assert abs(med - lag_true) < 1e-3, (lag_true, med)
        assert float(np.max(np.abs(np.asarray(fit) - lag_true))) < 3e-3, (lag_true, max(fit), min(fit))  # every frame, not just the median
    dirty = [g for g in lag_fit_rows(rows, 0.037, corrupt=True) if g is not None]
    assert len(dirty) >= 12 and abs(float(np.median(dirty)) - 0.037) < 1e-3, (len(dirty), np.median(dirty))  # the trimmed residual shrugs off moving objects
    zero = [g for g in lag_fit_rows(rows, 0.0) if g is not None]
    assert abs(float(np.median(zero))) < 1e-3, np.median(zero)
    print("T1 recover lag OK (0.037, -0.021, 0.0 within 1 ms)")


def t1b_residual_masks() -> None:
    rows = make_rows(40)
    tr = PT.PoseTrack.from_rows(rows)
    j, lag = 20, 0.037
    s = rows[j]["ego"]["sim_t"]

    def c2w(c, ss):
        rot, pos = tr.at(ss)
        return PT.cam_to_world(rot, pos, REF, cam_pos_o=RIG[c][0], cam_dir_o=RIG[c][1], cam_up_o=RIG[c][2])
    ia, da = render("main", s)
    ib, db = render("narrow", s - lag)
    ca = c2w("main", s)
    f = lambda img, dep, **kw: PT.cross_cam_residuals([lag], da, ia, K, img, dep, K, ca, lambda l: c2w("narrow", s - l), min_px=200, **kw)[0]
    clean = f(ib, db)
    assert clean < 0.5, clean  # the right lag explains a clean pair to within sampling error
    noisy = ib.copy()
    noisy[50:58, 34:58] = np.random.default_rng(1).uniform(0, 255, (8, 24, 3))
    assert f(noisy, db) < 1.0 < f(noisy, db, trim=0.0), (f(noisy, db), f(noisy, db, trim=0.0))  # trimmed mean ignores a noisy 17 % block
    wall_i, wall_d = ib.copy(), db.copy()
    wall_i[50:58, 34:58] = 255.0
    wall_d[50:58, 34:58] = 1.0  # a nearer surface in B: the ground behind it is occluded and must not be compared
    assert f(wall_i, wall_d, trim=0.0) < 1.0, f(wall_i, wall_d, trim=0.0)
    print("T1b residual masks OK")


def t2_identity() -> None:
    rows = make_rows(30)
    for corr in (None, PT.PoseCorrection({}), PT.PoseCorrection({"narrow": PT.CamLag(0.0, (0, 0), 40, True, "x")}),
                 PT.PoseCorrection({"narrow": PT.CamLag(0.25, None, 0, False, "unidentified")})):
        cp = PT.CapturePoses(rows, corr)
        for j in (0, 7, 29):
            rot, pos = cp.pose("narrow", j)
            e = rows[j]["ego"]
            assert np.array_equal(rot, PT.ego_rot(e["dir"], e["up"])) and np.array_equal(pos, np.asarray(e["pos"], float)), (corr, j)
            assert cp.how("narrow", j) == "row" and cp.lag_s("narrow", j) == 0.0
    tr = PT.PoseTrack.from_rows(rows)
    r0, p0 = tr.at(rows[9]["ego"]["sim_t"])
    assert np.array_equal(p0, np.asarray(rows[9]["ego"]["pos"], float)) and np.array_equal(r0, tr.rot[9])
    print("T2 zero lag = identity OK")


def t3_per_camera() -> None:
    rows = make_rows(40)
    tr = PT.PoseTrack.from_rows(rows)
    corr = PT.PoseCorrection({"narrow": PT.CamLag(0.037, (0.03, 0.04), 40, True, "t"), "wide": PT.CamLag(-0.02, (-0.03, -0.01), 40, True, "t"),
                              "pillarL": PT.CamLag(0.5, None, 3, False, "unidentified: must be ignored")})
    cp = PT.CapturePoses(rows, corr)
    j = 20
    s = rows[j]["ego"]["sim_t"]
    for cam, lag in (("narrow", 0.037), ("wide", -0.02)):
        rot, pos = cp.pose(cam, j)
        er, ep = tr.at(s - lag)
        assert np.array_equal(rot, er) and np.array_equal(pos, ep) and cp.how(cam, j) == "table" and cp.lag_s(cam, j) == lag
    e = rows[j]["ego"]
    for cam in ("main", "pillarL", "repeatL"):  # not in the table / unidentified: row pose, bit-equal
        rot, pos = cp.pose(cam, j)
        assert np.array_equal(pos, np.asarray(e["pos"], float)) and cp.how(cam, j) == "row", cam
    assert not np.array_equal(cp.pose("narrow", j)[1], cp.pose("wide", j)[1])
    assert np.allclose(cp.pose("narrow", j)[1], pose_fn(s - 0.037)[0], atol=2e-3)  # the analytic pose 37 ms earlier
    print("T3 per camera OK")


def t4_loader() -> None:
    if cv2 is None:
        skip_check("T4 loader", "cv2 not installed")
        return
    import rv_far_preview as P
    import test_rv_far_preview as TF
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_"))
    clip_dir = TF.build_clip(tmp)
    rows = [json.loads(x) for x in (clip_dir / "state.jsonl").read_text().splitlines()]
    for r in rows:
        r["ego"]["sim_t"] = 5.0 + 0.5 * r["i"]  # the synthetic ego moves 1 m per 0.5 s along +y
    (clip_dir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    PT.PoseCorrection({"pillarL": PT.CamLag(0.25, (0.24, 0.26), 40, True, "t")}).save(tmp / "table.json")
    base = P.Clip(clip_dir)
    fixed = P.Clip(clip_dir, pose_table=tmp / "table.json")
    j = 4
    assert base.capture is None and np.array_equal(base.cam_pose("pillarL", j)[1], base.pos[j]) and np.array_equal(base.cam_pose("pillarL", j)[0], base.rot[j])
    assert np.array_equal(fixed.cam_pose("main", j)[1], fixed.pos[j])  # not in the table
    assert np.allclose(fixed.cam_pose("pillarL", j)[1], base.pos[j] - np.array([0.0, 0.5, 0.0]), atol=1e-12)  # 0.25 s at 2 m/s, older
    road = P.road_classes(base.sem)
    c0, u0 = P.gather(base, 6, "all", road)
    c1, u1 = P.gather(fixed, 6, "all", road)
    assert u0 == u1 and c0.pts.shape == c1.pts.shape
    for k, cid in enumerate(P.F.RV_FAR_RIG):
        a, b = c0.pts[c0.cam_index == k], c1.pts[c1.cam_index == k]
        if cid == "pillarL":
            assert np.allclose(b - a, np.array([0.0, -0.5, 0.0]), atol=1e-9), (b - a)[:2]
        else:
            assert np.array_equal(a, b), cid  # every other camera: byte-identical points
    calls = []

    class Spy(P.Clip):
        def to_origin_cam(self, pts, cid, j):
            calls.append((cid, j))
            return super().to_origin_cam(pts, cid, j)

    spy = Spy(clip_dir, pose_table=tmp / "table.json")
    n = 50
    p_i = np.stack([np.linspace(-1, 1, n), np.full(n, 8.0), np.zeros(n)], 1)
    h, w = spy.cams["pillarL"]["resolution"][1], spy.cams["pillarL"]["resolution"][0]
    P._retex_sample(spy, 6, p_i, {"pillarL": (4, np.zeros((h, w, 3), np.uint8), np.full((h, w), 8.0, np.float32))}, np.full(n, 1e9), np.zeros((n, 3), np.float32), np.full(n, -1))
    assert calls == [("pillarL", 4)], calls  # retexture places the cached frame with the camera's capture pose, not the row pose
    try:  # a table on a clip without a sim_t pose clock is refused up front
        for r in rows:
            del r["ego"]["sim_t"]
        (clip_dir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        P.Clip(clip_dir, pose_table=tmp / "table.json")
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "wall clock" in str(e), e
    print("T4 loader OK")


def t5_slerp_lerp() -> None:
    n, dt, om, v = 12, 0.1, 0.8, np.array([3.0, 4.0, 0.5])
    t, pos, rot = [], [], []
    for k in range(n):
        s = 2.0 + dt * k
        a = om * s
        rot.append(np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]))  # yaw about +z, constant rate
        pos.append(v * s)
        t.append(s)
    tr = PT.PoseTrack(t, pos, rot, "x")
    for s in (2.013, 2.55, 2.999, 3.0999):
        a = om * s
        r, p = tr.at(s)
        assert np.allclose(r, np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]), atol=1e-12), s
        assert np.allclose(p, v * s, atol=1e-12), s
        assert abs(np.linalg.det(r) - 1) < 1e-12
    r_lo, p_lo = tr.at(0.0)
    r_hi, p_hi = tr.at(99.0)
    assert np.array_equal(p_lo, tr.pos[0]) and np.array_equal(p_hi, tr.pos[-1]) and not tr.in_range(0.0) and not tr.in_range(99.0)  # clamped, flagged
    q0 = PT.quat_from_rot(rot[0])
    assert np.allclose(PT.rot_from_quat(PT.slerp(q0, -q0, 0.3)), rot[0], atol=1e-12)  # q and -q: same rotation, no flip
    rows = make_rows(5)
    cp = PT.CapturePoses(rows, PT.PoseCorrection({"narrow": PT.CamLag(5.0, None, 40, True, "t")}))
    assert np.array_equal(cp.pose("narrow", 2)[1], np.asarray(rows[2]["ego"]["pos"], float))  # lag past the recording: row pose, not extrapolated
    print("T5 slerp/lerp OK")


def t6_clocks() -> None:
    rows = make_rows(80, sim_dt=0.1, jitter_wall=True)
    for j, r in enumerate(rows):
        if j % 3 == 2:  # the real recording skips steps: 0.1, 0.1, 0.3 sim spacing
            for k in range(j, len(rows)):
                rows[k]["ego"]["sim_t"] += 0.2
    for r in rows:
        r["ego"]["pos"] = pose_fn(r["ego"]["sim_t"])[0].tolist()
    rep = PT.pose_clock_report(rows)
    assert rep["pose_clock"] == "sim_t" and rep["corr_pose_vs_sim_dt"] > 0.999 and rep["corr_pose_vs_wall_dt"] < 0.5, rep
    assert rep["median_abs_err_vs_sim_s"] < 5e-3 < 0.05 < rep["median_abs_err_vs_wall_s"], rep
    wallrows = make_rows(80, sim_dt=0.1, jitter_wall=False)  # a recording whose POSE spacing follows the wall clock and whose sim_t is jittery
    rng = np.random.default_rng(5)
    st = 10.0
    for r in wallrows:
        st += float(rng.uniform(0.05, 0.4))
        r["ego"]["sim_t"] = st
        r["ego"]["pos"] = (np.array([0.0, 15.0 * r["t"], 0.0])).tolist()
    assert PT.pose_clock_report(wallrows)["pose_clock"] == "wall", PT.pose_clock_report(wallrows)
    for r in rows:
        del r["ego"]["sim_t"]
    try:
        PT.PoseTrack.from_rows(rows)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "wall clock is not a pose clock" in str(e)
    try:
        PT.PoseTrack([1.0, 1.0], [[0, 0, 0]] * 2, [np.eye(3)] * 2, "x")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("T6 clocks OK")


def t7_stamped() -> None:
    rows = make_rows(40)  # >= 30 stamped rows per camera: the stamped lag passes the same identification gate as a table lag (prereg 7.3); 30 rows with one unstamped narrow frame would be 29
    off = 1000.0  # the perf clock = sim_t + 1000
    for r in rows:
        p = r["ego"]["sim_t"] + off
        r["ego"].update(pc_before=p - 0.002, pc_after=p + 0.002)
        for cam, extra in (("main", 0.0), ("narrow", 0.25), ("wide", 0.0)):
            est = p - 0.12 - extra
            r["cams"][cam] = {"cap_lo": est, "cap_est": est, "cap_hi": est, "cap_clock": CS.CLOCK_PERF, "cap_how": "first"}
    rows[10]["cams"]["narrow"] = {"cap_est": None}  # unstamped frame in an otherwise stamped clip
    corr = PT.PoseCorrection({"narrow": PT.CamLag(0.4, None, 40, True, "table lag that a stamp must beat")})
    cp = PT.CapturePoses(rows, corr)
    j = 15
    assert cp.how("narrow", j) == "stamped" and abs(cp.lag_s("narrow", j) - 0.25) < 1e-9, (cp.how("narrow", j), cp.lag_s("narrow", j))
    assert cp.how("main", j) == "stamped" and cp.lag_s("main", j) == 0.0
    tr = PT.PoseTrack.from_rows(rows, CS.CLOCK_SIM)
    er, ep = tr.at(rows[j]["ego"]["sim_t"] - 0.25)
    rot, pos = cp.pose("narrow", j)
    assert np.allclose(pos, ep, atol=1e-9) and np.allclose(rot, er, atol=1e-9)
    assert cp.how("narrow", 10) == "table" and cp.lag_s("narrow", 10) == 0.4  # unstamped row falls back to the table
    assert np.array_equal(cp.pose("main", j)[1], np.asarray(rows[j]["ego"]["pos"], float))
    bad = json.loads(json.dumps(rows))
    bad[j]["cams"]["narrow"]["cap_est"] = 7.0  # a stamp from another time base: stamp_clock_ok rejects it -> table
    bad[j]["cams"]["narrow"]["cap_lo"] = bad[j]["cams"]["narrow"]["cap_hi"] = 7.0
    assert PT.CapturePoses(bad, corr).how("narrow", j) == "table"
    print("T7 stamped OK")


def t8_constant_lag_invisible_same_cam() -> None:
    n, dt = 12, 0.1
    t = [2.0 + dt * k for k in range(n)]
    tr = PT.PoseTrack(t, [np.array([0.0, 20.0, 0.0]) * s for s in t], [np.eye(3)] * n, "x")  # uniform straight motion
    c = RIG["pillarL"]

    def rel(lag):
        a = PT.cam_to_world(*tr.at(t[5] - lag), REF, cam_pos_o=c[0], cam_dir_o=c[1], cam_up_o=c[2])
        b = PT.cam_to_world(*tr.at(t[7] - lag), REF, cam_pos_o=c[0], cam_dir_o=c[1], cam_up_o=c[2])
        return np.linalg.inv(a) @ b
    base = rel(0.0)
    for lag in (-0.2, 0.037, 0.4):
        assert np.allclose(rel(lag), base, atol=1e-9), lag
    print("T8 same-camera pair cannot see a constant lag OK")


def t9_guards() -> None:
    g = np.arange(-0.2, 0.2001, 0.05)
    assert PT.fit_lag(lambda x: np.full(len(x), 5.0), -0.2, 0.2) is None  # flat: nothing to fit
    assert PT.fit_lag(lambda x: 10 * np.abs(x - 0.3) + 1.0, -0.2, 0.2) is None  # minimum on the edge (with contrast): the true lag is outside the grid
    assert PT.fit_lag(lambda x: np.full(len(x), np.nan), -0.2, 0.2) is None
    assert PT.fit_lag(lambda x: 5.0 + 0.1 * np.abs(x - 0.05), -0.2, 0.2) is None  # interior minimum but no contrast (textureless scene): not fitted
    got = PT.fit_lag(lambda x: 10 * np.abs(x - 0.0137) + 1.0, -0.2, 0.2)
    assert got is not None and abs(got[0] - 0.0137) < 5e-4, got
    v = [0.02, 0.021, 0.019, 0.02] * 10
    a, b = PT.fit_camera_lag(v), PT.fit_camera_lag(v)
    assert a == b and a.identified and abs(a.lag_s - 0.02) < 1e-9 and a.ci_s[0] <= 0.02 <= a.ci_s[1] and a.n == 40
    sk = PT.fit_camera_lag([0.02] * 37 + [0.9] * 3)
    assert sk.identified and abs(sk.lag_s - 0.02) < 1e-12, sk  # the MEDIAN: three gross outliers do not move it
    s = PT.fit_camera_lag(v[:29])
    assert not s.identified and s.lag_s == 0.0 and "29" in s.reason
    w = PT.fit_camera_lag(list(np.linspace(-0.3, 0.3, 40)))
    assert not w.identified and w.lag_s == 0.0 and "CI width" in w.reason
    e = PT.fit_camera_lag([None, float("nan")])
    assert not e.identified and e.n == 0
    c = PT.PoseCorrection({"narrow": a, "pillarL": s}, meta={"k": 1})
    d = Path(tempfile.mkdtemp(prefix="rvpose_")) / "t.json"
    c.save(d)
    c2 = PT.PoseCorrection.load(d)
    assert c2.to_json() == c.to_json() and c2.lag_s("narrow") == a.lag_s and c2.lag_s("pillarL") == 0.0 and c2.lag_s("none") == 0.0
    for bad in ({"kind": "x", "version": 1, "cams": {}}, {"kind": PT.TABLE_KIND, "version": 2, "cams": {}},
                {"kind": PT.TABLE_KIND, "version": 1, "cams": {"a": {"lag_s": float("nan")}}}):
        try:
            PT.PoseCorrection.from_json(bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    print("T9 guards OK")


def t10_builder_cli() -> None:
    if cv2 is None:
        skip_check("T10 builder", "cv2 not installed")
        return
    import rv_far_preview as P
    tmp = Path(tempfile.mkdtemp(prefix="rvpose_"))
    clip = tmp / "clip"
    clip.mkdir()
    cams = []
    for cid, (pos, d, up) in RIG.items():
        cams.append({"id": cid, "pos_m": list(pos), "direction": list(d), "up": list(up), "far_m": 300.0, "resolution": [W, H],
                     "intrinsics": {"model": "pinhole", "fx": K[0], "fy": K[1], "cx": K[2], "cy": K[3]}})
    (clip / "cameras.json").write_text(json.dumps({"cameras": cams}))
    (clip / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (clip / "sem_classes.json").write_text(json.dumps({"classes": {"0": "unknown", "21": "SKY"}}))
    rows = make_rows(70)
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ref = np.asarray(P.Clip(clip).ref, float)
    global REF
    old, REF = REF, ref  # render with the ref node the loader derives
    lags = {"main": 0.0, "narrow": 0.043, "wide": 0.0, "pillarL": 0.0}
    try:
        out_rows = []
        for r in rows:
            j, s = r["i"], r["ego"]["sim_t"]
            ents = {}
            for cid in ("main", "narrow", "wide"):
                img, dep = render(cid, s - lags[cid])
                for kind, arr in (("", np.clip(img, 0, 255).astype(np.uint8)), ("_depth", np.where(np.isfinite(dep), np.clip(dep * 100.0, 0, 29999), 30000).astype(np.uint16))):
                    rel = f"raw/{cid}{kind}/000/{j:06d}.png"
                    (clip / rel).parent.mkdir(parents=True, exist_ok=True)
                    assert cv2.imwrite(str(clip / rel), arr)
                    ents[cid + kind] = {"file": rel}
            r["cams"] = ents
            out_rows.append(r)
        (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
        out = tmp / "table.json"
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_pose_table.py"), "--clip", str(clip), "--out", str(out), "--scale", "1",
                              "--chains", "narrow:main,wide:main,pillarL:wide"], capture_output=True, text=True, timeout=900)
        assert res.returncode == 0, res.stdout + res.stderr
        t = json.loads(out.read_text())
        n = t["cams"]["narrow"]
        assert n["identified"] and abs(n["lag_s"] - 0.043) < 1e-3, n
        assert n["ci_s"][0] <= 0.043 <= n["ci_s"][1] + 1e-3, n
        w = t["cams"]["wide"]
        assert w["identified"] and abs(w["lag_s"]) < 1e-3, w
        pl = t["cams"]["pillarL"]
        assert not pl["identified"] and pl["lag_s"] == 0.0 and pl["n"] == 0, pl  # no frames for pillarL: n/a, never a number
        assert t["cams"]["main"]["lag_s"] == 0.0 and t["meta"]["pose_clock"]["pose_clock"] == "sim_t"
        assert (tmp / "table.json.frames.json").exists()
    finally:
        REF = old
    print("T10 builder CLI OK")


def main() -> None:
    t0_frames()
    t5_slerp_lerp()
    t6_clocks()
    t2_identity()
    t3_per_camera()
    t7_stamped()
    t8_constant_lag_invisible_same_cam()
    t9_guards()
    t1_recover_lag()
    t1b_residual_masks()
    t4_loader()
    t10_builder_cli()
    print("test_rv_pose_time: OK")


if __name__ == "__main__":
    main()
