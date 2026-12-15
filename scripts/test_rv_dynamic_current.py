#!/usr/bin/env python3
"""RV moving actors from the current tick only (GVD, gvd/rv-dynamic-current-only; DriveRender rule: dynamic points only from the
temporally corresponding frame, static points from any frame).

D1 (fail-first) Synthetic clip: static road + wall, a lead car (sem CAR) driving away from the ego (car 14 m/s, ego 8 m/s, 5 Hz rows).
   ``main`` is captured with every row; ``wide`` is a repeat frame (captured 0.6 s before the row, cap_how = repeat); ``narrow`` only
   has a frame every 3rd row (so at most ticks its newest frame is from an earlier row). Rendering every tick with the full preview
   (``render_tick``: live splats, pass A, memory, sky, shadow), the final image has ZERO car-coloured pixels outside the car's true
   current silhouette (ray-cast at the tick, dilated 3 px): no trail, no ghost.
D2 The car is still drawn where it is now: >= 80 % of its camera-observable silhouette (chase pixels on a car face that a current-tick
   camera sees; the roof is seen by no camera) is car-coloured. The fix drops stale actors, not actors.
D3 Static memory is not reduced: memory-filled pixels over ticks 4-13 are >= 131971, the 7e6c03e count on this fixture.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

V_EGO, V_CAR, CAR0_Y, WALL_Y, DT, N_ROWS = 8.0, 14.0, 15.0, 80.0, 0.2, 14
CAR_X, CAR_L, CAR_Z = (-0.9, 0.9), 4.0, (0.0, 1.5)
SEM_STATIC, SEM_CAR, SEM_SKY = 4, 5, 21
RGB_ROAD, RGB_WALL, RGB_CAR = (70, 70, 75), (150, 150, 150), (200, 30, 30)
WIDE_LAG_S = 0.6
NARROW_EVERY = 3
W_, H_ = 160, 96


def ego_at(t: float):
    """World position of the ego at clip time t (driving +y; ego frame axes == world axes)."""
    return np.array([0.0, V_EGO * t, 0.0])


def car_y0(t: float) -> float:
    return CAR0_Y + V_CAR * t


def raycast(cam_pos, cam_rot, fx, fy, cx, cy, w, h, ego_pos, t_car):
    """(rgb uint8, planar depth m, sem uint8, car mask) of the synthetic scene for a camera in the ego origin frame; the car is where
    it is at time t_car."""
    ys, xs = np.mgrid[0:h, 0:w]
    rx = (xs + 0.5 - cx) / fx
    ry = -(ys + 0.5 - cy) / fy
    d = np.stack([rx, ry, np.ones(rx.shape)], -1) @ np.asarray(cam_rot, np.float64)  # step per metre of planar depth
    p = np.asarray(cam_pos, np.float64) + np.asarray(ego_pos, np.float64)
    inf = np.full(rx.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_road = np.where(d[..., 2] < -1e-9, -p[2] / d[..., 2], inf)
        t_wall = np.where(d[..., 1] > 1e-9, (WALL_Y - p[1]) / d[..., 1], inf)
        lo = np.array([CAR_X[0], car_y0(t_car), CAR_Z[0]])
        hi = np.array([CAR_X[1], car_y0(t_car) + CAR_L, CAR_Z[1]])
        t0 = (lo - p) / d
        t1 = (hi - p) / d
        tn = np.nanmax(np.minimum(t0, t1), axis=-1)
        tf = np.nanmin(np.maximum(t0, t1), axis=-1)
    hit = (tf >= tn) & (tf > 0)
    t_car_hit = np.where(hit, np.maximum(tn, 0.0), inf)
    t_road = np.where(t_road < t_wall, t_road, inf)
    depth = np.minimum(np.minimum(t_road, t_wall), t_car_hit)
    car = (t_car_hit <= np.minimum(t_road, t_wall)) & np.isfinite(depth)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = RGB_WALL
    rgb[t_road <= t_wall] = RGB_ROAD
    rgb[car] = RGB_CAR
    sem = np.where(car, SEM_CAR, SEM_STATIC).astype(np.uint8)
    sem[~np.isfinite(depth)] = SEM_SKY
    return rgb, depth, sem, car


def build_clip(tmp: Path):
    """The D1 clip as a rv_far_preview.Clip (frames written under tmp)."""
    import cv2
    import rv_far_preview as P

    clip = object.__new__(P.Clip)
    clip.dir = tmp
    pc = 1000.0 + DT * np.arange(N_ROWS)
    clip.pcs = pc.copy()
    clip.t = pc.copy()
    clip.pos = np.stack([ego_at(k * DT) for k in range(N_ROWS)])
    clip.dirs = np.tile([0.0, 1.0, 0.0], (N_ROWS, 1))
    clip.ups = np.tile([0.0, 0.0, 1.0], (N_ROWS, 1))
    clip.rot = np.stack([P.ego_rot(d, u) for d, u in zip(clip.dirs, clip.ups)])
    clip.ref = np.zeros(3)
    clip.sem = {"SKY": SEM_SKY, "CAR": SEM_CAR}
    clip.far_at_cap = True
    clip.cap_pose = True
    clip.splat_px = 2.0
    base = {"direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0], "resolution": [W_, H_], "far_m": 800.0}
    clip.cams = {
        "main": dict(base, id="main", pos_m=[0.0, 1.2, 1.26], intrinsics={"fx": 110.0, "fy": 110.0, "cx": W_ / 2, "cy": H_ / 2}),
        "wide": dict(base, id="wide", pos_m=[0.0, 1.2, 1.28], intrinsics={"fx": 70.0, "fy": 70.0, "cx": W_ / 2, "cy": H_ / 2}),
        "narrow": dict(base, id="narrow", pos_m=[0.03, 1.2, 1.3], intrinsics={"fx": 220.0, "fy": 220.0, "cx": W_ / 2, "cy": H_ / 2}),
    }
    clip.rows = [{"i": k, "t": float(pc[k]), "cams": {}, "ego": {"speed_mps": V_EGO}} for k in range(N_ROWS)]
    clip.avail = {c: [] for c in P.RIG}
    for k in range(N_ROWS):
        for cid, lag, every in (("main", 0.0, 1), ("wide", WIDE_LAG_S, 1), ("narrow", 0.0, NARROW_EVERY)):
            if k % every:
                continue
            tc = max(k * DT - lag, 0.0)
            cam = clip.source_pose(cid)
            rgb, depth, sem, _ = raycast(cam.pos, cam.rotation_matrix(), cam.fx, cam.fy, cam.cx, cam.cy, W_, H_, ego_at(tc), tc)
            dcm = np.where(np.isfinite(depth), np.clip(np.rint(depth * 100.0), 1, 65534), 0).astype(np.uint16)
            ent = {}
            for kind, arr in (("", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), ("_depth", dcm), ("_sem", sem)):
                f = tmp / f"{cid}{kind}_{k:03d}.png"
                cv2.imwrite(str(f), arr)
                ent[cid + kind] = {"file": f.name}
            ent[cid].update({"cap_est": float(pc[k] - (k * DT - tc)), "cap_how": "repeat" if lag else "changed"})
            clip.rows[k]["cams"].update(ent)
            clip.avail[cid].append(k)
    return P, clip


def car_like(img: np.ndarray) -> np.ndarray:
    """Pixels whose colour is (a blend dominated by) the car red."""
    x = img.astype(np.int32)
    return (x[..., 0] - np.maximum(x[..., 1], x[..., 2])) > 60


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    import cv2
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)


def observable(chase, i: int, clip):
    """(true car silhouette, the part of it on a car face that a current-tick camera (row i, not a repeat frame) sees) in the chase."""
    _, depth, _, car = raycast(chase.pos, chase.rotation_matrix(), chase.fx, chase.fy, chase.cx, chase.cy, int(chase.width),
                               int(chase.height), ego_at(i * DT), i * DT)
    vs, us = np.nonzero(car)
    rx = (us + 0.5 - chase.cx) / chase.fx
    ry = -(vs + 0.5 - chase.cy) / chase.fy
    p = np.asarray(chase.pos) + depth[vs, us][:, None] * (np.stack([rx, ry, np.ones_like(rx)], 1) @ chase.rotation_matrix())
    ok = np.zeros(len(vs), bool)
    for cid in ("main", "narrow"):
        if i not in clip.avail[cid]:
            continue
        cam = clip.source_pose(cid)
        c = (p - np.asarray(cam.pos)) @ cam.rotation_matrix().T
        u = np.floor(cam.cx + cam.fx * c[:, 0] / c[:, 2]).astype(int)
        v = np.floor(cam.cy - cam.fy * c[:, 1] / c[:, 2]).astype(int)
        inb = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        _, d2, _, _ = raycast(cam.pos, cam.rotation_matrix(), cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, ego_at(i * DT), i * DT)
        dd = np.full(len(vs), np.inf)
        dd[inb] = d2[v[inb], u[inb]]
        ok |= inb & (np.abs(dd - c[:, 2]) < 0.15)
    seen = np.zeros_like(car)
    seen[vs[ok], us[ok]] = True
    return car, seen


def run(tmp: Path, first_check: int = 4, keep_images: bool = False):
    """Render every tick; per checked tick: (tick, stale car px outside the true silhouette, observable car px, car px drawn on them,
    memory px)."""
    P, clip = build_clip(tmp)
    chase = P.make_chase(320, 180)
    enh = P.make_enhance(clip)
    out, imgs = [], {}
    for i in range(N_ROWS):
        img, m = P.render_tick(clip, i, chase, None, "all", set(), "green", 1.0, enh=enh)
        if i < first_check:
            continue
        car, seen = observable(chase, i, clip)
        red = car_like(img)
        stale = red & ~_dilate(car, 3)
        out.append((i, int(stale.sum()), int(seen.sum()), int((red & seen).sum()), int(m["px_memory"])))
        if keep_images:
            imgs[i] = (img, car, stale)
    return (out, imgs) if keep_images else out


MEMORY_PX_FLOOR = 131971  # memory-filled px summed over ticks 4-13 at the base 7e6c03e on this fixture (D3 floor, measured)


def test_no_stale_actor() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        res = run(Path(td))
    assert all(c > 30 for _, _, c, _, _ in res), f"precondition: the car is seen in the chase view at every checked tick {res}"
    bad = [(i, s) for i, s, *_ in res if s]
    assert not bad, f"stale (ghost / trail) car px outside the car's current silhouette, (tick, px): {bad}"
    low = [(i, d, c) for i, _, c, d, _ in res if d < 0.8 * c]
    assert not low, f"the current car is not drawn (tick, car px drawn, observable car px): {low}"
    mem = sum(r[4] for r in res)
    if MEMORY_PX_FLOOR is not None:
        assert mem >= MEMORY_PX_FLOOR, f"static memory fill dropped: {mem} px < {MEMORY_PX_FLOOR} px"
    print(f"test_rv_dynamic_current: 0 stale car px over ticks {res[0][0]}-{res[-1][0]}; current car drawn "
          f"{min(d / c for _, _, c, d, _ in res):.2f}+ of its silhouette; memory px total {mem} OK")


def main() -> None:
    test_no_stale_actor()


if __name__ == "__main__":
    main()
