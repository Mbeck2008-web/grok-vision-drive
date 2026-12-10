#!/usr/bin/env python3
"""Tunnel-fade check (Redesigner, gvd/rv-tunnel-fade): does a ceiling between the chase camera and the ego fade, not stay solid or vanish?

The constants below were fixed in the pre-registration commit (scratch/tunnelfade/preregistration.md) before any render. Do not tune them.

    python scripts/rv_tunnel_fade.py [--variant head|nofade|ideal|delete|darkwalls|nosky] [--out DIR] [--sheet]

Exit 1 when any of (a) fade, (b) walls unchanged, (c) sky still drawn fails for the variant under test. ``head`` = this checkout's
own ``rv_far_depth.render_far`` (fade on, as the chase RV calls it); ``nofade`` = the opaque control; the rest are measurement controls.
Sheet drawing is the review sheet's (``compose_sheet`` from scripts/rv_review_sheet.py @ 744eacd, copied unchanged).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

CONE_HALF_ANGLE_DEG = 3.5
GUARD_FACTOR = 2.0                       # outside the cone = angle > GUARD_FACTOR * CONE_HALF_ANGLE_DEG from every target axis
TARGETS = ((0.0, 0.0, 0.8), (0.0, 50.0, 1.0), (0.0, 100.0, 1.0))  # ego body, road ahead (amendment 1: the 25 m target was dropped, see the prereg)
MIN_CONTRAST = 32                        # max-channel |N - X| for a pixel to belong to a class (ceiling / wall / sky)
ALPHA_MAX = 0.10                         # (a) effective ceiling alpha inside the cone
A_PASS_RATE = 0.90                       # (a) per target
A_MIN_PIXELS = 150                       # (a) per target, else UNTESTABLE = fail
WALL_TOL = 8                             # (b) max-channel |F - N|
WALL_PASS_RATE = 0.99
WALL_MIN_PIXELS = 500
SKY_TOL = 12                             # (c) max-channel |F - N|
SKY_PASS_RATE = 0.95
SKY_MIN_PIXELS = 200
D_ALPHA_MIN = 0.9                        # (d) informational: ceiling outside the guard band stays this opaque
TUNNEL_Y = (-40.0, 60.0)
TUNNEL_HALF_W_M = 4.5
CEILING_Z_M = 5.0
EGO_TICKS_Y = (-30.0, -20.0, -10.0, 0.0)
TICK_DT_S = 1.0
FRONT_CAM = dict(pos_m=(0.0, 1.2, 1.24), yaw_deg=0.0, pitch_deg=-8.0, fov_v=88.7, res=(320, 180))
CHASE_PRESET = "far"
CHASE_WH = (960, 540)


# ---------------------------------------------------------------------------------------------------- scene
CEIL, WALL, ROAD, GROUND, SKY = 1, 2, 3, 4, 5
CLASS_NAMES = {CEIL: "ceiling", WALL: "wall", ROAD: "road", GROUND: "ground", SKY: "sky"}
GROUND_MAX_M = 250.0  # a ground hit farther than this is called sky (deterministic far cap)


def front_cam():
    w, h = FRONT_CAM["res"]
    return camera_from_angles("wide", FRONT_CAM["pos_m"], FRONT_CAM["yaw_deg"], FRONT_CAM["pitch_deg"], FRONT_CAM["fov_v"], w, h,
                              near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)


def _stripes(a, period, lo, hi):
    return np.where((np.floor(a / period).astype(np.int64) % 2) == 0, lo, hi)


def raycast_tick(ego_y: float):
    """Analytic ray cast of the tunnel from the front cam of the ego at world (0, ego_y, 0): (rgb uint8, planar depth m, class id)."""
    cam = front_cam()
    h, w = cam.height, cam.width
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = (np.asarray(cam.fwd)[None, None, :] + ((uu - cam.cx) / cam.fx)[..., None] * np.asarray(cam.right)[None, None, :]
         - ((vv - cam.cy) / cam.fy)[..., None] * np.asarray(cam.up)[None, None, :])  # point = pos + t r, t = planar depth
    o = np.asarray(cam.pos, np.float64) + np.array([0.0, ego_y, 0.0])
    big = 1e9
    t_best = np.full((h, w), big)
    cls = np.zeros((h, w), np.int64)
    rgb = np.zeros((h, w, 3), np.float64)
    y0, y1 = TUNNEL_Y
    hw = TUNNEL_HALF_W_M
    with np.errstate(divide="ignore", invalid="ignore"):
        # road / ground z = 0
        t = -o[2] / r[..., 2]
        ok = (t > 0) & (r[..., 2] < 0)
        x, y = o[0] + t * r[..., 0], o[1] + t * r[..., 1]
        road = np.abs(x) <= hw
        dash = (np.abs(x) < 0.12) & (_stripes(y, 4.0, 1, 0) == 1)
        road_rgb = np.where(dash[..., None], np.array([235, 235, 225.0]), (_stripes(y, 3.0, 82, 96)[..., None] + np.zeros(3)))
        grass = np.stack([60 + _stripes(x + y, 5.0, 0, 18), 120 + _stripes(x - y, 7.0, 0, 20), 55 + 0 * x], axis=-1)
        g_rgb = np.where(road[..., None], road_rgb, grass)
        g_cls = np.where(road, ROAD, GROUND)
        sel = ok & (t < t_best) & (t <= GROUND_MAX_M)
        t_best = np.where(sel, t, t_best); cls = np.where(sel, g_cls, cls); rgb = np.where(sel[..., None], g_rgb, rgb)
        # ceiling underside z = CEILING_Z_M, only inside the tunnel footprint
        t = (CEILING_Z_M - o[2]) / r[..., 2]
        x, y = o[0] + t * r[..., 0], o[1] + t * r[..., 1]
        sel = (t > 0) & (r[..., 2] > 0) & (np.abs(x) <= hw) & (y >= y0) & (y <= y1) & (t < t_best)
        lamp = (_stripes(y, 8.0, 0, 1) == 1) & (np.abs(x) < 1.0)
        c_rgb = np.where(lamp[..., None], np.array([255, 240, 170.0]), np.array([205, 205, 212.0]) + _stripes(x, 1.5, 0, 14)[..., None])
        t_best = np.where(sel, t, t_best); cls = np.where(sel, CEIL, cls); rgb = np.where(sel[..., None], c_rgb, rgb)
        # side walls x = +-hw, z in [0, CEILING_Z_M]
        for sgn in (-1.0, 1.0):
            t = (sgn * hw - o[0]) / r[..., 0]
            y, z = o[1] + t * r[..., 1], o[2] + t * r[..., 2]
            sel = (t > 0) & (y >= y0) & (y <= y1) & (z >= 0) & (z <= CEILING_Z_M) & (t < t_best)
            w_rgb = np.stack([165 + _stripes(y, 2.0, 0, 20), 135 + _stripes(z, 1.0, 0, 18), 95 + 0 * y], axis=-1)
            t_best = np.where(sel, t, t_best); cls = np.where(sel, WALL, cls); rgb = np.where(sel[..., None], w_rgb, rgb)
    sky = cls == 0
    elev = np.clip(r[..., 2] / np.linalg.norm(r, axis=-1), 0.0, 1.0)
    sky_rgb = np.stack([150 - 60 * elev, 190 - 50 * elev, 240 - 20 * elev], axis=-1)
    rgb = np.where(sky[..., None], sky_rgb, rgb)
    depth = np.where(sky, D.SKY_DOME_M, t_best).astype(np.float32)
    cls = np.where(sky, SKY, cls)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), depth, cls


def build_ticks() -> list:
    return [dict(y=float(y), t=k * TICK_DT_S, **dict(zip(("rgb", "depth", "cls"), raycast_tick(y)))) for k, y in enumerate(EGO_TICKS_Y)]


def _cloud(tk: dict, drop: frozenset):
    """Unproject one tick with the pixels of ``drop`` classes removed: (pts ego frame of that tick, cols, foot, neighbours, dome mask, cls)."""
    cam = front_cam()
    depth = np.where(np.isin(tk["cls"], list(drop)), np.nan, tk["depth"]) if drop else tk["depth"]
    view = F.SourceFrame(cam=cam, rgb=tk["rgb"], depth_m=depth, stride=1)
    pts, cols, foot = F.unproject_unbounded(view)
    nb = D.source_neighbours(view)
    ok = np.isfinite(depth) & (depth > 0)
    return pts, cols, foot, nb, tk["depth"][ok] >= 0.9 * D.SKY_DOME_M, tk["cls"][ok]


def render_variant(ticks: list, drop: frozenset = frozenset(), fade: bool = False):
    """The review sheet's composite on the synthetic tunnel: fresh ``render_far`` of the last tick + memory of the earlier ones.
    Returns dict(rgb, depth, layer (0 empty / 1 fresh / 2 memory))."""
    chase = chase_pose_preset(CHASE_PRESET, *CHASE_WH)
    cur = ticks[-1]
    mem = F.WorldMemory()
    for tk in ticks[:-1]:
        p, c, f, _nb, dome, _c = _cloud(tk, drop)
        mem.add(p[~dome] + np.array([0.0, tk["y"], 0.0]), c[~dome], f[~dome], float(tk["t"]))
    pts, cols, foot, nb, _dome, _cl = _cloud(cur, drop)
    sc = D.render_far(pts, cols, foot, chase, neighbours=nb, fade=fade)
    obs = sc.observed.copy()
    img = sc.rgb.copy()
    depth = np.where(obs, np.asarray(sc.depth_m, np.float64), 0.0)
    layer_id = obs.astype(np.int8)
    if len(mem) > 0:
        mp, mrgb, mfoot, mt = mem.points(float(cur["t"]))
        rm = D.render_memory_far if fade else F.render_memory  # v7: the opt-in far path fades its memory layer too (Tracer; was F.render_memory for every variant)
        lay = rm(mp - np.array([0.0, cur["y"], 0.0]), mrgb, mfoot, float(cur["t"]) - mt, chase, obs)
        img, filled = F.fill_unobserved(img, obs, lay)
        depth = np.where(filled, np.asarray(lay.depth_m, np.float64), depth)
        layer_id = np.where(filled, 2, layer_id).astype(np.int8)
    return dict(rgb=img, depth=depth, layer=layer_id)


# ---------------------------------------------------------------------------------------------------- measurement
def cone_angles(chase) -> tuple[np.ndarray, np.ndarray]:
    """Per target: (angle deg between the pixel ray and camera->target, planar chase depth of the target)."""
    h, w = chase.height, chase.width
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ray = (np.asarray(chase.fwd)[None, None, :] + ((uu - chase.cx) / chase.fx)[..., None] * np.asarray(chase.right)[None, None, :]
           - ((vv - chase.cy) / chase.fy)[..., None] * np.asarray(chase.up)[None, None, :])
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    ang, tz = [], []
    for T in TARGETS:
        d = np.asarray(T, np.float64) - np.asarray(chase.pos, np.float64)
        ang.append(np.degrees(np.arccos(np.clip(ray @ (d / np.linalg.norm(d)), -1.0, 1.0))))
        tz.append(float(d @ np.asarray(chase.fwd)))
    return np.stack(ang), np.asarray(tz)


def _mx(a, b) -> np.ndarray:
    return np.abs(a.astype(np.int32) - b.astype(np.int32)).max(axis=-1)


def measure(N: dict, B: dict, NW: dict, NS: dict, Fr: dict) -> dict:
    """The three pre-registered checks (and the informational ones) for render ``Fr`` against the no-fade ``N``, N without the ceiling ``B``,
    without walls ``NW``, without sky ``NS``. All are dicts from ``render_variant``."""
    chase = chase_pose_preset(CHASE_PRESET, *CHASE_WH)
    ang, tz = cone_angles(chase)
    n_rgb, b_rgb, f_rgb = (x["rgb"].astype(np.float64) for x in (N, B, Fr))
    ceil_px = _mx(N["rgb"], B["rgb"]) >= MIN_CONTRAST
    den = ((n_rgb - b_rgb) ** 2).sum(axis=-1)
    alpha = np.where(den > 0, ((f_rgb - b_rgb) * (n_rgb - b_rgb)).sum(axis=-1) / np.where(den > 0, den, 1.0), np.nan)
    in_cone = [(ang[i] <= CONE_HALF_ANGLE_DEG) & (N["depth"] < tz[i]) & (N["depth"] > 0) for i in range(len(TARGETS))]
    cone_any = np.any(in_cone, axis=0)
    outside = np.all(ang > GUARD_FACTOR * CONE_HALF_ANGLE_DEG, axis=0)
    res: dict = {"frame_px": int(ceil_px.size)}
    a_rows = []
    for i, T in enumerate(TARGETS):
        m = ceil_px & in_cone[i]
        n = int(m.sum())
        rate = float((alpha[m] <= ALPHA_MAX).mean()) if n else 0.0
        a_rows.append(dict(target=list(T), px=n, pass_rate=round(rate, 4), alpha_median=round(float(np.nanmedian(alpha[m])), 4) if n else None,
                           alpha_p90=round(float(np.nanpercentile(alpha[m], 90)), 4) if n else None,
                           memory_layer_share=round(float((N["layer"][m] == 2).mean()), 4) if n else None,
                           verdict="UNTESTABLE" if n < A_MIN_PIXELS else ("PASS" if rate >= A_PASS_RATE else "FAIL")))
    res["a"] = dict(per_target=a_rows, ok=all(r["verdict"] == "PASS" for r in a_rows),
                    rule=f"alpha <= {ALPHA_MAX}, pass rate >= {A_PASS_RATE} per target, >= {A_MIN_PIXELS} px")
    wall_px = (_mx(N["rgb"], NW["rgb"]) >= MIN_CONTRAST) & ~ceil_px & outside
    nw = int(wall_px.sum())
    wr = float((_mx(Fr["rgb"], N["rgb"])[wall_px] <= WALL_TOL).mean()) if nw else 0.0
    res["b"] = dict(px=nw, pass_rate=round(wr, 4), ok=nw >= WALL_MIN_PIXELS and wr >= WALL_PASS_RATE,
                    rule=f"|F-N| <= {WALL_TOL}, pass rate >= {WALL_PASS_RATE}, >= {WALL_MIN_PIXELS} px")
    sky_px = (_mx(N["rgb"], NS["rgb"]) >= MIN_CONTRAST) & ~cone_any
    ns = int(sky_px.sum())
    sr = float((_mx(Fr["rgb"], N["rgb"])[sky_px] <= SKY_TOL).mean()) if ns else 0.0
    res["c"] = dict(px=ns, pass_rate=round(sr, 4), ok=ns >= SKY_MIN_PIXELS and sr >= SKY_PASS_RATE,
                    rule=f"|F-N| <= {SKY_TOL}, pass rate >= {SKY_PASS_RATE}, >= {SKY_MIN_PIXELS} px")
    dm = ceil_px & outside
    nd = int(dm.sum())
    res["d_info"] = dict(px=nd, share_alpha_ge_0p9=round(float((alpha[dm] >= D_ALPHA_MIN).mean()), 4) if nd else None,
                         note="informational, not gated: a delete-the-whole-ceiling render passes (a)-(c); this shows it")
    # (e) POST-HOC informational (added after the first #344 measure, NOT pre-registered, never gated): how wide is the fully transparent core?
    # Pixels whose ceiling hit lies within 1.0 m (approx: angle x planar depth) of a camera->target ray: share with alpha <= ALPHA_MAX.
    lat = [np.radians(ang[i]) * np.maximum(N["depth"], 1e-6) for i in range(len(TARGETS))]
    e_rows = []
    for i, T in enumerate(TARGETS):
        mm = ceil_px & (N["depth"] < tz[i]) & (ang[i] <= CONE_HALF_ANGLE_DEG) & (lat[i] <= 1.0)
        e_rows.append(dict(target=list(T), px=int(mm.sum()), share_alpha_le_0p1=round(float((alpha[mm] <= ALPHA_MAX).mean()), 4) if mm.any() else None))
    res["e_info_posthoc"] = dict(per_target=e_rows, note="post-hoc, not pre-registered, not gated: ceiling px inside the cone AND within ~1.0 m of the camera->target ray")
    res["ok"] = bool(res["a"]["ok"] and res["b"]["ok"] and res["c"]["ok"])
    res["_alpha"], res["_cone"], res["_ceil"] = alpha, cone_any, ceil_px
    return res


def make_variants(ticks: list) -> dict:
    """The fixed renders: N (no fade), B (no ceiling), NW (no walls), NS (no sky), H (this checkout, fade on) plus derived controls."""
    t0 = time.time()
    V = dict(N=render_variant(ticks, fade=False), B=render_variant(ticks, frozenset({CEIL}), fade=False),
             NW=render_variant(ticks, frozenset({WALL}), fade=False), NS=render_variant(ticks, frozenset({SKY}), fade=False),
             H=render_variant(ticks, fade=True))
    V["wall_s"] = round(time.time() - t0, 2)
    return V


def control(V: dict, name: str) -> dict:
    """The render under test: ``head`` (this checkout's fade), ``nofade`` and the measurement controls built from N / B."""
    N, B = V["N"], V["B"]
    if name == "head":
        return V["H"]
    if name == "nofade":
        return N
    if name == "delete":
        return B
    if name == "nosky":
        return V["NS"]
    chase = chase_pose_preset(CHASE_PRESET, *CHASE_WH)
    ang, tz = cone_angles(chase)
    cone = np.any([(ang[i] <= CONE_HALF_ANGLE_DEG) & (N["depth"] < tz[i]) & (N["depth"] > 0) for i in range(len(TARGETS))], axis=0)
    if name == "ideal":
        m = (_mx(N["rgb"], B["rgb"]) >= MIN_CONTRAST) & cone
        rgb = N["rgb"].astype(np.float64)
        rgb[m] = 0.05 * N["rgb"][m] + 0.95 * B["rgb"][m]
        return dict(N, rgb=np.rint(rgb).astype(np.uint8))
    if name == "darkwalls":
        m = (_mx(N["rgb"], V["NW"]["rgb"]) >= MIN_CONTRAST)
        rgb = N["rgb"].copy()
        rgb[m] = (rgb[m].astype(np.float64) * 0.7).astype(np.uint8)
        return dict(N, rgb=rgb)
    raise ValueError(f"unknown variant {name!r}")


VARIANTS = ("head", "nofade", "ideal", "delete", "darkwalls", "nosky")


def report_lines(name: str, m: dict) -> list[str]:
    out = [f"variant={name}"]
    for r in m["a"]["per_target"]:
        out.append(f"(a) target {tuple(r['target'])}: {r['verdict']} px={r['px']} pass_rate={r['pass_rate']} alpha_median={r['alpha_median']} "
                   f"alpha_p90={r['alpha_p90']} memory_layer_share={r['memory_layer_share']}")
    out.append(f"(a) FADE {'PASS' if m['a']['ok'] else 'FAIL'}   [{m['a']['rule']}]")
    out.append(f"(b) WALLS UNCHANGED {'PASS' if m['b']['ok'] else 'FAIL'} px={m['b']['px']} pass_rate={m['b']['pass_rate']}   [{m['b']['rule']}]")
    out.append(f"(c) SKY STILL DRAWN {'PASS' if m['c']['ok'] else 'FAIL'} px={m['c']['px']} pass_rate={m['c']['pass_rate']}   [{m['c']['rule']}]")
    out.append(f"(d) info ceiling outside guard: px={m['d_info']['px']} share alpha>=0.9 = {m['d_info']['share_alpha_ge_0p9']}")
    for r in m["e_info_posthoc"]["per_target"]:
        out.append(f"(e) post-hoc info, not gated: target {tuple(r['target'])} px within ~1 m of the ray={r['px']} share alpha<=0.1 = {r['share_alpha_le_0p1']}")
    out.append(f"RESULT {'PASS' if m['ok'] else 'FAIL'}")
    return out


def public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def make_sheet(V: dict, m_head: dict, m_nofade: dict, path: Path) -> None:
    import cv2
    from rv_review_sheet import compose_sheet  # copied unchanged from gvd/rv-review-sheet @ 744eacd
    cone, ceil = m_head["_cone"], m_head["_ceil"]
    N, Hh, B = V["N"]["rgb"], V["H"]["rgb"], V["B"]["rgb"]
    ov = N.copy()
    edge = cone & ~cv2.erode(cone.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ov[edge] = (255, 40, 40)
    a = np.clip(np.nan_to_num(m_head["_alpha"], nan=0.0), 0, 1)
    amap = np.zeros(N.shape, np.uint8)
    amap[ceil] = (np.stack([a[ceil]] * 3, axis=-1) * 255).astype(np.uint8)
    amap[ceil & cone] = np.clip(amap[ceil & cone].astype(np.int32) * np.array([0.4, 1.0, 0.4]) + np.array([0, 40, 0]), 0, 255).astype(np.uint8)
    foot = [f"cone = camera->target half angle {CONE_HALF_ANGLE_DEG} deg (red outline on N); alpha map: ceiling px, grey = effective alpha (white 1 = solid)",
            f"#344 head: (a) {'PASS' if m_head['a']['ok'] else 'FAIL'} (b) {'PASS' if m_head['b']['ok'] else 'FAIL'} (c) {'PASS' if m_head['c']['ok'] else 'FAIL'}"
            f"   no-fade control: (a) {'PASS' if m_nofade['a']['ok'] else 'FAIL'} (b) {'PASS' if m_nofade['b']['ok'] else 'FAIL'} (c) {'PASS' if m_nofade['c']['ok'] else 'FAIL'}"]
    sheet = compose_sheet([("N: no fade (opaque ceiling) + cone", ov), ("#344 render_far(fade=True) + memory", Hh),
                           ("B: ceiling removed (blend background)", B), ("effective alpha of #344 on ceiling px", amap)],
                          "synthetic tunnel, chase far preset, review-sheet composite (fresh + memory)", foot)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=VARIANTS, default="head")
    ap.add_argument("--out", type=Path, default=None, help="write result.json (+ sheet with --sheet) here")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args(argv)
    ticks = build_ticks()
    V = make_variants(ticks)
    m = measure(V["N"], V["B"], V["NW"], V["NS"], control(V, a.variant))
    for line in report_lines(a.variant, m):
        print(line)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"result_{a.variant}.json").write_text(json.dumps(public(m), indent=1))
        if a.sheet:
            m_head = measure(V["N"], V["B"], V["NW"], V["NS"], V["H"])
            m_nf = measure(V["N"], V["B"], V["NW"], V["NS"], V["N"])
            make_sheet(V, m_head, m_nf, a.out / "sheet_tunnel_nofade_vs_head.png")
            print(f"sheet -> {a.out / 'sheet_tunnel_nofade_vs_head.png'}")
    print(f"renders {V['wall_s']} s")
    return 0 if m["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
