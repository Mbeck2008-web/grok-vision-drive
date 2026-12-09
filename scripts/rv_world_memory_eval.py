#!/usr/bin/env python3
"""Offline metric harness for the Reality View world memory (spec /workspace/shared-cache/gvd-rv-world-memory-spec.md).

Pure metric functions (unit-tested in scripts/test_rv_world_memory.py) + a CLI that replays one recorded clip
(GT sim depth/sem, offline only) through several memory configs in one pass and writes metrics + stills:

  (a) unseen fraction of the far-chase view: not fresh / <= 9 px hole / memory / sky, over all pixels;
  (b) held-out camera: one rig camera is dropped from fresh AND memory input (pass B); its view is rendered from the
      other cameras (+ memory) and compared to its raw frame on static, non-sky, non-ego pixels;
  (c) ghosts: renderable map voxels in a 0.25 m cell that held vehicle-labelled points at an earlier tick and none now;
  (d) ms per map update / memory render (peak RSS per mode comes from separate rv_far_preview.py runs).

  python3 scripts/rv_world_memory_eval.py --clip <clip> --out <dir> [--start 0 --end 277 --every 3 --heldout rear]
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.viz import rv_far_view as F  # noqa: E402
from python.viz import rv_world_memory as WM  # noqa: E402

GHOST_CELL_M = 0.25
_BITS = 21
_OFF = 1 << (_BITS - 1)


# ----------------------------------------------------------------------------- metric functions
def unseen_fraction(layers: dict) -> float:
    """Pixels covered by none of fresh / hole / memory / sky, over all pixels."""
    cov = np.asarray(layers["observed"], bool) | layers["hole"] | layers["memory"] | layers["sky"]
    return float((~cov).sum()) / float(cov.size)


def photometric(render_rgb, covered, raw_rgb, valid) -> dict:
    """Masked photometric comparison of a rendered view against the raw camera frame.

    ``valid`` = pixels that count (static, non-sky, non-ego). ``coverage`` = covered & valid over valid. ``mae`` (0-255,
    mean over RGB) and ``psnr_db`` over covered & valid pixels. ``mae_as_shown`` over all valid pixels with uncovered
    pixels shown as ``UNKNOWN_RGB`` (what the viewer sees).
    """
    v = np.asarray(valid, bool)
    cov = np.asarray(covered, bool) & v
    n_valid, n_cov = int(v.sum()), int(cov.sum())
    ren = np.asarray(render_rgb, np.float64)
    raw = np.asarray(raw_rgb, np.float64)
    out = {"n_valid": n_valid, "n_covered": n_cov, "coverage": (n_cov / n_valid) if n_valid else 0.0,
           "mae": None, "psnr_db": None, "mae_as_shown": None}
    if n_cov:
        diff = ren[cov] - raw[cov]
        out["mae"] = float(np.abs(diff).mean())
        mse = float((diff ** 2).mean())
        out["psnr_db"] = float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    if n_valid:
        shown = np.where(cov[..., None], ren, np.asarray(F.UNKNOWN_RGB, np.float64)[None, None, :])
        out["mae_as_shown"] = float(np.abs(shown[v] - raw[v]).mean())
    return out


def _cell_keys(p: np.ndarray, cell: float) -> np.ndarray:
    q = np.floor(np.asarray(p, np.float64) / cell).astype(np.int64) + _OFF
    q = np.clip(q, 0, (1 << _BITS) - 1)
    return (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]


class VehicleSweep:
    """Cells (world) that held vehicle-labelled points, per tick: the swept volume of every car seen so far."""

    def __init__(self, cell_m: float = GHOST_CELL_M):
        self.cell_m = float(cell_m)
        self._at: dict[int, np.ndarray] = {}
        self._before = np.empty(0, np.int64)
        self._before_tick = None

    def add(self, world_pts, tick: int) -> None:
        k = np.unique(_cell_keys(np.asarray(world_pts).reshape(-1, 3), self.cell_m)) if len(world_pts) else np.empty(0, np.int64)
        self._at[int(tick)] = k

    def _hist(self, now: int) -> np.ndarray:
        ks = [v for t, v in self._at.items() if t < now]
        return np.unique(np.concatenate(ks)) if ks else np.empty(0, np.int64)

    def ghosts(self, pos, labels, now: int, road_labels=frozenset()) -> np.ndarray:
        """True for map points in a cell a vehicle occupied before ``now`` but not at ``now`` (road-labelled excluded)."""
        p = np.asarray(pos, np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return np.zeros(0, bool)
        if self._before_tick != now:
            self._before, self._before_tick = self._hist(now), now
        k = _cell_keys(p, self.cell_m)
        g = np.isin(k, self._before) & ~np.isin(k, self._at.get(int(now), np.empty(0, np.int64)))
        if labels is not None and road_labels:
            g &= ~np.isin(np.asarray(labels), list(road_labels))
        return g


    def trails(self, pos, labels, t_conf, now: int, tick_t, road_labels=frozenset()) -> np.ndarray:
        """Ghosts whose last confirmation is at/after the first tick a vehicle was in their cell (``tick_t``: tick -> s).

        A voxel last confirmed before any vehicle reached its cell holds a pre-vehicle observation, so it is no trail.
        """
        g = self.ghosts(pos, labels, now, road_labels)
        if not g.any():
            return g
        k = _cell_keys(np.asarray(pos, np.float64).reshape(-1, 3)[g], self.cell_m)
        first = np.full(k.shape[0], np.inf)
        for tk in sorted(t for t in self._at if t < now):
            hit = np.isinf(first) & np.isin(k, self._at[tk])
            first[hit] = float(tick_t[tk])
        out = np.zeros_like(g)
        out[np.nonzero(g)[0]] = np.asarray(t_conf, np.float64).reshape(-1)[g] >= first
        return out

# ----------------------------------------------------------------------------- clip replay
CONFIGS = {  # name: (kind, kwargs)
    "off": (None, {}),
    "rolling": ("rolling", {}),
    "world": ("world", {"mask": True, "carve": True}),
    "naive": ("world", {"mask": False, "carve": False}),
    "carve_only": ("world", {"mask": False, "carve": True}),
    "mask_only": ("world", {"mask": True, "carve": False}),
    "world_newest": ("world", {"mask": True, "carve": True, "prefer": "newest"}),  # ablation of the update rule
}


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Mem:
    def __init__(self, name: str):
        kind, kw = CONFIGS[name]
        self.name, self.kind, self.kw = name, kind, kw
        self.m = None if kind is None else (F.WorldMemory() if kind == "rolling" else WM.WorldMap(prefer=kw.get("prefer", "sharpest")))
        self.update_ms: list[float] = []
        self.render_ms: list[float] = []

    def update(self, P, clip, i, cloud, views, veh_ids):
        if self.m is None:
            return
        t0 = time.perf_counter()
        t = float(clip.t[i])
        veh = np.isin(cloud.labels, list(veh_ids)) if veh_ids else None
        if self.kind == "rolling":
            if cloud.pts.shape[0]:
                self.m.add(clip.to_world(cloud.pts, i), cloud.cols, cloud.foot, t, vehicle=veh)
        else:
            if self.kw["carve"]:
                fresh = [(clip.source_pose(cid), depth, float(clip.cams[cid]["far_m"]))
                         for cid, (j, _rgb, depth) in sorted(views.items()) if j == i]
                self.m.carve_views(fresh, P.world_to_origin(clip, i), t)
            if cloud.pts.shape[0]:
                r0, t0w = P.world_to_origin(clip, i)
                self.m.add(clip.to_world(cloud.pts, i), cloud.cols, cloud.foot, t,
                           vehicle=veh if self.kw["mask"] else None, labels=cloud.labels, ego=-t0w @ r0)
        self.update_ms.append((time.perf_counter() - t0) * 1000.0)

    def layer(self, clip, i, cam, taken):
        """(memory fill mask, layer, map points (pos_w, labels or None)) for view ``cam`` at tick i."""
        if self.m is None or len(self.m) == 0:
            return np.zeros_like(taken), None, (np.empty((0, 3)), None)
        t0 = time.perf_counter()
        t = float(clip.t[i])
        if self.kind == "world":  # same layer as points() (check_view_points_cull_is_exact), visible subset only
            import rv_far_preview as P
            pos_w, rgb, foot, tc = self.m.view_points(t, cam, P.world_to_origin(clip, i), taken)
        else:
            pos_w, rgb, foot, tc = self.m.points(t)
        lay = F.render_memory(clip.to_origin(pos_w, i), rgb, foot, t - tc, cam, taken)
        fill = ~taken & lay.observed
        self.render_ms.append((time.perf_counter() - t0) * 1000.0)
        if self.kind == "world":  # the ghost metric scans the whole renderable map, not just the visible subset
            pos_w, labs = self.m.points(t)[0], self.m.labels(t)
        else:
            labs = None
        return fill, lay, (pos_w, labs)


def top_cam(width: int, height: int):
    from python.viz.reality_view_c import camera_from_angles
    return camera_from_angles("top", (0.0, -10.0, 90.0), 0.0, -89.9, 60.0, width, height, far_m=F.RV_FAR_UNBOUNDED_M)


def _paint(base_rgb, base_obs, fills):
    img = np.where(base_obs[..., None], base_rgb, np.zeros_like(base_rgb))
    for mask, lay in fills:
        if lay is not None:
            img[mask] = lay.rgb[mask]
    return img


def run(argv=None) -> dict:
    import cv2
    import rv_far_preview as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--every", type=int, default=3, help="chase metrics on every Nth tick (all ticks are ingested)")
    ap.add_argument("--warm", type=int, default=12, help="ticks ingested before metrics start (memory warm-up)")
    ap.add_argument("--heldout", default="rear")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--pass", dest="which", choices=("A", "B", "AB"), default="AB")
    ap.add_argument("--configs-a", default="off,rolling,world,naive,carve_only,mask_only")
    ap.add_argument("--configs-b", default="off,rolling,world")
    ap.add_argument("--stills", default="", help="ticks to save chase / top-down / held-out stills at")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clip = P.Clip(Path(a.clip))
    road = P.road_classes(clip.sem)
    lane_road = road | {clip.sem[n] for n in ("GRASS", "SIDEWALK", "MUD", "SAND") if n in clip.sem}
    veh_ids = frozenset(clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem)
    end = len(clip.rows) if a.end is None else min(a.end, len(clip.rows))
    chase = P.make_chase(a.width, a.height)
    top = top_cam(800, 800)
    stills = {int(s) for s in a.stills.split(",") if s.strip()}
    sky_model = F.SkyModel._fallback()  # colour irrelevant: only the sky MASK is used for (a)
    res: dict = {"clip": str(clip.dir), "start": a.start, "end": end, "every": a.every, "warm": a.warm,
                 "chase": [a.width, a.height], "heldout": a.heldout}

    if "A" in a.which:
        names = [n for n in a.configs_a.split(",") if n]
        mems = {n: Mem(n) for n in names}
        sweep = VehicleSweep()
        tick_t = {k: float(clip.t[k]) for k in range(len(clip.rows))}
        rows = []
        for i in range(a.start, end):
            views: dict = {}
            cloud, used = P.gather(clip, i, "all", road, cache=views)
            vpts = cloud.pts[np.isin(cloud.labels, list(veh_ids))] if veh_ids else np.empty((0, 3))
            sweep.add(clip.to_world(vpts, i) if len(vpts) else vpts, i)
            if i >= a.start + a.warm and ((i - a.start) % a.every == 0 or i in stills):
                sc = F.render_splats(cloud.pts, cloud.cols, cloud.foot, chase, labels=cloud.labels)
                obs = sc.observed
                _, hole = P.small_hole_fill(sc.rgb, obs)
                taken = obs | hole
                row = {"i": i, "t_s": round(float(clip.t[i] - clip.t[0]), 3), "cams": len(used), "points": int(cloud.pts.shape[0])}
                save = i in stills
                for n, mm in mems.items():
                    fill, lay, (pos_w, labs) = mm.layer(clip, i, chase, taken)
                    _, skym = F.sky_fill(sc.rgb, taken | fill, chase, sky_model)
                    u = unseen_fraction({"observed": obs, "hole": hole, "memory": fill, "sky": skym})
                    r = {"unseen": round(u, 5), "memory_px": int(fill.sum()), "voxels": 0 if mm.m is None else len(mm.m)}
                    if lay is not None and lay.label is not None:  # memory pixels only a > 10 s memory can supply
                        r["memory_px_older_10s"] = int((fill & (lay.label > 10000)).sum())
                    if mm.m is not None and pos_w.shape[0]:
                        g_loc = sweep.ghosts(pos_w, None, i)
                        r["ghost_voxels_loc"] = int(g_loc.sum())
                        if labs is not None:
                            g = sweep.ghosts(pos_w, labs, i, road_labels=lane_road)
                            r["ghost_voxels"] = int(g.sum())
                            t = float(clip.t[i])
                            pw, rgb, foot, tc = mm.m.points(t)
                            if g.any():
                                gl = F.render_memory(clip.to_origin(pw[g], i), rgb[g], foot[g], t - tc[g], chase, taken)
                                r["ghost_px"] = int((gl.observed & fill).sum())
                            else:
                                r["ghost_px"] = 0
                            tr = sweep.trails(pw, labs, tc, i, tick_t, road_labels=lane_road)
                            r["trail_voxels"] = int(tr.sum())
                            if tr.any():
                                tl = F.render_memory(clip.to_origin(pw[tr], i), rgb[tr], foot[tr], t - tc[tr], chase, taken)
                                r["trail_px"] = int((tl.observed & fill).sum())
                            else:
                                r["trail_px"] = 0
                        if isinstance(mm.m, WM.WorldMap):
                            r["map_mb"] = round(mm.m.nbytes / 1e6, 1)
                            r["carved_total"] = mm.m.carved_total
                            r["evicted_total"] = mm.m.evicted_total
                    row[n] = r
                    if save:
                        img = _paint(sc.rgb, taken, [(fill, lay)])
                        cv2.imwrite(str(out / f"chase_{n}_tick{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                        st = F.render_splats(cloud.pts, cloud.cols, cloud.foot, top)
                        tf, tl, _ = mm.layer(clip, i, top, st.observed)
                        timg = _paint(st.rgb, st.observed, [(tf, tl)])
                        cv2.imwrite(str(out / f"top_{n}_tick{i:04d}.png"), cv2.cvtColor(timg, cv2.COLOR_RGB2BGR))
                        row[n]["top_unseen"] = round(float((~(st.observed | tf)).mean()), 5)
                row["rss_mb"] = round(_peak_rss_mb(), 1)
                rows.append(row)
                print(json.dumps(row), flush=True)
            for mm in mems.values():
                mm.update(P, clip, i, cloud, views, veh_ids)
        res["A"] = {"rows": rows, "timing": {n: {"update_ms_median": _med(m.update_ms), "update_ms_p95": _pct(m.update_ms, 95),
                                                   "render_ms_median": _med(m.render_ms)} for n, m in mems.items()},
                    "peak_rss_mb": round(_peak_rss_mb(), 1)}

    if "B" in a.which:
        names = [n for n in a.configs_b.split(",") if n]
        mems = {n: Mem(n) for n in names}
        keep = tuple(c for c in P.RIG if c != a.heldout)
        hcam = clip.source_pose(a.heldout)
        sky = clip.sem.get("SKY", -999)
        rows = []
        for i in range(a.start, end):
            views = {}
            cloud, used = P.gather(clip, i, "all", road, cache=views, cams=keep)
            if i >= a.start + a.warm and i in clip.avail[a.heldout]:
                raw = cv2.cvtColor(cv2.imread(str(clip.frame_file(a.heldout, i)), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                dep = F.recorded_depth_to_m(cv2.imread(str(clip.frame_file(a.heldout, i, "_depth")), cv2.IMREAD_UNCHANGED),
                                            clip.cams[a.heldout]["far_m"])
                sem = cv2.imread(str(clip.frame_file(a.heldout, i, "_sem")), cv2.IMREAD_UNCHANGED)
                valid = np.isfinite(dep) & (dep > 0) & (sem != sky) & ~np.isin(sem, list(veh_ids))
                # not the ego's own body (same box the far view cuts)
                pv = F.SourceFrame(cam=hcam, rgb=raw, depth_m=dep, keep_mask=valid)
                pts, _, _ = F.unproject_unbounded(pv)
                vv = np.zeros(valid.shape, bool)
                ys, xs = np.nonzero(valid)
                vv[ys, xs] = F.outside_ego_body(pts)
                valid = vv
                sc = F.render_splats(cloud.pts, cloud.cols, cloud.foot, hcam)
                row = {"i": i, "t_s": round(float(clip.t[i] - clip.t[0]), 3), "n_valid": int(valid.sum())}
                save = bool(stills) and (i == min((k for k in clip.avail[a.heldout] if k >= min(stills)), default=-1))
                panels = [raw.copy()]
                for n, mm in mems.items():
                    fill, lay, _ = mm.layer(clip, i, hcam, sc.observed)
                    ren = sc.rgb.copy()
                    if lay is not None:
                        ren[fill] = lay.rgb[fill]
                    cov = sc.observed | fill
                    r = photometric(ren, cov, raw, valid)
                    r["mem_only"] = photometric(ren, fill, raw, valid) if fill.any() else None
                    row[n] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "mem_only"}
                    if r["mem_only"]:
                        row[n]["mem_only_mae"] = round(r["mem_only"]["mae"], 3) if r["mem_only"]["mae"] is not None else None
                        row[n]["mem_only_px"] = r["mem_only"]["n_covered"]
                    shown = np.where(cov[..., None], ren, np.asarray(F.UNKNOWN_RGB, np.uint8))
                    cv2.putText(shown, f"{n}: cov {r['coverage']:.3f} mae {r['mae'] or 0:.1f}", (8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                    panels.append(shown)
                if save:
                    cv2.putText(panels[0], f"RAW {a.heldout} tick {i} (not fed in)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2, cv2.LINE_AA)
                    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4] if len(panels) >= 4 else panels[2:] + [panels[0] * 0])])
                    cv2.imwrite(str(out / f"heldout_{a.heldout}_tick{i:04d}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                rows.append(row)
                print(json.dumps(row), flush=True)
            for mm in mems.values():
                mm.update(P, clip, i, cloud, views, veh_ids)
        res["B"] = {"rows": rows, "peak_rss_mb": round(_peak_rss_mb(), 1)}
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    return res


def _med(x):
    return round(float(np.median(x)), 1) if x else None


def _pct(x, q):
    return round(float(np.percentile(x, q)), 1) if x else None


if __name__ == "__main__":
    run()
