"""Reality View world-anchored memory map (offline CPU, opt-in ``--memory-mode world``).

Spec/AC: /workspace/shared-cache/gvd-rv-world-memory-spec.md. Independent first-principles design (no third-party code).

One record per 0.10 m WORLD voxel (recorded ego pose maps ego <-> world, so the map stays put while the car moves):
  * sharpest / nearest observation wins: a voxel's point + colour come from the source pixel with the smallest footprint
    (m/px); every observation of a voxel confirms it, but replaces it only if at least as sharp, or if the stored one has
    decayed below ``WM_CONF_REFRESH``;
  * confidence decay: ``conf = exp(-(t - t_confirmed) / tau)``; below ``WM_CONF_MIN`` a voxel is neither returned nor kept;
  * movers excluded: vehicle-labelled points and everything within the ``WM_MOVER_MARGIN_M`` cell neighbourhood of one are
    never stored;
  * free-space carve: a voxel that a camera saw *through* (its depth clearly in front of what the camera observed on that
    pixel, 3x3 min-filtered) is deleted; a voxel merely hidden behind a nearer surface is kept (that is what memory is for);
  * hard cap ``WM_MAX_VOXELS`` x ``WM_BYTES_PER_VOXEL`` (288 MB): farthest from the ego evicted first (no ego known:
    lowest confidence first), ties -> older, then blurrier.

Rendering reuses ``rv_far_view.render_memory`` (``points()`` has the same shape as ``WorldMemory.points``).
NumPy + stdlib only; no GT reads (the caller passes arrays); offline / test processes only, nothing live.
"""
from __future__ import annotations

import math

import numpy as np

from python.viz.reality_view_c import CameraPose

WM_VOXEL_M: float = 0.10
WM_MAX_VOXELS: int = 8_000_000
# key int64 8 + point float32x3 12 + rgb uint8x3 3 + label uint8 1 + footprint float32 4 + confirmed-time float64 8
WM_BYTES_PER_VOXEL: int = 36
WM_CONF_TAU_S: float = 30.0
WM_CONF_MIN: float = 0.2  # -> a voxel lives tau * ln(5) = 48.3 s without being seen again
WM_CONF_REFRESH: float = 0.5  # below this a blurrier fresh view may replace the stored colour
WM_MOVER_MARGIN_M: float = 0.5
WM_CARVE_REL: float = 0.05
WM_CARVE_ABS_M: float = 0.3
WM_CARVE_ANG_RAD: float = 0.010  # angular tolerance of the carve: min-filter radius = ceil(ang * focal) px, >= 1 (3x3).
# Measured on clip_008: recorded-pose inconsistency between ticks is ~0.1 m / ~7 mrad, which on grazing road at 20 m moves
# the observed depth by ~10 %; a depth-only tolerance carved real road. The window makes the test "in front of every surface
# within +-10 mrad of the ray", so pose jitter never carves a static surface, while a vacated mover still is.
WM_EVICT_SLACK: float = 0.05  # distance eviction drops to 95 % of the cap, so it runs every few ticks, not every tick
WM_RENDER_DILATE_PX: int = 8  # = rv_far_view.MEMORY_DILATE_PX (checked by the tests)
WM_CULL_MARGIN_PX: int = 4  # view_points cull margin; float32 error of the composed transform is < 2 px at z = near
WM_PREFER: tuple[str, ...] = ("sharpest", "newest")  # "newest" exists only as an evaluation ablation
WM_LABEL_NONE: int = 255

_BITS = 21
_OFF = 1 << (_BITS - 1)
_SHIFT_KEYS = np.array([(a << (2 * _BITS)) + (b << _BITS) + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)],
                       np.int64)  # packed 27-cell neighbourhood offsets


def _cells(p: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    q = np.floor(p / size).astype(np.int64) + _OFF
    ok = np.all((q >= 0) & (q < (1 << _BITS)), axis=1)
    return q, ok


def _pack(q: np.ndarray) -> np.ndarray:
    return (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]


def carve_radius_px(cam: CameraPose, ang_rad: float = WM_CARVE_ANG_RAD) -> int:
    return max(1, int(math.ceil(float(ang_rad) * max(float(cam.fx), float(cam.fy)))))


def min_filter(depth: np.ndarray, r: int = 1) -> np.ndarray:
    """Planar depth with no-return (NaN / <= 0) as +inf, min over a (2r+1)^2 window (edges padded with +inf; separable)."""
    d = np.asarray(depth, np.float32).copy()
    with np.errstate(invalid="ignore"):
        d[~np.isfinite(d) | (d <= 0)] = np.inf
    if r <= 0:
        return d
    h, w = d.shape
    pad = np.pad(d, ((r, r), (0, 0)), constant_values=np.inf)
    col = pad[0:h].copy()
    for k in range(1, 2 * r + 1):
        np.minimum(col, pad[k:k + h], out=col)
    pad = np.pad(col, ((0, 0), (r, r)), constant_values=np.inf)
    out = pad[:, 0:w].copy()
    for k in range(1, 2 * r + 1):
        np.minimum(out, pad[:, k:k + w], out=out)
    return out


def _dilate_bool(mask: np.ndarray, r: int) -> np.ndarray:
    """Square (2r+1)^2 dilation of a boolean image (separable, edges not wrapped)."""
    m = np.asarray(mask, bool)
    if r <= 0:
        return m.copy()
    h, w = m.shape
    pad = np.pad(m, ((r, r), (0, 0)))
    rows = pad[0:h].copy()
    for k in range(1, 2 * r + 1):
        rows |= pad[k:k + h]
    pad = np.pad(rows, ((0, 0), (r, r)))
    out = pad[:, 0:w].copy()
    for k in range(1, 2 * r + 1):
        out |= pad[:, k:k + w]
    return out


class WorldMap:
    """World-anchored voxel map with sharpest-wins update, confidence decay, mover exclusion, carve and a RAM cap."""

    def __init__(self, voxel_m: float = WM_VOXEL_M, max_voxels: int = WM_MAX_VOXELS, tau_s: float = WM_CONF_TAU_S,
                 conf_min: float = WM_CONF_MIN, conf_refresh: float = WM_CONF_REFRESH,
                 mover_margin_m: float = WM_MOVER_MARGIN_M, prefer: str = "sharpest"):
        if not (voxel_m > 0 and max_voxels > 0 and tau_s > 0 and 0 < conf_min < conf_refresh <= 1 and mover_margin_m > 0):
            raise ValueError("bad world-map parameters")
        if prefer not in WM_PREFER:
            raise ValueError(f"prefer must be one of {WM_PREFER}")
        self.prefer = prefer
        self.voxel_m, self.max_voxels, self.tau_s = float(voxel_m), int(max_voxels), float(tau_s)
        self.conf_min, self.conf_refresh, self.mover_margin_m = float(conf_min), float(conf_refresh), float(mover_margin_m)
        self.max_age_s = self.tau_s * math.log(1.0 / self.conf_min)
        self._keys = np.empty(0, np.int64)  # sorted ascending (invariant)
        self._pos = np.empty((0, 3), np.float32)
        self._rgb = np.empty((0, 3), np.uint8)
        self._lab = np.empty(0, np.uint8)
        self._foot = np.empty(0, np.float32)
        self._tc = np.empty(0, np.float64)
        self.carved_total = 0
        self.evicted_total = 0
        self.skipped_nonfinite_ts = 0  # frames skipped because t_s was NaN / +-inf
        self.ego: np.ndarray | None = None  # latest ego position (world), from add(ego=) or carve_views(world_to_origin)

    # ------------------------------------------------------------------ state
    def _arrays(self):
        return (self._keys, self._pos, self._rgb, self._lab, self._foot, self._tc)

    def _set(self, arrs) -> None:
        self._keys, self._pos, self._rgb, self._lab, self._foot, self._tc = arrs

    def _keep(self, mask: np.ndarray) -> None:
        self._set(tuple(a[mask] for a in self._arrays()))

    def __len__(self) -> int:
        return int(self._keys.shape[0])

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self._arrays()))

    def confidence(self, t_now: float) -> np.ndarray:
        return np.exp(-(float(t_now) - self._tc) / self.tau_s).astype(np.float32)

    def _alive(self, t_now: float) -> np.ndarray:
        return np.exp(-(float(t_now) - self._tc) / self.tau_s) >= self.conf_min

    # ------------------------------------------------------------------ update
    def _mover_free(self, pp: np.ndarray, good: np.ndarray, veh: np.ndarray) -> np.ndarray:
        """``good`` minus vehicle points and every point in the 27-cell margin neighbourhood of one."""
        good = good & ~veh
        vsel = veh & np.all(np.isfinite(pp), axis=1)
        if not vsel.any():
            return good
        vq, vok = _cells(pp[vsel], self.mover_margin_m)
        vq = vq[vok & np.all((vq >= 1) & (vq < (1 << _BITS) - 1), axis=1)]  # interior cells: packed +-1 never carries
        if vq.shape[0] == 0:
            return good
        near = np.unique((np.unique(_pack(vq))[:, None] + _SHIFT_KEYS[None, :]).reshape(-1))
        cq, cok = _cells(pp, self.mover_margin_m)
        return good & ~(cok & np.isin(_pack(np.where(cok[:, None], cq, 0)), near))

    def add(self, world_pts, rgb, foot, t_s: float, vehicle=None, labels=None, ego=None) -> int:
        """Ingest points seen at ``t_s`` (world frame). Returns how many survived the mover filter (before voxel merge).

        A non-finite ``t_s`` (NaN / +-inf) skips the frame: returns 0, store untouched (the decay prune would otherwise
        drop everything), ``skipped_nonfinite_ts`` += 1.
        """
        if not math.isfinite(float(t_s)):
            self.skipped_nonfinite_ts += 1
            return 0
        self._set_ego(ego)
        p = np.asarray(world_pts, np.float64).reshape(-1, 3)
        c = np.asarray(rgb, np.uint8).reshape(-1, 3)
        f = np.asarray(foot, np.float64).reshape(-1)
        n = p.shape[0]
        if not (c.shape[0] == n and f.shape[0] == n):
            raise ValueError("points / colours / footprints disagree")
        lab = (np.full(n, WM_LABEL_NONE, np.uint8) if labels is None
               else np.clip(np.asarray(labels).reshape(-1), 0, WM_LABEL_NONE).astype(np.uint8))
        veh = np.zeros(n, bool) if vehicle is None else np.asarray(vehicle, bool).reshape(-1)
        if lab.shape[0] != n or veh.shape[0] != n:
            raise ValueError("labels / vehicle mask disagree with points")
        t = float(t_s)
        good = np.all(np.isfinite(p), axis=1) & np.isfinite(f) & (f > 0)
        pp = np.where(good[:, None], p, 0.0)
        q, ok = _cells(pp, self.voxel_m)
        good &= ok
        good = self._mover_free(pp, good, veh)
        n_keep = int(good.sum())
        if n_keep:
            idx = np.nonzero(good)[0]
            keys = _pack(q[idx])
            # sharpest per voxel inside the batch (tie -> later point): stable sort by key keeps index order inside a group
            order = np.argsort(keys, kind="stable")
            ks = keys[order]
            fs = f[idx[order]]
            start = np.ones(ks.shape[0], bool)
            start[1:] = ks[1:] != ks[:-1]
            gid = np.cumsum(start) - 1
            gmin = np.minimum.reduceat(fs, np.nonzero(start)[0])
            cand = np.nonzero((fs == gmin[gid]) | (self.prefer == "newest"))[0]  # minima, in index order per group
            last = np.ones(cand.shape[0], bool)
            last[:-1] = gid[cand[1:]] != gid[cand[:-1]]
            pick = cand[last]
            win = idx[order[pick]]
            nk = ks[pick]
            nf = f[win].astype(np.float32)
            at = np.searchsorted(self._keys, nk)
            hit = at < self._keys.shape[0]
            hit[hit] = self._keys[at[hit]] == nk[hit]
            hi = at[hit]
            if hi.size:
                old_conf = np.exp(-(t - self._tc[hi]) / self.tau_s)
                rep = (nf[hit] <= self._foot[hi]) | (old_conf < self.conf_refresh) | (self.prefer == "newest")
                ri, wi = hi[rep], win[hit][rep]
                self._pos[ri] = p[wi].astype(np.float32)
                self._rgb[ri] = c[wi]
                self._lab[ri] = lab[wi]
                self._foot[ri] = nf[hit][rep]
                self._tc[hi] = t  # every observation confirms
            miss = ~hit
            if miss.any():
                wm, am = win[miss], at[miss]
                self._set((
                    np.insert(self._keys, am, nk[miss]),
                    np.insert(self._pos, am, p[wm].astype(np.float32), axis=0),
                    np.insert(self._rgb, am, c[wm], axis=0),
                    np.insert(self._lab, am, lab[wm]),
                    np.insert(self._foot, am, nf[miss]),
                    np.insert(self._tc, am, np.full(wm.shape[0], t)),
                ))
        self.prune(t)
        return n_keep

    def prune(self, t_now: float) -> None:
        """Drop voxels below ``conf_min``; over the cap evict lowest confidence first (tie -> blurrier first)."""
        if not math.isfinite(float(t_now)):  # NaN / +-inf: decay is undefined -> would wipe the store
            self.skipped_nonfinite_ts += 1
            return
        n = len(self)
        if n == 0:
            return
        t = float(t_now)
        all_alive = bool(math.exp(-(t - float(self._tc.min())) / self.tau_s) >= self.conf_min)  # exp is monotone in tc
        alive = None if all_alive else self._alive(t)
        n_alive = n if alive is None else int(alive.sum())
        if n_alive > self.max_voxels:
            # distance eviction runs in batches down to (1 - slack) x cap, so the O(N) selection is amortised over ticks
            target = self.max_voxels if self.ego is None else max(1, int(self.max_voxels * (1.0 - WM_EVICT_SLACK)))
            keep = self._keep_mask(target, alive)
            self.evicted_total += n_alive - target
            self._keep(keep)
        elif alive is not None:
            self._keep(alive)

    def _set_ego(self, ego) -> None:
        if ego is not None:
            e = np.asarray(ego, np.float64).reshape(3)
            if np.all(np.isfinite(e)):
                self.ego = e

    def _keep_mask(self, n_keep: int, alive: np.ndarray | None = None) -> np.ndarray:
        """The ``n_keep`` voxels to keep, O(N) (argpartition, exact order only on the boundary group).

        With an ego known: nearest to the ego first (squared distance, float32), tie -> newer, then sharper. Far voxels are
        the least useful to every view and the ones no carve reaches, so they go first; near history survives the cap.
        Without an ego: newest confirmation first, tie -> sharper (lowest confidence evicted first).
        """
        if self.ego is not None:
            d = self._pos - self.ego.astype(np.float32)
            prim = np.einsum("ij,ij->i", d, d)
        else:
            prim = -self._tc
        if alive is not None:  # decayed voxels go regardless
            prim = np.where(alive, prim, np.inf)
        part = np.argpartition(prim, n_keep - 1)
        thr = prim[part[n_keep - 1]]
        keep = prim < thr
        need = n_keep - int(keep.sum())
        tie = np.nonzero(prim == thr)[0]
        if need > 0 and tie.size:
            sec = (np.lexsort((self._foot[tie], -self._tc[tie])) if self.ego is not None
                   else np.argsort(self._foot[tie], kind="stable"))
            keep[tie[sec[:need]]] = True
        return keep

    def carve(self, cam: CameraPose, depth_m: np.ndarray, world_to_origin=None, t_s: float | None = None,
              no_return_m: float | None = None) -> int:
        """Single-camera carve (see ``carve_views``)."""
        return self.carve_views([(cam, depth_m, no_return_m)], world_to_origin, t_s)

    def carve_views(self, views, world_to_origin=None, t_s: float | None = None) -> int:
        """Delete voxels the camera saw through. ``world_to_origin`` = (R, t): origin = world @ R.T + t (None = identity).

        ``views`` = [(cam, planar depth, no_return_m)], every ``cam`` in that origin frame. A no-return pixel (NaN) is free
        space only up to the sensor range ``no_return_m`` (None = unbounded): a 100 m camera says nothing about a voxel at
        150 m. All cameras are projected with one matrix product per chunk (world -> each camera, float64 composed,
        applied in float32: ~1e-4 m at 1 km, far below the 0.3 m tolerance).
        """
        r0, t0 = (np.eye(3), np.zeros(3)) if world_to_origin is None else world_to_origin
        r0, t0 = np.asarray(r0, np.float64), np.asarray(t0, np.float64)
        if world_to_origin is not None:
            self._set_ego(-t0 @ r0)  # origin = world @ R.T + t  ->  the origin (ego) in world
        if len(self) == 0 or not views:
            return 0
        mats, offs, prep = [], [], []
        for cam, depth_m, no_return_m in views:
            d = min_filter(depth_m, carve_radius_px(cam))
            if no_return_m is not None:
                d = np.minimum(d, np.float32(no_return_m))
            if d.shape != (int(cam.height), int(cam.width)):
                raise ValueError("depth / camera size mismatch")
            rot = np.asarray(cam.rotation_matrix(), np.float64)
            mats.append(rot @ r0)  # camera = R_c (R_0 p + t_0 - c)
            offs.append(rot @ (t0 - np.asarray(cam.pos, np.float64)))
            prep.append((cam, d))
        m_all = np.concatenate(mats, 0).T.astype(np.float32)  # (3, 3K)
        o_all = np.concatenate(offs).astype(np.float32)
        dead = np.zeros(len(self), bool)
        chunk = 1 << 20
        for s0 in range(0, len(self), chunk):
            cc = self._pos[s0:s0 + chunk] @ m_all + o_all  # (n, 3K) float32
            for k, (cam, d) in enumerate(prep):
                z = cc[:, 3 * k + 2]
                sel = np.nonzero(z > np.float32(cam.near_m))[0]
                if sel.size == 0:
                    continue
                zs = z[sel]
                u = np.floor(np.float32(cam.cx) + np.float32(cam.fx) * cc[sel, 3 * k] / zs)
                v = np.floor(np.float32(cam.cy) - np.float32(cam.fy) * cc[sel, 3 * k + 1] / zs)
                h, w = d.shape
                inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                sel, zs = sel[inside], zs[inside]
                if sel.size == 0:
                    continue
                dv = d[v[inside].astype(np.int64), u[inside].astype(np.int64)]
                dead[s0 + sel[zs < dv * np.float32(1.0 - WM_CARVE_REL) - np.float32(WM_CARVE_ABS_M)]] = True
        n = int(dead.sum())
        if n:
            self._keep(~dead)
            self.carved_total += n
        return n

    # ------------------------------------------------------------------ read
    def points(self, t_now: float | None = None):
        """``(world positions (N, 3) float64, rgb uint8, footprint m, last-confirmed time s)``; with ``t_now`` only conf >= min."""
        if t_now is None:
            return self._pos.astype(np.float64), self._rgb, self._foot, self._tc
        k = self._alive(t_now)
        return self._pos[k].astype(np.float64), self._rgb[k], self._foot[k], self._tc[k]

    def view_points(self, t_now: float, cam: CameraPose, world_to_origin, observed: np.ndarray,
                    dilate_px: int = WM_RENDER_DILATE_PX, margin_px: int = WM_CULL_MARGIN_PX):
        """Like ``points(t_now)``, but only voxels ``render_memory(.., cam, observed)`` could draw.

        float32 cull before any float64 copy: in front of the near plane (minus 1 cm), inside the image grown by
        ``margin_px`` and within ``dilate_px + margin_px`` of an unobserved pixel. Margins cover the float32 rounding of the
        composed world -> camera transform (centred on the ego; ~1e-4 m), so the rendered layer is bit-identical
        (``check_view_points_cull_is_exact``); time and RSS then scale with what is visible, not with the map.
        """
        t = float(t_now)
        n = len(self)
        empty = (np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty(0, np.float32), np.empty(0))
        if n == 0 or not math.isfinite(t):
            return empty
        r0, t0 = (np.eye(3), np.zeros(3)) if world_to_origin is None else world_to_origin
        rc = np.asarray(cam.rotation_matrix(), np.float64)
        m64 = rc @ np.asarray(r0, np.float64)  # camera = world @ m64.T + o64
        o64 = (np.asarray(t0, np.float64) - np.asarray(cam.pos, np.float64)) @ rc.T
        ctr = (self.ego if self.ego is not None else np.zeros(3)).astype(np.float32)
        mt = m64.T.astype(np.float32)
        oc = (o64 + ctr.astype(np.float64) @ m64.T).astype(np.float32)
        h, w = int(cam.height), int(cam.width)
        f32 = np.float32
        mask = _dilate_bool(~np.asarray(observed, bool), int(dilate_px) + int(margin_px))
        mg = f32(margin_px)
        keep = np.zeros(n, bool)
        chunk = 1 << 20
        all_alive = bool(math.exp(-(t - float(self._tc.min())) / self.tau_s) >= self.conf_min)
        alive = None if all_alive else self._alive(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s0 in range(0, n, chunk):
                cc = (self._pos[s0:s0 + chunk] - ctr) @ mt + oc
                z = cc[:, 2]
                ok = (z > f32(cam.near_m) - f32(0.01)) & (z <= f32(cam.far_m) * f32(1.000001))
                u = np.floor(f32(cam.cx) + f32(cam.fx) * cc[:, 0] / z)
                v = np.floor(f32(cam.cy) - f32(cam.fy) * cc[:, 1] / z)
                ok &= (u >= -mg) & (u < w + mg) & (v >= -mg) & (v < h + mg)
                ui = np.clip(np.where(ok, u, 0), 0, w - 1).astype(np.int64)
                vi = np.clip(np.where(ok, v, 0), 0, h - 1).astype(np.int64)
                ok &= mask[vi, ui]
                keep[s0:s0 + chunk] = ok
        if alive is not None:
            keep &= alive
        k = np.nonzero(keep)[0]
        return self._pos[k].astype(np.float64), self._rgb[k], self._foot[k], self._tc[k]

    def labels(self, t_now: float | None = None) -> np.ndarray:
        return self._lab if t_now is None else self._lab[self._alive(t_now)]
