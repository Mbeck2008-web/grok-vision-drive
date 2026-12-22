#!/usr/bin/env python3
"""Reality View review sheet: ONE image per tick to cross-check RV stills before a human sees them.

Tiles: chase RV (with the A/B black-pixel mask overlaid in two colours), front cam, top-down view, plus the
A / B pixel counts and % stamped on. Works on ANY RV head: point ``--rv-root`` at a checkout/worktree of the head
(never modified, no bytecode written) or ``--rv-ref`` at a git ref (exported with ``git archive`` into a temp dir).

    python scripts/rv_review_sheet.py --rv-root /path/to/rv_head --clip clip015 --ticks 60,110 --out /tmp/sheets
    python scripts/rv_review_sheet.py --rv-ref origin/gvd/rv-far-depth --clip c017 --ticks 130 --out /tmp/sheets

Definitions (kept exactly from the Redesigner dropped-pixel audit, shared-cache/handoffs/redesigner_rv_dropped_audit_9444f4a.md):
  frame    the 960x540 far chase render of the head's own eval path, plus the rolling memory layer (WorldMemory, 10 s
           window, composited like rv_far_preview.render_tick: render_memory + fill_unobserved)
  black    pixel that neither the fresh splat render nor the memory layer drew (NOT a colour test)
  covered  a raw front-cam splat (recorded return at true depth, plus non-sky no-return pixels at the head's far cap,
           raw footprint, no drop stages) touches the pixel, any tick in the 10 s window or the tick itself
  A        black and not covered and no camera sky pixel's ray sees it  -> never seen
  B        black and (covered, or a camera sky pixel sees its ray)       -> seen but dropped (sky-seen-not-drawn is in B)
Not on the sheet: retex, small-hole fill, sky fill, shadow (they invent colour; they are not observation).

The A/B classifier (``classify_ab``, ``sky_seen_rays``) and the drawing helpers are pure numpy/cv2 and import without any
RV head. Only ``measure_tick`` loads the head, and only the heads that ship ``scripts/rv_far_depth_eval.py`` (the #344
far-depth eval harness: front cams narrow/main/wide, head-ceiling depth from recorded sim depth = EVAL ONLY, no trained net).
Clips known to that harness: clip015 (/workspace/rv-preview/v2src), c017 / c008 / c026 (/data/gvd_iqu45_copy/...).
Memory: one process, ~4-5 GB peak per tick; ~3 min per tick on the box (CPU only).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402

A_RGB = (0, 120, 255)    # never seen: blue
B_RGB = (255, 0, 128)    # seen but dropped: magenta
DIM = 0.45               # drawn pixels are dimmed under the overlay (the audit's overlay_on_render)
WINDOW_S_NAME = "MEMORY_MAX_AGE_S"
TILE_W, TILE_H = 960, 540

# Shred / streak metric: the rule is pre-registered in scratch/reviewsheet/shred_preregistration.md and was fixed before
# it was run on any real frame. Do not tune these toward results; report a bad metric as bad.
#   jump(a, b)  = |Da - Db| > max(SHRED_X_ABS_M, SHRED_X_REL * min(Da, Db))
#   arm S       = pixel differs with the SAME sign (nearer than both / farther than both) from its left AND right neighbours,
#                 or from its up AND down neighbours (a spike)
#   arm W       = >= SHRED_WIN_JUMPS jumps between consecutive valid pixels in the 1 x SHRED_WIN row window or the
#                 SHRED_WIN x 1 column window centred on the pixel (alternation); flags the centre pixel
#   valid       = drawn (fresh or memory) with finite depth in (0, SHRED_MAX_DEPTH_M); sky dome / inpaint excluded
SHRED_X_ABS_M = 1.0
SHRED_X_REL = 0.10
SHRED_WIN = 9
SHRED_WIN_JUMPS = 3
SHRED_MAX_DEPTH_M = 800.0
SHRED_RGB = (255, 200, 0)  # third mask colour: yellow

# Block-mosaic measure (>4 px piecewise-constant depth tiles): pre-registered in scratch/reviewsheet/mosaic_preregistration.md,
# fixed before it was run on any real frame. Do not tune toward results.
#   block    = maximal run of consecutive valid pixels along a row / column with no jump inside (jump = the shred rule) and a jump
#              to a valid pixel on BOTH ends;  MOSAIC_MIN_W <= width <= MOSAIC_MAX_W
#   flat     = (max - min) inside the block <= max(MOSAIC_FLAT_ABS_M, MOSAIC_FLAT_FRAC * median(|D_outside_left - median|, |D_outside_right - median|))
#   mosaic   = pixels of row-blocks or column-blocks; statistic = % of valid px
MOSAIC_MIN_W = 5
MOSAIC_MAX_W = 16
MOSAIC_FLAT_ABS_M = 0.25
MOSAIC_FLAT_FRAC = 0.25
MOSAIC_RGB = (0, 255, 120)  # fourth mask colour: green


# ----------------------------------------------------------------------------------------------- pure: classifier
@dataclass(frozen=True)
class ABResult:
    black: np.ndarray
    A: np.ndarray
    B_pts: np.ndarray
    B_sky: np.ndarray

    @property
    def B(self) -> np.ndarray:
        return self.B_pts | self.B_sky

    def counts(self) -> dict:
        h, w = self.black.shape
        tot = h * w
        n = {"frame_px": tot, "black": int(self.black.sum()), "A": int(self.A.sum()), "B": int(self.B.sum()),
             "B_pts": int(self.B_pts.sum()), "B_sky_seen": int(self.B_sky.sum())}
        n["pct"] = {k: round(100.0 * n[k] / tot, 3) for k in ("black", "A", "B", "B_pts", "B_sky_seen")}
        return n


def classify_ab(observed: np.ndarray, memory: np.ndarray, raw_cover: np.ndarray, sky_seen: np.ndarray) -> ABResult:
    """black = ~(observed | memory); A = black & ~raw_cover & ~sky_seen; B = black & (raw_cover | sky_seen).

    All four inputs are bool (h, w). ``raw_cover`` / ``sky_seen`` outside black pixels are ignored. Covered wins over
    sky when both hold (B_pts); B_sky is sky-seen and not covered. A, B_pts, B_sky partition ``black``."""
    ms = (observed, memory, raw_cover, sky_seen)
    for m in ms:
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.ndim != 2:
            raise TypeError("classify_ab wants 2-D bool arrays")
    if len({m.shape for m in ms}) != 1:
        raise ValueError("classify_ab: mask shapes differ")
    black = ~(observed | memory)
    return ABResult(black=black, A=black & ~raw_cover & ~sky_seen, B_pts=black & raw_cover, B_sky=black & ~raw_cover & sky_seen)


def sky_seen_rays(dirs: np.ndarray, rot_i: np.ndarray, frames: list[dict]) -> np.ndarray:
    """Per chase ray (n, 3 unit dirs in the origin frame of tick i): does any camera sky pixel see it?

    ``frames``: dicts rot_k (ego rotation of the camera's tick), cam_rot (3x3), cx, cy, fx, fy, true_sky (h, w bool)."""
    seen = np.zeros(len(dirs), bool)
    for fr in frames:
        wd = dirs @ rot_i
        dk = wd @ fr["rot_k"].T
        cc = dk @ np.asarray(fr["cam_rot"]).T
        ts = fr["true_sky"]
        with np.errstate(invalid="ignore", divide="ignore"):
            zz = np.where(cc[:, 2] > 1e-9, cc[:, 2], np.nan)
            u = np.floor(fr["cx"] + fr["fx"] * cc[:, 0] / zz)
            v = np.floor(fr["cy"] - fr["fy"] * cc[:, 1] / zz)
        ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < ts.shape[1]) & (v >= 0) & (v < ts.shape[0])
        uu = np.where(ok, u, 0).astype(int)
        vv = np.where(ok, v, 0).astype(int)
        seen |= ok & ts[vv, uu]
    return seen


def _mosaic_lines(d: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Row-wise mosaic blocks of (n_lines, length) arrays: bool mask of pixels inside qualifying blocks."""
    out = np.zeros(d.shape, bool)
    n_lines, n = d.shape
    jump_t = lambda a, b: np.maximum(SHRED_X_ABS_M, SHRED_X_REL * np.minimum(a, b))  # noqa: E731
    for r in range(n_lines):
        dr, okr = d[r], ok[r]
        x = 0
        while x < n:
            if not okr[x]:
                x += 1
                continue
            # extend a run of consecutive valid pixels with no jump between consecutive pixels
            y = x
            while y + 1 < n and okr[y + 1] and abs(dr[y + 1] - dr[y]) <= jump_t(dr[y + 1], dr[y]):
                y += 1
            L = y - x + 1
            if MOSAIC_MIN_W <= L <= MOSAIC_MAX_W and x > 0 and y < n - 1 and okr[x - 1] and okr[y + 1]:
                left_jump = abs(dr[x] - dr[x - 1]) > jump_t(dr[x], dr[x - 1])
                right_jump = abs(dr[y + 1] - dr[y]) > jump_t(dr[y + 1], dr[y])
                if left_jump and right_jump:
                    seg = dr[x:y + 1]
                    m = float(np.median(seg))
                    e = float(np.median([abs(dr[x - 1] - m), abs(dr[y + 1] - m)]))
                    if float(seg.max() - seg.min()) <= max(MOSAIC_FLAT_ABS_M, MOSAIC_FLAT_FRAC * e):
                        out[r, x:y + 1] = True
            x = y + 1
    return out


def mosaic_mask(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bool (h, w): pixels of piecewise-constant depth blocks (pre-registered rule, see MOSAIC_* constants)."""
    d = np.asarray(depth_m, np.float64)
    ok = np.asarray(valid, bool)
    if d.ndim != 2 or d.shape != ok.shape:
        raise ValueError("mosaic_mask: depth and valid must be 2-D with the same shape")
    with np.errstate(invalid="ignore"):
        ok = ok & np.isfinite(d) & (d > 0) & (d < SHRED_MAX_DEPTH_M)
    d = np.where(ok, d, 0.0)
    rows = _mosaic_lines(d, ok)
    cols = _mosaic_lines(np.ascontiguousarray(d.T), np.ascontiguousarray(ok.T)).T
    return rows | cols


def shred_mask(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bool (h, w): pixels flagged by the pre-registered shred rule (arm S or arm W, see the constants above).

    ``depth_m`` planar depth per pixel; ``valid`` = pixel drawn (fresh or memory). Pixels with non-finite depth, depth <= 0
    or >= SHRED_MAX_DEPTH_M (sky dome / inpaint) are invalid. Invalid and off-image neighbours never count as a jump."""
    d = np.asarray(depth_m, np.float64)
    ok = np.asarray(valid, bool)
    if d.ndim != 2 or d.shape != ok.shape:
        raise ValueError("shred_mask: depth and valid must be 2-D with the same shape")
    with np.errstate(invalid="ignore"):
        ok = ok & np.isfinite(d) & (d > 0) & (d < SHRED_MAX_DEPTH_M)
    d = np.where(ok, d, 0.0)
    h, w = d.shape

    def shifted(dx: int, dy: int):
        """Neighbour depth / validity at offset (dx, dy), False outside the image."""
        nd = np.zeros_like(d)
        nv = np.zeros_like(ok)
        ys, yd = (slice(max(dy, 0), h + min(dy, 0)), slice(max(-dy, 0), h + min(-dy, 0)))
        xs, xd = (slice(max(dx, 0), w + min(dx, 0)), slice(max(-dx, 0), w + min(-dx, 0)))
        nd[yd, xd] = d[ys, xs]
        nv[yd, xd] = ok[ys, xs]
        return nd, nv

    def sign(dx: int, dy: int) -> np.ndarray:
        nd, nv = shifted(dx, dy)
        t = np.maximum(SHRED_X_ABS_M, SHRED_X_REL * np.minimum(d, nd))
        both = ok & nv
        return np.where(both & (d - nd > t), 1, np.where(both & (nd - d > t), -1, 0)).astype(np.int8)

    sl, sr, su, sd = sign(-1, 0), sign(1, 0), sign(0, -1), sign(0, 1)
    arm_s = ((sl == sr) & (sl != 0)) | ((su == sd) & (su != 0))

    def window_count(jump: np.ndarray, axis: int) -> np.ndarray:
        """Jumps between consecutive pixels inside the SHRED_WIN window centred on each pixel (jump[i] is between i and i+1)."""
        r = SHRED_WIN // 2
        n = jump.shape[axis] + 1
        j = np.zeros((h, w), np.int32)
        if axis == 1:
            j[:, :n - 1] = jump
            pad = np.pad(j, ((0, 0), (r, r)))
            cs = np.cumsum(pad, axis=1)
            cs = np.concatenate([np.zeros((h, 1), cs.dtype), cs], axis=1)
            return cs[:, 2 * r:2 * r + w] - cs[:, 0:w]
        j[:n - 1, :] = jump
        pad = np.pad(j, ((r, r), (0, 0)))
        cs = np.cumsum(pad, axis=0)
        cs = np.concatenate([np.zeros((1, w), cs.dtype), cs], axis=0)
        return cs[2 * r:2 * r + h, :] - cs[0:h, :]

    def jumps(a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        return va & vb & (np.abs(a - b) > np.maximum(SHRED_X_ABS_M, SHRED_X_REL * np.minimum(a, b)))

    jh = jumps(d[:, :-1], d[:, 1:], ok[:, :-1], ok[:, 1:]) if w > 1 else np.zeros((h, 0), bool)
    jv = jumps(d[:-1, :], d[1:, :], ok[:-1, :], ok[1:, :]) if h > 1 else np.zeros((0, w), bool)
    arm_w = ok & ((window_count(jh, 1) >= SHRED_WIN_JUMPS) | (window_count(jv, 0) >= SHRED_WIN_JUMPS))
    return ok & (arm_s | arm_w)


# ----------------------------------------------------------------------------------------------- pure: drawing
def overlay_ab(rgb: np.ndarray, r: ABResult, shred: np.ndarray | None = None, mosaic: np.ndarray | None = None) -> np.ndarray:
    """Copy of ``rgb`` with drawn pixels dimmed, black pixels painted A_RGB / B_RGB and (optional) shred SHRED_RGB / mosaic MOSAIC_RGB
    (mosaic is painted after shred, so a pixel in both shows mosaic)."""
    out = (rgb.astype(np.float32) * DIM).astype(np.uint8)
    out[r.A] = A_RGB
    out[r.B] = B_RGB
    if shred is not None:
        out[np.asarray(shred, bool)] = SHRED_RGB
    if mosaic is not None:
        out[np.asarray(mosaic, bool)] = MOSAIC_RGB
    return out


def format_counts(name: str, n: int, total: int) -> str:
    label = {"A": "A never seen", "B": "B seen, dropped", "shred": "shred (streak)", "mosaic": "block mosaic (>4 px tiles)"}.get(name, name)
    return f"{label}: {n:,} px ({100.0 * n / total:.3f}%)"


def _label(img: np.ndarray, text: str) -> None:
    f = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, f, 0.6, 1)
    img[0:th + 14, 0:tw + 16] = (img[0:th + 14, 0:tw + 16].astype(np.float32) * 0.25).astype(np.uint8)
    cv2.putText(img, text, (8, th + 6), f, 0.6, (235, 245, 250), 1, cv2.LINE_AA)


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), 18, np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


def compose_sheet(tiles: list, header: str, footer: list, tile_w: int = TILE_W, tile_h: int | None = None) -> np.ndarray:
    """Two-column grid of labelled RGB tiles [(label, rgb)], a header line on top and footer lines
    (str or (str, rgb)) underneath. Tiles are letterboxed into tile_w x tile_h."""
    tile_h = tile_h or int(round(tile_w * 9 / 16))
    cells = []
    for label, im in tiles:
        c = _fit(np.ascontiguousarray(im), tile_w, tile_h)
        _label(c, label)
        cells.append(c)
    if len(cells) % 2:
        cells.append(np.full((tile_h, tile_w, 3), 18, np.uint8))
    rows = [np.concatenate(cells[k:k + 2], axis=1) for k in range(0, len(cells), 2)]
    grid = np.concatenate(rows, axis=0)
    W = grid.shape[1]
    f = cv2.FONT_HERSHEY_SIMPLEX
    head = np.full((34, W, 3), 30, np.uint8)
    cv2.putText(head, header, (10, 24), f, 0.65, (255, 210, 120), 2, cv2.LINE_AA)
    foot = np.full((12 + 26 * max(len(footer), 1), W, 3), 30, np.uint8)
    for k, line in enumerate(footer):
        text, col = (line, None) if isinstance(line, str) else line
        x = 10
        if col is not None:
            cv2.rectangle(foot, (10, 10 + 26 * k), (30, 28 + 26 * k), tuple(int(v) for v in col), -1)
            x = 40
        cv2.putText(foot, text, (x, 26 + 26 * k), f, 0.62, (225, 235, 240), 1, cv2.LINE_AA)
    return np.concatenate([head, grid, foot], axis=0)


def top_down(pts: np.ndarray, rgb: np.ndarray, size: int = 540, x_m: float = 45.0, y_back_m: float = 15.0, y_fwd_m: float = 75.0) -> np.ndarray:
    """Top-down raster of points in the ego/origin frame (x right, y forward, z up), highest point wins per cell, 10 m grid, ego at origin."""
    img = np.full((size, size, 3), 22, np.uint8)
    ppm = size / (y_back_m + y_fwd_m)
    ix = np.floor((pts[:, 0] + x_m) * ppm).astype(np.int64) if len(pts) else np.zeros(0, np.int64)
    iy = np.floor((y_fwd_m - pts[:, 1]) * ppm).astype(np.int64) if len(pts) else np.zeros(0, np.int64)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size) & np.isfinite(pts[:, 2] if len(pts) else np.zeros(0))
    if ok.any():
        order = np.argsort(pts[ok, 2], kind="stable")  # low first, high drawn last
        ix, iy, col = ix[ok][order], iy[ok][order], rgb[ok][order]
        img[iy, ix] = col
    for g in range(-40, 41, 10):
        x = int(round((g + x_m) * ppm))
        if 0 <= x < size:
            cv2.line(img, (x, 0), (x, size - 1), (70, 70, 70), 1)
    for g in range(-10, 71, 10):
        y = int(round((y_fwd_m - g) * ppm))
        if 0 <= y < size:
            cv2.line(img, (0, y), (size - 1, y), (70, 70, 70), 1)
            if g:
                cv2.putText(img, f"{g} m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    ex, ey = int(round(x_m * ppm)), int(round(y_fwd_m * ppm))
    cv2.fillConvexPoly(img, np.array([[ex, ey - 12], [ex - 7, ey + 8], [ex + 7, ey + 8]], np.int32), (120, 220, 255))
    return img


# ----------------------------------------------------------------------------------------------- head-dependent
class HeadError(RuntimeError):
    pass


def _rss_mb() -> int:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def _load_head(root: Path) -> dict:
    """Import the head's own modules (first on sys.path). Needs the far-depth eval harness."""
    if not (root / "scripts" / "rv_far_depth_eval.py").is_file() or not (root / "python" / "viz" / "rv_far_depth.py").is_file():
        raise HeadError(f"{root} has no scripts/rv_far_depth_eval.py + python/viz/rv_far_depth.py: only far-depth-eval heads (#344 line) are supported")
    for p in (str(root / "scripts"), str(root)):
        sys.path.insert(0, p)
    import rv_far_depth_eval as E
    import rv_far_preview as P
    from python.viz import rv_far_depth as D3
    from python.viz import rv_far_view as F
    for mod in (E, P, D3, F):
        if not str(Path(mod.__file__).resolve()).startswith(str(root.resolve())):
            raise HeadError(f"{mod.__name__} was imported from {mod.__file__}, not from the head {root}")
    return dict(E=E, P=P, D3=D3, F=F)


def _clip_dir(src, tmp: Path) -> Path:
    """Directory P.Clip can load. A clip without collect.json (clip015) gets a symlink shim with the ego model from clip_tags.json."""
    d = Path(src.dir)
    if (d / "collect.json").is_file():
        return d
    base = d / src.name
    if not (base / "state.jsonl").is_file():
        raise HeadError(f"clip {src.name}: no collect.json and no {base}/state.jsonl")
    shim = tmp / f"{src.name}_shim"
    shim.mkdir(parents=True, exist_ok=True)
    for n in ("cameras.json", "clip_tags.json", "raw", "sem_classes.json", "state.jsonl"):
        if (base / n).exists() and not (shim / n).exists():
            (shim / n).symlink_to(base / n)
    model = json.loads((base / "clip_tags.json").read_text())["ego_model"]
    (shim / "collect.json").write_text(json.dumps({"ego": {"model": model}, "_note": "shim written by rv_review_sheet from clip_tags.json ego_model"}))
    return shim


def _cover(F, pts, foot, chase, chunk: int = 250_000) -> np.ndarray:
    """Pixels touched by render_splats of the points (chunked: coverage of a union = OR of chunks)."""
    h, w = int(chase.height), int(chase.width)
    obs = np.zeros((h, w), bool)
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    foot = np.asarray(foot, np.float64).reshape(-1)
    for s in range(0, len(pts), chunk):
        n = min(chunk, len(pts) - s)
        obs |= F.render_splats(pts[s:s + n], np.zeros((n, 3), np.uint8), foot[s:s + n], chase).observed
    return obs


def _tick_clouds(H, src, clip, k, i, veh_ids) -> dict:
    """Per tick k, front cams: raw obs points/foot (true depth + non-sky no-return at the cap), head source points, true-sky masks."""
    E, F, D3 = H["E"], H["F"], H["D3"]
    to_i = lambda pts: pts if k == i else clip.to_origin(clip.to_world(pts, k), i)  # noqa: E731
    R = dict(raw_p=[], raw_f=[], p=[], c=[], f=[], dome=[], veh=[], sky=[], cams=[], rgb={})
    for cid in E.CAMS:
        c = src.cams[cid]
        cam = E.cam_pose(c)
        try:
            rgb, gt, sky, true_sky, sent = src.frame(cid, k)
        except Exception:  # missing frame for this cam/tick
            R["sky"].append(None)
            continue
        metres, far_logit, _t = E.head_output(gt)
        depth = D3.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, **E.source_kwargs(True, rgb))
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1)
        pts, cols, foot = F.unproject_unbounded(view)
        ok = np.isfinite(depth) & (depth > 0)
        dome = depth[ok] >= 0.9 * D3.SKY_DOME_M
        veh = np.zeros(len(pts), bool)
        if src.rows is not None and veh_ids:
            sem = cv2.imread(str(src._file(cid, k, "_sem")), cv2.IMREAD_UNCHANGED)
            lv = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1, labels=sem)
            veh = np.isin(F.unproject_labels(lv), list(veh_ids))
        draw = F.recorded_depth_to_m(gt, c["far_m"])
        draw, _ = D3.far_to_cap(draw, sent & ~true_sky, true_sky, D3.depth_cap_m(c["far_m"]), D3.ground_range_cap(cam))
        rp, _rc, rf = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=draw, stride=1))
        R["raw_p"].append(to_i(rp)); R["raw_f"].append(rf)
        R["p"].append(pts); R["c"].append(cols); R["f"].append(foot); R["dome"].append(dome); R["veh"].append(veh)
        R["sky"].append((cam, true_sky.copy())); R["cams"].append(cid); R["rgb"][cid] = rgb
    return R


def measure_tick(H: dict, clip_name: str, i: int, tmp: Path) -> dict:
    """Black/A/B masks + render for one tick of one clip on the loaded head. Returns masks, images, counts."""
    E, P, D3, F = H["E"], H["P"], H["D3"], H["F"]
    t_wall = time.time()
    src = E.Src(clip_name)
    clip = P.Clip(_clip_dir(src, tmp), far_at_cap=False)
    veh_ids = frozenset(clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem) if src.rows is not None else frozenset()
    chase = E.chase_pose_preset("far", TILE_W, TILE_H)
    h, w = int(chase.height), int(chase.width)
    ti = float(clip.t[i])
    ks = [k for k in range(0, i) if ti - float(clip.t[k]) <= getattr(F, WINDOW_S_NAME)]
    cover = np.zeros((h, w), bool)
    M = F.WorldMemory()
    sky_frames: list = []
    fresh = None
    for k in ks + [i]:
        R = _tick_clouds(H, src, clip, k, i, veh_ids)
        if not R["p"]:
            continue
        rp, rf = np.concatenate(R["raw_p"]), np.concatenate(R["raw_f"])
        p, f, col = np.concatenate(R["p"]), np.concatenate(R["f"]), np.concatenate(R["c"])
        dome, veh = np.concatenate(R["dome"]), np.concatenate(R["veh"])
        cover |= _cover(F, rp, rf, chase)
        sky_frames.append((k, [s for s in R["sky"] if s is not None]))
        if k != i:
            M.add(clip.to_world(p[~dome], k), col[~dome], f[~dome], float(clip.t[k]), vehicle=veh[~dome] if veh.any() else None)
        else:
            fresh = dict(p=p[~dome], c=col[~dome], front=R["rgb"].get("main"))
    if fresh is None:
        raise HeadError(f"{clip_name} t{i}: no front-cam frames at the tick")
    _m, _tr, sc = E.run_tick(src, i, "after", chase)  # the head's own fresh render
    obs = sc.observed.copy()
    img0 = sc.rgb.copy()
    mem = np.zeros((h, w), bool)
    img = img0.copy()
    depth = np.where(obs, np.asarray(sc.depth_m, np.float64), 0.0)  # the render's own z-buffer: fresh splats, then memory splats
    mp, mrgb, mfoot, mt = M.points(ti)
    if len(M) > 0:
        layer = F.render_memory(clip.to_origin(mp, i), mrgb, mfoot, ti - mt, chase, obs)
        img, mem = F.fill_unobserved(img0, obs, layer)
        depth = np.where(mem, np.asarray(layer.depth_m, np.float64), depth)
    shred = shred_mask(depth, obs | mem)
    mosaic = mosaic_mask(depth, obs | mem)
    black = ~(obs | mem)
    dirs = F.chase_ray_dirs(chase)[black]
    frames = []
    for k, lst in sky_frames:
        for cam, tsky in lst:
            frames.append(dict(rot_k=clip.rot[k], cam_rot=np.asarray(cam.rotation_matrix()), cx=cam.cx, cy=cam.cy, fx=cam.fx, fy=cam.fy, true_sky=tsky))
    sky = np.zeros((h, w), bool)
    sky[black] = sky_seen_rays(dirs, clip.rot[i], frames)
    res = classify_ab(obs, mem, cover, sky)
    return dict(result=res, shred=shred, mosaic=mosaic, depth=depth, render=img, front=fresh["front"], top=top_down(fresh["p"], fresh["c"]), t_s=round(ti - float(clip.t[0]), 2),
                memory_px=int(mem.sum()), wall_s=round(time.time() - t_wall), rss_mb=_rss_mb())


def make_sheet(m: dict, clip: str, tick: int, head_label: str) -> np.ndarray:
    r: ABResult = m["result"]
    n = r.counts()
    tot = n["frame_px"]
    shred = m["shred"]
    mosaic = m["mosaic"]
    tiles = [("chase RV + memory: A blue / B magenta / shred yellow / mosaic green", overlay_ab(m["render"], r, shred, mosaic)),
             ("front cam (main)", m["front"] if m["front"] is not None else np.zeros((9, 16, 3), np.uint8)),
             ("top-down (fresh points, x right / y fwd, 10 m grid)", m["top"])]
    foot = [(format_counts("A", n["A"], tot), A_RGB),
            (format_counts("B", n["B"], tot) + f"   [covered by raw splat {n['B_pts']:,}, sky seen not drawn {n['B_sky_seen']:,}]", B_RGB),
            (format_counts("shred", int(shred.sum()), tot) + "   [depth z-buffer: spike or >=3 jumps in 9 px; rule in shred_preregistration.md]", SHRED_RGB),
            (f"block mosaic (>4 px tiles): {int(mosaic.sum()):,} px ({100.0 * mosaic.sum() / max(1, int((np.isfinite(m['depth']) & (m['depth'] > 0) & (m['depth'] < SHRED_MAX_DEPTH_M) & (r.black == False)).sum())):.3f}% of valid px; {100.0 * mosaic.sum() / tot:.3f}% of frame)"
             + "   [blocks 5-16 px, flat, step on both ends; rule in mosaic_preregistration.md]", MOSAIC_RGB),
            format_counts("black", n["black"], tot) + f" = A + B   (frame {tot:,} px)   memory px {m['memory_px']:,}"]
    return compose_sheet(tiles, f"{clip} t{tick} ({m['t_s']} s)   head {head_label}", foot)


# ----------------------------------------------------------------------------------------------- CLI
def _git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rv-root", type=Path, help="checkout/worktree of the RV head (read-only)")
    g.add_argument("--rv-ref", help="git ref in --repo, exported with git archive to a temp dir")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="repo for --rv-ref (default: this one)")
    ap.add_argument("--clip", required=True, help="clip name known to the head's rv_far_depth_eval (clip015, c017, c008, c026)")
    ap.add_argument("--ticks", required=True, help="comma-separated ticks, e.g. 60,110")
    ap.add_argument("--out", required=True, type=Path, help="output dir: sheet_<clip>_t<tick>.png + counts.json")
    a = ap.parse_args(argv)
    ticks = [int(t) for t in a.ticks.split(",") if t.strip()]
    if not ticks:
        ap.error("--ticks is empty")
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="rvsheet-"))
    try:
        if a.rv_ref:
            root = tmp / "head"
            root.mkdir()
            sha = _git(a.repo, "rev-parse", a.rv_ref)
            arc = subprocess.Popen(["git", "-C", str(a.repo), "archive", sha], stdout=subprocess.PIPE)
            subprocess.run(["tar", "-x", "-C", str(root)], stdin=arc.stdout, check=True)
            if arc.wait() != 0:
                raise HeadError(f"git archive {sha} failed")
            head_label = sha[:7]
        else:
            root = a.rv_root.resolve()
            try:
                head_label = _git(root, "rev-parse", "--short=7", "HEAD")
            except (subprocess.CalledProcessError, FileNotFoundError):
                head_label = root.name
        H = _load_head(root)
        out = dict(rv_root=str(root), head=head_label, clip=a.clip, ticks=[], note="front cams narrow/main/wide, head-ceiling depth from recorded sim depth (EVAL ONLY)")
        for t in ticks:
            m = measure_tick(H, a.clip, t, tmp)
            sheet = make_sheet(m, a.clip, t, head_label)
            path = a.out / f"sheet_{a.clip}_t{t:04d}.png"
            cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            c = m["result"].counts()
            c["shred"] = int(m["shred"].sum())
            dep_ = m["depth"]
            valid_ = np.isfinite(dep_) & (dep_ > 0) & (dep_ < SHRED_MAX_DEPTH_M) & ~m["result"].black
            c["mosaic"] = int(m["mosaic"].sum())
            c["mosaic_valid_px"] = int(valid_.sum())
            c["pct"]["mosaic_of_valid"] = round(100.0 * c["mosaic"] / max(1, c["mosaic_valid_px"]), 3)
            c["pct"]["mosaic_of_frame"] = round(100.0 * c["mosaic"] / c["frame_px"], 3)
            c["pct"]["shred"] = round(100.0 * c["shred"] / c["frame_px"], 3)
            c.update(tick=t, t_s=m["t_s"], memory_px=m["memory_px"], wall_s=m["wall_s"], rss_mb=m["rss_mb"], sheet=str(path))
            out["ticks"].append(c)
            print(f"{a.clip} t{t}: black {c['black']:,} A {c['A']:,} B {c['B']:,} (pts {c['B_pts']:,} sky {c['B_sky_seen']:,}) -> {path} [{c['wall_s']}s, {c['rss_mb']} MB]", flush=True)
            (a.out / "counts.json").write_text(json.dumps(out, indent=1))
            del m
        return 0
    except HeadError as e:
        print(f"rv_review_sheet: {e}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
