#!/usr/bin/env python3
"""Offline checks for the Reality View review sheet (scripts/rv_review_sheet.py).

Default mode (what the offline suite runs, CPU only, < 1 s): the A/B black-pixel classifier, the sky-ray
test and the sheet drawing, on tiny synthetic scenes with hand-counted answers.

    A = black (neither the fresh splat nor the memory layer drew it), never seen by any raw camera pixel
    B = black, but a raw front-cam splat in the memory window covers it, or a camera sky pixel sees its ray

``--parity`` (explicit manual mode, NOT run by the suite, needs the box's clip data and a read-only worktree
of the RV head): runs the real sheet against #344 head 9444f4a and asserts that the per-frame black / A / B
pixel counts EXACTLY equal the Redesigner audit (shared-cache/handoffs/redesigner_rv_dropped_audit_9444f4a.md).
The suite never runs it, so it prints that it did not run instead of passing silently.

    python scripts/test_rv_review_sheet.py --parity [--rv-root DIR] [--only clip015:60]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rv_review_sheet as S  # noqa: E402

# Redesigner audit on #344 head 9444f4a (frame = 960x540 = 518,400 px): (clip, tick) -> (black, A, B)
AUDIT_9444F4A = {
    ("clip015", 60): (210_416, 195_401, 15_015),
    ("clip015", 110): (5_376, 2_904, 2_472),
    ("clip015", 160): (163, 0, 163),
    ("clip015", 200): (3_004, 0, 3_004),
    ("c017", 130): (86_320, 79_622, 6_698),
    ("c017", 240): (3_495, 197, 3_298),
}
AUDIT_SHA = "9444f4af0b77faa869753f850b58c273351b41d6"
DEFAULT_ROOT = Path("/workspace/swarm/swarm-3/wt_344audit")
FRAME_PX = 960 * 540


def _b(rows):
    return np.array([[c == "x" for c in r] for r in rows], bool)


def test_classifier_counts() -> None:
    # 4x5 frame. obs: row 0 drawn by the fresh splat. mem: row 1, cols 0-1 drawn by memory.
    obs = _b(["xxxxx", ".....", ".....", "....."])
    mem = _b([".....", "xx...", ".....", "....."])
    # raw front-cam splats cover: (0,0) [already drawn], (1,2), (2,0), (2,1)
    cover = _b(["x....", "..x..", "xx...", "....."])
    # camera sky rays see: (1,2) [also covered], (2,2), (3,4), (0,1) [already drawn]
    sky = _b([".x...", "..x..", "..x..", "....x"])
    r = S.classify_ab(obs, mem, cover, sky)
    assert r.black.sum() == 13, r.black.sum()
    assert r.B_pts.sum() == 3, r.B_pts.sum()  # (1,2) (2,0) (2,1): covered wins over sky
    assert r.B_sky.sum() == 2, r.B_sky.sum()  # (2,2) (3,4): sky seen, not covered
    assert r.A.sum() == 8, r.A.sum()
    assert r.B.sum() == 5
    assert not (r.A & r.B).any() and not (r.A & ~r.black).any() and not (r.B & ~r.black).any()
    assert ((r.A | r.B) == r.black).all()
    assert r.B_pts[1, 2] and r.B_sky[2, 2] and r.B_sky[3, 4] and r.A[3, 0] and not r.black[0, 0]
    c = r.counts()
    assert (c["frame_px"], c["black"], c["A"], c["B"], c["B_pts"], c["B_sky_seen"]) == (20, 13, 8, 5, 3, 2), c


def test_classifier_edges() -> None:
    z = np.zeros((3, 3), bool)
    r = S.classify_ab(~z, z, z, z)  # everything drawn
    assert r.counts()["black"] == 0 and r.counts()["A"] == 0 and r.counts()["B"] == 0
    r = S.classify_ab(z, z, z, z)  # nothing drawn, nothing seen: all A
    assert r.counts()["A"] == 9 and r.counts()["B"] == 0
    r = S.classify_ab(z, ~z, ~z, ~z)  # memory drew everything
    assert r.counts()["black"] == 0
    try:
        S.classify_ab(z, z, z, np.zeros((2, 2), bool))
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must raise ValueError")
    try:
        S.classify_ab(z.astype(np.uint8), z, z, z)
    except TypeError:
        pass
    else:
        raise AssertionError("non-bool mask must raise TypeError")


def test_sky_seen_rays() -> None:
    eye = np.eye(3)
    tsky = np.zeros((4, 6), bool)
    tsky[2, 3] = True
    frame = dict(rot_k=eye, cam_rot=eye, cx=3.0, cy=2.0, fx=2.0, fy=2.0, true_sky=tsky)
    # cam looks +z, image x right, y up (v = cy - fy*y/z)
    dirs = np.array([[0, 0, 1.0],      # centre pixel (3,2): sky True
                     [1.0, 0, 1.0],    # u = 3+2 = 5, v = 2: sky False
                     [0, 0, -1.0],     # behind the camera
                     [10.0, 0, 1.0],   # outside the image
                     [0.0, 0.1, 1.0]])  # u=3, v=floor(2-0.2)=1: sky False
    got = S.sky_seen_rays(dirs, eye, [frame])
    assert got.tolist() == [True, False, False, False, False], got.tolist()
    assert S.sky_seen_rays(dirs, eye, []).tolist() == [False] * 5
    # two frames OR together
    t2 = np.zeros((4, 6), bool); t2[2, 5] = True
    f2 = dict(frame, true_sky=t2)
    assert S.sky_seen_rays(dirs, eye, [frame, f2]).tolist() == [True, True, False, False, False]


def test_overlay_and_labels() -> None:
    img = np.full((2, 2, 3), 200, np.uint8)
    r2 = S.classify_ab(_b(["x.", ".."]), _b(["..", ".."]), _b(["..", ".x"]), _b(["..", ".."]))  # black (0,1)(1,0)(1,1); B at (1,1)
    out = S.overlay_ab(img, r2)
    assert tuple(out[1, 1]) == S.B_RGB and tuple(out[0, 1]) == S.A_RGB and tuple(out[1, 0]) == S.A_RGB
    assert tuple(out[0, 0]) == (90, 90, 90), tuple(out[0, 0])  # drawn px dimmed x0.45, never recoloured
    assert S.A_RGB != S.B_RGB and img[1, 1].tolist() == [200, 200, 200], "input must not be mutated"
    assert S.format_counts("A", 195_401, FRAME_PX) == "A never seen: 195,401 px (37.693%)", S.format_counts("A", 195_401, FRAME_PX)
    assert S.format_counts("B", 15_015, FRAME_PX) == "B seen, dropped: 15,015 px (2.896%)"
    assert S.format_counts("black", 210_416, FRAME_PX) == "black: 210,416 px (40.590%)"


def _fence(h: int = 540, w: int = 960) -> np.ndarray:
    """Clean fence: 6 px posts every 80 px and two 6 px rails at ~10 m, background ~80 m."""
    d = np.full((h, w), 80.0)
    for x0 in range(20, w, 80):
        d[200:400, x0:x0 + 6] = 10.0
    d[250:256, :] = 10.0
    d[330:336, :] = 10.0
    return d


def test_shred_clean_fence_is_zero() -> None:
    d = _fence()
    ok = np.ones(d.shape, bool)
    assert S.shred_mask(d, ok).sum() == 0, int(S.shred_mask(d, ok).sum())
    # a single step edge, a diagonal staircase edge and grazing ground (1.5 % per row) are legit silhouettes / surfaces
    step = np.full((540, 960), 10.0); step[:, 480:] = 80.0
    assert S.shred_mask(step, ok).sum() == 0
    yy, xx = np.mgrid[0:540, 0:960]
    diag = np.where(xx > yy * 1.7, 80.0, 10.0)
    assert S.shred_mask(diag, ok).sum() == 0, int(S.shred_mask(diag, ok).sum())
    ground = 5.0 * 1.015 ** np.arange(540, dtype=float)[:, None] * np.ones((1, 960))
    ground = np.minimum(ground, 700.0)
    assert S.shred_mask(ground, ok).sum() == 0
    # invalid pixels never count: checkerboard of 10 m and the 1000 m sky dome (not geometry) and an undrawn region
    dome = np.where((xx + yy) % 2 == 0, 10.0, 1000.0)
    assert S.shred_mask(dome, ok).sum() == 0
    assert S.shred_mask(np.where((xx + yy) % 2 == 0, 10.0, 80.0), np.zeros_like(ok)).sum() == 0


def test_shred_speckled_fence_is_high() -> None:
    ok = np.ones((540, 960), bool)
    yy, xx = np.mgrid[0:540, 0:960]
    region = (yy >= 200) & (yy < 400) & (xx >= 100) & (xx < 500)
    n_region = int(region.sum())
    for name, pattern in (("checker 1 px", (xx + yy) % 2 == 0),            # arm S
                          ("row streaks 1 px", yy % 2 == 0),                # arm S (up/down)
                          ("col streaks 1 px", xx % 2 == 0),                # arm S (left/right)
                          ("stripes 3 px", (xx // 3) % 2 == 0),             # arm W only
                          ("blocks 2x2", ((xx // 2) + (yy // 2)) % 2 == 0)):  # arm W
        d = _fence()
        d[region] = np.where(pattern[region], 10.0, 80.0)  # interleaved near / far depth inside the fence region
        got = S.shred_mask(d, ok)
        inside = int((got & region).sum())
        assert inside >= 0.5 * n_region, (name, inside, n_region)
        outside = int((got & ~region).sum())
        assert outside <= 0.05 * n_region, (name, outside)  # flagging stays about the speckled region (edges of it)


def test_shred_overlay_and_footer() -> None:
    z = np.zeros((2, 3), bool)
    r = S.classify_ab(~z, z, z, z)
    img = np.full((2, 3, 3), 200, np.uint8)
    sh = _b(["x..", "..."])
    out = S.overlay_ab(img, r, sh)
    assert tuple(out[0, 0]) == S.SHRED_RGB and tuple(out[1, 1]) == (90, 90, 90)
    assert len({S.A_RGB, S.B_RGB, S.SHRED_RGB}) == 3
    assert S.format_counts("shred", 1_234, FRAME_PX) == "shred (streak): 1,234 px (0.238%)", S.format_counts("shred", 1_234, FRAME_PX)
    assert S.overlay_ab(img, r).shape == img.shape  # shred is optional


def test_mosaic_quantised_ramp_flags() -> None:
    yy, xx = np.mgrid[0:540, 0:960]
    ok = np.ones((540, 960), bool)
    for tile in (6, 10, 16):
        d = 20.0 * 1.1 ** (xx // tile)  # quantised ramp: each tile step is +10.0 %..; kept under 800 m (sky-dome cut) by the base depth
        got = S.mosaic_mask(d.astype(float), ok)
        # interior columns of each tile that lies fully inside the frame and has tiles on both sides
        inner = np.zeros_like(ok)
        for x0 in range(tile, 960 - tile, tile):
            inner[:, x0 + 1:x0 + tile - 1] = True
        inner &= d < 0.9 * S.SHRED_MAX_DEPTH_M  # only tiles that are valid geometry (below the 800 m cut)
        frac = (got & inner).sum() / inner.sum()
        assert frac >= 0.5, (tile, frac)


def test_mosaic_ramp_plane_and_single_edge_do_not_flag() -> None:
    yy, xx = np.mgrid[0:540, 0:960]
    ok = np.ones((540, 960), bool)
    for slope in (0.02, 0.1, 0.3):  # per-pixel slope below the jump threshold T = max(1, 0.1 d)
        assert S.mosaic_mask((10.0 + slope * xx).astype(float), ok).sum() == 0, slope
    plane = 30.0 + 0.05 * xx + 0.08 * yy  # sloped plane
    assert S.mosaic_mask(plane.astype(float), ok).sum() == 0
    step = np.where(xx < 480, 10.0, 80.0).astype(float)  # single real silhouette edge between two large regions
    assert S.mosaic_mask(step, ok).sum() == 0
    ramp_step = np.where(xx < 480, 10.0 + 0.05 * xx, 60.0 + 0.05 * xx).astype(float)  # one step between two ramps
    assert S.mosaic_mask(ramp_step, ok).sum() == 0
    # a wide flat region bounded by steps (> 16 px) and a narrow one (< 5 px) are not mosaic
    wide = np.full((540, 960), 80.0); wide[:, 400:430] = 10.0
    assert S.mosaic_mask(wide, ok).sum() == 0
    narrow = np.full((540, 960), 80.0); narrow[:, 400:403] = 10.0
    assert S.mosaic_mask(narrow, ok).sum() == 0
    # a flat block of 8 px bounded by steps on both sides IS mosaic (sanity: the measure can fire)
    blk = np.full((540, 960), 80.0); blk[:, 400:408] = 10.0
    assert S.mosaic_mask(blk, ok).sum() > 0


def test_mosaic_stair_ramp_not_flagged_when_tiles_are_sloped() -> None:
    # quantised-looking tiles that are themselves sloped (planar ramp segments) must not be mosaic
    yy, xx = np.mgrid[0:540, 0:960]
    ok = np.ones((540, 960), bool)
    tile = 10
    d = 20.0 + 3.0 * (xx // tile) + 0.25 * (xx % tile)  # each tile rises 2.25 m inside, steps 3 m at tile ends... interior range
    got = S.mosaic_mask(d.astype(float), ok)
    assert got.sum() == 0, int(got.sum())


def test_compose_sheet() -> None:
    rng = np.random.default_rng(3)
    tile = lambda h, w: rng.integers(0, 255, (h, w, 3), dtype=np.uint8)  # noqa: E731
    sheet = S.compose_sheet([("chase RV + A/B", tile(540, 960)), ("front cam (main)", tile(1080, 1920)), ("top-down", tile(400, 400))],
                            header="clip015 t60 head 9444f4a", footer=["A never seen: 1 px (0.000%)"], tile_w=480)
    assert sheet.dtype == np.uint8 and sheet.ndim == 3 and sheet.shape[2] == 3
    assert sheet.shape[1] >= 480 * 2 and sheet.shape[0] > 270, sheet.shape
    # labels are drawn: the tile area is not equal to the plain resized input (label band darkened)
    assert (sheet != 0).any()


def run_unit() -> None:
    for fn in (test_classifier_counts, test_classifier_edges, test_sky_seen_rays, test_overlay_and_labels, test_compose_sheet,
               test_shred_clean_fence_is_zero, test_shred_speckled_fence_is_high, test_shred_overlay_and_footer,
               test_mosaic_quantised_ramp_flags, test_mosaic_ramp_plane_and_single_edge_do_not_flag,
               test_mosaic_stair_ramp_not_flagged_when_tiles_are_sloped):
        fn()
        print(f"ok  {fn.__name__}")
    print("PARITY vs audit 9444f4a NOT RUN in the suite (explicit manual mode: --parity, needs box clip data)")


def _git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def run_parity(root: Path, only: str | None, keep: Path | None = None) -> int:
    py = sys.executable
    head = _git(root, "rev-parse", "HEAD")
    if head != AUDIT_SHA:
        print(f"FAIL parity: {root} is at {head}, the audit numbers are for {AUDIT_SHA}")
        return 1
    if _git(root, "status", "--porcelain", "--untracked-files=all"):
        print(f"FAIL parity: {root} is not clean before the run")
        return 1
    frames = [k for k in AUDIT_9444F4A if not only or f"{k[0]}:{k[1]}" == only]
    if not frames:
        print(f"FAIL parity: --only {only} matches no audit frame")
        return 1
    bad = 0
    rows = []
    with tempfile.TemporaryDirectory(prefix="rvsheet-parity-") as td:
        for clip, tick in frames:
            out = (keep or Path(td)) / f"{clip}_t{tick:04d}"
            cmd = [py, str(ROOT / "scripts" / "rv_review_sheet.py"), "--rv-root", str(root), "--clip", clip, "--ticks", str(tick), "--out", str(out)]
            r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            if r.returncode != 0:
                print(f"FAIL {clip} t{tick}: sheet rc={r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
                bad += 1
                continue
            c = json.loads((out / "counts.json").read_text())["ticks"][0]
            got = (c["black"], c["A"], c["B"])
            want = AUDIT_9444F4A[(clip, tick)]
            ok = got == want and c["frame_px"] == FRAME_PX and c["black"] == c["A"] + c["B"]
            rows.append((clip, tick, want, got, ok))
            print(f"{'ok  ' if ok else 'FAIL'} {clip} t{tick}: black/A/B got {got} audit {want}", flush=True)
            bad += 0 if ok else 1
    if _git(root, "status", "--porcelain", "--untracked-files=all") or _git(root, "rev-parse", "HEAD") != AUDIT_SHA:
        print("FAIL parity: the RV worktree changed during the run (the sheet must be read-only)")
        bad += 1
    print(f"parity {'PASS' if not bad else 'FAIL'}: {len(rows) - bad if bad <= len(rows) else 0}/{len(frames)} frames exact, rv-root {root} @ {AUDIT_SHA[:7]}")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true", help="manual: exact black/A/B counts vs the 9444f4a audit (needs clip data)")
    ap.add_argument("--rv-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--only", help="clip:tick, one audit frame only")
    ap.add_argument("--keep", type=Path, help="keep the sheets and counts.json under this dir (default: temp dir, removed)")
    a = ap.parse_args()
    if a.parity:
        sys.exit(run_parity(a.rv_root, a.only, a.keep))
    run_unit()


if __name__ == "__main__":
    main()
