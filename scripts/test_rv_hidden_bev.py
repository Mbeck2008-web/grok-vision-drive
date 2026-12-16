#!/usr/bin/env python3
"""Reality View 15 s memory + hidden-object BEV memory (Redesigner, spec-derived; assign rv_memory_15s_hidden_assign.md).

Guarantees (from Michael's 2026-12-15 rules + AC, nothing else):
G1  The RV world-memory horizon is ONE constant, 15.0 s. An entry seen at t0 is kept at t0 + 15.0 and gone after it.
G2  A vehicle seen briefly, then hidden behind an occluder, stays in the BEV object channel at its world spot for
    <= 15 s after it was last seen (confidence decays to 0 at 15 s), and is gone after. A live view that sees the
    ground beyond the spot (the camera saw through it) drops it at once. A visible car is never dropped.
G3  Hidden objects are never drawn: the render (image + every layer tag) is byte-identical with or without hidden
    tracks, the render library does not import the object memory, and no planner / actuation / safety module
    reaches it (the BEV is never a driving-model input).
G4  Seen beats guess: once a world cell is observed, a model guess never overwrites it; a guess on a never-seen cell
    is world-anchored (a later guess does not flicker it); under the cap, guesses are evicted before seen cells.
G5  RAM is bounded: every store has a hard cell cap with a fixed byte cost per cell.
"""
from __future__ import annotations

import ast
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

FAILS: list[str] = []


def check(fn):
    try:
        fn()
        print("PASS", fn.__name__, flush=True)
    except Exception:  # noqa: BLE001 - every guarantee is reported, not just the first failing one
        FAILS.append(fn.__name__)
        print("FAIL", fn.__name__, flush=True)
        traceback.print_exc(limit=3)


# ----------------------------------------------------------------------------------------------- G1
def g1_horizon_is_one_15s_constant():
    from python.viz import rv_far_view as F
    from python.viz import rv_hidden_bev as R
    assert F.MEMORY_MAX_AGE_S == 15.0, F.MEMORY_MAX_AGE_S
    assert R.HIDDEN_MAX_AGE_S is F.MEMORY_MAX_AGE_S, "one constant: the object memory reuses rv_far_view's horizon"
    assert F.WorldMemory().max_age_s == 15.0
    assert R.HiddenObjectBev().max_age_s == 15.0


def g1_world_memory_expiry_pinned_at_15s():
    from python.viz import rv_far_view as F
    mem = F.WorldMemory()
    p = np.array([[1.0, 2.0, 0.0], [5.0, 2.0, 0.0]])
    mem.add(p, np.full((2, 3), 100, np.uint8), np.full(2, 0.1), 100.0)
    assert len(mem.points(100.0 + 10.5)[0]) == 2, "10.5 s old: kept (the old 10 s horizon would drop it)"
    assert len(mem.points(115.0)[0]) == 2, "exactly 15.0 s old: still kept"
    assert len(mem.points(115.0 + 1e-6)[0]) == 0, "older than 15 s: hidden"
    mem.prune(115.0)
    assert len(mem) == 2
    mem.prune(115.001)
    assert len(mem) == 0, "older than 15 s: pruned"


# ----------------------------------------------------------------------------------------------- G2
# Synthetic occluder clip: ego drives +y at 1 m/s from (0, 0). A car (box |x-6|<=1, |y-20|<=2.2) and a wall
# (x = 3, 14 <= y <= 40). 2D ray cast from the ego, 0.1 deg rays, 40 m range: every ray emits ground points every
# 0.5 m up to its first hit and then the hit point (car = vehicle, z 0.8; wall = static, z 1.0). The car's last
# visible corner (7, 17.8) goes behind the wall's end (3, 14) at y_ego = 11.15 m; hidden after that.
CAR = (6.0, 20.0, 1.0, 2.2)
WALL = (3.0, 14.0, 40.0)
DT = 0.1


def _ray_box(o, d, cx, cy, hx, hy):
    """Entry distance of rays o + t d (d: (N, 2)) into the axis-aligned box, inf on a miss."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = np.full(d.shape[0], -np.inf)
        t1 = np.full(d.shape[0], np.inf)
        for k, (c, h) in enumerate(((cx, hx), (cy, hy))):
            par = np.abs(d[:, k]) < 1e-12
            a_ = (c - h - o[k]) / d[:, k]
            b_ = (c + h - o[k]) / d[:, k]
            lo = np.where(par, np.where(abs(o[k] - c) <= h, -np.inf, np.inf), np.minimum(a_, b_))
            hi = np.where(par, np.where(abs(o[k] - c) <= h, np.inf, -np.inf), np.maximum(a_, b_))
            t0, t1 = np.maximum(t0, lo), np.minimum(t1, hi)
    return np.where((t1 >= t0) & (t0 > 0), t0, np.inf)


ANG = np.radians(np.arange(0.0, 360.0, 0.1))
DIRS = np.stack([np.sin(ANG), np.cos(ANG)], axis=1)
RANGES = np.arange(1.0, 40.0, 0.5)


def scene_points(y_ego: float, car: bool = True, wall: bool = True):
    o = np.array([0.0, y_ego])
    d = DIRS
    hit = np.full(d.shape[0], 40.0)
    kind = np.zeros(d.shape[0], np.int8)  # 0 none, 1 wall, 2 car
    if wall:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (WALL[0] - o[0]) / d[:, 0]
            y = o[1] + t * d[:, 1]
        w = (np.abs(d[:, 0]) > 1e-12) & (t > 0) & (y >= WALL[1]) & (y <= WALL[2]) & (t < hit)
        hit[w], kind[w] = t[w], 1
    if car:
        t = _ray_box(o, d, *CAR)
        c = t < hit
        hit[c], kind[c] = t[c], 2
    gm = RANGES[None, :] < hit[:, None]
    ri, rk = np.nonzero(gm)
    g = np.column_stack([o[0] + RANGES[rk] * d[ri, 0], o[1] + RANGES[rk] * d[ri, 1], np.zeros(ri.shape[0])])
    hk = kind > 0
    h = np.column_stack([o[0] + hit[hk] * d[hk, 0], o[1] + hit[hk] * d[hk, 1], np.where(kind[hk] == 2, 0.8, 1.0)])
    return np.concatenate([g, h]), np.r_[np.zeros(g.shape[0], bool), kind[hk] == 2]


def _car_conf(R, mem, t, y_ego):
    bev = mem.bev(t, lambda p: p - np.array([0.0, y_ego, 0.0]))
    xs = np.arange(CAR[0] - CAR[2], CAR[0] + CAR[2] + 1e-9, 0.25)
    ys = np.arange(CAR[1] - CAR[3], CAR[1] + CAR[3] + 1e-9, 0.25) - y_ego
    gx, gy = np.meshgrid(xs, ys)
    r, c, ok = R.bev_index(gx.ravel(), gy.ravel())
    return float(bev[r[ok], c[ok]].max()) if ok.any() else 0.0


def g2_occluded_car_persists_in_bev_then_expires():
    from python.viz import rv_hidden_bev as R
    mem = R.HiddenObjectBev()
    t, last_seen = 0.0, None
    # drive 0..20 m (car visible, then hidden by the wall), recording when the car was last seen
    while t <= 20.0 + 1e-9:
        y = t * 1.0
        p, v = scene_points(y)
        if v.any():
            last_seen = t
        mem.observe(p, v, t, eye_xy=(0.0, y), ground=(p[:, 2] < 0.3) & ~v)
        t = round(t + DT, 6)
    assert last_seen is not None and 10.9 < last_seen < 11.3, last_seen
    # stop at y = 20 m (wall still hides the car); time goes on with the same hidden view
    p, v = scene_points(20.0)
    assert not v.any(), "car is hidden at y=20"
    seen = []
    for t_q in (last_seen + 1.0, last_seen + 7.5, last_seen + 14.9, last_seen + 15.05, last_seen + 16.0):
        mem.observe(p, v, t_q, eye_xy=(0.0, 20.0), ground=(p[:, 2] < 0.3) & ~v)
        seen.append(_car_conf(R, mem, t_q, 20.0))
    assert seen[0] > 0.9 and seen[1] > 0.4 and seen[2] > 0.0, seen
    assert seen[0] > seen[1] > seen[2], ("confidence decays", seen)
    assert seen[3] == 0.0 and seen[4] == 0.0, ("gone after 15 s", seen)
    assert len(mem) == 0, "expired cells are pruned, not just hidden"


def g2_live_only_would_leave_a_blank():
    """Control: without memory (fresh store per tick) the hidden car is not in the BEV: memory is what fills it."""
    from python.viz import rv_hidden_bev as R
    p, v = scene_points(20.0)
    fresh = R.HiddenObjectBev()
    fresh.observe(p, v, 0.0, eye_xy=(0.0, 20.0), ground=(p[:, 2] < 0.3) & ~v)
    assert _car_conf(R, fresh, 0.0, 20.0) == 0.0


def g2_seen_through_drops_visible_car_never_dropped():
    from python.viz import rv_hidden_bev as R
    mem = R.HiddenObjectBev()
    for k in range(40):  # no wall: car visible for 4 s (y 0..4); every tick refreshes it, ground beyond never carves it
        t = k * DT
        p, v = scene_points(t, wall=False)
        assert v.any()
        mem.observe(p, v, t, eye_xy=(0.0, t), ground=(p[:, 2] < 0.3) & ~v)
        assert _car_conf(R, mem, t, t) > 0.99, ("a visible car stays", t)
    n_before = len(mem)
    assert n_before > 0
    # the car drives off at t = 4.0 with the spot in plain view
    t = 4.0
    p, v = scene_points(t, car=False, wall=False)
    mem.observe(p, v, t, eye_xy=(0.0, t), ground=(p[:, 2] < 0.3) & ~v)
    assert _car_conf(R, mem, t, t) == 0.0, "the camera saw the ground through the old spot: dropped"


def g2_deterministic():
    from python.viz import rv_hidden_bev as R
    outs = []
    for _ in range(2):
        mem = R.HiddenObjectBev()
        for k in range(0, 120, 3):
            t = k * DT
            p, v = scene_points(t)
            mem.observe(p, v, t, eye_xy=(0.0, t), ground=(p[:, 2] < 0.3) & ~v)
        outs.append(mem.bev(12.0, lambda q: q - np.array([0.0, 12.0, 0.0])).tobytes())
    assert outs[0] == outs[1]


# ----------------------------------------------------------------------------------------------- G3
def g3_render_byte_identical_with_hidden_tracks():
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("g3_render", "cv2 not installed")
        return
    import rv_far_preview as P
    from python.viz import rv_hidden_bev as R
    import test_rv_far_preview as TP

    tmp = Path(tempfile.mkdtemp(prefix="rvhid_"))
    try:
        clip = P.Clip(TP.build_clip(tmp))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        outs = []
        for with_objects in (False, True):
            enh = P.make_enhance(clip, bev_objects=with_objects)
            assert (enh.objects is not None) == with_objects
            P.warm_memory(clip, enh, 0, 3, "all", road)
            if with_objects:
                # hidden tracks right in front of the chase camera, recent and confident
                carp = np.stack(np.meshgrid(np.arange(-1, 1.01, 0.25), np.arange(6, 10.01, 0.25), [0.8]), -1).reshape(-1, 3)
                enh.objects.observe(clip.to_world(carp, 3), np.ones(len(carp), bool), float(clip.t[3]) - 0.1)
                assert len(enh.objects) > 0
            img, m = P.render_tick(clip, 3, chase, None, "all", road, P.F.DEFAULT_RIBBON_STYLE, 1.0, enh=enh)
            if with_objects:
                assert enh.bev is not None and enh.bev.max() > 0.5, "the hidden tracks do reach the BEV"
            m = {k: v for k, v in m.items() if not any(s in k for s in ("_s", "rss", "load"))}
            outs.append((img.tobytes(), {k: v.tobytes() for k, v in enh.last.items()}, m))
        assert outs[0][0] == outs[1][0], "render output is byte-identical with or without hidden tracks"
        assert outs[0][1] == outs[1][1], "every layer tag is identical"
        assert outs[0][2] == outs[1][2], "frame metrics identical"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _imports(p: Path) -> set[str]:
    deps = set()
    for n in ast.walk(ast.parse(p.read_text(errors="ignore"))):
        if isinstance(n, ast.Import):
            deps.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            deps.add(n.module)
            deps.update(n.module + "." + a.name for a in n.names)
    return deps


def g3_render_library_and_driving_path_never_reach_object_memory():
    assert (ROOT / "python" / "viz" / "rv_hidden_bev.py").is_file()
    assert not any("rv_hidden_bev" in d for d in _imports(ROOT / "python" / "viz" / "rv_far_view.py")), \
        "the splat render library does not import the object memory"
    files = [p for sub in ("python", "scripts") for p in (ROOT / sub).rglob("*.py")]
    mods = {".".join(p.relative_to(ROOT).with_suffix("").parts): p for p in files}
    for p in files:
        if p.parent.name == "scripts":
            mods.setdefault(p.stem, p)
    keys = ("heartbeat", "aeb", "engage", "actuat", "supervis", "deadman", "watchdog")
    roots = ["python.perception.pipeline", "python.planning.path_predictor", "python.perception.cipv",
             "python.control.actuate", "python.control.engage_io", "python.run_vision"]
    roots += [m for m, p in mods.items() if any(k in p.name.lower() for k in keys) and not p.name.startswith("test_")]
    missing = [r for r in roots[:6] if r not in mods]
    assert not missing, missing
    seen, stack, hits = set(), list(roots), []
    while stack:
        m = stack.pop()
        if m in seen or m not in mods:
            continue
        seen.add(m)
        for d in _imports(mods[m]):
            if "rv_hidden_bev" in d or "rv_far_preview" in d:
                hits.append((m, d))
            if d in mods:
                stack.append(d)
    assert len(seen) > 6 and not hits, hits


# ----------------------------------------------------------------------------------------------- G4
def g4_seen_beats_guess():
    from python.viz import rv_hidden_bev as R
    g = R.SeenOverGuess()
    xy = np.array([[0.1, 0.1], [10.2, -3.3], [50.0, 7.7]])
    G1, G2, S1, S2 = (np.full((3, 3), c, np.uint8) for c in (10, 20, 200, 210))
    g.put(xy, G1, seen=False)
    rgb, st = g.get(xy)
    assert (st == R.GUESS).all() and (rgb == 10).all()
    g.put(xy, G2, seen=False)
    rgb, st = g.get(xy)
    assert (rgb == 10).all(), "a guess is world-anchored: a later guess does not flicker it"
    g.put(xy[:2], S1[:2], seen=True)
    rgb, st = g.get(xy)
    assert list(st) == [R.SEEN, R.SEEN, R.GUESS] and (rgb[:2] == 200).all(), "seen replaces the guess"
    g.put(xy, G2, seen=False)
    rgb, st = g.get(xy)
    assert (rgb[:2] == 200).all() and list(st[:2]) == [R.SEEN, R.SEEN], "a guess never overwrites a seen cell"
    g.put(xy[:1], S2[:1], seen=True)
    assert (g.get(xy[:1])[0] == 210).all(), "a newer real view updates a seen cell"
    _, st = g.get(np.array([[-99.0, -99.0]]))
    assert st[0] == R.NONE


def g4_seen_beats_guess_property():
    from python.viz import rv_hidden_bev as R
    rng = np.random.default_rng(7)
    g = R.SeenOverGuess()
    cells = rng.uniform(-20, 20, (60, 2))
    last_seen = {}
    for step in range(600):
        idx = rng.choice(60, size=rng.integers(1, 12), replace=False)
        seen = bool(rng.random() < 0.3)
        col = rng.integers(0, 256, (len(idx), 3)).astype(np.uint8)
        g.put(cells[idx], col, seen=seen)
        if seen:
            for k, c in zip(idx, col):
                last_seen[int(k)] = c.copy()
        rgb, st = g.get(cells)
        for k, c in last_seen.items():
            assert st[k] == R.SEEN and np.array_equal(rgb[k], c), (step, k)


def g4_cap_evicts_guesses_before_seen():
    from python.viz import rv_hidden_bev as R
    g = R.SeenOverGuess(max_cells=100)
    seen_xy = np.stack([np.arange(60) * 1.0, np.zeros(60)], 1)
    g.put(seen_xy, np.full((60, 3), 9, np.uint8), seen=True)
    guess_xy = np.stack([np.arange(200) * 1.0, np.full(200, 50.0)], 1)
    g.put(guess_xy, np.full((200, 3), 1, np.uint8), seen=False)
    assert len(g) <= 100
    _, st = g.get(seen_xy)
    assert (st == R.SEEN).all(), "seen cells survive the cap while guesses exist"


# ----------------------------------------------------------------------------------------------- G5
def g5_hard_caps():
    from python.viz import rv_hidden_bev as R
    mem = R.HiddenObjectBev(max_cells=50)
    for k in range(20):
        p = np.stack([np.arange(10) * 1.0 + 100 * k, np.zeros(10), np.full(10, 0.8)], 1)
        mem.observe(p, np.ones(10, bool), float(k))
    assert len(mem) == 50, len(mem)
    assert mem.cells(19.0)[2].min() >= 15.0, "over the cap the oldest cells go first"
    assert mem.nbytes <= 50 * R.HIDDEN_BYTES_PER_CELL
    assert R.HIDDEN_MAX_CELLS * R.HIDDEN_BYTES_PER_CELL <= 64 * 2**20, "object memory steady state <= 64 MiB"
    assert R.GUESS_MAX_CELLS * R.GUESS_BYTES_PER_CELL <= 64 * 2**20
    bev = mem.bev(19.0, lambda q: q)
    assert bev.dtype == np.float32 and bev.shape == R.BEV_SHAPE and float(bev.min()) >= 0.0 and float(bev.max()) <= 1.0


# ----------------------------------------------------------------------------------------------- Skeptic minors
# Early-clear rule (rv_hidden_bev docstring / Skeptic finding 1): a cell clears early only when >= 2 ground points in
# the same 0.25 deg azimuth bin lie more than 1 m beyond it. Implementation: clear iff
#   reach[bin(cell centre)] > range(cell centre) + 1.0,  reach = 2nd-farthest ground range in that bin (-inf if < 2 pts).
# Geometry: eye at (0, 0); one vehicle point at (0.25, 20.25) stamps the cell whose centre is (0.25, 20.25)
# (range cr, bin 722 of 1440). Ground points are placed on rays from the eye at exact range offsets from cr.
def _az(xy):
    from python.viz import rv_hidden_bev as R
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    b = (np.floor((np.arctan2(xy[:, 0], xy[:, 1]) + np.pi) / (2.0 * np.pi) * R.HIDDEN_AZ_BINS).astype(np.int64)
         % R.HIDDEN_AZ_BINS)
    return b, np.hypot(xy[:, 0], xy[:, 1])


def _rot(p, deg):
    t = math.radians(deg)
    return np.array([p[0] * math.cos(t) + p[1] * math.sin(t), -p[0] * math.sin(t) + p[1] * math.cos(t)])


def _carve_case(ground_pts):
    """Stamp one vehicle cell, then one tick of ground-only points. Returns (kept cell count, centre bin, ground bins)."""
    from python.viz import rv_hidden_bev as R
    mem = R.HiddenObjectBev()
    mem.observe(np.array([[0.25, 20.25, 0.8]]), np.array([True]), 0.0)
    assert len(mem) == 1
    cen = mem.cells(0.0)[0][:, :2]
    assert np.allclose(cen[0], [0.25, 20.25]), cen
    g = np.array([[x, y, 0.0] for x, y in ground_pts], np.float64).reshape(-1, 3)
    mem.observe(g, np.zeros(len(g), bool), 0.1, eye_xy=(0.0, 0.0), ground=np.ones(len(g), bool))
    return len(mem), int(_az(cen)[0][0]), _az(g[:, :2])[0].tolist() if len(g) else []


def _ray_pts(offsets_m, rot_deg=0.0):
    c = np.array([0.25, 20.25])
    cr = float(np.hypot(*c))
    u = c / cr
    return [_rot(u * (cr + d), rot_deg) for d in offsets_m], cr


def g6_early_clear_count_boundary_1_vs_2_points():
    pts, _ = _ray_pts([5.0, 6.0])
    kept, cb, gb = _carve_case(pts[:1])
    assert gb == [cb], (cb, gb)
    assert kept == 1, "1 ground point > 1 m beyond, same bin: must NOT clear"
    kept, cb, gb = _carve_case(pts)
    assert gb == [cb, cb], (cb, gb)
    assert kept == 0, "2 ground points > 1 m beyond, same bin: clears"
    # the 2nd-farthest decides: one far point + one only 0.5 m beyond is not 2 points > 1 m beyond
    pts, _ = _ray_pts([0.5, 6.0])
    kept, _, _ = _carve_case(pts)
    assert kept == 1, "only 1 of 2 ground points is > 1 m beyond: must NOT clear"
    # 3 points: exactly 2 of them > 1 m beyond (the 2nd-farthest decides, not the nearest) -> clears
    pts, _ = _ray_pts([0.2, 5.0, 6.0])
    kept, cb, gb = _carve_case(pts)
    assert gb == [cb] * 3 and kept == 0, "3 ground points, 2 of them > 1 m beyond, same bin: clears"


def g6_early_clear_distance_boundary_1m():
    from python.viz import rv_hidden_bev as R
    assert R.HIDDEN_SEE_THROUGH_M == 1.0 and R.HIDDEN_SEE_THROUGH_MIN_PTS == 2
    pts, cr = _ray_pts([1.0, 3.0])
    got = float(np.hypot(*pts[0])) - cr
    assert got == 1.0, ("fixture: ground point exactly 1.0 m beyond", got)
    kept, _, _ = _carve_case(pts)
    assert kept == 1, "2 ground points, nearer one exactly 1.0 m beyond: must NOT clear (strict >)"
    pts, cr = _ray_pts([1.0, 1.0])
    kept, _, _ = _carve_case(pts)
    assert kept == 1, "2 ground points exactly 1.0 m beyond: must NOT clear"
    pts, cr = _ray_pts([1.001, 3.0])
    got = float(np.hypot(*pts[0])) - cr
    assert got > 1.0, got
    kept, _, _ = _carve_case(pts)
    assert kept == 0, "2 ground points just over 1.0 m beyond (1.001 m): clears"


def g6_early_clear_needs_same_bearing_bin():
    from python.viz import rv_hidden_bev as R
    assert R.HIDDEN_AZ_BINS == 1440, "0.25 deg bins"
    # adjacent bin on each side: smallest rotation that leaves the cell's bin (computed, not assumed)
    c = np.array([0.25, 20.25])
    cb0 = int(_az(c)[0][0])
    for sgn in (1.0, -1.0):
        d = next(sgn * k * 0.005 for k in range(1, 200) if int(_az(_rot(c, sgn * k * 0.005))[0][0]) != cb0)
        pts, _ = _ray_pts([5.0, 6.0], rot_deg=d)
        kept, cb, gb = _carve_case(pts)
        assert cb == cb0 and all(b != cb for b in gb), (d, cb, gb)
        assert kept == 1, ("2 ground points > 1 m beyond in the adjacent bin: must NOT clear", d, gb)
    # split: one point in the cell's bin, one in the adjacent bin -> only 1 in the same bin
    a, _ = _ray_pts([5.0])
    d = next(k * 0.005 for k in range(1, 200) if int(_az(_rot(c, k * 0.005))[0][0]) != cb0)
    b, _ = _ray_pts([6.0], rot_deg=d)
    kept, cb, gb = _carve_case(a + b)
    assert sorted(gb) != [cb, cb] and kept == 1, ("1 point same bin + 1 adjacent bin: must NOT clear", gb)
    # same bin but rotated inside it still clears (bin membership, not exact angle)
    pts, _ = _ray_pts([5.0, 6.0], rot_deg=-0.1)
    kept, cb, gb = _carve_case(pts)
    if gb == [cb, cb]:
        assert kept == 0, "-0.1 deg stays in the cell's bin here: clears"


def g6_early_clear_ignores_ground_in_front():
    pts, _ = _ray_pts([-10.0, -5.0])
    kept, cb, gb = _carve_case(pts)
    assert gb == [cb, cb] and kept == 1, "2 ground points in front of the cell, same bin: must NOT clear"
    pts, _ = _ray_pts([0.0, -5.0])
    kept, _, _ = _carve_case(pts)
    assert kept == 1, "ground at the cell's own range: must NOT clear"
    pts, _ = _ray_pts([-5.0, 6.0])
    kept, _, _ = _carve_case(pts)
    assert kept == 1, "1 ground point beyond + 1 in front: must NOT clear"


def g6_bev_objects_off_by_default_no_flag_run():
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("g6_default_off", "cv2 not installed")
        return
    import inspect
    import json
    import rv_far_preview as P
    import test_rv_far_preview as TP
    assert inspect.signature(P.make_enhance).parameters["bev_objects"].default is False
    assert P.parse_args(["--clip", "x", "--out", "y", "--start", "0"]).bev_objects is False, "CLI default off"
    tmp = Path(tempfile.mkdtemp(prefix="rvhid_off_"))
    try:
        clip_dir = TP.build_clip(tmp)
        clip = P.Clip(clip_dir)
        assert P.make_enhance(clip).objects is None, "make_enhance default: no object memory"
        base = ["--clip", str(clip_dir), "--start", "2", "--frames", "2", "--stills", "0",
                "--width", "160", "--height", "90", "--fps", "10"]
        out = tmp / "out_noflag"
        P.main(base + ["--out", str(out)])
        assert not (out / "bev").exists(), "no-flag run writes no bev/ output"
        fr = json.loads((out / "metrics.json").read_text())["frames"]
        assert fr and not any("bev_object_cells" in m for m in fr), "no-flag run records no BEV object cells"
        assert json.loads((out / "metrics.json").read_text())["layers"]["bev_objects"] is False
        out_on = tmp / "out_flag"
        P.main(base + ["--out", str(out_on), "--bev-objects"])
        assert sorted(p.name for p in (out_on / "bev").glob("*.png")) == ["0000.png", "0001.png"], \
            "control: --bev-objects writes bev/NNNN.png (so the no-flag check is not vacuous)"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def g6_legacy_with_bev_objects_is_not_silently_dropped():
    """Skeptic nit: --legacy --bev-objects gave no BEV and said nothing. It must warn (or be rejected), and the
    legacy output itself must stay as it is."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("g6_legacy_bev", "cv2 not installed")
        return
    import contextlib
    import io
    import rv_far_preview as P
    import test_rv_far_preview as TP
    tmp = Path(tempfile.mkdtemp(prefix="rvhid_leg_"))
    try:
        clip_dir = TP.build_clip(tmp)
        base = ["--clip", str(clip_dir), "--start", "2", "--frames", "2", "--stills", "0",
                "--width", "160", "--height", "90", "--fps", "10"]

        def run(name, extra):
            err = io.StringIO()
            rc = 0
            with contextlib.redirect_stderr(err):
                try:
                    P.main(base + ["--out", str(tmp / name)] + extra)
                except SystemExit as e:
                    rc = e.code
            return rc, err.getvalue()

        rc, err_plain = run("legacy", ["--legacy"])
        assert rc in (0, None) and "bev-objects" not in err_plain, ("plain --legacy unchanged, no warning", rc, err_plain)
        rc, err_both = run("legacy_bev", ["--legacy", "--bev-objects"])
        rejected = rc not in (0, None)
        warned = "warning" in err_both.lower() and "--bev-objects" in err_both and "--legacy" in err_both
        assert rejected or warned, ("--legacy --bev-objects drops the BEV silently: expected a warning or a rejection",
                                    rc, err_both)
        if not rejected:
            assert not (tmp / "legacy_bev" / "bev").exists()
            a = sorted((tmp / "legacy" / "frames").glob("*.png"))
            b = sorted((tmp / "legacy_bev" / "frames").glob("*.png"))
            assert a and [p.read_bytes() for p in a] == [p.read_bytes() for p in b], "legacy frames unchanged by the warning"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    for fn in (g1_horizon_is_one_15s_constant, g1_world_memory_expiry_pinned_at_15s,
               g2_occluded_car_persists_in_bev_then_expires, g2_live_only_would_leave_a_blank,
               g2_seen_through_drops_visible_car_never_dropped, g2_deterministic,
               g3_render_byte_identical_with_hidden_tracks, g3_render_library_and_driving_path_never_reach_object_memory,
               g4_seen_beats_guess, g4_seen_beats_guess_property, g4_cap_evicts_guesses_before_seen, g5_hard_caps,
               g6_early_clear_count_boundary_1_vs_2_points, g6_early_clear_distance_boundary_1m,
               g6_early_clear_needs_same_bearing_bin, g6_early_clear_ignores_ground_in_front,
               g6_bev_objects_off_by_default_no_flag_run,
               g6_legacy_with_bev_objects_is_not_silently_dropped):
        check(fn)
    if FAILS:
        print("test_rv_hidden_bev: FAILED", len(FAILS), FAILS)
        return 1
    print("test_rv_hidden_bev: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
