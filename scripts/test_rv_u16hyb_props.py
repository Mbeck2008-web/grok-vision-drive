"""Property / fuzz gate for the RV depth codec pixlean_u16hyb (Breaker, GVD swarm-4). TEST ONLY: no codec code is changed.

Black-box on the codec's public API (encode / decode / reference / blob_nbytes). The codec module is a parameter:
    RV_CODEC=python.viz.rvcomp.pixlean_u16hyb   (default)
so the same file is rerun UNCHANGED on a replacement codec sha.  RV_PROPS_EXAMPLES scales the hypothesis example counts.
Only properties that PASS on fb8fc3a live here; confirmed defects live in swarm-4/rv_compress/counterexamples.py.
Mode-byte checks (T, M, B) read blob["cams"][cid]["mode"]; if a codec drops the field they print SKIP, never PASS.

Spec under test: depth rint (half-even) to planar 1 cm grid, planar err <= 0.005 m vs f64 ref; xyz err per px <= 0.005*|ray|/z + 1e-9;
NaN/+-inf/<=0/sky never decoded; u24cm iff escapes > kept/8 (strict) and max quantized <= 167,772.15 m; <= 9.15 B/pt + 1 B/cam-frame;
foot = f16 of raw f64 foot, rel err <= 4.9e-4 in the f16 normal range.
Camera: pos z=5 m, fwd +Y, so planar depth of a decoded point == pts[:,1] and the ego-body cut can never trigger (it needs d <= 2.4 m AND z in [0.15,1.6]).
"""
from __future__ import annotations
import importlib, io, math, os, pickle, sys
from pathlib import Path
import numpy as np
from hypothesis import given, settings, strategies as st, HealthCheck

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HY = importlib.import_module(os.environ.get("RV_CODEC", "python.viz.rvcomp.pixlean_u16hyb"))
F = HY.F
EX = float(os.environ.get("RV_PROPS_EXAMPLES", "1"))
U24_MAX_M = ((1 << 24) - 1) / 100.0
U32_MAX_M = ((1 << 32) - 1) / 100.0
F16_NORMAL_MIN = 6.103515625e-05
res = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True); res.append(bool(cond))
def skip(name, why): print("SKIP " + name, why, flush=True)
def S(n): return settings(derandomize=True, database=None, max_examples=max(5, int(n * EX)), deadline=None,
                           suppress_health_check=list(HealthCheck))

def mk_cam(w=32, h=24, f=400.0, z=5.0, cid="main"):
    return F.CameraPose(cam_id=cid, pos=(0.0, 0.0, z), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fwd=(0.0, 1.0, 0.0),
                        width=w, height=h, fx=f, fy=f, cx=w / 2, cy=h / 2, near_m=0.1, far_m=1e6)
def mk_frame(cam, depth, keep=None):
    h, w = depth.shape
    return F.SourceFrame(cam=cam, rgb=np.zeros((h, w, 3), np.uint8), depth_m=depth, keep_mask=keep, stride=1, labels=None)
def valid_mask(depth, keep=None):
    with np.errstate(invalid="ignore"):
        v = np.isfinite(depth) & (depth > 0)
    return v if keep is None else v & keep

def roundtrip(depth, cid="main", f=400.0, keep=None, pickled=False):
    h, w = depth.shape
    items = [(cid, mk_frame(mk_cam(w, h, f, cid=cid), depth, keep), None)]
    b = HY.encode(items)
    if pickled:
        b = pickle.loads(pickle.dumps(b))
    try:
        ref = HY.reference(items)
    except ValueError:      # fb8fc3a: reference() cannot build an empty cloud (np.concatenate([])); see counterexamples.py R1
        ref = None
    return items, b, HY.decode(b), ref

def grid_depth(depth, o, keep=None, cam_index=None):
    """decoded planar depth scattered back to HxW (NaN where nothing decoded); single-cam frames."""
    v = valid_mask(depth, keep)
    out = np.full(depth.shape, np.nan)
    rows = o["pts"][:, 1]
    assert rows.shape[0] == int(v.sum()), (rows.shape, int(v.sum()))
    out[v] = rows
    return out

def scene(vals, base=20.0, h=24, w=32, row=12):
    d = np.full((h, w), base)
    d[row, :len(vals)] = np.asarray(vals, np.float64)
    return d

def ray_norm(w, h, f):
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    X = (xs + 0.5 - w / 2) / f; Y = -(ys + 0.5 - h / 2) / f
    return np.sqrt(1 + X * X + Y * Y)

def mode_of(b, cid="main"):
    cb = b["cams"][cid]
    return int(cb["mode"][0]) if "mode" in cb else None

# ---------------------------------------------------------------- Q: off-grid depth (hypothesis)
print("codec:", HY.__name__)
@given(st.lists(st.one_of(st.floats(2.5, 655.0), st.floats(0.01, 655.0).map(lambda x: round(x, 2) + 0.005)), min_size=1, max_size=24))
@S(300)
def prop_q_offgrid(vals):
    d = scene(vals); items, b, o, ref = roundtrip(d)
    g = grid_depth(d, o)
    e = np.abs(g - d)
    assert np.nanmax(e) <= 0.005 + 1e-12, (vals, float(np.nanmax(e)))
def run_prop(name, fn):
    try: fn(); check(name, True)
    except Exception as ex: check(name, False, f"{type(ex).__name__}: {str(ex)[:300]}")

run_prop("Q1 off-grid + near-tie depth in [2.5,655] m: planar err <= 0.005 (+1e-12)", prop_q_offgrid)

@given(st.lists(st.floats(0.0050001, 2.5), min_size=1, max_size=24))
@S(150)
def prop_q_low(vals):
    d = scene(vals); items, b, o, ref = roundtrip(d)
    assert np.nanmax(np.abs(grid_depth(d, o) - d)) <= 0.005 + 1e-12, vals
run_prop("Q2 depth in (0.005,2.5] m: planar err <= 0.005 (v2: raw <= 0.005 m is a sentinel, see S1)", prop_q_low)

# on-grid recorded-like input
@given(st.lists(st.integers(1, 65535), min_size=1, max_size=24))
@S(150)
def prop_ongrid(cms):
    d = scene(np.array(cms) / 100.0); items, b, o, ref = roundtrip(d)
    assert np.nanmax(np.abs(grid_depth(d, o) - d)) <= 3e-5, cms
run_prop("Q3 on-grid (recorded-like) depth <= 655.35 m round-trips within 0.003 cm", prop_ongrid)

# per-pixel xyz bound + per-cam bound, three cameras
for cid, (w, h, f) in {"narrow": (64, 48, 635.0), "main": (64, 48, 392.5), "wide": (64, 36, 92.0)}.items():
    rng = np.random.default_rng(5)
    base = 3.0 + 600.0 * rng.random((h, w))
    base = base + rng.uniform(-0.005, 0.005, (h, w))
    items, b, o, ref = roundtrip(base, cid=cid, f=f)
    rn = ray_norm(w, h, f)
    xyz_err = np.linalg.norm(o["pts"] - ref["pts"], axis=1).reshape(h, w)
    dep_err = np.abs(o["pts"][:, 1] - ref["pts"][:, 1]).reshape(h, w)
    th = math.acos(1 / rn.max())
    check(f"X1 [{cid}] per-px xyz err <= depth_err*|ray|/z + 1e-9", bool((xyz_err <= dep_err * rn + 1e-9).all()), f"max xyz {xyz_err.max()*100:.4f} cm")
    check(f"X2 [{cid}] xyz max <= 0.005/cos(theta_max)={0.005/math.cos(th)*100:.3f} cm", bool(xyz_err.max() <= 0.005 / math.cos(th) + 1e-9),
          f"max {xyz_err.max()*100:.4f} cm, theta_max {math.degrees(th):.2f} deg")
    check(f"X3 [{cid}] density decoded == reference == H*W", o["pts"].shape[0] == ref["pts"].shape[0] == h * w)

# dtype / finiteness of decoder real output
d = scene([700.0, 90000.0, 5.0]); items, b, o, ref = roundtrip(d)
check("D1 decoder output dtypes: pts f64, foot f64, finite", o["pts"].dtype == np.float64 and o["foot"].dtype == np.float64
      and bool(np.isfinite(o["pts"]).all() and np.isfinite(o["foot"]).all()), f"{o['pts'].dtype} {o['foot'].dtype}")

# ---------------------------------------------------------------- E: escapes
cmv = np.arange(65536, 131072 * 100 + 1, 997, dtype=np.int64)          # on-grid cm values 655.36 .. 2^17 m
cmv = np.concatenate([cmv, np.arange(13107200 - 3000, 13107200 + 1)])
dd = cmv / 100.0
dd = dd[: (dd.size // 24) * 24].reshape(-1, 24)
d = np.full((24, 32), 20.0); worst = 0.0
for chunk in dd:
    d[12, :24] = chunk
    items, b, o, ref = roundtrip(d)
    worst = max(worst, float(np.nanmax(np.abs(grid_depth(d, o) - d))))
check("E1 on-grid escapes 655.36..2^17 m (u16esc, escapes<=kept/8): planar err <= 0.005", worst <= 0.005, f"max {worst*100:.4f} cm")
items, b, o, ref = roundtrip(scene([131072.0]))
check("E2 exactly 2^17 m = 131072.0 round-trips within 0.5 cm", abs(o["pts"][12 * 32, 1] - 131072.0) <= 0.005, f"got {o['pts'][12*32,1]!r}")
items, b, o, ref = roundtrip(scene([131071.99, 131072.0]))
check("E3 2^17 -/+ 1 cm: 131071.99 within 0.5 cm", abs(o["pts"][12 * 32, 1] - 131071.99) <= 0.005, f"got {o['pts'][12*32,1]!r}")
# near points unaffected by a far pixel in the same cam
rng = np.random.default_rng(3); nearb = 3.0 + 40.0 * rng.random((24, 32)) + rng.uniform(-0.005, 0.005, (24, 32))
d1 = nearb.copy(); d2 = nearb.copy(); d2[0, 0] = 700.0
g1 = grid_depth(d1, roundtrip(d1)[2]); g2 = grid_depth(d2, roundtrip(d2)[2])
m = np.ones(d1.shape, bool); m[0, 0] = False
check("E4 one 700 m pixel among near points: near decode bit-identical to no-escape frame, err <= 0.005",
      bool(np.array_equal(g1[m], g2[m]) and np.abs(g2[m] - d2[m]).max() <= 0.005 + 1e-12), f"near max err {np.abs(g2[m]-d2[m]).max()*100:.4f} cm")

# ---------------------------------------------------------------- N: sentinels, degenerate frames
h, w = 24, 32
d = scene([700.0, 90000.0, 800.0]); d[3, 5:15] = np.nan; d[4, 5:15] = np.inf; d[5, 5:15] = -np.inf; d[6, 5:15] = 0.0; d[7, 5:15] = -2.0
d[8, 5:15] = -0.0; d[9, 5:8] = np.nan                                  # NaN adjacent to escapes (row 12 holds escapes)
d[12, 5:7] = np.nan; keep = np.ones((h, w), bool); keep[10, 5:15] = False
for pk in (False, True):
    items, b, o, ref = roundtrip(d, keep=keep, pickled=pk)
    v = valid_mask(d, keep)
    check(f"N1 sentinels (NaN/+-inf/<=0/-0.0/sky, NaN beside escapes){' pickled' if pk else ''}: decoded == #valid, all finite, depth matches",
          o["pts"].shape[0] == int(v.sum()) == ref["pts"].shape[0] and bool(np.isfinite(o["pts"]).all())
          and float(np.nanmax(np.abs(grid_depth(d, o, keep) - d))) <= 0.005 + 1e-12)
for name, dep in (("empty (all NaN)", np.full((h, w), np.nan)), ("all +inf", np.full((h, w), np.inf)), ("all zero", np.zeros((h, w))), ("all negative", np.full((h, w), -1.0))):
    items, b, o, ref = roundtrip(dep)
    check(f"N2 {name} frame: no cam stored, decode has 0 points", len(b["cams"]) == 0 and o["pts"].shape[0] == 0, f"cams {len(b['cams'])} pts {o['pts'].shape}")
items, b, o, ref = roundtrip(np.full((h, w), 20.0), keep=np.zeros((h, w), bool))
check("N3 all-sky (keep all False): no cam stored, 0 points", len(b["cams"]) == 0 and o["pts"].shape[0] == 0)
for nm, val in (("700 m", 700.0), ("5 m", 5.0), ("90 km", 90000.0)):
    dep = np.full((h, w), np.nan); dep[7, 9] = val; items, b, o, ref = roundtrip(dep)
    check(f"N4 single pixel {nm}: 1 point, err <= 0.005", o["pts"].shape[0] == 1 and abs(o["pts"][0, 1] - val) <= 0.005, f"{o['pts'][:,1]}")
dep = np.array([[12.34]]); items, b, o, ref = roundtrip(dep)
check("N5 1x1 frame decodes", o["pts"].shape[0] == 1 and abs(o["pts"][0, 1] - 12.34) <= 0.005)

# ---------------------------------------------------------------- T/M/B: hybrid threshold, mixed modes, bytes
def esc_frame(nk, nesc, esc_depth=700.0, h=64, w=80, seed=1):
    """h*w (64x80) frame with exactly nk kept pixels (rest NaN) of which exactly nesc are > 655.35 m on-grid escapes"""
    rng = np.random.default_rng(seed)
    d = np.full(h * w, np.nan); idx = rng.permutation(h * w)[:nk]
    d[idx] = np.round(5.0 + 100.0 * rng.random(nk), 2)
    d[idx[:nesc]] = esc_depth
    return d.reshape(h, w)

if mode_of(roundtrip(esc_frame(4800, 10))[1]) is None:
    skip("T hybrid threshold", "codec blob has no mode field")
else:
    ok = True; info = []
    for nk in (4800, 4803, 4799, 4801, 4807):
        for k in range(max(nk // 8 - 2, 0), nk // 8 + 3):
            d = esc_frame(nk, k); items, b, o, ref = roundtrip(d, pickled=True)
            exp = 1 if 8 * k > nk else 0
            got = mode_of(b)
            if got != exp: ok = False; info.append((nk, k, got, exp))
            if o["pts"].shape[0] != nk or float(np.nanmax(np.abs(grid_depth(d, o) - d))) > 0.005 + 1e-12: ok = False; info.append(("err", nk, k))
    check("T1 mode byte: u24cm iff 8*escapes > kept (strict), nk in {4799,4800,4801,4803,4807}, kept/8 -2..+2, survives pickle, depths decode", ok, info[:3])
    d = esc_frame(4800, 600); b = roundtrip(d)[1]
    check("T2 exactly kept/8 escapes (600/4800) stays u16esc; 601 -> u24cm", mode_of(b) == 0 and mode_of(roundtrip(esc_frame(4800, 601))[1]) == 1)
    mb = roundtrip(esc_frame(4800, 601))[1]["cams"]["main"]["mode"]
    check("T3 mode is uint8 shape (1,)", mb.dtype == np.uint8 and mb.shape == (1,))
    # U24 range guard
    d = esc_frame(4800, 700, esc_depth=U24_MAX_M); items, b, o, ref = roundtrip(d)
    check("T4 >1/8 escapes at exactly 167,772.15 m (=U24 max) -> u24cm, exact", mode_of(b) == 1 and abs(np.nanmax(np.abs(grid_depth(d, o) - d))) <= 1e-9)
    d = esc_frame(4800, 700, esc_depth=700.0); d[np.nonzero(~np.isnan(d))[0][0], np.nonzero(~np.isnan(d))[1][0]] = 1e6
    items, b, o, ref = roundtrip(d)
    check("T5 >1/8 escapes but one pixel at 1e6 m (> U24 max): not u24cm (mode 0), still finite", mode_of(b) == 0 and bool(np.isfinite(o["pts"]).all()))
    for v, tag in ((U24_MAX_M + 0.01, "2^24 cm = 167,772.16"), (U24_MAX_M + 0.02, "2^24+1 cm"), (U24_MAX_M - 0.01, "2^24-1 cm -1")):
        d = esc_frame(4800, 700, esc_depth=700.0); ii = np.nonzero(~np.isnan(d)); d[ii[0][0], ii[1][0]] = v
        items, b, o, ref = roundtrip(d)
        got = grid_depth(d, o); e = float(np.nanmax(np.abs(got - d)))
        want_mode = 1 if v <= U24_MAX_M + 1e-9 else 0
        check(f"T6 >1/8 escapes + one px at {tag}: mode {want_mode} and every depth within 0.005 (no u24 wrap)", mode_of(b) == want_mode and e <= 0.005 + 1e-12, f"mode {mode_of(b)} max err {e*100:.4f} cm")
    # u16 range boundary: 65535 cm (655.35 m) is NOT an escape, 65536 cm (655.36 m) IS
    for v, k_, want, tag in ((655.36, 600, 0, "600/4800 at exactly 655.36 m"), (655.36, 601, 1, "601/4800 at exactly 655.36 m"), (655.35, 4800, 0, "100% at 655.35 m (not escapes)")):
        d = esc_frame(4800, k_, esc_depth=v); items, b, o, ref = roundtrip(d)
        nb = HY.blob_nbytes(b)
        check(f"T7 u16 boundary {tag}: mode {want}, depth within 0.005, bytes <= 9.15 B/pt + 1", mode_of(b) == want and float(np.nanmax(np.abs(grid_depth(d, o) - d))) <= 0.005 + 1e-12 and nb <= 9.15 * 4800 + 1,
              f"mode {mode_of(b)} {nb/4800:.4f} B/pt")
    # mixed frame: narrow u24cm, main u16esc, wide u24cm; header round-trip through pickle
    cams = {}; dd = {}
    items = []
    for cid, nesc, f in (("narrow", 700, 635.0), ("main", 100, 392.5), ("wide", 3000, 92.0)):
        dpt = esc_frame(4800, nesc, seed={"narrow": 11, "main": 22, "wide": 33}[cid]); dd[cid] = dpt
        items.append((cid, mk_frame(mk_cam(80, 64, f, cid=cid), dpt), None))
    b = pickle.loads(pickle.dumps(HY.encode(items))); o = HY.decode(b)
    modes = {c: mode_of(b, c) for c in b["cams"]}
    check("M1 mixed frame header: narrow=1 main=0 wide=1 after pickle", modes == {"narrow": 1, "main": 0, "wide": 1}, str(modes))
    errs = []
    for k, cid in enumerate(("narrow", "main", "wide")):
        sel = o["cam_index"] == F.RV_FAR_RIG.index(cid)
        v = valid_mask(dd[cid]); gd = np.full(dd[cid].shape, np.nan); gd[v] = o["pts"][sel, 1]
        errs.append(float(np.nanmax(np.abs(gd - dd[cid]))))
    check("M2 mixed frame: every cam decodes within 0.005 of its own raw depth", max(errs) <= 0.005 + 1e-12, f"{[round(e*100,4) for e in errs]} cm")

print("\nbytes (4800-kept 64x80 frame, escapes on-grid 700 m):")
ok = True
for frac in (0.0, 0.124, 0.125, 0.126, 0.5, 1.0):
    nk = 4800; k = int(round(frac * nk)); d = esc_frame(nk, k)
    items, b, o, ref = roundtrip(d)
    nb = HY.blob_nbytes(b); m = mode_of(b)
    print(f"  esc {100*k/nk:5.1f}% ({k}) mode {m}: {nb} B = {nb/nk:.4f} B/pt (bound 9.15*nk+1 = {9.15*nk+1:.0f})")
    ok &= nb <= 9.15 * nk + 1
check("B1 bytes <= 9.15 B/pt + 1 B for 0/12.4/12.5/12.6/50/100% escapes", ok)

# ---------------------------------------------------------------- Foot
@given(st.lists(st.floats(0.05, 3000.0), min_size=24, max_size=24), st.sampled_from([92.0, 392.5, 635.0]))
@S(150)
def prop_foot(vals, f):
    d = scene(vals); items, b, o, ref = roundtrip(d, f=f)
    rf = ref["foot"]; df = o["foot"]
    nm = (rf >= F16_NORMAL_MIN) & (rf <= 65504)
    rel = np.abs(df[nm] - rf[nm]) / rf[nm]
    assert rel.max() <= 4.9e-4, float(rel.max())
    assert np.array_equal(df, rf.astype(np.float16).astype(np.float64)) or (~nm).any()
run_prop("FT1 foot rel err vs raw-f64 foot <= 4.9e-4 (raw foot in f16 normal range, depth 0.05..3000 m)", prop_foot)
rng = np.random.default_rng(9)
for lo, hi, nm in ((2.5, 10, "<10 m"), (10, 50, "10-50 m"), (50, 600, ">=50 m")):
    for f in (92.0, 392.5, 635.0):
        d = rng.uniform(lo, hi, (48, 64)) + rng.uniform(-0.005, 0.005, (48, 64))
        items, b, o, ref = roundtrip(d, f=f)
        rel = np.abs(o["foot"] - ref["foot"]) / ref["foot"]
        print(f"  foot bucket {nm:8s} f={f:6.1f}: max rel {rel.max():.3e}  min foot {o['foot'].min():.3e}")
        check(f"FT2 foot bucket {nm} f={f}: max rel <= 4.9e-4 and min foot >= f16 normal min 6.1e-5", bool(rel.max() <= 4.9e-4 and o["foot"].min() >= F16_NORMAL_MIN))
d = scene([0.1] * 8 + [0.5] * 8 + [3.0] * 8); items, b, o, ref = roundtrip(d, f=635.0)
check("FT3 narrow cam, depth >= 0.1 m: min decoded foot in f16 normal range", bool(o["foot"].min() >= F16_NORMAL_MIN), f"min {o['foot'].min():.3e}")

# ---------------------------------------------------------------- v2 (ruling 12-08): sentinel path + u32 escapes. Pass on d310013, NOT on fb8fc3a.
def n_rows(depth, f=400.0, keep=None):
    items, b, o, ref = roundtrip(depth, f=f, keep=keep); return o["pts"].shape[0], o, b

@given(st.lists(st.one_of(st.floats(1e-300, 0.005), st.sampled_from([0.005, 0.0049999999, 0.004999, 1e-9, 5e-324])), min_size=1, max_size=24))
@S(120)
def prop_s1(vals):
    n, o, b = n_rows(scene(vals))
    assert n == 24 * 32 - len(vals), (n, vals)             # every raw depth <= 0.005 m (rint == 0 cm) is dropped, none aliased
    assert bool((o["pts"][:, 1] >= 0.01 - 1e-12).all()), float(o["pts"][:, 1].min())
run_prop("S1 raw depth in (0,0.005] m (rint -> 0 cm): sentinel, never decoded, no 1 cm floor", prop_s1)

@given(st.lists(st.one_of(st.floats(U32_MAX_M + 0.006, 1e17), st.sampled_from([U32_MAX_M + 0.01, U32_MAX_M + 0.02, 1e8, 9.3e16, 1e17])), min_size=1, max_size=24))
@S(120)
def prop_s2(vals):
    # f=1e13: raw foot <= 6*depth/f <= 6e4 < 65504 up to 1e17 m, so ONLY the u32 / int64 sentinel can drop these pixels (not the C6 foot sentinel)
    n, o, b = n_rows(scene(vals), f=1e13)
    assert n == 24 * 32 - len(vals), (n, vals)             # above u32 cm max (or int64-overflow range): dropped, never aliased to a small depth
    assert bool((np.abs(o["pts"][:, 1] - 20.0) <= 0.005).all())
run_prop("S2 raw depth > u32 max 42,949,672.95 m up to 1e17 (incl. int64-overflow range; f=1e13 so the foot sentinel cannot mask it): sentinel, never decoded", prop_s2)
for v in (U32_MAX_M + 0.01, 1e8):
    n, o, b = n_rows(scene([v]), f=400.0)
    check(f"S2c raw {v!r} m at f=400 (u32 + foot sentinels both apply): dropped", n == 767)
n, o, b = n_rows(np.full((24, 32), 9.3e16))
check("S2b all-pixels 9.3e16 m frame: no cam, pts (0,3)", n == 0 and o["pts"].shape == (0, 3) and len(b["cams"]) == 0, f"pts {o['pts'].shape}")

# f=1e4 px so the raw foot (<= 6*depth/f) stays inside f16 up to the u32 max; larger-foot pixels are C6 sentinels (S3), not E-property failures
@given(st.lists(st.integers(65536, (1 << 32) - 1), min_size=1, max_size=24))
@S(300)
def prop_e5(cms):
    vals = np.array(cms) / 100.0
    n, o, b = n_rows(scene(vals), f=1e4)
    assert n == 768
    got = o["pts"][12 * 32:12 * 32 + len(vals), 1]
    assert np.max(np.abs(got - vals)) <= 8 * np.spacing(vals.max()), float(np.max(np.abs(got - vals)))
    if "depth" in o:
        assert np.array_equal(o["depth"][12 * 32:12 * 32 + len(vals)], np.rint(vals * 100) / 100.0) or np.max(np.abs(o["depth"][12*32:12*32+len(vals)] - vals)) <= 8 * np.spacing(vals.max())
run_prop("E5 on-grid escapes 655.36 .. 42,949,672.95 m (escapes<=kept/8): decode exact in the real f64 output (err <= 8 ulp of depth)", prop_e5)

@given(st.lists(st.floats(655.36, 4.2e7), min_size=1, max_size=24))
@S(300)
def prop_e6(vals):
    vals = np.array(vals); n, o, b = n_rows(scene(vals), f=1e4)
    got = o["pts"][12 * 32:12 * 32 + len(vals), 1] if n == 768 else None
    assert got is not None, n
    assert np.max(np.abs(got - vals) - 8 * np.spacing(vals)) <= 0.005, float(np.max(np.abs(got - vals)))
run_prop("E6 OFF-grid escapes 655.36 .. 4.2e7 m: planar err <= 0.005 (no double rounding) + 8 ulp", prop_e6)
for tag, v in (("2^17 m", 131072.0), ("150 km", 150000.0), ("167,772.15", U24_MAX_M), ("167,772.16", U24_MAX_M + 0.01), ("1e6", 1e6), ("u32 max exact", U32_MAX_M)):
    n, o, b = n_rows(scene([v]), f=1e4)
    check(f"E7 injected {tag} ({v!r}) round-trips within 0.5 cm in real f64 output", n == 768 and abs(o["pts"][12 * 32, 1] - v) <= 0.005 and o["pts"].dtype == np.float64, f"got {o['pts'][12*32,1]!r}")

# C6: foot overflow -> sentinel, never inf, never clamped
for f_, v in ((92.0, 1.5e6), (92.0, 6.0e6), (92.0, 1e7), (400.0, 2.7e7), (635.0, 4.2e7), (635.0, U32_MAX_M)):
    d = scene([v]); n, o, b = n_rows(d, f=f_)
    rf = None
    check(f"S3 foot overflow f={f_:g} depth {v:g}: all decoded feet finite and < 65504 (no inf, no clamp)", bool(np.isfinite(o["foot"]).all() and (o["foot"] < 65504).all()), f"rows {n}, max foot {o['foot'].max():.4g}")

# C6 boundary: raw foot EXACTLY 65504 (f=1, constant depth 65504 => lateral == step == 65504.0) is kept; just above is the sentinel
n, o, b = n_rows(np.full((8, 8), 65504.0), f=1.0)
check("S3b raw foot exactly 65504.0 (f16 max): kept, decoded foot == 65504", n == 64 and bool((o["foot"] == 65504.0).all()), f"rows {n}")
n, o, b = n_rows(np.full((8, 8), 65504.5), f=1.0)
check("S3c raw foot 65504.5 (> f16 max): sentinel (dropped), never inf/clamped", n == 0, f"rows {n}")

print(f"\nchecks {len(res)}, fails {sum(not r for r in res)}")
sys.exit(1 if not all(res) else 0)
