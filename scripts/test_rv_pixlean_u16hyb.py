"""Tests for the pixlean_u16hyb codec (python/viz/rvcomp/pixlean_u16hyb.py).

Synthetic pinhole cameras only (no recorded data needed):
  Q  quantization: numpy rint = round-half-to-even to the planar 1 cm grid; off-grid input -> planar depth error <= 0.5 cm,
     xyz error <= 0.5 cm / cos(theta_max) per camera
  T  hybrid threshold: escapes kept/8 - 1, kept/8, kept/8 + 1 -> u16esc, u16esc, u24cm; mode byte survives serialization
  N  NaN / +-inf / <=0 / sky-masked px skip quantization and are never decoded as points
  F  foot: stored f16 of the RAW f64 foot (before quantization); relative error vs raw f64 ref <= 5e-4
  E  u32-cm escape values: finite + monotonic + bit-exact on the cm grid at 200 km, 1000 km and up to the u32-cm max; u24 refuses those depths
  P  u32-cm escape contract (property): random depths in [131072, 167772] m with escapes <= kept/8 (u16esc) and > kept/8 (u24cm);
     injections 2^17 m, 150 km, 167,772.15 m, 167,773 m, 2^24 cm -1/0/+1, 1e6 m, 42,949 km -0.01, u32-cm max; asserts on the DECODER'S
     actual f64 depth output (o["depth"]) and f64 xyz, bit-exact vs the quantized f64 reference; above the u32-cm max -> sentinel (skipped)
  D  density: decoded point count == reference point count
The reference pieces of rv_far_view are vendored in python/viz/rvcomp/_rv_far_ref.py (kept deliberately; rv_far_view has been on
origin/main since #323).
  E8 empty-frame decode contract: decode/reference of an empty blob return every documented key, "depth" (0,) f64 included
  O  independent literal oracle for the sentinel boundaries C2 / C5 / C6 (hard-coded inputs and outputs, no codec helpers)
"""
from __future__ import annotations
import io, math, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.viz.rvcomp import _rv_far_ref as F  # ships in this branch: an ImportError must fail the test, not SKIP with rc 0
from python.viz.rvcomp import pixlean_u16hyb as HY

res = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True); res.append(bool(cond))

def make_cam(cid, w, h, f):
    return F.CameraPose(cam_id=cid, pos=(0.0, 0.0, 1.5), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fwd=(0.0, 1.0, 0.0),
                        width=w, height=h, fx=f, fy=f, cx=w / 2, cy=h / 2, near_m=0.1, far_m=1e6)

def frame(cam, depth, keep=None):
    h, w = depth.shape
    rgb = np.zeros((h, w, 3), np.uint8)
    return F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=1, labels=None)

def synth_depth(h, w, rng, offgrid=True):
    """smooth road-like planar depth 2..120 m + optional uniform +-0.5 cm offsets"""
    v = np.linspace(0, 1, h)[:, None]
    d = 2.0 + 118.0 * (1.0 - v) ** 2 * np.ones((1, w))
    if offgrid:
        d = d + rng.uniform(-0.005, 0.005, size=(h, w))
    return d

CAMS = {"narrow": make_cam("narrow", 320, 240, 635.0), "main": make_cam("main", 320, 240, 392.5), "wide": make_cam("wide", 320, 180, 92.0)}
rng = np.random.default_rng(11)

def kept_depth_decoded(blob, cid):
    cb = blob["cams"][cid]
    h, w = cb["shape"]
    kept = np.unpackbits(cb["kmask"], count=h * w).reshape(h, w).astype(bool)
    return kept, HY._dec_depth_q("u24cm" if int(cb["mode"][0]) == 1 else "u16esc", cb)

def decoded_escapes(blob):
    """Escape count from the DECODER'S output, with the literal u16 maximum of 65535 cm: number of decoded points deeper than 655.35 m.
    Independent of the encoder's own threshold code (the module ships no escape-count helper)."""
    return int((np.rint(HY.decode(blob)["depth"] * 100.0) > 65535).sum())

# ---------------- Q: off-grid quantization, two spec lines ----------------
print("rounding = numpy.rint (round-half-to-EVEN)")
for cid, cam in CAMS.items():
    h, w = cam.height, cam.width
    d = synth_depth(h, w, rng, offgrid=True)
    items = [(cid, frame(cam, d), None)]
    b = HY.encode(items)
    kept, dd = kept_depth_decoded(b, cid)
    ys, xs = np.nonzero(kept)
    draw = d[ys, xs]
    X = (xs + 0.5 - cam.cx) / cam.fx; Y = -(ys + 0.5 - cam.cy) / cam.fy
    rn = np.sqrt(1 + X * X + Y * Y)
    # theta_max over kept px
    th = float(np.degrees(np.arccos(1 / rn.max())))
    dz = np.abs(dd - draw); dxyz = dz * rn
    bound = 0.005 / math.cos(math.radians(th))
    o = HY.decode(b); ref = HY.reference(items)
    check(f"Q [{cid}] density: decoded pts == reference pts", o["pts"].shape[0] == ref["pts"].shape[0] == kept.sum())
    check(f"Q [{cid}] planar depth max err <= 0.005 m (theta_max {th:.1f} deg)", bool(dz.max() <= 0.005 + 1e-12), f"max {dz.max()*100:.4f} cm")
    check(f"Q [{cid}] xyz max err <= 0.005/cos(theta_max) = {bound*100:.3f} cm", bool(dxyz.max() <= bound + 1e-12), f"max {dxyz.max()*100:.4f} cm")
    # half-even tie check
    tie = HY.quantize_cm(np.array([0.025, 0.035, 0.045]))
    check("Q round-half-to-even: 2.5,3.5,4.5 cm -> 2,4,4" if cid == "narrow" else "Q (tie recheck)", tie.tolist() == [2, 4, 4] if cid == "narrow" else True, f"{tie.tolist()}")

# ---------------- T: threshold triple + serialized mode byte ----------------
cam = CAMS["main"]; h, w = cam.height, cam.width
for label, delta in (("kept/8 - 1", -1), ("kept/8", 0), ("kept/8 + 1", 1)):
    d = synth_depth(h, w, rng, offgrid=True)
    items = [("main", frame(cam, d), None)]
    _, _, _, _, dep, valid, kept = HY._kept_data(items[0][1], None)
    nk = int(kept.sum())
    k = nk // 8 + delta
    ys, xs = np.nonzero(kept)
    pick = rng.choice(nk, size=k, replace=False)
    d2 = d.copy(); d2[ys[pick], xs[pick]] = rng.uniform(700.0, 5000.0, size=k)
    items = [("main", frame(cam, d2), None)]
    b = HY.encode(items)
    buf = io.BytesIO(); pickle.dump(b, buf); buf.seek(0); b2 = pickle.load(buf)
    mode = int(b2["cams"]["main"]["mode"][0])
    esc = decoded_escapes(b)
    exp = 1 if esc * 8 > nk else 0
    check(f"T {label}: escapes={esc} kept/8={nk/8:.2f} mode after serialize={'u24cm' if mode else 'u16esc'} expected {'u24cm' if exp else 'u16esc'}", mode == exp)
    check(f"T {label}: mode is 1-byte uint8", b2["cams"]["main"]["mode"].dtype == np.uint8 and b2["cams"]["main"]["mode"].size == 1)

# ---------------- N: NaN / inf / <=0 / sky ----------------
d = synth_depth(h, w, rng, offgrid=True)
keep = np.ones((h, w), bool)
d[3, 5:15] = np.nan; d[4, 5:15] = np.inf; d[5, 5:15] = -np.inf; d[6, 5:15] = 0.0; d[7, 5:15] = -2.0
keep[8, 5:15] = False   # sky mask
items = [("main", frame(cam, d, keep), None)]
b = HY.encode(items); o = HY.decode(b); ref = HY.reference(items)
kept, dd = kept_depth_decoded(b, "main")
sent = np.zeros((h, w), bool); sent[3:8, 5:15] = True; sent[8, 5:15] = True
check("N sentinel px never stored as kept points", not bool((kept & sent).any()))
check("N decoded point count == reference", o["pts"].shape[0] == ref["pts"].shape[0])
check("N decoded pts all finite", bool(np.isfinite(o["pts"]).all() and np.isfinite(o["foot"]).all()))

# ---------------- F: foot stored f16 of raw f64 foot ----------------
d = synth_depth(h, w, rng, offgrid=True)
items = [("main", frame(cam, d), None)]
b = HY.encode(items); o = HY.decode(b); ref = HY.reference(items)
check("F foot array stored", "foot" in b["cams"]["main"] and b["cams"]["main"]["foot"].dtype == np.float16)
rel = np.abs(o["foot"] - ref["foot"]) / np.maximum(ref["foot"], 1e-300)
check("F stored foot == f16(raw f64 ref foot) bit-exact", bool(np.array_equal(o["foot"], ref["foot"].astype(np.float16).astype(np.float64))))
check("F foot relative error vs raw f64 ref <= 5e-4", bool(rel.max() <= 5e-4), f"max rel {rel.max():.3e}")

# ---------------- E: u32-cm escape values ----------------
for dist in (200_000.0, 1_000_000.0, 42_949_672.95):
    cm = np.arange(int(round(dist * 100)) - 3000, int(round(dist * 100)) + 1, dtype=np.int64)
    cm = cm[cm <= HY.U32_CM_MAX]
    cb = HY._enc_depth_q("u16esc", cm); dec = HY._dec_depth_q("u16esc", cb)
    check(f"E escape stored uint32 cm at {dist/1e3:.0f} km", cb["esc_val"].dtype == np.uint32, str(cb["esc_val"].dtype))
    check(f"E escape u32 at {dist/1e3:.0f} km finite + monotonic", bool(np.isfinite(dec).all() and np.all(np.diff(dec) >= 0)))
    check(f"E escape u32 at {dist/1e3:.0f} km decode f64 bit-exact on cm grid", dec.dtype == np.float64 and bool(np.array_equal(dec, cm / 100.0)),
          f"max abs {np.abs(dec - cm / 100.0).max()*100:.3e} cm")
    try:
        HY._enc_depth_q("u24cm", cm); refused = False
    except HY.UnstorableDepth:
        refused = True
    check(f"E u24cm refuses {dist/1e3:.0f} km", refused)

# ---------------- P: u32-cm escape contract ----------------
# Independent oracle (replaces the codec's own HY._kept_data / HY.storable_depth_mask as the P-test oracle, which was circular).
# Kept pixels and expected decoded depth come from the SPEC applied to the vendored rv_far_view geometry (F.*), never from HY:
#   kept = valid (finite raw depth > 0, keep mask) & outside ego body & rint(d*100) >= 1 (C2) & rint(d*100) <= 2^32-1 (C5)
#          & raw f64 foot <= 65504 (C6)
ORACLE_U32_CM_MAX = 4294967295      # 2^32-1 cm = 42,949,672.95 m
ORACLE_F16_MAX = 65504.0

def oracle_kept(fr):
    """-> (kept HxW bool over the image, raw depth of kept px, (ys, xs) of kept px) in raster order."""
    d = np.asarray(fr.depth_m, np.float64)
    p, c, foot = F.unproject_unbounded(fr)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0)
    if fr.keep_mask is not None:
        valid &= np.asarray(fr.keep_mask, bool)
    with np.errstate(invalid="ignore", over="ignore"):
        q = np.rint(d * 100.0)
        ok_depth = valid & (q >= 1.0) & (q <= float(ORACLE_U32_CM_MAX))
        foot_ok = np.zeros(d.shape, bool); foot_ok[valid] = np.isfinite(foot) & (np.abs(foot) <= ORACLE_F16_MAX)
    body_ok = np.zeros(d.shape, bool); body_ok[valid] = F.outside_ego_body(p)
    kept = ok_depth & body_ok & foot_ok
    return kept, d[kept], np.nonzero(kept)

def qcm_oracle(x):
    """Spec (a) quantization: numpy rint (half-to-even) to cm. No 1 cm floor: callers pass only oracle-kept depths."""
    return np.rint(np.asarray(x, np.float64) * 100.0)

def kept_input(items):
    return oracle_kept(items[0][1])[1]

def inject(vals, seed):
    d = synth_depth(h, w, rng, offgrid=True)
    items = [("main", frame(cam, d), None)]
    _, _, (ys, xs) = oracle_kept(items[0][1])
    pick = np.random.default_rng(seed).choice(ys.size, size=len(vals), replace=False)
    d2 = np.array(d, np.float64, copy=True); d2[ys[pick], xs[pick]] = vals
    return [("main", frame(cam, d2), None)], (ys[pick], xs[pick]), int(ys.size)

def verify(label, items, expect_mode=None):
    b = HY.encode(items); o = HY.decode(b)
    mode = int(b["cams"]["main"]["mode"][0])
    din = kept_input(items)
    exp = qcm_oracle(din) / 100.0          # independent oracle: spec quantization of the oracle-kept raw depths
    # quantized-f64 reference xyz: oracle-kept pixels, depth = quantized f64, same pinhole unprojection (camera basis from F)
    fr = items[0][1]; cam_ = fr.cam
    kept, _, (ys, xs) = oracle_kept(fr)
    qdep = exp
    xg = (xs + 0.5 - cam_.cx) / cam_.fx * qdep
    yg = -(ys + 0.5 - cam_.cy) / cam_.fy * qdep
    ref_pts = np.asarray(cam_.pos, np.float64) + np.stack([xg, yg, qdep], axis=-1) @ cam_.rotation_matrix()
    ref_q = {"pts": ref_pts}
    dd = o["depth"]
    same = dd.shape[0] == exp.shape[0]
    err = float(np.abs(dd - exp).max()) if same else float("inf")
    xerr = float(np.linalg.norm(o["pts"] - ref_q["pts"], axis=1).max()) if o["pts"].shape == ref_q["pts"].shape else float("inf")
    print(f"  [{label}] mode={'u24cm' if mode else 'u16esc'} n_dec={dd.shape[0]} n_expected={exp.shape[0]} depth dtype={dd.dtype} pts dtype={o['pts'].dtype} "
          f"max depth err {err*100:.3e} cm  max xyz err {xerr*100:.3e} cm")
    check(f"P {label}: decoder depth + pts output dtype float64", dd.dtype == np.float64 and o["pts"].dtype == np.float64)
    check(f"P {label}: decoded count == independent-oracle kept count (sentinels skipped, nothing lost)", same)
    check(f"P {label}: decoded depth bit-exact == quantized f64 cm grid", same and bool(np.array_equal(dd, exp)))
    check(f"P {label}: depth error <= 0.005 m", err <= 0.005)
    check(f"P {label}: decoded xyz bit-exact == quantized f64 reference xyz", xerr == 0.0)
    if expect_mode is not None:
        check(f"P {label}: mode == {'u24cm' if expect_mode else 'u16esc'} (u24 guard <= 167,772.15 m)", mode == expect_mode)
    return b, o

prng = np.random.default_rng(20261208)
_, _, nk = inject([], 0)
thr = nk // 8
for tag, nfar in (("escapes <= kept/8", thr), ("escapes > kept/8", thr + 1 + 500)):
    items, pos, _ = inject(prng.uniform(131072.0, 167772.0, size=nfar), seed=3)
    verify(f"property [131072,167772] m, {tag} (n={nfar}, kept={nk})", items, expect_mode=1 if nfar * 8 > nk else 0)

for label, v in (("exactly 2^17 m", 131072.0), ("150 km", 150000.0), ("167,772.15 m", 167772.15), ("167,773 m", 167773.0),
                 ("2^24 cm - 1", (2**24 - 1) / 100), ("2^24 cm", 2**24 / 100), ("2^24 cm + 1", (2**24 + 1) / 100),
                 ("1e6 m", 1e6)):
    items, pos, _ = inject([v], seed=5)
    b, o = verify(f"inject {label}", items)
    kept, _ = kept_depth_decoded(b, "main")
    check(f"P inject {label}: pixel stored + value {qcm_oracle([v])[0]/100!r} m in decoder depth output",
          bool(kept[pos[0][0], pos[1][0]]) and bool(np.any(o["depth"] == qcm_oracle([v])[0] / 100.0)))

# ---------------- B: Breaker gate cases C2 / C5 / C6 / C8 + exact kept/8 boundary ----------------
print("\n=== B: Breaker gate cases")
def raw_foot_of(items, y, x):
    """raw f64 foot as rv_far_view computes it on the ORIGINAL depth plane (no sentinel filtering)."""
    fr = items[0][1]
    p, c, f = F.unproject_unbounded(fr)
    d = np.asarray(fr.depth_m, np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0)
    if fr.keep_mask is not None:
        valid &= np.asarray(fr.keep_mask, bool)
    vy, vx = np.nonzero(valid)
    k = np.nonzero((vy == y) & (vx == x))[0]
    return float(f[k[0]]) if k.size else None

for label, v in (("42,949 km - 0.01 m", 42949672.94), ("u32-cm max 42,949,672.95 m", 42949672.95)):
    items, pos, _ = inject([v], seed=5)
    rf = raw_foot_of(items, pos[0][0], pos[1][0])
    b = HY.encode(items); o = HY.decode(b)
    kept, _ = kept_depth_decoded(b, "main")
    check(f"B C6 {label}: main cam f={cam.fx:g}, raw foot {rf:.4g} m > f16 max 65504 -> SENTINEL (pixel dropped, no clamp)",
          rf > HY.F16_MAX and not bool(kept[pos[0][0], pos[1][0]]) and bool(np.isfinite(o["foot"]).all()), f"raw foot {rf:.6g}")

for label, v in (("42,949 km + 0.01 m", 42949672.96), ("1e8 m", 1e8), ("1e12 m", 1e12), ("+inf", np.inf), ("NaN", np.nan)):
    items, pos, _ = inject([v], seed=9)
    n_in = len(kept_input(items))
    b = HY.encode(items); o = HY.decode(b)
    kept, _ = kept_depth_decoded(b, "main")
    ref = HY.reference(items)
    check(f"P sentinel {label}: pixel not stored", not bool(kept[pos[0][0], pos[1][0]]))
    check(f"P sentinel {label}: never decoded as a finite point; count == sentinel-aware reference",
          bool(np.isfinite(o["pts"]).all()) and bool(np.all(o["depth"] < 4.2949672951e7)) and o["pts"].shape[0] == ref["pts"].shape[0] == len(kept_input(items)),
          f"n_dec={o['pts'].shape[0]} n_ref={ref['pts'].shape[0]}")

# C2 / C5 use a camera at z = 5 m (like Breaker's): at z = 1.5 m the ego-body cut would remove near pixels for another reason
cam5 = F.CameraPose(cam_id="main", pos=(0.0, 0.0, 5.0), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fwd=(0.0, 1.0, 0.0),
                    width=w, height=h, fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, near_m=0.1, far_m=1e6)
def frame5(depth):
    return F.SourceFrame(cam=cam5, rgb=np.zeros(depth.shape + (3,), np.uint8), depth_m=depth, keep_mask=None, stride=1, labels=None)
def inject5(vals, seed):
    d = np.full((h, w), 20.0)
    ys, xs = np.mgrid[0:h, 0:w]
    cand = np.nonzero((ys.ravel() != 12))[0]
    pick = np.random.default_rng(seed).choice(cand, size=len(vals), replace=False)
    d.ravel()[pick] = vals
    it = [("main", frame5(d), None)]
    kept = oracle_kept(it[0][1])[0]
    return it, (ys.ravel()[pick], xs.ravel()[pick]), int(kept.sum())
_, _, nk5 = inject5([], 0)

# C2: below the 1 cm near clip (rint -> 0 cm) -> sentinel, never decoded as 1 cm
for v in (1e-9, 1e-4, 0.001, 0.003, 0.0049, 0.004999999, 0.005):
    items, pos, k_before = inject5([v], seed=2)
    b = HY.encode(items); o = HY.decode(b)
    kept, _ = kept_depth_decoded(b, "main")
    check(f"B C2 raw {v!r} m (below 1 cm near clip): pixel not stored, no 1 cm point decoded",
          not bool(kept[pos[0][0], pos[1][0]]) and o["pts"].shape[0] == nk5 - 1 and not bool(np.any(o["depth"] == 0.01)),
          f"n_dec={o['pts'].shape[0]} expected {nk5-1}")
items, pos, k_before = inject5([0.0051], seed=2)
b = HY.encode(items); o = HY.decode(b); kept, _ = kept_depth_decoded(b, "main")
check("B C2 raw 0.0051 m (rint -> 1 cm): stored and decoded as 0.01 m", bool(kept[pos[0][0], pos[1][0]]) and o["pts"].shape[0] == k_before and bool(np.any(o["depth"] == 0.01)))

# C5: above u32-cm max / int64 overflow / 9.3e16: sentinel, nothing decodes at or near 0 m
for v in (42949672.96, 1e8, 1e9, 1e12, 9.3e16, 1e17, 1e300):
    items, pos, k_before = inject5([v], seed=4)
    b = HY.encode(items); o = HY.decode(b)
    kept, _ = kept_depth_decoded(b, "main")
    near0 = int((o["depth"] < 0.5).sum())
    check(f"B C5 raw {v!r} m: pixel dropped, decoded count {nk5-1}, no decoded depth near 0 m, all finite",
          not bool(kept[pos[0][0], pos[1][0]]) and o["pts"].shape[0] == nk5 - 1 and near0 == 0 and bool(np.isfinite(o["pts"]).all()),
          f"n_dec={o['pts'].shape[0]} near-0={near0}")
dall = np.full((h, w), 9.3e16)
it = [("main", frame5(dall), None)]
b = HY.encode(it); o = HY.decode(b)
check("B C5 every pixel 9.3e16 m: empty cloud pts (0,3), no exception", o["pts"].shape == (0, 3) and b["cams"] == {}, str(o["pts"].shape))

# C6: f16 foot overflow -> sentinel (no clamp), per camera; and no decoded point has non-finite foot
for cid_, fl in (("wide", 92.0), ("main", 392.5), ("narrow", 635.0)):
    cm_ = CAMS[cid_]
    for v in (6e6, 1e7, 2.7e7, 4.2e7, 42949672.95):
        d0_ = synth_depth(cm_.height, cm_.width, rng, offgrid=False)
        it0 = [(cid_, frame(cm_, d0_), None)]
        _, _, _, _, _, _, kept0 = HY._kept_data(it0[0][1], None)
        yy, xx = np.nonzero(kept0)
        y_, x_ = int(yy[yy.size // 2]), int(xx[xx.size // 2])
        d1_ = d0_.copy(); d1_[y_, x_] = v
        it1 = [(cid_, frame(cm_, d1_), None)]
        rf = raw_foot_of(it1, y_, x_)
        b = HY.encode(it1); o = HY.decode(b)
        cb = b["cams"].get(cid_)
        kept1 = np.unpackbits(cb["kmask"], count=d1_.size).reshape(d1_.shape).astype(bool) if cb is not None else np.zeros_like(d1_, bool)
        stored = bool(kept1[y_, x_])
        exp_stored = rf <= HY.F16_MAX
        check(f"B C6 [{cid_} f={fl:g}] depth {v:g} m: raw foot {rf:.5g} -> {'stored' if exp_stored else 'sentinel'}; decoded foot all finite",
              stored == exp_stored and bool(np.isfinite(o["foot"]).all()) and (cb is None or cb["foot"].dtype == np.float16 and bool(np.isfinite(cb["foot"]).all())),
              f"stored={stored}")

# C8: empty frames
for label, dv in (("all-NaN", np.nan), ("all +inf", np.inf), ("all 0", 0.0), ("all 1e12", 1e12)):
    it = [("main", frame(cam, np.full((h, w), dv)), None)]
    try:
        r = HY.reference(it); okr = r["pts"].shape == (0, 3)
    except Exception as ex:
        okr = False; r = None
    b = HY.encode(it); o = HY.decode(b)
    check(f"B C8 [{label}] reference() returns empty cloud pts (0,3) without raising; decode(empty blob) pts (0,3); cam_index int8",
          okr and o["pts"].shape == (0, 3) and o["cam_index"].dtype == np.int8 and o["foot"].shape == (0,),
          f"decode pts {o['pts'].shape}")
b = HY.encode([]); o = HY.decode(b)
check("B C8 encode([]) -> decode pts (0,3)", o["pts"].shape == (0, 3))

# Mutant guard: exactly kept/8 escapes with kept divisible by 8 -> u16esc (kills '>' -> '>=')
d0_ = synth_depth(h, w, rng, offgrid=True)
it0 = [("main", frame(cam, d0_), None)]
_, _, _, _, _, _, kept0 = HY._kept_data(it0[0][1], None)
yy, xx = np.nonzero(kept0)
km = kept0.copy()
for i in range(int(kept0.sum()) % 8):
    km[yy[i], xx[i]] = False
for label, delta, exp_mode in (("kept/8 - 1", -1, 0), ("exactly kept/8", 0, 0), ("kept/8 + 1", 1, 1)):
    it1 = [("main", frame(cam, d0_, km), None)]
    _, _, _, _, _, _, k2 = HY._kept_data(it1[0][1], None)
    nk2 = int(k2.sum()); assert nk2 % 8 == 0
    k = nk2 // 8 + delta
    y2, x2 = np.nonzero(k2)
    pick = rng.choice(nk2, size=k, replace=False)
    d3 = d0_.copy(); d3[y2[pick], x2[pick]] = 700.0 + rng.uniform(0, 4000, size=k)
    it3 = [("main", frame(cam, d3, km), None)]
    b = HY.encode(it3)
    b2 = pickle.loads(pickle.dumps(b))
    esc = decoded_escapes(b)
    mode = int(b2["cams"]["main"]["mode"][0])
    check(f"B threshold {label} (kept={nk2} divisible by 8, escapes={esc}, 8*esc={8*esc}): mode {'u24cm' if mode else 'u16esc'} expected {'u24cm' if exp_mode else 'u16esc'}",
          esc == k and mode == exp_mode)

# ---------------- E8: empty-frame decode contract (module docstring: decode -> {... "depth" (N,) f64 ...}) ----------------
# Fail-first for the _assemble empty-parts path, which used to drop the "depth" key.
DOC_KEYS = ("pts", "cols", "foot", "labels", "cam_index", "depth")
for label, it in (("encode([])", []),
                  ("all-NaN frame", [("main", frame5(np.full((h, w), np.nan)), None)]),
                  ("all depth 0.004 m (C2 sentinel) frame", [("main", frame5(np.full((h, w), 0.004)), None)])):
    b = HY.encode(it)
    for what, o in (("decode", HY.decode(b)), ("reference", HY.reference(it))):
        has = "depth" in o
        check(f"E8 {label}: {what} returns every documented key incl. 'depth'", tuple(k for k in DOC_KEYS if k in o) == DOC_KEYS,
              f"keys={list(o.keys())}")
        check(f"E8 {label}: {what} 'depth' is empty f64 (0,)",
              has and o["depth"].shape == (0,) and o["depth"].dtype == np.float64 and o["pts"].shape == (0, 3),
              f"depth shape={o['depth'].shape if has else 'MISSING'} dtype={o['depth'].dtype if has else '-'}")

# ---------------- O: independent literal oracle for the sentinel boundaries (C2 / C5 / C6) ----------------
# Hard-coded inputs and hard-coded expected outputs. The expected values are typed in from the spec, NOT computed with
# HY.storable_depth_mask / HY._kept_data / HY.quantize_cm, so a boundary mutant cannot move the oracle with the codec.
# Spec (rulings): sentinel = not stored, never decoded, when
#   C2: rint(d*100) == 0, i.e. d <= 0.005 m (0.005*100 = 0.5 -> half-to-even -> 0); the next f64 above 0.005 is stored as 0.01
#   C5: rint(d*100) > 2^32-1 cm, i.e. d >= 42,949,672.955 m (the half-cm point rounds up to 2^32); NaN / +-inf / <= 0
#   C6: raw f64 foot > 65504 (f16 max). On a constant-depth frame the foot is the lateral size d / min(fx, fy),
#       so wide f=92: 6,026,368 m -> foot exactly 65504 (stored), the next f64 above -> dropped.
# Camera at z = 5 m so no pixel falls in the ego-body box.
def o_cam(cid, f, W, H):
    return F.CameraPose(cam_id=cid, pos=(0.0, 0.0, 5.0), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), fwd=(0.0, 1.0, 0.0),
                        width=W, height=H, fx=f, fy=f, cx=W / 2, cy=H / 2, near_m=0.1, far_m=1e6)

def o_run(check_id, cam_, d):
    """Encode + decode one O-oracle frame.
    An unexpected exception (e.g. UnstorableDepth raised by a boundary mutant) is NOT allowed to abort the file with a traceback:
    it is recorded as a FAIL line naming the check and the exception type/message, and this returns sentinel results
    ({} / no 'depth' key / pts (0,3) / stored []) that make every following literal comparison of that check FAIL as well.
    Expected-exception assertions elsewhere (section E) do not use o_run and are unaffected."""
    try:
        fr = F.SourceFrame(cam=cam_, rgb=np.zeros(d.shape + (3,), np.uint8), depth_m=np.asarray(d, np.float64), keep_mask=None, stride=1, labels=None)
        b = HY.encode([(cam_.cam_id, fr, None)])
        o = HY.decode(b)
        cb = b["cams"].get(cam_.cam_id)
        stored = (np.unpackbits(cb["kmask"], count=d.size).reshape(d.shape).astype(bool) if cb is not None else np.zeros(d.shape, bool))
    except Exception as ex:
        check(f"{check_id}: unexpected exception in o_run (encode/decode): {type(ex).__name__}: {ex}", False)
        return {}, {"pts": np.empty((0, 3))}, []
    return b, o, stored.ravel().astype(int).tolist()

C5_HALF_UP = np.nextafter(np.float64(42949672.955), 0.0)       # largest f64 below 42,949,672.955 m -> rint = 2^32-1 cm
# O1: depth-sentinel boundaries, f = 1e13 so the foot is ~0 and C6 cannot interfere
O1_IN = np.array([[0.001, 0.004999999, 0.005, 0.005000000000000001, 0.0051, 0.01, 0.015, 0.105],
                  [0.1, 20.0, C5_HALF_UP, 42949672.955, 1e300, np.inf, np.nan, -3.0]], np.float64)
O1_STORED = [0, 0, 0, 1, 1, 1, 1, 1,
             1, 1, 1, 0, 0, 0, 0, 0]
O1_DEPTH = [0.01, 0.01, 0.01, 0.02, 0.1, 0.1, 20.0, 42949672.95]
b, o, stored = o_run("O1", o_cam("main", 1e13, 8, 2), O1_IN)
check("O1 depth boundaries: stored-pixel mask (raster order) == literal [C2 <=0.005 dropped; >0.005 kept; C5 >=42,949,672.955 / 1e300 / inf / NaN / -3 dropped]",
      stored == O1_STORED, f"stored={stored}")
check("O1 depth boundaries: decoded 'depth' == literal [0.01,0.01,0.01,0.02,0.1,0.1,20.0,42949672.95] (raster order, f64)",
      "depth" in o and o["depth"].dtype == np.float64 and o["depth"].tolist() == O1_DEPTH, f"depth={o.get('depth', 'MISSING')!s}")
check("O1 depth boundaries: decoded point count == 8 (literal)", o["pts"].shape[0] == 8, f"n={o['pts'].shape[0]}")

# O2: exactly 42,949,672.95 m (2^32-1 cm) is storable (C5 upper bound is inclusive)
b, o, stored = o_run("O2", o_cam("main", 1e13, 2, 2), np.array([[42949672.95, 20.0], [20.0, 20.0]]))
check("O2 raw 42,949,672.95 m: stored, decoded depth literal [42949672.95, 20.0, 20.0, 20.0]",
      stored == [1, 1, 1, 1] and o.get("depth", np.array([])).tolist() == [42949672.95, 20.0, 20.0, 20.0],
      f"stored={stored} depth={o.get('depth', 'MISSING')!s}")

# O3: C6 f16 foot boundary on constant-depth wide (f=92) frames: foot = d / 92
C6_EQ = 6026368.0                                   # 65504 * 92: foot exactly 65504 -> stored
C6_GT = np.nextafter(np.float64(6026368.0), np.inf)  # foot just above 65504 -> dropped
for v, exp_n, exp_depth in ((1000000.0, 4, [1000000.0] * 4), (6026367.0, 4, [6026367.0] * 4), (C6_EQ, 4, [6026368.0] * 4),
                            (C6_GT, 0, []), (6026369.0, 0, []), (7000000.0, 0, [])):
    b, o, stored = o_run("O3", o_cam("wide", 92.0, 2, 2), np.full((2, 2), v))
    got_depth = o["depth"].tolist() if "depth" in o else None
    check(f"O3 C6 wide f=92 constant depth {v!r} m: stored {exp_n}/4, decoded depth == literal {exp_depth}, 'depth' key present",
          sum(stored) == exp_n and got_depth == exp_depth and o["pts"].shape[0] == exp_n,
          f"stored={sum(stored)} depth={got_depth if got_depth is not None else 'MISSING'}")

# ---------------- R: storage-range edges, refusal guards, output dtypes, dead helpers (Skeptic REWORK 7.0 @ 92a70b6, Fix 1-5) ----------------
# Hard-coded centimetre literals only (no codec constant, helper or formula is used to build an expectation). Each frame is 2x8 = 16 kept
# pixels at z = 5 m (clear of the ego body): the edge depths come first in raster order, the rest are 20 m filler. kept/8 = 2, so the
# hybrid switch to u24cm needs 3 escapes (3*8 = 24 > 16) and 2 escapes (16 > 16 is False) stay u16esc.
#   u16 field max 65535 cm = 655.35 m | first escape 65536 cm = 655.36 m | u24 max 16,777,215 cm = 167,772.15 m | 2^24 cm = 167,772.16 m
def r_run(rid, edge):
    d = np.full((2, 8), 20.0)
    d.ravel()[:len(edge)] = edge
    try:
        fr = F.SourceFrame(cam=o_cam("main", 1000.0, 8, 2), rgb=np.zeros((2, 8, 3), np.uint8), depth_m=d, keep_mask=None, stride=1, labels=None)
        b = HY.encode([("main", fr, None)])
        o = HY.decode(b)
        cb = b["cams"]["main"]
        return cb, o
    except Exception as ex:
        check(f"{rid}: unexpected exception in encode/decode: {type(ex).__name__}: {ex}", False)
        return None, None

def r_cm(o, n):
    """decoded depth of the first n pixels as integer cm (rint of the decoder's f64 metres * 100)"""
    return np.rint(o["depth"][:n] * 100.0).astype(np.int64).tolist()

def r_mode(cb):
    return int(cb["mode"][0])

def r_esc(cb, k):
    """escape arrays as lists; a codec that has no escape arrays for this frame reports None (a FAIL, never a traceback)"""
    return cb[k].tolist() if k in cb else None

def r_size(cb, k):
    return cb[k].size if k in cb else None

def r_safe(rid, fn):
    """call fn; an exception becomes a FAIL line and None (never aborts the file with a traceback)"""
    try:
        return fn()
    except Exception as ex:
        check(f"{rid}: unexpected exception {type(ex).__name__}: {ex}", False)
        return None

# R1: u16 field / escape edge. 327.68 m = 2^15 cm is the int16 sign edge; 655.35 m = 65535 cm is the last u16 value.
cb, o = r_run("R1", [327.67, 327.68, 655.34, 655.35, 655.36, 655.37])
if cb is not None:
    check("R1 u16 edge: mode u16esc (2 escapes * 8 = 16 is not > 16 kept)", r_mode(cb) == 0, f"mode={r_mode(cb)}")
    check("R1 u16 edge: stored depth dtype is uint16", cb["depth"].dtype == np.uint16, f"dtype={cb['depth'].dtype}")
    check("R1 u16 edge: stored u16 field [32767, 32768, 65534, 65535, 65535, 65535] (escapes clamp to 65535)",
          cb["depth"][:6].tolist() == [32767, 32768, 65534, 65535, 65535, 65535], f"{cb['depth'][:6].tolist()}")
    check("R1 u16 edge: escapes are exactly pixels 4,5 = 65536, 65537 cm (65535 cm is NOT an escape), uint32 idx and val",
          r_esc(cb, "esc_idx") == [4, 5] and r_esc(cb, "esc_val") == [65536, 65537]
          and "esc_idx" in cb and cb["esc_idx"].dtype == np.uint32 and cb["esc_val"].dtype == np.uint32, f"idx={r_esc(cb, 'esc_idx')} val={r_esc(cb, 'esc_val')}")
    check("R1 u16 edge: decoded depth cm == [32767, 32768, 65534, 65535, 65536, 65537] exactly",
          r_cm(o, 6) == [32767, 32768, 65534, 65535, 65536, 65537], f"{r_cm(o, 6)}")
    check("R1 u16 edge: decoded depth never negative and f64", bool((o["depth"] > 0).all()) and o["depth"].dtype == np.float64)

# R1b: exactly 65535 cm (655.35 m) x3: NOT escapes, so no escape list and no hybrid switch (3*8 > 16 would flip it if they counted)
cb, o = r_run("R1b", [655.35, 655.35, 655.35])
if cb is not None:
    check("R1b three depths at exactly 65535 cm: mode u16esc, empty escape list",
          r_mode(cb) == 0 and r_size(cb, "esc_idx") == 0 and r_size(cb, "esc_val") == 0, f"mode={r_mode(cb)} esc={r_esc(cb, 'esc_idx')}")
    check("R1b three depths at exactly 65535 cm: stored u16 [65535]*3 and decoded exactly 65535 cm",
          cb["depth"][:3].tolist() == [65535] * 3 and r_cm(o, 3) == [65535] * 3, f"{cb['depth'][:3].tolist()} {r_cm(o, 3)}")

# R1c: exactly 65536 cm (655.36 m) x3: three escapes -> hybrid switch to u24cm, exact decode
cb, o = r_run("R1c", [655.36, 655.36, 655.36])
if cb is not None:
    check("R1c three depths at exactly 65536 cm: mode u24cm (3 escapes * 8 = 24 > 16), 3-byte depth field",
          r_mode(cb) == 1 and cb["depth"].shape == (16, 3) and cb["depth"].dtype == np.uint8, f"mode={r_mode(cb)} shape={cb['depth'].shape}")
    check("R1c three depths at exactly 65536 cm: u24 bytes [0, 0, 1] little-endian and decoded exactly 65536 cm",
          cb["depth"][:3].tolist() == [[0, 0, 1]] * 3 and r_cm(o, 3) == [65536] * 3, f"{cb['depth'][:3].tolist()} {r_cm(o, 3)}")

# R1d: one escape at exactly 65536 cm in u16esc mode must not wrap to 0 in the u16 field
cb, o = r_run("R1d", [655.36])
if cb is not None:
    check("R1d single 65536 cm: u16esc, escape [0] -> 65536, decoded exactly 65536 cm (no wrap to 0)",
          r_mode(cb) == 0 and r_esc(cb, "esc_idx") == [0] and r_esc(cb, "esc_val") == [65536] and r_cm(o, 1) == [65536],
          f"mode={r_mode(cb)} esc={r_esc(cb, 'esc_idx')}/{r_esc(cb, 'esc_val')} dec={r_cm(o, 1)}")

# R2: u24 range edge. max exactly 2^24-1 cm = 167,772.15 m must stay u24cm and decode exactly
cb, o = r_run("R2", [167772.15, 167772.15, 167772.15])
if cb is not None:
    check("R2 three depths at exactly 16,777,215 cm: mode u24cm (stays u24 at its last value, no refusal)", r_mode(cb) == 1, f"mode={r_mode(cb)}")
    check("R2 three depths at exactly 16,777,215 cm: u24 bytes [255, 255, 255] and decoded exactly 16777215 cm",
          cb["depth"][:3].tolist() == [[255, 255, 255]] * 3 and r_cm(o, 3) == [16777215] * 3, f"{cb['depth'][:3].tolist()} {r_cm(o, 3)}")

# R2b: 2^24 cm = 167,772.16 m x3 cannot be u24: must fall back to u16esc with u32 escapes (no wrap to 0, no raise)
cb, o = r_run("R2b", [167772.16, 167772.16, 167772.16])
if cb is not None:
    check("R2b three depths at exactly 16,777,216 cm: falls back to u16esc with escapes [16777216]*3",
          r_mode(cb) == 0 and r_esc(cb, "esc_idx") == [0, 1, 2] and r_esc(cb, "esc_val") == [16777216] * 3,
          f"mode={r_mode(cb)} esc={r_esc(cb, 'esc_idx')}/{r_esc(cb, 'esc_val')}")
    check("R2b three depths at exactly 16,777,216 cm: decoded exactly 16777216 cm (not 0)", r_cm(o, 3) == [16777216] * 3, f"{r_cm(o, 3)}")

# R2c: one value past the u24 range among u24-range values: the whole camera-frame falls back to u16esc
cb, o = r_run("R2c", [167772.15, 167772.15, 167772.16])
if cb is not None:
    check("R2c depths 16777215, 16777215, 16777216 cm: u16esc, escapes [16777215, 16777215, 16777216], exact decode",
          r_mode(cb) == 0 and r_esc(cb, "esc_val") == [16777215, 16777215, 16777216] and r_cm(o, 3) == [16777215, 16777215, 16777216],
          f"mode={r_mode(cb)} esc={r_esc(cb, 'esc_val')} dec={r_cm(o, 3)}")

# R3: refusal guards (literal exception types and messages)
def r_raises(exc, fn):
    try:
        fn()
    except exc as ex:
        return ex
    except Exception as ex:
        return ("wrong", type(ex).__name__)
    return None

fr2 = F.SourceFrame(cam=o_cam("main", 1000.0, 8, 2), rgb=np.zeros((2, 8, 3), np.uint8), depth_m=np.full((2, 8), 20.0), keep_mask=None, stride=2, labels=None)
ex = r_raises(ValueError, lambda: HY.encode([("main", fr2, None)]))
check("R3 encode with stride=2 raises ValueError('stride must be 1 ...')", isinstance(ex, ValueError) and str(ex).startswith("stride must be 1"), f"got {ex!r}")
ex = r_raises(ValueError, lambda: HY.reference([("main", fr2, None)]))
check("R3 reference with stride=2 raises ValueError('stride must be 1 ...')", isinstance(ex, ValueError) and str(ex).startswith("stride must be 1"), f"got {ex!r}")
ex = r_raises(HY.UnstorableDepth, lambda: HY._enc_depth_q("u16esc", np.array([4294967296], np.int64)))
check("R3 _enc_depth_q(u16esc, [2^32 cm]) raises UnstorableDepth (u32-cm escape cannot hold it)", isinstance(ex, HY.UnstorableDepth), f"got {ex!r}")
ex = r_raises(HY.UnstorableDepth, lambda: HY._enc_depth_q("u24cm", np.array([16777216], np.int64)))
check("R3 _enc_depth_q(u24cm, [2^24 cm]) raises UnstorableDepth", isinstance(ex, HY.UnstorableDepth), f"got {ex!r}")
r = r_safe("R3 u32 max", lambda: HY._enc_depth_q("u16esc", np.array([1, 4294967295], np.int64)))
check("R3 _enc_depth_q(u16esc, [1, 2^32-1 cm]) accepts the u32 max: u16 [1, 65535], escape [1] -> 4294967295",
      r is not None and r["depth"].tolist() == [1, 65535] and r["esc_idx"].tolist() == [1] and r["esc_val"].tolist() == [4294967295], f"{r}")
r = r_safe("R3 u24 max", lambda: HY._enc_depth_q("u24cm", np.array([16777215, 1], np.int64)))
check("R3 _enc_depth_q(u24cm, [2^24-1, 1]) accepts the u24 max: bytes [[255,255,255],[1,0,0]]",
      r is not None and r["depth"].tolist() == [[255, 255, 255], [1, 0, 0]], f"{r}")
ex = r_raises(ValueError, lambda: HY._enc_depth_q("bogus", np.array([1], np.int64)))
check("R3 _enc_depth_q(unknown codec) raises ValueError", isinstance(ex, ValueError), f"got {ex!r}")

# R4: output dtype contract of encode / decode / reference (non-empty, multi-camera, and empty)
r_items = [("main", F.SourceFrame(cam=o_cam("main", 1000.0, 8, 2), rgb=np.zeros((2, 8, 3), np.uint8), depth_m=np.full((2, 8), 20.0), keep_mask=None, stride=1, labels=None), None),
           ("wide", F.SourceFrame(cam=o_cam("wide", 92.0, 8, 2), rgb=np.zeros((2, 8, 3), np.uint8), depth_m=np.full((2, 8), 20.0), keep_mask=None, stride=1, labels=None), None)]
rb = HY.encode(r_items)
for what, o in (("decode", HY.decode(rb)), ("reference", HY.reference(r_items))):
    check(f"R4 {what} non-empty dtypes: pts f64, cols u8, foot f64, labels u8, cam_index i8, depth f64",
          (o["pts"].dtype, o["cols"].dtype, o["foot"].dtype, o["labels"].dtype, o["cam_index"].dtype, o["depth"].dtype)
          == (np.float64, np.uint8, np.float64, np.uint8, np.int8, np.float64),
          f"{[str(o[k].dtype) for k in DOC_KEYS]}")
    check(f"R4 {what} non-empty: two cameras, 32 points, cam_index has both values",
          o["pts"].shape == (32, 3) and sorted(set(o["cam_index"].tolist())) == sorted(HY.ORDER[c] for c in ("main", "wide")), f"{o['pts'].shape}")
for label, it in (("encode([])", []), ("all-NaN frame", [("main", frame5(np.full((h, w), np.nan)), None)])):
    b = HY.encode(it)
    for what, o in (("decode", HY.decode(b)), ("reference", HY.reference(it))):
        check(f"R4 {what} empty ({label}): shapes pts (0,3) cols (0,3) foot (0,) labels (0,) cam_index (0,) depth (0,)",
              (o["pts"].shape, o["cols"].shape, o["foot"].shape, o["labels"].shape, o["cam_index"].shape, o["depth"].shape)
              == ((0, 3), (0, 3), (0,), (0,), (0,), (0,)), f"{[o[k].shape for k in DOC_KEYS]}")
        check(f"R4 {what} empty ({label}): dtypes pts f64, cols u8, foot f64, labels u8, cam_index i8, depth f64",
              (o["pts"].dtype, o["cols"].dtype, o["foot"].dtype, o["labels"].dtype, o["cam_index"].dtype, o["depth"].dtype)
              == (np.float64, np.uint8, np.float64, np.uint8, np.int8, np.float64),
              f"{[str(o[k].dtype) for k in DOC_KEYS]}")

# R5: the module ships no dead helpers (Skeptic Nit 5). _esc_count / quantize_depth_m / decoded_depth_cm / blob_nbytes had no
# production caller; the tests derive escape counts from their own constructed inputs instead of the codec's own helper.
for name in ("blob_nbytes", "quantize_depth_m", "decoded_depth_cm", "_esc_count"):
    check(f"R5 dead helper '{name}' is not shipped in the module", not hasattr(HY, name))

print(f"\nchecks {len(res)}, fails {sum(not r for r in res)}")
sys.exit(1 if not all(res) else 0)
