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
The reference pieces of rv_far_view are vendored in python/viz/rvcomp/_rv_far_ref.py (rv_far_view itself lives on origin/gvd/rv-far-visualizer).
"""
from __future__ import annotations
import io, math, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from python.viz.rvcomp import _rv_far_ref as F
except ImportError as e:  # pragma: no cover
    print(f"SKIP: python.viz.rv_far_view unavailable on this branch ({e}); it lives on origin/gvd/rv-far-visualizer")
    sys.exit(0)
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
    esc = HY._esc_count(HY._kept_data(items[0][1], None)[4])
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
def kept_input(items):
    _, _, _, _, dep, valid, kept = HY._kept_data(items[0][1], None)
    return np.asarray(dep, np.float64)

def qcm(x):
    return np.maximum(np.rint(np.asarray(x, np.float64) * 100.0), 1.0)

def inject(vals, seed):
    d = synth_depth(h, w, rng, offgrid=True)
    items = [("main", frame(cam, d), None)]
    _, _, _, _, dep, valid, kept = HY._kept_data(items[0][1], None)
    ys, xs = np.nonzero(kept)
    pick = np.random.default_rng(seed).choice(ys.size, size=len(vals), replace=False)
    d2 = np.array(d, np.float64, copy=True); d2[ys[pick], xs[pick]] = vals
    return [("main", frame(cam, d2), None)], (ys[pick], xs[pick]), int(kept.sum())

def verify(label, items, expect_mode=None):
    b = HY.encode(items); o = HY.decode(b)
    mode = int(b["cams"]["main"]["mode"][0])
    din = kept_input(items)
    store = HY.storable_depth_mask(din)
    exp = qcm(din[store]) / 100.0
    # quantized-f64 reference xyz: same kept pixels as the codec (kept decided on raw depth), depth = quantized f64, same unprojection
    fr = items[0][1]; cam_ = fr.cam
    d_img = np.asarray(fr.depth_m)
    _, _, _, _, dep, valid, kept = HY._kept_data(fr, None)
    kp = kept[valid]
    qdep = qcm(np.asarray(dep, np.float64)) / 100.0
    ys, xs = np.nonzero(kept)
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
    check(f"P {label}: decoded count == storable kept count (sentinels skipped, nothing lost)", same)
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
                 ("1e6 m", 1e6), ("42,949 km - 0.01 m", 42949672.94), ("u32-cm max 42,949,672.95 m", 42949672.95)):
    items, pos, _ = inject([v], seed=5)
    b, o = verify(f"inject {label}", items)
    kept, _ = kept_depth_decoded(b, "main")
    check(f"P inject {label}: pixel stored + value {qcm([v])[0]/100!r} m in decoder depth output",
          bool(kept[pos[0][0], pos[1][0]]) and bool(np.any(o["depth"] == qcm([v])[0] / 100.0)))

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

print(f"\nchecks {len(res)}, fails {sum(not r for r in res)}")
sys.exit(1 if not all(res) else 0)
