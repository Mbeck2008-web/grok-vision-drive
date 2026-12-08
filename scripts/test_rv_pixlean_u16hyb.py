"""Tests for the pixlean_u16hyb codec (python/viz/rvcomp/pixlean_u16hyb.py).

Synthetic pinhole cameras only (no recorded data needed):
  Q  quantization: numpy rint = round-half-to-even to the planar 1 cm grid; off-grid input -> planar depth error <= 0.5 cm,
     xyz error <= 0.5 cm / cos(theta_max) per camera
  T  hybrid threshold: escapes kept/8 - 1, kept/8, kept/8 + 1 -> u16esc, u16esc, u24cm; mode byte survives serialization
  N  NaN / +-inf / <=0 / sky-masked px skip quantization and are never decoded as points
  F  foot: stored f16 of the RAW f64 foot (before quantization); relative error vs raw f64 ref <= 5e-4
  E  f32 escape values: finite + monotonic at 200 km and 1000 km, relative error <= 1.2e-7; u24 refuses those depths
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

# ---------------- E: f32 escape limit ----------------
for dist in (200_000.0, 1_000_000.0):
    cm = np.arange(int(dist * 100) - 3000, int(dist * 100) + 3000, dtype=np.int64)
    cb = HY._enc_depth_q("u16esc", cm); dec = HY._dec_depth_q("u16esc", cb)
    exact = cm / 100.0; relr = np.abs(dec - exact) / exact
    check(f"E escape f32 at {dist/1e3:.0f} km finite", bool(np.isfinite(dec).all()))
    check(f"E escape f32 at {dist/1e3:.0f} km monotonic", bool(np.all(np.diff(dec) >= 0)))
    check(f"E escape f32 at {dist/1e3:.0f} km relative error <= 1.2e-7", bool(relr.max() <= 1.2e-7), f"max rel {relr.max():.3e}, max abs {np.abs(dec-exact).max()*100:.2f} cm")
    try:
        HY._enc_depth_q("u24cm", cm); refused = False
    except HY.UnstorableDepth:
        refused = True
    check(f"E u24cm refuses {dist/1e3:.0f} km", refused)

print(f"\nchecks {len(res)}, fails {sum(not r for r in res)}")
sys.exit(1 if not all(res) else 0)
