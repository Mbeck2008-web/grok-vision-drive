"""pixlean_u16hyb: RV point-cloud layout/quantization codec (Tracer, swarm-2). Offline research codec; not wired into any
runtime, safety or control path.

Layout (per camera, per frame), pixel-implicit: pixel index is implicit in raster order over the kept mask.
  kmask   : packbits of kept pixels (valid depth and outside the ego body)            1 bit / px
  depth   : quantized PLANAR depth on the 1 cm grid (numpy rint = round-half-to-even, minimum 1 cm), stored as
              u16esc : u16 cm + escape list (u32 index + u32 cm on the same rint grid) for quantized depth > 655.35 m; u32 cm is exact up to
                       2^32-1 cm = 42,949,672.95 m. Decoded depth is f64 metres (integer cm / 100)
              u24cm  : 3-byte cm
            mode byte (uint8, 0 = u16esc, 1 = u24cm) per camera-frame; u24cm iff quantized escapes > kept/8 AND
            max quantized depth <= 2^24-1 cm (167,772.15 m).
  cols    : rgb uint8 x3 ; labels: uint8
  foot    : f16 splat footprint computed from the RAW f64 depth BEFORE quantization (default path, +2 B/pt)
NaN / +-inf / <=0 depth, sky-masked pixels, and depths above the u32-cm max (quantized cm > 4,294,967,295) take the SENTINEL
path: never stored and never decoded as points. The same sentinel path applies to (C2) depths below the 1 cm near clip
(rint(depth*100) == 0, i.e. raw depth <= 0.005 m) and (C6) kept pixels whose RAW f64 foot does not fit in f16 (> 65504 m, would
become inf). There is no 1 cm floor and no foot clamp.
C7 limit (documented, no code change): the stored f16 foot is subnormal below 6.1e-5 m, i.e. for planar depth below about
6.1e-5 * min(fx, fy) m (narrow f=635: ~0.039 m; main f=392.5: ~0.024 m; wide f=92: ~0.0056 m, already below the near clip). There
the f16 relative error vs the raw f64 foot exceeds 4.9e-4 (Breaker C7: 1.6e-2 at 0.001 m narrow, which is now itself a sentinel).
Decode -> {"pts" (N,3) f64, "depth" (N,) f64 planar metres (quantized, exact on the cm grid), "cols", "foot", "labels", "cam_index"}
in the order of rv_far_view.merge_cameras.

Geometry comes from the vendored copy python/viz/rvcomp/_rv_far_ref.py (from origin/gvd/rv-far-visualizer @ 49be807).
python/viz/rv_far_view.py has been on origin/main since #323 (c193e8f); the vendored copy is kept deliberately so this codec does
not depend on that module (it AST-matches main's rv_far_view; see _rv_far_ref.py).

C2 near-clip contract (GVD ruling): the codec drops only depth with rint(depth*100) == 0, i.e. raw depth <= 0.005 m. It does NOT
apply cam.near_m. The RV producers do not near-filter either: rv_far_view.unproject_unbounded states "No near/far range test", and
scripts/rv_far_preview.gather builds its keep mask from sky/road semantics only. So a depth between 0.005 m and cam.near_m is
encoded and decoded as a point. The first caller that needs near-plane filtering owns that filtering.
"""
from __future__ import annotations
import numpy as np
from python.viz.rvcomp import _rv_far_ref as F

ORDER = {c: k for k, c in enumerate(F.RV_FAR_RIG)}

def cam_points(frame, tf):
    """-> (pts f64 (n,3), cols u8, foot f64, lab u8, depth f32 planar, valid_mask HxW, cut_over_valid bool[nv])."""
    if int(frame.stride) != 1:
        raise ValueError("stride must be 1 (same density = every pixel)")
    # SENTINEL path for depths above the u32-cm max (42,949,672.95 m): treated exactly like NaN / +-inf (not a point).
    d0 = np.asarray(frame.depth_m)
    ok_store = storable_depth_mask(d0)
    with np.errstate(invalid="ignore"):
        raw_valid = np.isfinite(d0.astype(np.float64)) & (d0 > 0)
    if not bool(np.all(ok_store[raw_valid])):
        d_s = np.array(d0, dtype=np.float64, copy=True)
        d_s[raw_valid & ~ok_store] = np.nan
        frame = F.SourceFrame(cam=frame.cam, rgb=frame.rgb, depth_m=d_s, keep_mask=frame.keep_mask, stride=frame.stride, labels=frame.labels)
    p, c, f = F.unproject_unbounded(frame)
    lab = F.unproject_labels(frame) if frame.labels is not None else np.full(p.shape[0], 255, np.uint8)
    d = np.asarray(frame.depth_m)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d.astype(np.float64)) & (d > 0)
    if frame.keep_mask is not None:
        valid &= np.asarray(frame.keep_mask, bool)
    dep = d[valid]
    body = F.outside_ego_body(p)
    p, c, f, lab, dep = p[body], c[body], f[body], lab[body], dep[body]
    cut_valid = ~body                                   # over the valid pixels (raster order)
    # C6 (ruling: NO clamp): a kept pixel whose RAW f64 foot does not fit in f16 (would be +-inf) takes the SENTINEL path.
    with np.errstate(invalid="ignore", over="ignore"):
        foot_ok = np.isfinite(np.asarray(f, np.float64)) & (np.abs(np.asarray(f, np.float64)) <= F16_MAX)
    if not bool(foot_ok.all()):
        bad_valid = np.zeros(body.shape[0], bool)       # over the valid pixels (raster order)
        bad_valid[np.nonzero(body)[0][~foot_ok]] = True
        vy, vx = np.nonzero(valid)
        valid[vy[bad_valid], vx[bad_valid]] = False
        p, c, f, lab, dep = p[foot_ok], c[foot_ok], f[foot_ok], lab[foot_ok], dep[foot_ok]
        cut_valid = cut_valid[~bad_valid]
    if tf is not None:
        p = F.rigid(p, tf[0], tf[1])
    return p, c, f, lab, dep, valid, cut_valid


def reference(items):
    """Reference cloud + per-point planar depth (same order as merge_cameras with an unlimited budget)."""
    parts = []
    for cid, fr, tf in sorted(items, key=lambda it: ORDER[it[0]]):
        p, c, f, l, d, _, _ = cam_points(fr, tf)
        if p.shape[0] == 0:
            continue
        parts.append((cid, {"pts": p, "cols": c, "foot": f, "labels": l, "depth": np.asarray(d, np.float64)}))
    return _assemble(parts, None)   # empty frame -> pts (0,3), no exception


def blob_nbytes(b) -> int:
    return sum(a.nbytes for cb in b["cams"].values() for a in cb.values() if isinstance(a, np.ndarray))


def _assemble(parts, order):
    out = {k: [] for k in ("pts", "cols", "foot", "labels", "cam_index", "depth")}
    for cid, d in parts:
        if "depth" in d:
            out["depth"].append(d["depth"])
        for k in ("pts", "cols", "foot", "labels"):
            out[k].append(d[k])
        out["cam_index"].append(np.full(d["pts"].shape[0], ORDER[cid], np.int8))
    empty = {"pts": np.empty((0, 3)), "cols": np.empty((0, 3), np.uint8), "foot": np.empty(0), "labels": np.empty(0, np.uint8),
             "cam_index": np.empty(0, np.int8), "depth": np.empty(0)}
    # Always return every key, "depth" included: with no parts (empty frame / every pixel a sentinel) "depth" is empty[k] = (0,).
    return {k: (np.concatenate(v) if v else empty[k]) for k, v in out.items()}

U16_MAX = 65535
U24_MAX = (1 << 24) - 1
U32_CM_MAX = (1 << 32) - 1          # 4,294,967,295 cm = 42,949,672.95 m: largest depth an escape (u32 cm) can hold

def _kept_data(fr, tf):
    d = np.asarray(fr.depth_m)
    p, c, f, lab, dep, valid, cut = cam_points(fr, tf)
    kept = valid.copy()
    kept[valid] = ~cut
    return d, c, f, lab, dep, valid, kept

def _u24_write(q):
    q = q.astype(np.uint32)
    return np.stack([(q & 255).astype(np.uint8), ((q >> 8) & 255).astype(np.uint8), ((q >> 16) & 255).astype(np.uint8)], axis=1)

def _u24_read(b):
    b = b.astype(np.uint32)
    return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)

class UnstorableDepth(ValueError):
    """A depth no code of this codec can hold: the frame is refused, never clipped/wrapped/aliased."""

def _qcm_raw(dep):
    """rint(depth_m * 100) as float64 (may be huge / non-finite for absurd inputs); callers mask invalid px."""
    with np.errstate(invalid="ignore", over="ignore"):
        return np.rint(np.asarray(dep, np.float64) * 100.0)

F16_MAX = float(np.finfo(np.float16).max)   # 65504

def storable_depth_mask(dep):
    """True where a depth is a storable point. All checks are in float64 BEFORE any integer cast:
      - finite and > 0 (NaN / +-inf / <= 0 are sentinels),
      - quantized cm = rint(depth * 100) >= 1: below the 1 cm near clip (raw depth <= 0.005 m, where rint gives 0 and the old
        max(rint, 1) floor decoded 1 cm) -> SENTINEL,
      - quantized cm <= U32_CM_MAX (2^32-1 cm = 42,949,672.95 m), which also excludes everything that would overflow int64.
    Sentinel = skipped, never decoded as a finite point."""
    d = np.asarray(dep, np.float64)
    q = _qcm_raw(d)
    with np.errstate(invalid="ignore"):
        return np.isfinite(d) & (d > 0) & np.isfinite(q) & (q >= 1.0) & (q <= U32_CM_MAX)

def quantize_cm(dep):
    """SPEC (a): quantize depth (m) to the 1 cm grid BEFORE encoding. Rounding = round-half-to-even (numpy rint).
    Result is an integer number of cm (int64). No floor: callers only pass storable depths (rint >= 1 cm, <= U32_CM_MAX), which the
    sentinel filter in cam_points guarantees, so the int64 cast cannot overflow."""
    q = _qcm_raw(dep)
    return q.astype(np.int64)

def quantize_depth_m(dep):
    """Quantized depth in metres as f64 (integer cm / 100 is exact in f64 up to 2^53 cm)."""
    return quantize_cm(dep).astype(np.float64) / 100.0

def _esc_count(dep):
    """escapes = kept points whose QUANTIZED depth exceeds the u16 cm range (65535 cm). Off-grid is no longer an escape."""
    return int((quantize_cm(dep) > U16_MAX).sum())

def _enc_depth_q(codec, qcm):
    """Encode already-quantized integer-cm depths (spec a). Escapes are u32 cm on the same rint grid (4 B, exact to 42,949,672.95 m)."""
    if qcm.size and int(qcm.max()) > U32_CM_MAX:
        raise UnstorableDepth("quantized depth exceeds u32-cm range")
    if codec == "u24cm":
        if qcm.max() > U24_MAX:
            raise UnstorableDepth("quantized depth exceeds u24-cm range")
        return {"depth": _u24_write(qcm)}
    if codec == "u16esc":
        over = qcm > U16_MAX
        q = np.minimum(qcm, U16_MAX).astype(np.uint16)
        idx = np.nonzero(over)[0].astype(np.uint32)
        return {"depth": q, "esc_idx": idx, "esc_val": qcm[idx].astype(np.uint32)}
    raise ValueError(codec)

def _dec_depth_q(codec, cb):
    """-> f64 depth in METRES, exact on the 1 cm grid (integer cm / 100)."""
    if codec == "u24cm":
        return _u24_read(cb["depth"]).astype(np.float64) / 100.0
    if codec == "u16esc":
        d = cb["depth"].astype(np.float64) / 100.0
        if cb["esc_idx"].size:
            d[cb["esc_idx"]] = cb["esc_val"].astype(np.float64) / 100.0
        return d
    raise ValueError(codec)

def decoded_depth_cm(blob, cid):
    """Integer-cm depth of the kept pixels of one camera, in raster order (int64)."""
    cb = blob["cams"][cid]
    codec = "u24cm" if int(cb["mode"][0]) == 1 else "u16esc"
    return np.rint(_dec_depth_q(codec, cb) * 100.0).astype(np.int64)

def enc_pixlean_u16hyb(items):
    """SPEC (a) + FINAL FOOT RULING (default path):
    - depth: every valid kept depth quantized to the planar 1 cm grid with numpy rint (round-half-to-even, min 1 cm) BEFORE encoding;
      u24cm chosen iff (quantized escapes > kept/8) AND (max quantized depth <= U24_MAX); mode byte 0 = u16esc, 1 = u24cm.
    - foot: computed from the RAW f64 depth (before quantization) by rv_far_view and stored as f16 per kept point (+2 B/pt).
      Re-deriving foot from the quantized depth (0 B) is kept only as the experimental variant pixlean_u16hyb_refoot."""
    cams = {}
    for cid, fr, tf in sorted(items, key=lambda it: ORDER[it[0]]):
        d, c, f, lab, dep, valid, kept = _kept_data(fr, tf)
        nk = int(kept.sum())
        if nk == 0:
            continue
        qcm = quantize_cm(dep)
        use24 = (int((qcm > U16_MAX).sum()) * 8 > nk) and int(qcm.max()) <= U24_MAX
        codec = "u24cm" if use24 else "u16esc"
        cb = {"cols": c, "labels": lab, "foot": np.asarray(f, np.float64).astype(np.float16), "kmask": np.packbits(kept.ravel()),
              "shape": d.shape, "cam": fr.cam, "tf": tf, "mode": np.array([1 if use24 else 0], np.uint8)}
        cb.update(_enc_depth_q(codec, qcm))
        cams[cid] = cb
    return {"name": "pixlean_u16hyb", "cams": cams}

def dec_pixlean_u16hyb(blob, pts_dtype=np.float64):
    parts = []
    for cid, cb in blob["cams"].items():
        codec = "u24cm" if int(cb["mode"][0]) == 1 else "u16esc"
        h, w = cb["shape"]
        cam = cb["cam"]
        kept = np.unpackbits(cb["kmask"], count=h * w).reshape(h, w).astype(bool)
        ys, xs = np.nonzero(kept)
        d = _dec_depth_q(codec, cb)
        xg = (xs + 0.5 - cam.cx) / cam.fx * d
        yg = -(ys + 0.5 - cam.cy) / cam.fy * d
        p = np.asarray(cam.pos, np.float64) + np.stack([xg, yg, d], axis=-1) @ cam.rotation_matrix()
        if cb["tf"] is not None:
            p = F.rigid(p, cb["tf"][0], cb["tf"][1])
        parts.append((cid, {"pts": p.astype(pts_dtype, copy=False), "cols": cb["cols"], "foot": cb["foot"].astype(np.float64),
                            "labels": cb["labels"], "depth": np.asarray(d, np.float64)}))
    return _assemble(parts, None)

encode, decode = enc_pixlean_u16hyb, dec_pixlean_u16hyb
