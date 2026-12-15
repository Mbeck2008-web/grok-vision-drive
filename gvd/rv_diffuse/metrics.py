"""Pure numpy/cv2 metrics for the RV diffusion smoother eval (task 4, Breaker).

No torch, no downloads. Every function takes uint8 images (HxWx3) and a validity mask (HxW) and
returns finite floats, or None when a region has no pixels (never NaN, never inf).
Thresholds are pre-registered in /workspace/shared-cache/handoffs/rv_diff_eval_prereg.md (r2).

Pixel sets. The valid and hole regions partition the image (valid == 1 / valid == 0).

* rv_deviation   : valid == 1 pixels, out vs the RV render, in a LOW band (gaussian sigma 4, masked
                   normalised to valid px; the model projects this band onto rv) and a HIGH band
                   (the rest). REPORT ONLY, never a fail gate: fixing seams and hatch changes those px.
* contradiction (the FAIL family, every check reported separately for the VALID set and the HOLE set):
  - mem          : pixels with mem_valid == 1 (optional mem HxWx3 + mem_valid HxW), out vs world memory.
  - labels       : pixels with labels > 0 (optional labels HxW uint8), out colour vs the per-class median
                   colour of rv over (valid == 1 and label == c).
  - consistency  : per label class (interior px, class mask eroded 1 px), out mean colour and gradient
                   energy vs the target (or vs mem on mem_valid px when no target). Flags invented
                   texture on flat classes (sky, road).
* no mem and no labels -> contradiction is "n/a", never a pass.

LPIPS-lite is NOT LPIPS: a numpy proxy (3-level pyramid of colour + Laplacian + Sobel features, mean
abs difference). Use it for ranking only. PSNR is capped at PSNR_CAP dB so identical images are finite.
Empty (0-pixel) images raise ValueError; 1x1 and odd sizes are supported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

PSNR_CAP = 100.0
_C1 = (0.01 * 255.0) ** 2
_C2 = (0.03 * 255.0) ** 2
SSIM_SIGMA = 1.5
SSIM_KSIZE = 11
LPIPS_LEVELS = 3
MEM_DEV_THRESH = 32       # max-channel |out - mem| (0-255) that counts as a contradiction
LABEL_DEV_THRESH = 96     # max-channel distance of out from the class median colour of rv
LABEL_MIN_REF_PX = 64     # classes with fewer reference px are skipped
CONS_COLOR_THRESH = 24    # class mean colour diff (levels) that makes a class inconsistent
CONS_GRAD_THRESH = 3.0    # class gradient-energy excess (levels/px) that makes a class inconsistent
CONS_MIN_PX = 64
RV_DEV_THRESH = 16        # report-only
LOW_BAND_SIGMA = 4.0


class ManifestError(ValueError):
    """The split manifest is missing, its sha does not match, or val leaks into train."""


# ---- validation ----------------------------------------------------------------------------------
def check_image(name: str, a) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"{name}: expected HxWx3, got shape {a.shape}")
    if a.dtype != np.uint8:
        raise ValueError(f"{name}: expected uint8, got {a.dtype}")
    if a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"{name}: empty image {a.shape}")
    return a


def check_mask(name: str, m, shape) -> np.ndarray:
    m = np.asarray(m)
    if m.ndim != 2:
        raise ValueError(f"{name}: expected HxW, got shape {m.shape}")
    if m.dtype not in (np.uint8, np.bool_):
        raise ValueError(f"{name}: expected uint8 or bool, got {m.dtype}")
    if m.shape != tuple(shape[:2]):
        raise ValueError(f"{name}: shape {m.shape} != image {tuple(shape[:2])}")
    return m != 0


def check_labels(lab, shape) -> np.ndarray:
    lab = np.asarray(lab)
    if lab.ndim != 2 or lab.dtype != np.uint8 or lab.shape != tuple(shape[:2]):
        raise ValueError(f"labels: expected HxW uint8 matching image {tuple(shape[:2])}, got {lab.shape} {lab.dtype}")
    return lab


def check_pair(rv, valid, target, out=None):
    rv = check_image("rv", rv)
    tgt = check_image("target", target)
    if tgt.shape != rv.shape:
        raise ValueError(f"target: shape {tgt.shape} != rv {rv.shape}")
    v = check_mask("valid", valid, rv.shape)
    if out is not None:
        o = check_image("out", out)
        if o.shape != rv.shape:
            raise ValueError(f"out: shape {o.shape} != rv {rv.shape}")
        return rv, v, tgt, o
    return rv, v, tgt


def region_masks(valid):
    """(valid_mask, hole_mask): a partition of the image."""
    v = np.asarray(valid) != 0
    return v, ~v


# ---- PSNR / SSIM / LPIPS-lite ----------------------------------------------------------------------
def psnr(a, b, mask=None):
    a = check_image("a", a)
    b = check_image("b", b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        m = check_mask("mask", mask, a.shape)
        if not m.any():
            return None
        d = d[m]
    mse = float(d.mean())
    if mse <= 0.0:
        return PSNR_CAP
    return float(min(PSNR_CAP, 10.0 * np.log10(255.0 * 255.0 / mse)))


def ssim_map(a, b):
    """Per-pixel SSIM (mean over channels), Gaussian window 11 / sigma 1.5, reflect borders."""
    x = a.astype(np.float64)
    y = b.astype(np.float64)

    def blur(z):
        return cv2.GaussianBlur(z, (SSIM_KSIZE, SSIM_KSIZE), SSIM_SIGMA, borderType=cv2.BORDER_REFLECT)

    mx, my = blur(x), blur(y)
    # no clamp of the variances: clamping one but not the covariance made SSIM(x, x) = 0.99999999999992 on a 1x2 constant-255 image
    # (counterexample found by hypothesis); unclamped, x == y gives 2*cxy == vx + vy bit for bit. C2 >> the 1e-10 rounding noise.
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my
    s = ((2 * mx * my + _C1) * (2 * cxy + _C2)) / ((mx * mx + my * my + _C1) * (vx + vy + _C2))
    return s.reshape(x.shape).mean(axis=2)


def ssim(a, b, mask=None):
    a = check_image("a", a)
    b = check_image("b", b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    s = ssim_map(a, b)
    if mask is not None:
        m = check_mask("mask", mask, a.shape)
        if not m.any():
            return None
        s = s[m]
    # No clip: the mean of the per-pixel SSIM is already in [-1, 1] for uint8 inputs (see the bound below), so a clip
    # could never bind and only hid a surviving mutant (ssim_no_clip).
    # Bound (Skeptic fix 2). Blur = cv2 Gaussian 11x11 sigma 1.5, reflect borders, float64. Let w_j >= 0 be the weights it
    # applies at one output pixel, S = sum w_j, <z> = sum w_j z_j, Q_ab = S <ab> - <a><b>. Then Q_xx, Q_yy >= 0 and
    # Q_xx + Q_yy - 2 Q_xy = Q_dd >= 0 for d = x - y (weighted variance), and |Q_xy| <= sqrt(Q_xx Q_yy). With exact weighted
    # moments the SSIM is L * CS with L = (2 <x><y> + C1 S^2)/(<x>^2 + <y>^2 + C1 S^2) in (0, 1] and
    # CS = (2 Q_xy + C2 S^2)/(Q_xx + Q_yy + C2 S^2) in (-1, 1], so it lies in (-1, 1].
    # Rounding: |S - 1| <= 1e-14, |B(z) - <z>| <= 1e-11 for means and <= 1e-9 for squares/products (measured maxima over
    # shapes 1x1..100x7 are 3.3e-16, 8.2e-14, 2.6e-11), plus float64 rounding of the products and differences.
    # Write s = 1 - margin / den with margin = Bc (mx - my)^2 + (2 mx my + C1) N, N = vx + vy - 2 cxy, Bc = vx + vy + C2,
    # den = (mx^2 + my^2 + C1) Bc > 0. If N >= 0 then margin >= 0. If N < 0 then |N - Q_dd / S^2| <= 3.1e-8, so
    # Q_dd < 3.1e-8. A non-constant integer d on the support has Q_dd >= w_min (S - w_min) >= 1.06e-6 (w_min = 1.06e-6 is the
    # smallest Gaussian tap; smaller images have larger minima), so d is constant on the support: either d = 0, where
    # x == y makes N = 0 exactly, or |d| >= 1, where (mx - my)^2 >= 0.999. Then
    # (2 mx my + C1) |N| <= 1.3e5 * 3.1e-8 = 0.0040 < 57.9 <= Bc (mx - my)^2, so margin > 0.
    # Lower end: CS + 1 >= 2 C2 S^2 / (Q_xx + Q_yy + C2 S^2) >= 0.00359 because Q_xx + Q_yy <= S^2 * 2 * (255/2)^2, and the
    # rounding perturbation is < 1e-6, so s >= -0.9965 > -1.
    # Final arithmetic: the float64 evaluation differs from the exact value of the expression on its operands by < 1e-14, and
    # a value <= 1 rounds to a float <= 1.
    return float(s.mean())


def _down2(x):
    """2x box downsample with edge padding to an even size (works down to 1x1)."""
    h, w = x.shape[:2]
    ph, pw = h % 2, w % 2
    if ph or pw:
        pad = [(0, ph), (0, pw)] + [(0, 0)] * (x.ndim - 2)
        x = np.pad(x, pad, mode="edge")
    h2, w2 = x.shape[0] // 2, x.shape[1] // 2
    return x.reshape(h2, 2, w2, 2, *x.shape[2:]).mean(axis=(1, 3))


def _down2_mask(m):
    h, w = m.shape
    ph, pw = h % 2, w % 2
    if ph or pw:
        m = np.pad(m, [(0, ph), (0, pw)], mode="constant", constant_values=False)
    return m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).any(axis=(1, 3))


def _features(img):
    g = img @ np.array([0.299, 0.587, 0.114])
    lap = cv2.Laplacian(g, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    return np.concatenate([img, lap[..., None], gx[..., None], gy[..., None]], axis=2)


def lpips_lite(a, b, mask=None):
    """Feature-distance PROXY (not LPIPS): mean abs diff of colour+Laplacian+Sobel features on a
    3-level pyramid, 0 = identical, symmetric."""
    a = check_image("a", a)
    b = check_image("b", b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    m = np.ones(a.shape[:2], bool) if mask is None else check_mask("mask", mask, a.shape)
    if not m.any():
        return None
    xa, xb = a.astype(np.float64) / 255.0, b.astype(np.float64) / 255.0
    tot, n = 0.0, 0
    for _ in range(LPIPS_LEVELS):
        d = np.abs(_features(xa) - _features(xb)).mean(axis=2)
        tot += float(d[m].mean())
        n += 1
        xa, xb, m = _down2(xa), _down2(xb), _down2_mask(m)
    return tot / n


# ---- seam / flicker --------------------------------------------------------------------------------
def seam_score(out, target):
    """2D equivalent of a seam metric (#351's is depth/camera geometry and is not on main).
    P(line) = mean abs adjacent-pixel step across that column (or row) / 255.
    score = max over columns and rows of max(0, P_out - P_tgt). Lower is better; 0 for out == target."""
    o = check_image("out", out).astype(np.float64)
    t = check_image("target", target)
    if t.shape != o.shape:
        raise ValueError(f"shape mismatch {o.shape} vs {t.shape}")
    t = t.astype(np.float64)
    best = 0.0
    if o.shape[1] > 1:
        po = np.abs(np.diff(o, axis=1)).mean(axis=(0, 2)) / 255.0
        pt = np.abs(np.diff(t, axis=1)).mean(axis=(0, 2)) / 255.0
        best = max(best, float(np.max(po - pt)))
    if o.shape[0] > 1:
        po = np.abs(np.diff(o, axis=0)).mean(axis=(1, 2)) / 255.0
        pt = np.abs(np.diff(t, axis=0)).mean(axis=(1, 2)) / 255.0
        best = max(best, float(np.max(po - pt)))
    return best


def flicker(outs, tgts):
    """Consecutive-frame mean abs diff of outputs vs of targets, one clip, already ordered by t.
    Returns {"out", "target", "excess", "n"} (excess = out - target) or None with < 2 frames."""
    if len(outs) != len(tgts):
        raise ValueError(f"flicker: {len(outs)} outputs vs {len(tgts)} targets")
    if len(outs) < 2:
        return None
    do, dt = [], []
    for i in range(1, len(outs)):
        o0, o1 = check_image("out", outs[i - 1]), check_image("out", outs[i])
        t0, t1 = check_image("target", tgts[i - 1]), check_image("target", tgts[i])
        if o0.shape != o1.shape or t0.shape != t1.shape or o0.shape != t0.shape:
            raise ValueError("flicker: frame shapes differ inside a clip")
        do.append(float(np.abs(o1.astype(np.int16) - o0.astype(np.int16)).mean()))
        dt.append(float(np.abs(t1.astype(np.int16) - t0.astype(np.int16)).mean()))
    mo, mt = float(np.mean(do)), float(np.mean(dt))
    return {"out": mo, "target": mt, "excess": mo - mt, "n": len(do)}


# ---- rv_deviation (report only) ----------------------------------------------------------------------
def _lowpass_masked(x, v):
    """Gaussian sigma LOW_BAND_SIGMA low-pass of x using only valid px (masked-normalised)."""
    vf = v.astype(np.float64)
    num = cv2.GaussianBlur(x * vf[..., None], (0, 0), LOW_BAND_SIGMA, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(vf, (0, 0), LOW_BAND_SIGMA, borderType=cv2.BORDER_REFLECT)
    return num.reshape(x.shape) / np.maximum(den, 1e-12)[..., None]


def _dev_stats(d):
    return {"mean_abs_dev": float(d.mean()), "frac_over": float((d.max(axis=1) > RV_DEV_THRESH).mean())}


def rv_deviation(out, rv, valid):
    """REPORT ONLY. On valid == 1 px: total, LOW band (sigma 4) and HIGH band deviation of out from rv,
    each {mean_abs_dev, frac_over (max-channel > RV_DEV_THRESH)}. None when no valid px."""
    rv, v, _unused = check_pair(rv, valid, rv)
    o = check_image("out", out)
    if o.shape != rv.shape:
        raise ValueError(f"out: shape {o.shape} != rv {rv.shape}")
    if not v.any():
        return None
    of, rf = o.astype(np.float64), rv.astype(np.float64)
    lo, lr = _lowpass_masked(of, v), _lowpass_masked(rf, v)
    return {
        "total": _dev_stats(np.abs(of - rf)[v]),
        "low": _dev_stats(np.abs(lo - lr)[v]),
        "high": _dev_stats(np.abs((of - lo) - (rf - lr))[v]),
        "n_px": int(v.sum()),
    }


# ---- contradiction family (the FAIL gates) ------------------------------------------------------------
def _sets(v, extra):
    """The two reported pixel sets: valid and hole, each intersected with a mask."""
    return {"valid": v & extra, "hole": (~v) & extra}


def contradiction_mem(out, mem, mem_valid, valid):
    """Per set (valid / hole): {n_bad, n_px, frac} of mem_valid px with max-channel |out - mem| > MEM_DEV_THRESH; None for an empty set."""
    o = check_image("out", out)
    mem = check_image("mem", mem)
    if mem.shape != o.shape:
        raise ValueError(f"mem: shape {mem.shape} != out {o.shape}")
    mv = check_mask("mem_valid", mem_valid, o.shape)
    v = check_mask("valid", valid, o.shape)
    d = np.abs(o.astype(np.int16) - mem.astype(np.int16)).max(axis=2)
    res = {}
    for k, m in _sets(v, mv).items():
        n = int(m.sum())
        bad = int((d[m] > MEM_DEV_THRESH).sum()) if n else 0
        res[k] = {"n_bad": bad, "n_px": n, "frac": bad / n} if n else None
    return res


def contradiction_labels(out, rv, valid, labels):
    """Per set: out colour vs the per-class median colour of rv over (valid and label == c). Classes with
    fewer than LABEL_MIN_REF_PX reference px are skipped."""
    o = check_image("out", out)
    rv, v, _unused = check_pair(rv, valid, rv)
    lab = check_labels(labels, o.shape)
    if o.shape != rv.shape:
        raise ValueError(f"out: shape {o.shape} != rv {rv.shape}")
    bad = {"valid": 0, "hole": 0}
    tot = {"valid": 0, "hole": 0}
    for c in np.unique(lab[lab > 0]):
        sel = lab == c
        ref = sel & v
        if int(ref.sum()) < LABEL_MIN_REF_PX:
            continue
        med = np.median(rv[ref].astype(np.float64), axis=0)
        d = np.abs(o.astype(np.float64) - med).max(axis=2)
        for k, m in _sets(v, sel).items():
            tot[k] += int(m.sum())
            bad[k] += int((d[m] > LABEL_DEV_THRESH).sum())
    return {k: ({"n_bad": bad[k], "n_px": tot[k], "frac": bad[k] / tot[k]} if tot[k] else None) for k in ("valid", "hole")}


def _interior(m):
    """Class mask eroded by one px (4-neighbourhood plus itself); image borders count as outside."""
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def _grad_mag(img):
    g = img.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3, scale=0.125, borderType=cv2.BORDER_REFLECT)
    return np.hypot(gx, gy)


def label_consistency(out, labels, valid, ref, ref_valid=None):
    """Per set (valid / hole), per label class with >= CONS_MIN_PX interior px in the set: compare the output's
    mean colour and mean gradient energy with ref (the target, or mem with ref_valid). Entry inconsistent when
    max-channel mean-colour diff > CONS_COLOR_THRESH or E(out) - E(ref) > CONS_GRAD_THRESH.
    Returns {set: {"n_entries", "n_inconsistent", "frac", "worst": [...]}} (frac None if no entries)."""
    o = check_image("out", out)
    r = check_image("ref", ref)
    if r.shape != o.shape:
        raise ValueError(f"ref: shape {r.shape} != out {o.shape}")
    lab = check_labels(labels, o.shape)
    v = check_mask("valid", valid, o.shape)
    rvm = None if ref_valid is None else check_mask("ref_valid", ref_valid, o.shape)
    go, gr = _grad_mag(o), _grad_mag(r)
    res = {k: {"n_entries": 0, "n_inconsistent": 0, "worst": []} for k in ("valid", "hole")}
    for c in np.unique(lab[lab > 0]):
        inter = _interior(lab == c)
        if rvm is not None:
            inter = inter & rvm
        for k, m in _sets(v, inter).items():
            if int(m.sum()) < CONS_MIN_PX:
                continue
            cd = float(np.abs(o[m].astype(np.float64).mean(axis=0) - r[m].astype(np.float64).mean(axis=0)).max())
            ge = round(float(go[m].mean() - gr[m].mean()), 9)   # float noise must not decide a verdict at the limit
            res[k]["n_entries"] += 1
            if cd > CONS_COLOR_THRESH or ge > CONS_GRAD_THRESH:
                res[k]["n_inconsistent"] += 1
                res[k]["worst"].append({"class": int(c), "color_diff": cd, "grad_excess": ge})
    for k in res:
        n = res[k]["n_entries"]
        res[k]["frac"] = res[k]["n_inconsistent"] / n if n else None
    return res


# ---- per-pair + aggregate ----------------------------------------------------------------------------
def pair_metrics(rv, valid, target, out, mem=None, mem_valid=None, labels=None):
    rv, v, tgt, o = check_pair(rv, valid, target, out)
    vm, hm = region_masks(v)
    res = {}
    for nm, m in (("valid", vm), ("hole", hm)):
        res[f"psnr_{nm}"] = psnr(o, tgt, m)
        res[f"ssim_{nm}"] = ssim(o, tgt, m)
        res[f"lpips_lite_{nm}"] = lpips_lite(o, tgt, m)
    res["seam"] = seam_score(o, tgt)
    res["rv_deviation"] = rv_deviation(o, rv, v)
    have_mem = mem is not None and mem_valid is not None
    res["contradiction_mem"] = contradiction_mem(o, mem, mem_valid, v) if have_mem else None
    res["contradiction_labels"] = contradiction_labels(o, rv, v, labels) if labels is not None else None
    res["label_consistency"] = label_consistency(o, labels, v, tgt) if labels is not None else None
    return res


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def percentile(xs, q):
    xs = [float(x) for x in xs]
    return float(np.percentile(xs, q)) if xs else None


def dt_stats(dts, limit):
    a = [abs(float(d)) for d in dts if d is not None]
    if not a:
        return None
    flagged = sum(1 for d in a if d > limit)
    return {"n": len(a), "p50": percentile(a, 50), "p95": percentile(a, 95), "max": max(a), "limit_s": limit, "n_over": flagged, "frac_over": flagged / len(a)}


# ---- split manifest ----------------------------------------------------------------------------------
def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path, expected_sha):
    """Return {"val","train","holdout","tuned_on"} (sets of clip names). Refuse (ManifestError) on a missing/mismatching sha,
    val/train overlap, or a holdout clip that is also in train or val.
    Accepted JSON: {"val": [...], "train": [...], "holdout": [...] (optional), "tuned_on": [...] (optional)}, the same under
    "splits", or "val_clips"/"train_clips"."""
    if not expected_sha:
        raise ManifestError("split manifest given without an expected sha256 (--expected-split-sha)")
    p = Path(path)
    if not p.is_file():
        raise ManifestError(f"split manifest not found: {p}")
    got = sha256_file(p)
    if got.lower() != str(expected_sha).strip().lower():
        raise ManifestError(f"split manifest sha mismatch: expected {expected_sha}, file is {got}")
    d = json.loads(p.read_text())
    d = d.get("splits", d) if isinstance(d, dict) else d
    if not isinstance(d, dict):
        raise ManifestError("split manifest is not a JSON object")
    val = d.get("val", d.get("val_clips"))
    train = d.get("train", d.get("train_clips"))
    if not isinstance(val, list) or not isinstance(train, list):
        raise ManifestError("split manifest needs list keys val and train")
    hold = d.get("holdout", [])
    tuned = d.get("tuned_on", [])
    if not isinstance(hold, list) or not isinstance(tuned, list):
        raise ManifestError("split manifest keys holdout / tuned_on must be lists")
    val, train, hold, tuned = ({str(c) for c in x} for x in (val, train, hold, tuned))
    if not val:
        raise ManifestError("split manifest has no val clips")
    both = sorted(val & train)
    if both:
        raise ManifestError(f"val clips also in train (leakage): {both}")
    leak = sorted(hold & (train | val))
    if leak:
        raise ManifestError(f"holdout clips also in train/val (leakage): {leak}")
    return {"val": val, "train": train, "holdout": hold, "tuned_on": tuned}
