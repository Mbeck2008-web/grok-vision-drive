"""Valid-mask handling and the valid-pixel low-band guarantee (numpy + OpenCV only, no torch)."""
from __future__ import annotations

import cv2
import numpy as np

from . import LOWBAND_BLOCK, LOWBAND_SIGMA, MEMORY, UNKNOWN, VALID


def check_rv(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv)
    if rv.ndim != 3 or rv.shape[2] != 3 or rv.dtype != np.uint8 or rv.shape[0] < 1 or rv.shape[1] < 1:
        raise ValueError(f"rv must be HxWx3 uint8, got {rv.shape} {rv.dtype}")
    return rv


def tri_state(valid: np.ndarray, shape: tuple[int, int], binary_mask: bool = False) -> np.ndarray:
    """HxW uint8 in {UNKNOWN, MEMORY, VALID}. binary_mask: input is 0/1 with 1 = valid."""
    v = np.asarray(valid)
    if v.ndim == 3 and v.shape[2] == 1:
        v = v[..., 0]
    if v.shape != tuple(shape):
        raise ValueError(f"valid mask shape {v.shape} != rv shape {tuple(shape)}")
    if not np.issubdtype(v.dtype, np.integer) and v.dtype != np.bool_:
        raise ValueError(f"valid mask must be integer/bool, got {v.dtype}")
    v = v.astype(np.int64)
    if v.size and (v.min() < 0 or v.max() > (1 if binary_mask else 2)):
        raise ValueError("binary mask must be 0/1" if binary_mask else "tri-state mask must be 0/1/2")
    if binary_mask:
        return np.where(v == 1, VALID, UNKNOWN).astype(np.uint8)
    return v.astype(np.uint8)


def prefill(rv: np.ndarray, tri: np.ndarray, radius: int = 3) -> np.ndarray:
    """rv with UNKNOWN px filled by OpenCV TELEA inpaint (the diffusion init; MEMORY/VALID untouched)."""
    hole = (tri == UNKNOWN).astype(np.uint8)
    if not hole.any() or hole.all():
        return rv.copy()
    out = cv2.inpaint(rv, hole, radius, cv2.INPAINT_TELEA)
    out[hole == 0] = rv[hole == 0]
    return out


def _block_sums(x: np.ndarray, m: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    H, W = m.shape
    hb, wb = -(-H // block), -(-W // block)
    pad = ((0, hb * block - H), (0, wb * block - W))
    xm = np.pad(x * m[..., None], pad + ((0, 0),))
    mm = np.pad(m, pad)
    return xm.reshape(hb, block, wb, block, 3).sum((1, 3)), mm.reshape(hb, block, wb, block).sum((1, 3))


def block_deviation(out: np.ndarray, rv: np.ndarray, vm: np.ndarray, block: int = LOWBAND_BLOCK) -> float:
    """Max over blocks with >=1 valid px of |masked mean(out) - masked mean(rv)| (any channel)."""
    m = np.asarray(vm, dtype=np.float64)
    if not m.any():
        return 0.0
    so, c = _block_sums(out.astype(np.float64), m, block)
    sr, _ = _block_sums(rv.astype(np.float64), m, block)
    has = c > 0
    d = (so[has] - sr[has]) / c[has][:, None]
    return float(np.abs(d).max())


def _gblur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def gauss_deviation(out: np.ndarray, rv: np.ndarray, vm: np.ndarray, sigma: float = LOWBAND_SIGMA) -> float:
    """Max over VALID px of |masked Gaussian(out) - masked Gaussian(rv)| (normalized convolution)."""
    vm = np.asarray(vm, dtype=bool)
    m = vm.astype(np.float64)
    if not m.any():
        return 0.0
    den = _gblur(m, sigma)
    d = _gblur((out.astype(np.float64) - rv.astype(np.float64)) * m[..., None], sigma)
    ok = vm & (den > 1e-6)
    return float(np.abs(d[ok] / den[ok][:, None]).max()) if ok.any() else 0.0


def project_lowband(out: np.ndarray, rv: np.ndarray, vm: np.ndarray, *, sigma: float = LOWBAND_SIGMA,
                    block: int = LOWBAND_BLOCK, smooth_iters: int = 16, gauss_iters: int = 6,
                    exact_iters: int = 32) -> np.ndarray:
    """Return float64 out whose low band matches rv on VALID px vm; other px untouched.

    1. smooth block correction: a per-block offset field, bilinearly upsampled (no block edges),
       iterated (Richardson) so each 8x8 block's masked mean moves to rv's.
    2. masked Gaussian (sigma) correction (normalized convolution), iterated: pulls the sigma low
       band of the valid px to rv's.
    3. exact block-constant fix of the small remainder, spread over px that are not clipped at
       0/255, iterated, so the masked 8x8 block means equal rv's to float precision (rv's own mean
       is always reachable inside [0, 255]).
    Every correction is low-pass, so the model's high band (seam / hatch fixes) survives.
    """
    out = np.array(out, dtype=np.float64, copy=True)
    rvf = rv.astype(np.float64)
    vm = np.asarray(vm, dtype=bool)
    if not vm.any():
        return out
    m = vm.astype(np.float64)
    m3 = m[..., None]
    H, W = vm.shape
    hb, wb = -(-H // block), -(-W // block)
    sr, cnt = _block_sums(rvf, m, block)
    has = (cnt > 0)[..., None]
    c3 = np.maximum(cnt, 1)[..., None]

    def resid(x):
        so, _ = _block_sums(x, m, block)
        return np.where(has, (sr - so) / c3, 0.0)

    for _ in range(smooth_iters):
        r = resid(out)
        if np.abs(r).max() < 1e-2:
            break
        up = cv2.resize(r.astype(np.float32), (wb * block, hb * block), interpolation=cv2.INTER_LINEAR)
        out += m3 * up[:H, :W]
    den = np.maximum(_gblur(m.astype(np.float32), sigma), 1e-6)[..., None]
    for _ in range(gauss_iters):
        out += m3 * (_gblur(((rvf - out) * m3).astype(np.float32), sigma) / den)
    for _ in range(exact_iters):
        np.clip(out, 0.0, 255.0, out=out)
        r = resid(out)
        if np.abs(r).max() < 1e-9:
            break
        rp = np.repeat(np.repeat(r, block, 0), block, 1)[:H, :W]
        free = m3 * (((rp > 0) & (out < 255.0)) | ((rp < 0) & (out > 0.0)))
        fs = np.stack([_block_sums(np.repeat(free[..., c:c + 1], 3, 2), np.ones((H, W)), block)[0][..., 0]
                       for c in range(3)], -1)
        scale = np.where(fs > 0, c3 / np.maximum(fs, 1), 0.0)
        out += free * np.repeat(np.repeat(r * scale, block, 0), block, 1)[:H, :W]
    np.clip(out, 0.0, 255.0, out=out)
    return out


def hard_blend(out: np.ndarray, rv: np.ndarray, tri: np.ndarray, feather_px: int = 0) -> np.ndarray:
    """strict mode: VALID px = rv exactly; with feather_px > 0, MEMORY px within that distance of a
    VALID px fade from rv to the model (UNKNOWN px are never blended toward rv: rv there is junk)."""
    out = np.array(out, dtype=np.float64, copy=True)
    vm = tri == VALID
    if feather_px > 0 and vm.any() and not vm.all():
        dist = cv2.distanceTransform((~vm).astype(np.uint8), cv2.DIST_L2, 3)
        w = np.clip(1.0 - dist / float(feather_px + 1), 0.0, 1.0)
        w[tri != MEMORY] = 0.0
        w = w[..., None]
        out = w * rv.astype(np.float64) + (1.0 - w) * out
    out[vm] = rv[vm]
    return out


def keep_non_holes(out: np.ndarray, rv: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """strict default (CHANGE 7:52): every px that is not a true hole (VALID, MEMORY, and sky = MEMORY) = rv
    bit-exact; only UNKNOWN px keep the model output. MEMORY counts as evidence (world memory), so it is
    never repainted."""
    out = np.array(out, dtype=np.float64, copy=True)
    keep = np.asarray(tri) != UNKNOWN
    out[keep] = rv[keep]
    return out


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
