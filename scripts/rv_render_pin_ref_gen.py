#!/usr/bin/env python3
"""Regenerate scripts/rv_render_pin_ref.npz, the reference of the O9 / O13 render pin (rv-bev-objmem, prereg addenda 3, 3b, 4).

  python scripts/rv_render_pin_ref_gen.py --base-root BASE_CHECKOUT [--head-root HEAD_CHECKOUT] [--out PATH] [--check]

BASE_CHECKOUT is a checkout of base 938903c (e.g. `git worktree add --detach DIR 938903c`); HEAD_CHECKOUT defaults to this repo and supplies
the O13 15 s side (a golden of the new 15 s behaviour). Deterministic: the synthetic preview clip is built by test_rv_far_preview.build_clip
(fixed seed), rendering is deterministic on one host. Run it on the box (numpy 2.5.4 / cv2 5.0.0): the reference frames are box renders, the
tolerances absorb the host spread. --check compares a fresh generation with the committed file (arrays equal) and exits 1 on a difference.

Contents: o9_* (5.5 s clip, 10 frames: 9 with memory + tick 4 without), o13_*_base10 (x3 clock, base default = 10 s), o13_*_15 (x3 clock, head
default = 15 s): layer-mask sha256, 6 x 8 block means (uint8), per-layer mean colour (float32), and the reference frames themselves
(LZMA-compressed uint8 RGB, addendum 4).
"""
from __future__ import annotations

import argparse
import hashlib
import lzma
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def render(root: Path, scale: float, extra_nomem: bool):
    for m in [k for k in list(sys.modules) if k.split(".")[0] in ("rv_far_preview", "test_rv_far_preview", "python")]:
        del sys.modules[m]  # the base and head checkouts share module names: drop every cached module before switching root
    sys.path[:] = [q for q in sys.path if q not in (str(root), str(root / "scripts"))]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "scripts"))
    import rv_far_preview as P  # noqa: PLC0415
    import test_rv_far_preview as TFP  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp(prefix="rv_pin_gen_"))
    clip = P.Clip(TFP.build_clip(tmp / "c"))
    clip.t = clip.t * scale
    road = P.road_classes(clip.sem)
    chase = P.make_chase(320, 180)
    enh = P.make_enhance(clip)
    P.warm_memory(clip, enh, 0, 3, "all", road)
    frames, masks = [], []
    for k in range(3, len(clip.t)):
        img, _ = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh)
        frames.append(img.copy())
        last = enh.last
        masks.append(np.stack([last["observed"], last["hole"], last["memory"], last["sky"], last["shadow"]]))
    if extra_nomem:
        img, _ = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0)
        frames.append(img.copy())
    return np.stack(frames), np.stack(masks)


def tiles(frames):
    n, h, w, c = frames.shape
    return np.rint(frames.astype(np.float64).reshape(n, 6, h // 6, 8, w // 8, c).mean(axis=(2, 4))).astype(np.uint8)


def layer_means(frames, masks):
    out = np.full((masks.shape[0], 5, 3), np.nan, np.float32)
    for i in range(masks.shape[0]):
        for j in range(5):
            m = masks[i, j]
            if m.any():
                out[i, j] = frames[i][m].astype(np.float64).mean(axis=0)
    return out


def mask_sha(masks) -> str:
    return hashlib.sha256(np.packbits(masks.astype(bool)).tobytes()).hexdigest()


def pack_frames(frames) -> np.ndarray:
    return np.frombuffer(lzma.compress(np.ascontiguousarray(frames, np.uint8).tobytes(), preset=9), np.uint8)


KEYS = {"o9": ("o9_tiles", "o9_mask_sha", "o9_layer_means", "o9_frames_shape"),
        "o13_base10": ("o13_tiles_base10", "o13_mask_sha_base10", "o13_layer_means_base10", "o13_base10_frames_shape"),
        "o13_15": ("o13_tiles_15", "o13_mask_sha_15", "o13_layer_means_15", "o13_15_frames_shape")}


def build(base_root: Path, head_root: Path) -> dict:
    """The three frame sets are concatenated and LZMA-compressed together (they share most of their content: ~110 KB instead of ~300 KB)."""
    out = {}
    parts = []
    for prefix, root, scale, extra in (("o9", base_root, 1.0, True), ("o13_base10", base_root, 3.0, False), ("o13_15", head_root, 3.0, False)):
        f, m = render(root, scale, extra)
        kt, km, kl, ks = KEYS[prefix]
        out[kt], out[km], out[kl] = tiles(f), np.array(mask_sha(m)), layer_means(f, m)
        out[ks] = np.array(f.shape, np.int64)
        parts.append(np.ascontiguousarray(f, np.uint8))
    out["frames_lzma"] = np.frombuffer(lzma.compress(np.concatenate(parts).tobytes(), preset=9), np.uint8)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-root", required=True)
    ap.add_argument("--head-root", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "scripts" / "rv_render_pin_ref.npz"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = build(Path(a.base_root).resolve(), Path(a.head_root).resolve())
    if a.check:
        old = dict(np.load(a.out, allow_pickle=False))
        def eq(x, y):
            return x.shape == y.shape and x.dtype == y.dtype and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y))
        bad = [k for k in new if k not in old or not eq(new[k], old[k])]
        extra = [k for k in old if k not in new]
        print(f"check {a.out}: {'OK identical' if not bad and not extra else 'DIFFERENT'} bad={bad} extra={extra}")
        return 1 if bad or extra else 0
    np.savez_compressed(a.out, **new)
    print(f"wrote {a.out} ({Path(a.out).stat().st_size} bytes): " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in new.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
