"""Fine-tune data for the RV smoother (numpy + OpenCV only, no torch).

* NPZ pair shards (shared contract): keys rv (HxWx3 uint8), valid (HxW uint8, 0/1/2), target (HxWx3
  uint8, the real camera view at the same capture time) and meta (JSON str with clip, t, cam).
  Optional keys kept when present: layer (HxW uint8, RV layer codes 0 unfilled 1 observed 2 hole
  3 memory 4 sky 5 shadow) and mem_valid. Tracer's builder writes valid as binary 0/1 (= drawn:
  observed|hole|memory|sky) plus layer, so the smoother's tri-state mask comes from layer when it is
  present: VALID = observed, MEMORY = memory, UNKNOWN = everything else (see tri_from_pair).
* 3D conditioning keys (optional, CHANGE 7:52): depth (HxW float32, planar camera z in metres from the fused render; <= 0 or
  non-finite = no point) and bev (HxWx4 float32, BEV height + RGB resampled to the render grid; NaN height =
  unknown), see gvd.rv_diffuse.geometry. Tracer's pairs (split v1/v2) do NOT carry them: the fused-render depth
  and the BEV map are not saved by the pair builder yet, so real pairs train with zero 3D planes until the 3D
  side (gvd/rv-3d-densify) writes them. Synthetic pairs carry both.
* Split manifest: real pairs are used ONLY through a frozen, sha256-pinned manifest. Accepted forms:
  {"train": [...], "val": [...]} (Tracer's data/rv_diffuse_split.json), {"splits": {"train", "val"}},
  or {"val_clips": [...]} (train = every other clip). Pairs come only from train / val. The manifest's
  holdout list, if any, is read as clip IDS only (never any holdout content) so an id that is also in
  train/val is refused; with no train list (val_clips form) train = every clip not in val, so any
  non-empty holdout list is refused there. This is an id check, not a proof of isolation (the same
  recording under another id is not detectable). A pair whose clip is in neither split is skipped.
  Training reads train only; val is for indicative numbers.
* Synthetic pairs: procedural road scenes + simulated RV damage, so the fine-tune runs before real
  pairs exist. Damage: holes (UNKNOWN), stale memory patches (MEMORY), and INSIDE VALID px: seam lines,
  hatch noise, regional flicker gain, sensor noise. 'band' marks the seam/hatch px (all VALID).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import MEMORY, UNKNOWN, VALID
from .geometry import check_bev, check_depth

PAIR_KEYS = ("rv", "valid", "target", "meta")
OPTIONAL_KEYS = ("layer", "mem_valid")
GEO_KEYS = ("depth", "bev")
LAYER_OBSERVED, LAYER_MEMORY, LAYER_SKY = 1, 3, 4
LOCKED_LAYERS = (LAYER_OBSERVED, LAYER_MEMORY, LAYER_SKY)   # bit-exact under the strict default (GVD 9:24 AM CT)
HOLE_LAYERS = (0, 2)                                        # true holes; hole-region ACs are measured here


def tri_from_pair(d: dict) -> np.ndarray:
    """Tri-state mask (0 UNKNOWN / 1 MEMORY / 2 VALID) for a pair: from layer if present, else valid.

    Sky (layer 4) is MEMORY: the renderer drew it, so it is not a true hole and the strict default keeps it
    bit-exact (GVD 2026-12-15: diffusion only touches true holes). Locked: layers 1, 3, 4. Holes: layers 0
    (unfilled) and 2 (renderer hole fill, invented by classic inpaint; GVD ruling 9:24 AM CT), plus 5 (shadow).
    Hole-region ACs are measured on layers 0+2."""
    layer = d.get("layer")
    if layer is not None:
        tri = np.full(layer.shape, UNKNOWN, np.uint8)
        tri[(layer == LAYER_MEMORY) | (layer == LAYER_SKY)] = MEMORY
        tri[layer == LAYER_OBSERVED] = VALID
        return tri
    return np.asarray(d["valid"], np.uint8)


LOSS_LAYERS = (0, 2, 5)          # GVD ruling 11:15/11:17: changeable layers that get loss (locked 1/3/4 get none)
GATE_LAYERS = (0, 2)             # val gate: real layers {0,2} only (layer 5 report-only)
LOW_COVERAGE_FRAC = 0.005        # {0,2} px under 0.5 % of a batch: log it, never skip silently


def target_defined(target: np.ndarray) -> np.ndarray:
    """Held-out GT defined: any channel > 0."""
    return (np.asarray(target) > 0).any(-1)


def loss_mask_from_pair(d: dict) -> np.ndarray:
    """Pixels the fine-tune loss counts (HxW uint8 0/1).

    GVD ruling 11:15 + 11:17 AM CT (replaces "masked to valid px"): real pairs (layer key present) count layers
    {0, 2, 5} where the held-out target is defined (GT > 0). Locked layers {1, 3, 4} get no loss: smooth() copies
    them from rv bit-exact. Pairs without layer (synthetic, fixtures): the target is fully defined and their
    UNKNOWN holes are the cases to learn, so every pixel counts.
    """
    if d.get("layer") is not None:
        layer = np.asarray(d["layer"])
        return (np.isin(layer, LOSS_LAYERS) & target_defined(d["target"])).astype(np.uint8)
    return np.ones(np.asarray(d["valid"]).shape, np.uint8)


def punch_synthetic_holes(rng: np.random.Generator, pair: dict, bank: list[np.ndarray] | None = None) -> dict:
    """Addendum 11:17: punch seeded synthetic holes inside layer-1 (observed) regions and put loss on them.

    The hole shape is sampled from bank (real layer-0/2 hole masks) when given, else from the pair's own layer-0/2
    mask; placed at a random offset so it overlaps layer 1. Returns a copy with rv blacked in the synthetic hole,
    tri UNKNOWN there, loss_mask 1 there, and synth_hole (HxW uint8). Pairs without layer are returned unchanged.
    """
    if pair.get("layer") is None:
        return pair
    layer = np.asarray(pair["layer"])
    obs = layer == LAYER_OBSERVED
    if not obs.any():
        return pair
    shapes = [b for b in (bank or []) if b.any()]
    if not shapes:
        own = np.isin(layer, (0, 2))
        shapes = [own] if own.any() else [None]
    shp = shapes[int(rng.integers(0, len(shapes)))]
    h, w = layer.shape
    if shp is None:
        hole = np.zeros((h, w), bool)
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        hole[max(0, y - 4):y + 4, max(0, x - 4):x + 4] = True
    else:
        ys, xs = np.nonzero(shp)
        oy, ox = int(rng.integers(-ys.min(), h - ys.max())), int(rng.integers(-xs.min(), w - xs.max()))
        hole = np.zeros((h, w), bool)
        hole[ys + oy, xs + ox] = True
    hole &= obs
    if not hole.any():                                   # no overlap: centre the shape on a random observed px
        ys, xs = np.nonzero(obs)
        k = int(rng.integers(0, len(ys)))
        hole = np.zeros((h, w), bool)
        hole[max(0, ys[k] - 3):ys[k] + 3, max(0, xs[k] - 3):xs[k] + 3] = True
        hole &= obs
    out = dict(pair)
    rv = np.array(pair["rv"], copy=True)
    rv[hole] = 0
    out["rv"] = rv
    tri = np.array(pair.get("tri", tri_from_pair(pair)), copy=True)
    tri[hole] = UNKNOWN
    out["tri"] = tri
    lm = np.array(pair["loss_mask"], copy=True)
    lm[hole] = 1
    out["loss_mask"] = lm
    out["synth_hole"] = hole.astype(np.uint8)
    return out


def tri_from_masks(observed: np.ndarray, memory: np.ndarray | None = None, sky: np.ndarray | None = None) -> np.ndarray:
    """Tri-state mask from boolean layer masks (the hook path, cf. hook.tri_from_masks on gvd/rv-diff-hook):
    observed -> VALID, memory and sky -> MEMORY (both locked by the strict default), everything else UNKNOWN.
    Pass sky: without it sky stays UNKNOWN and the model may repaint it. Same result as tri_from_pair on layer codes."""
    observed = np.asarray(observed, bool)
    tri = np.full(observed.shape, UNKNOWN, np.uint8)
    for m in (memory, sky):
        if m is not None:
            m = np.asarray(m, bool)
            if m.shape != observed.shape:
                raise ValueError(f"mask shape {m.shape} != observed shape {observed.shape}")
            tri[m] = MEMORY
    tri[observed] = VALID
    return tri


def validate_pair(d: dict) -> dict:
    rv, valid, target = np.asarray(d["rv"]), np.asarray(d["valid"]), np.asarray(d["target"])
    if rv.ndim != 3 or rv.shape[2] != 3 or rv.dtype != np.uint8:
        raise ValueError(f"rv must be HxWx3 uint8, got {rv.shape} {rv.dtype}")
    if target.shape != rv.shape or target.dtype != np.uint8:
        raise ValueError(f"target must match rv {rv.shape} uint8, got {target.shape} {target.dtype}")
    if valid.shape != rv.shape[:2] or valid.dtype != np.uint8:
        raise ValueError(f"valid must be HxW uint8, got {valid.shape} {valid.dtype}")
    if valid.size and valid.max() > VALID:
        raise ValueError("valid must be 0/1/2")
    meta = d["meta"]
    if isinstance(meta, np.ndarray):
        meta = meta.item()
    if isinstance(meta, bytes):
        meta = meta.decode("utf-8")
    meta = json.loads(meta) if isinstance(meta, str) else dict(meta)
    for k in ("clip", "t", "cam"):
        if k not in meta:
            raise ValueError(f"meta missing {k}")
    out = {"rv": rv, "valid": valid, "target": target, "meta": meta}
    for k in OPTIONAL_KEYS:
        if d.get(k) is not None:
            a = np.asarray(d[k])
            if a.shape != rv.shape[:2] or a.dtype != np.uint8:
                raise ValueError(f"{k} must be HxW uint8, got {a.shape} {a.dtype}")
            out[k] = a
    if d.get("depth") is not None:
        out["depth"] = check_depth(d["depth"], rv.shape[:2])
    if d.get("bev") is not None:
        out["bev"] = check_bev(d["bev"], rv.shape[:2])
    out["tri"] = tri_from_pair(out)
    out["loss_mask"] = loss_mask_from_pair(out)
    return out


def load_pair(path: str | Path) -> dict:
    """One NPZ file with a single pair (rv HxWx3) or a shard (rv NxHxWx3, meta N JSON strs) -> list."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in PAIR_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        d = {k: z[k] for k in PAIR_KEYS + OPTIONAL_KEYS + GEO_KEYS if k in z.files}
    return d


def iter_pairs(path: str | Path) -> Iterator[dict]:
    d = load_pair(path)
    if np.asarray(d["rv"]).ndim == 4:
        metas = np.asarray(d["meta"]).reshape(-1)
        for i in range(d["rv"].shape[0]):
            item = {k: d[k][i] for k in ("rv", "valid", "target") + OPTIONAL_KEYS + GEO_KEYS if k in d}
            yield validate_pair({**item, "meta": metas[i]})
    else:
        yield validate_pair(d)


def attach_cond(pair: dict, pair_path: str | Path, pair_root: str | Path, cond_dir: str | Path) -> dict:
    """Join Tracer's #370 conditioning export (depth + bev, fp16) onto a pair by file name.

    Looked up as <cond_dir>/<pair path relative to pair_root> (keeps the train/ or val/ subdir), else
    <cond_dir>/<name>. A missing file or a multi-pair shard raises (never silently zero planes).
    """
    pair_path, pair_root, cond_dir = Path(pair_path), Path(pair_root), Path(cond_dir)
    if np.asarray(pair["rv"]).ndim != 3:
        raise ValueError("cond cache join needs one pair per NPZ file")
    try:
        rel = pair_path.resolve().relative_to(pair_root.resolve())
    except ValueError:
        rel = Path(pair_path.name)
    cands = [cond_dir / rel, cond_dir / pair_path.name]
    src = next((c for c in cands if c.is_file()), None)
    if src is None:
        raise FileNotFoundError(f"no conditioning NPZ for {pair_path.name} under {cond_dir}")
    with np.load(src, allow_pickle=False) as z:
        missing = [k for k in GEO_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{src}: missing keys {missing}")
        depth, bev = z["depth"].astype(np.float32), z["bev"].astype(np.float32)
    hw = np.asarray(pair["rv"]).shape[:2]
    out = dict(pair)
    out["depth"], out["bev"] = check_depth(depth, hw), check_bev(bev, hw)
    return out


def save_pair(path: str | Path, rv, valid, target, meta: dict, *, depth=None, bev=None) -> None:
    geo = {k: np.asarray(v, np.float32) for k, v in (("depth", depth), ("bev", bev)) if v is not None}
    validate_pair({"rv": rv, "valid": valid, "target": target, "meta": json.dumps(meta), **geo})
    np.savez_compressed(path, rv=rv, valid=valid, target=target, meta=np.array(json.dumps(meta)), **geo)


HOLDOUT_KEYS = ("holdout", "holdout_clips")


def _norm_clip_id(c) -> str:
    """Clip id for the holdout overlap check: strip, drop any dir prefix and a trailing .npz, lowercase.
    Id check only: the same recording under a different name is not detectable."""
    s = str(c).strip().replace("\\", "/")
    s = s.rsplit("/", 1)[-1]
    if s.lower().endswith(".npz"):
        s = s[:-4]
    return s.lower()


def _holdout_ids(src: dict, data: dict) -> set[str]:
    """Normalised holdout ids from every present holdout / holdout_clips list (top level and under "splits").
    An empty list never hides a non-empty one. Only a list / tuple of str is accepted."""
    ids: set[str] = set()
    seen = []
    for d in (src, data):
        for k in HOLDOUT_KEYS:
            if k in d and not any(d is sd and k == sk for sd, sk in seen):
                seen.append((d, k))
                v = d[k]
                if not isinstance(v, (list, tuple)) or not all(isinstance(c, str) for c in v):
                    raise ValueError(f"holdout list {k!r} must be a list of clip id strings, got {type(v).__name__}")
                ids |= {_norm_clip_id(c) for c in v}
    return ids


def load_split_manifest(path: str | Path, sha256: str) -> dict[str, set[str] | None]:
    """{"train": clips or None (= every non-val clip), "val": clips} from a frozen, pinned manifest.

    Refuses a manifest whose sha256 is not the pinned one. Reads the train / val lists, plus the holdout list as
    clip ids only, to refuse holdout ids that overlap train/val (or any holdout id when there is no train list).
    """
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise ValueError(f"split manifest sha256 {got} != pinned {sha256}")
    data = json.loads(raw)
    src = data["splits"] if isinstance(data.get("splits"), dict) else data
    val = src.get("val", data.get("val_clips"))
    train = src.get("train")
    if not val:
        raise ValueError("split manifest has no val clips")
    val = {str(c) for c in val}
    train = None if train is None else {str(c) for c in train}
    if train is not None and train & val:
        raise ValueError(f"clips in both train and val: {sorted(train & val)}")
    # holdout overlap guard (ported from #362 d80568f, moved to #361 by GVD ownership ruling): compares clip ids only.
    # No holdout pair, frame or label content is ever opened; an empty or absent holdout list passes.
    hold = _holdout_ids(src, data)
    if hold:
        if train is not None:                      # compare normalised ids (case, dir prefix, .npz)
            val, train = {_norm_clip_id(c) for c in val}, {_norm_clip_id(c) for c in train}
        else:
            val = {_norm_clip_id(c) for c in val}
        if train is None:
            # val_clips form: train = every clip not in val, so a holdout id outside val would be read as train.
            bad = sorted(hold & val)
            raise ValueError(f"manifest has no train list (train = every clip not in val), so holdout clip ids "
                             f"cannot be kept out of train: {sorted(hold)}"
                             + (f" (also in val: {bad})" if bad else ""))
        bad = sorted(hold & (val | train))
        if bad:
            raise ValueError(f"clip ids in the holdout list are also in train/val: {bad}")
    return {"train": train, "val": val}


class HoldoutAccessError(ValueError):
    """Raised on any attempt to read the holdout split (final AC judging only, never training / tuning)."""


def _check_split(split: str) -> None:
    if split == "holdout":
        raise HoldoutAccessError("the holdout split is never read by training or tuning code")
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")


def iter_split(pair_dir: str | Path, split_sets: dict, split: str) -> Iterator[dict]:
    """Pairs (any *.npz under pair_dir, recursively) whose clip is in the requested split."""
    _check_split(split)
    val, train = split_sets["val"], split_sets["train"]
    for p in sorted(Path(pair_dir).rglob("*.npz")):
        for pair in iter_pairs(p):
            clip = str(pair["meta"]["clip"])
            in_val = clip in val
            in_train = (clip in train) if train is not None else not in_val
            if (split == "val" and in_val) or (split == "train" and in_train):
                yield pair


def crop_pair(rng: np.random.Generator, pair: dict, size: int, min_valid: float = 0.05, tries: int = 8) -> dict:
    """Random size x size crop of a pair; of up to tries draws keep the first whose loss mask covers
    >= min_valid of the crop (else the draw with the most), so real pairs with big unseen areas still teach."""
    h, w = pair["rv"].shape[:2]
    if h < size or w < size:
        raise ValueError(f"pair {h}x{w} smaller than crop {size}")
    mask = pair.get("loss_mask")
    best, best_frac = None, -1.0
    for _ in range(max(1, tries)):
        y, x = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
        frac = 1.0 if mask is None else float(mask[y:y + size, x:x + size].mean())
        if frac > best_frac:
            best, best_frac = (y, x), frac
        if frac >= min_valid:
            break
    y, x = best
    keys = [k for k in ("rv", "valid", "tri", "target", "loss_mask", "layer", "synth_hole") + GEO_KEYS if k in pair]
    out = {k: pair[k][y:y + size, x:x + size] for k in keys}
    out["meta"] = pair.get("meta", {})
    return out


class PairStream:
    """Streams training crops from NPZ shards one file at a time (no pair arrays are held in memory).

    Indexing opens each shard and reads its tiny meta member only (clip name); pixel arrays are loaded per
    sample() and dropped. Only the requested split is indexed; 'holdout' raises HoldoutAccessError, shards
    under a directory named holdout are never opened, and a pair whose clip is not in the split's explicit
    clip list is never returned. Training needs an explicit train list (a manifest with train = null would
    mean 'every non-val clip', which could include a holdout clip).
    """

    def __init__(self, pair_dir: str | Path, split_sets: dict, split: str = "train", cond_dir: str | Path | None = None):
        _check_split(split)
        clips = split_sets[split]
        if clips is None:
            raise ValueError(f"manifest has no explicit {split} clip list; refusing to stream 'everything else'")
        self.split, self.clips = split, set(clips)
        self.cond_dir = None if cond_dir is None else Path(cond_dir)
        root = Path(pair_dir)
        self.root = root
        self.paths: list[Path] = []
        for p in sorted(root.rglob("*.npz")):
            if "holdout" in p.relative_to(root).parts[:-1]:
                continue
            with np.load(p, allow_pickle=False) as z:
                metas = np.asarray(z["meta"]).reshape(-1) if "meta" in z.files else []
            if any(self._clip_of(m) in self.clips for m in metas):
                self.paths.append(p)

    @staticmethod
    def _clip_of(meta) -> str:
        if isinstance(meta, np.ndarray):
            meta = meta.item()
        return str(json.loads(meta)["clip"] if isinstance(meta, (str, bytes)) else meta["clip"])

    def __len__(self) -> int:
        return len(self.paths)

    def sample(self, rng: np.random.Generator, crop: int, **kw) -> dict:
        if not self.paths:
            raise ValueError(f"no {self.split}-split pairs")
        p = self.paths[int(rng.integers(0, len(self.paths)))]
        if self.cond_dir is not None:  # the cond cache is keyed by file name: one pair per NPZ (checked on the raw shard)
            with np.load(p, allow_pickle=False) as z:
                if np.asarray(z["rv"]).ndim != 3:
                    raise ValueError(f"{p}: cond cache join needs one pair per NPZ file (got a multi-pair shard)")
        pairs = [q for q in iter_pairs(p) if str(q["meta"]["clip"]) in self.clips]
        if not pairs:
            raise ValueError(f"{p}: no pair of the {self.split} split")
        if self.cond_dir is not None and len(pairs) != 1:
            raise ValueError(f"{p}: cond cache join needs exactly one {self.split} pair per NPZ file, got {len(pairs)}")
        q = pairs[int(rng.integers(0, len(pairs)))]
        if self.cond_dir is not None:
            q = attach_cond(q, p, self.root, self.cond_dir)
        return crop_pair(rng, q, crop, **kw)


# ---------------------------------------------------------------- synthetic
def synth_scene(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Smooth procedural road scene (sky, ground, road, lane dashes, blocks), HxWx3 uint8."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    horizon = rng.uniform(0.3, 0.55)
    sky_top, sky_bot = rng.uniform(120, 230, 3), rng.uniform(170, 250, 3)
    g_top, g_bot = rng.uniform(60, 140, 3), rng.uniform(40, 110, 3)
    sky = sky_top + (sky_bot - sky_top) * (yy / horizon)
    gr = g_top + (g_bot - g_top) * ((yy - horizon) / max(1e-3, 1 - horizon))
    img = np.where(yy < horizon, sky, gr) * np.ones((1, w, 1), np.float32)
    hy = int(horizon * h)
    vx = rng.uniform(0.3, 0.7) * w
    road = np.array([[vx - 2, hy], [vx + 2, hy], [w * rng.uniform(1.0, 1.4), h], [w * rng.uniform(-0.4, 0.0), h]], np.int32)
    cv2.fillPoly(img, [road], tuple(float(c) for c in rng.uniform(50, 90, 3)))
    for k in range(int(rng.integers(3, 8))):
        f0, f1 = k / 8.0, k / 8.0 + 0.06
        y0, y1 = int(hy + (h - hy) * f0 ** 1.5), int(hy + (h - hy) * f1 ** 1.5)
        x0, x1 = int(vx + (w * 0.5 - vx) * f0 ** 1.5), int(vx + (w * 0.5 - vx) * f1 ** 1.5)
        cv2.line(img, (x0, y0), (x1, y1), (230.0, 230.0, 220.0), max(1, int(1 + 3 * f1)))
    for _ in range(int(rng.integers(2, 6))):
        bw, bh = int(rng.uniform(0.05, 0.25) * w), int(rng.uniform(0.05, 0.3) * h)
        x0 = int(rng.uniform(0, w - 1))
        y1 = int(hy + rng.uniform(-0.02, 0.15) * h)
        col = rng.uniform(30, 220, 3)
        cv2.rectangle(img, (x0, max(0, y1 - bh)), (x0 + bw, y1), tuple(float(c) for c in col), -1)
    tex = cv2.GaussianBlur(rng.normal(0, 6, (h, w, 1)).astype(np.float32), (0, 0), 1.2)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + (tex if tex.ndim == 3 else tex[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def _blob_mask(rng, h, w, n, rmin, rmax) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for _ in range(n):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        ax = (max(1, int(rng.uniform(rmin, rmax) * w)), max(1, int(rng.uniform(rmin, rmax) * h)))
        cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    return m.astype(bool)


def synth_damage(rng: np.random.Generator, target: np.ndarray, *, phase: float | None = None,
                 holes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rv, valid, band) from a clean target. band = VALID px carrying seam/hatch damage."""
    h, w = target.shape[:2]
    rv = target.astype(np.float32).copy()
    valid = np.full((h, w), VALID, np.uint8)
    band = np.zeros((h, w), bool)
    # seams inside VALID: thin lines with a brightness jump (splat / camera-boundary seams)
    for _ in range(int(rng.integers(1, 4))):
        line = np.zeros((h, w), np.uint8)
        p0 = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        p1 = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        cv2.line(line, p0, p1, 1, int(rng.integers(1, 3)))
        rv[line > 0] += float(rng.choice([-1, 1]) * rng.uniform(25, 60))
        band |= cv2.dilate(line, np.ones((3, 3), np.uint8)) > 0
    # hatch noise inside VALID: diagonal stripes in a patch
    hm = _blob_mask(rng, h, w, int(rng.integers(1, 3)), 0.08, 0.25)
    period = float(rng.uniform(2.0, 4.0))
    ph = rng.uniform(0, 2 * np.pi) if phase is None else phase
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripes = np.sign(np.sin(2 * np.pi * (xx + yy) / period + ph)).astype(np.float32)
    rv[hm] += (rng.uniform(8, 20) * stripes[hm])[:, None]
    band |= hm
    # flicker: low-frequency regional gain (VALID; low band is locked to rv, so this stays)
    rv *= cv2.resize(rng.uniform(0.97, 1.03, (2, 2)).astype(np.float32), (w, h))[..., None]
    rv += rng.normal(0, 1.5, rv.shape).astype(np.float32)
    # stale memory patches (MEMORY): shifted, tinted copy of the target
    mem = _blob_mask(rng, h, w, int(rng.integers(0, 3)), 0.06, 0.2)
    if mem.any():
        dx, dy = (int(v) for v in rng.integers(-4, 5, 2))
        shifted = np.roll(target.astype(np.float32), (dy, dx), (0, 1)) + rng.uniform(-10, 10, 3)
        rv[mem] = shifted[mem]
        valid[mem] = MEMORY
    # holes (UNKNOWN): blobs + thin splat-gap streaks; rv there is black (never drawn)
    if holes is None:
        holes = _blob_mask(rng, h, w, int(rng.integers(1, 4)), 0.04, 0.15)
        for _ in range(int(rng.integers(0, 4))):
            y = int(rng.uniform(0, h))
            holes[y:y + int(rng.integers(1, 3)), int(rng.uniform(0, w / 2)):int(rng.uniform(w / 2, w))] = True
    rv[holes] = 0.0
    valid[holes] = UNKNOWN
    band &= valid == VALID
    return np.clip(np.rint(rv), 0, 255).astype(np.uint8), valid, band


def synth_pair(seed: int, h: int = 128, w: int = 128) -> dict:
    rng = np.random.default_rng(seed)
    target = synth_scene(rng, h, w)
    rv, valid, band = synth_damage(rng, target)
    depth, bev = synth_geo(np.random.default_rng([seed, 7]), rv, valid)
    return {"rv": rv, "valid": valid, "tri": valid, "target": target, "band": band, "depth": depth, "bev": bev,
            "meta": {"clip": f"synthetic-{seed}", "t": 0, "cam": "synthetic"}}


def synth_geo(rng: np.random.Generator, rv: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 3D planes for a synthetic pair (own rng: rv / valid / target are unchanged by this).
    depth: flat ground below a horizon row (pinhole: d ~ 1/(row - horizon)), no fused point in sky or in
    UNKNOWN holes. bev: height 0 on the ground, colour = rv (the render, i.e. what the source cameras saw)
    slightly blurred + noise, ~10 % of cells unknown, none above the horizon. Never the target: the target is the
    held-out camera view, so a target-derived BEV would leak the answer (Skeptic 3f972ba minor)."""
    h, w = valid.shape
    hz = 0.4 * h
    rows = np.arange(h, dtype=np.float32)[:, None] - hz
    depth = np.where(rows > 0, 1.6 * max(h, 1) / np.maximum(rows, 1e-3), 0.0).astype(np.float32)
    depth = np.broadcast_to(depth, (h, w)).copy()
    depth[valid == UNKNOWN] = 0.0
    bev = np.zeros((h, w, 4), np.float32)
    bev[..., 1:] = np.clip(cv2.GaussianBlur(rv, (0, 0), 1.5).astype(np.float32)
                          + rng.normal(0, 4, rv.shape), 0, 255)
    unknown = (rng.random((h, w)) < 0.1) | np.broadcast_to(rows <= 0, (h, w))
    bev[..., 0] = np.where(unknown, np.nan, 0.0)
    bev[unknown, 1:] = 0.0
    return depth, bev


def synth_sequence(seed: int, frames: int = 8, h: int = 128, w: int = 128) -> list[dict]:
    """Static scene, per-frame damage (hatch phase, seams, gain, noise); holes fixed. Flicker probe."""
    rng = np.random.default_rng(seed)
    target = synth_scene(rng, h, w)
    holes = _blob_mask(rng, h, w, 2, 0.05, 0.12)
    out = []
    for f in range(frames):
        frng = np.random.default_rng(seed * 1000 + f + 1)
        rv, valid, band = synth_damage(frng, target, phase=float(f), holes=holes)
        out.append({"rv": rv, "valid": valid, "tri": valid, "target": target, "band": band,
                    "meta": {"clip": f"synthetic-seq-{seed}", "t": f, "cam": "synthetic"}})
    return out
