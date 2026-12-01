"""Trainer 2.0 PR 8: big-teacher → live-student knowledge distillation.

Training-only. The teacher is frozen and never exported; the live path must
not import this module. Every VRAM figure returned here is an *estimate*
(``kind="estimate"``), not an IQU45 measurement.

Teacher train-VRAM cap (GVD 2026-12-01): 9.5 GB **estimate** with margin.
Sizing levers: ``--grad-ckpt``, AMP/fp16 as a memory option only (Pascal
fp16 is not a speed win), or a smaller ``large`` teacher. The live student
stays FP32 and must fit the existing 4 GB inference estimator at ~640 px.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from python.train.exp_distill import (
    DistillError,
    FeatCache,
    build_feat_cache,
    load_feat_cache,
    require_row_kind,
)


class TeacherBudgetError(DistillError):
    """Teacher config's *estimated* train VRAM exceeds the 9.5 GB cap."""


class KdAbMismatch(DistillError):
    """KD and no-KD arms do not share holdout frames, seed, epochs, cache, or n."""


TEACHER_TRAIN_VRAM_CAP_GB = 9.5
KIND_ESTIMATE = "estimate"
DEFAULT_WINDOW_T = 16
# trainer_2.md: xl, T=16, no ckpt, batch 3 ≈ 9.8 GB (estimate) — over the cap.
DEFAULT_TEACHER_BATCH = 3
ACTIVATION_COPIES = 3
ADAMW_BYTES_PER_PARAM = 16
# Decimal GB, same units as trainer_2.md (204 MB/frame, 3.27 GB/window).
GB = 1e9
KL_TEMPERATURE = 2.0
L_FEAT_WEIGHT = 1.0
L_LOGIT_WEIGHT = 0.5
L_DEPTH_WEIGHT = 0.5
L_BEV_WEIGHT = 0.5
SINGLE_SEED_VERDICT = "hint, not win"
TEACHER_NAME_MARKERS = ("teacher",)


def preset_stem_gru(name: str) -> tuple[tuple[int, ...], int]:
    from python.train.model_size import PRESETS
    from python.train.scene_net import GRU_HIDDEN, STEM_CHANNELS

    if name not in PRESETS:
        raise DistillError(f"unknown preset {name!r}")
    preset = PRESETS[name]
    stem = STEM_CHANNELS if preset.stem is None else tuple(int(c) for c in preset.stem)
    gru = GRU_HIDDEN if preset.gru is None else int(preset.gru)
    return stem, gru


def preset_parameter_count(name: str) -> int:
    """Same formula as ``architecture_parameter_count``, with the preset stem/GRU."""
    from python.train.scene_net import (
        HORIZ_BINS,
        SECTOR_FEAT,
        TOKEN_DIM,
        conv2d_parameter_count,
        groupnorm_parameter_count,
        gru_parameter_count,
        linear_parameter_count,
        scene_head_sizes,
        stem_spec,
    )

    stem, gru = preset_stem_gru(name)
    total = 0
    for kind, left, right in stem_spec(stem):
        if kind == "conv":
            total += conv2d_parameter_count(left, right, 3, bias=True)
        elif kind == "groupnorm":
            total += groupnorm_parameter_count(right)
    total += linear_parameter_count(stem[-1] * HORIZ_BINS, SECTOR_FEAT, bias=True)
    total += gru_parameter_count(TOKEN_DIM + 1, gru, num_layers=1, bias=True)
    for _n, out in scene_head_sizes():
        total += linear_parameter_count(gru, out, bias=True)
    return total


def stem_feature_maps(stem: tuple[int, ...]) -> list[tuple[int, int, int]]:
    from python.data.strip_writer import CANVAS_H, CANVAS_W

    height, width = int(CANVAS_H), int(CANVAS_W)
    maps: list[tuple[int, int, int]] = []
    for channels in stem:
        height //= 2
        width //= 2
        maps.append((int(channels), int(height), int(width)))
    return maps


def estimate_teacher_train_vram_gb(
    preset: str,
    *,
    batch: int = DEFAULT_TEACHER_BATCH,
    window_t: int = DEFAULT_WINDOW_T,
    grad_ckpt: bool = False,
    amp: bool = False,
) -> dict[str, Any]:
    """Estimated teacher train VRAM in decimal GB. Not a measurement.

    Activations: Σ(C·H·W) over the stem pyramid × 3 stored tensors × 4 B
    (2 B when ``amp`` is on) × window (or one tick with ``grad_ckpt``) × batch.
    Optimizer state is weights+grad+two AdamW moments at 16 B/param, fp32.
    """
    stem, _gru = preset_stem_gru(preset)
    floats = sum(int(c) * int(h) * int(w) for c, h, w in stem_feature_maps(stem))
    width = 2 if amp else 4
    per_frame = floats * ACTIVATION_COPIES * width
    ticks = 1 if grad_ckpt else int(window_t)
    activations = per_frame * ticks * max(1, int(batch))
    opt = preset_parameter_count(preset) * ADAMW_BYTES_PER_PARAM
    estimate_gb = (activations + opt) / GB
    return {
        "preset": str(preset),
        "batch": int(batch),
        "window_t": int(window_t),
        "grad_ckpt": bool(grad_ckpt),
        "amp": bool(amp),
        "estimate_gb": float(estimate_gb),
        "kind": KIND_ESTIMATE,
    }


def teacher_config_fits_train_budget(config: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a teacher whose *estimated* train VRAM is over 9.5 GB."""
    est = estimate_teacher_train_vram_gb(
        str(config.get("preset") or ""),
        batch=int(config["batch"]) if config.get("batch") is not None else DEFAULT_TEACHER_BATCH,
        window_t=int(config["window_t"]) if config.get("window_t") is not None else DEFAULT_WINDOW_T,
        grad_ckpt=bool(config.get("grad_ckpt", False)),
        amp=bool(config.get("amp", False)),
    )
    if float(est["estimate_gb"]) > TEACHER_TRAIN_VRAM_CAP_GB:
        raise TeacherBudgetError(
            f"teacher preset {est['preset']!r} estimates {est['estimate_gb']:.3f} GB "
            f"train VRAM (estimate) which exceeds the {TEACHER_TRAIN_VRAM_CAP_GB} GB cap; "
            f"enable grad checkpointing or AMP, or use a smaller 'l' teacher"
        )
    return est


def choose_teacher_config() -> dict[str, Any]:
    """Largest teacher whose *estimated* train VRAM is ≤9.5 GB, with margin.

    Prefer ``xl`` + grad-ckpt (fp32). AMP is a memory fallback only. If ``xl``
    still misses the estimate cap, drop to ``large``.
    """
    candidates = (
        {"preset": "xl", "grad_ckpt": True, "amp": False, "batch": DEFAULT_TEACHER_BATCH},
        {"preset": "xl", "grad_ckpt": True, "amp": True, "batch": DEFAULT_TEACHER_BATCH},
        {"preset": "large", "grad_ckpt": True, "amp": False, "batch": DEFAULT_TEACHER_BATCH},
        {"preset": "large", "grad_ckpt": True, "amp": True, "batch": DEFAULT_TEACHER_BATCH},
        {"preset": "large", "grad_ckpt": False, "amp": True, "batch": DEFAULT_TEACHER_BATCH},
    )
    last: DistillError | None = None
    for cfg in candidates:
        try:
            est = teacher_config_fits_train_budget(cfg)
        except DistillError as exc:
            last = exc
            continue
        out = dict(cfg)
        out.update(est)
        return out
    raise TeacherBudgetError(
        f"no teacher preset estimates ≤ {TEACHER_TRAIN_VRAM_CAP_GB} GB train VRAM: {last}"
    )


def student_live_vram_estimate(preset: str, *, long_side: int = 640) -> dict[str, Any]:
    """Estimated student inference VRAM at ``long_side`` px, via ``model_size.vram_cost``."""
    from python.train.model_size import PRESETS, vram_cost
    from python.train.trainer2_recipe import DEPLOY_PRESETS, live_vram_fits

    if preset not in PRESETS:
        raise DistillError(f"unknown student preset {preset!r}")
    estimate_gb = float(vram_cost(PRESETS[preset], batch=1, long_side=int(long_side)))
    fits = bool(preset in DEPLOY_PRESETS and live_vram_fits(estimate_gb))
    return {
        "preset": str(preset),
        "long_side": int(long_side),
        "estimate_gb": estimate_gb,
        "kind": KIND_ESTIMATE,
        "fits": fits,
    }


def require_student_live_vram(preset: str, *, long_side: int = 640) -> dict[str, Any]:
    est = student_live_vram_estimate(preset, long_side=long_side)
    if not est["fits"]:
        raise DistillError(
            f"student preset {preset!r} estimates {est['estimate_gb']:.3f} GB inference "
            f"VRAM at {long_side} px long side (estimate); live budget is ≤ 4.0 GB "
            f"and only tiny/small may deploy"
        )
    return est


def validate_kd_enabled(
    *,
    teacher_path: str | Path | None,
    teacher_preset: str | None = None,
    grad_ckpt: bool = False,
    amp: bool = False,
    batch: int | None = None,
) -> dict[str, Any]:
    """Refuse ``--kd`` with no teacher, or a teacher over the 9.5 GB estimate cap."""
    path = "" if teacher_path is None else str(teacher_path).strip()
    if not path:
        raise DistillError("--kd is PR 8 and needs a teacher path")
    if teacher_preset:
        cfg = {
            "preset": str(teacher_preset),
            "grad_ckpt": bool(grad_ckpt),
            "amp": bool(amp),
            "batch": DEFAULT_TEACHER_BATCH if batch is None else int(batch),
        }
        est = teacher_config_fits_train_budget(cfg)
    else:
        est = choose_teacher_config()
    est["teacher_path"] = path
    return est


def freeze_teacher(module: Any) -> None:
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def teacher_is_frozen(module: Any) -> bool:
    return all(not bool(param.requires_grad) for param in module.parameters())


def seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
    except ImportError:  # pragma: no cover
        pass


def seeded_noise(shape: tuple[int, ...], *, seed: int) -> np.ndarray:
    rng = np.random.RandomState(int(seed))
    return rng.randn(*shape).astype(np.float32)


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _same_shape(left: np.ndarray, right: np.ndarray, name: str) -> None:
    if left.shape != right.shape:
        raise DistillError(f"shape mismatch {name}: student {left.shape} vs teacher {right.shape}")


def l_feat(student_tokens: Any, teacher_tokens: Any) -> np.ndarray:
    student = _as_array(student_tokens)
    teacher = _as_array(teacher_tokens)
    _same_shape(student, teacher, "tokens")
    return np.mean((student - teacher) ** 2).astype(np.float32)


def l_bev(student_logits: Any, teacher_logits: Any, observed_mask: Any) -> np.ndarray:
    """Per-cell KL on observed cells only. Unknown cells never enter the loss."""
    student = _as_array(student_logits)
    teacher = _as_array(teacher_logits)
    mask = _as_array(observed_mask)
    _same_shape(student, teacher, "bev")
    if mask.shape != student.shape[:2] and not (mask.shape == student.shape[:-1]):
        # (B, cells) or (B, cells, 1) against (B, cells, classes)
        if mask.ndim == student.ndim and mask.shape[-1] == 1:
            mask = mask[..., 0]
        elif mask.shape != student.shape[:2]:
            raise DistillError(
                f"shape mismatch bev mask: mask {mask.shape} vs logits {student.shape}"
            )
    if student.ndim != 3:
        raise DistillError(f"BEV logits must be (batch, cells, classes), got {student.shape}")

    def _softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.clip(np.sum(e, axis=-1, keepdims=True), 1e-12, None)

    p_t = np.clip(_softmax(teacher), 1e-8, 1.0)
    p_s = np.clip(_softmax(student), 1e-8, 1.0)
    kl = np.sum(p_t * (np.log(p_t) - np.log(p_s)), axis=-1)
    weights = (mask.reshape(kl.shape) > 0.5).astype(np.float32)
    denom = np.clip(np.sum(weights), 1.0, None)
    return np.asarray(np.sum(kl * weights) / denom, dtype=np.float32)


def kd_total_loss(
    *,
    gt_loss: Any,
    student_tokens: Any = None,
    teacher_tokens: Any = None,
    student_bev: Any = None,
    teacher_bev: Any = None,
    bev_observed: Any = None,
    kd_on: bool,
    feat_weight: float = L_FEAT_WEIGHT,
    bev_weight: float = L_BEV_WEIGHT,
) -> np.ndarray:
    """GT task loss, plus fixed KD terms when ``kd_on`` is true.

    With ``kd_on=False`` the return is the GT loss unchanged (no KD terms).
    """
    gt = _as_array(gt_loss)
    if not kd_on:
        return gt
    total = gt.astype(np.float32, copy=True)
    if student_tokens is not None or teacher_tokens is not None:
        total = total + float(feat_weight) * l_feat(student_tokens, teacher_tokens)
    if student_bev is not None or teacher_bev is not None:
        if bev_observed is None:
            raise DistillError("BEV KD requires an observed-cell mask; unknown must not be pulled")
        total = total + float(bev_weight) * l_bev(student_bev, teacher_bev, bev_observed)
    return np.asarray(total, dtype=np.float32)


def build_kd_cache(
    path: Path | str,
    rows: Iterable[Mapping[str, Any]],
    *,
    encode: Callable[[Mapping[str, Any]], np.ndarray],
) -> list[int]:
    """Write teacher tokens for ``kind=train`` rows only. Untagged rows refuse."""
    materialised = list(rows)
    for row in materialised:
        require_row_kind(row)
    holdout = {str(require_row_kind(row)) for row in materialised if str(require_row_kind(row)) != "train"}
    # Also treat any non-train tag as excluded even if we missed one above.
    return list(build_feat_cache(path, materialised, encode=encode, holdout_kinds=holdout or {"holdout"}))


def load_kd_cache(path: Path | str) -> FeatCache:
    return load_feat_cache(path)


def assert_onnx_student_only(path: Path | str) -> None:
    import onnx

    model = onnx.load(str(path))
    names = [init.name for init in model.graph.initializer]
    if not names:
        raise DistillError(f"ONNX {Path(path).name} has no initializers")
    bad = [name for name in names if any(mark in name.lower() for mark in TEACHER_NAME_MARKERS)]
    if bad:
        raise DistillError(f"exported ONNX carries teacher-named tensors: {bad}")


@dataclass(frozen=True)
class KdAbRun:
    holdout_frames: tuple[str, ...]
    seed: int
    epochs: int
    teacher_cache_hash: str
    arm: str
    rms_8m: float
    rms_20m: float
    n: int


def require_same_ab_config(kd: KdAbRun, nokd: KdAbRun) -> None:
    if tuple(kd.holdout_frames) != tuple(nokd.holdout_frames):
        raise KdAbMismatch("KD and no-KD holdout frames differ")
    if int(kd.seed) != int(nokd.seed):
        raise KdAbMismatch("KD and no-KD seeds differ")
    if int(kd.epochs) != int(nokd.epochs):
        raise KdAbMismatch("KD and no-KD epochs differ")
    if str(kd.teacher_cache_hash) != str(nokd.teacher_cache_hash):
        raise KdAbMismatch("KD and no-KD teacher caches differ")
    if int(kd.n) != int(nokd.n):
        raise KdAbMismatch("KD and no-KD scored-frame counts n differ")
    if kd.arm == nokd.arm:
        raise KdAbMismatch("KD and no-KD arms must be distinct")


def kd_ab_report(kd: KdAbRun, nokd: KdAbRun, *, n_seeds: int = 1) -> dict[str, Any]:
    require_same_ab_config(kd, nokd)
    n = int(kd.n)
    delta_8 = float(kd.rms_8m) - float(nokd.rms_8m)
    delta_20 = float(kd.rms_20m) - float(nokd.rms_20m)
    verdict = SINGLE_SEED_VERDICT if int(n_seeds) <= 1 else "multi-seed"
    return {
        "n": n,
        "n_seeds": int(n_seeds),
        "rms_8m": {"kd": float(kd.rms_8m), "nokd": float(nokd.rms_8m)},
        "rms_20m": {"kd": float(kd.rms_20m), "nokd": float(nokd.rms_20m)},
        "delta_rms_8m": delta_8,
        "delta_rms_20m": delta_20,
        "seed": int(kd.seed),
        "epochs": int(kd.epochs),
        "teacher_cache_hash": str(kd.teacher_cache_hash),
        "holdout_frames": list(kd.holdout_frames),
        "verdict": verdict,
    }


def teacher_cache_hash(path: Path | str) -> str:
    raw = Path(path).read_bytes() if Path(path).is_file() else str(path).encode()
    return hashlib.sha256(raw).hexdigest()
