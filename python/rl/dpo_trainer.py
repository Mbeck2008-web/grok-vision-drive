"""Closed-Loop RL Phase 3a: opt-in offline hindsight preference (DPO) + SFT trajectory trainer.

Consumes ``(chosen, rejected)`` counterfactual mistake records and ``clean``
trajectory records aligned with ``python/train/plan_labels.py`` (``PLAN_STEPS=33``,
10 s quadratic horizon ``(x, y, yaw, speed)`` + lookahead ``(a_lat, a_lon)``) and
trains ``SceneNet(plan_head=True)`` with:

  - Continuous-trajectory DPO preference margin loss against a frozen reference
    snapshot (``pi_ref``) using masked Huber (smooth-L1) policy energy;
  - Supervised anchor loss on ``chosen`` trajectories (clean + mistake records)
    so the continuous plan head stays anchored to feasible trajectories;
  - Hard GTX 1080 Ti VRAM (``<= 4.0 GB``) and supervisor CPU RSS (``<= 12.0 GB``)
    budget guardrails enforced before training starts;
  - Strict default-OFF opt-in (``DPOTrainerConfig.enabled = False``).

Zero edits to live driving, safety (heartbeat/AEB/engage), or default SceneNet.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import zlib

try:
    import resource as _resource
except ImportError:  # Windows (Desktop-IQU45)
    _resource = None  # type: ignore[assignment]
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from python.train.plan_labels import (
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_FEAT,
    PLAN_STEPS,
    extract_lookahead_action,
    extract_plan_labels,
)

HARD_MAX_VRAM_GB = 4.0
HARD_MAX_RSS_GB = 12.0


def _current_rss_mb() -> float:
    """Return current process peak RSS in MiB (Linux, macOS, and Windows)."""
    if _resource is not None:
        ru = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(ru) / (1024.0 * 1024.0)
        return float(ru) / 1024.0
    if sys.platform == "win32":
        try:
            import ctypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def _finite_pos(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite positive float, got bool {val}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite, got {val}")
    return f


def _finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite non-negative float, got bool {val}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite, got {val}")
    return f


@dataclass
class DPOTrainerConfig:
    """Configuration for opt-in offline DPO + SFT training on SceneNet(--plan-head).

    ``enabled`` defaults to ``False`` (strict opt-in).
    """

    enabled: bool = False
    beta: float = 0.5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 4
    epochs: int = 3
    dpo_weight: float = 1.0
    supervised_weight: float = 1.0
    action_weight: float = 1.0
    grad_clip_norm: float = 5.0
    use_ref_model: bool = True
    plan_head_only: bool = False
    include_sim_rewind: bool = False
    seed: int = 42
    device: str = "cpu"
    max_vram_gb: float = HARD_MAX_VRAM_GB
    max_rss_gb: float = HARD_MAX_RSS_GB
    out_ckpt: Path | str | None = None

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.beta = _finite_pos(self.beta, "beta")
        self.lr = _finite_pos(self.lr, "lr")
        self.weight_decay = _finite_nonneg(self.weight_decay, "weight_decay")
        if isinstance(self.batch_size, bool) or int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        self.batch_size = int(self.batch_size)
        if isinstance(self.epochs, bool) or int(self.epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        self.epochs = int(self.epochs)
        self.dpo_weight = _finite_nonneg(self.dpo_weight, "dpo_weight")
        self.supervised_weight = _finite_nonneg(self.supervised_weight, "supervised_weight")
        if self.dpo_weight + self.supervised_weight <= 0.0:
            raise ValueError("dpo_weight + supervised_weight must be > 0")
        self.action_weight = _finite_nonneg(self.action_weight, "action_weight")
        self.grad_clip_norm = _finite_nonneg(self.grad_clip_norm, "grad_clip_norm")
        self.use_ref_model = bool(self.use_ref_model)
        self.plan_head_only = bool(self.plan_head_only)
        self.include_sim_rewind = bool(self.include_sim_rewind)
        self.seed = int(self.seed)
        self.max_vram_gb = _finite_pos(self.max_vram_gb, "max_vram_gb")
        if self.max_vram_gb > HARD_MAX_VRAM_GB + 1e-9:
            raise ValueError(f"max_vram_gb={self.max_vram_gb} exceeds GTX 1080 Ti hard cap {HARD_MAX_VRAM_GB} GB")
        self.max_rss_gb = _finite_pos(self.max_rss_gb, "max_rss_gb")
        if self.max_rss_gb > HARD_MAX_RSS_GB + 1e-9:
            raise ValueError(f"max_rss_gb={self.max_rss_gb} exceeds supervisor hard cap {HARD_MAX_RSS_GB} GB")
        if self.out_ckpt is not None:
            self.out_ckpt = Path(self.out_ckpt)


@dataclass
class DPOTrainResult:
    """Summary metrics from a DPO + SFT training run."""

    enabled: bool
    steps_run: int
    records_used: int
    pair_records: int
    clean_records: int
    records_skipped_rewind: int
    initial_loss: float
    final_loss: float
    initial_dpo_loss: float
    final_dpo_loss: float
    initial_sft_loss: float
    final_sft_loss: float
    initial_raw_margin: float
    final_raw_margin: float
    initial_dpo_margin: float
    final_dpo_margin: float
    estimated_vram_mb: float
    peak_rss_mb: float
    ckpt_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_dpo_vram_bytes(
    model: Any,
    *,
    batch_size: int = 4,
    use_ref_model: bool = True,
    plan_head_only: bool = False,
) -> int:
    """Conservative FP32 VRAM estimate for SceneNet DPO training (bytes).

    Accounts for:
      - policy parameters (FP32 = 4 B/param)
      - gradients + AdamW first/second moments (3 * 4 B per trainable param)
      - frozen reference model parameters (4 B/param when use_ref_model=True)
      - input canvas + stem/GRU activation workspace (~16x input float32 bytes)
    """
    total_params = sum(int(p.numel()) for p in model.parameters())
    if plan_head_only:
        trainable_params = sum(
            int(p.numel())
            for name, p in model.named_parameters()
            if name.startswith("plan_traj_head") or name.startswith("plan_action_head")
        )
    else:
        trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

    param_bytes = total_params * 4
    opt_and_grad_bytes = trainable_params * 12  # grad + m + v
    ref_bytes = (total_params * 4) if use_ref_model else 0

    canvas_h = int(getattr(model, "canvas_h", 192))
    canvas_w = int(getattr(model, "canvas_w", 2272))
    input_bytes = max(1, int(batch_size)) * 3 * canvas_h * canvas_w * 4
    # Forward + backward intermediate activations (conservative 16x factor; 4x if plan_head_only)
    act_mult = 4 if plan_head_only else 16
    act_bytes = input_bytes * act_mult
    return int(param_bytes + opt_and_grad_bytes + ref_bytes + act_bytes)


def plan_energy(
    pred_traj: Any,
    pred_action: Any,
    target_traj: Any,
    target_mask: Any,
    target_action: Any,
    target_action_valid: Any,
    *,
    action_weight: float = 1.0,
) -> Any:
    """Per-sample masked Huber (smooth-L1, beta=1) energy E(pred, target) of shape ``(B,)``.

    Lower energy means closer to the target trajectory + lookahead action.
    Non-finite targets, predictions, or masks are masked out safely (zero NaN).
    """
    import torch
    import torch.nn.functional as F

    pt = pred_traj.reshape(pred_traj.shape[0], -1, PLAN_FEAT)
    gt = target_traj.reshape(target_traj.shape[0], -1, PLAN_FEAT).to(device=pt.device, dtype=pt.dtype)
    mk = target_mask.reshape(target_mask.shape[0], -1).to(device=pt.device, dtype=pt.dtype)
    steps = min(int(pt.shape[1]), int(gt.shape[1]), int(mk.shape[1]))
    pt, gt, mk = pt[:, :steps, :], gt[:, :steps, :], mk[:, :steps]

    finite = torch.isfinite(pt).all(dim=-1) & torch.isfinite(gt).all(dim=-1) & torch.isfinite(mk)
    m = torch.where(finite & (mk > 0.5), torch.ones_like(mk), torch.zeros_like(mk))
    pt_safe = torch.where(torch.isfinite(pt), pt, torch.zeros_like(pt))
    gt_safe = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    per_step = F.smooth_l1_loss(pt_safe, gt_safe, reduction="none").mean(dim=-1)
    traj_e = (per_step * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)

    pa = pred_action.reshape(pred_action.shape[0], -1)[:, :2]
    ga = target_action.reshape(target_action.shape[0], -1)[:, :2].to(device=pa.device, dtype=pa.dtype)
    va = target_action_valid.reshape(target_action_valid.shape[0], -1)[:, :2].to(device=pa.device, dtype=pa.dtype)
    ok_a = torch.isfinite(pa) & torch.isfinite(ga) & torch.isfinite(va) & (va > 0.5)
    ma = torch.where(ok_a, torch.ones_like(va), torch.zeros_like(va))
    pa_safe = torch.where(torch.isfinite(pa), pa, torch.zeros_like(pa))
    ga_safe = torch.where(torch.isfinite(ga), ga, torch.zeros_like(ga))
    per_a = F.smooth_l1_loss(pa_safe, ga_safe, reduction="none")
    act_e = (per_a * ma).sum(dim=-1) / ma.sum(dim=-1).clamp(min=1.0)

    return traj_e + float(action_weight) * act_e


def compute_dpo_plan_loss(
    *,
    pred_traj: Any,
    pred_action: Any,
    chosen_traj: Any,
    chosen_mask: Any,
    chosen_action: Any,
    chosen_action_valid: Any,
    rejected_traj: Any,
    rejected_mask: Any,
    rejected_action: Any,
    rejected_action_valid: Any,
    is_pair: Any,
    ref_traj: Any | None = None,
    ref_action: Any | None = None,
    beta: float = 0.5,
    dpo_weight: float = 1.0,
    supervised_weight: float = 1.0,
    action_weight: float = 1.0,
) -> dict[str, Any]:
    """Compute continuous-trajectory DPO preference loss + supervised anchor loss.

    With ``log_pi(y|x) = -E_pi(x, y)`` and ``log_ref(y|x) = -E_ref(x, y)``:
      - ``raw_margin = E_pi(rejected) - E_pi(chosen)`` (> 0 when policy prefers chosen)
      - ``dpo_margin = raw_margin - (E_ref(rejected) - E_ref(chosen))``
      - ``L_dpo = mean_{pairs}(softplus(-beta * dpo_margin))``
      - ``L_sft = mean_{all}(E_pi(chosen))``
      - ``loss = dpo_weight * L_dpo + supervised_weight * L_sft``
    """
    import torch
    import torch.nn.functional as F

    e_pi_chosen = plan_energy(
        pred_traj, pred_action,
        chosen_traj, chosen_mask, chosen_action, chosen_action_valid,
        action_weight=action_weight,
    )
    e_pi_rejected = plan_energy(
        pred_traj, pred_action,
        rejected_traj, rejected_mask, rejected_action, rejected_action_valid,
        action_weight=action_weight,
    )

    raw_margin_vec = e_pi_rejected - e_pi_chosen
    if ref_traj is not None and ref_action is not None:
        with torch.no_grad():
            e_ref_chosen = plan_energy(
                ref_traj, ref_action,
                chosen_traj, chosen_mask, chosen_action, chosen_action_valid,
                action_weight=action_weight,
            )
            e_ref_rejected = plan_energy(
                ref_traj, ref_action,
                rejected_traj, rejected_mask, rejected_action, rejected_action_valid,
                action_weight=action_weight,
            )
            ref_margin_vec = e_ref_rejected - e_ref_chosen
    else:
        ref_margin_vec = torch.zeros_like(raw_margin_vec)

    dpo_margin_vec = raw_margin_vec - ref_margin_vec
    pair_mask = torch.as_tensor(is_pair, device=pred_traj.device, dtype=pred_traj.dtype).reshape(-1)
    pair_count = pair_mask.sum()

    zero = e_pi_chosen.sum() * 0.0
    if float(pair_count.item()) > 0.5:
        per_dpo = F.softplus(-float(beta) * dpo_margin_vec)
        dpo_loss = (per_dpo * pair_mask).sum() / pair_count.clamp(min=1.0)
        raw_margin = (raw_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
        dpo_margin = (dpo_margin_vec * pair_mask).sum() / pair_count.clamp(min=1.0)
    else:
        dpo_loss = zero
        raw_margin = zero
        dpo_margin = zero

    sft_loss = e_pi_chosen.mean()
    total_loss = float(dpo_weight) * dpo_loss + float(supervised_weight) * sft_loss
    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss,
        "sft_loss": sft_loss,
        "raw_margin": raw_margin,
        "dpo_margin": dpo_margin,
    }


def _extract_side(side: Mapping[str, Any], steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one trajectory/action side (compatible with Phase 2 + #381 plan_labels schemas)."""
    raw_traj = side.get("plan_traj")
    if raw_traj is None:
        raw_traj = side.get("traj")
    if raw_traj is None:
        raise ValueError("record side missing 'plan_traj' / 'traj'")
    traj = np.asarray(raw_traj, dtype=np.float32).reshape(-1, PLAN_FEAT)
    orig_n = min(steps, traj.shape[0])
    if traj.shape[0] != steps:
        out = np.zeros((steps, PLAN_FEAT), dtype=np.float32)
        out[:orig_n] = traj[:orig_n]
        traj = out

    raw_mask = side.get("plan_mask")
    if raw_mask is None:
        raw_mask = side.get("mask")
    if raw_mask is None:
        mask = np.isfinite(traj).all(axis=-1).astype(np.float32)
        if orig_n < steps:
            mask[orig_n:] = 0.0
    else:
        mask = np.asarray(raw_mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != steps:
            out_m = np.zeros((steps,), dtype=np.float32)
            n = min(steps, mask.shape[0])
            out_m[:n] = mask[:n]
            mask = out_m

    raw_act = side.get("plan_action")
    if raw_act is None:
        raw_act = side.get("action")
    if raw_act is None:
        a_lat = side.get("a_lat")
        a_lon = side.get("a_lon")
        if a_lat is not None and a_lon is not None:
            raw_act = [float(a_lat), float(a_lon)]
    if raw_act is None:
        act = np.zeros((2,), dtype=np.float32)
        act_valid = np.zeros((2,), dtype=np.float32)
    else:
        act = np.asarray(raw_act, dtype=np.float32).reshape(-1)[:2]
        if act.shape[0] < 2:
            act = np.pad(act, (0, 2 - act.shape[0]))
        raw_av = side.get("plan_action_valid")
        if raw_av is None:
            raw_av = side.get("action_valid")
        if raw_av is None:
            act_valid = np.isfinite(act).astype(np.float32)
        else:
            act_valid = np.asarray(raw_av, dtype=np.float32).reshape(-1)[:2]
            if act_valid.shape[0] < 2:
                act_valid = np.pad(act_valid, (0, 2 - act_valid.shape[0]))
    return traj, mask, act, act_valid


def _strip_tensor_from_record(rec: Mapping[str, Any], canvas_h: int, canvas_w: int) -> np.ndarray:
    """Return float32 ``(3, H, W)`` in ``[0, 1]`` from preloaded strip or clip canvas."""
    strip = rec.get("strip")
    if strip is not None:
        arr = np.asarray(strip, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 3:
            return arr
        if arr.ndim == 3 and arr.shape[2] == 3:
            # HWC uint8/float -> CHW float [0, 1]
            if arr.max() > 1.5:
                arr = arr / 255.0
            return np.transpose(arr, (2, 0, 1)).astype(np.float32)
    clip_dir = rec.get("clip_dir")
    frame_index = rec.get("frame_index")
    if clip_dir is not None and frame_index is not None and (Path(clip_dir) / "raw_layout.json").is_file():
        try:
            from python.train.scene_loader import load_canvas

            bgr = load_canvas(Path(clip_dir), int(frame_index))
            if bgr is not None:
                rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
                return np.transpose(rgb, (2, 0, 1)).copy()
        except Exception:
            pass
    # Deterministic fallback feature canvas derived from record id when no image exists
    seed_str = str(rec.get("segment_id") or rec.get("frame_index") or "0")
    seed = zlib.crc32(seed_str.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(3, canvas_h, canvas_w)).astype(np.float32)


def _normalize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    plan_steps: int,
    canvas_h: int,
    canvas_w: int,
    include_sim_rewind: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Validate and normalize raw records into tensor-ready dicts."""
    out: list[dict[str, Any]] = []
    skipped_rewind = 0
    for rec in records:
        if bool(rec.get("needs_sim_rewind", False)) and not include_sim_rewind:
            skipped_rewind += 1
            continue
        chosen_src = rec.get("chosen") if isinstance(rec.get("chosen"), Mapping) else rec
        c_traj, c_mask, c_act, c_av = _extract_side(chosen_src, plan_steps)

        rej_src = rec.get("rejected")
        is_pair = isinstance(rej_src, Mapping)
        if is_pair:
            r_traj, r_mask, r_act, r_av = _extract_side(rej_src, plan_steps)
        else:
            r_traj = np.zeros_like(c_traj)
            r_mask = np.zeros_like(c_mask)
            r_act = np.zeros_like(c_act)
            r_av = np.zeros_like(c_av)

        out.append(
            {
                "strip": _strip_tensor_from_record(rec, canvas_h, canvas_w),
                "dt": float(rec.get("dt", 0.2)),
                "steer_lookahead_s": float(rec.get("steer_lookahead_s", DEFAULT_STEER_LOOKAHEAD_S)),
                "accel_lookahead_s": float(rec.get("accel_lookahead_s", DEFAULT_ACCEL_LOOKAHEAD_S)),
                "chosen_traj": c_traj,
                "chosen_mask": c_mask,
                "chosen_action": c_act,
                "chosen_action_valid": c_av,
                "rejected_traj": r_traj,
                "rejected_mask": r_mask,
                "rejected_action": r_act,
                "rejected_action_valid": r_av,
                "is_pair": bool(is_pair),
            }
        )
    return out, skipped_rewind


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_dpo_checkpoint(path: Path | str, model: Any) -> dict[str, Any]:
    """Load an atomic DPO checkpoint into ``model`` and return its metadata dict."""
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return dict(ckpt.get("meta") or {})


def _eval_dataset(
    model: Any,
    ref_model: Any | None,
    items: Sequence[dict[str, Any]],
    cfg: DPOTrainerConfig,
    device: Any,
) -> dict[str, float]:
    import torch

    was_training = model.training
    model.eval()
    loss_sum = 0.0
    sft_sum = 0.0
    n_total = 0
    dpo_sum = 0.0
    raw_m_sum = 0.0
    dpo_m_sum = 0.0
    total_pairs = 0
    with torch.no_grad():
        for start in range(0, len(items), cfg.batch_size):
            batch = items[start : start + cfg.batch_size]
            b_n = len(batch)
            n_pairs = sum(1 for x in batch if x["is_pair"])
            res = _forward_batch_loss(model, ref_model, batch, cfg, device)
            loss_sum += float(res["loss"].item()) * b_n
            sft_sum += float(res["sft_loss"].item()) * b_n
            n_total += b_n
            if n_pairs > 0:
                dpo_sum += float(res["dpo_loss"].item()) * n_pairs
                raw_m_sum += float(res["raw_margin"].item()) * n_pairs
                dpo_m_sum += float(res["dpo_margin"].item()) * n_pairs
                total_pairs += n_pairs
    if was_training:
        model.train()
    return {
        "loss": (loss_sum / n_total) if n_total > 0 else 0.0,
        "dpo_loss": (dpo_sum / total_pairs) if total_pairs > 0 else 0.0,
        "sft_loss": (sft_sum / n_total) if n_total > 0 else 0.0,
        "raw_margin": (raw_m_sum / total_pairs) if total_pairs > 0 else 0.0,
        "dpo_margin": (dpo_m_sum / total_pairs) if total_pairs > 0 else 0.0,
    }


def _forward_batch_loss(
    model: Any,
    ref_model: Any | None,
    batch: Sequence[dict[str, Any]],
    cfg: DPOTrainerConfig,
    device: Any,
) -> dict[str, Any]:
    import torch

    b = len(batch)
    strips = torch.from_numpy(np.stack([x["strip"] for x in batch], axis=0)).to(device=device, dtype=torch.float32)
    dts = [float(x["dt"]) for x in batch]
    s_la = torch.tensor([x["steer_lookahead_s"] for x in batch], device=device, dtype=torch.float32)
    a_la = torch.tensor([x["accel_lookahead_s"] for x in batch], device=device, dtype=torch.float32)

    state = model.initial_state(batch=b)
    if hasattr(state, "h") and state.h is not None:
        state.h = state.h.to(device=device)
    pred, _ = model.forward_batch(strips, dts, state, steer_lookahead_s=s_la, accel_lookahead_s=a_la)

    ref_traj = None
    ref_action = None
    if ref_model is not None:
        with torch.no_grad():
            r_state = ref_model.initial_state(batch=b)
            if hasattr(r_state, "h") and r_state.h is not None:
                r_state.h = r_state.h.to(device=device)
            r_pred, _ = ref_model.forward_batch(strips, dts, r_state, steer_lookahead_s=s_la, accel_lookahead_s=a_la)
            ref_traj = r_pred.plan_traj
            ref_action = r_pred.plan_action

    return compute_dpo_plan_loss(
        pred_traj=pred.plan_traj,
        pred_action=pred.plan_action,
        chosen_traj=torch.from_numpy(np.stack([x["chosen_traj"] for x in batch], axis=0)).to(device),
        chosen_mask=torch.from_numpy(np.stack([x["chosen_mask"] for x in batch], axis=0)).to(device),
        chosen_action=torch.from_numpy(np.stack([x["chosen_action"] for x in batch], axis=0)).to(device),
        chosen_action_valid=torch.from_numpy(np.stack([x["chosen_action_valid"] for x in batch], axis=0)).to(device),
        rejected_traj=torch.from_numpy(np.stack([x["rejected_traj"] for x in batch], axis=0)).to(device),
        rejected_mask=torch.from_numpy(np.stack([x["rejected_mask"] for x in batch], axis=0)).to(device),
        rejected_action=torch.from_numpy(np.stack([x["rejected_action"] for x in batch], axis=0)).to(device),
        rejected_action_valid=torch.from_numpy(np.stack([x["rejected_action_valid"] for x in batch], axis=0)).to(device),
        is_pair=torch.tensor([1.0 if x["is_pair"] else 0.0 for x in batch], device=device, dtype=torch.float32),
        ref_traj=ref_traj,
        ref_action=ref_action,
        beta=cfg.beta,
        dpo_weight=cfg.dpo_weight,
        supervised_weight=cfg.supervised_weight,
        action_weight=cfg.action_weight,
    )


def train_dpo(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    config: DPOTrainerConfig | None = None,
) -> DPOTrainResult:
    """Run opt-in offline DPO + supervised anchor training on ``SceneNet(plan_head=True)``.

    Strict no-op when ``config is None`` or ``config.enabled is False``.
    """
    cfg = config if config is not None else DPOTrainerConfig()
    if not cfg.enabled:
        return DPOTrainResult(
            enabled=False,
            steps_run=0,
            records_used=0,
            pair_records=0,
            clean_records=0,
            records_skipped_rewind=0,
            initial_loss=0.0,
            final_loss=0.0,
            initial_dpo_loss=0.0,
            final_dpo_loss=0.0,
            initial_sft_loss=0.0,
            final_sft_loss=0.0,
            initial_raw_margin=0.0,
            final_raw_margin=0.0,
            initial_dpo_margin=0.0,
            final_dpo_margin=0.0,
            estimated_vram_mb=0.0,
            peak_rss_mb=_current_rss_mb(),
            ckpt_path=None,
        )

    if not bool(getattr(model, "plan_head", False)):
        raise ValueError("DPO trainer requires SceneNet(plan_head=True)")

    import torch

    est_vram_bytes = estimate_dpo_vram_bytes(
        model,
        batch_size=cfg.batch_size,
        use_ref_model=cfg.use_ref_model,
        plan_head_only=cfg.plan_head_only,
    )
    est_vram_mb = est_vram_bytes / (1024.0 * 1024.0)
    if est_vram_bytes > int(cfg.max_vram_gb * (1024.0 ** 3)):
        raise MemoryError(
            f"Estimated DPO VRAM {est_vram_mb:.1f} MiB exceeds budget {cfg.max_vram_gb * 1024.0:.1f} MiB"
        )
    rss_mb = _current_rss_mb()
    if rss_mb > cfg.max_rss_gb * 1024.0:
        raise MemoryError(
            f"Current RSS {rss_mb:.1f} MiB exceeds supervisor budget {cfg.max_rss_gb * 1024.0:.1f} MiB"
        )

    plan_steps = int(getattr(model, "plan_steps", PLAN_STEPS))
    canvas_h = int(getattr(model, "canvas_h", 192))
    canvas_w = int(getattr(model, "canvas_w", 2272))
    items, skipped_rewind = _normalize_records(
        records,
        plan_steps=plan_steps,
        canvas_h=canvas_h,
        canvas_w=canvas_w,
        include_sim_rewind=cfg.include_sim_rewind,
    )
    pair_count = sum(1 for x in items if x["is_pair"])
    clean_count = len(items) - pair_count

    if not items:
        return DPOTrainResult(
            enabled=True,
            steps_run=0,
            records_used=0,
            pair_records=0,
            clean_records=0,
            records_skipped_rewind=skipped_rewind,
            initial_loss=0.0,
            final_loss=0.0,
            initial_dpo_loss=0.0,
            final_dpo_loss=0.0,
            initial_sft_loss=0.0,
            final_sft_loss=0.0,
            initial_raw_margin=0.0,
            final_raw_margin=0.0,
            initial_dpo_margin=0.0,
            final_dpo_margin=0.0,
            estimated_vram_mb=est_vram_mb,
            peak_rss_mb=_current_rss_mb(),
            ckpt_path=None,
        )

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    model.to(device)

    ref_model = None
    if cfg.use_ref_model:
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    if cfg.plan_head_only:
        trainable = []
        for name, p in model.named_parameters():
            is_head = name.startswith("plan_traj_head") or name.startswith("plan_action_head")
            p.requires_grad_(is_head)
            if is_head:
                trainable.append(p)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]

    if not trainable:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])
        raise ValueError("no trainable parameters selected for DPO training")

    steps_run = 0
    try:
        initial_metrics = _eval_dataset(model, ref_model, items, cfg, device)

        optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
        model.train()
        order = np.arange(len(items))

        for _epoch in range(cfg.epochs):
            rng.shuffle(order)
            for start in range(0, len(items), cfg.batch_size):
                batch_idx = order[start : start + cfg.batch_size]
                batch = [items[int(i)] for i in batch_idx]
                optimizer.zero_grad(set_to_none=True)
                out = _forward_batch_loss(model, ref_model, batch, cfg, device)
                loss = out["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite DPO loss at step {steps_run}: {loss}")
                loss.backward()
                if cfg.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=cfg.grad_clip_norm)
                optimizer.step()
                steps_run += 1
    finally:
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad[name])

    final_metrics = _eval_dataset(model, ref_model, items, cfg, device)
    peak_rss = _current_rss_mb()

    saved_path: str | None = None
    if cfg.out_ckpt is not None:
        ckpt_path = Path(cfg.out_ckpt)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": {
                "plan_head": True,
                "plan_steps": plan_steps,
                "dpo_config": {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in asdict(cfg).items()
                },
                "initial_loss": initial_metrics["loss"],
                "final_loss": final_metrics["loss"],
                "initial_raw_margin": initial_metrics["raw_margin"],
                "final_raw_margin": final_metrics["raw_margin"],
            },
        }
        _atomic_save_torch(ckpt_path, payload)
        saved_path = str(ckpt_path)

    return DPOTrainResult(
        enabled=True,
        steps_run=steps_run,
        records_used=len(items),
        pair_records=pair_count,
        clean_records=clean_count,
        records_skipped_rewind=skipped_rewind,
        initial_loss=initial_metrics["loss"],
        final_loss=final_metrics["loss"],
        initial_dpo_loss=initial_metrics["dpo_loss"],
        final_dpo_loss=final_metrics["dpo_loss"],
        initial_sft_loss=initial_metrics["sft_loss"],
        final_sft_loss=final_metrics["sft_loss"],
        initial_raw_margin=initial_metrics["raw_margin"],
        final_raw_margin=final_metrics["raw_margin"],
        initial_dpo_margin=initial_metrics["dpo_margin"],
        final_dpo_margin=final_metrics["dpo_margin"],
        estimated_vram_mb=est_vram_mb,
        peak_rss_mb=peak_rss,
        ckpt_path=saved_path,
    )


def build_preference_records_from_clip(
    clip_dir: Path | str,
    *,
    max_records: int = 8,
    use_real_canvas: bool = True,
    lateral_perturbation_m: float = 2.0,
    action_perturbation_lat: float = 2.5,
) -> list[dict[str, Any]]:
    """Build real ``(chosen, rejected)`` trajectory records from a recorded BeamNG clip.

    Extracts ground-truth future 10 s trajectories and lookahead ``(a_lat, a_lon)``
    via ``python/train/plan_labels.py`` for ``chosen``, pairs them with physically
    degraded lane-drift / harsh-lateral-accel ``rejected`` counterparts, and loads
    real 8-camera stitched canvases via ``scene_loader.load_canvas`` when available.
    """
    clip_path = Path(clip_dir)
    state_path = clip_path / "state.jsonl"
    if not state_path.is_file():
        raise FileNotFoundError(f"missing state.jsonl in {clip_path}")

    rows: list[dict[str, Any]] = []
    with state_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                rows.append(item)

    plan, mask = extract_plan_labels(rows)

    valid_items: list[tuple[int, dict[str, float]]] = []
    for idx in range(len(rows)):
        if float(mask[idx].sum()) < 16.0:
            continue
        act_info = extract_lookahead_action(plan[idx], mask[idx])
        if (act_info["valid_lat"] + act_info["valid_lon"]) >= 1.0:
            valid_items.append((idx, act_info))
    if not valid_items:
        return []

    step = max(1, len(valid_items) // max(1, int(max_records)))
    chosen_items = valid_items[::step][: max(1, int(max_records))]

    records: list[dict[str, Any]] = []
    for k, (idx, act_info) in enumerate(chosen_items):
        row = rows[idx]
        frame_i = int(row.get("i", idx))
        c_traj = plan[idx].astype(np.float32)
        c_mask = mask[idx].astype(np.float32)
        c_act = np.asarray([act_info["a_lat"], act_info["a_lon"]], dtype=np.float32)
        c_av = np.asarray([act_info["valid_lat"], act_info["valid_lon"]], dtype=np.float32)

        # Create a degraded rejected trajectory (lateral lane drift + harsh lateral accel)
        ramp = np.linspace(0.0, 1.0, PLAN_STEPS, dtype=np.float32)
        sign = 1.0 if (k % 2 == 0) else -1.0
        r_traj = c_traj.copy()
        r_traj[:, 0] = c_traj[:, 0] + sign * float(lateral_perturbation_m) * ramp
        r_traj[:, 2] = c_traj[:, 2] + sign * 0.25 * ramp
        r_act = c_act.copy()
        r_act[0] = c_act[0] + sign * float(action_perturbation_lat)

        strip_arr = None
        has_real_canvas = False
        if use_real_canvas and (clip_path / "raw_layout.json").is_file():
            try:
                from python.train.scene_loader import load_canvas

                bgr = load_canvas(clip_path, frame_i)
                if bgr is not None:
                    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
                    strip_arr = np.transpose(rgb, (2, 0, 1)).copy()
                    has_real_canvas = True
            except Exception:
                strip_arr = None

        rec: dict[str, Any] = {
            "segment_id": f"{clip_path.name}_i{frame_i:06d}",
            "kind": "mistake",
            "needs_sim_rewind": False,
            "clip_dir": str(clip_path),
            "frame_index": frame_i,
            "has_real_canvas": has_real_canvas,
            "dt": 0.2,
            "steer_lookahead_s": DEFAULT_STEER_LOOKAHEAD_S,
            "accel_lookahead_s": DEFAULT_ACCEL_LOOKAHEAD_S,
            "chosen": {
                "plan_traj": c_traj,
                "plan_mask": c_mask,
                "plan_action": c_act,
                "plan_action_valid": c_av,
            },
            "rejected": {
                "plan_traj": r_traj,
                "plan_mask": c_mask.copy(),
                "plan_action": r_act,
                "plan_action_valid": c_av.copy(),
            },
        }
        if strip_arr is not None:
            rec["strip"] = strip_arr
        records.append(rec)
    return records


def load_preference_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load preference / clean trajectory records from a JSONL file."""
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                out.append(item)
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Opt-in offline DPO + SFT trainer for SceneNet(--plan-head).")
    p.add_argument("--enable", action="store_true", help="Explicit opt-in flag (default OFF).")
    p.add_argument("--jsonl", type=Path, default=None, help="Path to preference/clean JSONL records.")
    p.add_argument("--clip-dir", type=Path, default=None, help="Optional BeamNG clip directory for smoke-train.")
    p.add_argument("--out-ckpt", type=Path, default=None, help="Optional atomic output checkpoint path.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--dpo-weight", type=float, default=1.0)
    p.add_argument("--supervised-weight", type=float, default=1.0)
    p.add_argument("--plan-head-only", action="store_true")
    p.add_argument("--include-sim-rewind", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = DPOTrainerConfig(
        enabled=bool(args.enable),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        beta=args.beta,
        dpo_weight=args.dpo_weight,
        supervised_weight=args.supervised_weight,
        plan_head_only=bool(args.plan_head_only),
        include_sim_rewind=bool(args.include_sim_rewind),
        seed=args.seed,
        device=args.device,
        out_ckpt=args.out_ckpt,
    )
    if not cfg.enabled:
        print(json.dumps({"enabled": False, "steps_run": 0}))
        return 0
    from python.train.scene_net import SceneNet

    records: list[dict[str, Any]] = []
    if args.jsonl is not None:
        records.extend(load_preference_jsonl(args.jsonl))
    if args.clip_dir is not None:
        records.extend(build_preference_records_from_clip(args.clip_dir))
    net = SceneNet(plan_head=True)
    res = train_dpo(net, records, config=cfg)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
