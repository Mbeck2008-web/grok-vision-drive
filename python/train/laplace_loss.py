"""Numerically stable Laplace NLL uncertainty loss and lead-vehicle forecast helpers.

Opt-in module for 8-camera GVD training (default OFF). All loss math runs in
FP32 so Pascal (GTX 1080 Ti) and CPU training stay numerically identical.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as _F
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None
    _F = None

LAPLACE_MIN_SCALE = 1e-3
LAPLACE_MAX_SCALE = 1e3

# Lead-in-path forecast horizons: current offset (0 s) + 2 s steps through 10 s.
LEAD_HORIZONS_S = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
LEAD_K = len(LEAD_HORIZONS_S)
# Continuous lead features per horizon: ego-frame longitudinal/lateral offset, speed, accel.
LEAD_FEAT_NAMES = ("x_m", "y_m", "v_mps", "a_mps2")
LEAD_FEAT = len(LEAD_FEAT_NAMES)
# Raw head outputs per horizon: 1 prob logit + LEAD_FEAT mu + LEAD_FEAT raw scale.
LEAD_HEAD_DIM = LEAD_K * (1 + 2 * LEAD_FEAT)


def laplace_scale(
    raw: Any,
    *,
    eps: float = LAPLACE_MIN_SCALE,
    max_scale: float = LAPLACE_MAX_SCALE,
) -> Any:
    """Map unconstrained real tensor ``raw`` to strictly positive scale ``b`` in ``[eps, max_scale]``.

    Uses ``softplus(raw) + eps`` clamped at ``max_scale`` in FP32: smooth,
    monotone, never overflows like ``exp`` for large positive inputs, and never
    underflows to zero for large negative inputs.
    """
    if torch is None:
        raise ImportError("PyTorch is not installed")
    lo = float(eps)
    hi = float(max_scale)
    if not (math.isfinite(lo) and lo > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    if not (math.isfinite(hi) and hi >= lo):
        raise ValueError(f"max_scale must be finite and >= eps, got {max_scale}")
    b = _F.softplus(raw.float()) + lo
    return b.clamp(min=lo, max=hi)


def laplace_nll(
    mu: Any,
    scale: Any,
    target: Any,
    mask: Any = None,
    *,
    eps: float = LAPLACE_MIN_SCALE,
    max_scale: float = LAPLACE_MAX_SCALE,
    scale_is_positive: bool = False,
    reduction: str = "mean",
) -> Any:
    """Exact Laplace negative log-likelihood ``log(2b) + |y - mu| / b`` in FP32.

    ``mask`` (optional, broadcastable to ``mu``) marks active slots (> 0.5).
    Non-finite ``target`` entries are automatically excluded from the active
    mask and substituted before subtraction so masked NaNs/infs never leak
    ``NaN * 0 = NaN`` into the loss or gradients. Non-finite model predictions
    (``mu`` or ``scale``) on active slots are NOT hidden.
    """
    if torch is None:
        raise ImportError("PyTorch is not installed")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")

    mu_f = mu.float()
    tgt_f = target.to(device=mu_f.device, dtype=torch.float32)
    scale_f = torch.broadcast_to(scale.to(device=mu_f.device, dtype=torch.float32), mu_f.shape)

    tgt_ok = torch.isfinite(tgt_f)
    if mask is not None:
        mask_b = (mask.to(device=mu_f.device, dtype=torch.float32) > 0.5) & tgt_ok
    else:
        mask_b = tgt_ok
    mask_b = torch.broadcast_to(mask_b, mu_f.shape)

    # Sanitize targets, mu, and scale in masked-out slots before differentiable ops
    # so non-finite values outside the mask cannot leak NaN into gradients, while
    # active (masked-in) non-finite predictions remain NaN (never silently hidden).
    safe_tgt = torch.where(mask_b, tgt_f, torch.zeros_like(tgt_f))
    safe_mu = torch.where(mask_b, mu_f, torch.zeros_like(mu_f))
    if scale_is_positive:
        lo = float(eps)
        hi = float(max_scale)
        safe_scale_in = torch.where(mask_b, scale_f, torch.full_like(scale_f, lo))
        b = safe_scale_in.clamp(min=lo, max=hi)
    else:
        safe_scale_in = torch.where(mask_b, scale_f, torch.zeros_like(scale_f))
        b = laplace_scale(safe_scale_in, eps=eps, max_scale=max_scale)

    err = torch.abs(safe_tgt - safe_mu)
    nll = torch.log(2.0 * b) + err / b
    nll_masked = torch.where(mask_b, nll, torch.zeros_like(nll))

    if reduction == "none":
        return nll_masked
    if reduction == "sum":
        return nll_masked.sum()
    denom = mask_b.to(dtype=torch.float32).sum().clamp(min=1.0)
    return nll_masked.sum() / denom


def uncertainty_to_confidence(
    scale: Any,
    *,
    ref_scale: float = 1.0,
    eps: float = LAPLACE_MIN_SCALE,
) -> Any:
    """Calibrated Laplace confidence ``P(|Y - mu| <= ref_scale) = 1 - exp(-ref_scale / b)``.

    Maps positive Laplace scale ``b`` to ``(0, 1]``:
    - ``b -> 0+`` gives confidence ``-> 1.0``.
    - ``b -> +inf`` gives confidence ``-> 0.0``.
    - Under a calibrated ``Laplace(mu, b)`` predictive distribution, this is
      the exact probability mass within ``±ref_scale`` of ``mu``.
    Supports ``torch.Tensor``, ``numpy.ndarray``, and Python floats.
    """
    r = float(ref_scale)
    lo = float(eps)
    if not (math.isfinite(r) and r > 0.0):
        raise ValueError(f"ref_scale must be finite and > 0, got {ref_scale}")
    if not (math.isfinite(lo) and lo > 0.0):
        raise ValueError(f"eps must be finite and > 0, got {eps}")

    if torch is not None and torch.is_tensor(scale):
        b = scale.float().clamp(min=lo)
        return (-torch.expm1(-r / b)).clamp(0.0, 1.0)
    if isinstance(scale, np.ndarray):
        b = np.maximum(np.asarray(scale, dtype=np.float64), lo)
        return np.clip(-np.expm1(-r / b), 0.0, 1.0)
    b_f = max(float(scale), lo)
    return float(min(1.0, max(0.0, -math.expm1(-r / b_f))))


def split_lead_head(
    raw: Any,
    *,
    eps: float = LAPLACE_MIN_SCALE,
    max_scale: float = LAPLACE_MAX_SCALE,
) -> tuple[Any, Any, Any]:
    """Split ``(..., LEAD_HEAD_DIM)`` raw linear output into ``(prob, mu, scale)``.

    Returns:
      - ``prob``: ``(..., LEAD_K)`` in ``(0, 1)`` via sigmoid.
      - ``mu``: ``(..., LEAD_K, LEAD_FEAT)`` predicted ``(x_m, y_m, v_mps, a_mps2)``.
      - ``scale``: ``(..., LEAD_K, LEAD_FEAT)`` positive Laplace scale ``b``.
    """
    if torch is None:
        raise ImportError("PyTorch is not installed")
    prefix = raw.shape[:-1]
    view = raw.reshape(*prefix, LEAD_K, 1 + 2 * LEAD_FEAT)
    prob = torch.sigmoid(view[..., 0])
    mu = view[..., 1 : 1 + LEAD_FEAT]
    raw_scale = view[..., 1 + LEAD_FEAT :]
    scale = laplace_scale(raw_scale, eps=eps, max_scale=max_scale)
    return prob, mu, scale


def lead_forecast_loss(
    lead_prob: Any,
    lead_mu: Any,
    lead_scale: Any,
    target_valid: Any,
    target_values: Any,
    *,
    target_mask: Any = None,
    prob_weight: float = 1.0,
    use_laplace: bool = True,
    eps: float = LAPLACE_MIN_SCALE,
    max_scale: float = LAPLACE_MAX_SCALE,
) -> dict[str, Any]:
    """Masked BCE + Laplace NLL (or smooth-L1) for the 8-cam lead-vehicle forecast head.

    - ``target_mask`` (optional, shape ``(..., LEAD_K)`` or broadcastable): marks
      labelled horizons (0 on short clip tails -> neither BCE nor regression).
    - ``target_valid`` (shape ``(..., LEAD_K)``): 1 when a lead vehicle is
      present at that horizon, 0 when no lead is present (trains BCE toward 0,
      masks out continuous regression).
    - ``target_values`` (shape ``(..., LEAD_K, LEAD_FEAT)``): ``(x_m, y_m, v_mps, a_mps2)``.
    """
    if torch is None:
        raise ImportError("PyTorch is not installed")
    device = lead_mu.device
    prob_f = lead_prob.to(device=device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    mu_f = lead_mu.to(device=device, dtype=torch.float32)
    tgt_v = target_valid.to(device=device, dtype=torch.float32)
    tgt_y = target_values.to(device=device, dtype=torch.float32)

    valid_ok = torch.isfinite(tgt_v)
    if target_mask is not None:
        m = target_mask.to(device=device, dtype=torch.float32)
        if m.ndim == tgt_y.ndim and m.shape[-1] == LEAD_FEAT:
            horizon_mask = (m > 0.5).any(dim=-1) & valid_ok
            reg_base_mask = m > 0.5
        else:
            horizon_mask = (m > 0.5) & valid_ok
            reg_base_mask = horizon_mask.unsqueeze(-1).expand_as(mu_f)
    else:
        horizon_mask = valid_ok
        reg_base_mask = horizon_mask.unsqueeze(-1).expand_as(mu_f)

    safe_valid = torch.where(horizon_mask, tgt_v.clamp(0.0, 1.0), torch.zeros_like(tgt_v))
    bce_per = _F.binary_cross_entropy(prob_f, safe_valid, reduction="none")
    bce_masked = torch.where(horizon_mask, bce_per, torch.zeros_like(bce_per))
    bce_term = bce_masked.sum() / horizon_mask.to(dtype=torch.float32).sum().clamp(min=1.0)

    lead_on = (horizon_mask & (safe_valid > 0.5)).unsqueeze(-1).expand_as(mu_f)
    reg_mask = reg_base_mask & lead_on & torch.isfinite(tgt_y)

    if use_laplace and lead_scale is not None:
        reg_term = laplace_nll(
            mu_f,
            lead_scale,
            tgt_y,
            mask=reg_mask.to(dtype=torch.float32),
            eps=eps,
            max_scale=max_scale,
            scale_is_positive=True,
            reduction="mean",
        )
    else:
        safe_y = torch.where(reg_mask, tgt_y, torch.zeros_like(tgt_y))
        per = _F.smooth_l1_loss(mu_f, safe_y, reduction="none")
        per_m = torch.where(reg_mask, per, torch.zeros_like(per))
        reg_term = per_m.sum() / reg_mask.to(dtype=torch.float32).sum().clamp(min=1.0)

    total = float(prob_weight) * bce_term + reg_term
    return {"lead_prob": bce_term, "lead_reg": reg_term, "total": total}


def _row_clip_key(row: dict[str, Any]) -> tuple[str, str]:
    """Identify which recording clip/session a row belongs to so overlapping ``t`` never mixes.

    Only session-level keys are used. ``segment`` is deliberately excluded: it is a
    map-segment label that changes inside one continuous recording.
    """
    from pathlib import Path as _Path

    root = str(row.get("source_root") or row.get("clip_root") or row.get("root") or "")
    sess = str(
        row.get("session")
        or row.get("session_id")
        or row.get("clip")
        or row.get("clip_id")
        or row.get("run")
        or ""
    )
    if not root and not sess:
        for path_key in ("strip", "frame", "image", "path", "state_path"):
            val = row.get(path_key)
            if isinstance(val, str) and val:
                root = str(_Path(val).parent)
                break
    return (root, sess)


def _extract_item_vid(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    # ``name`` is excluded: it holds reusable slot names such as ``gvd_traffic_N``.
    for key in ("id", "vid", "track_id", "vehicle_id"):
        val = item.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return None


def _kept_traffic_items(row: dict[str, Any], traffic: list[Any]) -> list[Any]:
    """Raw traffic items that ``vehicle_labels._boxes`` keeps, in packed-slot order.

    Mirrors the skip rules of ``_boxes`` (non-dict, bad ``pos``, failed ego transform,
    bad ``dir``/``vel``, cap at ``N_OBJECTS``) so each packed box stays paired with the
    raw item it came from even when an earlier item was skipped.
    """
    from python.collect.signal_labels import world_to_ego
    from python.train.scene_net import N_OBJECTS
    from python.train.vehicle_labels import _ego_pose, _pair, _speed, _yaw

    ego_pos, ego_dir = _ego_pose(row)
    kept: list[Any] = []
    for item in traffic:
        if len(kept) >= N_OBJECTS:
            break
        if not isinstance(item, dict):
            continue
        pos = _pair(item.get("pos"))
        if pos is None:
            continue
        xy = world_to_ego(pos, ego_pos, ego_dir)
        yaw = _yaw(item.get("dir"), ego_pos, ego_dir)
        speed = _speed(item.get("vel"))
        if xy is None or yaw is None or speed is None:
            continue
        kept.append(item)
    return kept


def _kept_tech_items(value: Any) -> list[Any]:
    """Raw ``tech.objects``/``tracks`` items that ``scene_net._object_matrix`` keeps, in slot order."""
    from python.train.scene_net import N_OBJECTS, OBJECT_CLASSES, OBJECT_FEAT, _class_index

    if value is None:
        return []
    try:
        candidate = np.asarray(value, dtype=np.float64)
        if (
            candidate.ndim == 2
            and candidate.shape[1] >= OBJECT_FEAT
            and np.issubdtype(np.asarray(value).dtype, np.number)
        ):
            return [None] * min(N_OBJECTS, candidate.shape[0])
    except (TypeError, ValueError):
        pass
    kept: list[Any] = []
    for obj in value or []:
        if len(kept) >= N_OBJECTS:
            break
        if not isinstance(obj, dict):
            continue
        if _class_index(obj.get("cls", obj.get("class", "vehicle")), OBJECT_CLASSES) is None:
            continue
        kept.append(obj)
    return kept


def _row_lead_state(
    row: dict[str, Any],
    *,
    lane_half_width_m: float = 2.5,
    min_forward_m: float = 0.5,
) -> tuple[str, tuple[float, float, float, str | None] | None] | None:
    """Extract closest in-lane lead vehicle ``(x_m, y_m, speed_mps, vid)`` from one state row.

    Returns ``None`` when the row has no probed traffic/object data (e.g. off-tick
    ``traffic: null``), ``("clear", None)`` when probed with no in-lane lead, or
    ``("lead", (x, y, speed, vid))`` for the closest ahead vehicle in ego frame
    (``+x`` right, ``+y`` forward). ``vid`` comes from the raw item that produced the
    packed box (paired by replaying the packer's skip rules), never from a raw index.
    """
    from collections.abc import Mapping

    from python.train.scene_net import labels_from_tech
    from python.train.vehicle_labels import traffic_object_labels

    tech = row.get("tech") if isinstance(row.get("tech"), Mapping) else row
    has_traffic = "traffic" in row or (isinstance(tech, Mapping) and "traffic" in tech)
    kept_items: list[Any] | None = None
    if has_traffic:
        raw_t = row.get("traffic") if "traffic" in row else tech.get("traffic")
        if not isinstance(raw_t, list):
            return None
        packed = traffic_object_labels(row)
        objs = packed.get("objects")
        valid = packed.get("object_valid")
        kept_items = _kept_traffic_items(row, raw_t)
    elif isinstance(tech, Mapping) and ("objects" in tech or "tracks" in tech):
        packed = labels_from_tech(tech)
        objs = packed.get("objects")
        valid = packed.get("object_valid")
        raw_o = tech.get("objects", tech.get("tracks"))
        if isinstance(raw_o, list):
            kept_items = _kept_tech_items(raw_o)
    else:
        return None
    if objs is None or valid is None:
        return None

    best: tuple[float, float, float, str | None] | None = None
    best_y = float("inf")
    for k in range(len(valid)):
        if float(valid[k]) <= 0.5:
            continue
        x = float(objs[k, 0])
        y = float(objs[k, 1])
        spd = float(objs[k, 5])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if y <= float(min_forward_m) or abs(x) > float(lane_half_width_m):
            continue
        if y < best_y:
            best_y = y
            vid = _extract_item_vid(kept_items[k]) if (kept_items is not None and k < len(kept_items)) else None
            best = (x, y, spd if math.isfinite(spd) else math.nan, vid)
    if best is None:
        return ("clear", None)
    return ("lead", best)


def attach_lead_targets(
    state_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    lane_half_width_m: float = 2.5,
    min_forward_m: float = 0.5,
    max_dt_s: float = 0.5,
    max_accel_mps2: float = 12.0,
) -> dict[str, int]:
    """Attach multi-horizon ``lead_valid``, ``lead_values``, ``lead_mask`` to training rows.

    Reads ego-frame vehicles from ``state_rows`` (supporting both 2 Hz ``traffic``
    probes and ``tech.objects``) at ``t + dt`` for each horizon in
    ``LEAD_HORIZONS_S`` (0, 2, 4, 6, 8, 10 s).
    - Observed no-lead horizons get ``lead_valid[h] = 0.0`` and ``lead_mask[h, :] = 1.0``
      so presence BCE trains on negative examples while regression stays masked out.
    - Unobserved / tail horizons stay ``NaN`` in ``lead_valid`` and ``0.0`` in ``lead_mask``.
    - Acceleration ``a_mps2`` requires same-vehicle continuity (matching vehicle id when
      present, bounded lateral/longitudinal jump, and ``|a| <= max_accel_mps2``).
    """
    by_clip: dict[tuple[str, str], list[tuple[float, str, tuple[float, float, float, str | None] | None]]] = {}
    for srow in state_rows:
        t_raw = srow.get("t")
        try:
            t_val = float(t_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t_val):
            continue
        state = _row_lead_state(
            srow,
            lane_half_width_m=lane_half_width_m,
            min_forward_m=min_forward_m,
        )
        if state is None:
            continue
        clip_key = _row_clip_key(srow)
        by_clip.setdefault(clip_key, []).append((t_val, state[0], state[1]))

    clip_index: dict[
        tuple[str, str],
        tuple[np.ndarray, list[tuple[float, str, tuple[float, float, float, str | None] | None]]],
    ] = {}
    for clip_key, entries in by_clip.items():
        entries.sort(key=lambda item: item[0])
        clip_index[clip_key] = (np.asarray([e[0] for e in entries], dtype=np.float64), entries)

    valid_horizons = 0
    positive_horizons = 0
    for row in rows:
        lead_valid = np.full((LEAD_K,), np.nan, dtype=np.float32)
        lead_values = np.zeros((LEAD_K, LEAD_FEAT), dtype=np.float32)
        lead_mask = np.zeros((LEAD_K, LEAD_FEAT), dtype=np.float32)

        t_raw = row.get("t")
        try:
            t0 = float(t_raw)
        except (TypeError, ValueError):
            t0 = math.nan
        clip_key = _row_clip_key(row)
        indexed = clip_index.get(clip_key)

        if math.isfinite(t0) and indexed is not None:
            t_arr, entries = indexed
            n_entries = len(entries)
            for h, dt_h in enumerate(LEAD_HORIZONS_S):
                target_t = t0 + float(dt_h)
                pos = int(np.searchsorted(t_arr, target_t))
                best_idx = -1
                best_err = float(max_dt_s) + 1e-9
                for cand in (pos - 1, pos):
                    if 0 <= cand < n_entries:
                        err = abs(float(t_arr[cand]) - target_t)
                        if err <= best_err:
                            best_err = err
                            best_idx = cand
                if best_idx < 0:
                    continue
                t_hit, kind, vals = entries[best_idx]
                valid_horizons += 1
                if kind == "clear" or vals is None:
                    # Observed negative horizon: train presence BCE toward 0;
                    # regression stays masked out inside lead_forecast_loss because lead_valid == 0.
                    lead_valid[h] = 0.0
                    lead_mask[h, :] = 1.0
                    continue
                x, y, spd, vid_hit = vals
                lead_valid[h] = 1.0
                positive_horizons += 1
                lead_values[h, 0] = x
                lead_mask[h, 0] = 1.0
                lead_values[h, 1] = y
                lead_mask[h, 1] = 1.0
                if math.isfinite(spd):
                    lead_values[h, 2] = spd
                    lead_mask[h, 2] = 1.0
                    # Estimate longitudinal acceleration only when adjacent sample is the same vehicle.
                    for step in (1, -1):
                        j = best_idx + step
                        if 0 <= j < n_entries and entries[j][1] == "lead" and entries[j][2] is not None:
                            dt_v = float(entries[j][0]) - float(t_hit)
                            x_adj, y_adj, v_adj, vid_adj = entries[j][2]
                            if not (0.1 <= abs(dt_v) <= 2.5 and math.isfinite(v_adj)):
                                continue
                            if vid_hit is not None and vid_adj is not None and vid_adj != vid_hit:
                                continue
                            if abs(x_adj - x) > 1.5 or abs(y_adj - y) > (2.0 + 15.0 * abs(dt_v)):
                                continue
                            accel = (v_adj - spd) / dt_v
                            if abs(accel) <= float(max_accel_mps2):
                                lead_values[h, 3] = accel
                                lead_mask[h, 3] = 1.0
                                break

        row["lead_valid"] = lead_valid
        row["lead_values"] = lead_values
        row["lead_mask"] = lead_mask

    return {
        "rows": len(rows),
        "valid_horizons": valid_horizons,
        "positive_horizons": positive_horizons,
    }
