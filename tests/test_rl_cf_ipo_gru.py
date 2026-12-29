"""Comprehensive tests for Breakthrough P5 GVD-CF-IPO-GRU RL stack upgrades.

Covers all 8 gaps / 6 acceptance criteria:
  1. 'critical' severity + all 39 taxonomy labels flowing cleanly end-to-end.
  2. Causal pre-mistake window [t_event - 2.0s, t_event + 0.5s] + Gaussian credit + zero future leakage.
  3. Temporal GRU 3.0s burn-in (no_grad + detach) + active TBPTT (reset_mask, chunk detach, determinism).
  4. GVD-CF-IPO-GRU loss: bounded severity advantage, IPO quadratic margin saturation,
     DPOP positive-likelihood clamp, EMA reference trust-region anchor,
     inter-step temporal steering-jerk regularizer, multi-step plan-head supervision,
     and lead-car safety loss wiring.
  5. 39-label stratified prioritized replay wiring (35% seed / 45% offline_cf / 20% sim_rewind,
     p_k ~ n_k^-0.6, severity weights {0.25, 1.0, 2.0, 4.0}, include_sim_rewind=True default,
     priority updates, no empty-bucket crash).
  6. GTX 1080 Ti FP32 VRAM tiers (Tier A burst <= 1.5 GB, Tier B offline_full + grad_checkpoint <= 6.5 GB,
     co_resident <= 4.0 GB, Pascal SM 6.1 FP32-only guard), strict allow_nan=False JSON,
     and import python.rl isolation.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _make_clip_rows(n: int = 300, dt: float = 0.1, speed: float = 12.0, drift_at: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        t = round(i * dt, 4)
        x = speed * t
        lat = 0.0 if i < drift_at else min(1.2, 0.08 * (i - drift_at))
        rows.append(
            {
                "frame": i,
                "t": t,
                "sim_t": t,
                "pos": [x, -lat, 0.0],
                "x": x,
                "y": -lat,
                "z": 0.0,
                "yaw": 0.0,
                "yaw_rad": 0.0,
                "yaw_rate": 0.0,
                "speed_mps": speed,
                "vx": speed,
                "vy": 0.0,
                "steer": 0.0,
                "throttle": 0.25,
                "brake": 0.0,
                "damage": 0.0,
                "lane_offset_m": lat,
                "lane_width_m": 3.6,
                "lane_gt": [lat, lat, lat, lat, 0.0, 3.6, 1.0],
                "lane_valid": True,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. 'critical' severity + all 39 taxonomy labels
# ---------------------------------------------------------------------------

def test_critical_severity_and_all_39_taxonomy_labels() -> None:
    from python.rl.hindsight_relabeler import (
        VALID_SEVERITIES,
        FlaggedSegment,
        RelabelConfig,
        RelabeledSegment,
        relabel_segment,
    )
    from python.rl.label_taxonomy import ALL_LABELS, get_label_spec

    assert len(ALL_LABELS) == 39
    assert "critical" in VALID_SEVERITIES
    assert set(VALID_SEVERITIES) == {"non_ideal", "bad", "critical"}

    rows = _make_clip_rows(n=300, dt=0.1, drift_at=200)
    cfg = RelabelConfig(min_context_s=15.0)

    crit_count = 0
    for idx, label_name in enumerate(ALL_LABELS):
        spec = get_label_spec(label_name)
        seg = FlaggedSegment(
            event_id=f"ev_{idx}_{label_name}",
            severity=spec.default_severity,
            reason=label_name,
            t_event=20.0,
            clip_id="clip_39",
        )
        rel = relabel_segment(seg, rows, config=cfg)
        assert isinstance(rel, RelabeledSegment)
        assert rel.severity == spec.default_severity
        assert rel.reason == label_name
        if spec.default_severity == "critical":
            crit_count += 1
            assert rel.needs_sim_rewind is True
            assert "critical_severity" in rel.sim_rewind_reasons
        # Strict JSON serialization with allow_nan=False
        d = rel.to_dict()
        raw_json = json.dumps(d, allow_nan=False)
        parsed = RelabeledSegment.from_dict(json.loads(raw_json))
        assert parsed.severity == spec.default_severity
        assert parsed.event_id == seg.event_id

    assert crit_count == 11

    # Invalid severities must still raise ValueError
    for bad_sev in ("clean", "good", "", "CRITICAL", "fatal"):
        with pytest.raises(ValueError):
            FlaggedSegment(event_id="ev_bad", severity=bad_sev, reason="off_road_left", t_event=20.0)


# ---------------------------------------------------------------------------
# 2. Causal pre-mistake window relabeling & Gaussian credit
# ---------------------------------------------------------------------------

def test_causal_pre_mistake_window_bounds_and_no_future_leakage() -> None:
    from python.rl.hindsight_relabeler import (
        FlaggedSegment,
        RelabelConfig,
        compute_causal_credit_weights,
        extract_causal_window_indices,
        relabel_segment,
    )

    sim_t = np.round(np.arange(0, 300) * 0.1, 4)
    t_event = 20.0

    # Strict causal mask: [t_event - 2.0, t_event + 0.5]
    mask, weights = compute_causal_credit_weights(
        sim_t, t_event, lookback_s=2.0, post_event_s=0.5, peak_offset_s=1.0, sigma_s=0.6
    )
    assert mask.shape == sim_t.shape
    assert weights.shape == sim_t.shape
    # Zero future leakage strictly after t_event + 0.5
    assert np.all(weights[sim_t > t_event + 0.5 + 1e-9] == 0.0)
    assert np.all(weights[sim_t < t_event - 2.0 - 1e-9] == 0.0)
    assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-6)
    # Peak must be at t_event - 1.0 = 19.0s (index 190)
    peak_idx = int(np.argmax(weights))
    assert abs(float(sim_t[peak_idx]) - 19.0) < 1e-6

    # Zero post_event_s -> strictly causal t <= t_event
    mask0, weights0 = compute_causal_credit_weights(
        sim_t, t_event, lookback_s=2.0, post_event_s=0.0, peak_offset_s=1.0, sigma_s=0.6
    )
    assert np.all(weights0[sim_t > t_event + 1e-9] == 0.0)
    assert float(np.sum(weights0)) == pytest.approx(1.0, abs=1e-6)

    # Non-finite timestamp guard: NaN / Inf timestamps get 0 weight, never poison sum
    sim_t_nan = sim_t.copy()
    sim_t_nan[195] = float("nan")
    sim_t_nan[196] = float("inf")
    _, w_nan = compute_causal_credit_weights(sim_t_nan, t_event)
    assert np.all(np.isfinite(w_nan))
    assert w_nan[195] == 0.0 and w_nan[196] == 0.0
    assert float(np.sum(w_nan)) == pytest.approx(1.0, abs=1e-6)

    # Burn-in [15.0, 18.0) and active [18.0, 20.5]
    burn_idx, act_idx, act_w = extract_causal_window_indices(
        sim_t, anchor_idx=200, lookback_s=2.0, post_event_s=0.5, burn_in_s=3.0
    )
    assert len(burn_idx) == 30  # 3.0s @ 10Hz
    assert len(act_idx) == 26   # 2.5s inclusive @ 10Hz
    assert burn_idx[-1] < act_idx[0]
    assert abs(float(np.sum(act_w)) - 1.0) < 1e-6

    # End-to-end relabel_segment populates causal window fields + strict JSON
    rows = _make_clip_rows(n=300, dt=0.1, drift_at=200)
    cfg = RelabelConfig(min_context_s=15.0, lookback_s=2.0, post_event_s=0.5, burn_in_s=3.0)
    seg = FlaggedSegment(event_id="ev_win", severity="bad", reason="lane_drift_left", t_event=20.0)
    rel = relabel_segment(seg, rows, config=cfg)
    assert rel.causal_window_start_s == pytest.approx(18.0, abs=1e-4)
    assert rel.causal_window_end_s == pytest.approx(20.5, abs=1e-4)
    assert rel.burn_in_start_s == pytest.approx(15.0, abs=1e-4)
    assert len(rel.burn_in_frame_indices) == 30
    assert len(rel.active_frame_indices) == 26
    assert len(rel.causal_credit_weights) == 26
    assert abs(sum(rel.causal_credit_weights) - 1.0) < 1e-6
    json.dumps(rel.to_dict(), allow_nan=False)

    # Invalid window config must raise ValueError
    with pytest.raises(ValueError):
        RelabelConfig(lookback_s=-0.5)
    with pytest.raises(ValueError):
        RelabelConfig(post_event_s=-0.1)
    with pytest.raises(ValueError):
        RelabelConfig(burn_in_s=-1.0)
    with pytest.raises(ValueError):
        RelabelConfig(credit_sigma_s=0.0)


# ---------------------------------------------------------------------------
# 3. Temporal GRU 3s burn-in + TBPTT
# ---------------------------------------------------------------------------

def test_gru_burnin_tbptt_detachment_reset_mask_and_determinism() -> None:
    import torch
    from python.rl.dpo_trainer import rollout_gru_burnin_tbptt
    from python.train.scene_net import SceneNet

    torch.manual_seed(7)
    net = SceneNet(plan_head=True).eval()
    B, T_burn, T_act = 2, 4, 6
    H, W = net.canvas_h, net.canvas_w

    burn_strips = torch.randn(B, T_burn, 3, H, W, requires_grad=True)
    act_strips = torch.randn(B, T_act, 3, H, W, requires_grad=True)
    burn_dts = torch.full((B, T_burn), 0.1)
    act_dts = torch.full((B, T_act), 0.1)

    # Warmed hidden state must differ from cold-start (no burn-in)
    p_traj_warm, p_act_warm, end_warm = rollout_gru_burnin_tbptt(
        net,
        burn_in_strips=burn_strips,
        active_strips=act_strips,
        burn_in_dts=burn_dts,
        active_dts=act_dts,
        tbptt_chunk_frames=3,
    )
    assert p_traj_warm.shape == (B, T_act, net.plan_steps, 4)
    assert p_act_warm.shape == (B, T_act, 2)

    # Zero gradient leak into burn-in frames, non-zero gradient on active frames
    loss = p_traj_warm.pow(2).mean() + p_act_warm.pow(2).mean()
    loss.backward()
    assert burn_strips.grad is None, "burn-in frames must run under no_grad with detached hidden state"

    # Verify burn-in actually executes under torch.no_grad() (no autograd graph built during burn-in)
    grad_flags: list[bool] = []
    orig_fw = net.forward_window
    def _spy_fw(*args: Any, **kwargs: Any) -> Any:
        grad_flags.append(bool(torch.is_grad_enabled()))
        return orig_fw(*args, **kwargs)
    net.forward_window = _spy_fw  # type: ignore[assignment]
    try:
        rollout_gru_burnin_tbptt(
            net,
            burn_in_strips=burn_strips.detach(),
            active_strips=act_strips.detach(),
            burn_in_dts=burn_dts,
            active_dts=act_dts,
            tbptt_chunk_frames=3,
        )
    finally:
        net.forward_window = orig_fw  # type: ignore[assignment]
    assert grad_flags == [False, True, True], f"expected [False(burn-in), True, True], got {grad_flags}"
    assert act_strips.grad is not None and float(act_strips.grad.abs().sum().item()) > 0.0

    # Determinism check
    p_traj_warm2, p_act_warm2, _ = rollout_gru_burnin_tbptt(
        net,
        burn_in_strips=burn_strips.detach(),
        active_strips=act_strips.detach(),
        burn_in_dts=burn_dts,
        active_dts=act_dts,
        tbptt_chunk_frames=3,
    )
    assert torch.allclose(p_traj_warm.detach(), p_traj_warm2.detach(), atol=1e-6)
    assert torch.allclose(p_act_warm.detach(), p_act_warm2.detach(), atol=1e-6)

    # reset_mask zeroes burned-in state for masked batch item so it matches cold-start
    p_traj_cold, p_act_cold, _ = rollout_gru_burnin_tbptt(
        net,
        burn_in_strips=None,
        active_strips=act_strips.detach(),
        burn_in_dts=None,
        active_dts=act_dts,
    )
    assert not torch.allclose(p_traj_warm.detach(), p_traj_cold.detach(), atol=1e-5)

    reset_mask = torch.tensor([True, False], dtype=torch.bool)
    p_traj_rst, p_act_rst, _ = rollout_gru_burnin_tbptt(
        net,
        burn_in_strips=burn_strips.detach(),
        active_strips=act_strips.detach(),
        burn_in_dts=burn_dts,
        active_dts=act_dts,
        reset_mask=reset_mask,
    )
    # Batch 0 was reset -> matches cold-start; Batch 1 kept burn-in -> matches warm
    assert torch.allclose(p_traj_rst[0], p_traj_cold[0], atol=1e-5)
    assert torch.allclose(p_traj_rst[1], p_traj_warm.detach()[1], atol=1e-5)

    # TBPTT chunk boundary detachment: loss on chunk 2 only must NOT backprop into chunk 1
    act_chunks = torch.randn(B, 4, 3, H, W, requires_grad=True)
    p_traj_c, _, _ = rollout_gru_burnin_tbptt(
        net,
        burn_in_strips=None,
        active_strips=act_chunks,
        burn_in_dts=None,
        active_dts=torch.full((B, 4), 0.1),
        tbptt_chunk_frames=2,
    )
    p_traj_c[:, 2:, :, :].pow(2).mean().backward()
    assert act_chunks.grad is not None
    assert float(act_chunks.grad[:, :2].abs().sum().item()) == 0.0
    assert float(act_chunks.grad[:, 2:].abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 4. GVD-CF-IPO-GRU Loss + EMA Anchor + Temporal Jerk Regularizer
# ---------------------------------------------------------------------------

def test_cf_ipo_dpop_ema_jerk_math_and_nan_guards() -> None:
    import torch
    from python.rl.dpo_trainer import compute_cf_ipo_gru_loss, ema_update_reference
    from python.rl.safety_weighted_loss import temporal_action_jerk_loss
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS

    B, T = 2, 5
    chosen_t = torch.zeros((B, T, PLAN_STEPS, PLAN_FEAT), dtype=torch.float32)
    chosen_m = torch.ones((B, T, PLAN_STEPS), dtype=torch.float32)
    chosen_a = torch.zeros((B, T, 2), dtype=torch.float32)
    chosen_av = torch.ones((B, T, 2), dtype=torch.float32)

    rej_t = torch.full((B, T, PLAN_STEPS, PLAN_FEAT), 2.5, dtype=torch.float32)
    rej_m = torch.ones((B, T, PLAN_STEPS), dtype=torch.float32)
    rej_a = torch.full((B, T, 2), 2.5, dtype=torch.float32)
    rej_av = torch.ones((B, T, 2), dtype=torch.float32)

    ref_t = torch.full((B, T, PLAN_STEPS, PLAN_FEAT), 1.0, dtype=torch.float32)
    ref_a = torch.full((B, T, 2), 1.0, dtype=torch.float32)

    # Prediction at chosen vs degraded beyond ref -> DPOP activates only when E_pi(y_w) > E_ref(y_w)
    pred_good_t = chosen_t.clone().requires_grad_(True)
    pred_good_a = chosen_a.clone().requires_grad_(True)
    out_good = compute_cf_ipo_gru_loss(
        pred_traj=pred_good_t,
        pred_action=pred_good_a,
        chosen_traj=chosen_t,
        chosen_mask=chosen_m,
        chosen_action=chosen_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([1.0, 1.0]),
        ref_traj=ref_t,
        ref_action=ref_a,
        severity_weights=torch.tensor([1.0, 4.0]),
    )
    assert float(out_good["dpop_loss"].item()) == 0.0
    assert float(out_good["jerk_loss"].item()) == 0.0
    assert torch.isfinite(out_good["loss"])

    pred_worse_t = torch.full((B, T, PLAN_STEPS, PLAN_FEAT), 2.0, requires_grad=True)
    pred_worse_a = torch.full((B, T, 2), 2.0, requires_grad=True)
    out_worse = compute_cf_ipo_gru_loss(
        pred_traj=pred_worse_t,
        pred_action=pred_worse_a,
        chosen_traj=chosen_t,
        chosen_mask=chosen_m,
        chosen_action=chosen_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([1.0, 1.0]),
        ref_traj=ref_t,
        ref_action=ref_a,
        severity_weights=torch.tensor([1.0, 4.0]),
    )
    assert float(out_worse["dpop_loss"].item()) > 0.0
    assert float(out_worse["loss"].item()) > float(out_good["loss"].item())

    # IPO quadratic margin has minimum at margin == ipo_target_margin
    out_ipo_hit = compute_cf_ipo_gru_loss(
        pred_traj=chosen_t.clone(),
        pred_action=chosen_a.clone(),
        chosen_traj=chosen_t,
        chosen_mask=chosen_m,
        chosen_action=chosen_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([1.0, 1.0]),
        ref_traj=ref_t,
        ref_action=ref_a,
        ipo_target_margin=float(out_good["dpo_margin"].item()),
    )
    assert float(out_ipo_hit["ipo_loss"].item()) < 1e-6

    # Temporal action jerk regularizer monotonicity & NaN guard
    smooth_a = torch.zeros((2, 6, 2), dtype=torch.float32)
    mild_a = torch.linspace(0.0, 0.5, 6).view(1, 6, 1).expand(2, 6, 2).clone()
    chatter_a = torch.tensor([0.0, 1.0, -1.0, 1.0, -1.0, 1.0]).view(1, 6, 1).expand(2, 6, 2).clone()
    j_smooth = float(temporal_action_jerk_loss(smooth_a).item())
    j_mild = float(temporal_action_jerk_loss(mild_a).item())
    j_chatter = float(temporal_action_jerk_loss(chatter_a).item())
    assert j_smooth == 0.0
    assert j_mild > j_smooth
    assert j_chatter > j_mild * 10.0
    # Exact analytical check: linear ramp has du=0.1, d2u=0 -> kills M06 (drop velocity)
    assert j_mild == pytest.approx(0.08 * (0.1 ** 2), abs=1e-6)
    # Exact analytical check: [0, 1, 0, 1] has du=+-1, d2u=+-2 -> kills M05 (drop second diff)
    alt_a = torch.tensor([0.0, 1.0, 0.0, 1.0]).view(1, 4, 1)
    assert float(temporal_action_jerk_loss(alt_a, velocity_weight=0.08, jerk_weight=0.06).item()) == pytest.approx(
        0.08 * 1.0 + 0.06 * 4.0, abs=1e-6
    )

    chatter_nan = chatter_a.clone()
    chatter_nan[0, 2, 0] = float("nan")
    assert torch.isfinite(temporal_action_jerk_loss(chatter_nan))

    # NaN in chosen/rejected targets must never produce NaN loss
    chosen_t_nan = chosen_t.clone()
    chosen_t_nan[0, 0, 0, 0] = float("nan")
    out_nan = compute_cf_ipo_gru_loss(
        pred_traj=pred_good_t.detach().clone().requires_grad_(True),
        pred_action=pred_good_a.detach().clone().requires_grad_(True),
        chosen_traj=chosen_t_nan,
        chosen_mask=chosen_m,
        chosen_action=chosen_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([1.0, 1.0]),
        ref_traj=ref_t,
        ref_action=ref_a,
    )
    assert torch.isfinite(out_nan["loss"])
    out_nan["loss"].backward()

    # EMA reference update exact formula & stability
    pol = torch.nn.Linear(4, 2)
    ref = torch.nn.Linear(4, 2)
    with torch.no_grad():
        pol.weight.fill_(2.0)
        pol.bias.fill_(1.0)
        ref.weight.fill_(0.0)
        ref.bias.fill_(0.0)
    ema_update_reference(ref, pol, decay=0.985)
    assert torch.allclose(ref.weight, torch.full_like(ref.weight, 0.03), atol=1e-6)
    assert torch.allclose(ref.bias, torch.full_like(ref.bias, 0.015), atol=1e-6)
    with pytest.raises(ValueError):
        ema_update_reference(ref, pol, decay=1.5)


# ---------------------------------------------------------------------------
# 5. 39-Label Stratified Replay Wiring
# ---------------------------------------------------------------------------

def test_stratified_39_label_replay_wiring_and_no_empty_bucket_crash() -> None:
    from python.rl.dpo_trainer import DPOTrainerConfig, StratifiedRLSampler
    from python.rl.label_taxonomy import ALL_LABELS, get_label_spec

    # include_sim_rewind defaults to True
    cfg = DPOTrainerConfig()
    assert cfg.include_sim_rewind is True
    assert cfg.seed_ratio == pytest.approx(0.35)
    assert cfg.offline_cf_ratio == pytest.approx(0.45)
    assert cfg.sim_rewind_ratio == pytest.approx(0.20)
    assert cfg.label_balance_alpha == pytest.approx(0.6)
    assert cfg.severity_weights == {"good": 0.25, "non_ideal": 1.0, "bad": 2.0, "critical": 4.0}

    # Build records spanning all 39 taxonomy labels + seed + sim_rewind, heavily skewed
    items: list[dict[str, Any]] = []
    idx = 0
    # 20 seed records
    for i in range(20):
        items.append({"item_id": f"seed_{i}", "source": "seed", "severity": "good", "label": "clean", "is_pair": False, "margin_gap": 0.2})
        idx += 1
    # Common label 'lane_drift_left': 40 offline_cf items
    for i in range(40):
        items.append({"item_id": f"common_{i}", "source": "offline_cf", "severity": "non_ideal", "label": "lane_drift_left", "is_pair": True, "margin_gap": 0.5})
        idx += 1
    # Rare labels: 1 item for each of the remaining 38 taxonomy labels (critical -> sim_rewind)
    for lbl in ALL_LABELS:
        if lbl == "lane_drift_left":
            continue
        spec = get_label_spec(lbl)
        src = "sim_rewind" if spec.default_severity == "critical" else "offline_cf"
        items.append({
            "item_id": f"lbl_{lbl}",
            "source": src,
            "severity": spec.default_severity,
            "label": lbl,
            "is_pair": True,
            "margin_gap": 0.5,
        })

    sampler = StratifiedRLSampler(
        items,
        seed_ratio=0.35,
        offline_cf_ratio=0.45,
        sim_rewind_ratio=0.20,
        label_balance_alpha=0.6,
        severity_weights=cfg.severity_weights,
        seed=42,
    )

    counts_src = {"seed": 0, "offline_cf": 0, "sim_rewind": 0}
    rare_crit_hits = 0
    common_hits = 0
    for _ in range(100):
        batch = sampler.sample_batch(20)
        assert len(batch) == 20
        for rec in batch:
            counts_src[rec["source"]] += 1
            if rec["label"] == "lane_drift_left":
                common_hits += 1
            elif rec["severity"] == "critical":
                rare_crit_hits += 1
        # Update priorities cleanly
        sampler.update_priorities([r["item_id"] for r in batch], [0.8] * len(batch))

    total = sum(counts_src.values())
    assert abs(counts_src["seed"] / total - 0.35) < 0.06
    assert abs(counts_src["offline_cf"] / total - 0.45) < 0.06
    assert abs(counts_src["sim_rewind"] / total - 0.20) < 0.06
    # Rare criticals must get substantial lift per-item over common non_ideal
    assert rare_crit_hits > 0
    assert (rare_crit_hits / 11.0) > (common_hits / 40.0) * 3.0

    # Empty-bucket resilience: seed-only or offline_cf-only must never crash
    seed_only = StratifiedRLSampler(items[:5], seed=1)
    assert len(seed_only.sample_batch(4)) == 4
    cf_only = StratifiedRLSampler([items[25], items[26]], seed=2)
    assert len(cf_only.sample_batch(4)) == 4


# ---------------------------------------------------------------------------
# 6. GTX 1080 Ti FP32 VRAM Tiers, Pascal Guard & Import Isolation
# ---------------------------------------------------------------------------

def test_gtx1080ti_vram_tiers_fp32_guard_and_import_isolation() -> None:
    import torch
    from python.rl.dpo_trainer import (
        BURST_MAX_VRAM_GB,
        HARD_MAX_VRAM_GB,
        OFFLINE_FULL_MAX_VRAM_GB,
        DPOTrainerConfig,
        estimate_dpo_vram_bytes,
        validate_fp32_precision,
    )
    from python.train.scene_net import SceneNet

    net = SceneNet(plan_head=True)

    # Tier A: between-drive cached-embedding frozen-backbone burst <= 1.5 GB
    cfg_burst = DPOTrainerConfig(
        enabled=True,
        vram_tier="burst",
        batch_size=16,
        burn_in_frames=30,
        active_frames=20,
    )
    assert cfg_burst.frozen_backbone is True
    assert cfg_burst.use_cached_embeddings is True
    assert cfg_burst.max_vram_gb <= BURST_MAX_VRAM_GB + 1e-9
    vram_burst_gb = estimate_dpo_vram_bytes(
        net,
        batch_size=cfg_burst.batch_size,
        use_ref_model=True,
        frozen_backbone=True,
        use_cached_embeddings=True,
        active_frames=20,
    ) / (1024.0 ** 3)
    assert 0.0 < vram_burst_gb <= BURST_MAX_VRAM_GB

    # Tier B: offline full-unfreeze with gradient checkpointing <= 6.5 GB (and <= 10 GB)
    cfg_off = DPOTrainerConfig(
        enabled=True,
        vram_tier="offline_full",
        grad_checkpoint=True,
        batch_size=2,
        burn_in_frames=30,
        active_frames=16,
        max_vram_gb=OFFLINE_FULL_MAX_VRAM_GB,
    )
    assert cfg_off.max_vram_gb == pytest.approx(6.5)
    vram_ckpt = estimate_dpo_vram_bytes(
        net,
        batch_size=2,
        use_ref_model=True,
        grad_checkpoint=True,
        active_frames=16,
    )
    vram_no_ckpt = estimate_dpo_vram_bytes(
        net,
        batch_size=2,
        use_ref_model=True,
        grad_checkpoint=False,
        active_frames=16,
    )
    assert vram_ckpt < vram_no_ckpt
    assert vram_ckpt / (1024.0 ** 3) <= OFFLINE_FULL_MAX_VRAM_GB

    # Co-resident default still rejects max_vram_gb > 4.0
    with pytest.raises(ValueError):
        DPOTrainerConfig(vram_tier="co_resident", max_vram_gb=HARD_MAX_VRAM_GB + 0.5)
    with pytest.raises(ValueError):
        DPOTrainerConfig(vram_tier="burst", max_vram_gb=BURST_MAX_VRAM_GB + 0.5)
    with pytest.raises(ValueError):
        DPOTrainerConfig(vram_tier="unknown_tier")

    # Pascal SM 6.1 FP32-only guard
    validate_fp32_precision(net, fp32_only=True, dtype=torch.float32)
    with pytest.raises(ValueError):
        validate_fp32_precision(net, fp32_only=True, dtype=torch.float16)
    with pytest.raises(ValueError):
        validate_fp32_precision(net, fp32_only=True, dtype=torch.bfloat16)
    half_mod = torch.nn.Linear(4, 2).half()
    with pytest.raises(ValueError):
        validate_fp32_precision(half_mod, fp32_only=True)

    # import python.rl isolation in fresh subprocess (zero torch/cv2/beamngpy/safety imports)
    probe = (
        "import sys; import python.rl; "
        "bad = [m for m in ('torch', 'cv2', 'beamngpy', 'python.control', 'python.runtime', 'python.run_vision') if m in sys.modules]; "
        "assert not bad, f'leaked imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"isolation failed: {proc.stderr}"
