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

    # Tier A: frozen-backbone burst <= 1.5 GB (use_cached_embeddings removed)
    cfg_burst = DPOTrainerConfig(
        enabled=True,
        vram_tier="burst",
        batch_size=4,
        burn_in_frames=30,
        active_frames=20,
    )
    assert cfg_burst.frozen_backbone is True
    assert not hasattr(cfg_burst, "use_cached_embeddings")
    assert cfg_burst.max_vram_gb <= BURST_MAX_VRAM_GB + 1e-9
    vram_burst_gb = estimate_dpo_vram_bytes(
        net,
        batch_size=cfg_burst.batch_size,
        use_ref_model=True,
        frozen_backbone=True,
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

# ---------------------------------------------------------------------------
# 7. R2 End-to-End Wiring Tests (Fix #1 Blocker, #2 Major, #3 Major, #4 & #5 Minor)
# ---------------------------------------------------------------------------

def _make_seq_record(
    *,
    seed: int = 0,
    h: int = 192,
    w: int = 2272,
    t_burn: int = 3,
    t_act: int = 4,
    lead_lon: float | None = None,
    needs_sim_rewind: bool = False,
) -> dict[str, Any]:
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS

    rng = np.random.default_rng(seed)
    burn = rng.uniform(0.0, 1.0, size=(t_burn, 3, h, w)).astype(np.float32)
    act = rng.uniform(0.0, 1.0, size=(t_act, 3, h, w)).astype(np.float32)
    c_traj = np.zeros((PLAN_STEPS, PLAN_FEAT), dtype=np.float32)
    r_traj = np.full((PLAN_STEPS, PLAN_FEAT), 2.5, dtype=np.float32)
    if lead_lon is not None:
        # Put ego trajectory progressing forward in y (lon_axis=1) to exercise lead_car_safety_loss
        c_traj[:, 1] = np.linspace(0.5, 16.0, PLAN_STEPS, dtype=np.float32)
        r_traj[:, 1] = np.linspace(0.5, 25.0, PLAN_STEPS, dtype=np.float32)
    rec: dict[str, Any] = {
        "event_id": f"seq_{seed}",
        "severity": "critical" if needs_sim_rewind else "bad",
        "reason": "stopped_car_overshoot" if needs_sim_rewind else "lane_drift_left",
        "needs_sim_rewind": needs_sim_rewind,
        "burn_in_strips": burn,
        "active_strips": act,
        "burn_in_dts": np.full((t_burn,), 0.1, dtype=np.float32),
        "active_dts": np.full((t_act,), 0.1, dtype=np.float32),
        "causal_weights": np.linspace(0.1, 0.4, t_act, dtype=np.float32),
        "chosen": {
            "plan_traj": c_traj,
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.zeros((2,), dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
        "rejected": {
            "plan_traj": r_traj,
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.full((2,), 2.0, dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
    }
    if lead_lon is not None:
        rec["lead_lon"] = float(lead_lon)
        rec["lead_speed"] = 0.0
        rec["lead_lat"] = 0.0
        rec["lead_valid"] = 1.0
    return rec


def test_train_dpo_sequence_burnin_tbptt_jerk_causal_and_lead_wiring() -> None:
    """Fix #1 Blocker (fail-if-h=0): train_dpo must call rollout_gru_burnin_tbptt with
    non-zero burned-in h, active temporal jerk gradients, causal_weights, and lead_* terms.
    """
    import torch
    import python.rl.dpo_trainer as dpo_mod
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.scene_net import SceneNet

    recs = [
        _make_seq_record(seed=10, t_burn=3, t_act=4, lead_lon=4.0),
        _make_seq_record(seed=11, t_burn=3, t_act=4, lead_lon=4.0),
    ]

    # Spy on rollout_gru_burnin_tbptt and compute_cf_ipo_gru_loss inside train_dpo
    rollout_calls: list[dict[str, Any]] = []
    loss_calls: list[dict[str, Any]] = []
    orig_rollout = dpo_mod.rollout_gru_burnin_tbptt
    orig_loss = dpo_mod.compute_cf_ipo_gru_loss

    def _spy_rollout(*args: Any, **kwargs: Any) -> Any:
        out = orig_rollout(*args, **kwargs)
        rollout_calls.append({
            "has_burnin": kwargs.get("burn_in_strips") is not None,
            "h_norm": float(out[2].h.detach().abs().sum().item()),
        })
        return out

    def _spy_loss(*args: Any, **kwargs: Any) -> Any:
        out = orig_loss(*args, **kwargs)
        loss_calls.append({
            "has_causal": kwargs.get("causal_weights") is not None,
            "has_lead": kwargs.get("lead_lon") is not None,
            "jerk": float(out["jerk_loss"].detach().item()),
            "lead": float(out["lead_safety_loss"].detach().item()),
        })
        return out

    torch.manual_seed(31)
    net_warm = SceneNet(plan_head=True)
    with torch.no_grad():
        b_view = net_warm.plan_traj_head[-1].bias.view(net_warm.plan_steps, 4)
        b_view.zero_()
        b_view[:, 1].fill_(10.0)  # in-corridor (lat=0) penetrating lead_lon=4.0m
    state_init = {k: v.detach().clone() for k, v in net_warm.state_dict().items()}

    dpo_mod.rollout_gru_burnin_tbptt = _spy_rollout  # type: ignore[assignment]
    dpo_mod.compute_cf_ipo_gru_loss = _spy_loss  # type: ignore[assignment]
    try:
        res_warm = train_dpo(
            net_warm,
            recs,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=2,
                lr=5e-3,
                burn_in_frames=3,
                active_frames=4,
                tbptt_chunk_frames=2,
                plan_head_only=True,
                jerk_weight=2.0,
                lead_safety_weight=0.5,
                seed=7,
            ),
        )
    finally:
        dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]
        dpo_mod.compute_cf_ipo_gru_loss = orig_loss  # type: ignore[assignment]

    assert res_warm.steps_run == 1
    assert len(rollout_calls) > 0, "train_dpo must call rollout_gru_burnin_tbptt for sequence records"
    assert any(c["has_burnin"] and c["h_norm"] > 0.0 for c in rollout_calls), (
        f"expected non-zero hidden state after burn-in, got {rollout_calls}"
    )
    assert any(c["has_causal"] and c["has_lead"] for c in loss_calls), (
        f"expected causal_weights and lead_lon wired into loss, got {loss_calls}"
    )
    assert any(c["jerk"] > 0.0 for c in loss_calls), f"expected jerk_loss > 0, got {loss_calls}"
    assert any(c["lead"] > 0.0 for c in loss_calls), f"expected lead_safety_loss > 0, got {loss_calls}"

    # Fail-if-h=0 check: cold-start burn_in_frames=0 must differ from warmed burn_in_frames=3
    net_cold = SceneNet(plan_head=True)
    net_cold.load_state_dict(state_init)
    res_cold = train_dpo(
        net_cold,
        recs,
        config=DPOTrainerConfig(
            enabled=True,
            epochs=1,
            batch_size=2,
            lr=5e-3,
            burn_in_frames=0,
            active_frames=4,
            tbptt_chunk_frames=2,
            plan_head_only=True,
            jerk_weight=2.0,
            lead_safety_weight=0.5,
            seed=7,
        ),
    )
    assert abs(res_warm.initial_loss - res_cold.initial_loss) > 1e-6, (
        "burn-in must change initial_loss vs cold-start h=0"
    )
    assert not torch.allclose(
        net_warm.plan_action_head[-1].weight.detach(),
        net_cold.plan_action_head[-1].weight.detach(),
        atol=1e-7,
    ), "burn-in must change trained weights vs cold-start h=0"

    # Jerk loss must contribute to gradients during train_dpo
    net_nojerk = SceneNet(plan_head=True)
    net_nojerk.load_state_dict(state_init)
    train_dpo(
        net_nojerk,
        recs,
        config=DPOTrainerConfig(
            enabled=True,
            epochs=1,
            batch_size=2,
            lr=5e-3,
            burn_in_frames=3,
            active_frames=4,
            tbptt_chunk_frames=2,
            plan_head_only=True,
            jerk_weight=0.0,
            lead_safety_weight=0.5,
            seed=7,
        ),
    )
    assert not torch.allclose(
        net_warm.plan_action_head[-1].weight.detach(),
        net_nojerk.plan_action_head[-1].weight.detach(),
        atol=1e-7,
    ), "jerk_loss must contribute to gradients in train_dpo"


def test_grad_checkpoint_real_checkpoint_and_grad_parity() -> None:
    """Fix #2 Major: grad_checkpoint must invoke torch.utils.checkpoint.checkpoint,
    match non-checkpointed gradients, and train_dpo VRAM check must use real active_frames.
    """
    import torch
    import torch.utils.checkpoint as ckpt_mod
    from python.rl.dpo_trainer import DPOTrainerConfig, rollout_gru_burnin_tbptt, train_dpo
    from python.train.scene_net import SceneNet

    torch.manual_seed(19)
    net_a = SceneNet(plan_head=True).eval()
    net_b = SceneNet(plan_head=True).eval()
    net_b.load_state_dict(net_a.state_dict())

    B, T_burn, T_act = 1, 2, 4
    H, W = net_a.canvas_h, net_a.canvas_w
    burn = torch.randn(B, T_burn, 3, H, W)
    act = torch.randn(B, T_act, 3, H, W)

    # Non-checkpointed gradients
    pt_a, pa_a, _ = rollout_gru_burnin_tbptt(
        net_a,
        burn_in_strips=burn,
        active_strips=act,
        tbptt_chunk_frames=2,
        grad_checkpoint=False,
    )
    (pt_a.pow(2).mean() + pa_a.pow(2).mean()).backward()

    # Checkpointed gradients + spy proving torch.utils.checkpoint.checkpoint actually ran
    ckpt_calls = 0
    orig_ckpt = ckpt_mod.checkpoint

    def _spy_ckpt(*args: Any, **kwargs: Any) -> Any:
        nonlocal ckpt_calls
        ckpt_calls += 1
        return orig_ckpt(*args, **kwargs)

    ckpt_mod.checkpoint = _spy_ckpt  # type: ignore[assignment]
    try:
        pt_b, pa_b, _ = rollout_gru_burnin_tbptt(
            net_b,
            burn_in_strips=burn,
            active_strips=act,
            tbptt_chunk_frames=2,
            grad_checkpoint=True,
        )
        (pt_b.pow(2).mean() + pa_b.pow(2).mean()).backward()
    finally:
        ckpt_mod.checkpoint = orig_ckpt  # type: ignore[assignment]

    assert ckpt_calls == 2, f"expected 2 checkpoint calls (2 TBPTT chunks), got {ckpt_calls}"
    assert torch.allclose(pt_a.detach(), pt_b.detach(), atol=1e-5)
    assert torch.allclose(pa_a.detach(), pa_b.detach(), atol=1e-5)
    for (na, pa), (nb, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert na == nb
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert pb.grad is not None
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5), f"grad mismatch on {na}"

    # train_dpo VRAM check must use real effective active frames (not hardcoded 1):
    # B=4, real T_act=16 sequence, full unfreeze exceeds 4.0 GB without grad_checkpoint,
    # but fits under 4.0 GB when grad_checkpoint=True.
    recs_16 = [_make_seq_record(seed=21, t_burn=1, t_act=16)]
    with pytest.raises(MemoryError):
        train_dpo(
            net_a,
            recs_16,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=4,
                active_frames=16,
                grad_checkpoint=False,
                vram_tier="co_resident",
            ),
        )
    res_ckpt = train_dpo(
        net_a,
        recs_16,
        config=DPOTrainerConfig(
            enabled=True,
            epochs=1,
            batch_size=4,
            active_frames=16,
            burn_in_frames=1,
            grad_checkpoint=True,
            vram_tier="co_resident",
        ),
    )
    assert res_ckpt.steps_run == 1


def test_cli_include_sim_rewind_matches_api_default() -> None:
    """Fix #3 Major: API default and CLI with no flag must both give used=1/skipped=0;
    CLI --no-include-sim-rewind must give used=0/skipped=1.
    """
    import io
    import tempfile
    from contextlib import redirect_stdout
    from python.rl.dpo_trainer import DPOTrainerConfig, main as dpo_main, train_dpo
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS
    from python.train.scene_net import SceneNet

    rec = {
        "event_id": "rw_1",
        "severity": "critical",
        "reason": "off_road_left",
        "needs_sim_rewind": True,
        "chosen": {
            "plan_traj": [[0.0] * PLAN_FEAT for _ in range(PLAN_STEPS)],
            "plan_mask": [1.0] * PLAN_STEPS,
            "plan_action": [0.0, 0.0],
            "plan_action_valid": [1.0, 1.0],
        },
        "rejected": {
            "plan_traj": [[2.0] * PLAN_FEAT for _ in range(PLAN_STEPS)],
            "plan_mask": [1.0] * PLAN_STEPS,
            "plan_action": [2.0, 0.0],
            "plan_action_valid": [1.0, 1.0],
        },
    }

    rec["strip"] = np.full((3, 192, 2272), 0.25, dtype=np.float32).tolist()
    net = SceneNet(plan_head=True)
    res_api = train_dpo(net, [rec], config=DPOTrainerConfig(enabled=True, epochs=1, plan_head_only=True))
    assert res_api.records_used == 1 and res_api.records_skipped_rewind == 0

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "rw.jsonl"
        jp.write_text(json.dumps(rec, allow_nan=False) + "\n", encoding="utf-8")

        buf_def = io.StringIO()
        with redirect_stdout(buf_def):
            rc_def = dpo_main(["--enable", "--jsonl", str(jp), "--epochs", "1", "--plan-head-only"])
        assert rc_def == 0
        out_def = json.loads(buf_def.getvalue())
        assert out_def["records_used"] == 1 and out_def["records_skipped_rewind"] == 0

        buf_no = io.StringIO()
        with redirect_stdout(buf_no):
            rc_no = dpo_main([
                "--enable",
                "--jsonl",
                str(jp),
                "--epochs",
                "1",
                "--plan-head-only",
                "--no-include-sim-rewind",
            ])
        assert rc_no == 0
        out_no = json.loads(buf_no.getvalue())
        assert out_no["records_used"] == 0 and out_no["records_skipped_rewind"] == 1


def test_round_lr_decay_and_frozen_backbone_kill_m15_m17() -> None:
    """Fix #4 & #5 Minor: kill M15 (round_lr_decay ** round_index) and M17 (frozen_backbone)."""
    import torch
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.scene_net import SceneNet

    recs = [_make_seq_record(seed=33, t_burn=1, t_act=2)]

    # M15: round_index=2 with round_lr_decay=0.5 must use lr * 0.25 and smaller weight step
    torch.manual_seed(55)
    net_r0 = SceneNet(plan_head=True)
    init_sd = {k: v.detach().clone() for k, v in net_r0.state_dict().items()}
    net_r2 = SceneNet(plan_head=True)
    net_r2.load_state_dict(init_sd)

    seen_lrs: list[float] = []
    orig_adamw = torch.optim.AdamW

    def _spy_adamw(params: Any, *args: Any, **kwargs: Any) -> Any:
        opt = orig_adamw(params, *args, **kwargs)
        seen_lrs.append(float(opt.param_groups[0]["lr"]))
        return opt

    torch.optim.AdamW = _spy_adamw  # type: ignore[assignment]
    try:
        train_dpo(
            net_r0,
            recs,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=1,
                lr=1e-2,
                round_index=0,
                round_lr_decay=0.5,
                plan_head_only=True,
                burn_in_frames=1,
                active_frames=2,
                seed=9,
            ),
        )
        train_dpo(
            net_r2,
            recs,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=1,
                lr=1e-2,
                round_index=2,
                round_lr_decay=0.5,
                plan_head_only=True,
                burn_in_frames=1,
                active_frames=2,
                seed=9,
            ),
        )
    finally:
        torch.optim.AdamW = orig_adamw  # type: ignore[assignment]

    assert len(seen_lrs) == 2
    assert seen_lrs[0] == pytest.approx(1e-2, rel=1e-6)
    assert seen_lrs[1] == pytest.approx(2.5e-3, rel=1e-6)
    delta_r0 = float((net_r0.plan_action_head[-1].weight - init_sd["plan_action_head.2.weight"]).abs().sum().item())
    delta_r2 = float((net_r2.plan_action_head[-1].weight - init_sd["plan_action_head.2.weight"]).abs().sum().item())
    assert delta_r0 > delta_r2 > 0.0

    # M17: frozen_backbone=True / vram_tier="burst" must leave ALL stem.* params untouched while updating GRU/heads
    net_fb = SceneNet(plan_head=True)
    net_fb.load_state_dict(init_sd)
    train_dpo(
        net_fb,
        recs,
        config=DPOTrainerConfig(
            enabled=True,
            epochs=1,
            batch_size=1,
            lr=5e-3,
            vram_tier="burst",
            burn_in_frames=1,
            active_frames=2,
            seed=9,
        ),
    )
    stem_checked = 0
    for name, p in net_fb.named_parameters():
        assert p.requires_grad is True, f"requires_grad not restored on {name}"
        if name.startswith("stem."):
            stem_checked += 1
            assert p.grad is None, f"frozen stem param {name} leaked gradient"
            assert torch.equal(p.detach(), init_sd[name]), f"frozen stem param {name} mutated"
    assert stem_checked > 0
    head_delta = float((net_fb.plan_action_head[-1].weight - init_sd["plan_action_head.2.weight"]).abs().sum().item())
    assert head_delta > 0.0, "plan head must still update under frozen_backbone=True"


def test_single_frame_default_vram_regression_and_sequence_scaling() -> None:
    """R3 Blocker: default single-frame train_dpo at bs=4 co_resident must not raise MemoryError
    and must match R1 estimate (~365.8 MiB), while sequence records scale by real t_act."""
    import torch
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS
    from python.train.scene_net import SceneNet

    rng = np.random.default_rng(77)
    single_rec = {
        "segment_id": "single_default_0",
        "kind": "mistake",
        "needs_sim_rewind": False,
        "dt": 0.2,
        "strip": rng.uniform(0.0, 1.0, (3, 192, 2272)).astype(np.float32),
        "chosen": {
            "plan_traj": np.zeros((PLAN_STEPS, PLAN_FEAT), dtype=np.float32),
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.zeros((2,), dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
        "rejected": {
            "plan_traj": np.full((PLAN_STEPS, PLAN_FEAT), 2.0, dtype=np.float32),
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.full((2,), 1.5, dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
    }
    torch.manual_seed(5)
    net = SceneNet(plan_head=True)
    # Default config: batch_size=4, vram_tier="co_resident", active_frames=16, grad_checkpoint=False
    res_single = train_dpo(net, [single_rec], config=DPOTrainerConfig(enabled=True, epochs=1))
    assert res_single.steps_run == 1
    assert res_single.estimated_vram_mb == pytest.approx(365.8, abs=2.0)
    assert res_single.estimated_vram_mb < 4096.0

    # A 4-frame sequence record must use effective_active_frames=4 (not 1 and not 16)
    seq_4 = [_make_seq_record(seed=78, t_burn=1, t_act=4)]
    res_seq4 = train_dpo(
        SceneNet(plan_head=True),
        seq_4,
        config=DPOTrainerConfig(enabled=True, epochs=1, batch_size=4, active_frames=16, vram_tier="co_resident"),
    )
    assert res_seq4.steps_run == 1
    assert res_single.estimated_vram_mb < res_seq4.estimated_vram_mb < 4096.0


def test_real_relabeler_jsonl_and_clip_builder_burnin_0_vs_3() -> None:
    """R3 Major 1: real producers (relabel_clip -> load_preference_jsonl, and
    build_preference_records_from_clip) must drive the GRU burn-in sequence path
    with h!=0 and burn_in=3 must change loss and trained weights vs burn_in=0."""
    import tempfile
    import torch
    import python.rl.dpo_trainer as dpo_mod
    from python.rl.dpo_trainer import (
        DPOTrainerConfig,
        build_preference_records_from_clip,
        load_preference_jsonl,
        train_dpo,
    )
    from python.rl.hindsight_relabeler import FlaggedSegment, RelabelConfig, relabel_clip
    from python.train.scene_net import SceneNet

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "clip_r3"
        cdir.mkdir()
        rows = []
        for i in range(120):
            t = i * 0.1
            y = 10.0 * t
            x = 0.0 if i < 60 else min(2.5, (i - 60) * 0.12)
            rows.append(
                {
                    "i": i,
                    "sim_t": t,
                    "pos": [x, y, 0.0],
                    "yaw": 0.0,
                    "speed_mps": 10.0,
                    "yaw_rate": 0.0,
                    "damage": 0.0,
                    "steer": 0.0,
                    "throttle": 0.2,
                    "brake": 0.0,
                }
            )
        (cdir / "state.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )
        _write_r31_frames(cdir)
        out_jsonl = Path(td) / "relabel_prefs.jsonl"
        seg = FlaggedSegment(
            event_id="ev_r3_001",
            clip_id="clip_r3",
            severity="non_ideal",
            reason="lane_drift",
            frame_index=60,
            t_event=6.0,
        )
        relabel_clip(cdir, [seg], config=RelabelConfig(), out_path=out_jsonl)
        loaded = load_preference_jsonl(out_jsonl)
        assert len(loaded) == 1
        r0 = loaded[0]
        assert r0.get("clip_dir") == str(cdir)
        assert len(r0.get("active_frame_indices", [])) > 0
        assert len(r0.get("burn_in_frame_indices", [])) > 0
        assert "active_strips" not in r0

        torch.manual_seed(41)
        net_warm = SceneNet(plan_head=True)
        init_sd = {k: v.detach().clone() for k, v in net_warm.state_dict().items()}

        calls: list[dict[str, Any]] = []
        orig_rollout = dpo_mod.rollout_gru_burnin_tbptt

        def _spy(*a: Any, **k: Any) -> Any:
            out = orig_rollout(*a, **k)
            calls.append(
                {
                    "has_burnin": k.get("burn_in_strips") is not None,
                    "h_norm": float(out[2].h.detach().abs().sum().item()),
                }
            )
            return out

        dpo_mod.rollout_gru_burnin_tbptt = _spy  # type: ignore[assignment]
        try:
            res_warm = train_dpo(
                net_warm,
                loaded,
                config=DPOTrainerConfig(
                    enabled=True,
                    epochs=1,
                    batch_size=1,
                    lr=5e-3,
                    burn_in_frames=3,
                    active_frames=4,
                    tbptt_chunk_frames=2,
                    plan_head_only=True,
                    seed=13,
                ),
            )
        finally:
            dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]

        assert res_warm.steps_run == 1
        assert len(calls) > 0, "real relabeler JSONL record must trigger rollout_gru_burnin_tbptt"
        assert all(c["has_burnin"] and c["h_norm"] > 0.0 for c in calls)

        # Burn-in 0 vs 3 comparison on the exact same real JSONL record
        net_cold = SceneNet(plan_head=True)
        net_cold.load_state_dict(init_sd)
        res_cold = train_dpo(
            net_cold,
            loaded,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=1,
                lr=5e-3,
                burn_in_frames=0,
                active_frames=4,
                tbptt_chunk_frames=2,
                plan_head_only=True,
                seed=13,
            ),
        )
        assert abs(res_warm.initial_loss - res_cold.initial_loss) > 1e-6, (
            f"burn-in 3 vs 0 must change initial_loss: warm={res_warm.initial_loss} cold={res_cold.initial_loss}"
        )
        assert not torch.allclose(
            net_warm.plan_action_head[-1].weight.detach(),
            net_cold.plan_action_head[-1].weight.detach(),
            atol=1e-7,
        ), "burn-in 3 vs 0 must change trained weights on real relabeler records"

        # Also verify build_preference_records_from_clip with sequence windows
        clip_recs = build_preference_records_from_clip(
            cdir,
            max_records=1,
            use_real_canvas=False,
            burn_in_frames=3,
            active_frames=4,
        )
        assert len(clip_recs) == 1
        assert len(clip_recs[0].get("active_frame_indices", [])) == 4
        assert len(clip_recs[0].get("burn_in_frame_indices", [])) == 3
        calls.clear()
        dpo_mod.rollout_gru_burnin_tbptt = _spy  # type: ignore[assignment]
        try:
            res_clip = train_dpo(
                SceneNet(plan_head=True),
                clip_recs,
                config=DPOTrainerConfig(
                    enabled=True,
                    epochs=1,
                    batch_size=1,
                    burn_in_frames=3,
                    active_frames=4,
                    plan_head_only=True,
                    seed=13,
                ),
            )
        finally:
            dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]
        assert res_clip.steps_run == 1
        assert len(calls) > 0 and all(c["has_burnin"] for c in calls)


def test_r3_kill_surviving_mutants_s03_s07_s11_s12_s13_s14_s16_s17() -> None:
    """Kill all 8 surviving real mutants from R2: S03, S07, S11, S12, S13, S14, S16, S17."""
    import torch
    import torch.utils.checkpoint as ckpt_mod
    import python.rl.dpo_trainer as dpo_mod
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS
    from python.train.scene_net import SceneNet

    torch.manual_seed(53)
    base_net = SceneNet(plan_head=True)
    with torch.no_grad():
        b_view = base_net.plan_traj_head[-1].bias.view(base_net.plan_steps, 4)
        b_view.zero_()
        b_view[:, 1].fill_(10.0)
    base_sd = {k: v.detach().clone() for k, v in base_net.state_dict().items()}

    # --- S03 (grad_checkpoint forwarded) & S12 (tbptt_chunk_frames forwarded) ---
    ckpt_calls = 0
    orig_ckpt = ckpt_mod.checkpoint

    def _spy_ckpt(*a: Any, **k: Any) -> Any:
        nonlocal ckpt_calls
        ckpt_calls += 1
        return orig_ckpt(*a, **k)

    net_ck = SceneNet(plan_head=True)
    net_ck.load_state_dict(base_sd)
    seq_4 = [_make_seq_record(seed=61, t_burn=1, t_act=4)]
    ckpt_mod.checkpoint = _spy_ckpt  # type: ignore[assignment]
    try:
        train_dpo(
            net_ck,
            seq_4,
            config=DPOTrainerConfig(
                enabled=True,
                epochs=1,
                batch_size=1,
                burn_in_frames=1,
                active_frames=4,
                tbptt_chunk_frames=2,
                grad_checkpoint=True,
                plan_head_only=True,
                use_ref_model=False,
                seed=5,
            ),
        )
    finally:
        ckpt_mod.checkpoint = orig_ckpt  # type: ignore[assignment]
    assert ckpt_calls == 2, f"expected 2 checkpoint calls (S03/S12), got {ckpt_calls}"

    # --- S07 (single-frame path forwards **lead_kw) ---
    rng = np.random.default_rng(62)
    single_base = {
        "segment_id": "s07_0",
        "kind": "mistake",
        "needs_sim_rewind": False,
        "dt": 0.2,
        "strip": rng.uniform(0.0, 1.0, (3, 192, 2272)).astype(np.float32),
        "chosen": {
            "plan_traj": np.zeros((PLAN_STEPS, PLAN_FEAT), dtype=np.float32),
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.zeros((2,), dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
        "rejected": {
            "plan_traj": np.full((PLAN_STEPS, PLAN_FEAT), 2.0, dtype=np.float32),
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.full((2,), 1.5, dtype=np.float32),
            "plan_action_valid": np.ones((2,), dtype=np.float32),
        },
    }
    single_lead = dict(single_base, lead_lon=4.0, lead_lat=0.0, lead_valid=1.0)
    net_sl1 = SceneNet(plan_head=True)
    net_sl1.load_state_dict(base_sd)
    net_sl2 = SceneNet(plan_head=True)
    net_sl2.load_state_dict(base_sd)
    cfg_s07 = DPOTrainerConfig(
        enabled=True, epochs=1, batch_size=1, plan_head_only=True,
        lead_safety_weight=0.5, use_ref_model=False, seed=5,
    )
    res_sl_lead = train_dpo(net_sl1, [single_lead], config=cfg_s07)
    res_sl_nolead = train_dpo(net_sl2, [single_base], config=cfg_s07)
    assert res_sl_lead.initial_loss > res_sl_nolead.initial_loss + 0.5, (
        f"S07: single-frame lead_safety_loss missing: lead={res_sl_lead.initial_loss} nolead={res_sl_nolead.initial_loss}"
    )

    # --- S11 (reset_mask forwarded to policy rollout) ---
    r_a = _make_seq_record(seed=63, t_burn=3, t_act=4)
    r_b = _make_seq_record(seed=64, t_burn=3, t_act=4)
    r_a_reset = dict(r_a, reset_mask=True)
    net_rm1 = SceneNet(plan_head=True)
    net_rm1.load_state_dict(base_sd)
    net_rm2 = SceneNet(plan_head=True)
    net_rm2.load_state_dict(base_sd)
    cfg_s11 = DPOTrainerConfig(
        enabled=True, epochs=1, batch_size=2, burn_in_frames=3, active_frames=4,
        plan_head_only=True, use_ref_model=False, seed=5,
    )
    res_rm_yes = train_dpo(net_rm1, [r_a_reset, r_b], config=cfg_s11)
    res_rm_no = train_dpo(net_rm2, [r_a, r_b], config=cfg_s11)
    assert abs(res_rm_yes.initial_loss - res_rm_no.initial_loss) > 1e-5, (
        f"S11: reset_mask had no effect: yes={res_rm_yes.initial_loss} no={res_rm_no.initial_loss}"
    )

    # --- S13 (causal_credit_weights alias preserved in _normalize_records) ---
    r_no_cw = _make_seq_record(seed=65, t_burn=2, t_act=4)
    r_no_cw.pop("causal_weights", None)
    r_no_cw.pop("causal_credit_weights", None)
    r_alias_cw = dict(r_no_cw, causal_credit_weights=[0.02, 0.02, 0.02, 0.94])
    net_cw1 = SceneNet(plan_head=True)
    net_cw1.load_state_dict(base_sd)
    net_cw2 = SceneNet(plan_head=True)
    net_cw2.load_state_dict(base_sd)
    cfg_s13 = DPOTrainerConfig(
        enabled=True, epochs=1, batch_size=1, burn_in_frames=2, active_frames=4,
        plan_head_only=True, use_ref_model=False, seed=5,
    )
    res_cw_alias = train_dpo(net_cw1, [r_alias_cw], config=cfg_s13)
    res_cw_unif = train_dpo(net_cw2, [r_no_cw], config=cfg_s13)
    assert abs(res_cw_alias.initial_loss - res_cw_unif.initial_loss) > 1e-5, (
        f"S13: causal_credit_weights alias ignored: alias={res_cw_alias.initial_loss} unif={res_cw_unif.initial_loss}"
    )

    # --- S14 (ref_model rollout receives burn_in_strips; initial_dpo_margin == 0 when model == ref) ---
    ref_calls: list[bool] = []
    orig_rollout = dpo_mod.rollout_gru_burnin_tbptt

    def _spy_ref(*a: Any, **k: Any) -> Any:
        ref_calls.append(k.get("burn_in_strips") is not None)
        return orig_rollout(*a, **k)

    net_s14 = SceneNet(plan_head=True)
    net_s14.load_state_dict(base_sd)
    dpo_mod.rollout_gru_burnin_tbptt = _spy_ref  # type: ignore[assignment]
    try:
        res_s14 = train_dpo(
            net_s14,
            [_make_seq_record(seed=66, t_burn=3, t_act=4)],
            config=DPOTrainerConfig(
                enabled=True, epochs=1, batch_size=1, burn_in_frames=3, active_frames=4,
                plan_head_only=True, use_ref_model=True, seed=5,
            ),
        )
    finally:
        dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]
    assert len(ref_calls) >= 4 and all(ref_calls), f"S14: ref rollout dropped burn_in_strips: {ref_calls}"
    assert abs(res_s14.initial_dpo_margin) < 1e-5, (
        f"S14: initial_dpo_margin must be 0 when model==ref and both get burn-in, got {res_s14.initial_dpo_margin}"
    )

    # --- S16 (_fit_seq keeps last target_t active frames arr[-target_t:], not arr[:target_t]) ---
    r_6 = _make_seq_record(seed=67, t_burn=0, t_act=6)
    r_6["burn_in_strips"] = None
    # Make first 2 frames all-zero and last 4 frames high-contrast so [:4] != [-4:]
    arr6 = r_6["active_strips"].copy()
    arr6[:2] = 0.0
    arr6[2:] = np.clip(arr6[2:] * 0.5 + 0.5, 0.0, 1.0)
    r_6["active_strips"] = arr6
    r_last4 = dict(r_6, active_strips=arr6[-4:].copy())
    r_first4 = dict(r_6, active_strips=arr6[:4].copy())
    cfg_s16 = DPOTrainerConfig(
        enabled=True, epochs=1, batch_size=1, burn_in_frames=0, active_frames=4,
        plan_head_only=True, use_ref_model=False, seed=5,
    )
    n6 = SceneNet(plan_head=True); n6.load_state_dict(base_sd)
    nl4 = SceneNet(plan_head=True); nl4.load_state_dict(base_sd)
    nf4 = SceneNet(plan_head=True); nf4.load_state_dict(base_sd)
    res_6 = train_dpo(n6, [r_6], config=cfg_s16)
    res_l4 = train_dpo(nl4, [r_last4], config=cfg_s16)
    res_f4 = train_dpo(nf4, [r_first4], config=cfg_s16)
    assert abs(res_6.initial_loss - res_l4.initial_loss) < 1e-6, (
        f"S16: expected arr[-4:] match, got T6={res_6.initial_loss} last4={res_l4.initial_loss}"
    )
    assert abs(res_6.initial_loss - res_f4.initial_loss) > 1e-4, (
        f"S16: T6 should differ from arr[:4], got T6={res_6.initial_loss} first4={res_f4.initial_loss}"
    )

    # --- S17 (is_seq must be True when active_strips is provided without burn_in_strips) ---
    r_noburn = _make_seq_record(seed=68, t_burn=0, t_act=4)
    r_noburn.pop("burn_in_strips", None)
    s17_calls: list[bool] = []

    def _spy_s17(*a: Any, **k: Any) -> Any:
        s17_calls.append(k.get("burn_in_strips") is None)
        return orig_rollout(*a, **k)

    net_s17 = SceneNet(plan_head=True)
    net_s17.load_state_dict(base_sd)
    dpo_mod.rollout_gru_burnin_tbptt = _spy_s17  # type: ignore[assignment]
    try:
        train_dpo(
            net_s17,
            [r_noburn],
            config=DPOTrainerConfig(
                enabled=True, epochs=1, batch_size=1, burn_in_frames=3, active_frames=4,
                plan_head_only=True, use_ref_model=False, seed=5,
            ),
        )
    finally:
        dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]
    assert len(s17_calls) > 0 and all(s17_calls), (
        f"S17: active_strips without burn_in_strips must still call rollout_gru_burnin_tbptt, got {s17_calls}"
    )


# R3.1: missing images must fail closed.
def _write_r31_frames(cdir: Path, indices: Any = range(120)) -> None:
    (cdir / "raw_layout.json").write_text(json.dumps({"raw_frames_per_dir": 1000}), encoding="utf-8")
    folder = cdir / "raw" / "main"
    folder.mkdir(parents=True, exist_ok=True)
    for i in indices:
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        img[:, :, 0] = 20 + (int(i) % 100)
        img[:, :, 1] = 220 - (int(i) % 100)
        img[:, :, 2] = 30 + 2 * (int(i) % 100)
        np.save(folder / f"{int(i):06d}.npy", img)


def _r31_record(**extra: Any) -> dict[str, Any]:
    rec = _make_seq_record(seed=81, t_burn=3, t_act=2)
    for key in ("active_strips", "burn_in_strips", "active_dts", "burn_in_dts", "causal_weights"):
        rec.pop(key, None)
    rec.update(
        {
            "active_frame_indices": [5, 6],
            "burn_in_frame_indices": [2, 3, 4],
        }
    )
    rec.update(extra)
    return rec


def _r31_run(records: list[dict[str, Any]], **cfg_kw: Any) -> tuple[Any, list[dict[str, Any]], list[str], bool]:
    import logging
    import torch
    import python.rl.dpo_trainer as dpo_mod
    from python.train.scene_net import SceneNet

    torch.manual_seed(83)
    net = SceneNet(plan_head=True)
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    calls: list[dict[str, Any]] = []
    messages: list[str] = []
    orig_rollout = dpo_mod.rollout_gru_burnin_tbptt
    orig_forward = dpo_mod._forward_batch_loss

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                messages.append(record.getMessage())

    def _forward(*a: Any, **k: Any) -> Any:
        batch = a[2] if len(a) > 2 else k["batch"]
        for x in batch:
            calls.append(
                {
                    "strip": np.array(x["strip"], copy=True),
                    "active": None if x.get("active_strips") is None else np.array(x["active_strips"], copy=True),
                    "burn": None if x.get("burn_in_strips") is None else np.array(x["burn_in_strips"], copy=True),
                }
            )
        return orig_forward(*a, **k)

    handler = _Capture()
    logger = logging.getLogger("python.rl.dpo_trainer")
    logger.addHandler(handler)
    dpo_mod._forward_batch_loss = _forward  # type: ignore[assignment]
    try:
        kw: dict[str, Any] = dict(
            enabled=True,
            epochs=1,
            batch_size=4,
            plan_head_only=True,
            use_ref_model=False,
            burn_in_frames=3,
            active_frames=2,
            seed=83,
        )
        kw.update(cfg_kw)
        res = dpo_mod.train_dpo(net, records, config=dpo_mod.DPOTrainerConfig(**kw))
    finally:
        dpo_mod._forward_batch_loss = orig_forward  # type: ignore[assignment]
        dpo_mod.rollout_gru_burnin_tbptt = orig_rollout  # type: ignore[assignment]
        logger.removeHandler(handler)
    changed = any(not torch.equal(before[k], v.detach()) for k, v in net.state_dict().items())
    return res, calls, messages, changed


def test_r31_missing_clip_fails_closed_and_counts() -> None:
    import tempfile
    from python.rl.dpo_trainer import DPOTrainerConfig

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        no_canvas = root / "no_canvas"
        no_canvas.mkdir()
        partial = root / "partial"
        partial.mkdir()
        _write_r31_frames(partial, [3, 4, 5, 6])  # burn-in frame 2 is missing
        missing_active = root / "missing_active"
        missing_active.mkdir()
        _write_r31_frames(missing_active, [2, 3, 4, 5])  # active frame 6 is missing
        single = _r31_record()
        single.pop("active_frame_indices")
        single.pop("burn_in_frame_indices")
        single["strip"] = []  # unusable preloaded image
        plain_single = _r31_record()
        plain_single.pop("active_frame_indices")
        plain_single.pop("burn_in_frame_indices")
        records = [
            _r31_record(),
            _r31_record(clip_dir=str(root / "does_not_exist")),
            _r31_record(clip_dir=str(no_canvas)),
            _r31_record(clip_dir=str(partial)),
            _r31_record(clip_dir=str(missing_active)),
            single,
            plain_single,
            _r31_record(clip_dir=123),
        ]
        ckpt = root / "out.pt"
        before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
        res, calls, messages, changed = _r31_run(records, out_ckpt=ckpt)
        assert res.steps_run == 0 and res.records_used == 0
        assert calls == [] and not changed
        assert not ckpt.exists()
        after = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
        assert after == before, sorted(set(after) - set(before))  # no checkpoint or sidecar files
        assert res.skipped_no_clip == len(records)
        assert res.to_dict()["skipped_no_clip"] == len(records)
        assert len(messages) == 1, messages
        assert str(len(records)) in messages[0]

        single_res, _, single_msgs, _ = _r31_run([records[0], records[1]])
        assert single_res.skipped_no_clip == 2 and len(single_msgs) == 1
    assert DPOTrainerConfig().allow_synthetic_strips is False


def test_r31_synthetic_fallback_requires_explicit_opt_in() -> None:
    rec = _r31_record()
    single = _r31_record(segment_id="legacy_single")
    single.pop("active_frame_indices")
    single.pop("burn_in_frame_indices")

    res, calls, messages, changed = _r31_run([rec, single], allow_synthetic_strips=True)
    assert res.steps_run == 1 and res.records_used == 2
    assert res.skipped_no_clip == 0 and messages == []
    assert changed and calls
    seq = [c for c in calls if c["active"] is not None]
    assert seq and seq[0]["active"].shape == (2, 3, 192, 2272)
    assert seq[0]["burn"].shape == (3, 3, 192, 2272)

    from python.rl.dpo_trainer import DPOTrainerConfig

    for bad in ("yes", 1):
        with pytest.raises(ValueError):
            DPOTrainerConfig(allow_synthetic_strips=bad)  # type: ignore[arg-type]


def test_r31_real_clip_and_preloaded_images_train_in_mixed_batch() -> None:
    import tempfile
    from python.train.scene_loader import load_canvas

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "clip"
        cdir.mkdir()
        _write_r31_frames(cdir, range(2, 7))

        def expected(i: int) -> np.ndarray:
            return np.transpose(load_canvas(cdir, i)[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))

        real = _r31_record(clip_dir=str(cdir))
        res, calls, messages, changed = _r31_run([real])
        assert res.steps_run == 1 and res.records_used == 1 and res.skipped_no_clip == 0
        assert messages == [] and changed
        assert calls and np.allclose(calls[0]["active"], np.stack([expected(5), expected(6)]))
        assert np.allclose(calls[0]["burn"], np.stack([expected(2), expected(3), expected(4)]))

        single_clip = _r31_record(clip_dir=str(cdir), frame_index=6)
        single_disc = dict(single_clip)
        single_clip.pop("active_frame_indices")
        single_clip.pop("burn_in_frame_indices")
        preloaded = dict(single_clip)
        preloaded.pop("clip_dir")
        preloaded["strip"] = np.full((3, 192, 2272), 0.25, dtype=np.float32)
        hwc = dict(preloaded)
        hwc["strip"] = np.full((192, 2272, 3), 128, dtype=np.uint8)
        missing = _r31_record()
        mixed, mixed_calls, mixed_msgs, mixed_changed = _r31_run([real, single_clip, preloaded, missing])
        assert mixed.records_used == 3 and mixed.skipped_no_clip == 1 and mixed.steps_run == 1
        assert len(mixed_msgs) == 1 and mixed_changed
        assert len(mixed_calls) > 0
        assert np.allclose(mixed_calls[1]["strip"], expected(6))
        assert np.allclose(mixed_calls[2]["strip"], 0.25)

        empty_idx = dict(single_disc, active_frame_indices=[], burn_in_frame_indices=[])
        legacy, legacy_calls, legacy_msgs, _ = _r31_run([preloaded, hwc, empty_idx])
        assert legacy.records_used == 3 and legacy.skipped_no_clip == 0 and legacy_msgs == []
        assert all(c["active"] is None for c in legacy_calls)
        assert np.allclose(legacy_calls[1]["strip"], 128.0 / 255.0)


def test_r31_effective_active_frames_is_always_positive() -> None:
    import python.rl.dpo_trainer as dpo_mod

    seen: list[Any] = []
    orig = dpo_mod.estimate_dpo_vram_bytes

    def _spy(*a: Any, **k: Any) -> Any:
        seen.append(k.get("active_frames"))
        return orig(*a, **k)

    seq = _make_seq_record(seed=84, t_burn=0, t_act=2)
    single = _r31_record(strip=np.full((3, 192, 2272), 0.5, dtype=np.float32))
    single.pop("active_frame_indices")
    single.pop("burn_in_frame_indices")
    rewind = dict(seq, needs_sim_rewind=True)
    dpo_mod.estimate_dpo_vram_bytes = _spy  # type: ignore[assignment]
    try:
        for records, kw, expected_frames in (
            ([], {}, 1),
            ([_r31_record(), _r31_record()], {}, 1),
            ([rewind], {"include_sim_rewind": False}, 1),
            ([single], {}, 1),
            ([seq], {}, 2),
            ([seq], {"active_frames": 1}, 1),
        ):
            seen.clear()
            res, _, _, _ = _r31_run(records, **kw)
            assert seen == [expected_frames], (seen, expected_frames)
            if not records or records[0] is rewind or records[0].get("active_frame_indices"):
                assert res.steps_run == 0 and res.records_used == 0
            else:
                assert res.steps_run == 1
    finally:
        dpo_mod.estimate_dpo_vram_bytes = orig  # type: ignore[assignment]

    for bad in (0, None, -1, False, 1.5):
        with pytest.raises(ValueError):
            dpo_mod._require_positive_active_frames(bad)
    assert dpo_mod._require_positive_active_frames(3) == 3


def test_r31_old_relabeler_jsonl_without_clip_dir_fails_closed() -> None:
    import tempfile
    from python.rl.dpo_trainer import load_preference_jsonl
    from python.rl.hindsight_relabeler import FlaggedSegment, RelabelConfig, RelabeledSegment, relabel_clip

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "clip_old"
        cdir.mkdir()
        rows = []
        for i in range(120):
            t = i * 0.1
            rows.append(
                {
                    "i": i,
                    "sim_t": t,
                    "pos": [0.0 if i < 60 else min(2.5, (i - 60) * 0.12), 10.0 * t, 0.0],
                    "yaw": 0.0,
                    "speed_mps": 10.0,
                    "yaw_rate": 0.0,
                    "damage": 0.0,
                    "steer": 0.0,
                    "throttle": 0.2,
                    "brake": 0.0,
                }
            )
        (cdir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        out = Path(td) / "new.jsonl"
        seg = FlaggedSegment(
            event_id="ev_old_001",
            clip_id="clip_old",
            severity="non_ideal",
            reason="lane_drift",
            frame_index=60,
            t_event=6.0,
        )
        relabel_clip(cdir, [seg], config=RelabelConfig(), out_path=out)
        old = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        old.pop("clip_dir", None)  # R2 schema
        old_path = Path(td) / "old.jsonl"
        old_path.write_text(json.dumps(old) + "\n", encoding="utf-8")

        loaded = load_preference_jsonl(old_path)
        assert len(loaded) == 1 and "clip_dir" not in loaded[0]
        assert loaded[0]["active_frame_indices"] and loaded[0]["burn_in_frame_indices"]
        restored = RelabeledSegment.from_dict(loaded[0])
        assert restored.clip_dir is None
        assert "clip_dir" not in restored.to_dict()

        res, calls, messages, changed = _r31_run(loaded)
        assert res.steps_run == 0 and res.records_used == 0
        assert res.skipped_no_clip == 1
        assert calls == [] and not changed and len(messages) == 1

        _write_r31_frames(cdir, list(loaded[0]["burn_in_frame_indices"][-3:]) + list(loaded[0]["active_frame_indices"][-2:]))
        repaired, repaired_calls, repaired_msgs, _ = _r31_run([dict(loaded[0], clip_dir=str(cdir))])
        assert repaired.steps_run == 1 and repaired.records_used == 1
        assert repaired.skipped_no_clip == 0 and repaired_msgs == [] and repaired_calls


def test_r31_invalid_canvas_and_training_frame_guard() -> None:
    import tempfile
    import python.rl.dpo_trainer as dpo_mod
    import python.train.scene_loader as loader

    orig_canvas = loader.load_canvas
    orig_guard = dpo_mod._require_positive_active_frames
    guarded: list[int] = []

    def _guard(value: Any) -> int:
        guarded.append(orig_guard(value))
        return guarded[-1]

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        (cdir / "raw_layout.json").write_text(json.dumps({"raw_frames_per_dir": 1000}), encoding="utf-8")
        bad_values = [
            None,
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.full((192, 2272, 3), np.nan, dtype=np.float32),
            np.full((192, 2272, 3), np.inf, dtype=np.float32),
        ]
        try:
            for value in bad_values:
                loader.load_canvas = lambda *a, _v=value, **k: _v  # type: ignore[assignment]
                single = _r31_record(clip_dir=str(cdir), frame_index=1)
                single.pop("active_frame_indices")
                single.pop("burn_in_frame_indices")
                items, _ = dpo_mod._normalize_records(
                    [_r31_record(clip_dir=str(cdir)), single],
                    plan_steps=33,
                    canvas_h=192,
                    canvas_w=2272,
                    include_sim_rewind=True,
                )
                assert items == []
        finally:
            loader.load_canvas = orig_canvas  # type: ignore[assignment]

    dpo_mod._require_positive_active_frames = _guard  # type: ignore[assignment]
    try:
        res, _, _, _ = _r31_run([])
        assert res.steps_run == 0 and guarded == [1]
    finally:
        dpo_mod._require_positive_active_frames = orig_guard  # type: ignore[assignment]


# R3.2: direct helper defaults and boundary cases.
def test_r32_record_helper_default_rejects_missing_image() -> None:
    import inspect
    import python.rl.dpo_trainer as dpo_mod

    default = inspect.signature(dpo_mod._strip_tensor_from_record).parameters["allow_synthetic_strips"].default
    assert default is False
    with pytest.raises(dpo_mod._NoUsableClip):
        dpo_mod._strip_tensor_from_record({"segment_id": "no_image"}, 8, 16)


def test_r32_raw_frames_without_layout_are_skipped() -> None:
    import tempfile
    import python.rl.dpo_trainer as dpo_mod
    from python.train.scene_loader import load_canvas

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td) / "clip"
        cdir.mkdir()
        _write_r31_frames(cdir, range(2, 7))
        (cdir / "raw_layout.json").unlink()
        assert load_canvas(cdir, 5) is not None  # frames exist; only the layout file is missing
        seq = _r31_record(clip_dir=str(cdir))
        single = _r31_record(clip_dir=str(cdir), frame_index=5)
        single.pop("active_frame_indices")
        single.pop("burn_in_frame_indices")
        assert dpo_mod._load_clip_strip(seq, 5, 192, 2272) is None
        assert dpo_mod._load_clip_strip(single, 5, 192, 2272) is None
        ckpt = Path(td) / "out.pt"
        res, calls, messages, changed = _r31_run([seq, single], out_ckpt=ckpt)
        assert res.steps_run == 0 and res.records_used == 0
        assert res.skipped_no_clip == 2
        assert calls == [] and not changed and not ckpt.exists()
        assert len(messages) == 1, messages


def test_r32_frame_guard_rejects_bool() -> None:
    from python.rl.dpo_trainer import _require_positive_active_frames

    for value in (True, False):
        with pytest.raises(ValueError):
            _require_positive_active_frames(value)
    assert _require_positive_active_frames(1) == 1


def test_r32_vram_estimate_equal_to_budget_is_allowed() -> None:
    import python.rl.dpo_trainer as dpo_mod

    budget = 1024 ** 3  # 1 GiB, exactly representable
    orig = dpo_mod.estimate_dpo_vram_bytes
    try:
        dpo_mod.estimate_dpo_vram_bytes = lambda *a, **k: budget  # type: ignore[assignment]
        res, _, _, _ = _r31_run([], max_vram_gb=1.0)
        assert res.steps_run == 0
        dpo_mod.estimate_dpo_vram_bytes = lambda *a, **k: budget + 1  # type: ignore[assignment]
        with pytest.raises(MemoryError):
            _r31_run([], max_vram_gb=1.0)
    finally:
        dpo_mod.estimate_dpo_vram_bytes = orig  # type: ignore[assignment]
