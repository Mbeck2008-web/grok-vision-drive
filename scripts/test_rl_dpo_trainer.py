"""Fail-first offline tests for Closed-Loop RL Phase 3a: DPO + SFT trajectory trainer.

Covers:
  1. Default-OFF opt-in safety (zero parameter mutation, zero file writes)
  2. Config validation (beta, lr, weights, VRAM<=4GB, RSS<=12GB hard caps)
  3. Preference energy & DPO loss math (sign, margin monotonicity, NaN/mask guards, ref-anchor)
  4. SceneNet(plan_head=True) compatibility, gradient flow, and default-OFF SceneNet parity
  5. needs_sim_rewind exclusion by default + opt-in inclusion
  6. Deterministic CPU smoke-train on synthetic mixed (clean + mistake) records:
     loss drops, chosen-vs-rejected margin improves, atomic checkpoint round-trip
  7. VRAM <= 4 GB & RSS <= 12 GB budget guardrails (both pass & hard-cap rejection)
  8. Real recorded BeamNG clip smoke-train (clip_000_cut_in_west_coast_usa + clip015):
     real 8-cam stitched canvases + real #381 plan_labels trajectories -> loss drops & margin improves
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import gvd_test_env  # noqa: E402

REAL_CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
REAL_CLIP015 = Path("/workspace/rv-preview/v2src/clip015")


def _torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def _make_synthetic_record(
    *,
    kind: str = "mistake",
    seed: int = 0,
    x_chosen: float = 0.0,
    x_rejected: float = 2.5,
    a_lat_chosen: float = 0.1,
    a_lat_rejected: float = 2.8,
    needs_sim_rewind: bool = False,
    canvas_h: int = 192,
    canvas_w: int = 2272,
) -> dict:
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS, PLAN_T_IDXS

    rng = np.random.default_rng(seed)
    t_arr = np.asarray(PLAN_T_IDXS, dtype=np.float32)

    chosen_traj = np.zeros((PLAN_STEPS, PLAN_FEAT), dtype=np.float32)
    chosen_traj[:, 0] = x_chosen
    chosen_traj[:, 1] = 10.0 * t_arr
    chosen_traj[:, 2] = 0.0
    chosen_traj[:, 3] = 10.0

    rec: dict = {
        "segment_id": f"syn_{kind}_{seed}",
        "kind": kind,
        "needs_sim_rewind": needs_sim_rewind,
        "strip": rng.uniform(0.0, 1.0, size=(3, canvas_h, canvas_w)).astype(np.float32),
        "dt": 0.2,
        "steer_lookahead_s": 0.3,
        "accel_lookahead_s": 0.5,
        "chosen": {
            "plan_traj": chosen_traj,
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.asarray([a_lat_chosen, 0.0], dtype=np.float32),
            "plan_action_valid": np.asarray([1.0, 1.0], dtype=np.float32),
        },
    }
    if kind == "mistake":
        rej_traj = chosen_traj.copy()
        rej_traj[:, 0] = x_rejected * (t_arr / 10.0)
        rej_traj[:, 2] = 0.35
        rec["rejected"] = {
            "plan_traj": rej_traj,
            "plan_mask": np.ones((PLAN_STEPS,), dtype=np.float32),
            "plan_action": np.asarray([a_lat_rejected, -1.5], dtype=np.float32),
            "plan_action_valid": np.asarray([1.0, 1.0], dtype=np.float32),
        }
    return rec


def test_default_off_opt_in_is_noop() -> None:
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_default_off_opt_in_is_noop", "torch not installed")
        return
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.scene_net import SceneNet

    cfg = DPOTrainerConfig()
    assert cfg.enabled is False, "DPOTrainerConfig must default to enabled=False"

    torch.manual_seed(7)
    net = SceneNet(plan_head=True)
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    recs = [_make_synthetic_record(kind="mistake", seed=1)]

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "should_not_exist.pt"
        cfg_off = DPOTrainerConfig(enabled=False, out_ckpt=ckpt_path)
        res = train_dpo(net, recs, config=cfg_off)
        assert res.enabled is False
        assert res.steps_run == 0
        assert not ckpt_path.exists(), "disabled trainer must not write checkpoint"

    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k]), f"disabled trainer mutated parameter {k}"
    print("PASS test_default_off_opt_in_is_noop")


def test_config_validation() -> None:
    from python.rl.dpo_trainer import DPOTrainerConfig

    bad_kwargs = [
        {"beta": 0.0},
        {"beta": -1.0},
        {"beta": float("nan")},
        {"lr": 0.0},
        {"lr": -1e-4},
        {"batch_size": 0},
        {"epochs": 0},
        {"dpo_weight": -0.1},
        {"supervised_weight": -0.1},
        {"dpo_weight": 0.0, "supervised_weight": 0.0},
        {"action_weight": -1.0},
        {"max_vram_gb": 0.0},
        {"max_vram_gb": 4.5},
        {"max_rss_gb": 0.0},
        {"max_rss_gb": 12.5},
        {"grad_clip_norm": -1.0},
    ]
    for kw in bad_kwargs:
        try:
            DPOTrainerConfig(**kw)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")

    # Valid default and valid enabled
    c_ok = DPOTrainerConfig(enabled=True, beta=0.25, lr=1e-3, max_vram_gb=4.0, max_rss_gb=12.0)
    assert c_ok.enabled is True
    print("PASS test_config_validation")


def test_dpo_loss_math_and_nan_guards() -> None:
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_dpo_loss_math_and_nan_guards", "torch not installed")
        return
    from python.rl.dpo_trainer import compute_dpo_plan_loss, plan_energy
    from python.train.plan_labels import PLAN_FEAT, PLAN_STEPS

    chosen_t = torch.zeros((2, PLAN_STEPS, PLAN_FEAT), dtype=torch.float32)
    chosen_m = torch.ones((2, PLAN_STEPS), dtype=torch.float32)
    chosen_a = torch.zeros((2, 2), dtype=torch.float32)
    chosen_av = torch.ones((2, 2), dtype=torch.float32)

    rej_t = torch.full((2, PLAN_STEPS, PLAN_FEAT), 3.0, dtype=torch.float32)
    rej_m = torch.ones((2, PLAN_STEPS), dtype=torch.float32)
    rej_a = torch.full((2, 2), 3.0, dtype=torch.float32)
    rej_av = torch.ones((2, 2), dtype=torch.float32)

    # Prediction matching chosen must have LOWER energy than matching rejected
    pred_good_t = chosen_t.clone().requires_grad_(True)
    pred_good_a = chosen_a.clone().requires_grad_(True)
    pred_bad_t = rej_t.clone().requires_grad_(True)
    pred_bad_a = rej_a.clone().requires_grad_(True)

    e_good_c = plan_energy(pred_good_t, pred_good_a, chosen_t, chosen_m, chosen_a, chosen_av)
    e_good_r = plan_energy(pred_good_t, pred_good_a, rej_t, rej_m, rej_a, rej_av)
    assert float(e_good_c.mean().detach().item()) < float(e_good_r.mean().detach().item())

    # Reference at midpoint (1.5)
    ref_t = torch.full((2, PLAN_STEPS, PLAN_FEAT), 1.5, dtype=torch.float32)
    ref_a = torch.full((2, 2), 1.5, dtype=torch.float32)

    out_good = compute_dpo_plan_loss(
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
        is_pair=torch.tensor([True, True]),
        ref_traj=ref_t,
        ref_action=ref_a,
        beta=0.5,
        dpo_weight=1.0,
        supervised_weight=0.5,
    )
    out_bad = compute_dpo_plan_loss(
        pred_traj=pred_bad_t,
        pred_action=pred_bad_a,
        chosen_traj=chosen_t,
        chosen_mask=chosen_m,
        chosen_action=chosen_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([True, True]),
        ref_traj=ref_t,
        ref_action=ref_a,
        beta=0.5,
        dpo_weight=1.0,
        supervised_weight=0.5,
    )
    assert float(out_good["loss"].detach().item()) < float(out_bad["loss"].detach().item()), "chosen prediction must yield lower DPO loss"
    assert float(out_good["raw_margin"].detach().item()) > 0.0
    assert float(out_bad["raw_margin"].detach().item()) < 0.0
    assert float(out_good["dpo_margin"].detach().item()) > float(out_bad["dpo_margin"].detach().item())
    # Exact weighted sum (guards both dpo_weight and supervised_weight terms)
    assert float(out_bad["dpo_loss"].detach().item()) > 0.0
    assert float(out_bad["sft_loss"].detach().item()) > 0.0
    expected_bad = 1.0 * float(out_bad["dpo_loss"].detach().item()) + 0.5 * float(out_bad["sft_loss"].detach().item())
    assert math.isclose(float(out_bad["loss"].detach().item()), expected_bad, rel_tol=1e-5, abs_tol=1e-6)
    # NaN in prediction itself at a masked-out step must remain finite
    pred_nan_pt = chosen_t.clone()
    pred_nan_pt[0, 5, 0] = float("nan")
    mask_zero_5 = chosen_m.clone()
    mask_zero_5[0, 5] = 0.0
    e_nan_pt = plan_energy(pred_nan_pt, chosen_a, chosen_t, mask_zero_5, chosen_a, chosen_av)
    assert torch.isfinite(e_nan_pt).all(), "NaN in pred_traj must be masked safely"

    # NaN target masking: must remain finite and produce finite gradients
    nan_t = chosen_t.clone()
    nan_t[0, 5, 1] = float("nan")
    nan_a = chosen_a.clone()
    nan_a[1, 0] = float("inf")
    pred_n_t = torch.full((2, PLAN_STEPS, PLAN_FEAT), 0.5, requires_grad=True)
    pred_n_a = torch.full((2, 2), 0.5, requires_grad=True)
    out_nan = compute_dpo_plan_loss(
        pred_traj=pred_n_t,
        pred_action=pred_n_a,
        chosen_traj=nan_t,
        chosen_mask=chosen_m,
        chosen_action=nan_a,
        chosen_action_valid=chosen_av,
        rejected_traj=rej_t,
        rejected_mask=rej_m,
        rejected_action=rej_a,
        rejected_action_valid=rej_av,
        is_pair=torch.tensor([True, False]),
        ref_traj=ref_t,
        ref_action=ref_a,
        beta=0.5,
    )
    assert torch.isfinite(out_nan["loss"])
    out_nan["loss"].backward()
    assert pred_n_t.grad is not None and torch.isfinite(pred_n_t.grad).all()
    assert pred_n_a.grad is not None and torch.isfinite(pred_n_a.grad).all()
    print("PASS test_dpo_loss_math_and_nan_guards")


def test_requires_plan_head_and_sim_rewind_filtering() -> None:
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_requires_plan_head_and_sim_rewind_filtering", "torch not installed")
        return
    from python.rl.dpo_trainer import DPOTrainerConfig, train_dpo
    from python.train.scene_net import SceneNet

    # SceneNet without plan_head must raise ValueError immediately even with empty records
    net_no_plan = SceneNet(plan_head=False)
    try:
        train_dpo(net_no_plan, [], config=DPOTrainerConfig(enabled=True, epochs=1))
    except ValueError as exc:
        assert "plan_head" in str(exc)
    else:
        raise AssertionError("expected ValueError when SceneNet.plan_head is False")

    # needs_sim_rewind=True excluded by default, included when include_sim_rewind=True
    net = SceneNet(plan_head=True)
    rewind_only = [_make_synthetic_record(kind="mistake", seed=2, needs_sim_rewind=True)]
    res_skip = train_dpo(net, rewind_only, config=DPOTrainerConfig(enabled=True, epochs=1, plan_head_only=True))
    assert res_skip.steps_run == 0
    assert res_skip.records_skipped_rewind == 1
    assert res_skip.records_used == 0

    res_inc = train_dpo(
        net,
        rewind_only,
        config=DPOTrainerConfig(enabled=True, epochs=1, include_sim_rewind=True, plan_head_only=True),
    )
    assert res_inc.steps_run == 1
    assert res_inc.records_skipped_rewind == 0
    assert res_inc.records_used == 1
    print("PASS test_requires_plan_head_and_sim_rewind_filtering")


def test_vram_and_rss_budget_guardrails() -> None:
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_vram_and_rss_budget_guardrails", "torch not installed")
        return
    from python.rl.dpo_trainer import DPOTrainerConfig, estimate_dpo_vram_bytes, train_dpo
    from python.train.scene_net import SceneNet

    net = SceneNet(plan_head=True)
    est_bytes = estimate_dpo_vram_bytes(net, batch_size=2, use_ref_model=True, plan_head_only=False)
    est_no_ref = estimate_dpo_vram_bytes(net, batch_size=2, use_ref_model=False, plan_head_only=False)
    assert est_bytes > est_no_ref, "use_ref_model=True must account for frozen ref model bytes"
    est_gb = est_bytes / (1024.0 ** 3)
    assert 0.0 < est_gb <= 4.0, f"SceneNet DPO VRAM estimate {est_gb:.3f} GB exceeds 4 GB budget"

    # Tight VRAM and RSS caps must fail fast BEFORE training
    recs = [_make_synthetic_record(kind="mistake", seed=3)]
    try:
        train_dpo(net, recs, config=DPOTrainerConfig(enabled=True, epochs=1, max_vram_gb=1e-4))
    except MemoryError:
        pass
    else:
        raise AssertionError("expected MemoryError when estimated VRAM exceeds max_vram_gb")
    try:
        train_dpo(net, recs, config=DPOTrainerConfig(enabled=True, epochs=1, max_rss_gb=1e-4))
    except MemoryError:
        pass
    else:
        raise AssertionError("expected MemoryError when current RSS exceeds max_rss_gb")
    print(f"PASS test_vram_and_rss_budget_guardrails (est_vram={est_gb * 1024.0:.1f} MB)")


def test_synthetic_cpu_smoke_train_loss_drops_margin_improves_and_ckpt() -> None:
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_synthetic_cpu_smoke_train_loss_drops_margin_improves_and_ckpt", "torch not installed")
        return
    from python.rl.dpo_trainer import DPOTrainerConfig, load_dpo_checkpoint, train_dpo
    from python.train.scene_net import SceneNet

    torch.manual_seed(42)
    net = SceneNet(plan_head=True)
    # Bias plan_traj_head and plan_action_head slightly toward rejected initially
    # so improvement is unambiguous and fast on CPU.
    with torch.no_grad():
        net.plan_traj_head[-1].bias.fill_(1.5)
        net.plan_action_head[-1].bias.fill_(1.5)

    records = [
        _make_synthetic_record(kind="mistake", seed=10, x_chosen=0.0, x_rejected=3.0, a_lat_chosen=0.0, a_lat_rejected=3.0),
        _make_synthetic_record(kind="mistake", seed=11, x_chosen=0.1, x_rejected=3.2, a_lat_chosen=0.1, a_lat_rejected=3.2),
        _make_synthetic_record(kind="clean", seed=12, x_chosen=0.0, a_lat_chosen=0.0),
        _make_synthetic_record(kind="mistake", seed=13, x_chosen=-0.1, x_rejected=2.8, a_lat_chosen=-0.1, a_lat_rejected=2.8),
    ]

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "dpo_smoke.pt"
        cfg = DPOTrainerConfig(
            enabled=True,
            epochs=6,
            batch_size=2,
            lr=3e-3,
            beta=0.5,
            dpo_weight=1.0,
            supervised_weight=1.0,
            seed=123,
            plan_head_only=True,
            out_ckpt=ckpt_path,
        )
        res = train_dpo(net, records, config=cfg)

        assert res.enabled is True
        assert res.steps_run == 12
        assert res.records_used == 4
        assert res.pair_records == 3
        assert res.clean_records == 1
        assert res.final_loss < res.initial_loss, f"loss did not drop: {res.initial_loss:.4f} -> {res.final_loss:.4f}"
        assert res.final_raw_margin > res.initial_raw_margin, (
            f"margin did not improve: {res.initial_raw_margin:.4f} -> {res.final_raw_margin:.4f}"
        )
        assert res.estimated_vram_mb <= 4096.0
        assert res.peak_rss_mb <= 12288.0
        assert ckpt_path.is_file()

        # Reload checkpoint into fresh SceneNet(plan_head=True) and verify parity
        reloaded = SceneNet(plan_head=True).eval()
        meta = load_dpo_checkpoint(ckpt_path, reloaded)
        assert meta["plan_head"] is True
        net.eval()
        probe = torch.from_numpy(records[0]["strip"]).unsqueeze(0)
        with torch.no_grad():
            p1, _ = net(probe, 0.2, net.initial_state(batch=1))
            p2, _ = reloaded(probe, 0.2, reloaded.initial_state(batch=1))
        assert torch.allclose(p1.plan_traj, p2.plan_traj, atol=1e-6)
        assert torch.allclose(p1.plan_action, p2.plan_action, atol=1e-6)

        # Determinism check: identical seed + initial weights -> identical final loss
        torch.manual_seed(42)
        net_b = SceneNet(plan_head=True)
        with torch.no_grad():
            net_b.plan_traj_head[-1].bias.fill_(1.5)
            net_b.plan_action_head[-1].bias.fill_(1.5)
        res_b = train_dpo(net_b, records, config=DPOTrainerConfig(
            enabled=True, epochs=6, batch_size=2, lr=3e-3, beta=0.5,
            dpo_weight=1.0, supervised_weight=1.0, seed=123, plan_head_only=True,
        ))
        assert abs(res.final_loss - res_b.final_loss) < 1e-6
    print(
        f"PASS test_synthetic_cpu_smoke_train (loss {res.initial_loss:.3f}->{res.final_loss:.3f}, "
        f"margin {res.initial_raw_margin:.3f}->{res.final_raw_margin:.3f})"
    )


def test_real_beamng_clip_cpu_smoke_train() -> None:
    """CPU smoke-train on real recorded BeamNG clips (clip_000_cut_in_west_coast_usa + clip015)."""
    torch = _torch()
    if torch is None:
        gvd_test_env.skip_check("test_real_beamng_clip_cpu_smoke_train", "torch not installed")
        return
    if not ((REAL_CLIP000 / "state.jsonl").is_file() or (REAL_CLIP015 / "state.jsonl").is_file()):
        gvd_test_env.skip_check("test_real_beamng_clip_cpu_smoke_train", "no on-box /workspace/rv-preview clips present")
        return

    from python.rl.dpo_trainer import (
        DPOTrainerConfig,
        build_preference_records_from_clip,
        train_dpo,
    )
    from python.train.scene_net import SceneNet

    records = []
    if (REAL_CLIP000 / "state.jsonl").is_file():
        r0 = build_preference_records_from_clip(REAL_CLIP000, max_records=4, use_real_canvas=True)
        assert len(r0) >= 2, "expected real canvas records from clip_000"
        assert any(r.get("has_real_canvas") for r in r0), "clip_000 must load real 8-cam canvas"
        records.extend(r0)
    if (REAL_CLIP015 / "state.jsonl").is_file():
        r15 = build_preference_records_from_clip(REAL_CLIP015, max_records=2, use_real_canvas=False)
        assert len(r15) >= 2, "expected real state.jsonl records from clip015"
        records.extend(r15)

    torch.manual_seed(99)
    net = SceneNet(plan_head=True)
    # Start slightly off-target so loss/margin trajectory on real clip labels is unambiguous
    with torch.no_grad():
        net.plan_traj_head[-1].bias.fill_(1.0)
        net.plan_action_head[-1].bias.fill_(1.0)

    cfg = DPOTrainerConfig(
        enabled=True,
        epochs=5,
        batch_size=2,
        lr=3e-3,
        beta=0.5,
        dpo_weight=1.0,
        supervised_weight=1.0,
        seed=99,
        plan_head_only=True,
    )
    res = train_dpo(net, records, config=cfg)
    assert res.steps_run > 0
    assert res.final_loss < res.initial_loss, (
        f"real-clip loss did not drop: {res.initial_loss:.4f} -> {res.final_loss:.4f}"
    )
    assert res.final_raw_margin > res.initial_raw_margin, (
        f"real-clip chosen-vs-rejected margin did not improve: {res.initial_raw_margin:.4f} -> {res.final_raw_margin:.4f}"
    )
    assert res.estimated_vram_mb <= 4096.0
    assert res.peak_rss_mb <= 12288.0
    print(
        f"PASS test_real_beamng_clip_cpu_smoke_train (n={len(records)}, "
        f"loss {res.initial_loss:.3f}->{res.final_loss:.3f}, "
        f"margin {res.initial_raw_margin:.3f}->{res.final_raw_margin:.3f}, "
        f"vram={res.estimated_vram_mb:.1f}MB, rss={res.peak_rss_mb:.1f}MB)"
    )


def main() -> int:
    tests = [
        test_default_off_opt_in_is_noop,
        test_config_validation,
        test_dpo_loss_math_and_nan_guards,
        test_requires_plan_head_and_sim_rewind_filtering,
        test_vram_and_rss_budget_guardrails,
        test_synthetic_cpu_smoke_train_loss_drops_margin_improves_and_ckpt,
        test_real_beamng_clip_cpu_smoke_train,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} RL DPO trainer tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
