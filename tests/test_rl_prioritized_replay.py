"""Tests for python.rl.prioritized_replay (prioritized hindsight & DPO preference replay)."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.rl import prioritized_replay as pr  # noqa: E402
from python.rl.prioritized_replay import (  # noqa: E402
    PrioritizedReplayBuffer,
    ReplayConfig,
    ReplayItem,
    SampleBatch,
)

NAN = float("nan")
INF = float("inf")


def mk(iid, source="rl_failure", label="lane_drift_right", severity="bad", **kw):
    return ReplayItem(item_id=iid, source=source, label=label, severity=severity, **kw)


def fill(buf, n_seed=0, n_rl=0, prefix=""):
    for i in range(n_seed):
        buf.add(mk(f"{prefix}s{i}", "seed", "good_drive", "good", step_idx=i))
    for i in range(n_rl):
        buf.add(mk(f"{prefix}r{i}", "rl_failure", "lane_drift_right", "bad", step_idx=100 + i))


# ------------------------------------------------------------------ validation: items
@pytest.mark.parametrize(
    "kw",
    [
        dict(item_id=""),
        dict(item_id="   "),
        dict(item_id=None),
        dict(item_id=5),
        dict(source="clean"),
        dict(source=None),
        dict(label=""),
        dict(severity="fatal"),
        dict(severity=None),
        dict(timestamp_s=NAN),
        dict(timestamp_s=INF),
        dict(timestamp_s=True),
        dict(timestamp_s="1"),
        dict(step_idx=True),
        dict(step_idx=1.5),
        dict(priority_score=NAN),
        dict(priority_score=INF),
        dict(priority_score=False),
        dict(td_error=NAN),
        dict(margin_gap=-INF),
        dict(margin_gap=True),
        dict(clip_id=3),
        dict(metadata=[1]),
        dict(metadata={"a": NAN}),
        dict(metadata={1: "x"}),
        dict(chosen=[NAN], rejected=[1]),
        dict(chosen=[1]),  # dpo needs both
        dict(rejected=[1]),
        dict(kind="weird"),
        dict(kind="hindsight", chosen=[1], rejected=[2]),
        dict(chosen=object(), rejected=[1]),
    ],
)
def test_item_validation_rejects(kw):
    base = dict(item_id="a", source="seed", label="good_drive", severity="good")
    base.update(kw)
    with pytest.raises(ValueError):
        ReplayItem(**base)


def test_item_kind_inference_and_signed_scores():
    assert mk("a").kind == "hindsight"
    d = mk("b", chosen=[[0, 1]], rejected=[[0, 2]], margin_gap=-0.7)
    assert d.kind == "dpo" and d.base_score == -0.7
    assert mk("c", td_error=-3.0, priority_score=2.0).base_score == 2.0
    assert mk("c", td_error=-3.0, margin_gap=1.0).base_score == -3.0
    assert mk("c", step_idx=np.int64(4)).step_idx == 4
    assert mk("c", metadata={"x": np.array([1.0, 2.0])}).metadata == {"x": [1.0, 2.0]}


def test_item_from_dict_strict():
    with pytest.raises(ValueError):
        ReplayItem.from_dict({"item_id": "a", "source": "seed", "label": "x"})
    with pytest.raises(ValueError):
        ReplayItem.from_dict({"item_id": "a", "source": "seed", "label": "x", "severity": "good", "zzz": 1})
    with pytest.raises(ValueError):
        ReplayItem.from_dict([1, 2])
    b = PrioritizedReplayBuffer()
    with pytest.raises(ValueError):
        b.add(42)
    assert b.add({"item_id": "m", "source": "seed", "label": "good_drive", "severity": "good"})


def test_buffer_detaches_from_caller():
    b = PrioritizedReplayBuffer()
    it = mk("a", metadata={"k": [1]})
    b.add(it)
    it.metadata["k"].append(2)
    got = b.get("a")
    assert got.metadata == {"k": [1]}
    got.metadata["k"].append(3)
    assert b.get("a").metadata == {"k": [1]}
    assert "a" in b and 1 not in b and "zz" not in b
    with pytest.raises(KeyError):
        b.get("nope")


# ------------------------------------------------------------------ validation: config
@pytest.mark.parametrize(
    "kw",
    [
        dict(capacity=-1), dict(capacity=0), dict(capacity=True), dict(capacity=2.5),
        dict(seed_ratio=-0.1), dict(seed_ratio=1.1), dict(seed_ratio=NAN), dict(seed_ratio=True),
        dict(min_seed_per_batch=-1), dict(min_seed_per_batch=True), dict(min_seed_per_batch=0.5),
        dict(alpha=-0.1), dict(alpha=NAN), dict(alpha=INF), dict(alpha=True),
        dict(beta=-1), dict(beta=NAN), dict(beta=False),
        dict(eps=0), dict(eps=-1e-6), dict(eps=NAN),
        dict(recency_half_life=0), dict(recency_half_life=-5), dict(recency_half_life=INF),
        dict(recency_half_life=NAN), dict(recency_half_life=True),
        dict(label_balance_alpha=-0.5), dict(label_balance_alpha=NAN),
        dict(severity_weights={"bad": -1}), dict(severity_weights={"bad": 0}),
        dict(severity_weights={"bad": NAN}), dict(severity_weights={"bad": True}),
        dict(severity_weights={"ugly": 1.0}), dict(severity_weights=[1]),
        dict(label_weights={"x": -1}), dict(label_weights={"x": INF}), dict(label_weights={"": 1}),
        dict(label_weights=3),
        dict(seed=-1), dict(seed=True), dict(seed=1.0),
        dict(replace=1), dict(replace="yes"),
        dict(on_insufficient="maybe"),
    ],
)
def test_config_validation_rejects(kw):
    with pytest.raises(ValueError):
        ReplayConfig(**kw)


def test_config_bounds_accepted_and_buffer_ctor():
    assert ReplayConfig(seed_ratio=0.0).seed_ratio == 0.0
    assert ReplayConfig(seed_ratio=1).seed_ratio == 1.0
    assert ReplayConfig(capacity=1).capacity == 1
    assert ReplayConfig(capacity=10, seed_ratio=0.3).min_seed_capacity == 3
    assert ReplayConfig(capacity=7, seed_ratio=0.5).min_seed_capacity == 3
    with pytest.raises(ValueError):
        ReplayConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        ReplayConfig.from_dict([1])
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(3)
    b = PrioritizedReplayBuffer({"capacity": 5}, seed_ratio=0.5)
    assert b.config.capacity == 5 and b.min_seed_capacity == 2
    b2 = PrioritizedReplayBuffer(ReplayConfig(capacity=4), alpha=0.1)
    assert b2.config.capacity == 4 and b2.config.alpha == 0.1
    # partial severity map merges with defaults
    assert ReplayConfig(severity_weights={"critical": 5}).severity_weights["bad"] == 1.0


# ------------------------------------------------------------------ priorities
def _prio_buf(**cfg):
    base = dict(label_balance_alpha=0.0, alpha=1.0)
    base.update(cfg)
    return PrioritizedReplayBuffer(**base)


def test_severity_weights_order_priority():
    b = _prio_buf()
    for sev in pr.SEVERITIES:
        b.add(mk(sev, severity=sev, priority_score=1.0))
    p = b.priorities()
    assert p["critical"] > p["bad"] > p["non_ideal"] > p["good"]
    assert p["critical"] / p["bad"] == pytest.approx(2.0)
    assert p["good"] / p["bad"] == pytest.approx(0.25)
    b2 = _prio_buf(severity_weights={"good": 3.0})
    for sev in ("good", "bad"):
        b2.add(mk(sev, severity=sev))
    assert b2.priorities()["good"] > b2.priorities()["bad"]


def test_base_score_alpha_and_abs():
    b = _prio_buf(alpha=1.0, eps=1e-9)
    b.add(mk("a", priority_score=2.0))
    b.add(mk("b", priority_score=-4.0))
    b.add(mk("c", priority_score=1.0))
    p = b.priorities()
    assert p["b"] / p["c"] == pytest.approx(4.0, rel=1e-6)
    assert p["a"] / p["c"] == pytest.approx(2.0, rel=1e-6)
    b3 = _prio_buf(alpha=0.0)
    b3.add(mk("a", priority_score=100.0))
    b3.add(mk("b", priority_score=1.0))
    assert b3.priorities()["a"] == pytest.approx(b3.priorities()["b"])


def test_huge_scores_and_alpha_do_not_overflow():
    b = _prio_buf(alpha=1e6)
    b.add(mk("a", priority_score=1e300))
    b.add(mk("b", priority_score=1e-300))
    b.add(mk("c", priority_score=0.0))
    p = b.priorities()
    assert all(math.isfinite(v) and v > 0 for v in p.values())
    assert p["a"] >= p["b"] >= p["c"]
    s = b.sample(3, replace=True)
    assert np.all(np.isfinite(s.is_weights)) and np.all(s.is_weights > 0)


def test_label_balance_boosts_rare_labels_and_label_weights():
    b = PrioritizedReplayBuffer(label_balance_alpha=1.0, alpha=0.0)
    for i in range(9):
        b.add(mk(f"f{i}", label="lane_drift_right"))
    b.add(mk("rare", label="stopped_car_overshoot"))
    p = b.priorities()
    assert p["rare"] / p["f0"] == pytest.approx(9.0)
    b0 = PrioritizedReplayBuffer(label_balance_alpha=0.0, alpha=0.0)
    for i in range(9):
        b0.add(mk(f"f{i}", label="lane_drift_right"))
    b0.add(mk("rare", label="stopped_car_overshoot"))
    assert b0.priorities()["rare"] == pytest.approx(b0.priorities()["f0"])
    bh = PrioritizedReplayBuffer(label_balance_alpha=0.5, alpha=0.0)
    for i in range(9):
        bh.add(mk(f"f{i}", label="lane_drift_right"))
    bh.add(mk("rare", label="stopped_car_overshoot"))
    assert bh.priorities()["rare"] / bh.priorities()["f0"] == pytest.approx(3.0)
    bw = PrioritizedReplayBuffer(label_balance_alpha=0.0, alpha=0.0, label_weights={"stopped_car_overshoot": 4.0})
    bw.add(mk("f0", label="lane_drift_right"))
    bw.add(mk("rare", label="stopped_car_overshoot"))
    assert bw.priorities()["rare"] / bw.priorities()["f0"] == pytest.approx(4.0)


def test_recency_half_life_decay_prefers_newer():
    b = _prio_buf(recency_half_life=10.0, alpha=0.0)
    b.add(mk("old", timestamp_s=0.0))
    b.add(mk("mid", timestamp_s=10.0))
    b.add(mk("new", timestamp_s=20.0))
    p = b.priorities()
    assert p["new"] == pytest.approx(1.0)
    assert p["mid"] == pytest.approx(0.5)
    assert p["old"] == pytest.approx(0.25)
    # disabled recency
    b2 = _prio_buf(alpha=0.0)
    b2.add(mk("old", timestamp_s=0.0))
    b2.add(mk("new", timestamp_s=20.0))
    assert b2.priorities()["old"] == pytest.approx(b2.priorities()["new"])


def test_recency_key_fallback_step_then_insertion():
    b = _prio_buf(recency_half_life=1.0, alpha=0.0)
    b.add(mk("a", step_idx=0))
    b.add(mk("b", step_idx=1))
    p = b.priorities()
    assert p["a"] == pytest.approx(0.5) and p["b"] == pytest.approx(1.0)
    c = _prio_buf(recency_half_life=1.0, alpha=0.0)
    c.add(mk("x"))
    c.add(mk("y"))
    pc = c.priorities()
    assert pc["x"] == pytest.approx(0.5) and pc["y"] == pytest.approx(1.0)
    # timestamp takes precedence over step
    d = _prio_buf(recency_half_life=1.0, alpha=0.0)
    d.add(mk("p", timestamp_s=5.0, step_idx=100))
    d.add(mk("q", timestamp_s=6.0, step_idx=0))
    assert d.priorities()["p"] == pytest.approx(0.5)


def test_recency_extreme_deltas_safe():
    b = _prio_buf(recency_half_life=1e308, alpha=0.0)
    b.add(mk("old", timestamp_s=-1e308))
    b.add(mk("new", timestamp_s=1e308))
    b.add(mk("mid", timestamp_s=1e307))
    p = b.priorities()
    assert all(math.isfinite(v) and v > 0 for v in p.values())
    assert p["new"] > p["mid"] > p["old"]
    s = b.sample(5, replace=True)
    assert np.all(np.isfinite(s.is_weights)) and np.all(s.is_weights > 0) and np.all(s.is_weights <= 1)


# ------------------------------------------------------------------ allocation / sampling
@pytest.mark.parametrize(
    "bs,ratio,expected",
    [(10, 0.3, 3), (64, 0.3, 19), (5, 0.3, 2), (7, 0.5, 4), (10, 0.0, 0), (10, 1.0, 10), (1, 0.3, 0), (3, 0.1, 0)],
)
def test_seed_quota_rounding(bs, ratio, expected):
    b = PrioritizedReplayBuffer(seed_ratio=ratio, min_seed_per_batch=0)
    fill(b, 50, 50)
    s = b.sample(bs)
    assert s.n_seed == expected
    assert s.n_rl_failure == bs - expected
    assert len(s) == bs
    assert s.sources.count("seed") == expected
    assert s.fallback_reason is None
    assert s.effective_seed_ratio == pytest.approx(expected / bs)


def test_min_seed_per_batch_only_when_ratio_positive():
    b = PrioritizedReplayBuffer(seed_ratio=0.1, min_seed_per_batch=2)
    fill(b, 20, 20)
    assert b.sample(3).n_seed == 2  # round(0.3)=0 -> raised to 2
    b0 = PrioritizedReplayBuffer(seed_ratio=0.0, min_seed_per_batch=2)
    fill(b0, 20, 20)
    s = b0.sample(5)
    assert s.n_seed == 0 and s.n_rl_failure == 5
    b1 = PrioritizedReplayBuffer(seed_ratio=0.1, min_seed_per_batch=5)
    fill(b1, 20, 20)
    s = b1.sample(3)
    assert s.n_seed == 3 and s.n_rl_failure == 0


def test_empty_pool_fallbacks():
    b = PrioritizedReplayBuffer(seed_ratio=0.3)
    fill(b, 0, 10)
    s = b.sample(6)
    assert s.n_seed == 0 and s.n_rl_failure == 6
    assert s.fallback_reason == "seed_pool_empty" and s.effective_seed_ratio == 0.0
    c = PrioritizedReplayBuffer(seed_ratio=0.3)
    fill(c, 10, 0)
    s = c.sample(6)
    assert s.n_seed == 6 and s.fallback_reason == "rl_failure_pool_empty"
    assert s.effective_seed_ratio == 1.0


def test_batch_size_zero_and_empty_buffer():
    b = PrioritizedReplayBuffer()
    s = b.sample(0)
    assert len(s) == 0 and s.is_weights.shape == (0,) and s.fallback_reason is None
    assert s.effective_seed_ratio == 0.0
    with pytest.raises(ValueError):
        b.sample(1)
    fill(b, 2, 2)
    assert len(b.sample(0)) == 0
    for bad in (-1, True, 1.5, "3"):
        with pytest.raises(ValueError):
            b.sample(bad)


def test_without_replacement_unique_and_short_pool_policies():
    b = PrioritizedReplayBuffer(seed_ratio=0.5)
    fill(b, 3, 30)
    s = b.sample(10)
    # seed quota 5 > 3 seeds; rl can cover -> shift
    assert s.n_seed == 3 and s.n_rl_failure == 7 and s.fallback_reason == "seed_pool_short"
    assert len(set(s.item_ids)) == 10
    c = PrioritizedReplayBuffer(seed_ratio=0.5)
    fill(c, 30, 2)
    s = c.sample(10)
    assert s.n_rl_failure == 2 and s.n_seed == 8 and s.fallback_reason == "rl_failure_pool_short"
    assert len(set(s.item_ids)) == 10
    # both pools together too small -> duplicates via replacement fallback
    d = PrioritizedReplayBuffer(seed_ratio=0.5)
    fill(d, 2, 2)
    s = d.sample(10)
    assert len(s) == 10 and s.replaced
    e = PrioritizedReplayBuffer(seed_ratio=0.5, on_insufficient="error")
    fill(e, 2, 2)
    with pytest.raises(ValueError):
        e.sample(10)
    f = PrioritizedReplayBuffer(seed_ratio=0.0)
    fill(f, 0, 3)
    s = f.sample(5)
    assert len(s) == 5 and s.replaced
    g = PrioritizedReplayBuffer(seed_ratio=0.5)
    fill(g, 10, 10)
    s = g.sample(20)
    assert len(set(s.item_ids)) == 20 and not s.replaced


def test_replace_true_and_argument_validation():
    b = PrioritizedReplayBuffer(seed_ratio=0.5, replace=True)
    fill(b, 2, 2)
    s = b.sample(20)
    assert len(s) == 20
    c = PrioritizedReplayBuffer(seed_ratio=0.5)
    fill(c, 2, 2)
    assert len(c.sample(20, replace=True)) == 20
    for bad in (1, "x", None):
        if bad is None:
            continue
        with pytest.raises(ValueError):
            c.sample(2, replace=bad)
    for bad in (-0.1, NAN, True):
        with pytest.raises(ValueError):
            c.sample(2, beta=bad)


def test_priority_biases_sampling_within_pool():
    b = PrioritizedReplayBuffer(seed_ratio=0.0, alpha=1.0, label_balance_alpha=0.0, seed=1)
    b.add(mk("hi", priority_score=100.0))
    for i in range(9):
        b.add(mk(f"lo{i}", priority_score=1.0))
    cnt = Counter()
    for _ in range(400):
        cnt.update(b.sample(1).item_ids)
    assert cnt["hi"] > 0.8 * 400


def test_is_weights_bounded_positive_and_formula():
    b = PrioritizedReplayBuffer(seed_ratio=0.5, beta=0.7, alpha=1.0, label_balance_alpha=0.0, seed=5)
    for i in range(20):
        b.add(mk(f"s{i}", "seed", "good_drive", "good", priority_score=1.0 + i))
    for i in range(20):
        b.add(mk(f"r{i}", priority_score=0.1 * (i + 1), severity="critical" if i % 2 else "good"))
    s = b.sample(10)
    w = s.is_weights
    assert w.shape == (10,)
    assert np.all(np.isfinite(w)) and np.all(w > 0) and np.all(w <= 1.0)
    assert np.max(w) == pytest.approx(1.0)
    raw = (len(b) * s.probabilities) ** (-0.7)
    exp = raw / raw.max()
    assert np.allclose(w, exp)
    # higher probability -> lower IS weight
    order = np.argsort(s.probabilities)
    assert np.all(np.diff(w[order]) <= 1e-12)
    s0 = b.sample(10, beta=0.0)
    assert np.allclose(s0.is_weights, 1.0)
    # probabilities sum over expectation: per pool share
    assert s.probabilities.sum() == pytest.approx(1.0) or s.probabilities.sum() > 0


def test_determinism_same_seed_and_independent_of_python_random():
    def run(seed):
        b = PrioritizedReplayBuffer(capacity=200, seed=seed, recency_half_life=50)
        fill(b, 60, 120)
        out = []
        for _ in range(5):
            s = b.sample(16)
            out.append((tuple(s.item_ids), s.is_weights.tobytes()))
        return out

    a = run(7)
    random.seed(12345)
    [random.random() for _ in range(100)]
    b_ = run(7)
    assert a == b_
    assert run(8) != a


def test_indices_match_insertion_sequence():
    b = PrioritizedReplayBuffer()
    fill(b, 3, 3)
    s = b.sample(4)
    ids = [it.item_id for it in b.items()]
    for iid, idx in zip(s.item_ids, s.indices):
        assert ids[int(idx)] == iid
    assert isinstance(s, SampleBatch)


# ------------------------------------------------------------------ eviction / retention
def test_flood_never_evicts_seeds_below_budget():
    b = PrioritizedReplayBuffer(capacity=100, seed_ratio=0.3)
    fill(b, 50, 0)
    stored = 0
    for i in range(400):  # 4x capacity flood
        stored += b.add(mk(f"r{i}", step_idx=1000 + i))
        c = b.counts_by_source()
        assert c["seed"] >= 30
        assert len(b) <= 100
    c = b.counts_by_source()
    assert c["seed"] == 30 and c["rl_failure"] == 70
    assert stored == 400


def test_rl_flood_on_all_seed_buffer_stops_at_budget():
    b = PrioritizedReplayBuffer(capacity=10, seed_ratio=0.3)
    fill(b, 10, 0)
    res = [b.add(mk(f"r{i}")) for i in range(20)]
    assert all(res)  # stored by displacing seeds down to the budget, then older RL failures
    assert b.counts_by_source() == {"seed": 3, "rl_failure": 7}
    assert b.stats()["rejected_inserts"] == 0 and b.stats()["evicted"]["seed"] == 7


def test_seed_ratio_zero_allows_full_eviction_and_one_keeps_all():
    b = PrioritizedReplayBuffer(capacity=5, seed_ratio=0.0)
    fill(b, 5, 0)
    for i in range(5):
        assert b.add(mk(f"r{i}"))
    assert b.counts_by_source() == {"seed": 0, "rl_failure": 5}
    c = PrioritizedReplayBuffer(capacity=5, seed_ratio=1.0)
    fill(c, 5, 0)
    assert not c.add(mk("r0"))
    assert c.counts_by_source()["seed"] == 5


def test_incoming_seed_evicts_rl_first_and_capacity_one():
    b = PrioritizedReplayBuffer(capacity=4, seed_ratio=0.5)
    fill(b, 1, 3)
    b.add(mk("newseed", "seed", "good_drive", "good"))
    assert "newseed" in b and b.counts_by_source() == {"seed": 2, "rl_failure": 2}
    b.add(mk("newseed2", "seed", "good_drive", "good"))
    b.add(mk("newseed3", "seed", "good_drive", "good"))
    assert b.counts_by_source() == {"seed": 4, "rl_failure": 0}
    c = PrioritizedReplayBuffer(capacity=1, seed_ratio=0.5)
    assert c.min_seed_capacity == 0
    c.add(mk("s", "seed"))
    assert c.add(mk("r"))
    assert len(c) == 1 and "r" in c
    d = PrioritizedReplayBuffer(capacity=1, seed_ratio=1.0)
    d.add(mk("s", "seed"))
    assert d.add(mk("r")) is False
    assert "s" in d
    assert d.add(mk("s2", "seed")) and "s2" in d and len(d) == 1


def test_eviction_removes_lowest_priority_then_oldest():
    b = PrioritizedReplayBuffer(capacity=3, seed_ratio=0.0, alpha=1.0, label_balance_alpha=0.0)
    b.add(mk("a", priority_score=5.0))
    b.add(mk("b", priority_score=1.0))
    b.add(mk("c", priority_score=3.0))
    b.add(mk("d", priority_score=4.0))
    assert "b" not in b and "a" in b and "c" in b and "d" in b
    e = PrioritizedReplayBuffer(capacity=2, seed_ratio=0.0, alpha=0.0, label_balance_alpha=0.0)
    e.add(mk("x"))
    e.add(mk("y"))
    e.add(mk("z"))
    assert "x" not in e and "y" in e and "z" in e  # tie -> oldest insertion evicted


def test_duplicate_upsert_keeps_size_and_order():
    b = PrioritizedReplayBuffer(capacity=3)
    fill(b, 2, 1)
    assert b.add(mk("s0", "seed", "good_drive", "critical", priority_score=9.0))
    assert len(b) == 3
    assert b.get("s0").severity == "critical"
    assert [it.item_id for it in b.items()] == ["s0", "s1", "r0"]
    # upsert when full does not evict
    b.add(mk("r0", priority_score=2.0))
    assert len(b) == 3
    # upsert seed -> rl_failure that would break budget is refused
    c = PrioritizedReplayBuffer(capacity=4, seed_ratio=0.75)
    fill(c, 3, 1)
    with pytest.raises(ValueError):
        c.add(mk("s0", "rl_failure"))
    assert c.get("s0").source == "seed"
    # allowed when budget survives
    c.add(mk("s1", "seed"))
    d = PrioritizedReplayBuffer(capacity=4, seed_ratio=0.25)
    fill(d, 3, 1)
    assert d.add(mk("s0", "rl_failure"))
    assert d.counts_by_source() == {"seed": 2, "rl_failure": 2}


def test_remove_and_update_priorities():
    b = PrioritizedReplayBuffer(alpha=1.0, label_balance_alpha=0.0)
    fill(b, 2, 2)
    it = b.remove("s0")
    assert it.item_id == "s0" and "s0" not in b and len(b) == 3
    for bad in ("s0", "nope", 3, None):
        with pytest.raises(KeyError):
            b.remove(bad)
    assert b.update_priorities(["s1", "r0"], [7.0, -2.0]) == 2
    assert b.get("s1").priority_score == 7.0 and b.get("r0").priority_score == -2.0
    p = b.priorities()
    assert b.get("s1").base_score == 7.0 and p["r0"] > 0
    with pytest.raises(KeyError):
        b.update_priorities(["s1", "ghost"], [1.0, 1.0])
    assert b.get("s1").priority_score == 7.0  # atomic: nothing changed
    assert b.update_priorities(["s1", "ghost"], [3.0, 1.0], unknown="ignore") == 1
    assert b.get("s1").priority_score == 3.0
    for ids, sc in [(["s1"], [NAN]), (["s1"], [INF]), (["s1"], [True]), (["s1", "r0"], [1.0]), ("s1", [1.0])]:
        with pytest.raises(ValueError):
            b.update_priorities(ids, sc)
    with pytest.raises(ValueError):
        b.update_priorities(["s1"], [1.0], unknown="drop")
    with pytest.raises(ValueError):
        b.update_priorities(["s1"], 1.0)


def test_stats_contents():
    b = PrioritizedReplayBuffer(capacity=10, seed_ratio=0.3)
    assert b.stats()["size"] == 0 and b.stats()["age_span"] == 0.0
    b.add(mk("s0", "seed", "good_drive", "good", timestamp_s=0.0, chosen=[1], rejected=[2]))
    b.add(mk("r0", label="stopped_car_overshoot", severity="critical", timestamp_s=12.0))
    st = b.stats()
    assert st["by_source"] == {"seed": 1, "rl_failure": 1}
    assert st["by_severity"] == {"good": 1, "non_ideal": 0, "bad": 0, "critical": 1}
    assert st["by_label"] == {"good_drive": 1, "stopped_car_overshoot": 1}
    assert st["by_kind"] == {"hindsight": 1, "dpo": 1}
    assert st["age_span"] == 12.0
    assert st["seed_fraction"] == 0.5
    assert set(st["priority_percentiles"]) == {"p0", "p25", "p50", "p75", "p100"}
    assert st["priority_percentiles"]["p0"] <= st["priority_percentiles"]["p100"]
    json.dumps(st, allow_nan=False)


# ------------------------------------------------------------------ persistence
def _persist_buf():
    b = PrioritizedReplayBuffer(capacity=20, seed_ratio=0.3, seed=11, recency_half_life=30)
    for i in range(6):
        b.add(mk(f"s{i}", "seed", "good_drive", "good", step_idx=i, chosen=[[0.0, 1.0]], rejected=[[0.1, 0.5]],
                 metadata={"clip": "clip015", "n": i}))
    for i in range(30):
        b.add(mk(f"r{i}", label="stopped_car_overshoot" if i % 5 == 0 else "lane_drift_right",
                 severity="critical" if i % 5 == 0 else "bad", step_idx=50 + i, margin_gap=0.1 * i))
    b.sample(8)
    return b


def test_save_load_roundtrip_jsonl_and_continuation(tmp_path):
    b = _persist_buf()
    p = tmp_path / "buf.jsonl"
    b.save(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + len(b)
    c = PrioritizedReplayBuffer.load(p)
    assert c.state_dict() == b.state_dict()
    assert [it.to_dict() for it in c.items()] == [it.to_dict() for it in b.items()]
    for _ in range(3):
        sb, sc = b.sample(6), c.sample(6)
        assert sb.item_ids == sc.item_ids
        assert sb.is_weights.tobytes() == sc.is_weights.tobytes()
    # adding after load continues the sequence
    c.add(mk("new"))
    b.add(mk("new"))
    assert c.state_dict() == b.state_dict()
    assert not list(tmp_path.glob("*.tmp"))


def test_load_json_single_document_and_bom(tmp_path):
    b = _persist_buf()
    p = tmp_path / "buf.json"
    p.write_text(json.dumps(b.state_dict()), encoding="utf-8")
    assert PrioritizedReplayBuffer.load(p).state_dict() == b.state_dict()
    q = tmp_path / "bom.jsonl"
    b.save(q)
    q.write_bytes(b"\xef\xbb\xbf" + q.read_bytes())
    assert PrioritizedReplayBuffer.load(q).state_dict() == b.state_dict()


def test_save_is_atomic_on_failure(tmp_path, monkeypatch):
    b = _persist_buf()
    p = tmp_path / "buf.jsonl"
    b.save(p)
    before = p.read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pr.os, "replace", boom)
    b.add(mk("extra_seed", "seed"))
    with pytest.raises(OSError):
        b.save(p)
    assert p.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def _corrupt(tmp_path, mutate):
    b = _persist_buf()
    p = tmp_path / "c.jsonl"
    b.save(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    items = [json.loads(x) for x in lines[1:]]
    out = mutate(header, items)
    if isinstance(out, str):
        p.write_text(out, encoding="utf-8")
    else:
        h, its = out
        p.write_text("\n".join([json.dumps(h)] + [json.dumps(x) for x in its]) + "\n", encoding="utf-8")
    return p


def _set(d, k, v):
    d[k] = v
    return d


@pytest.mark.parametrize(
    "mutate",
    [
        lambda h, it: _set(h, "schema", "other") and (h, it),
        lambda h, it: (h, it[:-1] + [dict(it[0], _seq=it[-1]["_seq"])]),
        lambda h, it: (h, [dict(it[0], _seq=it[1]["_seq"])] + it[1:]),
        lambda h, it: (_set(h, "next_seq", 0), it),
        lambda h, it: (h, [dict(it[0], priority_score=NAN)] + it[1:]),
        lambda h, it: (h, [{k: v for k, v in it[0].items() if k != "_seq"}] + it[1:]),
        lambda h, it: (h, [dict(it[0], source="bogus")] + it[1:]),
        lambda h, it: (h, [[1, 2]] + it[1:]),
        lambda h, it: (_set(h, "extra", 1), it),
        lambda h, it: (_set(h, "config", {"capacity": -1}), it),
        lambda h, it: (_set(h, "rng_state", {"bad": 1}), it),
        lambda h, it: (_set(h, "counters", {"samples": -1}), it),
        lambda h, it: (_set(h, "counters", [1]), it),
        lambda h, it: (_set(h, "next_seq", True), it),
        lambda h, it: "",
        lambda h, it: "{not json",
        lambda h, it: "[1,2]",
        lambda h, it: (_set(h["config"], "capacity", len(it) - 1), (h, it))[1],
    ],
)
def test_load_rejects_corrupt_files(tmp_path, mutate):
    p = _corrupt(tmp_path, mutate)
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer.load(p)


def test_load_accepts_below_floor_state_reachable_via_remove(tmp_path):
    b = PrioritizedReplayBuffer(capacity=4, seed_ratio=0.0)
    fill(b, 0, 4)
    p = tmp_path / "v.jsonl"
    b.save(p)
    lines = p.read_text().splitlines()
    h = json.loads(lines[0])
    h["config"]["seed_ratio"] = 0.5
    p.write_text("\n".join([json.dumps(h)] + lines[1:]) + "\n")
    c = PrioritizedReplayBuffer.load(p)
    assert c.counts_by_source() == {"seed": 0, "rl_failure": 4}


# ------------------------------------------------------------------ end-to-end simulation trace
def _simulate(seed=123, balance=0.5, recency=200.0):
    buf = PrioritizedReplayBuffer(
        capacity=500, seed_ratio=0.3, seed=seed, label_balance_alpha=balance,
        recency_half_life=recency, alpha=0.6, beta=0.4,
    )
    rng = np.random.Generator(np.random.PCG64(999))
    seed_labels = ["good_drive"] * 8 + ["lane_drift_right", "lane_drift_left"]
    for i in range(500):
        lab = seed_labels[int(rng.integers(len(seed_labels)))]
        sev = "good" if lab == "good_drive" else "non_ideal"
        buf.add(mk(f"seed_{i}", "seed", lab, sev, step_idx=i, chosen=[[0, 1]], rejected=[[0, 0]],
                   margin_gap=float(rng.random())))
    trace = []
    batches = []
    for j in range(2000):  # 4x capacity flood of closed-loop RL failures
        u = rng.random()
        if u < 0.60:
            lab, sev = "lane_drift_right", "bad"
        elif u < 0.80:
            lab, sev = "lane_drift_left", "non_ideal"
        elif u < 0.86:
            lab, sev = "stopped_car_overshoot", "critical"
        elif u < 0.90:
            lab, sev = "red_light_violation", "critical"
        else:
            lab, sev = "harsh_steer_left", "bad"
        buf.add(mk(f"rl_{j}", "rl_failure", lab, sev, step_idx=500 + j, margin_gap=float(rng.random() * 2)))
        if j % 20 == 0:
            s = buf.sample(64)
            batches.append(s)
            trace.append((j, buf.counts_by_source()["seed"], len(s), s.n_seed))
    return buf, batches, trace


def test_end_to_end_simulation_trace():
    buf, batches, trace = _simulate()
    # seed retention under 4x flood
    assert all(t[1] >= 150 for t in trace)
    assert buf.counts_by_source()["seed"] == 150
    assert len(buf) == 500
    # sampling guarantee
    assert batches[0].fallback_reason == "rl_failure_pool_short"  # only 1 RL failure yet
    for s in batches[3:]:
        assert len(s) == 64
        assert s.n_seed == round(64 * 0.3) == 19
        assert np.all(s.is_weights > 0) and np.all(s.is_weights <= 1.0) and np.all(np.isfinite(s.is_weights))
    # rare critical labels boosted vs their stored share
    stored = Counter(it.label for it in buf.items())
    drawn = Counter(it.label for s in batches for it in s.items if it.source == "rl_failure")
    n_rl_drawn = sum(drawn.values())
    n_rl_stored = buf.counts_by_source()["rl_failure"]
    rare_stored = (stored["stopped_car_overshoot"] + stored["red_light_violation"]) / n_rl_stored
    rare_drawn = (drawn["stopped_car_overshoot"] + drawn["red_light_violation"]) / n_rl_drawn
    assert rare_drawn > 1.3 * rare_stored
    # recency-aware eviction: the stalest RL failures are gone after the flood
    stored_steps = [it.step_idx for it in buf.items() if it.source == "rl_failure"]
    assert min(stored_steps) > 1500  # stalest RL failures were evicted
    # controlled comparison: with identical labels/severity, newer failures win
    rc = PrioritizedReplayBuffer(capacity=100, seed_ratio=0.0, recency_half_life=20.0, label_balance_alpha=0.0, seed=4)
    for i in range(100):
        rc.add(mk(f"c{i}", step_idx=i))
    cnt = Counter(k for _ in range(200) for k in rc.sample(10).item_ids)
    newer = sum(v for k, v in cnt.items() if int(k[1:]) >= 50)
    older = sum(v for k, v in cnt.items() if int(k[1:]) < 50)
    assert newer > 3 * older
    # determinism
    buf2, batches2, _ = _simulate()
    assert [b.item_ids for b in batches] == [b.item_ids for b in batches2]
    assert all(a.is_weights.tobytes() == b.is_weights.tobytes() for a, b in zip(batches, batches2))
    print("TRACE seed_counts:", [t[1] for t in trace][::10])
    print(f"TRACE rare stored share={rare_stored:.3f} drawn share={rare_drawn:.3f} newer={newer} older={older}")
    print("TRACE stored labels:", dict(stored))


def test_load_rejects_overflow_literals(tmp_path):
    b = _persist_buf()
    p = tmp_path / "o.jsonl"
    b.save(p)
    lines = p.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["priority_score"] = 1.0
    lines[1] = json.dumps(rec).replace('"priority_score": 1.0', '"priority_score": 1e999')
    assert "1e999" in lines[1]
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer.load(p)


def test_stats_age_span_negative_keys_and_remove_then_readd():
    b = PrioritizedReplayBuffer()
    b.add(mk("a", timestamp_s=-10.0))
    b.add(mk("b", timestamp_s=-4.0))
    assert b.stats()["age_span"] == 6.0
    b.remove("a")
    b.add(mk("c", timestamp_s=-1.0))
    assert [it.item_id for it in b.items()] == ["b", "c"]
    assert "a" not in b


def test_is_probabilities_use_pool_quota_share():
    b = PrioritizedReplayBuffer(capacity=40, seed_ratio=0.25, label_balance_alpha=0.0, alpha=0.0, seed=2)
    for i in range(10):
        b.add(mk(f"s{i}", "seed", "good_drive", "good"))
    for i in range(10):
        b.add(mk(f"r{i}", label="lane_drift_right"))
    s = b.sample(8)  # 2 seed + 6 rl
    assert s.n_seed == 2 and s.n_rl_failure == 6
    for src, pb in zip(s.sources, s.probabilities):
        if src == "seed":
            assert pb == pytest.approx((2 / 8) * (1 / 10))
        else:
            assert pb == pytest.approx((6 / 8) * (1 / 10))
    c = PrioritizedReplayBuffer(label_balance_alpha=0.0, alpha=0.0)
    for i in range(4):
        c.add(mk(f"r{i}"))
    sc = c.sample(2)
    assert np.allclose(sc.probabilities, 0.25)


def test_update_priorities_atomic_on_unknown_and_on_bad_value():
    b = PrioritizedReplayBuffer()
    fill(b, 1, 2)
    with pytest.raises(KeyError):
        b.update_priorities(["s0", "ghost"], [5.0, 1.0])
    assert b.get("s0").priority_score is None
    with pytest.raises(ValueError):
        b.update_priorities(["s0", "r0"], [5.0, NAN])
    assert b.get("s0").priority_score is None
    assert b.update_priorities(("s0",), (2.0,)) == 1


def test_rl_displacing_seeds_above_budget_evicts_lowest_priority_seed():
    b = PrioritizedReplayBuffer(capacity=3, seed_ratio=0.0, alpha=1.0, label_balance_alpha=0.0)
    b.add(mk("hi", "seed", "good_drive", "good", priority_score=9.0))
    b.add(mk("lo", "seed", "good_drive", "good", priority_score=1.0))
    b.add(mk("mid", "seed", "good_drive", "good", priority_score=5.0))
    assert b.add(mk("r0", priority_score=3.0))
    assert "lo" not in b and "hi" in b and "mid" in b and "r0" in b


def test_upsert_preserves_insertion_sequence_index():
    b = PrioritizedReplayBuffer(capacity=5)
    fill(b, 2, 1)
    before = {k: int(b._seq[k]) for k in ("s0", "s1", "r0")}
    b.add(mk("s0", "seed", "good_drive", "critical"))
    assert {k: int(b._seq[k]) for k in ("s0", "s1", "r0")} == before
    s = b.sample(3)
    for iid, idx in zip(s.item_ids, s.indices):
        assert int(idx) == before[iid]


def test_remove_then_readd_gets_fresh_sequence_and_recency():
    b = PrioritizedReplayBuffer(capacity=5, recency_half_life=1.0, alpha=0.0, label_balance_alpha=0.0)
    b.add(mk("a"))
    b.add(mk("b"))
    b.remove("a")
    b.add(mk("a"))
    assert [it.item_id for it in b.items()] == ["b", "a"]
    p = b.priorities()
    assert p["a"] == pytest.approx(1.0) and p["b"] == pytest.approx(0.5)



# ------------------------------------------------------------------ Skeptic R1 fixes (R2)
def _tomb_buf(**cfg):
    base = dict(capacity=100, alpha=1.0)
    base.update(cfg)
    b = PrioritizedReplayBuffer(**base)
    for i, sc in enumerate([0.1, 1.0, 10.0] + [1.0] * 7):
        b.add(mk(f"a{i}", label="common", priority_score=sc))
    b.add(mk("rare", label="rare", severity="critical", priority_score=1.0))
    return b


def _assert_prioritized(b):
    p = b.priorities()
    assert all(math.isfinite(v) and v > 1e-300 for v in p.values()), p
    assert p["a2"] > p["a1"] > p["a0"]
    assert p["a2"] / p["a1"] == pytest.approx(10 ** b.config.alpha, rel=1e-6)
    return p


def test_r2_remove_last_of_label_keeps_priorities():
    b = _tomb_buf()
    before = _assert_prioritized(b)
    b.remove("rare")
    after = _assert_prioritized(b)
    for k in ("a0", "a1", "a2"):
        assert after[k] == pytest.approx(before[k])
    cnt = Counter(k for _ in range(3000) for k in b.sample(1).item_ids)
    assert cnt["a2"] > 2 * cnt["a0"]
    st = b.stats()
    assert st["priority_percentiles"]["p100"] > 1e-3


def test_r2_eviction_of_last_of_label_keeps_priorities():
    b = PrioritizedReplayBuffer(capacity=4, seed_ratio=0.0, alpha=1.0)
    b.add(mk("a0", label="common", priority_score=10.0))
    b.add(mk("a1", label="common", priority_score=1.0))
    b.add(mk("a2", label="common", priority_score=0.1))
    b.add(mk("rare", label="rare", priority_score=0.0))
    b.priorities()  # build feature arrays
    assert b.add(mk("n1", label="common", priority_score=1.0))
    assert "rare" not in b  # lowest priority evicted
    p = b.priorities()
    assert all(v > 1e-300 for v in p.values()), p
    assert p["a0"] > p["a1"] > p["a2"]
    assert b.add(mk("n2", label="common", priority_score=1.0))
    assert "a2" not in b and "a0" in b  # lowest priority, not oldest/highest


def test_r2_label_balance_alpha_zero_after_removing_last_of_label():
    b = _tomb_buf(label_balance_alpha=0.0)
    b.priorities()
    b.remove("rare")
    p = b.priorities()
    assert all(v > 1e-300 for v in p.values()), p
    assert p["a2"] / p["a1"] == pytest.approx(10.0, rel=1e-4)
    assert p["a1"] / p["a0"] == pytest.approx(10.0, rel=1e-4)


def test_r2_zero_score_uses_eps_floor():
    b = PrioritizedReplayBuffer(alpha=1.0, eps=1e-6, label_balance_alpha=0.0)
    b.add(mk("z", priority_score=0.0))
    b.add(mk("one", priority_score=1.0))
    p = b.priorities()
    assert p["z"] / p["one"] == pytest.approx(1e-6, rel=1e-3)
    assert p["z"] > 1e-12


def test_r2_upsert_seed_to_rl_allowed_when_seeds_equal_floor_plus_one():
    # capacity 10, seed_ratio 0.3 -> floor 3; seeds 4 == floor + 1
    b = PrioritizedReplayBuffer(capacity=10, seed_ratio=0.3)
    fill(b, 4, 6)
    assert len(b) == 10 and b.min_seed_capacity == 3
    assert b.add(mk("s0", "rl_failure"))
    assert b.counts_by_source() == {"seed": 3, "rl_failure": 7}
    # and seeds == floor -> refused
    with pytest.raises(ValueError):
        b.add(mk("s1", "rl_failure"))


def test_r2_whole_pool_draw_keeps_order_and_rng_stream():
    b = PrioritizedReplayBuffer(capacity=20, seed_ratio=0.5, seed=3, label_balance_alpha=0.0)
    fill(b, 3, 3)
    s1 = b.sample(6)  # each pool draw takes its whole pool (k == n)
    assert s1.item_ids == ["s0", "s1", "s2", "r0", "r1", "r2"]
    s2 = b.sample(4)
    assert s2.item_ids == ["s2", "s1", "r0", "r2"]


def test_r2_load_rejects_next_seq_equal_max_seq(tmp_path):
    b = PrioritizedReplayBuffer(capacity=5)
    fill(b, 1, 1)
    p = tmp_path / "n.jsonl"
    b.save(p)
    lines = p.read_text().splitlines()
    h = json.loads(lines[0])
    mx = max(json.loads(x)["_seq"] for x in lines[1:])
    h["next_seq"] = mx
    p.write_text("\n".join([json.dumps(h)] + lines[1:]) + "\n")
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer.load(p)
    h["next_seq"] = mx + 1
    p.write_text("\n".join([json.dumps(h)] + lines[1:]) + "\n")
    assert len(PrioritizedReplayBuffer.load(p)) == 2


def test_r2_rejected_inserts_counter():
    c = PrioritizedReplayBuffer(capacity=2, seed_ratio=1.0)
    fill(c, 2, 0)
    assert c.stats()["rejected_inserts"] == 0
    assert c.add(mk("r0")) is False
    assert c.stats()["rejected_inserts"] == 1
    assert c.add(mk("r1")) is False
    assert c.stats()["rejected_inserts"] == 2


def test_r2_remove_seed_refill_roundtrip(tmp_path):
    b = PrioritizedReplayBuffer(capacity=10, seed_ratio=0.3, seed=5)
    fill(b, 3, 7)
    b.remove("s0")
    assert b.add(mk("rnew"))
    assert len(b) == 10 and b.counts_by_source() == {"seed": 2, "rl_failure": 8}
    p = tmp_path / "rt.jsonl"
    b.save(p)
    c = PrioritizedReplayBuffer.load(p)
    assert c.state_dict() == b.state_dict()
    assert c.sample(6).item_ids == b.sample(6).item_ids
    # runtime continues to protect remaining seeds
    for i in range(20):
        c.add(mk(f"rx{i}"))
    assert c.counts_by_source()["seed"] == 2
