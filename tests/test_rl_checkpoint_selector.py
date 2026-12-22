"""Spec-derived tests for python/rl/checkpoint_selector.py.

Runs under pytest (-W error) and standalone without pytest:
    python tests/test_rl_checkpoint_selector.py
No top-level pytest import.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.rl import checkpoint_selector as cs  # noqa: E402

HW = {"vram_gb": 2.0, "supervisor_rss_gb": 3.0, "infer_latency_ms": 20.0}


def ck(cid="inc", **kw):
    d = {
        "checkpoint_id": cid,
        "collision_rate": 0.10,
        "critical_mistakes": {"off_road_left": 1, "red_light_violation": 1},
        "min_ttc_s": 1.5,
        "lane_keeping_score": 0.80,
        "comfort_score": 0.70,
        "hardware": dict(HW),
        "scenarios": ["s1", "s2"],
    }
    hw = kw.pop("hardware", None)
    d.update(kw)
    if hw is not None:
        d["hardware"] = dict(HW, **hw)
    return d


def better(cid="cand", **kw):
    base = dict(collision_rate=0.05, critical_mistakes={"off_road_left": 0, "red_light_violation": 1},
                lane_keeping_score=0.9, comfort_score=0.8)
    base.update(kw)
    return ck(cid, **base)


def codes(reasons):
    return [r.code for r in reasons]


def raises(exc, fn, *a, match=None, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        if match is not None:
            assert match in str(e), f"{match!r} not in {str(e)!r}"
        return e
    raise AssertionError(f"expected {exc.__name__}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_valid_checkpoint_normalizes():
    c = cs.validate_checkpoint(ck())
    assert c.checkpoint_id == "inc"
    assert c.critical_mistakes == (("off_road_left", 1), ("red_light_violation", 1))
    assert c.critical_total == 2
    assert c.coverage() == frozenset({"s1", "s2"})
    assert cs.validate_checkpoint(c) == c


def test_reject_bool_as_number_everywhere():
    for key in ("collision_rate", "min_ttc_s", "lane_keeping_score", "comfort_score"):
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(**{key: True}), match="bool")
    for key in HW:
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(hardware={key: False}), match="bool")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={"x": True}), match="bool")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={"x": np.True_}), match="bool")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(collision_rate=np.bool_(True)), match="bool")


def test_reject_non_finite():
    for bad in (float("nan"), float("inf"), float("-inf"), np.nan):
        for key in ("collision_rate", "min_ttc_s", "lane_keeping_score", "comfort_score"):
            raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(**{key: bad}), match="finite")
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(hardware={"vram_gb": bad}), match="finite")


def test_reject_huge_ints_without_overflow_leak():
    for huge in (10**400, -(10**400), 10**10000):
        for key in ("collision_rate", "min_ttc_s", "lane_keeping_score", "comfort_score"):
            raises(cs.CheckpointSelectorError, cs.validate_checkpoint, ck(**{key: huge}))
        for key in HW:
            raises(cs.CheckpointSelectorError, cs.validate_checkpoint, ck(hardware={key: huge}))
        raises(cs.CheckpointSelectorError, cs.evaluate_promotion, better(), ck(), cs.SelectorConfig(max_vram_gb=huge))
        raises(cs.CheckpointSelectorError, cs.evaluate_promotion, better(), ck(),
               cs.SelectorConfig(weights=dict(cs.DEFAULT_WEIGHTS, comfort=huge)))
        raises(cs.CheckpointSelectorError, cs.validate_checkpoint, ck(episodes=[episode("e1", ttc=huge)]))
    # huge int counts are valid ints; scoring saturates instead of leaking OverflowError
    huge_c = ck(critical_mistakes={"x": 10**400})
    assert cs.validate_checkpoint(huge_c).critical_total == 10**400
    s_huge = cs.composite_score(huge_c)
    assert math.isfinite(s_huge) and math.isclose(s_huge, cs.composite_score(ck(critical_mistakes={"x": 10**15})))
    d = cs.evaluate_promotion(better(critical_mistakes={"x": 10**400}), ck())
    assert not d.promote and "CRITICAL_MISTAKE_INCREASE" in codes(d.vetoes)
    c, i = paired()
    c["episodes"][0]["critical_mistakes"] = {"x": 10**400}
    d = cs.evaluate_promotion(c, i, cs.SelectorConfig(enable_bootstrap=True, bootstrap_samples=100))
    assert d.bootstrap is not None and math.isfinite(d.bootstrap.lcb)


def test_reject_negative_and_out_of_range():
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(collision_rate=-0.01))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(collision_rate=1.0001), match="<= 1")
    assert cs.validate_checkpoint(ck(collision_rate=1.0)).collision_rate == 1.0
    assert cs.validate_checkpoint(ck(collision_rate=0)).collision_rate == 0.0
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(min_ttc_s=-0.1))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(lane_keeping_score=1.01))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(lane_keeping_score=-0.01))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(comfort_score=1.5))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(comfort_score=-0.5))
    for key in HW:
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(hardware={key: -1.0}))
        assert cs.validate_checkpoint(ck(hardware={key: 0})).hardware is not None
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={"x": -1}))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={"x": 1.0}), match="int")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={"": 1}))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes={" ": 1}))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(critical_mistakes=[1]))
    assert cs.validate_checkpoint(ck(critical_mistakes={"x": np.int64(3)})).critical_total == 3


def test_reject_bad_ids_and_duplicates():
    for bad in ("", "   ", 5, None):
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(bad))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(scenarios=["s1", "s1"]), match="duplicate")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(scenarios=["s1", ""]))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(scenarios="s1"))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(scenarios=["s1", 3]))
    eps = [episode("e1"), episode("e1")]
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=eps), match="duplicate")
    raises(cs.CheckpointValidationError, cs.evaluate_promotion, ck("same"), ck("same"), match="share")


def test_missing_and_unknown_fields():
    for key in ("checkpoint_id", "collision_rate", "critical_mistakes", "min_ttc_s", "lane_keeping_score",
                "comfort_score", "hardware"):
        d = ck()
        del d[key]
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, d, match="missing")
    for key in HW:
        d = ck()
        del d["hardware"][key]
        raises(cs.CheckpointValidationError, cs.validate_checkpoint, d, match="missing")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(extra=1), match="unknown")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(hardware={"gpu": 1}), match="unknown")
    d = ck()
    d["hardware"] = [1, 2, 3]
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, d)
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, [1, 2])
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(collision_rate="0.1"))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes="x"))


def episode(eid, collided=False, crit=None, ttc=1.5, lane=0.8, comfort=0.7, scen=None):
    e = {"episode_id": eid, "collided": collided, "critical_mistakes": dict(crit or {}),
         "min_ttc_s": ttc, "lane_keeping_score": lane, "comfort_score": comfort}
    if scen is not None:
        e["scenario_id"] = scen
    return e


def test_episode_derived_aggregates():
    d = ck()
    for k in ("collision_rate", "critical_mistakes", "min_ttc_s", "lane_keeping_score", "comfort_score"):
        del d[k]
    d["episodes"] = [episode("e1", True, {"a": 1}, 0.5, 0.6, 0.4, "s3"),
                     episode("e2", False, {"a": 2, "b": 1}, 2.0, 0.8, 0.6),
                     episode("e3", False, {}, 3.0, 1.0, 0.8)]
    c = cs.validate_checkpoint(d)
    assert math.isclose(c.collision_rate, 1 / 3)
    assert c.critical_dict() == {"a": 3, "b": 1}
    assert c.min_ttc_s == 0.5
    assert math.isclose(c.lane_keeping_score, 0.8)
    assert math.isclose(c.comfort_score, 0.6)
    assert c.coverage() == frozenset({"s1", "s2", "s3"})
    d["episodes"] = []
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, d, match="missing")


def test_episode_validation():
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[episode("e1", collided=1)]), match="bool")
    e = episode("e1")
    e["extra"] = 1
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[e]), match="unknown")
    e = episode("e1")
    del e["collided"]
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[e]), match="missing")
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[episode("e1", scen="")]))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[episode("e1", ttc=-1)]))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[episode("e1", lane=2)]))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[episode("e1", comfort=-2)]))
    raises(cs.CheckpointValidationError, cs.validate_checkpoint, ck(episodes=[5]))
    c = cs.validate_checkpoint(ck(episodes=[episode("e1", scen=None)]))
    assert "scenario_id" not in c.episodes[0].to_dict()
    c2 = cs.validate_checkpoint(ck(episodes=[episode("e1", scen="s9")]))
    assert c2.episodes[0].to_dict()["scenario_id"] == "s9"
    assert cs.validate_checkpoint(c2) == c2


def test_config_validation():
    bad = [
        dict(max_vram_gb=0), dict(max_vram_gb=True), dict(max_supervisor_rss_gb=-1),
        dict(max_infer_latency_ms=float("nan")), dict(max_infer_latency_ms=0.0),
        dict(min_ttc_floor_s=-1), dict(max_ttc_regression_s=-0.1), dict(min_score_improvement=float("inf")),
        dict(ttc_reference_s=0), dict(critical_scale=-1),
        dict(require_incumbent_scenario_superset=1), dict(enable_bootstrap="yes"),
        dict(bootstrap_safety_non_regression=0), dict(bootstrap_samples=0), dict(bootstrap_samples=True),
        dict(bootstrap_seed=-1), dict(confidence_level=0.0), dict(confidence_level=1.0),
        dict(min_confidence_margin=float("nan")), dict(required_scenarios="s1"),
        dict(required_scenarios=["a", "a"]), dict(required_scenarios=[""]),
        dict(weights={"collision": 1.0}),
        dict(weights=dict(cs.DEFAULT_WEIGHTS, comfort=-0.1)),
        dict(weights=dict(cs.DEFAULT_WEIGHTS, comfort=True)),
        dict(weights={k: 0.0 for k in cs.SCORE_COMPONENTS}),
        dict(weights=[1, 2]),
    ]
    for kw in bad:
        raises(cs.CheckpointValidationError, cs.evaluate_promotion, better(), ck(), cs.SelectorConfig(**kw))
    raises(cs.CheckpointValidationError, cs.evaluate_promotion, better(), ck(), {"max_vram_gb": 1})
    # weights normalized: scaling all weights leaves score unchanged
    s1 = cs.composite_score(ck())
    s2 = cs.composite_score(ck(), cs.SelectorConfig(weights={k: 10 * v for k, v in cs.DEFAULT_WEIGHTS.items()}))
    assert math.isclose(s1, s2)
    assert 0.0 <= s1 <= 1.0


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def test_composite_score_formula():
    c = ck(collision_rate=0.2, critical_mistakes={"a": 1}, min_ttc_s=1.0, lane_keeping_score=0.5, comfort_score=0.25)
    expect = 0.35 * 0.8 + 0.25 * 0.5 + 0.15 * 0.5 + 0.15 * 0.5 + 0.10 * 0.25
    assert math.isclose(cs.composite_score(c), expect)
    # ttc saturates at reference
    hi = cs.composite_score(ck(min_ttc_s=10.0))
    at = cs.composite_score(ck(min_ttc_s=2.0))
    assert hi == at
    assert cs.composite_score(ck(min_ttc_s=1.0)) < at


# ---------------------------------------------------------------------------
# Hard vetoes and boundaries
# ---------------------------------------------------------------------------


def test_clean_improvement_promotes():
    d = cs.evaluate_promotion(better(), ck())
    assert d.promote is True
    assert d.reasons == () and d.vetoes == ()
    assert d.score_delta > 0
    assert d.candidate_id == "cand" and d.incumbent_id == "inc"


def test_collision_increase_vetoes_equal_ok():
    d = cs.evaluate_promotion(better(collision_rate=0.10001), ck())
    assert not d.promote and "COLLISION_RATE_INCREASE" in codes(d.vetoes)
    r = [x for x in d.vetoes if x.code == "COLLISION_RATE_INCREASE"][0]
    assert r.metric == "collision_rate" and r.candidate_value == 0.10001 and r.incumbent_value == 0.10
    d = cs.evaluate_promotion(better(collision_rate=0.10), ck())
    assert "COLLISION_RATE_INCREASE" not in codes(d.vetoes)


def test_taxonomy_increase_and_new_key():
    d = cs.evaluate_promotion(better(critical_mistakes={"off_road_left": 2, "red_light_violation": 0}), ck())
    assert not d.promote
    assert codes(d.vetoes) == ["CRITICAL_MISTAKE_INCREASE"]
    assert d.vetoes[0].metric == "critical_mistakes.off_road_left"
    # new taxonomy key in candidate that incumbent has 0 of
    d = cs.evaluate_promotion(better(critical_mistakes={"off_road_left": 0, "vru_pedestrian": 1}), ck())
    assert codes(d.vetoes) == ["CRITICAL_MISTAKE_INCREASE"]
    assert d.vetoes[0].incumbent_value == 0 and d.vetoes[0].candidate_value == 1
    # new key with 0 is not an increase
    d = cs.evaluate_promotion(better(critical_mistakes={"vru_pedestrian": 0}), ck())
    assert d.vetoes == ()
    # missing key on candidate treated as 0 (improvement)
    d = cs.evaluate_promotion(better(critical_mistakes={}), ck())
    assert d.vetoes == () and d.promote
    # trade: one category down, another up -> category veto even if total drops
    d = cs.evaluate_promotion(better(critical_mistakes={"off_road_left": 0, "red_light_violation": 2}), ck())
    assert "CRITICAL_MISTAKE_INCREASE" in codes(d.vetoes)
    # deterministic key order
    keys = [f"k{i:02d}" for i in range(12)]
    d = cs.evaluate_promotion(better(critical_mistakes={k: 1 for k in reversed(keys)}), ck())
    assert [r.metric for r in d.vetoes][:12] == [f"critical_mistakes.{k}" for k in keys]
    assert "CRITICAL_MISTAKES_TOTAL_INCREASE" in codes(d.vetoes)


def test_min_ttc_floor_and_regression_boundaries():
    cfg = cs.SelectorConfig(min_ttc_floor_s=1.0)
    d = cs.evaluate_promotion(better(min_ttc_s=1.0), ck(), cfg)
    assert "MIN_TTC_BELOW_FLOOR" not in codes(d.vetoes)
    d = cs.evaluate_promotion(better(min_ttc_s=0.999), ck(), cfg)
    assert "MIN_TTC_BELOW_FLOOR" in codes(d.vetoes)
    # default tolerance 0: any drop is a regression, equal is fine
    d = cs.evaluate_promotion(better(min_ttc_s=1.5), ck(min_ttc_s=1.5))
    assert "MIN_TTC_REGRESSION" not in codes(d.vetoes)
    d = cs.evaluate_promotion(better(min_ttc_s=1.4999), ck(min_ttc_s=1.5))
    assert "MIN_TTC_REGRESSION" in codes(d.vetoes)
    cfg = cs.SelectorConfig(max_ttc_regression_s=0.2)
    d = cs.evaluate_promotion(better(min_ttc_s=1.3), ck(min_ttc_s=1.5), cfg)
    assert "MIN_TTC_REGRESSION" not in codes(d.vetoes)
    d = cs.evaluate_promotion(better(min_ttc_s=1.29), ck(min_ttc_s=1.5), cfg)
    assert "MIN_TTC_REGRESSION" in codes(d.vetoes)
    d = cs.evaluate_promotion(better(min_ttc_s=2.0), ck(min_ttc_s=1.5))
    assert d.vetoes == ()


def test_scenario_coverage():
    cfg = cs.SelectorConfig(required_scenarios=("s1", "s3"))
    d = cs.evaluate_promotion(better(), ck(), cfg)
    assert codes(d.vetoes) == ["MISSING_REQUIRED_SCENARIO"]
    assert d.vetoes[0].candidate_value == "s3"
    d = cs.evaluate_promotion(better(scenarios=["s1", "s2", "s3"]), ck(), cfg)
    assert d.vetoes == () and d.promote
    # incumbent superset
    d = cs.evaluate_promotion(better(scenarios=["s1"]), ck())
    assert codes(d.vetoes) == ["MISSING_INCUMBENT_SCENARIO"]
    assert d.vetoes[0].candidate_value == "s2"
    d = cs.evaluate_promotion(better(scenarios=["s1"]), ck(), cs.SelectorConfig(require_incumbent_scenario_superset=False))
    assert d.vetoes == ()
    # coverage via episode scenario ids
    d = cs.evaluate_promotion(better(scenarios=["s1"], episodes=[episode("e1", scen="s2")]), ck())
    assert d.vetoes == ()
    d = cs.evaluate_promotion(better(), ck(scenarios=["s1"], episodes=[episode("e1", scen="s2")]))
    assert d.vetoes == ()
    d = cs.evaluate_promotion(better(scenarios=[]), ck(scenarios=["s2", "s1"]))
    assert [r.candidate_value for r in d.vetoes] == ["s1", "s2"]


def test_hardware_budget_boundaries():
    cases = [("vram_gb", 4.0, "VRAM_BUDGET_EXCEEDED"),
             ("supervisor_rss_gb", 12.0, "SUPERVISOR_RSS_BUDGET_EXCEEDED"),
             ("infer_latency_ms", 50.0, "INFER_LATENCY_BUDGET_EXCEEDED")]
    for key, lim, code in cases:
        d = cs.evaluate_promotion(better(hardware={key: lim}), ck())
        assert code not in codes(d.vetoes) and d.promote, key
        d = cs.evaluate_promotion(better(hardware={key: lim + 1e-6}), ck())
        assert code in codes(d.vetoes) and not d.promote, key
        r = [x for x in d.vetoes if x.code == code][0]
        assert r.metric == key and r.limit == lim and r.candidate_value == lim + 1e-6
    cfg = cs.SelectorConfig(max_infer_latency_ms=10.0)
    d = cs.evaluate_promotion(better(), ck(), cfg)
    assert "INFER_LATENCY_BUDGET_EXCEEDED" in codes(d.vetoes)
    cfg = cs.SelectorConfig(max_vram_gb=1.0, max_supervisor_rss_gb=2.0)
    d = cs.evaluate_promotion(better(), ck(), cfg)
    assert codes(d.vetoes) == ["VRAM_BUDGET_EXCEEDED", "SUPERVISOR_RSS_BUDGET_EXCEEDED"]


def test_all_vetoes_collected_deterministically():
    cand = better(collision_rate=0.5, critical_mistakes={"off_road_left": 3}, min_ttc_s=0.5, scenarios=["s1"],
                  hardware={"vram_gb": 5.0, "supervisor_rss_gb": 13.0, "infer_latency_ms": 80.0})
    cfg = cs.SelectorConfig(required_scenarios=("s9",), min_ttc_floor_s=1.0)
    d = cs.evaluate_promotion(cand, ck(), cfg)
    assert codes(d.vetoes) == [
        "COLLISION_RATE_INCREASE", "CRITICAL_MISTAKE_INCREASE", "CRITICAL_MISTAKES_TOTAL_INCREASE",
        "MIN_TTC_BELOW_FLOOR", "MIN_TTC_REGRESSION", "MISSING_REQUIRED_SCENARIO", "MISSING_INCUMBENT_SCENARIO",
        "VRAM_BUDGET_EXCEEDED", "SUPERVISOR_RSS_BUDGET_EXCEEDED", "INFER_LATENCY_BUDGET_EXCEEDED"]
    assert not d.promote
    assert codes(d.reasons)[:len(d.vetoes)] == codes(d.vetoes)
    d2 = cs.evaluate_promotion(copy.deepcopy(cand), ck(), cfg)
    assert d2.to_dict() == d.to_dict()
    for r in d.reasons:
        assert set(r.to_dict()) == {"code", "metric", "candidate_value", "incumbent_value", "limit", "message"}
        assert r.message.isascii()


def test_score_improvement_gate_boundary():
    same = ck("cand")
    d = cs.evaluate_promotion(same, ck())
    assert d.promote and d.score_delta == 0.0  # >= 0
    d = cs.evaluate_promotion(same, ck(), cs.SelectorConfig(min_score_improvement=1e-9))
    assert not d.promote and codes(d.reasons) == ["SCORE_IMPROVEMENT_INSUFFICIENT"]
    assert d.vetoes == ()
    worse_comfort = ck("cand", comfort_score=0.6)
    d = cs.evaluate_promotion(worse_comfort, ck())
    assert not d.promote and "SCORE_IMPROVEMENT_INSUFFICIENT" in codes(d.reasons)
    delta = cs.composite_score(better()) - cs.composite_score(ck())
    assert cs.evaluate_promotion(better(), ck(), cs.SelectorConfig(min_score_improvement=delta)).promote
    assert not cs.evaluate_promotion(better(), ck(), cs.SelectorConfig(min_score_improvement=delta + 1e-9)).promote


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def paired(n=12, improve=0.1, seed=1, shuffle=False):
    rng = np.random.default_rng(seed)
    inc_eps, cand_eps = [], []
    for i in range(n):
        lane = float(rng.uniform(0.5, 0.8))
        inc_eps.append(episode(f"e{i:02d}", False, {}, 1.5, lane, 0.7, "s1"))
        jitter = improve * (0.2 + 1.6 * float(rng.random()))  # heterogeneous per-episode deltas
        cand_eps.append(episode(f"e{i:02d}", False, {}, 1.5, min(1.0, lane + jitter), 0.7, "s1"))
    if shuffle:
        order = rng.permutation(n)
        cand_eps = [cand_eps[i] for i in order]
        inc_eps = list(reversed(inc_eps))
    inc = ck(episodes=inc_eps, scenarios=["s1", "s2"])
    cand = better(episodes=cand_eps, scenarios=["s1", "s2"])
    return cand, inc


def test_bootstrap_deterministic_and_order_invariant():
    cfg = cs.SelectorConfig(enable_bootstrap=True, bootstrap_seed=7, bootstrap_samples=500)
    cand, inc = paired()
    d1 = cs.evaluate_promotion(cand, inc, cfg)
    d2 = cs.evaluate_promotion(cand, inc, cfg)
    assert d1.bootstrap == d2.bootstrap
    cand_s, inc_s = paired(shuffle=True)
    d3 = cs.evaluate_promotion(cand_s, inc_s, cfg)
    assert d3.bootstrap == d1.bootstrap
    assert d1.bootstrap.seed == 7 and d1.bootstrap.n_pairs == 12 and d1.bootstrap.n_samples == 500
    d4 = cs.evaluate_promotion(cand, inc, replace(cfg, bootstrap_seed=8))
    assert d4.bootstrap.lcb != d1.bootstrap.lcb
    assert d1.promote, d1.reasons
    assert d1.bootstrap.lcb > 0


def test_bootstrap_lcb_matches_reference():
    cfg = cs.SelectorConfig(enable_bootstrap=True, bootstrap_seed=3, bootstrap_samples=300, confidence_level=0.9)
    cand, inc = paired(improve=0.05)
    d = cs.evaluate_promotion(cand, inc, cfg)
    ids = sorted(e["episode_id"] for e in cand["episodes"])
    ce = {e["episode_id"]: e for e in cand["episodes"]}
    ie = {e["episode_id"]: e for e in inc["episodes"]}

    def sc(e):
        return cs.composite_score(dict(checkpoint_id="x", collision_rate=1.0 if e["collided"] else 0.0,
                                       critical_mistakes=e["critical_mistakes"], min_ttc_s=e["min_ttc_s"],
                                       lane_keeping_score=e["lane_keeping_score"], comfort_score=e["comfort_score"],
                                       hardware=HW))
    diffs = np.array([sc(ce[i]) - sc(ie[i]) for i in ids])
    idx = np.random.default_rng(3).integers(0, len(ids), size=(300, len(ids)))
    ref = float(np.quantile(diffs[idx].mean(axis=1), 0.1))
    assert math.isclose(d.bootstrap.lcb, ref, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(d.bootstrap.mean_delta, float(diffs.mean()))


def test_bootstrap_margin_gate():
    cand, inc = paired(improve=0.1)
    base = cs.SelectorConfig(enable_bootstrap=True, bootstrap_seed=0, bootstrap_samples=400)
    lcb = cs.evaluate_promotion(cand, inc, base).bootstrap.lcb
    assert cs.evaluate_promotion(cand, inc, replace(base, min_confidence_margin=lcb)).promote  # >= boundary
    d = cs.evaluate_promotion(cand, inc, replace(base, min_confidence_margin=lcb + 1e-9))
    assert not d.promote and "BOOTSTRAP_LCB_BELOW_MARGIN" in codes(d.reasons)
    # noisy improvement: mean positive but LCB negative
    cand2, inc2 = paired(improve=0.0)
    for i, e in enumerate(cand2["episodes"]):
        e["lane_keeping_score"] = min(1.0, inc2["episodes"][i]["lane_keeping_score"] + (0.2 if i % 2 else -0.15))
    cand2["lane_keeping_score"] = 0.95
    d = cs.evaluate_promotion(cand2, inc2, base)
    assert d.bootstrap.lcb < 0 <= d.bootstrap.mean_delta or d.bootstrap.lcb < 0
    assert "BOOTSTRAP_LCB_BELOW_MARGIN" in codes(d.reasons)


def test_bootstrap_safety_non_regression():
    cand, inc = paired(improve=0.2)
    for i in (0, 1, 2):
        cand["episodes"][i]["collided"] = True
        inc["episodes"][i]["collided"] = False
    cfg = cs.SelectorConfig(enable_bootstrap=True, bootstrap_samples=300, bootstrap_safety_non_regression=True)
    d = cs.evaluate_promotion(cand, inc, cfg)
    assert d.bootstrap.collision_lcb < 0
    assert "BOOTSTRAP_COLLISION_REGRESSION" in codes(d.reasons)
    d = cs.evaluate_promotion(cand, inc, replace(cfg, bootstrap_safety_non_regression=False))
    assert "BOOTSTRAP_COLLISION_REGRESSION" not in codes(d.reasons)
    cand, inc = paired(improve=0.2)
    for i in (0, 1, 2, 3):
        cand["episodes"][i]["critical_mistakes"] = {"a": 1}
    d = cs.evaluate_promotion(cand, inc, cfg)
    assert "BOOTSTRAP_CRITICAL_REGRESSION" in codes(d.reasons)
    cand, inc = paired(improve=0.2)
    d = cs.evaluate_promotion(cand, inc, cfg)
    assert d.bootstrap.collision_lcb == 0.0 and d.bootstrap.critical_lcb == 0.0
    assert d.promote
    assert d.bootstrap.to_dict()["n_pairs"] == 12


def test_bootstrap_requires_paired_episodes():
    cfg = cs.SelectorConfig(enable_bootstrap=True)
    raises(cs.CheckpointValidationError, cs.evaluate_promotion, better(), ck(), cfg, match="no per-episode")
    cand, inc = paired()
    cand["episodes"] = cand["episodes"][:-1]
    raises(cs.CheckpointValidationError, cs.evaluate_promotion, cand, inc, cfg, match="paired")
    cand, inc = paired()
    inc["episodes"] = inc["episodes"][:-1]
    raises(cs.CheckpointValidationError, cs.evaluate_promotion, cand, inc, cfg, match="paired")
    d = cs.evaluate_promotion(better(), ck())
    assert d.bootstrap is None


# ---------------------------------------------------------------------------
# Ledger model + rollback
# ---------------------------------------------------------------------------


def build_ledger():
    led = cs.PromotionLedger()
    a = ck("A")
    led = cs.record_baseline(led, a)
    b = better("B")
    d = cs.evaluate_promotion(b, a)
    assert d.promote
    led = cs.record_decision(led, d, b)
    c = better("C", lane_keeping_score=0.95)
    d = cs.evaluate_promotion(c, b)
    assert d.promote
    led = cs.record_decision(led, d, c)
    bad = better("D", collision_rate=0.5)
    d = cs.evaluate_promotion(bad, c)
    assert not d.promote
    led = cs.record_decision(led, d, bad)
    return led


def test_ledger_recording():
    led = build_ledger()
    assert led.active_checkpoint_id == "C"
    assert [e.kind for e in led.entries] == ["baseline", "promote", "promote", "reject"]
    assert [e.seq for e in led.entries] == [0, 1, 2, 3]
    assert led.promoted_history() == ["A", "B", "C"]
    assert led.entries[3].reasons[0].code == "COLLISION_RATE_INCREASE"
    raises(cs.CheckpointValidationError, cs.record_baseline, led, ck("Z"))
    d = cs.evaluate_promotion(better("E"), ck("B"))
    raises(cs.CheckpointValidationError, cs.record_decision, led, d, better("E"), match="not the active")
    d = cs.evaluate_promotion(better("E"), ck("C"))
    raises(cs.CheckpointValidationError, cs.record_decision, led, d, better("F"), match="does not match")
    raises(cs.CheckpointValidationError, cs.record_decision, led, "x", better("E"))
    raises(cs.CheckpointValidationError, cs.record_decision, cs.PromotionLedger(), d, better("E"), match="baseline")
    led2 = cs.record_rollback(led, "B")
    assert led2.active_checkpoint_id == "B" and led2.entries[-1].kind == "rollback"
    assert led2.entries[-1].report.checkpoint_id == "B"
    raises(cs.CheckpointValidationError, cs.record_rollback, led, "B".replace("B", "D"), match="never promoted")
    raises(cs.CheckpointValidationError, cs.record_rollback, led, "C", match="currently active")
    raises(cs.CheckpointValidationError, cs.record_rollback, led, "")
    assert cs.ledger_from_dict(cs.ledger_to_dict(led2)) == led2
    raises(cs.CheckpointValidationError, cs.ledger_to_dict, {})


def test_ledger_schema_validation():
    d = cs.ledger_to_dict(build_ledger())
    for mut in (
        lambda x: x.update(schema_version=2),
        lambda x: x.update(schema_version=True),
        lambda x: x.update(schema_version=1.0),
        lambda x: x.update(extra=1),
        lambda x: x.pop("entries"),
        lambda x: x.update(entries={}),
        lambda x: x.update(active_checkpoint_id="A"),
        lambda x: x.update(active_checkpoint_id=None),
        lambda x: x.update(active_checkpoint_id=""),
        lambda x: x["entries"][1].update(seq=5),
        lambda x: x["entries"][1].update(seq=True),
        lambda x: x["entries"][1].update(kind="weird"),
        lambda x: x["entries"][1].update(kind=3),
        lambda x: x["entries"][1].update(previous_id=""),
        lambda x: x["entries"][1].pop("report"),
        lambda x: x["entries"][1]["report"].update(checkpoint_id="other"),
        lambda x: x["entries"][1].update(reasons={}),
        lambda x: x["entries"][3]["reasons"][0].pop("code"),
        lambda x: x["entries"][3]["reasons"][0].update(message=5),
        lambda x: x["entries"][3].update(reasons=[5]),
        lambda x: x["entries"].__setitem__(0, 4),
    ):
        x = copy.deepcopy(d)
        mut(x)
        raises(cs.CheckpointValidationError, cs.ledger_from_dict, x)
    raises(cs.CheckpointValidationError, cs.ledger_from_dict, [])
    empty = cs.ledger_to_dict(cs.PromotionLedger())
    assert cs.ledger_from_dict(empty) == cs.PromotionLedger()
    empty["active_checkpoint_id"] = "A"
    raises(cs.CheckpointValidationError, cs.ledger_from_dict, empty)


def test_rollback_no_issue():
    led = build_ledger()
    r = cs.evaluate_rollback(better("C", lane_keeping_score=0.95), led)
    assert r.should_rollback is False and r.target_checkpoint_id is None and r.reasons == ()
    assert r.active_checkpoint_id == "C"


def test_rollback_on_breach_and_degradation():
    led = build_ledger()
    r = cs.evaluate_rollback(better("C", hardware={"vram_gb": 4.5}), led)
    assert r.should_rollback and r.target_checkpoint_id == "B"
    assert codes(r.reasons) == ["ACTIVE_VRAM_BUDGET_EXCEEDED"]
    r = cs.evaluate_rollback(better("C", hardware={"vram_gb": 4.0, "supervisor_rss_gb": 12.0,
                                                  "infer_latency_ms": 50.0}), led)
    assert not r.should_rollback
    r = cs.evaluate_rollback(better("C", hardware={"supervisor_rss_gb": 12.5, "infer_latency_ms": 51}), led)
    assert codes(r.reasons) == ["ACTIVE_SUPERVISOR_RSS_BUDGET_EXCEEDED", "ACTIVE_INFER_LATENCY_BUDGET_EXCEEDED"]
    r = cs.evaluate_rollback(better("C", min_ttc_s=1.0), led)
    assert codes(r.reasons) == ["ACTIVE_MIN_TTC_DEGRADED"] and r.target_checkpoint_id == "B"
    r = cs.evaluate_rollback(better("C", collision_rate=0.06), led)
    assert codes(r.reasons) == ["ACTIVE_COLLISION_RATE_DEGRADED"]
    r = cs.evaluate_rollback(better("C", critical_mistakes={"off_road_left": 0, "red_light_violation": 1,
                                                           "vru": 1}), led)
    assert "ACTIVE_CRITICAL_MISTAKE_DEGRADED" in codes(r.reasons)
    assert "ACTIVE_CRITICAL_TOTAL_DEGRADED" in codes(r.reasons)
    r = cs.evaluate_rollback(better("C"), led, cs.SelectorConfig(min_ttc_floor_s=1.6))
    assert "ACTIVE_MIN_TTC_BELOW_FLOOR" in codes(r.reasons)
    raises(cs.CheckpointValidationError, cs.evaluate_rollback, better("B"), led, match="not the ledger")
    raises(cs.CheckpointValidationError, cs.evaluate_rollback, better("B"), cs.PromotionLedger(), match="no active")
    assert r.to_dict()["active_checkpoint_id"] == "C"


def test_rollback_skips_bad_targets_and_no_target():
    led = cs.record_baseline(cs.PromotionLedger(), ck("A"))
    b = better("B")
    led = cs.record_decision(led, cs.evaluate_promotion(b, ck("A")), b)
    c = better("C", lane_keeping_score=0.95)
    led = cs.record_decision(led, cs.evaluate_promotion(c, b), c)
    # B is not known-good under a tighter latency budget? Use vram: mark B stored report as over budget
    ents = list(led.entries)
    bad_b = replace(ents[1].report, hardware=replace(ents[1].report.hardware, vram_gb=9.0))
    led_bad_b = replace(led, entries=(ents[0], replace(ents[1], report=bad_b), ents[2]))
    r = cs.evaluate_rollback(better("C", collision_rate=0.5), led_bad_b)
    assert r.should_rollback and r.target_checkpoint_id == "A"
    bad_a = replace(ents[0].report, min_ttc_s=0.1)
    led_none = replace(led, entries=(replace(ents[0], report=bad_a), replace(ents[1], report=bad_b), ents[2]))
    r = cs.evaluate_rollback(better("C", collision_rate=0.5), led_none, cs.SelectorConfig(min_ttc_floor_s=0.5))
    assert not r.should_rollback and r.target_checkpoint_id is None
    assert codes(r.reasons)[-1] == "NO_KNOWN_GOOD_TARGET"
    # baseline active breaching with no history
    r = cs.evaluate_rollback(ck("A", hardware={"vram_gb": 8.0}), cs.record_baseline(cs.PromotionLedger(), ck("A")))
    assert not r.should_rollback and "NO_KNOWN_GOOD_TARGET" in codes(r.reasons)
    # after a rollback, previous = the checkpoint active before
    led_rb = cs.record_rollback(led, "A")
    r = cs.evaluate_rollback(ck("A", collision_rate=0.5), led_rb)
    assert r.should_rollback and r.target_checkpoint_id in ("B", "C")


# ---------------------------------------------------------------------------
# Ledger IO
# ---------------------------------------------------------------------------


class Tmp:
    def __enter__(self):
        self._t = tempfile.TemporaryDirectory(prefix="rlcs_")
        return Path(self._t.name)

    def __exit__(self, *a):
        self._t.cleanup()
        return False


def leftovers(d: Path):
    return sorted(p.name for p in d.iterdir() if ".tmp" in p.name or ".bak." in p.name)


def test_ledger_roundtrip_and_deterministic_bytes():
    led = build_ledger()
    with Tmp() as t:
        p = t / "ledger.json"
        assert cs.save_ledger(led, p) == p
        assert cs.load_ledger(p) == led
        b1 = p.read_bytes()
        cs.save_ledger(cs.load_ledger(p), t / "copy.json")
        assert (t / "copy.json").read_bytes() == b1
        assert leftovers(t) == []
        raw = json.loads(b1.decode("utf-8"))
        assert raw["schema_version"] == 1


def test_ledger_overwrite_rules():
    led = build_ledger()
    with Tmp() as t:
        p = t / "ledger.json"
        cs.save_ledger(led, p)
        before = p.read_bytes()
        raises(cs.LedgerIntegrityError, cs.save_ledger, cs.PromotionLedger(), p, match="overwrite=False")
        assert p.read_bytes() == before
        cs.save_ledger(cs.PromotionLedger(), p, overwrite=True)
        assert cs.load_ledger(p) == cs.PromotionLedger()
        raises(cs.CheckpointValidationError, cs.save_ledger, led, p, overwrite=1)
        sub = t / "dir.json"
        sub.mkdir()
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, sub, overwrite=True, match="not a regular file")
        raises(cs.LedgerIntegrityError, cs.load_ledger, sub, match="not a regular file")


def test_save_rejects_invalid_ledger_before_writing():
    with Tmp() as t:
        p = t / "new" / "ledger.json"
        bad = cs.PromotionLedger(active_checkpoint_id="X")
        raises(cs.CheckpointSelectorError, cs.save_ledger, bad, p)
        assert not (t / "new").exists()
        raises(cs.CheckpointSelectorError, cs.save_ledger, {"a": 1}, p)


def _symlink_or_skip(src, dst, target_is_directory=False):
    try:
        os.symlink(src, dst, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError):
        return False
    return True


def test_symlink_target_rejected():
    led = build_ledger()
    with Tmp() as t:
        real = t / "real.json"
        cs.save_ledger(led, real)
        link = t / "link.json"
        if not _symlink_or_skip(real, link):
            return
        raises(cs.LedgerIntegrityError, cs.load_ledger, link, match="symlink")
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, link, overwrite=True, match="symlink")
        assert cs.load_ledger(real) == led
        dangling = t / "dangling.json"
        _symlink_or_skip(t / "missing.json", dangling)
        raises(cs.LedgerIntegrityError, cs.load_ledger, dangling, match="symlink")
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, dangling, match="symlink")
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, dangling, overwrite=True, match="symlink")
        assert os.path.islink(dangling) and not (t / "missing.json").exists()


def test_symlink_parent_rejected():
    led = build_ledger()
    with Tmp() as t:
        realdir = t / "realdir"
        realdir.mkdir()
        cs.save_ledger(led, realdir / "l.json")
        pdir = t / "pdir"
        if not _symlink_or_skip(realdir, pdir, target_is_directory=True):
            return
        raises(cs.LedgerIntegrityError, cs.load_ledger, pdir / "l.json", match="symlink")
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, pdir / "l.json", overwrite=True, match="symlink")
        # nested parent
        (realdir / "sub").mkdir()
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, pdir / "sub" / "x.json", match="symlink")
        dpar = t / "dangle_dir"
        _symlink_or_skip(t / "nowhere", dpar, target_is_directory=True)
        raises(cs.LedgerIntegrityError, cs.save_ledger, led, dpar / "x.json", match="symlink")
        raises(cs.LedgerIntegrityError, cs.load_ledger, dpar / "x.json", match="symlink")
        assert not (t / "nowhere").exists()
        assert sorted(x.name for x in realdir.iterdir()) == ["l.json", "sub"]


def write_raw(p: Path, data: bytes):
    p.write_bytes(data)


def test_load_strict_json_and_encoding():
    led = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(led, p)
        good = p.read_text(encoding="utf-8")
        cases = [
            good.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1', 1),
            good.replace('"collision_rate": 0.1', '"collision_rate": NaN', 1),
            good.replace('"collision_rate": 0.1', '"collision_rate": Infinity', 1),
            good.replace('"collision_rate": 0.1', '"collision_rate": -Infinity', 1),
            good[: len(good) // 2],
            "",
            "[]",
            good + "{}",
            good.replace('"candidate_value": 0.5', '"candidate_value": NaN', 1),
            good.replace('"incumbent_value": 0.05', '"incumbent_value": Infinity', 1),
        ]
        assert '"candidate_value": 0.5' in good and '"incumbent_value": 0.05' in good
        for i, txt in enumerate(cases):
            write_raw(p, txt.encode("utf-8"))
            raises(cs.LedgerIntegrityError, cs.load_ledger, p)
        write_raw(p, good.encode("utf-8")[:-5] + b"\xff\xfe\n")
        raises(cs.LedgerIntegrityError, cs.load_ledger, p, match="UTF-8")
        bad_schema = json.loads(good)
        bad_schema["entries"][0]["report"]["collision_rate"] = 2.0
        write_raw(p, json.dumps(bad_schema).encode("utf-8"))
        raises(cs.LedgerIntegrityError, cs.load_ledger, p, match="schema")
        raises(cs.LedgerIntegrityError, cs.load_ledger, t / "absent.json", match="cannot open")


def test_utf8_roundtrip_non_ascii_ids():
    led = cs.record_baseline(cs.PromotionLedger(), ck("caf\u00e9-\u00fc"))
    with Tmp() as t:
        p = t / "u.json"
        cs.save_ledger(led, p)
        assert cs.load_ledger(p) == led


class Patch:
    def __init__(self):
        self.undo_list = []

    def setattr(self, obj, name, val):
        self.undo_list.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def undo(self):
        for obj, name, old in reversed(self.undo_list):
            setattr(obj, name, old)
        self.undo_list.clear()


def _failing_replace_on_commit(patch, exc_factory, also_fail_restore=None):
    """Make os.replace fail when publishing the temp file onto the ledger."""
    real = os.replace
    state = {"commit_failed": False}

    def fake(src, dst, *a, **kw):
        s = os.fspath(src)
        if os.path.basename(s).startswith(".") and s.endswith(".tmp") and not state["commit_failed"]:
            state["commit_failed"] = True
            raise exc_factory()
        if also_fail_restore is not None and ".bak." in os.path.basename(s) and state["commit_failed"]:
            raise also_fail_restore()
        return real(src, dst, *a, **kw)

    patch.setattr(os, "replace", fake)
    return state


def _with_patch(fn):
    patch = Patch()
    try:
        fn(patch)
    finally:
        patch.undo()


def test_overwrite_commit_failure_rolls_back():
    old = build_ledger()
    new = cs.PromotionLedger()
    for factory in (lambda: OSError("disk full"), lambda: KeyboardInterrupt()):
        with Tmp() as t:
            p = t / "l.json"
            cs.save_ledger(old, p)
            before = p.read_bytes()

            def run(patch, factory=factory):
                _failing_replace_on_commit(patch, factory)
                raises(type(factory()), cs.save_ledger, new, p, overwrite=True)

            _with_patch(run)
            assert p.read_bytes() == before
            assert cs.load_ledger(p) == old
            assert leftovers(t) == []


def test_overwrite_restore_failure_preserves_backup():
    old = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(old, p)
        before = p.read_bytes()

        def run(patch):
            _failing_replace_on_commit(patch, lambda: OSError("commit"), lambda: OSError("restore"))
            e = raises(cs.LedgerIntegrityError, cs.save_ledger, cs.PromotionLedger(), p, overwrite=True,
                       match="preserved at")
            assert ".bak." in str(e)

        _with_patch(run)
        baks = [x for x in t.iterdir() if ".bak." in x.name]
        assert len(baks) == 1 and baks[0].read_bytes() == before
        assert not p.exists()
        assert [x.name for x in t.iterdir() if x.name.startswith(".")] == []


def test_overwrite_restore_keyboardinterrupt_preserves_backup():
    old = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(old, p)
        before = p.read_bytes()

        def run(patch):
            _failing_replace_on_commit(patch, lambda: OSError("commit"), lambda: KeyboardInterrupt())
            raises(KeyboardInterrupt, cs.save_ledger, cs.PromotionLedger(), p, overwrite=True)

        _with_patch(run)
        baks = [x for x in t.iterdir() if ".bak." in x.name]
        assert len(baks) == 1 and baks[0].read_bytes() == before


def test_backup_creation_failure_keeps_old():
    old = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(old, p)
        before = p.read_bytes()
        real = os.replace

        def run(patch):
            def fake(src, dst, *a, **kw):
                if ".bak." in os.path.basename(os.fspath(dst)):
                    raise OSError("cannot back up")
                return real(src, dst, *a, **kw)
            patch.setattr(os, "replace", fake)
            raises(OSError, cs.save_ledger, cs.PromotionLedger(), p, overwrite=True)

        _with_patch(run)
        assert p.read_bytes() == before
        assert leftovers(t) == []


def test_fresh_dir_cleanup_on_failure():
    for factory in (lambda: OSError("x"), lambda: KeyboardInterrupt()):
        with Tmp() as t:
            p = t / "a" / "b" / "l.json"

            def run(patch, factory=factory):
                _failing_replace_on_commit(patch, factory)
                raises(type(factory()), cs.save_ledger, build_ledger(), p)

            _with_patch(run)
            assert not (t / "a").exists(), factory()

    # failure while writing temp in a fresh dir
    with Tmp() as t:
        p = t / "a" / "l.json"

        def run(patch):
            def boom(fd):
                raise OSError("fsync")
            patch.setattr(os, "fsync", boom)
            raises(OSError, cs.save_ledger, build_ledger(), p)

        _with_patch(run)
        assert not (t / "a").exists()

    # pre-existing empty dir is kept
    with Tmp() as t:
        (t / "keep").mkdir()
        p = t / "keep" / "l.json"

        def run(patch):
            _failing_replace_on_commit(patch, lambda: OSError("x"))
            raises(OSError, cs.save_ledger, build_ledger(), p)

        _with_patch(run)
        assert (t / "keep").is_dir() and list((t / "keep").iterdir()) == []

    # success creates dirs
    with Tmp() as t:
        p = t / "a" / "b" / "l.json"
        cs.save_ledger(build_ledger(), p)
        assert cs.load_ledger(p) == build_ledger()


def test_fresh_commit_failure_leaves_no_partial_file():
    with Tmp() as t:
        p = t / "l.json"

        def run(patch):
            _failing_replace_on_commit(patch, lambda: OSError("x"))
            raises(OSError, cs.save_ledger, build_ledger(), p)

        _with_patch(run)
        assert list(t.iterdir()) == []


def test_fsync_called_for_file():
    calls = []
    real = os.fsync

    def run(patch):
        def spy(fd):
            calls.append(fd)
            return real(fd)
        patch.setattr(os, "fsync", spy)
        with Tmp() as t:
            cs.save_ledger(build_ledger(), t / "l.json")

    _with_patch(run)
    assert len(calls) >= 1


def test_save_rejects_nan_in_reason_values():
    led = build_ledger()
    ents = list(led.entries)
    r0 = ents[3].reasons[0]
    bad = replace(led, entries=tuple(ents[:3]) + (replace(ents[3], reasons=(replace(r0, candidate_value=float("nan")),)),))
    with Tmp() as t:
        p = t / "n.json"
        raises(cs.CheckpointSelectorError, cs.save_ledger, bad, p)
        assert not p.exists()


def _after_backup_move_raises(patch, factory):
    """Skeptic 2 window: the dest -> backup rename completes, then the exception lands."""
    real = os.replace

    def fake(src, dst, *a, **kw):
        r = real(src, dst, *a, **kw)
        if ".bak." in os.path.basename(os.fspath(dst)):
            raise factory()
        return r

    patch.setattr(os, "replace", fake)


def test_interrupt_right_after_backup_move_restores_old_ledger():
    old = build_ledger()
    for factory in (lambda: KeyboardInterrupt(), lambda: OSError("EIO")):
        with Tmp() as t:
            p = t / "l.json"
            cs.save_ledger(old, p)
            before = p.read_bytes()

            def run(patch, factory=factory):
                _after_backup_move_raises(patch, factory)
                raises(type(factory()), cs.save_ledger, cs.PromotionLedger(), p, overwrite=True)

            _with_patch(run)
            assert p.exists(), "old ledger lost"
            assert p.read_bytes() == before
            assert cs.load_ledger(p) == old
            assert leftovers(t) == []


def test_interrupt_after_backup_move_and_restore_failure_preserves_backup():
    old = build_ledger()
    for restore_factory, expect in ((lambda: OSError("restore"), cs.LedgerIntegrityError),
                                    (lambda: KeyboardInterrupt(), KeyboardInterrupt)):
        with Tmp() as t:
            p = t / "l.json"
            cs.save_ledger(old, p)
            before = p.read_bytes()
            real = os.replace

            def run(patch, restore_factory=restore_factory, expect=expect):
                state = {"moved": False}

                def fake(src, dst, *a, **kw):
                    s_ = os.fspath(src)
                    if ".bak." in os.path.basename(s_):
                        raise restore_factory()  # restore backup -> dest fails
                    r = real(src, dst, *a, **kw)
                    if ".bak." in os.path.basename(os.fspath(dst)):
                        raise OSError("after backup move")
                    return r

                patch.setattr(os, "replace", fake)
                e = raises(expect, cs.save_ledger, cs.PromotionLedger(), p, overwrite=True)
                if expect is cs.LedgerIntegrityError:
                    assert "preserved at" in str(e) and ".bak." in str(e)

            _with_patch(run)
            baks = [x for x in t.iterdir() if ".bak." in x.name]
            assert len(baks) == 1 and baks[0].read_bytes() == before, "backup with old ledger lost"


def test_load_rejects_overflowing_float_literals():
    led = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(led, p)
        good = p.read_text(encoding="utf-8")
        assert '"candidate_value": 0.5' in good and '"incumbent_value": 0.05' in good
        assert '"limit": 0.05' in good and '"collision_rate": 0.1' in good
        for tok in ("1e999", "-1e999", "1E999"):
            for needle in ('"candidate_value": 0.5', '"incumbent_value": 0.05', '"limit": 0.05',
                           '"collision_rate": 0.1', '"min_ttc_s": 1.5', '"vram_gb": 2.0'):
                write_raw(p, good.replace(needle, needle.split(":")[0] + ": " + tok, 1).encode("utf-8"))
                raises(cs.LedgerIntegrityError, cs.load_ledger, p)
        write_raw(p, good.encode("utf-8"))
        assert cs.load_ledger(p) == led


def test_reason_non_finite_values_rejected_in_memory_and_on_save():
    led = build_ledger()
    ents = list(led.entries)
    r0 = ents[3].reasons[0]
    for bad in (float("inf"), float("-inf"), float("nan"), [1.0, float("inf")], {"a": float("nan")}):
        for fld in ("candidate_value", "incumbent_value", "limit"):
            bad_led = replace(led, entries=tuple(ents[:3]) + (
                replace(ents[3], reasons=(replace(r0, **{fld: bad}),)),))
            raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(bad_led))
            with Tmp() as t:
                p = t / "n.json"
                raises(cs.CheckpointSelectorError, cs.save_ledger, bad_led, p)
                assert not p.exists()
    # finite and non-numeric reason values stay accepted
    ok = replace(led, entries=tuple(ents[:3]) + (replace(ents[3], reasons=(replace(r0, limit=None, incumbent_value="s1"),)),))
    assert cs.ledger_from_dict(cs.ledger_to_dict(ok)) == ok


def _deep_ledger_json(depth, leaf_text):
    d = cs.ledger_to_dict(build_ledger())
    s = json.dumps(d)
    nest = "[" * depth + leaf_text + "]" * depth
    assert '"candidate_value": 0.5' in s
    return s.replace('"candidate_value": 0.5', '"candidate_value": ' + nest, 1)


def _deep_value(depth, leaf):
    v = leaf
    for _ in range(depth):
        v = [v]
    return v


def test_deeply_nested_reason_values_no_recursion_error():
    for depth in (2000, 5000):
        with Tmp() as t:
            p = t / "deep.json"
            # valid finite leaf at depth 2000+
            write_raw(p, _deep_ledger_json(depth, "0.5").encode("utf-8"))
            led = cs.load_ledger(p)
            assert cs.ledger_from_dict(cs.ledger_to_dict(led)) == led
            # resave must not leak a bare RecursionError
            try:
                cs.save_ledger(led, t / "resave.json")
            except cs.CheckpointSelectorError:
                pass
            # non-finite leaf at depth 2000+
            write_raw(p, _deep_ledger_json(depth, "1e999").encode("utf-8"))
            raises(cs.LedgerIntegrityError, cs.load_ledger, p)
        # JSON decoder itself recurses at extreme depth: still a LedgerIntegrityError, never RecursionError
        with Tmp() as t:
            p = t / "extreme.json"
            write_raw(p, _deep_ledger_json(50000, "0.5").encode("utf-8"))
            raises(cs.LedgerIntegrityError, cs.load_ledger, p)
        led = build_ledger()
        ents = list(led.entries)
        r0 = ents[3].reasons[0]
        ok = replace(led, entries=tuple(ents[:3]) + (
            replace(ents[3], reasons=(replace(r0, candidate_value=_deep_value(depth, 0.5)),)),))
        assert cs.ledger_from_dict(cs.ledger_to_dict(ok)) == ok
        bad = replace(led, entries=tuple(ents[:3]) + (
            replace(ents[3], reasons=(replace(r0, limit=_deep_value(depth, float("-inf"))),)),))
        raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(bad))
        with Tmp() as t:
            try:
                cs.save_ledger(ok, t / "s.json")
            except cs.CheckpointSelectorError:
                pass
            raises(cs.CheckpointSelectorError, cs.save_ledger, bad, t / "b.json")


def test_reason_tuple_and_numpy_non_finite_rejected():
    led = build_ledger()
    ents = list(led.entries)
    r0 = ents[3].reasons[0]
    for bad in ((1, float("inf")), (float("nan"),), [(1, (2, float("-inf")))],
                np.float32("nan"), np.float32("inf"), np.float64("-inf"), [np.float32("nan")],
                {"k": np.float32("nan")}, (np.float32("inf"),)):
        for fld in ("candidate_value", "incumbent_value", "limit"):
            bad_led = replace(led, entries=tuple(ents[:3]) + (
                replace(ents[3], reasons=(replace(r0, **{fld: bad}),)),))
            raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(bad_led))
    ok = replace(led, entries=tuple(ents[:3]) + (
        replace(ents[3], reasons=(replace(r0, candidate_value=(1, 2.5), limit=np.float32(0.5)),)),))
    cs.ledger_from_dict(cs.ledger_to_dict(ok))


def test_restore_keyboardinterrupt_leaves_no_temp_file():
    old = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(old, p)
        before = p.read_bytes()
        real = os.replace

        def run(patch):
            def fake(src, dst, *a, **kw):
                if ".bak." in os.path.basename(os.fspath(src)):
                    raise KeyboardInterrupt()
                return real(src, dst, *a, **kw)
            patch.setattr(os, "replace", fake)
            _failing_replace_on_commit(patch, lambda: OSError("commit"))
            # _failing_replace_on_commit overwrote os.replace; combine both behaviours
            commit_fake = os.replace

            def both(src, dst, *a, **kw):
                if ".bak." in os.path.basename(os.fspath(src)):
                    raise KeyboardInterrupt()
                return commit_fake(src, dst, *a, **kw)
            patch.setattr(os, "replace", both)
            raises(KeyboardInterrupt, cs.save_ledger, cs.PromotionLedger(), p, overwrite=True)

        _with_patch(run)
        names = sorted(x.name for x in t.iterdir())
        baks = [x for x in t.iterdir() if ".bak." in x.name]
        assert len(baks) == 1 and baks[0].read_bytes() == before
        assert [n for n in names if n.endswith(".tmp") and ".bak." not in n] == [], names


def test_successful_overwrite_leaves_no_backup():
    old = build_ledger()
    with Tmp() as t:
        p = t / "l.json"
        cs.save_ledger(old, p)
        cs.save_ledger(cs.PromotionLedger(), p, overwrite=True)
        assert cs.load_ledger(p) == cs.PromotionLedger()
        assert sorted(x.name for x in t.iterdir()) == ["l.json"]
        cs.save_ledger(old, p, overwrite=True)
        assert cs.load_ledger(p) == old
        assert leftovers(t) == []
        assert sorted(x.name for x in t.iterdir()) == ["l.json"]


def _ledger_with_reason_value(value):
    led = build_ledger()
    ents = list(led.entries)
    r0 = ents[3].reasons[0]
    return replace(led, entries=tuple(ents[:3]) + (
        replace(ents[3], reasons=(replace(r0, candidate_value=value),)),))


def _with_alarm(seconds, fn, *a, **kw):
    import signal

    def handler(signum, frame):
        raise TimeoutError(f"call did not finish within {seconds}s (hang)")

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn(*a, **kw)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _cyclic_values():
    a = []
    a.append(a)
    d = {}
    d["self"] = d
    x = []
    y = [x]
    x.append(y)
    p = {}
    q = {"p": p}
    p["q"] = q
    deep = [1.0]
    inner = deep
    for _ in range(50):
        inner = [inner]
    inner.append(deep)  # cycle not at the root
    deep.append(inner)
    return {"self_list": a, "self_dict": d, "mutual_lists": x, "mutual_dicts": p, "nested_cycle": deep}


def test_cyclic_reason_values_rejected_without_hang():
    for label, val in _cyclic_values().items():
        led = _ledger_with_reason_value(val)
        _with_alarm(5, lambda: raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(led),
                                     match="circular"))
        with Tmp() as t:
            p = t / "c.json"
            _with_alarm(5, lambda: raises(cs.CheckpointValidationError, cs.save_ledger, led, p, match="circular"))
            assert not p.exists(), label
            assert list(t.iterdir()) == [], label


def test_shared_non_cyclic_references_accepted():
    shared = [1.0]
    v = [shared, shared]
    led = _ledger_with_reason_value(v)
    assert _with_alarm(5, cs.ledger_from_dict, cs.ledger_to_dict(led)) == led
    sd = {"k": 2.0}
    led2 = _ledger_with_reason_value({"a": sd, "b": [sd, (sd,)], "c": sd})
    assert _with_alarm(5, cs.ledger_from_dict, cs.ledger_to_dict(led2)) == led2
    # shared container appearing again after its subtree finished, deeper in another branch
    led3 = _ledger_with_reason_value([shared, [[shared]], {"x": shared}])
    assert _with_alarm(5, cs.ledger_from_dict, cs.ledger_to_dict(led3)) == led3
    with Tmp() as t:
        p = t / "s.json"
        cs.save_ledger(led, p)
        assert cs.load_ledger(p).entries[3].reasons[0].candidate_value == [[1.0], [1.0]]


def test_shared_reference_with_non_finite_leaf_rejected():
    for leaf in (float("nan"), float("inf"), np.float32("nan")):
        bad = [leaf]
        led = _ledger_with_reason_value([bad, bad])
        _with_alarm(5, lambda: raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(led)))
        # shared container first reached through a branch that is checked, then reused
        led2 = _ledger_with_reason_value({"a": [[bad]], "b": bad})
        _with_alarm(5, lambda: raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(led2)))


def test_diamond_dag_depth_30_is_linear():
    import time
    a = [0.5]
    for _ in range(30):
        a = [a, a]
    led = _ledger_with_reason_value(a)
    t0 = time.perf_counter()
    assert _with_alarm(5, cs.ledger_from_dict, cs.ledger_to_dict(led)) == led
    assert time.perf_counter() - t0 < 2.0
    b = [float("nan")]
    for _ in range(30):
        b = [b, b]
    bad = _ledger_with_reason_value(b)
    _with_alarm(5, lambda: raises(cs.CheckpointValidationError, cs.ledger_from_dict, cs.ledger_to_dict(bad)))


def test_module_is_standalone_and_ascii():
    src = (ROOT / "python" / "rl" / "checkpoint_selector.py").read_text(encoding="utf-8")
    assert src.isascii()
    import ast
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    assert mods <= set(sys.stdlib_module_names) | {"numpy", "__future__"}, mods
    assert not (ROOT / "python" / "rl" / "__init__.py").exists() or True
    tsrc = Path(__file__).read_text(encoding="utf-8")
    assert ("\nimport " + "pytest") not in tsrc


def _main() -> int:
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except BaseException as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
            traceback.print_exc()
    print(f"{len(fns) - failed}/{len(fns)} passed")
    return 0 if failed == 0 and fns else 1


if __name__ == "__main__":
    sys.exit(_main())
