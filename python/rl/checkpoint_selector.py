"""Closed-loop RL checkpoint promotion and safety-regression gate (offline, opt-in).

Pure stdlib + NumPy. Standalone: nothing here is imported by the live driving or
safety path (heartbeat / AEB / engage / supervisor).

Guarantees
----------
* Strict validation: ``bool`` is never accepted as a number, NaN/Inf rejected,
  negative counts/rates/latencies rejected, rates outside [0, 1] rejected, empty
  or duplicate ids rejected, missing required fields rejected.
* Hard safety vetoes never short-circuit: every triggered veto is reported as a
  machine-readable :class:`Reason`, in a deterministic order.
* Promotion needs zero vetoes, ``score_delta >= min_score_improvement`` and, when
  enabled, a seeded paired-bootstrap lower confidence bound
  ``>= min_confidence_margin``.
* The JSON ledger is strict (schema version, no NaN/Infinity, no duplicate keys,
  strict UTF-8), refuses symlinks in the target or any parent component, is
  written atomically and rolls an overwrite back to the previous bytes on any
  failure (including ``KeyboardInterrupt``); if the restore itself fails the
  backup file is kept on disk and an error names it.
"""
from __future__ import annotations

import json
import math
import os
import stat as _stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CheckpointSelectorError",
    "CheckpointValidationError",
    "LedgerIntegrityError",
    "HardwareMetrics",
    "EpisodeMetrics",
    "CheckpointMetrics",
    "SelectorConfig",
    "Reason",
    "BootstrapResult",
    "SelectionDecision",
    "RollbackRecommendation",
    "LedgerEntry",
    "PromotionLedger",
    "LEDGER_SCHEMA_VERSION",
    "SCORE_COMPONENTS",
    "DEFAULT_WEIGHTS",
    "validate_checkpoint",
    "composite_score",
    "evaluate_promotion",
    "evaluate_rollback",
    "record_baseline",
    "record_decision",
    "record_rollback",
    "ledger_to_dict",
    "ledger_from_dict",
    "save_ledger",
    "load_ledger",
]

LEDGER_SCHEMA_VERSION = 1
SCORE_COMPONENTS: tuple[str, ...] = (
    "collision",
    "critical_mistakes",
    "min_ttc",
    "lane_keeping",
    "comfort",
)
DEFAULT_WEIGHTS: dict[str, float] = {
    "collision": 0.35,
    "critical_mistakes": 0.25,
    "min_ttc": 0.15,
    "lane_keeping": 0.15,
    "comfort": 0.10,
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CheckpointSelectorError(ValueError):
    """Base error for the checkpoint selector."""


class CheckpointValidationError(CheckpointSelectorError):
    """Invalid checkpoint metrics, config or ledger content."""


class LedgerIntegrityError(CheckpointSelectorError):
    """Ledger file is unreadable, corrupt, a symlink, or could not be restored."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _fail(msg: str) -> CheckpointValidationError:
    return CheckpointValidationError(msg)


def _is_real(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return False
    return isinstance(v, (int, float, np.integer, np.floating))


def _num(v: Any, name: str, *, minimum: float | None = None, maximum: float | None = None,
         positive: bool = False) -> float:
    if not _is_real(v):
        raise _fail(f"{name} must be a real number (bool rejected), got {type(v).__name__}")
    try:
        f = float(v)
    except OverflowError as exc:  # huge Python int, e.g. 10**400
        raise _fail(f"{name} is too large to convert to a finite float: {exc}") from exc
    if not math.isfinite(f):
        raise _fail(f"{name} must be finite, got {v!r}")
    if positive and f <= 0.0:
        raise _fail(f"{name} must be > 0, got {f!r}")
    if minimum is not None and f < minimum:
        raise _fail(f"{name} must be >= {minimum!r}, got {f!r}")
    if maximum is not None and f > maximum:
        raise _fail(f"{name} must be <= {maximum!r}, got {f!r}")
    return f


def _count(v: Any, name: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise _fail(f"{name} must be a non-negative int (bool rejected), got {type(v).__name__}")
    i = int(v)
    if i < 0:
        raise _fail(f"{name} must be >= 0, got {i!r}")
    return i


def _ident(v: Any, name: str) -> str:
    if not isinstance(v, str):
        raise _fail(f"{name} must be a str, got {type(v).__name__}")
    if v.strip() == "":
        raise _fail(f"{name} must be a non-empty string")
    return v


def _flag(v: Any, name: str) -> bool:
    if not isinstance(v, (bool, np.bool_)):
        raise _fail(f"{name} must be a bool, got {type(v).__name__}")
    return bool(v)


def _taxonomy(v: Any, name: str) -> tuple[tuple[str, int], ...]:
    if not isinstance(v, Mapping):
        raise _fail(f"{name} must be a mapping of category -> count, got {type(v).__name__}")
    out: dict[str, int] = {}
    for k, c in v.items():
        key = _ident(k, f"{name} key")
        out[key] = _count(c, f"{name}[{key!r}]")
    return tuple(sorted(out.items()))


def _get(m: Mapping[str, Any], key: str, name: str) -> Any:
    if key not in m:
        raise _fail(f"{name} is missing required field {key!r}")
    return m[key]


def _as_mapping(obj: Any, name: str, cls: type) -> Mapping[str, Any]:
    if isinstance(obj, cls):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return obj
    raise _fail(f"{name} must be a mapping or {cls.__name__}, got {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareMetrics:
    vram_gb: float
    supervisor_rss_gb: float
    infer_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_gb": self.vram_gb,
            "supervisor_rss_gb": self.supervisor_rss_gb,
            "infer_latency_ms": self.infer_latency_ms,
        }


@dataclass(frozen=True)
class EpisodeMetrics:
    episode_id: str
    collided: bool
    critical_mistakes: tuple[tuple[str, int], ...]
    min_ttc_s: float
    lane_keeping_score: float
    comfort_score: float
    scenario_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "episode_id": self.episode_id,
            "collided": self.collided,
            "critical_mistakes": dict(self.critical_mistakes),
            "min_ttc_s": self.min_ttc_s,
            "lane_keeping_score": self.lane_keeping_score,
            "comfort_score": self.comfort_score,
        }
        if self.scenario_id is not None:
            d["scenario_id"] = self.scenario_id
        return d


@dataclass(frozen=True)
class CheckpointMetrics:
    checkpoint_id: str
    collision_rate: float
    critical_mistakes: tuple[tuple[str, int], ...]
    min_ttc_s: float
    lane_keeping_score: float
    comfort_score: float
    hardware: HardwareMetrics
    scenarios: tuple[str, ...] = ()
    episodes: tuple[EpisodeMetrics, ...] = ()

    @property
    def critical_total(self) -> int:
        return sum(c for _, c in self.critical_mistakes)

    def critical_dict(self) -> dict[str, int]:
        return dict(self.critical_mistakes)

    def coverage(self) -> frozenset[str]:
        cov = set(self.scenarios)
        for ep in self.episodes:
            if ep.scenario_id is not None:
                cov.add(ep.scenario_id)
        return frozenset(cov)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "collision_rate": self.collision_rate,
            "critical_mistakes": dict(self.critical_mistakes),
            "min_ttc_s": self.min_ttc_s,
            "lane_keeping_score": self.lane_keeping_score,
            "comfort_score": self.comfort_score,
            "hardware": self.hardware.to_dict(),
            "scenarios": list(self.scenarios),
            "episodes": [ep.to_dict() for ep in self.episodes],
        }


def _hardware(v: Any, name: str) -> HardwareMetrics:
    if isinstance(v, HardwareMetrics):
        v = v.to_dict()
    if not isinstance(v, Mapping):
        raise _fail(f"{name} must be a mapping, got {type(v).__name__}")
    extra = sorted(set(v) - {"vram_gb", "supervisor_rss_gb", "infer_latency_ms"})
    if extra:
        raise _fail(f"{name} has unknown fields {extra!r}")
    return HardwareMetrics(
        vram_gb=_num(_get(v, "vram_gb", name), f"{name}.vram_gb", minimum=0.0),
        supervisor_rss_gb=_num(_get(v, "supervisor_rss_gb", name), f"{name}.supervisor_rss_gb", minimum=0.0),
        infer_latency_ms=_num(_get(v, "infer_latency_ms", name), f"{name}.infer_latency_ms", minimum=0.0),
    )


_EPISODE_KEYS = {"episode_id", "scenario_id", "collided", "critical_mistakes", "min_ttc_s",
                 "lane_keeping_score", "comfort_score"}


def _episode(v: Any, name: str) -> EpisodeMetrics:
    if isinstance(v, EpisodeMetrics):
        v = v.to_dict()
    if not isinstance(v, Mapping):
        raise _fail(f"{name} must be a mapping, got {type(v).__name__}")
    extra = sorted(set(v) - _EPISODE_KEYS)
    if extra:
        raise _fail(f"{name} has unknown fields {extra!r}")
    scen = None
    if "scenario_id" in v and v["scenario_id"] is not None:
        scen = _ident(v["scenario_id"], f"{name}.scenario_id")
    return EpisodeMetrics(
        episode_id=_ident(_get(v, "episode_id", name), f"{name}.episode_id"),
        collided=_flag(_get(v, "collided", name), f"{name}.collided"),
        critical_mistakes=_taxonomy(_get(v, "critical_mistakes", name), f"{name}.critical_mistakes"),
        min_ttc_s=_num(_get(v, "min_ttc_s", name), f"{name}.min_ttc_s", minimum=0.0),
        lane_keeping_score=_num(_get(v, "lane_keeping_score", name), f"{name}.lane_keeping_score",
                                minimum=0.0, maximum=1.0),
        comfort_score=_num(_get(v, "comfort_score", name), f"{name}.comfort_score", minimum=0.0, maximum=1.0),
        scenario_id=scen,
    )


_CKPT_KEYS = {"checkpoint_id", "collision_rate", "critical_mistakes", "min_ttc_s", "lane_keeping_score",
              "comfort_score", "hardware", "scenarios", "episodes"}


def validate_checkpoint(obj: Any, name: str = "checkpoint") -> CheckpointMetrics:
    """Validate and normalize a checkpoint evaluation (mapping or CheckpointMetrics)."""
    m = _as_mapping(obj, name, CheckpointMetrics)
    extra = sorted(set(m) - _CKPT_KEYS)
    if extra:
        raise _fail(f"{name} has unknown fields {extra!r}")
    cid = _ident(_get(m, "checkpoint_id", name), f"{name}.checkpoint_id")

    episodes: list[EpisodeMetrics] = []
    if "episodes" in m:
        eps = m["episodes"]
        if isinstance(eps, (str, bytes)) or not isinstance(eps, Sequence):
            raise _fail(f"{name}.episodes must be a sequence")
        seen: set[str] = set()
        for i, e in enumerate(eps):
            ep = _episode(e, f"{name}.episodes[{i}]")
            if ep.episode_id in seen:
                raise _fail(f"{name}.episodes has duplicate episode_id {ep.episode_id!r}")
            seen.add(ep.episode_id)
            episodes.append(ep)

    scenarios: list[str] = []
    if "scenarios" in m:
        sc = m["scenarios"]
        if isinstance(sc, (str, bytes)) or not isinstance(sc, Sequence):
            raise _fail(f"{name}.scenarios must be a sequence of scenario ids")
        seen_s: set[str] = set()
        for i, s in enumerate(sc):
            sid = _ident(s, f"{name}.scenarios[{i}]")
            if sid in seen_s:
                raise _fail(f"{name}.scenarios has duplicate scenario id {sid!r}")
            seen_s.add(sid)
            scenarios.append(sid)

    if "collision_rate" in m:
        collision_rate = _num(m["collision_rate"], f"{name}.collision_rate", minimum=0.0, maximum=1.0)
    elif episodes:
        collision_rate = sum(1 for e in episodes if e.collided) / len(episodes)
    else:
        raise _fail(f"{name} is missing required field 'collision_rate' (or non-empty 'episodes')")

    if "critical_mistakes" in m:
        crit = _taxonomy(m["critical_mistakes"], f"{name}.critical_mistakes")
    elif episodes:
        agg: dict[str, int] = {}
        for e in episodes:
            for k, c in e.critical_mistakes:
                agg[k] = agg.get(k, 0) + c
        crit = tuple(sorted(agg.items()))
    else:
        raise _fail(f"{name} is missing required field 'critical_mistakes' (or non-empty 'episodes')")

    def _agg(key: str, fn: Any) -> float:
        if key in m:
            return _num(m[key], f"{name}.{key}", minimum=0.0, maximum=None if key == "min_ttc_s" else 1.0)
        if episodes:
            return float(fn([getattr(e, key) for e in episodes]))
        raise _fail(f"{name} is missing required field {key!r} (or non-empty 'episodes')")

    min_ttc = _agg("min_ttc_s", min)
    lane = _agg("lane_keeping_score", lambda xs: sum(xs) / len(xs))
    comfort = _agg("comfort_score", lambda xs: sum(xs) / len(xs))
    hw = _hardware(_get(m, "hardware", name), f"{name}.hardware")
    return CheckpointMetrics(
        checkpoint_id=cid,
        collision_rate=collision_rate,
        critical_mistakes=crit,
        min_ttc_s=min_ttc,
        lane_keeping_score=lane,
        comfort_score=comfort,
        hardware=hw,
        scenarios=tuple(scenarios),
        episodes=tuple(episodes),
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectorConfig:
    max_vram_gb: float = 4.0
    max_supervisor_rss_gb: float = 12.0
    max_infer_latency_ms: float = 50.0
    required_scenarios: tuple[str, ...] = ()
    require_incumbent_scenario_superset: bool = True
    min_ttc_floor_s: float = 0.0
    max_ttc_regression_s: float = 0.0
    min_score_improvement: float = 0.0
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    ttc_reference_s: float = 2.0
    critical_scale: float = 1.0
    enable_bootstrap: bool = False
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 0
    confidence_level: float = 0.95
    min_confidence_margin: float = 0.0
    bootstrap_safety_non_regression: bool = False


def _validate_config(cfg: Any) -> tuple[SelectorConfig, dict[str, float]]:
    if cfg is None:
        cfg = SelectorConfig()
    if not isinstance(cfg, SelectorConfig):
        raise _fail(f"config must be a SelectorConfig, got {type(cfg).__name__}")
    _num(cfg.max_vram_gb, "config.max_vram_gb", positive=True)
    _num(cfg.max_supervisor_rss_gb, "config.max_supervisor_rss_gb", positive=True)
    _num(cfg.max_infer_latency_ms, "config.max_infer_latency_ms", positive=True)
    _num(cfg.min_ttc_floor_s, "config.min_ttc_floor_s", minimum=0.0)
    _num(cfg.max_ttc_regression_s, "config.max_ttc_regression_s", minimum=0.0)
    _num(cfg.min_score_improvement, "config.min_score_improvement")
    _num(cfg.ttc_reference_s, "config.ttc_reference_s", positive=True)
    _num(cfg.critical_scale, "config.critical_scale", positive=True)
    _flag(cfg.require_incumbent_scenario_superset, "config.require_incumbent_scenario_superset")
    _flag(cfg.enable_bootstrap, "config.enable_bootstrap")
    _flag(cfg.bootstrap_safety_non_regression, "config.bootstrap_safety_non_regression")
    if _count(cfg.bootstrap_samples, "config.bootstrap_samples") < 1:
        raise _fail("config.bootstrap_samples must be >= 1")
    _count(cfg.bootstrap_seed, "config.bootstrap_seed")
    cl = _num(cfg.confidence_level, "config.confidence_level")
    if not (0.0 < cl < 1.0):
        raise _fail(f"config.confidence_level must be in (0, 1), got {cl!r}")
    _num(cfg.min_confidence_margin, "config.min_confidence_margin")
    rs = cfg.required_scenarios
    if isinstance(rs, (str, bytes)) or not isinstance(rs, Sequence):
        raise _fail("config.required_scenarios must be a sequence of ids")
    seen: set[str] = set()
    for i, s in enumerate(rs):
        sid = _ident(s, f"config.required_scenarios[{i}]")
        if sid in seen:
            raise _fail(f"config.required_scenarios has duplicate id {sid!r}")
        seen.add(sid)
    w = cfg.weights
    if not isinstance(w, Mapping):
        raise _fail("config.weights must be a mapping")
    if set(w) != set(SCORE_COMPONENTS):
        raise _fail(f"config.weights must have exactly keys {list(SCORE_COMPONENTS)!r}, got {sorted(map(str, w))!r}")
    vals = {k: _num(w[k], f"config.weights[{k!r}]", minimum=0.0) for k in SCORE_COMPONENTS}
    total = math.fsum(vals[k] for k in SCORE_COMPONENTS)
    if not (total > 0.0) or not math.isfinite(total):
        raise _fail("config.weights must have a positive finite sum")
    norm = {k: vals[k] / total for k in SCORE_COMPONENTS}
    return cfg, norm


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _sat_float(v: int) -> float:
    """float(v) for an int, saturating to +/- 1e150 (finite, no overflow in sums) instead of raising OverflowError."""
    try:
        return float(v)
    except OverflowError:
        return 1e150 if v > 0 else -1e150


def _critical_component(critical_total: float, scale: float) -> float:
    """1 / (1 + total / scale); a count too large for float saturates to 0 (worst)."""
    try:
        return 1.0 / (1.0 + critical_total / scale)
    except OverflowError:
        return 0.0


def _components(collision_rate: float, critical_total: float, min_ttc_s: float, lane: float, comfort: float,
                cfg: SelectorConfig) -> dict[str, float]:
    return {
        "collision": 1.0 - collision_rate,
        "critical_mistakes": _critical_component(critical_total, float(cfg.critical_scale)),
        "min_ttc": min(min_ttc_s / float(cfg.ttc_reference_s), 1.0),
        "lane_keeping": lane,
        "comfort": comfort,
    }


def _weighted(comps: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return math.fsum(weights[k] * comps[k] for k in SCORE_COMPONENTS)


def composite_score(checkpoint: Any, config: SelectorConfig | None = None) -> float:
    """Deterministic weighted composite score in [0, 1] (higher is better)."""
    cfg, w = _validate_config(config)
    c = validate_checkpoint(checkpoint)
    return _weighted(_components(c.collision_rate, c.critical_total, c.min_ttc_s, c.lane_keeping_score,
                                 c.comfort_score, cfg), w)


# ---------------------------------------------------------------------------
# Reasons / decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reason:
    code: str
    metric: str
    candidate_value: Any
    incumbent_value: Any
    limit: Any
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "metric": self.metric,
            "candidate_value": self.candidate_value,
            "incumbent_value": self.incumbent_value,
            "limit": self.limit,
            "message": self.message,
        }


@dataclass(frozen=True)
class BootstrapResult:
    seed: int
    n_pairs: int
    n_samples: int
    confidence_level: float
    mean_delta: float
    lcb: float
    collision_lcb: float
    critical_lcb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "n_pairs": self.n_pairs,
            "n_samples": self.n_samples,
            "confidence_level": self.confidence_level,
            "mean_delta": self.mean_delta,
            "lcb": self.lcb,
            "collision_lcb": self.collision_lcb,
            "critical_lcb": self.critical_lcb,
        }


@dataclass(frozen=True)
class SelectionDecision:
    promote: bool
    candidate_id: str
    incumbent_id: str
    candidate_score: float
    incumbent_score: float
    score_delta: float
    vetoes: tuple[Reason, ...]
    reasons: tuple[Reason, ...]
    bootstrap: BootstrapResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "promote": self.promote,
            "candidate_id": self.candidate_id,
            "incumbent_id": self.incumbent_id,
            "candidate_score": self.candidate_score,
            "incumbent_score": self.incumbent_score,
            "score_delta": self.score_delta,
            "vetoes": [r.to_dict() for r in self.vetoes],
            "reasons": [r.to_dict() for r in self.reasons],
            "bootstrap": None if self.bootstrap is None else self.bootstrap.to_dict(),
        }


def _reason(code: str, metric: str, cand: Any, inc: Any, limit: Any, msg: str) -> Reason:
    return Reason(code=code, metric=metric, candidate_value=cand, incumbent_value=inc, limit=limit, message=msg)


def _hard_vetoes(cand: CheckpointMetrics, inc: CheckpointMetrics, cfg: SelectorConfig) -> list[Reason]:
    out: list[Reason] = []
    # Collisions.
    if cand.collision_rate > inc.collision_rate:
        out.append(_reason("COLLISION_RATE_INCREASE", "collision_rate", cand.collision_rate, inc.collision_rate,
                           inc.collision_rate,
                           f"collision_rate increased {inc.collision_rate!r} -> {cand.collision_rate!r}"))
    # Directional critical-mistake taxonomy (missing key == 0 on either side).
    cc, ic = cand.critical_dict(), inc.critical_dict()
    for key in sorted(set(cc) | set(ic)):
        c_v, i_v = cc.get(key, 0), ic.get(key, 0)
        if c_v > i_v:
            out.append(_reason("CRITICAL_MISTAKE_INCREASE", f"critical_mistakes.{key}", c_v, i_v, i_v,
                               f"critical mistakes {key!r} increased {i_v} -> {c_v}"))
    if cand.critical_total > inc.critical_total:
        out.append(_reason("CRITICAL_MISTAKES_TOTAL_INCREASE", "critical_mistakes_total", cand.critical_total,
                           inc.critical_total, inc.critical_total,
                           f"total critical mistakes increased {inc.critical_total} -> {cand.critical_total}"))
    # Min TTC.
    floor = float(cfg.min_ttc_floor_s)
    if cand.min_ttc_s < floor:
        out.append(_reason("MIN_TTC_BELOW_FLOOR", "min_ttc_s", cand.min_ttc_s, inc.min_ttc_s, floor,
                           f"min_ttc_s {cand.min_ttc_s!r} below floor {floor!r}"))
    allowed = inc.min_ttc_s - float(cfg.max_ttc_regression_s)
    if cand.min_ttc_s < allowed:
        out.append(_reason("MIN_TTC_REGRESSION", "min_ttc_s", cand.min_ttc_s, inc.min_ttc_s, allowed,
                           f"min_ttc_s {cand.min_ttc_s!r} below incumbent {inc.min_ttc_s!r} minus tolerance "
                           f"{float(cfg.max_ttc_regression_s)!r}"))
    # Scenario coverage.
    cov = cand.coverage()
    for sid in sorted(set(cfg.required_scenarios) - cov):
        out.append(_reason("MISSING_REQUIRED_SCENARIO", "scenarios", sid, None, sid,
                           f"candidate missing required scenario {sid!r}"))
    if cfg.require_incumbent_scenario_superset:
        for sid in sorted(inc.coverage() - cov):
            out.append(_reason("MISSING_INCUMBENT_SCENARIO", "scenarios", sid, sid, sid,
                               f"candidate missing scenario {sid!r} covered by incumbent"))
    # Hardware budgets (equal to the limit is allowed).
    hw = cand.hardware
    for value, limit, code, metric in (
        (hw.vram_gb, float(cfg.max_vram_gb), "VRAM_BUDGET_EXCEEDED", "vram_gb"),
        (hw.supervisor_rss_gb, float(cfg.max_supervisor_rss_gb), "SUPERVISOR_RSS_BUDGET_EXCEEDED",
         "supervisor_rss_gb"),
        (hw.infer_latency_ms, float(cfg.max_infer_latency_ms), "INFER_LATENCY_BUDGET_EXCEEDED", "infer_latency_ms"),
    ):
        if value > limit:
            out.append(_reason(code, metric, value, None, limit, f"{metric} {value!r} exceeds budget {limit!r}"))
    return out


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def _paired_bootstrap(cand: CheckpointMetrics, inc: CheckpointMetrics, cfg: SelectorConfig,
                      weights: Mapping[str, float]) -> BootstrapResult:
    if not cand.episodes or not inc.episodes:
        raise _fail("bootstrap enabled but candidate or incumbent has no per-episode samples")
    ce = {e.episode_id: e for e in cand.episodes}
    ie = {e.episode_id: e for e in inc.episodes}
    if set(ce) != set(ie):
        only_c = sorted(set(ce) - set(ie))
        only_i = sorted(set(ie) - set(ce))
        raise _fail(f"bootstrap requires paired episodes; candidate-only={only_c!r} incumbent-only={only_i!r}")
    ids = sorted(ce)  # canonical order: result independent of input ordering
    n = len(ids)

    def scores(e: EpisodeMetrics) -> float:
        crit = sum(c for _, c in e.critical_mistakes)
        return _weighted(_components(1.0 if e.collided else 0.0, crit, e.min_ttc_s, e.lane_keeping_score,
                                     e.comfort_score, cfg), weights)

    d_score = np.array([scores(ce[i]) - scores(ie[i]) for i in ids], dtype=np.float64)
    # Safety "improvement" per episode (positive = candidate safer).
    d_coll = np.array([(1.0 if ie[i].collided else 0.0) - (1.0 if ce[i].collided else 0.0) for i in ids])
    d_crit = np.array([_sat_float(sum(c for _, c in ie[i].critical_mistakes)
                                 - sum(c for _, c in ce[i].critical_mistakes)) for i in ids])
    b = int(cfg.bootstrap_samples)
    rng = np.random.default_rng(int(cfg.bootstrap_seed))
    idx = rng.integers(0, n, size=(b, n))
    alpha = 1.0 - float(cfg.confidence_level)

    def lcb(d: np.ndarray) -> float:
        means = d[idx].mean(axis=1)
        return float(np.quantile(means, alpha, method="linear"))

    return BootstrapResult(
        seed=int(cfg.bootstrap_seed),
        n_pairs=n,
        n_samples=b,
        confidence_level=float(cfg.confidence_level),
        mean_delta=float(d_score.mean()),
        lcb=lcb(d_score),
        collision_lcb=lcb(d_coll),
        critical_lcb=lcb(d_crit),
    )


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


def evaluate_promotion(candidate: Any, incumbent: Any, config: SelectorConfig | None = None) -> SelectionDecision:
    """Decide whether ``candidate`` may replace ``incumbent``."""
    cfg, weights = _validate_config(config)
    cand = validate_checkpoint(candidate, "candidate")
    inc = validate_checkpoint(incumbent, "incumbent")
    if cand.checkpoint_id == inc.checkpoint_id:
        raise _fail(f"candidate and incumbent share checkpoint_id {cand.checkpoint_id!r}")

    vetoes = _hard_vetoes(cand, inc, cfg)
    c_score = _weighted(_components(cand.collision_rate, cand.critical_total, cand.min_ttc_s,
                                    cand.lane_keeping_score, cand.comfort_score, cfg), weights)
    i_score = _weighted(_components(inc.collision_rate, inc.critical_total, inc.min_ttc_s,
                                    inc.lane_keeping_score, inc.comfort_score, cfg), weights)
    delta = c_score - i_score
    reasons: list[Reason] = list(vetoes)
    min_imp = float(cfg.min_score_improvement)
    if delta < min_imp:
        reasons.append(_reason("SCORE_IMPROVEMENT_INSUFFICIENT", "score_delta", delta, None, min_imp,
                               f"score delta {delta!r} below required improvement {min_imp!r}"))
    boot: BootstrapResult | None = None
    if cfg.enable_bootstrap:
        boot = _paired_bootstrap(cand, inc, cfg, weights)
        margin = float(cfg.min_confidence_margin)
        if boot.lcb < margin:
            reasons.append(_reason("BOOTSTRAP_LCB_BELOW_MARGIN", "bootstrap_lcb", boot.lcb, None, margin,
                                   f"bootstrap LCB {boot.lcb!r} below margin {margin!r}"))
        if cfg.bootstrap_safety_non_regression:
            if boot.collision_lcb < 0.0:
                reasons.append(_reason("BOOTSTRAP_COLLISION_REGRESSION", "bootstrap_collision_lcb",
                                       boot.collision_lcb, None, 0.0,
                                       f"bootstrap collision-improvement LCB {boot.collision_lcb!r} < 0"))
            if boot.critical_lcb < 0.0:
                reasons.append(_reason("BOOTSTRAP_CRITICAL_REGRESSION", "bootstrap_critical_lcb",
                                       boot.critical_lcb, None, 0.0,
                                       f"bootstrap critical-improvement LCB {boot.critical_lcb!r} < 0"))
    return SelectionDecision(
        promote=not reasons,
        candidate_id=cand.checkpoint_id,
        incumbent_id=inc.checkpoint_id,
        candidate_score=c_score,
        incumbent_score=i_score,
        score_delta=delta,
        vetoes=tuple(vetoes),
        reasons=tuple(reasons),
        bootstrap=boot,
    )


# ---------------------------------------------------------------------------
# Ledger model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerEntry:
    seq: int
    kind: str  # "baseline" | "promote" | "reject" | "rollback"
    checkpoint_id: str
    previous_id: str | None
    report: CheckpointMetrics | None = None
    reasons: tuple[Reason, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "checkpoint_id": self.checkpoint_id,
            "previous_id": self.previous_id,
            "report": None if self.report is None else self.report.to_dict(),
            "reasons": [r.to_dict() for r in self.reasons],
        }


@dataclass(frozen=True)
class PromotionLedger:
    active_checkpoint_id: str | None = None
    entries: tuple[LedgerEntry, ...] = ()
    schema_version: int = LEDGER_SCHEMA_VERSION

    def promoted_history(self) -> list[str]:
        """Checkpoint ids that became active, in order (baseline / promote / rollback)."""
        return [e.checkpoint_id for e in self.entries if e.kind in _ACTIVATIONS]


_ACTIVATIONS = ("baseline", "promote", "rollback")
_KINDS = ("baseline", "promote", "reject", "rollback")


def ledger_to_dict(ledger: PromotionLedger) -> dict[str, Any]:
    if not isinstance(ledger, PromotionLedger):
        raise _fail(f"ledger must be a PromotionLedger, got {type(ledger).__name__}")
    return {
        "schema_version": ledger.schema_version,
        "active_checkpoint_id": ledger.active_checkpoint_id,
        "entries": [e.to_dict() for e in ledger.entries],
    }


def _reason_from_dict(v: Any, name: str) -> Reason:
    if not isinstance(v, Mapping):
        raise _fail(f"{name} must be an object")
    keys = {"code", "metric", "candidate_value", "incumbent_value", "limit", "message"}
    if set(v) != keys:
        raise _fail(f"{name} must have exactly keys {sorted(keys)!r}")
    if not isinstance(v["message"], str):
        raise _fail(f"{name}.message must be a str")
    for fld in ("candidate_value", "incumbent_value", "limit"):
        _check_finite_json(v[fld], f"{name}.{fld}")
    return Reason(
        code=_ident(v["code"], f"{name}.code"),
        metric=_ident(v["metric"], f"{name}.metric"),
        candidate_value=v["candidate_value"],
        incumbent_value=v["incumbent_value"],
        limit=v["limit"],
        message=v["message"],
    )


def ledger_from_dict(d: Any) -> PromotionLedger:
    if not isinstance(d, Mapping):
        raise _fail("ledger root must be a JSON object")
    if set(d) != {"schema_version", "active_checkpoint_id", "entries"}:
        raise _fail("ledger keys must be exactly schema_version, active_checkpoint_id, entries; got "
                    f"{sorted(map(str, d))!r}")
    sv = d["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != LEDGER_SCHEMA_VERSION:
        raise _fail(f"unsupported ledger schema_version {sv!r}; expected {LEDGER_SCHEMA_VERSION}")
    active = d["active_checkpoint_id"]
    if active is not None:
        active = _ident(active, "ledger.active_checkpoint_id")
    raw = d["entries"]
    if not isinstance(raw, list):
        raise _fail("ledger.entries must be a list")
    entries: list[LedgerEntry] = []
    for i, e in enumerate(raw):
        name = f"ledger.entries[{i}]"
        if not isinstance(e, Mapping) or set(e) != {"seq", "kind", "checkpoint_id", "previous_id", "report",
                                                   "reasons"}:
            raise _fail(f"{name} has wrong fields")
        seq = _count(e["seq"], f"{name}.seq")
        if seq != i:
            raise _fail(f"{name}.seq must be {i}, got {seq}")
        kind = e["kind"]
        if not isinstance(kind, str) or kind not in _KINDS:
            raise _fail(f"{name}.kind must be one of {_KINDS!r}, got {kind!r}")
        prev = e["previous_id"]
        if prev is not None:
            prev = _ident(prev, f"{name}.previous_id")
        rep = None if e["report"] is None else validate_checkpoint(e["report"], f"{name}.report")
        if rep is not None and rep.checkpoint_id != e["checkpoint_id"]:
            raise _fail(f"{name}.report.checkpoint_id does not match entry checkpoint_id")
        if not isinstance(e["reasons"], list):
            raise _fail(f"{name}.reasons must be a list")
        reasons = tuple(_reason_from_dict(r, f"{name}.reasons[{j}]") for j, r in enumerate(e["reasons"]))
        entries.append(LedgerEntry(seq=seq, kind=kind,
                                   checkpoint_id=_ident(e["checkpoint_id"], f"{name}.checkpoint_id"),
                                   previous_id=prev, report=rep, reasons=reasons))
    ledger = PromotionLedger(active_checkpoint_id=active, entries=tuple(entries),
                             schema_version=LEDGER_SCHEMA_VERSION)
    hist = ledger.promoted_history()
    if (active is None) != (not hist):
        raise _fail("ledger.active_checkpoint_id inconsistent with promotion history")
    if hist and hist[-1] != active:
        raise _fail(f"ledger.active_checkpoint_id {active!r} does not match last activation {hist[-1]!r}")
    return ledger


def _append(ledger: PromotionLedger, kind: str, cid: str, prev: str | None, report: CheckpointMetrics | None,
            reasons: tuple[Reason, ...], active: str | None) -> PromotionLedger:
    entry = LedgerEntry(seq=len(ledger.entries), kind=kind, checkpoint_id=cid, previous_id=prev, report=report,
                        reasons=reasons)
    return replace(ledger, active_checkpoint_id=active, entries=ledger.entries + (entry,))


def record_baseline(ledger: PromotionLedger, checkpoint: Any) -> PromotionLedger:
    """Register the initial active checkpoint (only on an empty ledger)."""
    ledger = ledger_from_dict(ledger_to_dict(ledger))
    if ledger.entries or ledger.active_checkpoint_id is not None:
        raise _fail("baseline can only be recorded on an empty ledger")
    c = validate_checkpoint(checkpoint)
    return _append(ledger, "baseline", c.checkpoint_id, None, c, (), c.checkpoint_id)


def record_decision(ledger: PromotionLedger, decision: SelectionDecision, candidate: Any) -> PromotionLedger:
    """Append a promotion decision; the active checkpoint changes only on promotion."""
    ledger = ledger_from_dict(ledger_to_dict(ledger))
    if not isinstance(decision, SelectionDecision):
        raise _fail("decision must be a SelectionDecision")
    c = validate_checkpoint(candidate, "candidate")
    if c.checkpoint_id != decision.candidate_id:
        raise _fail("candidate report does not match decision.candidate_id")
    if ledger.active_checkpoint_id is None:
        raise _fail("record a baseline before recording decisions")
    if ledger.active_checkpoint_id != decision.incumbent_id:
        raise _fail(f"decision incumbent {decision.incumbent_id!r} is not the active checkpoint "
                    f"{ledger.active_checkpoint_id!r}")
    if decision.promote:
        return _append(ledger, "promote", c.checkpoint_id, decision.incumbent_id, c, decision.reasons,
                       c.checkpoint_id)
    return _append(ledger, "reject", c.checkpoint_id, decision.incumbent_id, c, decision.reasons,
                   ledger.active_checkpoint_id)


def record_rollback(ledger: PromotionLedger, target_checkpoint_id: str) -> PromotionLedger:
    """Append a rollback activation of a previously promoted checkpoint."""
    ledger = ledger_from_dict(ledger_to_dict(ledger))
    tid = _ident(target_checkpoint_id, "target_checkpoint_id")
    if tid == ledger.active_checkpoint_id:
        raise _fail("cannot roll back to the currently active checkpoint")
    prior = [e for e in ledger.entries if e.kind in _ACTIVATIONS and e.checkpoint_id == tid]
    if not prior:
        raise _fail(f"rollback target {tid!r} was never promoted")
    rep = next((e.report for e in reversed(prior) if e.report is not None), None)
    return _append(ledger, "rollback", tid, ledger.active_checkpoint_id, rep, (), tid)


# ---------------------------------------------------------------------------
# Rollback recommendation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollbackRecommendation:
    should_rollback: bool
    target_checkpoint_id: str | None
    active_checkpoint_id: str | None
    reasons: tuple[Reason, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_rollback": self.should_rollback,
            "target_checkpoint_id": self.target_checkpoint_id,
            "active_checkpoint_id": self.active_checkpoint_id,
            "reasons": [r.to_dict() for r in self.reasons],
        }


def _absolute_breaches(rep: CheckpointMetrics, cfg: SelectorConfig, prefix: str = "ACTIVE_") -> list[Reason]:
    out: list[Reason] = []
    floor = float(cfg.min_ttc_floor_s)
    if rep.min_ttc_s < floor:
        out.append(_reason(prefix + "MIN_TTC_BELOW_FLOOR", "min_ttc_s", rep.min_ttc_s, None, floor,
                           f"min_ttc_s {rep.min_ttc_s!r} below floor {floor!r}"))
    hw = rep.hardware
    for value, limit, code, metric in (
        (hw.vram_gb, float(cfg.max_vram_gb), "VRAM_BUDGET_EXCEEDED", "vram_gb"),
        (hw.supervisor_rss_gb, float(cfg.max_supervisor_rss_gb), "SUPERVISOR_RSS_BUDGET_EXCEEDED",
         "supervisor_rss_gb"),
        (hw.infer_latency_ms, float(cfg.max_infer_latency_ms), "INFER_LATENCY_BUDGET_EXCEEDED", "infer_latency_ms"),
    ):
        if value > limit:
            out.append(_reason(prefix + code, metric, value, None, limit,
                               f"{metric} {value!r} exceeds budget {limit!r}"))
    return out


def evaluate_rollback(active: Any, ledger: PromotionLedger,
                      config: SelectorConfig | None = None) -> RollbackRecommendation:
    """Recommend rolling back the active checkpoint to the last known-good promoted checkpoint.

    Triggers when the active checkpoint breaches the min-TTC floor or a hardware
    budget, or regresses in safety (collisions, critical mistakes by category or
    total, min TTC) versus the previously promoted checkpoint. The target is the
    most recent earlier activation (other than active) whose stored report has no
    absolute breach.
    """
    cfg, _ = _validate_config(config)
    ledger = ledger_from_dict(ledger_to_dict(ledger))
    act = validate_checkpoint(active, "active")
    if ledger.active_checkpoint_id is None:
        raise _fail("ledger has no active checkpoint")
    if ledger.active_checkpoint_id != act.checkpoint_id:
        raise _fail(f"active report {act.checkpoint_id!r} is not the ledger active checkpoint "
                    f"{ledger.active_checkpoint_id!r}")
    reasons = _absolute_breaches(act, cfg)

    activations = [e for e in ledger.entries if e.kind in _ACTIVATIONS]
    last_idx = max(i for i, e in enumerate(activations) if e.checkpoint_id == act.checkpoint_id)
    prev_entry = activations[last_idx - 1] if last_idx > 0 else None
    if prev_entry is not None and prev_entry.report is not None:
        p = prev_entry.report
        if act.collision_rate > p.collision_rate:
            reasons.append(_reason("ACTIVE_COLLISION_RATE_DEGRADED", "collision_rate", act.collision_rate,
                                   p.collision_rate, p.collision_rate, "active collision_rate worse than previous"))
        ac, pc = act.critical_dict(), p.critical_dict()
        for key in sorted(set(ac) | set(pc)):
            if ac.get(key, 0) > pc.get(key, 0):
                reasons.append(_reason("ACTIVE_CRITICAL_MISTAKE_DEGRADED", f"critical_mistakes.{key}",
                                       ac.get(key, 0), pc.get(key, 0), pc.get(key, 0),
                                       f"active critical mistakes {key!r} worse than previous"))
        if act.critical_total > p.critical_total:
            reasons.append(_reason("ACTIVE_CRITICAL_TOTAL_DEGRADED", "critical_mistakes_total", act.critical_total,
                                   p.critical_total, p.critical_total, "active total critical mistakes worse"))
        allowed = p.min_ttc_s - float(cfg.max_ttc_regression_s)
        if act.min_ttc_s < allowed:
            reasons.append(_reason("ACTIVE_MIN_TTC_DEGRADED", "min_ttc_s", act.min_ttc_s, p.min_ttc_s, allowed,
                                   "active min_ttc_s worse than previous"))

    if not reasons:
        return RollbackRecommendation(False, None, act.checkpoint_id, ())

    target: str | None = None
    for e in reversed(activations[:last_idx]):
        if e.checkpoint_id == act.checkpoint_id:
            continue
        if e.report is None or _absolute_breaches(e.report, cfg):
            continue
        target = e.checkpoint_id
        break
    if target is None:
        reasons.append(_reason("NO_KNOWN_GOOD_TARGET", "ledger", None, None, None,
                               "no earlier promoted checkpoint is known good"))
        return RollbackRecommendation(False, None, act.checkpoint_id, tuple(reasons))
    return RollbackRecommendation(True, target, act.checkpoint_id, tuple(reasons))


# ---------------------------------------------------------------------------
# Ledger IO (hardened)
# ---------------------------------------------------------------------------


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name!r} is not allowed")


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text!r} is not allowed")
    return value


def _check_finite_json(v: Any, name: str) -> None:
    """Reject NaN/Inf floats anywhere inside a JSON-like value (iterative: no depth limit).

    Cyclic containers are rejected with CheckpointValidationError. ``active`` holds
    the containers on the current path (enter/exit markers); ``verified`` caches
    containers already proven finite and acyclic, so shared references are checked
    once and a diamond DAG stays linear.
    """
    stack: list[tuple[Any, str, bool]] = [(v, name, False)]
    active: set[int] = set()
    verified: set[int] = set()
    while stack:
        cur, where, exiting = stack.pop()
        if exiting:
            active.remove(id(cur))
            verified.add(id(cur))
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise _fail(f"{where} must be finite, got {cur!r}")
        elif isinstance(cur, np.floating):
            if not math.isfinite(float(cur)):
                raise _fail(f"{where} must be finite, got {cur!r}")
        elif isinstance(cur, (Mapping, list, tuple)):
            cid = id(cur)
            if cid in active:
                raise _fail(f"{where} contains a circular reference")
            if cid in verified:
                continue
            active.add(cid)
            stack.append((cur, where, True))
            if isinstance(cur, Mapping):
                for k, x in cur.items():
                    stack.append((x, f"{where}[{k!r}]", False))
            else:
                for i, x in enumerate(cur):
                    stack.append((x, f"{where}[{i}]", False))


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _check_no_symlink_components(path: Path) -> None:
    """Reject ``path`` if it or any existing parent component is a symlink (dangling included)."""
    p = Path(os.path.abspath(os.fspath(path)))
    for comp in [p] + list(p.parents):
        if os.path.islink(comp):
            raise LedgerIntegrityError(f"symlink path component rejected: {comp}")


def _fsync_dir(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _missing_dirs(directory: Path) -> list[Path]:
    missing: list[Path] = []
    cur = directory
    while not os.path.lexists(cur):
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    return missing


def _remove_created_dirs(created: list[Path]) -> None:
    for d in created:  # deepest first
        try:
            os.rmdir(d)
        except OSError:
            pass


def _unlink_quiet(p: Path | None) -> None:
    if p is None:
        return
    try:
        os.unlink(p)
    except OSError:
        pass


def _write_temp(directory: Path, prefix: str, data: bytes) -> Path:
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(directory))
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        _unlink_quiet(tmp)
        raise
    return tmp


def save_ledger(ledger: PromotionLedger, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
    """Atomically write ``ledger`` as strict JSON to ``path``."""
    if not isinstance(overwrite, bool):
        raise _fail("overwrite must be a bool")
    data_dict = ledger_to_dict(ledger)
    try:
        ledger_from_dict(data_dict)  # reject invalid content (incl. non-finite reason values) before touching disk
    except RecursionError as exc:
        raise _fail(f"ledger Reason values are nested too deeply to validate: {exc}") from exc
    try:
        data = (json.dumps(data_dict, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise _fail(f"ledger is not strict-JSON serializable: {exc}") from exc
    except RecursionError as exc:
        raise _fail(f"ledger Reason values are nested too deeply to serialize: {exc}") from exc
    ledger_from_dict(json.loads(data.decode("utf-8")))  # validate content before touching disk

    dest = Path(os.path.abspath(os.fspath(path)))
    _check_no_symlink_components(dest)
    directory = dest.parent
    if os.path.lexists(dest):
        if not dest.is_file():
            raise LedgerIntegrityError(f"ledger path exists and is not a regular file: {dest}")
        if not overwrite:
            raise LedgerIntegrityError(f"ledger already exists (overwrite=False): {dest}")
    created = _missing_dirs(directory)
    tmp: Path | None = None
    backup: Path | None = None
    committed = False
    pending: BaseException | None = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = _write_temp(directory, f".{dest.name}.", data)
        if os.path.lexists(dest):
            _check_no_symlink_components(dest)
            bfd, bname = tempfile.mkstemp(prefix=f"{dest.name}.bak.", suffix=".tmp", dir=str(directory))
            os.close(bfd)
            backup = Path(bname)
            os.replace(dest, backup)
        os.replace(tmp, dest)
        tmp = None
        committed = True
    except BaseException as exc:
        pending = exc
    # Recovery is driven by on-disk state, not by flags set between statements, so an
    # interrupt landing between any two bytecodes cannot lose the old ledger.
    if not committed and backup is not None and os.path.lexists(backup) and not os.path.lexists(dest):
        # dest was moved to backup and the new ledger was never published: restore.
        try:
            os.replace(backup, dest)
        except BaseException as restore_exc:
            kept = backup
            backup = None  # never let cleanup delete the only old copy
            try:
                _unlink_quiet(tmp)
            except BaseException:
                pass  # never mask the restore error or lose the backup over temp cleanup
            if isinstance(restore_exc, OSError):
                raise LedgerIntegrityError(
                    f"ledger save failed ({pending!r}) and restoring the previous ledger failed "
                    f"({restore_exc!r}); previous ledger preserved at {kept}"
                ) from restore_exc
            raise
    if not committed:
        _unlink_quiet(tmp)
        if backup is not None and os.path.lexists(dest):
            _unlink_quiet(backup)  # dest still/again holds the old ledger: backup is a spare or placeholder
        _remove_created_dirs(created)
        assert pending is not None
        raise pending
    # Committed: the new ledger is published; the backup is now just a spare copy.
    _unlink_quiet(backup)
    _fsync_dir(directory)
    return dest


def load_ledger(path: str | os.PathLike[str]) -> PromotionLedger:
    """Read and strictly validate a ledger written by :func:`save_ledger`."""
    src = Path(os.path.abspath(os.fspath(path)))
    _check_no_symlink_components(src)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(src), flags)
    except OSError as exc:
        raise LedgerIntegrityError(f"cannot open ledger {src}: {exc}") from exc
    try:
        if not _stat.S_ISREG(os.fstat(fd).st_mode):
            raise LedgerIntegrityError(f"ledger is not a regular file: {src}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise LedgerIntegrityError(f"ledger is not valid UTF-8: {src}: {exc}") from exc
    try:
        obj = json.loads(text, parse_constant=_reject_constant, parse_float=_parse_finite_float,
                         object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:
        raise LedgerIntegrityError(f"ledger is not strict JSON: {src}: {exc}") from exc
    except RecursionError as exc:
        raise LedgerIntegrityError(f"ledger JSON is nested too deeply: {src}: {exc}") from exc
    try:
        return ledger_from_dict(obj)
    except CheckpointValidationError as exc:
        raise LedgerIntegrityError(f"ledger schema invalid: {src}: {exc}") from exc
    except RecursionError as exc:
        raise LedgerIntegrityError(f"ledger is nested too deeply to validate: {src}: {exc}") from exc
