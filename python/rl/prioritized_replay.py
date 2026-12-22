"""Prioritized hindsight and DPO preference replay buffer (stdlib + numpy only, 0 VRAM).

Mixes supervised seed episodes with closed-loop RL failure samples in one unified
buffer that holds both hindsight/supervised episodes and DPO preference pairs
(chosen / rejected + safety margin_gap).

Priority of an item i (combined in log space, so huge scores, exponents or
timestamp deltas never overflow or underflow into a degenerate distribution)::

    p_i = (|score_i| + eps) ** alpha
          * severity_weight(sev_i)
          * label_weight(label_i)
          * (count(label_i) / N) ** (-label_balance_alpha)
          * 0.5 ** (age_i / recency_half_life)

Sampling guarantee: when both pools are non-empty, n_seed = round(batch_size *
seed_ratio) (raised to min_seed_per_batch when seed_ratio > 0) items come
from the seed pool and the rest from the RL-failure pool, each drawn by priority
within its pool.  When one pool is empty the other pool fills the batch and
fallback_reason records why.

Eviction guarantee: an RL failure never pushes the seed count below
min_seed_capacity = floor(capacity * seed_ratio); seeds may occupy the whole buffer.

Determinism: sampling uses only np.random.Generator(np.random.PCG64(seed)).
"""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCHEMA = "gvd.prioritized_replay.v1"
SOURCES = ("seed", "rl_failure")
SEVERITIES = ("good", "non_ideal", "bad", "critical")
KINDS = ("hindsight", "dpo")
DEFAULT_SEVERITY_WEIGHTS: dict[str, float] = {
    "good": 0.25,
    "non_ideal": 0.5,
    "bad": 1.0,
    "critical": 2.0,
}
_LN2 = math.log(2.0)
_TINY = float(np.finfo(np.float64).tiny)
_LOG_TINY = math.log(_TINY)


def _is_real(v: Any) -> bool:
    return not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating))


def _finite(name: str, v: Any, *, min_value: float | None = None, positive: bool = False) -> float:
    if not _is_real(v):
        raise ValueError(f"{name} must be a real number (bool rejected), got {v!r}")
    try:
        out = float(v)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {v!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return 0.0 if out == 0.0 else out


def _int(name: str, v: Any, *, min_value: int) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{name} must be an int (bool rejected), got {v!r}")
    out = int(v)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _bool(name: str, v: Any) -> bool:
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {v!r}")
    return bool(v)


def _nonempty_str(name: str, v: Any) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{name} must be a non-empty string, got {v!r}")
    return v


def _json_safe(name: str, v: Any, depth: int = 0) -> Any:
    """Validate that v is JSON-serialisable without NaN/Inf; return a plain copy."""
    if depth > 64:
        raise ValueError(f"{name} is nested too deeply")
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{name} contains non-finite float {v!r}")
        return f
    if isinstance(v, np.ndarray):
        return _json_safe(name, v.tolist(), depth + 1)
    if isinstance(v, Mapping):
        out: dict[str, Any] = {}
        for k, x in v.items():
            if not isinstance(k, str):
                raise ValueError(f"{name} keys must be strings, got {k!r}")
            out[k] = _json_safe(f"{name}.{k}", x, depth + 1)
        return out
    if isinstance(v, (list, tuple)):
        return [_json_safe(f"{name}[{i}]", x, depth + 1) for i, x in enumerate(v)]
    raise ValueError(f"{name} is not JSON-serialisable: {type(v).__name__}")


@dataclass
class ReplayItem:
    """One hindsight/supervised episode or DPO preference pair."""

    item_id: str
    source: str
    label: str
    severity: str
    timestamp_s: float | None = None
    step_idx: int | None = None
    priority_score: float | None = None
    td_error: float | None = None
    margin_gap: float | None = None
    clip_id: str | None = None
    chosen: Any = None
    rejected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    kind: str | None = None

    def __post_init__(self) -> None:
        self.item_id = _nonempty_str("item_id", self.item_id)
        if self.source not in SOURCES or not isinstance(self.source, str):
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        self.label = _nonempty_str("label", self.label)
        if self.severity not in SEVERITIES or not isinstance(self.severity, str):
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.timestamp_s is not None:
            self.timestamp_s = _finite("timestamp_s", self.timestamp_s)
        if self.step_idx is not None:
            if isinstance(self.step_idx, (bool, np.bool_)) or not isinstance(self.step_idx, (int, np.integer)):
                raise ValueError(f"step_idx must be an int (bool rejected), got {self.step_idx!r}")
            self.step_idx = int(self.step_idx)
        for nm in ("priority_score", "td_error", "margin_gap"):
            v = getattr(self, nm)
            if v is not None:
                # signed scores are allowed: the base priority uses |score|
                setattr(self, nm, _finite(nm, v))
        if self.clip_id is not None and not isinstance(self.clip_id, str):
            raise ValueError(f"clip_id must be a string or None, got {self.clip_id!r}")
        self.chosen = _json_safe("chosen", self.chosen)
        self.rejected = _json_safe("rejected", self.rejected)
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a mapping, got {self.metadata!r}")
        self.metadata = _json_safe("metadata", dict(self.metadata))
        if self.kind is None:
            self.kind = "dpo" if (self.chosen is not None or self.rejected is not None) else "hindsight"
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.kind == "dpo" and (self.chosen is None or self.rejected is None):
            raise ValueError("DPO preference items need both 'chosen' and 'rejected'")
        if self.kind == "hindsight" and (self.chosen is not None or self.rejected is not None):
            raise ValueError("hindsight items must not carry 'chosen'/'rejected'")

    @property
    def base_score(self) -> float:
        for v in (self.priority_score, self.td_error, self.margin_gap):
            if v is not None:
                return float(v)
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "source": self.source,
            "label": self.label,
            "severity": self.severity,
            "timestamp_s": self.timestamp_s,
            "step_idx": self.step_idx,
            "priority_score": self.priority_score,
            "td_error": self.td_error,
            "margin_gap": self.margin_gap,
            "clip_id": self.clip_id,
            "chosen": copy.deepcopy(self.chosen),
            "rejected": copy.deepcopy(self.rejected),
            "metadata": copy.deepcopy(self.metadata),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayItem":
        if not isinstance(data, Mapping):
            raise ValueError(f"replay item must be an object, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown item fields: {sorted(map(repr, unknown))}")
        for req in ("item_id", "source", "label", "severity"):
            if req not in data:
                raise ValueError(f"item missing required field {req!r}")
        return cls(**dict(data))


def _coerce_item(item: Any) -> ReplayItem:
    if isinstance(item, ReplayItem):
        return ReplayItem.from_dict(item.to_dict())  # re-validate + detach from caller
    if isinstance(item, Mapping):
        return ReplayItem.from_dict(item)
    raise ValueError(f"item must be a ReplayItem or mapping, got {type(item).__name__}")


@dataclass
class ReplayConfig:
    """Configuration for PrioritizedReplayBuffer."""

    capacity: int = 10000
    seed_ratio: float = 0.30
    min_seed_per_batch: int = 1
    alpha: float = 0.6
    beta: float = 0.4
    eps: float = 1e-6
    recency_half_life: float | None = None
    severity_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SEVERITY_WEIGHTS))
    label_weights: dict[str, float] = field(default_factory=dict)
    label_balance_alpha: float = 0.5
    seed: int = 0
    replace: bool = False
    on_insufficient: str = "fallback"

    def __post_init__(self) -> None:
        self.capacity = _int("capacity", self.capacity, min_value=1)
        self.seed_ratio = _finite("seed_ratio", self.seed_ratio, min_value=0.0)
        if self.seed_ratio > 1.0:
            raise ValueError(f"seed_ratio must be within [0, 1], got {self.seed_ratio}")
        self.min_seed_per_batch = _int("min_seed_per_batch", self.min_seed_per_batch, min_value=0)
        self.alpha = _finite("alpha", self.alpha, min_value=0.0)
        self.beta = _finite("beta", self.beta, min_value=0.0)
        self.eps = _finite("eps", self.eps, positive=True)
        if self.recency_half_life is not None:
            self.recency_half_life = _finite("recency_half_life", self.recency_half_life, positive=True)
        self.label_balance_alpha = _finite("label_balance_alpha", self.label_balance_alpha, min_value=0.0)
        if not isinstance(self.severity_weights, Mapping):
            raise ValueError("severity_weights must be a mapping")
        sw = dict(DEFAULT_SEVERITY_WEIGHTS)
        for k, v in self.severity_weights.items():
            if k not in SEVERITIES:
                raise ValueError(f"unknown severity in severity_weights: {k!r}")
            sw[k] = _finite(f"severity_weights[{k}]", v, positive=True)
        self.severity_weights = sw
        if not isinstance(self.label_weights, Mapping):
            raise ValueError("label_weights must be a mapping")
        lw: dict[str, float] = {}
        for k, v in self.label_weights.items():
            lw[_nonempty_str("label_weights key", k)] = _finite(f"label_weights[{k}]", v, positive=True)
        self.label_weights = lw
        self.seed = _int("seed", self.seed, min_value=0)
        self.replace = _bool("replace", self.replace)
        if self.on_insufficient not in ("fallback", "error"):
            raise ValueError(f"on_insufficient must be 'fallback' or 'error', got {self.on_insufficient!r}")

    @property
    def min_seed_capacity(self) -> int:
        return int(math.floor(self.capacity * self.seed_ratio + 1e-9))

    def to_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "seed_ratio": self.seed_ratio,
            "min_seed_per_batch": self.min_seed_per_batch,
            "alpha": self.alpha,
            "beta": self.beta,
            "eps": self.eps,
            "recency_half_life": self.recency_half_life,
            "severity_weights": dict(self.severity_weights),
            "label_weights": dict(self.label_weights),
            "label_balance_alpha": self.label_balance_alpha,
            "seed": self.seed,
            "replace": self.replace,
            "on_insufficient": self.on_insufficient,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayConfig":
        if not isinstance(data, Mapping):
            raise ValueError("config must be an object")
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(map(repr, unknown))}")
        return cls(**dict(data))


@dataclass
class SampleBatch:
    """Result of PrioritizedReplayBuffer.sample."""

    items: list[ReplayItem]
    indices: np.ndarray
    item_ids: list[str]
    is_weights: np.ndarray
    probabilities: np.ndarray
    priorities: np.ndarray
    requested_seed: int
    n_seed: int
    n_rl_failure: int
    effective_seed_ratio: float
    fallback_reason: str | None
    replaced: bool

    def __len__(self) -> int:
        return len(self.items)

    @property
    def sources(self) -> list[str]:
        return [it.source for it in self.items]


def _recency_key(item: ReplayItem, seq: int) -> float:
    if item.timestamp_s is not None:
        return float(item.timestamp_s)
    if item.step_idx is not None:
        return float(item.step_idx)
    return float(seq)


def _age(newest: float, t: float) -> float:
    a = newest - t
    if not a > 0.0:  # negative, zero or NaN
        return 0.0
    return a  # may be +inf for extreme deltas; handled in log space


def _weighted_sample_without_replacement(rng: np.random.Generator, p: np.ndarray, k: int) -> list[int]:
    """Efraimidis-Spirakis weighted sampling without replacement (deterministic)."""
    n = len(p)
    if k >= n:
        return list(range(n))
    u = rng.random(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        keys = np.log(u) / p
    keys = np.where(np.isnan(keys), -np.inf, keys)
    order = np.argsort(-keys, kind="stable")
    return [int(i) for i in order[:k]]


def _normalize_is(log_pw: np.ndarray, beta: float) -> np.ndarray:
    """IS weights (N*P)^-beta normalized by their max into (0, 1] (log space)."""
    if log_pw.size == 0:
        return np.zeros(0, dtype=np.float64)
    log_w = -beta * log_pw
    log_w = log_w - np.max(log_w)
    w = np.exp(np.maximum(log_w, _LOG_TINY))
    return np.clip(w, _TINY, 1.0).astype(np.float64)


class PrioritizedReplayBuffer:
    """Unified prioritized replay buffer for seed episodes and RL failures."""

    def __init__(self, config: ReplayConfig | Mapping[str, Any] | None = None, **overrides: Any) -> None:
        if config is None:
            cfg = ReplayConfig(**overrides)
        elif isinstance(config, ReplayConfig):
            cfg = ReplayConfig.from_dict({**config.to_dict(), **overrides})
        elif isinstance(config, Mapping):
            cfg = ReplayConfig.from_dict({**dict(config), **overrides})
        else:
            raise ValueError("config must be ReplayConfig, mapping or None")
        self.config = cfg
        self._items: dict[str, ReplayItem] = {}
        self._seq: dict[str, int] = {}
        self._next_seq = 0
        self._rng = np.random.Generator(np.random.PCG64(cfg.seed))
        self._evicted: Counter = Counter()
        self._rejected_inserts = 0
        self._samples = 0
        self._pcache: tuple[list[str], dict[str, int], np.ndarray] | None = None
        self._f_dirty = True
        self._src_count = {s_: 0 for s_ in SOURCES}
        self._label_count: Counter = Counter()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, item_id: object) -> bool:
        return isinstance(item_id, str) and item_id in self._items

    @property
    def min_seed_capacity(self) -> int:
        return self.config.min_seed_capacity

    def get(self, item_id: str) -> ReplayItem:
        if not isinstance(item_id, str) or item_id not in self._items:
            raise KeyError(item_id)
        return copy.deepcopy(self._items[item_id])

    def _ordered_ids(self) -> list[str]:
        return list(self._items)  # dict preserves insertion order; upsert keeps position

    def items(self) -> list[ReplayItem]:
        return [copy.deepcopy(self._items[k]) for k in self._ordered_ids()]

    def _pool_ids(self, source: str) -> list[str]:
        return [k for k in self._ordered_ids() if self._items[k].source == source]

    def counts_by_source(self) -> dict[str, int]:
        return dict(self._src_count)

    def priorities(self) -> dict[str, float]:
        ids = self._ordered_ids()
        vals = self._priority_array(ids)
        return {k: float(v) for k, v in zip(ids, vals)}

    def _rebuild_features(self) -> None:
        ids = list(self._items)
        self._f_ids = ids
        self._f_pos = {k: j for j, k in enumerate(ids)}
        self._f_score = list([abs(self._items[k].base_score) for k in ids])
        self._f_sev = list([self.config.severity_weights[self._items[k].severity] for k in ids])
        self._f_label = [self._items[k].label for k in ids]
        self._f_key = list([_recency_key(self._items[k], self._seq[k]) for k in ids])
        self._f_src = [self._items[k].source == "seed" for k in ids]
        self._f_dead = [False] * len(ids)
        self._f_ndead = 0
        self._f_dirty = False

    def _compact_features(self) -> None:
        self._f_ids = [k for k, d in zip(self._f_ids, self._f_dead) if not d]
        self._f_label = [k for k, d in zip(self._f_label, self._f_dead) if not d]
        for nm in ("_f_score", "_f_sev", "_f_key", "_f_src"):
            setattr(self, nm, [v for v, d in zip(getattr(self, nm), self._f_dead) if not d])
        self._f_dead = [False] * len(self._f_ids)
        self._f_ndead = 0
        self._f_pos = {k: j for j, k in enumerate(self._f_ids)}

    def _feat_append(self, iid: str) -> None:
        if self._f_dirty:
            return
        it = self._items[iid]
        self._f_pos[iid] = len(self._f_ids)
        self._f_ids.append(iid)
        self._f_score.append(abs(it.base_score))
        self._f_sev.append(self.config.severity_weights[it.severity])
        self._f_label.append(it.label)
        self._f_key.append(_recency_key(it, self._seq[iid]))
        self._f_src.append(it.source == "seed")
        self._f_dead.append(False)

    def _feat_delete(self, iid: str) -> None:
        if self._f_dirty:
            return
        j = self._f_pos.pop(iid)
        self._f_dead[j] = True
        self._f_ndead += 1
        if self._f_ndead > 64 and self._f_ndead * 4 > len(self._f_ids):
            self._compact_features()

    def _feat_replace(self, iid: str) -> None:
        if self._f_dirty:
            return
        j = self._f_pos[iid]
        it = self._items[iid]
        self._f_score[j] = abs(it.base_score)
        self._f_sev[j] = self.config.severity_weights[it.severity]
        self._f_label[j] = it.label
        self._f_key[j] = _recency_key(it, self._seq[iid])
        self._f_src[j] = it.source == "seed"

    def _all_priorities(self) -> tuple[list[str], dict[str, int], np.ndarray]:
        """Priorities of every stored item in insertion order (cached until the buffer mutates)."""
        if self._pcache is not None:
            return self._pcache
        if self._f_dirty:
            self._rebuild_features()
        # slot-aligned arrays; deleted slots are tombstones (priority 0, never selected)
        dead = np.array(self._f_dead, dtype=bool) if self._f_ndead else None
        ids = self._f_ids
        n_all = len(self._items)
        if not ids:
            self._pcache = (ids, {}, np.zeros(0, dtype=np.float64))
            return self._pcache
        cfg = self.config
        label_counts = self._label_count
        newest = float(np.max(np.where(dead, -np.inf, self._f_key))) if self._f_ndead else max(self._f_key)
        base = np.array(self._f_score, dtype=np.float64) + cfg.eps
        with np.errstate(divide="ignore"):
            logs = cfg.alpha * np.log(base)
        logs += np.log(np.array(self._f_sev, dtype=np.float64))
        if cfg.label_weights:
            lw = cfg.label_weights
            logs += np.log(np.array([lw.get(lb, 1.0) for lb in self._f_label], dtype=np.float64))
        if cfg.label_balance_alpha > 0.0:
            labs = self._f_label
            frac = np.array([label_counts[lb] for lb in labs], dtype=np.float64) / n_all
            logs -= cfg.label_balance_alpha * np.log(frac)
        if cfg.recency_half_life is not None:
            keys = np.array(self._f_key, dtype=np.float64)
            with np.errstate(invalid="ignore", over="ignore"):
                age = newest - keys
            age = np.where(age > 0.0, age, 0.0)  # negative, zero or NaN -> 0; +inf stays +inf
            logs -= _LN2 * (age / cfg.recency_half_life)
        logs = logs - np.max(logs)
        logs = np.where(np.isnan(logs), -np.inf, logs)
        pr = np.maximum(np.exp(np.maximum(logs, _LOG_TINY)), _TINY)
        if self._f_ndead:
            pr = np.where(dead, 0.0, pr)
        self._pcache = (ids, self._f_pos, pr)
        return self._pcache

    def _priority_array(self, ids: Sequence[str]) -> np.ndarray:
        """Relative priorities of ids (label frequencies over the whole buffer)."""
        if not ids:
            return np.zeros(0, dtype=np.float64)
        all_ids, pos, pr = self._all_priorities()
        ids = list(ids)
        if len(ids) == len(all_ids) and ids == all_ids:
            return pr.copy()
        return pr[[pos[k] for k in ids]]

    def add(self, item: ReplayItem | Mapping[str, Any]) -> bool:
        """Insert or upsert item.

        Returns True if stored.  Returns False only when the buffer is full, the item is
        an RL failure and storing it would push the seed count below the retention budget.
        An upsert that turns a retained seed into an RL failure under the same condition
        raises ValueError (the buffer is left unchanged).
        """
        it = _coerce_item(item)
        iid = it.item_id
        cap = self.config.capacity
        if iid in self._items:
            old_source = self._items[iid].source
            if old_source == "seed" and it.source == "rl_failure" and len(self._items) >= cap:
                if self.counts_by_source()["seed"] - 1 < self.min_seed_capacity:
                    raise ValueError(
                        f"upsert of {iid!r} seed->rl_failure would break the seed retention budget"
                    )
            self._pcache = None
            old_it = self._items[iid]
            self._drop_counts(old_it)
            self._src_count[it.source] += 1
            self._label_count[it.label] += 1
            self._items[iid] = it  # upsert keeps insertion order
            self._feat_replace(iid)
            return True
        if len(self._items) < cap:
            self._store(it)
            return True
        victim = self._choose_victim(it)
        if victim is None:
            self._rejected_inserts += 1
            return False
        self._evict(victim)
        self._store(it)
        return True

    def extend(self, items: Iterable[ReplayItem | Mapping[str, Any]]) -> int:
        return sum(1 for it in items if self.add(it))

    def _store(self, it: ReplayItem) -> None:
        self._pcache = None
        self._items[it.item_id] = it
        self._seq[it.item_id] = self._next_seq
        self._next_seq += 1
        self._src_count[it.source] += 1
        self._label_count[it.label] += 1
        self._feat_append(it.item_id)

    def _drop_counts(self, it: ReplayItem) -> None:
        self._src_count[it.source] -= 1
        self._label_count[it.label] -= 1
        if self._label_count[it.label] <= 0:
            del self._label_count[it.label]

    def _evict(self, iid: str) -> None:
        self._pcache = None
        self._evicted[self._items[iid].source] += 1
        self._drop_counts(self._items[iid])
        del self._items[iid]
        del self._seq[iid]
        self._feat_delete(iid)

    def _lowest_priority_masked(self, sources: tuple[str, ...]) -> str:
        """Lowest-priority item among the given sources; ties -> oldest insertion."""
        ids, _pos, pr = self._all_priorities()
        items = self._items
        if len(sources) == 2:
            if self._f_ndead:
                return self._f_ids[int(np.argmin(np.where(np.array(self._f_dead, dtype=bool), np.inf, pr)))]
            return self._f_ids[int(np.argmin(pr))]  # insertion order breaks ties toward the oldest
        src = np.array(self._f_src, dtype=bool)
        mask = src if sources[0] == "seed" else ~src
        if self._f_ndead:
            mask = mask & ~np.array(self._f_dead, dtype=bool)
        masked = np.where(mask, pr, np.inf)
        j = int(np.argmin(masked))
        return self._f_ids[j]

    def _choose_victim(self, incoming: ReplayItem) -> str | None:
        counts = self.counts_by_source()
        if incoming.source == "rl_failure":
            if counts["seed"] > self.min_seed_capacity:
                # seeds above the retention budget may be displaced (lowest priority overall)
                return self._lowest_priority_masked(SOURCES)
            if counts["rl_failure"]:
                return self._lowest_priority_masked(("rl_failure",))
            return None  # evicting a seed would break the retention budget
        # incoming seed: prefer evicting an RL failure so seeds are retained
        if counts["rl_failure"]:
            return self._lowest_priority_masked(("rl_failure",))
        return self._lowest_priority_masked(("seed",))

    def remove(self, item_id: str) -> ReplayItem:
        if not isinstance(item_id, str) or item_id not in self._items:
            raise KeyError(item_id)
        self._drop_counts(self._items[item_id])
        it = self._items.pop(item_id)
        del self._seq[item_id]
        self._pcache = None
        self._feat_delete(item_id)
        return it

    def update_priorities(
        self,
        item_ids: Sequence[str],
        new_scores: Sequence[float],
        *,
        unknown: str = "error",
    ) -> int:
        """Update base priority_score values; validates everything before mutating."""
        if unknown not in ("error", "ignore"):
            raise ValueError("unknown must be 'error' or 'ignore'")
        if isinstance(item_ids, (str, bytes)) or not isinstance(item_ids, Sequence):
            raise ValueError("item_ids must be a sequence of ids")
        if isinstance(new_scores, (str, bytes)):
            raise ValueError("new_scores must be a sequence of numbers")
        try:
            scores = list(new_scores)
        except TypeError:
            raise ValueError("new_scores must be a sequence of numbers") from None
        ids = list(item_ids)
        if len(ids) != len(scores):
            raise ValueError(f"item_ids ({len(ids)}) and new_scores ({len(scores)}) length mismatch")
        checked: list[tuple[str, float]] = []
        for iid, s in zip(ids, scores):
            val = _finite("priority score", s)
            if not isinstance(iid, str) or iid not in self._items:
                if unknown == "error":
                    raise KeyError(iid)
                continue
            checked.append((iid, val))
        if checked:
            self._pcache = None
        for iid, val in checked:
            self._items[iid].priority_score = val
        if not self._f_dirty:
            for iid, _val in checked:
                self._feat_replace(iid)
        return len(checked)

    def _allocate(self, batch_size: int, n_seed_pool: int, n_rl_pool: int) -> tuple[int, int, str | None]:
        cfg = self.config
        if batch_size == 0:
            return 0, 0, None
        if n_seed_pool == 0 and n_rl_pool == 0:
            raise ValueError("cannot sample from an empty buffer")
        if n_seed_pool == 0:
            return 0, batch_size, "seed_pool_empty"
        if n_rl_pool == 0:
            return batch_size, 0, "rl_failure_pool_empty"
        n_seed = int(round(batch_size * cfg.seed_ratio))
        if cfg.seed_ratio > 0.0:
            n_seed = max(n_seed, cfg.min_seed_per_batch)
        n_seed = min(n_seed, batch_size)
        return n_seed, batch_size - n_seed, None

    def _draw(self, ids: list[str], k: int, replace: bool) -> tuple[list[int], bool]:
        if k == 0:
            return [], False
        pr = self._priority_array(ids)
        p = pr / pr.sum()
        if replace:
            return [int(i) for i in self._rng.choice(len(ids), size=k, replace=True, p=p)], k > len(ids)
        if k <= len(ids):
            return _weighted_sample_without_replacement(self._rng, p, k), False
        if self.config.on_insufficient == "error":
            raise ValueError(f"pool has {len(ids)} items but {k} requested without replacement")
        extra = [int(i) for i in self._rng.choice(len(ids), size=k - len(ids), replace=True, p=p)]
        return list(range(len(ids))) + extra, True

    def sample(self, batch_size: int, *, beta: float | None = None, replace: bool | None = None) -> SampleBatch:
        batch_size = _int("batch_size", batch_size, min_value=0)
        b = self.config.beta if beta is None else _finite("beta", beta, min_value=0.0)
        rep = self.config.replace if replace is None else _bool("replace", replace)
        seed_ids = self._pool_ids("seed")
        rl_ids = self._pool_ids("rl_failure")
        n_seed_req, n_rl_req, reason = self._allocate(batch_size, len(seed_ids), len(rl_ids))
        n_seed, n_rl = n_seed_req, n_rl_req
        if not rep and reason is None and self.config.on_insufficient == "fallback":
            if n_seed > len(seed_ids) and len(rl_ids) >= n_rl + (n_seed - len(seed_ids)):
                n_rl += n_seed - len(seed_ids)
                n_seed = len(seed_ids)
                reason = "seed_pool_short"
            elif n_rl > len(rl_ids) and len(seed_ids) >= n_seed + (n_rl - len(rl_ids)):
                n_seed += n_rl - len(rl_ids)
                n_rl = len(rl_ids)
                reason = "rl_failure_pool_short"
        s_idx, s_rep = self._draw(seed_ids, n_seed, rep)
        r_idx, r_rep = self._draw(rl_ids, n_rl, rep)
        picked = [seed_ids[i] for i in s_idx] + [rl_ids[i] for i in r_idx]
        total = len(picked)
        probs = np.zeros(total, dtype=np.float64)
        pris = np.zeros(total, dtype=np.float64)
        n_buf = len(self._items)
        for pool_ids, local, offset, quota in (
            (seed_ids, s_idx, 0, n_seed),
            (rl_ids, r_idx, len(s_idx), n_rl),
        ):
            if not local:
                continue
            pr = self._priority_array(pool_ids)
            p = pr / pr.sum()
            share = quota / total
            for j, li in enumerate(local):
                probs[offset + j] = share * p[li]
                pris[offset + j] = pr[li]
        if total:
            with np.errstate(divide="ignore"):
                log_pw = math.log(n_buf) + np.log(probs)
        else:
            log_pw = np.zeros(0)
        is_w = _normalize_is(np.asarray(log_pw, dtype=np.float64), b)
        n_seed_drawn = len(s_idx)
        self._samples += 1
        return SampleBatch(
            items=[copy.deepcopy(self._items[k]) for k in picked],
            indices=np.array([self._seq[k] for k in picked], dtype=np.int64),
            item_ids=list(picked),
            is_weights=is_w,
            probabilities=probs,
            priorities=pris,
            requested_seed=n_seed_req,
            n_seed=n_seed_drawn,
            n_rl_failure=total - n_seed_drawn,
            effective_seed_ratio=(n_seed_drawn / total) if total else 0.0,
            fallback_reason=reason,
            replaced=bool(s_rep or r_rep),
        )

    def stats(self) -> dict[str, Any]:
        counts = self.counts_by_source()
        by_sev = Counter(it.severity for it in self._items.values())
        by_label = Counter(it.label for it in self._items.values())
        by_kind = Counter(it.kind for it in self._items.values())
        ids = self._ordered_ids()
        pr = self._priority_array(ids)
        qs = (0, 25, 50, 75, 100)
        if ids:
            keys = [_recency_key(self._items[k], self._seq[k]) for k in ids]
            age_span = float(max(keys) - min(keys))
            pct = {f"p{q}": float(np.percentile(pr, q)) for q in qs}
        else:
            age_span = 0.0
            pct = {f"p{q}": 0.0 for q in qs}
        n = len(self._items)
        return {
            "size": n,
            "capacity": self.config.capacity,
            "by_source": counts,
            "by_severity": {s: int(by_sev.get(s, 0)) for s in SEVERITIES},
            "by_label": dict(sorted(by_label.items())),
            "by_kind": {k: int(by_kind.get(k, 0)) for k in KINDS},
            "seed_fraction": (counts["seed"] / n) if n else 0.0,
            "seed_ratio": self.config.seed_ratio,
            "min_seed_capacity": self.min_seed_capacity,
            "seed_budget_met": counts["seed"] >= self.min_seed_capacity or n < self.config.capacity,
            "age_span": age_span,
            "priority_percentiles": pct,
            "evicted": {s: int(self._evicted.get(s, 0)) for s in SOURCES},
            "rejected_inserts": int(self._rejected_inserts),
            "samples": int(self._samples),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "config": self.config.to_dict(),
            "next_seq": self._next_seq,
            "rng_state": _json_safe("rng_state", self._rng.bit_generator.state),
            "counters": {
                "evicted": {s: int(self._evicted.get(s, 0)) for s in SOURCES},
                "rejected_inserts": int(self._rejected_inserts),
                "samples": int(self._samples),
            },
            "items": [{**self._items[k].to_dict(), "_seq": self._seq[k]} for k in self._ordered_ids()],
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically write JSONL (header line + one line per item)."""
        path = Path(path)
        state = self.state_dict()
        items = state.pop("items")
        lines = [json.dumps(state, sort_keys=True, allow_nan=False)]
        lines += [json.dumps(it, sort_keys=True, allow_nan=False) for it in items]
        data = ("\n".join(lines) + "\n").encode("utf-8")
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "PrioritizedReplayBuffer":
        raw = Path(path).read_bytes().decode("utf-8-sig")

        def _no_const(tok: str) -> Any:
            raise ValueError(f"non-finite JSON constant {tok}")

        def _parse(line: str) -> Any:
            try:
                return json.loads(line, parse_constant=_no_const)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in replay file: {exc}") from None

        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("empty replay file")
        first = _parse(lines[0])
        if len(lines) == 1 and isinstance(first, dict) and "items" in first:
            header = {k: v for k, v in first.items() if k != "items"}
            items = first["items"]
        else:
            header = first
            items = [_parse(ln) for ln in lines[1:]]
        return cls._from_state(header, items)

    @classmethod
    def _from_state(cls, header: Any, items: Any) -> "PrioritizedReplayBuffer":
        if not isinstance(header, Mapping):
            raise ValueError("replay header must be an object")
        if header.get("schema") != SCHEMA:
            raise ValueError(f"unsupported schema {header.get('schema')!r}")
        unknown = set(header) - {"schema", "config", "next_seq", "rng_state", "counters"}
        if unknown:
            raise ValueError(f"unknown header fields: {sorted(map(repr, unknown))}")
        if not isinstance(items, list):
            raise ValueError("items must be a list")
        buf = cls(ReplayConfig.from_dict(header.get("config", {})))
        if len(items) > buf.config.capacity:
            raise ValueError("file holds more items than capacity")
        next_seq = _int("next_seq", header.get("next_seq", 0), min_value=0)
        seen_seq: set[int] = set()
        for rec in items:
            if not isinstance(rec, Mapping):
                raise ValueError("item record must be an object")
            rec = dict(rec)
            if "_seq" not in rec:
                raise ValueError("item record missing _seq")
            seq = _int("_seq", rec.pop("_seq"), min_value=0)
            it = ReplayItem.from_dict(rec)
            if it.item_id in buf._items:
                raise ValueError(f"duplicate item_id {it.item_id!r} in file")
            if seq in seen_seq:
                raise ValueError(f"duplicate _seq {seq} in file")
            seen_seq.add(seq)
            buf._items[it.item_id] = it
            buf._seq[it.item_id] = seq
        if seen_seq and max(seen_seq) >= next_seq:
            raise ValueError("next_seq must exceed all stored _seq values")
        buf._next_seq = next_seq
        buf._f_dirty = True
        buf._src_count = buf.counts_by_source() if False else {s_: sum(1 for x in buf._items.values() if x.source == s_) for s_ in SOURCES}
        buf._label_count = Counter(x.label for x in buf._items.values())
        if len(buf) >= buf.config.capacity and buf.counts_by_source()["seed"] < buf.min_seed_capacity:
            raise ValueError("file violates seed retention budget")
        rng_state = header.get("rng_state")
        if rng_state is not None:
            try:
                buf._rng.bit_generator.state = rng_state
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"invalid rng_state: {exc}") from None
        counters = header.get("counters", {})
        if not isinstance(counters, Mapping):
            raise ValueError("counters must be an object")
        ev = counters.get("evicted", {})
        if not isinstance(ev, Mapping):
            raise ValueError("counters.evicted must be an object")
        buf._evicted = Counter({s: _int(f"evicted[{s}]", ev.get(s, 0), min_value=0) for s in SOURCES})
        buf._rejected_inserts = _int("rejected_inserts", counters.get("rejected_inserts", 0), min_value=0)
        buf._samples = _int("samples", counters.get("samples", 0), min_value=0)
        return buf
