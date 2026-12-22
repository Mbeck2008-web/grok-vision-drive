"""Deterministic mixed replay buffer + retrain trigger logic for Closed-loop RL Phase 2.

Manages two bounded pools:
  1. clean   — baseline clean driving segments
  2. mistake — newly relabeled bad/non_ideal counterfactual preference segments

Provides seeded bit-exact batch mixing, optional filtering of unresolved hard-failure
(needs_sim_rewind=True) segments, atomic JSON persistence (including RNG state), and
time-window (30-60 min / 1-2 h) + mistake-count (200-500) retrain triggers.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def _encode_rng_state(state: tuple[Any, ...]) -> dict[str, Any]:
    version, internal, gauss_next = state
    return {"version": int(version), "internal": list(internal), "gauss_next": gauss_next}


def _decode_rng_state(data: Mapping[str, Any]) -> tuple[Any, ...]:
    return (int(data["version"]), tuple(int(x) for x in data["internal"]), data.get("gauss_next"))


@dataclass
class ReplayEntry:
    """One segment stored in either the clean or mistake replay pool."""

    segment_id: str
    pool: str  # "clean" or "mistake"
    clip_id: str
    added_at_s: float
    severity: str  # "clean", "non_ideal", "bad"
    payload: dict[str, Any] = field(default_factory=dict)
    needs_sim_rewind: bool = False
    priority: float = 1.0  # reserved for future prioritized sampling; sample_batch() is uniform

    def __post_init__(self) -> None:
        if not self.segment_id:
            raise ValueError("segment_id must be non-empty")
        if self.pool not in ("clean", "mistake"):
            raise ValueError(f"pool must be 'clean' or 'mistake', got {self.pool!r}")
        if not math.isfinite(float(self.added_at_s)):
            raise ValueError(f"added_at_s must be finite, got {self.added_at_s!r}")
        if not math.isfinite(float(self.priority)) or float(self.priority) <= 0.0:
            raise ValueError(f"priority must be finite > 0, got {self.priority!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "pool": self.pool,
            "clip_id": self.clip_id,
            "added_at_s": float(self.added_at_s),
            "severity": self.severity,
            "payload": self.payload,
            "needs_sim_rewind": bool(self.needs_sim_rewind),
            "priority": float(self.priority),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayEntry":
        return cls(
            segment_id=str(data["segment_id"]),
            pool=str(data["pool"]),
            clip_id=str(data.get("clip_id", "")),
            added_at_s=float(data["added_at_s"]),
            severity=str(data.get("severity", "clean")),
            payload=dict(data.get("payload") or {}),
            needs_sim_rewind=bool(data.get("needs_sim_rewind", False)),
            priority=float(data.get("priority", 1.0)),
        )


@dataclass(frozen=True)
class RetrainTriggerConfig:
    """Thresholds for periodic (30-60 min / 1-2 h) or count-based (200-500 mistakes) retrain."""

    min_interval_s: float = 3600.0
    mistake_count_threshold: int = 250
    min_new_mistakes_for_time_trigger: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.min_interval_s)) or float(self.min_interval_s) <= 0.0:
            raise ValueError(f"min_interval_s must be finite > 0, got {self.min_interval_s!r}")
        if int(self.mistake_count_threshold) <= 0:
            raise ValueError(f"mistake_count_threshold must be > 0, got {self.mistake_count_threshold!r}")
        if int(self.min_new_mistakes_for_time_trigger) < 0:
            raise ValueError("min_new_mistakes_for_time_trigger must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_interval_s": float(self.min_interval_s),
            "mistake_count_threshold": int(self.mistake_count_threshold),
            "min_new_mistakes_for_time_trigger": int(self.min_new_mistakes_for_time_trigger),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RetrainTriggerConfig":
        return cls(
            min_interval_s=float(data["min_interval_s"]),
            mistake_count_threshold=int(data["mistake_count_threshold"]),
            min_new_mistakes_for_time_trigger=int(data.get("min_new_mistakes_for_time_trigger", 1)),
        )


@dataclass(frozen=True)
class RetrainTriggerDecision:
    should_retrain: bool
    reasons: list[str]
    new_mistakes: int
    elapsed_s: float
    next_check_hint: str


class MixedReplayBuffer:
    """Deterministic two-pool replay buffer mixing clean drives + relabeled mistakes."""

    def __init__(
        self,
        *,
        clean_capacity: int = 10000,
        mistake_capacity: int = 5000,
        mistake_ratio: float = 0.3,
        seed: int = 42,
        trigger_config: RetrainTriggerConfig | None = None,
        last_retrain_s: float = 0.0,
        include_sim_rewind_in_sample: bool = False,
    ) -> None:
        if int(clean_capacity) < 1 or int(mistake_capacity) < 1:
            raise ValueError("clean_capacity and mistake_capacity must be >= 1")
        if not math.isfinite(float(mistake_ratio)) or not (0.0 <= float(mistake_ratio) <= 1.0):
            raise ValueError(f"mistake_ratio must be in [0, 1], got {mistake_ratio!r}")
        if not math.isfinite(float(last_retrain_s)):
            raise ValueError(f"last_retrain_s must be finite, got {last_retrain_s!r}")

        self.clean_capacity = int(clean_capacity)
        self.mistake_capacity = int(mistake_capacity)
        self.mistake_ratio = float(mistake_ratio)
        self.seed = int(seed)
        self.trigger_config = trigger_config or RetrainTriggerConfig()
        self.include_sim_rewind_in_sample = bool(include_sim_rewind_in_sample)

        self._clean: OrderedDict[str, ReplayEntry] = OrderedDict()
        self._mistake: OrderedDict[str, ReplayEntry] = OrderedDict()
        self._rng = random.Random(self.seed)
        self._last_retrain_s = float(last_retrain_s)
        self._new_mistakes = 0
        self._retrain_count = 0

    @property
    def clean_count(self) -> int:
        return len(self._clean)

    @property
    def mistake_count(self) -> int:
        return len(self._mistake)

    @property
    def clean_entries(self) -> list[ReplayEntry]:
        return list(self._clean.values())

    @property
    def mistake_entries(self) -> list[ReplayEntry]:
        return list(self._mistake.values())

    @property
    def new_mistakes_since_retrain(self) -> int:
        return self._new_mistakes

    @property
    def last_retrain_s(self) -> float:
        return self._last_retrain_s

    @property
    def retrain_count(self) -> int:
        return self._retrain_count

    def add_clean(self, entry: ReplayEntry) -> None:
        if entry.pool != "clean":
            raise ValueError(f"Expected pool='clean', got {entry.pool!r}")
        if entry.segment_id in self._clean:
            self._clean[entry.segment_id] = entry
            return
        if len(self._clean) >= self.clean_capacity:
            self._clean.popitem(last=False)
        self._clean[entry.segment_id] = entry

    def add_mistake(self, entry: ReplayEntry) -> None:
        if entry.pool != "mistake":
            raise ValueError(f"Expected pool='mistake', got {entry.pool!r}")
        is_new = entry.segment_id not in self._mistake
        if not is_new:
            self._mistake[entry.segment_id] = entry
            return
        if len(self._mistake) >= self.mistake_capacity:
            self._mistake.popitem(last=False)
        self._mistake[entry.segment_id] = entry
        # Rewind-only hard failures are not trainable while excluded from sampling,
        # so they must not inflate the retrain triggers.
        if self.include_sim_rewind_in_sample or not entry.needs_sim_rewind:
            self._new_mistakes += 1

    def add_relabeled(self, relabeled: Any, *, added_at_s: float) -> None:
        """Convenience helper to ingest a RelabeledSegment directly into the mistake pool."""
        entry = ReplayEntry(
            segment_id=str(relabeled.event_id),
            pool="mistake",
            clip_id=str(relabeled.clip_id),
            added_at_s=float(added_at_s),
            severity=str(relabeled.severity),
            payload=relabeled.to_dict(),
            needs_sim_rewind=bool(relabeled.needs_sim_rewind),
        )
        self.add_mistake(entry)

    def sample_batch(
        self,
        batch_size: int,
        *,
        mistake_ratio: float | None = None,
        include_sim_rewind: bool | None = None,
    ) -> list[ReplayEntry]:
        """Deterministically sample a mixed batch of clean + mistake segments."""
        bs = int(batch_size)
        if bs <= 0:
            return []
        ratio = self.mistake_ratio if mistake_ratio is None else float(mistake_ratio)
        if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
            raise ValueError(f"mistake_ratio must be in [0, 1], got {ratio!r}")
        inc_rewind = self.include_sim_rewind_in_sample if include_sim_rewind is None else bool(include_sim_rewind)

        clean_pool = list(self._clean.values())
        mistake_pool = [
            e for e in self._mistake.values() if inc_rewind or not e.needs_sim_rewind
        ]
        if not clean_pool and not mistake_pool:
            return []

        target_m = int(round(bs * ratio))
        target_c = bs - target_m

        n_m = min(target_m, len(mistake_pool))
        n_c = min(target_c, len(clean_pool))

        # Fill any shortfall from the other pool if available
        rem = bs - (n_m + n_c)
        if rem > 0 and len(clean_pool) > n_c:
            add_c = min(rem, len(clean_pool) - n_c)
            n_c += add_c
            rem -= add_c
        if rem > 0 and len(mistake_pool) > n_m:
            add_m = min(rem, len(mistake_pool) - n_m)
            n_m += add_m
            rem -= add_m

        picked_m = self._rng.sample(mistake_pool, n_m) if n_m > 0 else []
        picked_c = self._rng.sample(clean_pool, n_c) if n_c > 0 else []
        batch = picked_m + picked_c
        self._rng.shuffle(batch)
        return batch

    def check_retrain_trigger(self, now_s: float) -> RetrainTriggerDecision:
        """Evaluate both time-window and mistake-count retrain triggers."""
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError(f"now_s must be finite, got {now_s!r}")
        elapsed_s = max(0.0, now - self._last_retrain_s)
        cfg = self.trigger_config
        reasons: list[str] = []

        if elapsed_s >= cfg.min_interval_s and self._new_mistakes >= cfg.min_new_mistakes_for_time_trigger:
            reasons.append("time_window")
        if self._new_mistakes >= cfg.mistake_count_threshold:
            reasons.append("mistake_count")

        should = len(reasons) > 0
        rem_time = max(0.0, cfg.min_interval_s - elapsed_s)
        rem_cnt = max(0, cfg.mistake_count_threshold - self._new_mistakes)
        hint = "retrain_now" if should else f"wait {rem_time:.0f}s or {rem_cnt} more mistakes"
        return RetrainTriggerDecision(
            should_retrain=should,
            reasons=reasons,
            new_mistakes=self._new_mistakes,
            elapsed_s=elapsed_s,
            next_check_hint=hint,
        )

    def mark_retrained(self, now_s: float) -> None:
        """Record completed retrain and reset pending mistake counter."""
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError(f"now_s must be finite, got {now_s!r}")
        self._last_retrain_s = now
        self._new_mistakes = 0
        self._retrain_count += 1

    def save(self, path: Path | str) -> None:
        """Atomically persist buffer state (including exact RNG state) to JSON."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "version": 1,
            "clean_capacity": self.clean_capacity,
            "mistake_capacity": self.mistake_capacity,
            "mistake_ratio": self.mistake_ratio,
            "seed": self.seed,
            "include_sim_rewind_in_sample": self.include_sim_rewind_in_sample,
            "trigger_config": self.trigger_config.to_dict(),
            "last_retrain_s": self._last_retrain_s,
            "new_mistakes": self._new_mistakes,
            "retrain_count": self._retrain_count,
            "rng_state": _encode_rng_state(self._rng.getstate()),
            "clean": [e.to_dict() for e in self._clean.values()],
            "mistake": [e.to_dict() for e in self._mistake.values()],
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".replay_", suffix=".json.tmp", dir=str(dst.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(blob, f, sort_keys=True, allow_nan=False)
            os.replace(tmp_name, dst)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path | str) -> "MixedReplayBuffer":
        """Load a persisted MixedReplayBuffer with bit-exact RNG state."""
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        buf = cls(
            clean_capacity=int(blob["clean_capacity"]),
            mistake_capacity=int(blob["mistake_capacity"]),
            mistake_ratio=float(blob["mistake_ratio"]),
            seed=int(blob["seed"]),
            trigger_config=RetrainTriggerConfig.from_dict(blob["trigger_config"]),
            last_retrain_s=float(blob["last_retrain_s"]),
            include_sim_rewind_in_sample=bool(blob.get("include_sim_rewind_in_sample", False)),
        )
        for item in blob.get("clean", []):
            e = ReplayEntry.from_dict(item)
            buf._clean[e.segment_id] = e
        for item in blob.get("mistake", []):
            e = ReplayEntry.from_dict(item)
            buf._mistake[e.segment_id] = e
        buf._new_mistakes = int(blob.get("new_mistakes", 0))
        buf._retrain_count = int(blob.get("retrain_count", 0))
        if "rng_state" in blob:
            buf._rng.setstate(_decode_rng_state(blob["rng_state"]))
        return buf
