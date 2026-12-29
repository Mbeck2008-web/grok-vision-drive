"""Reality View model-tier registry (live small <= 4 GB VRAM vs offline medium/large).

Enforces GVD hardware budgets:
- Live mode (`mode == "live"`): GTX 1080 Ti 11 GB shared with BeamNG -> vision/RV infer
  hard-capped at <= 4.0 GB VRAM, input long side <= 640 px, supervisor RSS <= 12.0 GB.
- Offline mode (`mode == "offline"`): re-renders self-contained clip bundles with larger
  temporally coherent diffusion models (`medium`, `large`) without touching live budgets.

Stdlib only, deterministic, zero safety-path imports.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, MutableMapping

LIVE_MAX_VRAM_GB: float = 4.0
LIVE_MAX_RSS_GB: float = 12.0
LIVE_MAX_LONG_SIDE: int = 640

VALID_MODES: tuple[str, str] = ("live", "offline")


class TierBudgetError(ValueError):
    """Raised when a model tier violates a mode or hardware VRAM/RSS/resolution budget."""


@dataclass(frozen=True)
class ModelTierSpec:
    """Immutable specification for one Reality View model tier."""

    name: str
    mode: str  # "live" | "offline"
    max_vram_gb: float
    max_supervisor_rss_gb: float
    target_resolution: tuple[int, int]  # (width, height)
    max_input_long_side: int
    temporal_window_frames: int
    num_inference_steps: int
    requires_clip_bundle: bool
    allow_live: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_resolution"] = [int(self.target_resolution[0]), int(self.target_resolution[1])]
        return d


def _require_pos_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    f = float(val)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {val!r}")
    return f


def _require_pos_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return int(val)


def _validate_spec(spec: ModelTierSpec) -> None:
    if not isinstance(spec.name, str) or not spec.name.strip():
        raise ValueError(f"tier name must be a non-empty string, got {spec.name!r}")
    if spec.mode not in VALID_MODES:
        raise ValueError(f"tier mode must be one of {VALID_MODES}, got {spec.mode!r}")
    vram = _require_pos_finite(spec.max_vram_gb, "max_vram_gb")
    rss = _require_pos_finite(spec.max_supervisor_rss_gb, "max_supervisor_rss_gb")
    if (
        not isinstance(spec.target_resolution, tuple)
        or len(spec.target_resolution) != 2
    ):
        raise ValueError(f"target_resolution must be a (width, height) tuple, got {spec.target_resolution!r}")
    w = _require_pos_int(spec.target_resolution[0], "target_resolution[0]")
    h = _require_pos_int(spec.target_resolution[1], "target_resolution[1]")
    long_side = _require_pos_int(spec.max_input_long_side, "max_input_long_side")
    _require_pos_int(spec.temporal_window_frames, "temporal_window_frames")
    _require_pos_int(spec.num_inference_steps, "num_inference_steps")
    if not isinstance(spec.requires_clip_bundle, bool):
        raise ValueError("requires_clip_bundle must be bool")
    if not isinstance(spec.allow_live, bool):
        raise ValueError("allow_live must be bool")

    if spec.mode == "offline" and spec.allow_live:
        raise ValueError(f"offline tier {spec.name!r} cannot set allow_live=True")
    if spec.mode == "live" and not spec.allow_live:
        raise ValueError(f"live tier {spec.name!r} must set allow_live=True")

    if spec.allow_live:
        if vram > LIVE_MAX_VRAM_GB:
            raise TierBudgetError(
                f"live tier {spec.name!r} max_vram_gb={vram} exceeds live cap {LIVE_MAX_VRAM_GB} GB"
            )
        if rss > LIVE_MAX_RSS_GB:
            raise TierBudgetError(
                f"live tier {spec.name!r} max_supervisor_rss_gb={rss} exceeds live cap {LIVE_MAX_RSS_GB} GB"
            )
        if long_side > LIVE_MAX_LONG_SIDE or max(w, h) > LIVE_MAX_LONG_SIDE:
            raise TierBudgetError(
                f"live tier {spec.name!r} resolution/long_side ({w}x{h}, {long_side}) "
                f"exceeds live cap {LIVE_MAX_LONG_SIDE} px"
            )


DEFAULT_MODEL_TIERS: dict[str, ModelTierSpec] = {
    "small": ModelTierSpec(
        name="small",
        mode="live",
        max_vram_gb=3.5,
        max_supervisor_rss_gb=8.0,
        target_resolution=(640, 360),
        max_input_long_side=640,
        temporal_window_frames=4,
        num_inference_steps=4,
        requires_clip_bundle=False,
        allow_live=True,
        description="Live-safe Reality View diffusion tier (<=4 GB VRAM, <=640 px, shared with BeamNG).",
    ),
    "medium": ModelTierSpec(
        name="medium",
        mode="offline",
        max_vram_gb=8.0,
        max_supervisor_rss_gb=12.0,
        target_resolution=(960, 540),
        max_input_long_side=960,
        temporal_window_frames=16,
        num_inference_steps=16,
        requires_clip_bundle=True,
        allow_live=False,
        description="Offline clip-bundle re-render tier (balanced quality and temporal coherence).",
    ),
    "large": ModelTierSpec(
        name="large",
        mode="offline",
        max_vram_gb=16.0,
        max_supervisor_rss_gb=12.0,
        target_resolution=(1280, 720),
        max_input_long_side=1280,
        temporal_window_frames=32,
        num_inference_steps=30,
        requires_clip_bundle=True,
        allow_live=False,
        description="Offline high-quality temporally coherent Reality View video re-render tier.",
    ),
}

for _spec in DEFAULT_MODEL_TIERS.values():
    _validate_spec(_spec)


def register_model_tier(
    spec: ModelTierSpec,
    *,
    registry: MutableMapping[str, ModelTierSpec] | None = None,
    overwrite: bool = False,
) -> ModelTierSpec:
    """Validate and register a ModelTierSpec into `registry` (defaults to the global DEFAULT_MODEL_TIERS if omitted)."""
    _validate_spec(spec)
    target = DEFAULT_MODEL_TIERS if registry is None else registry
    if not overwrite and spec.name in target:
        raise ValueError(f"tier {spec.name!r} already registered")
    target[spec.name] = spec
    return spec


def get_model_tier(
    name: str,
    *,
    registry: Mapping[str, ModelTierSpec] | None = None,
) -> ModelTierSpec:
    """Look up a tier by name."""
    reg = DEFAULT_MODEL_TIERS if registry is None else registry
    if not isinstance(name, str) or name not in reg:
        raise KeyError(f"unknown Reality View model tier: {name!r}")
    return reg[name]


def list_model_tiers(
    *,
    mode: str | None = None,
    registry: Mapping[str, ModelTierSpec] | None = None,
) -> tuple[ModelTierSpec, ...]:
    """List registered tiers, optionally filtered by mode ('live' or 'offline')."""
    if mode is not None and mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    reg = DEFAULT_MODEL_TIERS if registry is None else registry
    items = list(reg.values())
    if mode is not None:
        items = [t for t in items if t.mode == mode]
    return tuple(sorted(items, key=lambda t: (t.max_vram_gb, t.name)))


def validate_tier_for_mode(
    tier: str | ModelTierSpec,
    mode: str,
    *,
    available_vram_gb: float | None = None,
    available_rss_gb: float | None = None,
    registry: Mapping[str, ModelTierSpec] | None = None,
) -> ModelTierSpec:
    """Verify a tier is allowed in `mode` and fits optional VRAM/RSS budgets."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    spec = get_model_tier(tier, registry=registry) if isinstance(tier, str) else tier
    _validate_spec(spec)
    if mode == "live":
        if not spec.allow_live or spec.mode != "live":
            raise TierBudgetError(f"tier {spec.name!r} is offline-only and forbidden in live mode")
        if spec.max_vram_gb > LIVE_MAX_VRAM_GB:
            raise TierBudgetError(f"tier {spec.name!r} exceeds live VRAM cap {LIVE_MAX_VRAM_GB} GB")
        if spec.max_supervisor_rss_gb > LIVE_MAX_RSS_GB:
            raise TierBudgetError(f"tier {spec.name!r} exceeds live RSS cap {LIVE_MAX_RSS_GB} GB")
    if available_vram_gb is not None:
        avail_v = _require_pos_finite(available_vram_gb, "available_vram_gb")
        if spec.max_vram_gb > avail_v:
            raise TierBudgetError(
                f"tier {spec.name!r} requires {spec.max_vram_gb} GB VRAM > available {avail_v} GB"
            )
    if available_rss_gb is not None:
        avail_r = _require_pos_finite(available_rss_gb, "available_rss_gb")
        if spec.max_supervisor_rss_gb > avail_r:
            raise TierBudgetError(
                f"tier {spec.name!r} requires {spec.max_supervisor_rss_gb} GB RSS > available {avail_r} GB"
            )
    return spec


def select_model_tier(
    *,
    mode: str = "live",
    available_vram_gb: float,
    available_rss_gb: float = LIVE_MAX_RSS_GB,
    preferred: str | None = None,
    registry: Mapping[str, ModelTierSpec] | None = None,
) -> ModelTierSpec:
    """Pick the highest-capacity tier allowed for `mode` within VRAM/RSS budgets."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    avail_v = _require_pos_finite(available_vram_gb, "available_vram_gb")
    avail_r = _require_pos_finite(available_rss_gb, "available_rss_gb")

    if preferred is not None:
        return validate_tier_for_mode(
            preferred,
            mode,
            available_vram_gb=avail_v,
            available_rss_gb=avail_r,
            registry=registry,
        )

    reg = DEFAULT_MODEL_TIERS if registry is None else registry
    candidates: list[ModelTierSpec] = []
    for spec in reg.values():
        # Custom registries may hold specs that never went through register_model_tier:
        # validate every candidate so an invalid tier (e.g. live > 640 px) is never returned.
        _validate_spec(spec)
        if mode == "live":
            if not spec.allow_live or spec.mode != "live":
                continue
            if spec.max_vram_gb > LIVE_MAX_VRAM_GB or spec.max_supervisor_rss_gb > LIVE_MAX_RSS_GB:
                continue
        if spec.max_vram_gb <= avail_v and spec.max_supervisor_rss_gb <= avail_r:
            candidates.append(spec)

    if not candidates:
        raise TierBudgetError(
            f"no Reality View tier fits mode={mode!r} with VRAM={avail_v} GB, RSS={avail_r} GB"
        )
    # Highest VRAM / quality tier that fits the budget
    candidates.sort(key=lambda t: (t.max_vram_gb, t.temporal_window_frames, t.name))
    return candidates[-1]
