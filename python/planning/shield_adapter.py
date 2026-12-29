"""Opt-in adapter wrapping C0 SpeedPlan/CipvResult with the P11 conformal shield.

Off by default (ShieldConfig.enabled == False). When disabled, returns the original
SpeedPlan and CipvResult untouched (identity pass-through).

YAML files: only the exact unquoted, untagged plain scalar "true" (lowercase) enables
the shield, with or without PyYAML.
A plain "false" disables it silently. Anything else (True, TRUE, yes, on, 1,
"true", !!bool true, no, off, ...) disables it and logs one warning per process.
JSON files and Python mappings enable it only with boolean true.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from python.perception.cipv import CipvResult
from python.planning.conformal_shield import (
    DEFAULT_UNKNOWN_LANE_SCALE,
    DEFAULT_ZERO_LANE_EPS,
    ShieldAction,
    apply_conformal_shield,
)
from python.planning.speed import SpeedPlan

_LOG = logging.getLogger(__name__)
_log_lock = threading.Lock()
_invalid_enabled_logged = False


def _strict_enabled(value: Any) -> bool:
    """Only the boolean True enables the shield. Warn once for other truthy values."""
    global _invalid_enabled_logged
    if value is True:
        return True
    if value is None or value is False:
        return False
    with _log_lock:
        if not _invalid_enabled_logged:
            _invalid_enabled_logged = True
            _LOG.warning("P11 shield ignores enable value: enable flag must be boolean true")
    return False


@dataclass(frozen=True)
class ShieldConfig:
    """Configuration for the opt-in P11 conformal speed shield (off by default)."""

    enabled: bool = False
    unknown_lane_scale: float = DEFAULT_UNKNOWN_LANE_SCALE
    v_floor_unknown: float = 4.0
    v_floor_tier1: float = 4.0
    v_floor_tier2: float = 3.0
    v_floor_tier3: float = 2.0
    zero_lane_eps: float = DEFAULT_ZERO_LANE_EPS


DEFAULT_SHIELD_CONFIG = ShieldConfig()


class _RejectedEnable:
    """A YAML enable value whose raw text is not a plain literal true."""


_REJECTED_ENABLE = _RejectedEnable()


def _plain_enable(raw: str) -> Any:
    """Only the exact plain scalar true enables; exact false disables silently."""
    if raw == "true":
        return True
    if raw == "false":
        return False
    return _REJECTED_ENABLE


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal stdlib YAML subset parser (handles flat/one-level p11_shield mappings)."""
    root: dict[str, Any] = {}
    cur: dict[str, Any] = root
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, val = line.strip().partition(":")
        if not sep:
            continue
        key = key.strip()
        val = val.strip()
        if not val:
            if key == "enabled":
                # Empty value: no enable flag.
                if indent == 0:
                    cur = root
                cur[key] = _REJECTED_ENABLE
                continue
            sub: dict[str, Any] = {}
            root[key] = sub
            cur = sub
            continue
        if indent == 0:
            cur = root
        if key == "enabled":
            # YAML starts an inline comment only after whitespace: true#x is not true.
            exact = re.split(r"[ \t]+#", raw, maxsplit=1)[0].partition(":")[2].strip()
            parsed: Any = _plain_enable(exact)
        else:
            low = val.lower()
            if low == "true":
                parsed = True
            elif low == "false":
                parsed = False
            else:
                try:
                    parsed = float(val)
                except ValueError:
                    parsed = val.strip("'\"")
        cur[key] = parsed
    return root


def _pyyaml_enable(node: Any, yaml: Any) -> Any:
    """Read the raw scalar for the enable key selected by load_shield_config."""
    def lookup(mapping: Any, key: str) -> tuple[bool, Any]:
        found = False
        result = None
        if isinstance(mapping, yaml.MappingNode):
            for k, v in mapping.value:
                if isinstance(k, yaml.ScalarNode) and k.tag == "tag:yaml.org,2002:str" and k.value == key:
                    found, result = True, v
        return found, result

    has_section, section = lookup(node, "p11_shield")
    selected = section if has_section else node
    found, value = lookup(selected, "enabled")
    if not found:
        # Missing here: merged (<<) values are not accepted as an explicit enable flag.
        return _REJECTED_ENABLE
    if not isinstance(value, yaml.ScalarNode) or value.style is not None:
        return _REJECTED_ENABLE
    if getattr(value, "_p11_explicit_tag", False):
        return _REJECTED_ENABLE
    return _plain_enable(value.value)


def _read_config_mapping(path: Path) -> Mapping[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        return obj if isinstance(obj, Mapping) else {}
    try:
        import yaml  # type: ignore[import-untyped]

        class _Loader(yaml.SafeLoader):
            def compose_scalar_node(self, anchor: Any) -> Any:
                explicit = self.peek_event().tag is not None
                node = super().compose_scalar_node(anchor)
                node._p11_explicit_tag = explicit
                return node

        loader = _Loader(text)
        try:
            node = loader.get_single_node()
            obj = loader.construct_document(node) if node is not None else None
        finally:
            loader.dispose()
        if not isinstance(obj, Mapping):
            return {}
        out = dict(obj)
        if "p11_shield" in out:
            sec = out["p11_shield"]
            if isinstance(sec, Mapping) and "enabled" in sec:
                sec = dict(sec)
                sec["enabled"] = _pyyaml_enable(node, yaml)
                out["p11_shield"] = sec
        elif "enabled" in out:
            out["enabled"] = _pyyaml_enable(node, yaml)
        return out
    except Exception:
        return _parse_simple_yaml(text)


def load_shield_config(
    source: str | Path | Mapping[str, Any] | None = None,
) -> ShieldConfig:
    """Load ShieldConfig from a YAML/JSON file path or mapping. Defaults enabled=False."""
    if source is None:
        return DEFAULT_SHIELD_CONFIG
    if isinstance(source, Mapping):
        raw = source
    else:
        path = Path(source)
        if not path.is_file():
            return DEFAULT_SHIELD_CONFIG
        raw = _read_config_mapping(path)
    sec = raw.get("p11_shield", raw)
    if not isinstance(sec, Mapping):
        return DEFAULT_SHIELD_CONFIG
    enabled = _strict_enabled(sec.get("enabled", False))
    return ShieldConfig(
        enabled=enabled,
        unknown_lane_scale=float(sec.get("unknown_lane_scale", DEFAULT_UNKNOWN_LANE_SCALE)),
        v_floor_unknown=float(sec.get("v_floor_unknown", 4.0)),
        v_floor_tier1=float(sec.get("v_floor_tier1", 4.0)),
        v_floor_tier2=float(sec.get("v_floor_tier2", 3.0)),
        v_floor_tier3=float(sec.get("v_floor_tier3", 2.0)),
        zero_lane_eps=float(sec.get("zero_lane_eps", DEFAULT_ZERO_LANE_EPS)),
    )


def add_p11_shield_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the opt-in --enable-p11-shield CLI flag (default False)."""
    parser.add_argument(
        "--enable-p11-shield",
        action="store_true",
        default=False,
        help="Opt-in P11 conformal safety shield post-filter (default: off).",
    )
    return parser


def shield_config_from_args(
    args: Any,
    base: ShieldConfig | None = None,
) -> ShieldConfig:
    """Combine a base ShieldConfig with parsed CLI arguments."""
    cfg = base if base is not None else DEFAULT_SHIELD_CONFIG
    cli_on = _strict_enabled(getattr(args, "enable_p11_shield", False))
    if cli_on:
        return cfg if cfg.enabled is True else replace(cfg, enabled=True)
    if _strict_enabled(cfg.enabled):
        return cfg
    return cfg if cfg.enabled is False else replace(cfg, enabled=False)


def apply_shield_to_plan(
    speed_plan: SpeedPlan,
    cipv_result: CipvResult | None = None,
    *,
    config: ShieldConfig | None = None,
    base_margin_m: float = 0.4,
    ego_speed_mps: float | None = None,
    sigma_ttc: float | None = None,
    q_ttc: float | None = None,
    sigma_lane: float | None = None,
    q_lane: float | None = None,
    ood_score: float | None = None,
    sustained_ood_ticks: int = 0,
    hough_lane_x_m: float | None = None,
) -> tuple[SpeedPlan, CipvResult | None, ShieldAction | None]:
    """Pure post-filter over C0 SpeedPlan and CipvResult.

    When config is None or config.enabled is False, returns (speed_plan, cipv_result, None)
    unchanged (byte-identical pass-through).
    """
    if config is None or not _strict_enabled(config.enabled):
        return speed_plan, cipv_result, None

    # Use the most severe AEB state and the earliest TTC from either source.
    ranks = {None: -1, "off": 0, "warn": 1, "brake": 2}
    aeb_inputs = [speed_plan.aeb]
    ttc_inputs = [speed_plan.ttc_lead]
    if cipv_result is not None:
        aeb_inputs.append(cipv_result.aeb)
        ttc_inputs.append(cipv_result.ttc_lead)

    base_aeb: str | None = None
    for value in aeb_inputs:
        if not isinstance(value, (str, type(None))) or value not in ranks:
            base_aeb = "brake"  # unrecognized AEB state: fail closed
            break
        if ranks[value] > ranks[base_aeb]:
            base_aeb = value

    ttc_pred: float | None = None
    for value_ttc in ttc_inputs:
        if value_ttc is None:
            continue
        if isinstance(value_ttc, bool):
            ttc_pred = float("nan")
            break
        try:
            t = float(value_ttc)
        except (TypeError, ValueError, OverflowError):
            ttc_pred = float("nan")
            break
        if not math.isfinite(t) or t < 0.0:
            ttc_pred = float("nan")  # core applies the fail-safe cap
            break
        ttc_pred = t if ttc_pred is None else min(ttc_pred, t)

    act = apply_conformal_shield(
        base_target_v=speed_plan.target_v,
        base_margin_m=base_margin_m,
        base_aeb=base_aeb,
        ego_speed_mps=ego_speed_mps,
        ttc_pred=ttc_pred,
        sigma_ttc=sigma_ttc,
        q_ttc=q_ttc,
        sigma_lane=sigma_lane,
        q_lane=q_lane,
        ood_score=ood_score,
        sustained_ood_ticks=sustained_ood_ticks,
        hough_lane_x_m=hough_lane_x_m,
        unknown_lane_scale=config.unknown_lane_scale,
        v_floor_unknown=config.v_floor_unknown,
        v_floor_tier1=config.v_floor_tier1,
        v_floor_tier2=config.v_floor_tier2,
        v_floor_tier3=config.v_floor_tier3,
        zero_lane_eps=config.zero_lane_eps,
    )

    out_speed = SpeedPlan(
        target_v=act.target_v,
        ttc_lead=speed_plan.ttc_lead,
        aeb=act.aeb,
    )
    out_cipv = (
        CipvResult(
            track=cipv_result.track,
            ttc_lead=cipv_result.ttc_lead,
            aeb=act.aeb,
        )
        if cipv_result is not None
        else None
    )
    return out_speed, out_cipv, act
