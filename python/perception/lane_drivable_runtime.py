"""Opt-in runtime wrapper for B36 LaneDrivableHead (default OFF).

Flag: GVD_LANE_DRIVABLE_HEAD=1 (default OFF). When OFF, delegates directly
to Hough (python.perception.lanes.estimate_lanes or caller-supplied callable)
without loading weights or touching the frame, keeping outputs byte-identical.
When ON, decodes the head's 48x64 drivable probability map into an untouched
LaneResult and fails closed to Hough on missing predictor, error, or low conf.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Mapping

from python.train.lane_drivable import decode_lane_drivable_to_result

LANE_DRIVABLE_ENV = "GVD_LANE_DRIVABLE_HEAD"
DEFAULT_MIN_CONF = 0.50

__all__ = [
    "DEFAULT_MIN_CONF",
    "LANE_DRIVABLE_ENV",
    "LaneDrivableRuntime",
    "lane_drivable_head_enabled",
]


def lane_drivable_head_enabled(
    value: bool | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Explicit bool wins; else GVD_LANE_DRIVABLE_HEAD env var; default OFF."""
    if value is not None:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            raw = value.strip().lower()
            if raw in ("1", "true", "yes", "on"):
                return True
            if raw in ("", "0", "false", "no", "off"):
                return False
            raise ValueError(f"unknown explicit lane-drivable enabled value: {value!r}")
        raise ValueError(f"enabled must be a bool or a recognized string, got {type(value).__name__}")
    src = os.environ if env is None else env
    raw = str(src.get(LANE_DRIVABLE_ENV, "")).strip().lower()
    return raw in ("1", "true", "yes", "on")


class LaneDrivableRuntime:
    """Opt-in runtime selector: LaneDrivableHead when enabled & healthy, else Hough."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        predictor: Callable[[Any], Mapping[str, Any]] | None = None,
        hough: Callable[[Any], Any] | None = None,
        d_ground: Any | None = None,
        min_conf: float = DEFAULT_MIN_CONF,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.enabled = lane_drivable_head_enabled(enabled, env=env)
        self.predictor = predictor
        if hough is None:
            from python.perception.lanes import estimate_lanes
            hough = estimate_lanes
        self.hough = hough
        self.d_ground = d_ground
        self.min_conf = float(min_conf)

    def select(self, bgr: Any) -> tuple[Any, dict[str, Any]]:
        """Return (LaneResult, telemetry). Flag OFF -> byte-identical Hough."""
        if not self.enabled:
            return self.hough(bgr), {
                "mode": "hough",
                "source": "hough",
                "fallback": False,
                "reason": "flag_off",
            }
        if self.predictor is None:
            return self.hough(bgr), {
                "mode": "lane_drivable_head",
                "source": "hough",
                "fallback": True,
                "reason": "no_predictor",
            }
        try:
            out = self.predictor(bgr)
            driv_prob = out.get("drivable_prob") if isinstance(out, Mapping) else None
            res = decode_lane_drivable_to_result(driv_prob, d_ground=self.d_ground)
        except Exception as exc:
            return self.hough(bgr), {
                "mode": "lane_drivable_head",
                "source": "hough",
                "fallback": True,
                "reason": f"predictor_error:{type(exc).__name__}",
            }
        from python.perception.lanes import LaneResult
        if not isinstance(res, LaneResult) or res.conf < self.min_conf or not res.lanes_bev:
            return self.hough(bgr), {
                "mode": "lane_drivable_head",
                "source": "hough",
                "fallback": True,
                "reason": "low_conf_or_empty",
            }
        return res, {
            "mode": "lane_drivable_head",
            "source": "lane_drivable_head",
            "fallback": False,
            "reason": "none",
            "conf": round(float(res.conf), 4),
        }
