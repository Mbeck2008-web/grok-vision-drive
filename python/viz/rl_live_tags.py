"""Sticky red/green tag for live closed-loop RL driving. Display only.

The 39 mistake labels come unchanged from python.rl.label_taxonomy. That
taxonomy has no specific positive labels (only the severity "good"), so
GOOD_LABELS adds display-only positive labels without changing training labels.
Nothing here reads or writes actuation, heartbeat, AEB, or engage state.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from python.rl.label_taxonomy import (
    ALL_LABELS,
    DEFAULT_THRESHOLDS,
    SEVERITY_RANK,
    TAXONOMY,
    FrameObservation,
    MistakeEvent,
    classify_frame,
    extract_frame_observation,
)

RED_BGR = (40, 40, 210)
GREEN_BGR = (60, 140, 20)
RED_HEX = "#d22828"
GREEN_HEX = "#148c3c"
SIDECAR_NAME = "gvd_rl_live_tag.json"

GOOD_LABELS: dict[str, str] = {
    "clean_lane_keep": "Moving while centered in the observed lane, with no flagged mistake.",
    "safe_following_gap": "Following an observed lead vehicle with at least 1.5 s of headway.",
    "smooth_stop": "Decelerated from driving to a full stop without a flagged mistake.",
    "smooth_left_turn": "Following a left curve while centered, with no flagged mistake.",
    "smooth_right_turn": "Following a right curve while centered, with no flagged mistake.",
    "smooth_cruising": "Moving at a steady speed with steady steering, with no flagged mistake.",
}

MERGE_GAP_S = 1.0
GOOD_CONFIRM_S = 1.0
MAX_GAP_S = 2.0
_ORDER = {name: i for i, name in enumerate(ALL_LABELS)}


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, (bool, np.bool_)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _map(v: Any) -> Mapping[str, Any]:
    return v if isinstance(v, Mapping) else {}


@dataclass(frozen=True)
class RLTagEvent:
    """One graded action. event_id stays the same for the whole ongoing event."""

    event_id: str
    label: str
    severity: str
    timestamp_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("event_id must be a non-empty string")
        if not isinstance(self.label, str) or not isinstance(self.severity, str):
            raise ValueError("label and severity must be strings")
        if self.severity == "good":
            ok = self.label in GOOD_LABELS
        else:
            ok = self.severity in ("non_ideal", "bad", "critical") and self.label in TAXONOMY
        if not ok:
            raise ValueError(f"invalid RL tag: {self.label!r} / {self.severity!r}")
        t = _num(self.timestamp_s)
        if t is None:
            raise ValueError("timestamp_s must be finite")
        object.__setattr__(self, "timestamp_s", t)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "color_hex": GREEN_HEX if self.severity == "good" else RED_HEX}

    @classmethod
    def from_any(cls, value: Any) -> "RLTagEvent":
        if isinstance(value, cls):
            return value
        if isinstance(value, MistakeEvent):
            return cls(value.event_id, value.label, value.severity, value.start_t)
        if isinstance(value, Mapping):
            label = value.get("label")
            t = _num(value.get("timestamp_s"))
            eid = value.get("event_id")
            if eid is None and t is not None:
                eid = f"{label}@{t!r}"
            return cls(eid, label, value.get("severity"), t)  # type: ignore[arg-type]
        raise ValueError(f"unsupported RL tag event: {type(value).__name__}")


def _primary(labels: Iterable[str]) -> str:
    return min(labels, key=lambda n: (-SEVERITY_RANK[TAXONOMY[n].default_severity], _ORDER[n]))


class StickyTagDisplay:
    """Holds the latest tag until a different event arrives; caches its rendered chip."""

    def __init__(self, *, position: str = "top") -> None:
        self.position = position
        self.current: RLTagEvent | None = None
        self.updates = 0
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._chip: np.ndarray | None = None
        self._chip_width = 0

    def update(self, event: Any) -> bool:
        if event is None or event is self.current:
            return False
        ev = RLTagEvent.from_any(event)
        if ev.event_id in self._seen:
            return False
        self._seen[ev.event_id] = None
        if len(self._seen) > 1024:
            self._seen.popitem(last=False)
        self.current = ev
        self.updates += 1
        self._chip = None
        return True

    def render(self, frame: np.ndarray, *, inplace: bool = False) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            return frame
        if self.current is None:
            return frame if inplace else frame.copy()
        h, w = frame.shape[:2]
        if self._chip is None or self._chip_width != w:
            self._chip = self._build_chip(w)
            self._chip_width = w
        chip = self._chip
        ch, cw = chip.shape[:2]
        out = frame if inplace else frame.copy()
        if cw > w or ch + 16 > h:
            chip = cv2.resize(chip, (min(cw, w), min(ch, h)), interpolation=cv2.INTER_AREA)
            ch, cw = chip.shape[:2]
        if self.position == "bottom":
            y = h - ch - 54 if h >= ch + 54 else max(0, (h - ch) // 2)
        else:
            # Below the Reality View title and confidence tag on the supervisor view.
            y = 100 if h >= 400 else max(0, min(8, h - ch))
        x = max(0, (w - cw) // 2)
        out[y:y + ch, x:x + cw, :3] = chip
        return out

    def _build_chip(self, width: int) -> np.ndarray:
        assert self.current is not None
        ev = self.current
        color = GREEN_BGR if ev.severity == "good" else RED_BGR
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = float(np.clip(width / 800.0, 0.55, 1.35))
        thickness = 2 if scale >= 0.8 else 1
        (tw, th), baseline = cv2.getTextSize(ev.label, font, scale, thickness)
        max_text = max(1, min(width - 16, 720) - 28)
        if tw > max_text:
            scale *= max_text / float(tw)
            (tw, th), baseline = cv2.getTextSize(ev.label, font, scale, thickness)
        pad_x = 14
        pad_y = max(6, int(round(10 * scale)))
        chip = np.empty((th + baseline + 2 * pad_y, tw + 2 * pad_x, 3), np.uint8)
        chip[:] = color
        cv2.rectangle(chip, (0, 0), (chip.shape[1] - 1, chip.shape[0] - 1), (255, 255, 255), 1)
        cv2.putText(chip, ev.label, (pad_x, pad_y + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return chip


def positive_label(o: FrameObservation) -> str | None:
    """Specific positive label supported by observed telemetry, or None."""
    speed = _num(o.speed_mps)
    if speed is None or speed < 1.0:
        return None
    lane = _num(o.lane_offset_m)
    lead = _num(o.lead_dist_m)
    centered = lane is not None and abs(lane) < DEFAULT_THRESHOLDS.lane_drift_m
    if lead is not None and 0.0 < lead <= 60.0 and lead / speed >= 1.5 and (lane is None or centered):
        return "safe_following_gap"
    if centered:
        curv = _num(o.curvature_inv_m)
        if curv is not None and abs(curv) >= DEFAULT_THRESHOLDS.turn_min_curvature_inv_m:
            return "smooth_left_turn" if curv > 0.0 else "smooth_right_turn"
        return "clean_lane_keep"
    accel = _num(o.a_lon_mps2)
    rate = _num(o.steer_rate_per_s)
    if lane is None and speed >= 2.0 and accel is not None and rate is not None:
        if abs(accel) <= 1.5 and abs(rate) <= 0.5:
            return "smooth_cruising"
    return None


class LiveRLTagStream:
    """Incremental, bounded adapter from observations to deduplicated good/bad events."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or f"{os.getpid()}-{time.time_ns()}"
        self.current: RLTagEvent | None = None
        self._seq = 0
        self._mistake_seen: dict[str, float] = {}
        self._prev: FrameObservation | None = None
        self._prev_traffic: dict[Any, tuple[float, float]] = {}
        self._history: deque[FrameObservation] = deque(maxlen=120)
        self._previous_mistakes: set[str] = set()
        self._candidate: str | None = None
        self._candidate_since = 0.0
        self._stopped_near_sign = False
        self._prev_stop_dist: float | None = None
        self._moving = False
        self._stopping = False
        self._stop_clean = True

    def _emit(self, label: str, severity: str, t: float) -> RLTagEvent:
        self._seq += 1
        self.current = RLTagEvent(f"{self.session_id}:{self._seq}", label, severity, t)
        return self.current

    def interrupt(self) -> None:
        """Forget temporal measurements after disengagement or missing data; keep the tag."""
        self._prev = None
        self._prev_traffic = {}
        self._history.clear()
        self._candidate = None
        self._previous_mistakes = set()
        self._moving = False
        self._stopping = False
        self._stop_clean = True
        self._stopped_near_sign = False
        self._prev_stop_dist = None

    def observe_row(
        self,
        row: Mapping[str, Any],
        *,
        gt_row: Mapping[str, Any] | None = None,
        signal_row: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> RLTagEvent | None:
        o, traffic = extract_frame_observation(
            row,
            gt_row=gt_row,
            signal_row=signal_row,
            prev_obs=self._prev,
            prev_traffic_by_id=self._prev_traffic,
            extra=extra,
        )
        if self._prev is not None and (o.timestamp_s - self._prev.timestamp_s) > MAX_GAP_S:
            o = replace(o, dt_s=None, a_lon_mps2=None, jerk_lon_mps3=None, steer_rate_per_s=None)
        event = self.observe(o)
        if self._prev is o:
            self._prev_traffic = traffic
        return event

    def observe(self, o: FrameObservation) -> RLTagEvent | None:
        t = _num(o.timestamp_s)
        if t is None:
            return None
        prev = self._prev
        if prev is not None:
            dt = t - prev.timestamp_s
            if dt == 0.0:
                return None
            if dt < 0.0 or dt > MAX_GAP_S:
                self.interrupt()
                if dt < 0.0:
                    self._mistake_seen.clear()

        eff = o
        stop = _num(o.stop_sign_dist_m)
        if stop is not None:
            if self._prev_stop_dist is not None and self._prev_stop_dist <= 0.0 < stop:
                self._stopped_near_sign = False
            if 0.0 <= stop <= 5.0 and o.speed_mps is not None and o.speed_mps < 0.5:
                self._stopped_near_sign = True
            elif stop > 15.0:
                self._stopped_near_sign = False
            if self._stopped_near_sign and not o.stop_sign_stopped_before:
                eff = replace(o, stop_sign_stopped_before=True)
            self._prev_stop_dist = stop
        else:
            self._stopped_near_sign = False
            self._prev_stop_dist = None

        fc = classify_frame(eff, history=self._history)
        self._history.append(eff)
        while self._history and self._history[0].timestamp_s < t - (DEFAULT_THRESHOLDS.oscillation_window_s + 1.0):
            self._history.popleft()
        self._prev = o

        for label, seen in list(self._mistake_seen.items()):
            if t - seen > MERGE_GAP_S:
                del self._mistake_seen[label]

        speed = _num(eff.speed_mps)
        accel = _num(eff.a_lon_mps2)
        if accel is None and speed is not None and prev is not None and 0.0 < t - prev.timestamp_s <= MAX_GAP_S:
            prev_speed = _num(prev.speed_mps)
            if prev_speed is not None:
                accel = (speed - prev_speed) / (t - prev.timestamp_s)
        if speed is not None:
            if speed >= 2.0:
                if not self._moving or (accel is not None and accel > 0.1):
                    self._stopping = False
                    self._stop_clean = True
                self._moving = True
            if self._moving and accel is not None and accel < -0.1:
                self._stopping = True

        previous_mistakes = self._previous_mistakes
        self._previous_mistakes = set(fc.labels)
        if fc.labels:
            # A single noisy non-ideal sample (often longitudinal jerk) does not replace the display.
            # Serious mistakes are shown immediately.
            confirmed = [
                label for label in fc.labels
                if TAXONOMY[label].default_severity != "non_ideal"
                or label in previous_mistakes
                or label in self._mistake_seen
            ]
            if not confirmed:
                return None
            self._candidate = None
            self._stop_clean = False
            new = [label for label in confirmed if label not in self._mistake_seen]
            for label in confirmed:
                self._mistake_seen[label] = t
            if not new:
                return None
            label = _primary(new)
            severity = TAXONOMY[label].default_severity
            cur = self.current
            # A lesser simultaneous mistake must not hide a more severe active one.
            if (
                cur is not None
                and cur.severity != "good"
                and cur.label in self._mistake_seen
                and SEVERITY_RANK[cur.severity] > SEVERITY_RANK[severity]
            ):
                return None
            return self._emit(label, severity, t)

        candidate = positive_label(eff)
        stopping = speed is not None and speed >= 0.0 and self._moving and self._stopping
        if stopping and speed is not None and speed < 0.5:
            candidate = "smooth_stop" if self._stop_clean else None
        elif stopping and speed is not None and speed < 2.0:
            # Do not insert a lane-keeping tag in the middle of a stop.
            candidate = None

        if candidate is None:
            self._candidate = None
            return None
        cur = self.current
        if cur is not None and cur.severity == "good" and cur.label == candidate:
            self._candidate = candidate
            return None
        if candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = t
        confirm = 0.5 if candidate == "smooth_stop" else GOOD_CONFIRM_S
        if t - self._candidate_since < confirm:
            return None
        return self._emit(candidate, "good", t)


def _points(path: Any) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    if not isinstance(path, (list, tuple)):
        return pts
    for p in path:
        if isinstance(p, Mapping):
            x, y = _num(p.get("x")), _num(p.get("y"))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = _num(p[0]), _num(p[1])
        else:
            continue
        if x is not None and y is not None:
            pts.append((y, x))
    pts.sort()
    return pts


def _x_at(pts: Sequence[tuple[float, float]], y: float) -> float | None:
    if len(pts) < 2 or y < pts[0][0] - 10.0 or y > pts[-1][0]:
        return None
    for a, b in zip(pts, pts[1:]):
        if b[0] >= y and b[0] > a[0]:
            return a[1] + (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0])
    return None


class _SidecarWriter:
    """Background writer with one waiting slot; a newer payload replaces an unwritten one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cond = threading.Condition()
        self._slot: Mapping[str, Any] | None = None
        self._busy = False
        self._closed = False
        self._retry_at = 0.0
        self._retrying = False
        self.errors = 0
        self._thread = threading.Thread(target=self._run, name="gvd-rl-tags-writer", daemon=True)
        self._thread.start()

    def submit(self, payload: Mapping[str, Any]) -> None:
        # The lock protects only in-memory state; file I/O happens outside it.
        with self._cond:
            if self._closed:
                return
            self._slot = payload
            self._retrying = False
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._slot is None:
                        if self._closed:
                            return
                        self._cond.wait()
                        continue
                    if self._retrying:
                        delay = self._retry_at - time.monotonic()
                        if delay > 0.0:
                            self._cond.wait(delay)
                            continue
                    break
                payload = self._slot
                self._slot = None
                self._busy = True
                self._retrying = False
                final = self._closed
            ok = False
            failed = False
            try:
                ok = _write_sidecar(self.path, payload)
            except Exception:  # noqa: BLE001 - display writer must survive and never stop the supervisor
                failed = True
            with self._cond:
                self._busy = False
                if failed:
                    self.errors += 1
                if not ok and not final and not self._closed and self._slot is None:
                    self._slot = payload
                    self._retry_at = time.monotonic() + 0.5
                    self._retrying = True
                self._cond.notify_all()

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until submitted writes finish; a failed write waiting for retry counts as settled."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._busy or (self._slot is not None and not self._retrying):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(remaining)
            return True

    def close(self, payload: Mapping[str, Any], timeout: float = 1.0) -> None:
        with self._cond:
            if not self._closed:
                self._closed = True
                self._slot = payload
                self._retrying = False
                self._cond.notify_all()
        # Bounded shutdown; a stuck filesystem must not hang the supervisor.
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)


class SupervisorRLTags:
    """Read-only consumer of supervisor vision/ego state; publishes a separate display file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.name.lower() in (
            "gvd_state.json", "gvd_cmd.json", "gvd_engage.json", "gvd_bot_engage.json", "gvd_link.json", "gvd_ego.json"
        ):
            raise ValueError("RL tag output must not use a control bus file")
        self.stream = LiveRLTagStream()
        self.display = StickyTagDisplay(position="top")
        self._last_t: float | None = None
        self._index = 0
        self._signs: dict[str, float] = {}
        self._pending = self.path is not None
        self.errors = 0
        self._writer = _SidecarWriter(self.path) if self.path is not None else None
        self._publish()

    def _publish(self) -> None:
        if self._writer is None or not self._pending:
            return
        cur = self.display.current
        payload = {
            "active": True,
            "session": self.stream.session_id,
            "tag": None if cur is None else cur.to_dict(),
        }
        self._writer.submit(payload)
        self._pending = False

    def tick_and_render(
        self,
        frame: np.ndarray | None,
        state: Mapping[str, Any],
        *,
        steer: Any = None,
        now: float | None = None,
    ) -> np.ndarray | None:
        try:
            t = time.monotonic() if now is None else float(now)
            self._observe(state, steer, t)
            self._publish()
        except Exception as exc:  # noqa: BLE001 - display must never stop the supervisor
            self.errors += 1
            if self.errors == 1:
                print(f"[GVD] rl tags: {type(exc).__name__}", flush=True)
            self.stream.interrupt()
            self._last_t = None
        if frame is None or self.display.current is None:
            return frame
        try:
            return self.display.render(frame)
        except Exception:  # noqa: BLE001
            return frame

    def _observe(self, state: Mapping[str, Any], steer: Any, t: float) -> None:
        ego = state.get("ego")
        if ego is None:
            ego = {}
        if not isinstance(ego, Mapping):
            raise ValueError("ego state must be a mapping")
        if not state.get("engaged") or state.get("frame_stale"):
            self.stream.interrupt()
            self._last_t = None
            self._signs.clear()
            return
        # 10 Hz is enough for tagging and bounds CPU use.
        if self._last_t is not None and 0.0 <= t - self._last_t < 0.09:
            return
        dt = None if self._last_t is None else t - self._last_t
        self._last_t = t
        planner = _map(state.get("planner"))
        speed = _num(ego.get("speed_mps"))

        lane_offset = lane_width = curvature = None
        source = str(planner.get("lane_source") or "none")
        if source not in ("none", "seed", "") and not state.get("path_debug_preview"):
            center = _x_at(_points(state.get("path_ego")), 0.0)
            if center is not None:
                # Ego frame: +x right. Path is the lane center.
                lane_offset = -center
                width = _num(planner.get("corridor_width"))
                lane_width = width if width is not None and 2.0 <= width <= 5.5 else None
                curv = _num(planner.get("curvature"))
                # Planner curvature is positive to the right; taxonomy is positive to the left.
                curvature = None if curv is None else -curv

        lead_dist = lead_rel = lead_speed = None
        tracks = state.get("tracks")
        cipv = planner.get("cipv_id")
        if isinstance(tracks, (list, tuple)):
            lead = None
            for tr in tracks:
                if isinstance(tr, Mapping) and cipv is not None and str(tr.get("id")) == str(cipv):
                    lead = tr
                    break
            if lead is None:
                for tr in tracks:
                    if not isinstance(tr, Mapping) or str(tr.get("class")) != "vehicle":
                        continue
                    x, y = _num(tr.get("x")), _num(tr.get("y"))
                    if x is not None and y is not None and y > 0.0 and abs(x) <= 1.4:
                        if lead is None or y < float(lead["y"]):
                            lead = tr
            if lead is not None:
                y = _num(lead.get("y"))
                if y is not None and y > 0.0:
                    lead_dist = y
                    rel = _num(lead.get("speed_mps"))  # track value: negative when closing
                    if rel is not None:
                        lead_rel = -rel
                        if speed is not None:
                            lead_speed = speed - lead_rel

        signals = self._track_signals(state.get("signs"), speed, dt)
        vehicle = _map(state.get("vehicle"))
        self._index += 1
        row = {
            "i": self._index,
            "t": t,
            "ego": {
                "speed_mps": speed,
                "yaw_rate": _num(ego.get("yaw_rate")),
                "damage": _num(vehicle.get("damage")),
            },
            "wheel": {"steer": _num(steer)},
            "pedals": {"throttle": _num(ego.get("throttle")), "brake": _num(ego.get("brake"))},
        }
        extra = {
            "lane_offset_m": lane_offset,
            "curvature_inv_m": curvature,
            "lead_dist_m": lead_dist,
            "lead_rel_speed_mps": lead_rel,
            "lead_speed_mps": lead_speed,
            "lead_ttc_s": _num(planner.get("ttc_lead")),
            "aeb_active": str(planner.get("aeb") or "off").lower() == "brake",
            **signals,
        }
        o, _ = extract_frame_observation(row, prev_obs=self.stream._prev, extra=extra)
        if lane_width is not None:
            o = replace(o, lane_width_m=lane_width)
        if dt is not None and (dt > MAX_GAP_S or dt < 0.0):
            o = replace(o, dt_s=None, a_lon_mps2=None, jerk_lon_mps3=None, steer_rate_per_s=None, damage_delta=None)
        event = self.stream.observe(o)
        if event is not None and self.display.update(event):
            self._pending = self.path is not None
            self._publish()

    def _track_signals(self, signs: Any, speed: float | None, dt: float | None) -> dict[str, Any]:
        """Carry detected signs past the bumper using ego motion; cameras lose them when passed."""
        tracked: dict[str, float] = {}
        if dt is not None and 0.0 < dt <= MAX_GAP_S and speed is not None:
            for kind, dist in self._signs.items():
                d = dist - speed * dt
                if d >= -10.0:
                    tracked[kind] = d
        nearest: dict[str, float] = {}
        green = False
        if isinstance(signs, (list, tuple)):
            for sign in signs:
                if not isinstance(sign, Mapping):
                    continue
                cls = str(sign.get("cls") or "")
                x, y = _num(sign.get("x")), _num(sign.get("y"))
                if x is None or y is None or abs(x) > 8.0:
                    continue
                if cls in ("stop_sign", "stop"):
                    kind = "stop"
                elif cls == "traffic_light" and sign.get("state") == "red":
                    kind = "red"
                else:
                    if cls == "traffic_light" and sign.get("state") == "green":
                        green = True
                    continue
                if kind not in nearest or abs(y) < abs(nearest[kind]):
                    nearest[kind] = y
        tracked.update(nearest)
        if green and "red" not in nearest:
            tracked.pop("red", None)
        self._signs = tracked
        out: dict[str, Any] = {}
        if "stop" in tracked:
            out["stop_sign_dist_m"] = tracked["stop"]
        if "red" in tracked:
            out["red_light_dist_m"] = tracked["red"]
            out["red_light_active"] = True
        return out

    def flush(self, timeout: float = 5.0) -> bool:
        return True if self._writer is None else self._writer.flush(timeout)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close({"active": False, "session": self.stream.session_id, "tag": None})


def _write_sidecar(path: Path, payload: Mapping[str, Any]) -> bool:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


class TagFileReader:
    """Read-only sidecar reader for the separate RL View process."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._key: tuple[int, int, int] | None = None
        self._tag: dict[str, Any] | None = None

    def read(self) -> dict[str, Any] | None:
        try:
            st = self.path.stat()
            key = (st.st_mtime_ns, st.st_ino, st.st_size)
            if key == self._key:
                return self._tag
            if st.st_size > 16384:
                self._tag = None
                return None
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("invalid tag file")
            tag = data.get("tag")
            self._tag = RLTagEvent.from_any(tag).to_dict() if data.get("active") is True and tag is not None else None
            self._key = key
        except FileNotFoundError:
            self._key = None
            self._tag = None
        except OSError:
            pass  # transient Windows sharing violation: keep the last tag
        except (ValueError, TypeError):
            self._key = None
            self._tag = None
        return self._tag


def timeline_tags(frames: Sequence[Any]) -> list[RLTagEvent | None]:
    """Precompute the sticky tag for each recorded RL View frame, independent of scrubbing."""
    out: list[RLTagEvent | None] = []
    current: RLTagEvent | None = None
    previous: str | None = None
    for pos, fr in enumerate(frames):
        labels = [lbl for lbl in fr.labels if lbl in TAXONOMY]
        label = _primary(labels) if labels else None
        good = getattr(fr, "good_label", None)
        if label is None and good in GOOD_LABELS and fr.severity == "good":
            label = good
        if label is not None and label != previous:
            severity = "good" if label in GOOD_LABELS else TAXONOMY[label].default_severity
            current = RLTagEvent(f"timeline:{pos}", label, severity, fr.timestamp_s)
        if label is not None:
            previous = label
        out.append(current)
    return out
