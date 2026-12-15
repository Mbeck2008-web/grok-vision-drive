"""Train-only sign and lamp labels from beamngpy traffic_signals.

Nothing here is drawn or sent to the planner. Missing APIs and unknown
lamps stay masked; they are never filled in.
"""
from __future__ import annotations

import math
import re
from typing import Any

from python.debug.gt_geom import ego_ground_z, same_deck

SIGN_CLASSES = ("stop_sign", "yield", "traffic_light", "speed_limit")
LAMP_STATES = ("unknown", "red", "yellow", "green")

_CLASS_ALIASES = {
    "stop": "stop_sign",
    "stop_sign": "stop_sign",
    "yield": "yield",
    "yield_sign": "yield",
    "light": "traffic_light",
    "trafficlight": "traffic_light",
    "traffic_light": "traffic_light",
    "speed": "speed_limit",
    "speed_sign": "speed_limit",
    "speed_limit": "speed_limit",
}
_LAMP_ALIASES = {
    "unknown": "unknown",
    "red": "red",
    "yellow": "yellow",
    "amber": "yellow",
    "green": "green",
    "r": "red",
    "y": "yellow",
    "g": "green",
}


def _norm_cls(raw: Any) -> str | None:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    direct = _CLASS_ALIASES.get(key)
    if direct is not None:
        return direct
    # Instance names like "trafficLight 1", "trafficLight1", "stop 2".
    stripped = re.sub(r"[\s_]*\d+$", "", key).strip("_")
    return _CLASS_ALIASES.get(stripped)


def _norm_lamp(raw: Any, *, cls: str) -> str:
    if cls != "traffic_light":
        return "unknown"
    key = str(raw or "").strip().lower()
    return _LAMP_ALIASES.get(key, "unknown")


def read_map_node_signals(bng: Any) -> tuple[Any, str | None]:
    """Call ``traffic_signals.get_map_node_signals`` if it exists."""
    api = getattr(bng, "traffic_signals", None)
    if api is None:
        return None, "missing traffic_signals"
    fn = getattr(api, "get_map_node_signals", None)
    if fn is None or not callable(fn):
        return None, "missing get_map_node_signals"
    try:
        return fn(), None
    except Exception as exc:  # noqa: BLE001 — a live dump must not invent labels
        return None, f"get_map_node_signals failed: {exc}"


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        if value.get("x") is None or value.get("y") is None:
            return None
        return float(value["x"]), float(value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2 and value[0] is not None and value[1] is not None:
        return float(value[0]), float(value[1])
    return None


# Steepest grade between the car and a signal off its grade line. Drivable nav
# grade p99 is 24.8% on wcusa but 53.6% on east_coast_usa (notes/zgate/
# deck_spacing.json), and clip_000 "stop 148" sits 13.7 m up a hill 46 m
# behind the car: 0.25 dropped it, 0.35 and 0.5 keep every clip_000 signal
# (notes/deckassign2/signal_effect.log). 0.5 covers the east-coast p99.
SIGNAL_GRADE_MAX = 0.5
# Caps on that allowance (audit G1: with the grade alone 182/182 real signals within
# 120 m stayed, 83 of them > 3 m off). Off the car's grade line a signal stays only
# within SIGNAL_RANGE_M in plan and SIGNAL_DZ_MAX of the reference: 6.0 m = two
# 3.0 m deck spacings. clip_000 stop 148 seen from its own 26% hill (f55-f79,
# <= 33 m) is at most 4.61 m off; stop 115 on the overpass over stacked_under
# 890836_6 is 8.35 m off at 30 m (notes/audit/sig_dist.py). 100 m is 2.5x the
# stop_events window (40 m), past a 110 km/h stop at 0.5 g (95 m).
SIGNAL_DZ_MAX = 6.0
SIGNAL_RANGE_M = 100.0


def _z(value: Any) -> float | None:
    """Finite z of a ``pos`` / ``dir`` dict or list, else None."""
    raw = value.get("z") if isinstance(value, dict) else value[2] if isinstance(value, (list, tuple)) and len(value) >= 3 else None
    if raw is None or isinstance(raw, bool):
        return None
    try:
        z = float(raw)
    except (TypeError, ValueError):
        return None
    return z if math.isfinite(z) else None


def on_ego_deck(sig_pos: Any, ego_pos: Any, ego_dir: Any) -> bool:
    """False for a signal on another deck than the car.

    Signal ``pos.z`` sits on its road: |z - nav| <= 0.91 m for all 331 wcusa
    signals with nav within 15 m (Historian, notes/zgate/signal_z.json). It is
    compared (``gt_geom.same_deck``) with the car's ground
    (``gt_geom.ego_ground_z``) carried along the car's own grade line (the
    pitch of ``ego_dir``) to the signal's station, plus SIGNAL_GRADE_MAX per
    plan metre, so a light up the ramp the car is on stays and the light on
    the road 10.5 m over the clip015 tunnel is dropped (at every distance:
    within 21 m by the grade allowance, past it by SIGNAL_DZ_MAX). Off the
    grade line a signal also needs to be within SIGNAL_RANGE_M in plan and
    SIGNAL_DZ_MAX of the reference. Signal z, ego z or a usable direction
    missing / NaN: kept (2-D, as before).
    """
    ez, sz = _z(ego_pos), _z(sig_pos)
    sxy, exy, dxy = _xy(sig_pos), _xy(ego_pos), _xy(ego_dir)
    if ez is None or sz is None or sxy is None or exy is None:
        return True
    grade = 0.0
    dz = _z(ego_dir)
    if dxy is not None and dz is not None and math.hypot(*dxy) > 1e-6:
        grade = dz / math.hypot(*dxy)
    ahead = 0.0
    if dxy is not None and math.hypot(*dxy) > 1e-6:
        n = math.hypot(*dxy)
        ahead = ((sxy[0] - exy[0]) * dxy[0] + (sxy[1] - exy[1]) * dxy[1]) / n
    line = ego_ground_z(ez) + grade * ahead
    if same_deck(sz, line):
        return True
    # Off the car's grade line: still its deck when a road from the car could
    # climb or drop that far by then (terrain, a cross street up the hill:
    # 888 of the 914 drops within 100 m on clip_000 without this). A deck
    # stacked over or under the car stays out to spacing / SIGNAL_GRADE_MAX
    # in plan: 6 m for a 3.0 m garage level, 21 m for the 10.5 m tunnel roof.
    plan = math.hypot(sxy[0] - exy[0], sxy[1] - exy[1])
    # Either reference: the grade line, or the flat ground (the car pitched on a
    # 26% slope at spawn put clip_000 "stop 148", 18 m back up its own hill,
    # 2.7-3.5 m over the ground but 4.4+ m off the line).
    if plan > SIGNAL_RANGE_M:
        return False
    return min(abs(sz - line), abs(sz - ego_ground_z(ez))) < min(SIGNAL_GRADE_MAX * plan, SIGNAL_DZ_MAX)


def world_to_ego(
    world_xy: tuple[float, float],
    ego_pos: Any,
    ego_dir: Any,
) -> tuple[float, float] | None:
    """Vehicle frame: x right, y forward. Same basis as painted_lanes."""
    pos = _xy(ego_pos)
    direction = _xy(ego_dir)
    if pos is None or direction is None:
        return None
    fx, fy = direction
    norm = math.hypot(fx, fy)
    if norm < 1e-6:
        return None
    fx, fy = fx / norm, fy / norm
    rx, ry = fy, -fx
    dx, dy = world_xy[0] - pos[0], world_xy[1] - pos[1]
    return dx * rx + dy * ry, dx * fx + dy * fy


def _looks_like_entry(item: Any) -> bool:
    return isinstance(item, dict) and any(
        key in item
        for key in ("instance", "name", "cls", "class", "type", "pos", "position", "state", "action")
    )


def _recognized_item(item: Any) -> bool:
    if _looks_like_entry(item):
        return True
    if isinstance(item, dict):
        return all(_recognized_item(value) for value in item.values())
    if isinstance(item, (list, tuple)):
        return all(_recognized_item(value) for value in item)
    return False


def recognized_payload(raw: Any) -> bool:
    """True for an empty or documented traffic_signals dump, else False."""
    if raw is None:
        return True
    if isinstance(raw, (list, tuple)):
        return len(raw) == 0 or all(_recognized_item(item) for item in raw)
    if isinstance(raw, dict):
        return len(raw) == 0 or _recognized_item(raw)
    return False


def _as_signal_list(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        if any(k in raw for k in ("pos", "position", "cls", "name", "type")):
            return [raw]
        out: list[Any] = []
        for value in raw.values():
            out.extend(_as_signal_list(value))
        return out
    if isinstance(raw, (list, tuple)):
        out = []
        for item in raw:
            out.extend(_as_signal_list(item))
        return out
    return []


def sign_id(cls: str, world_xy: tuple[float, float]) -> str:
    """``<cls>@<x>,<y>`` from the world position (0.1 m grid): the same sign has the same id on every tick."""
    # ``+ 0.0`` turns a rounded -0.0 into 0.0: -0.04 and 0.04 are the same place, so the same id
    return f"{cls}@{round(float(world_xy[0]), 1) + 0.0:.1f},{round(float(world_xy[1]), 1) + 0.0:.1f}"


def labels_from_signals(raw: Any, ego_pos: Any, ego_dir: Any) -> list[dict[str, Any]]:
    """Ego-frame signs on the car's deck (``on_ego_deck``). Unknown class or pose is dropped, not guessed."""
    out: list[dict[str, Any]] = []
    for item in _as_signal_list(raw):
        if not isinstance(item, dict):
            continue
        cls = _norm_cls(
            item.get("cls")
            or item.get("class")
            or item.get("instance")
            or item.get("name")
            or item.get("type")
        )
        if cls is None or cls not in SIGN_CLASSES:
            continue
        raw_pos = item.get("pos") or item.get("position") or item.get("xyz")
        pos = _xy(raw_pos)
        if pos is None or not on_ego_deck(raw_pos, ego_pos, ego_dir):
            continue
        ego = world_to_ego(pos, ego_pos, ego_dir)
        if ego is None:
            continue
        out.append(
            {
                # Stable across ticks: the world position, not the ego-frame one. Stage 2b scores one event
                # per id (python/train/stop_events.py); a sign without an id cannot be tracked.
                "id": sign_id(cls, pos),
                "cls": cls,
                "x": float(ego[0]),
                "y": float(ego[1]),
                "state": _norm_lamp(item.get("state") or item.get("lamp") or item.get("signal"), cls=cls),
                "src": "traffic_signals",
            }
        )
    out.sort(key=lambda row: (row["y"], row["x"], row["cls"]))
    return out


def sidecar_row(
    *,
    t: Any,
    raw: Any,
    err: str | None,
    ego_pos: Any,
    ego_dir: Any,
) -> dict[str, Any]:
    if err:
        return {"err": str(err), "t": t}
    if not recognized_payload(raw):
        return {"err": "unrecognized traffic_signals payload", "t": t}
    return {"t": t, "signs": labels_from_signals(raw, ego_pos, ego_dir)}


def _tkey(stamp: Any) -> str:
    try:
        return f"{float(stamp):.4f}"
    except (TypeError, ValueError):
        return str(stamp)


def signal_payload(row: Any) -> tuple[Any, str | None]:
    """Split one ``signals.jsonl`` object into ``(raw, err)``.

    ``{t, err}`` is a missing API. ``{t, signals: payload}`` (or ``raw``) is a
    real dump. A row with neither is missing, not an empty network.
    """
    if not isinstance(row, dict):
        return None, "unrecognized traffic_signals payload"
    err = row.get("err")
    if err:
        return None, str(err)
    if "signals" in row:
        return row.get("signals"), None
    if "raw" in row:
        return row.get("raw"), None
    extra = {key: value for key, value in row.items() if key != "t"}
    if not extra:
        return None, "missing signals"
    return extra, None


def signs_for_state(state_row: Any, signal_row: Any) -> dict[str, Any]:
    """One ``signs.jsonl`` object. Missing data is an ``err`` row, never a lamp."""
    t = state_row.get("t") if isinstance(state_row, dict) else None
    if signal_row is None:
        return {"err": "missing signals", "t": t}
    raw, err = signal_payload(signal_row)
    if err:
        return {"err": err, "t": t}
    ego_pos = state_row.get("pos") if isinstance(state_row, dict) else None
    ego_dir = None
    if isinstance(state_row, dict):
        ego_dir = state_row.get("dir") if state_row.get("dir") is not None else state_row.get("direction")
    if _xy(ego_pos) is None or _xy(ego_dir) is None:
        return {"err": "missing ego pose", "t": t}
    return sidecar_row(t=t, raw=raw, err=None, ego_pos=ego_pos, ego_dir=ego_dir)


def label_signs(state_rows: Any, signal_rows: Any) -> list[dict[str, Any]]:
    """Join per-tick ``signals.jsonl`` onto ``state.jsonl`` by ``t``.

    The first signal row for a timestamp wins. A state row with no partner
    is masked. This does not stamp one dump onto every tick.
    """
    index: dict[str, Any] = {}
    for row in signal_rows or []:
        if isinstance(row, dict) and "t" in row:
            index.setdefault(_tkey(row.get("t")), row)
    out: list[dict[str, Any]] = []
    for state in state_rows or []:
        key = _tkey(state.get("t") if isinstance(state, dict) else None)
        out.append(signs_for_state(state, index.get(key)))
    return out
