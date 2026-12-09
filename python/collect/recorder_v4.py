"""Labels v4 recorder extras: per-tick signals and traffic brake lights.

Training only. A missing signal API or a traffic Electrics attach that
cannot run is masked. Nothing here invents a lamp.

Lua-spawned ``gvd_traffic_*`` cars are scenetree objects
(``python/collect/spawn_mix.py``), not connected beamngpy Vehicles, so
``sensors.attach("electrics")`` may fail. The row then stores
``brake_lights: null`` and the reason is logged once. Connecting each
traffic vehicle via beamngpy, then attaching Electrics, is a follow-up
for after the IQU45 check shows the field stays null.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from python.collect.signal_labels import read_map_node_signals

SIGNALS_FILE = "signals.jsonl"

# One line per failure kind per process. A 2 Hz poll must not repeat it.
_ELECTRICS_LOGGED: set[str] = set()
_FOLLOWUP = (
    "Follow-up: connect each traffic vehicle via beamngpy, then attach Electrics."
)


def signal_tick_row(t: Any, raw: Any, err: str | None) -> dict[str, Any]:
    """One ``signals.jsonl`` row. An error is ``{t, err}`` and has no lamps."""
    if err:
        return {"t": t, "err": str(err)}
    return {"t": t, "signals": raw}


def append_signal_tick(path: Path | str, bng: Any, t: Any) -> None:
    """Append one signal payload. A missing API or a bad write does not raise."""
    try:
        raw, err = read_map_node_signals(bng)
        text = json.dumps(signal_tick_row(t, raw, err), sort_keys=True)
    except Exception as exc:  # noqa: BLE001 — the collect keeps going
        try:
            text = json.dumps({"err": f"signals tick failed: {exc}", "t": t}, sort_keys=True)
        except Exception:
            return
    try:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    except Exception:
        return


def _log_once(kind: str, detail: str) -> None:
    if kind in _ELECTRICS_LOGGED:
        return
    _ELECTRICS_LOGGED.add(kind)
    print(f"collect traffic electrics: {detail}", flush=True)


def _object_name(veh: Any, vid: str) -> str:
    for attr in ("name", "vid"):
        value = getattr(veh, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(vid)


def _beamngpy_136() -> bool:
    """Send-ahead only on BeamNGpy 1.36.x, the wire it was checked against (as the tick's ego poll)."""
    try:
        import beamngpy  # type: ignore

        version = getattr(beamngpy, "__version__", None)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(version, str) and re.fullmatch(r"1\.36(?:\.[0-9]+)?", version.strip()) is not None


def _send_player_id_ahead(bng: Any, api: Any) -> Any:
    """Write beamngpy's ``GetPlayerVehicleID`` request without waiting (``None`` if it cannot)."""
    # Version gate first: on any other BeamNGpy the private ``_send`` is not even looked up.
    if api is None or not _beamngpy_136() or not _pipeline_open():
        return None
    send = getattr(bng, "_send", None)
    if not callable(send):
        return None
    try:
        return send({"type": "GetPlayerVehicleID"})
    except Exception:  # noqa: BLE001
        return None


# Sent-ahead player-id requests whose reply was given up on: (connection, req_id).
# beamngpy 1.36 Connection.recv(req_id) returns only its own id and parks every other
# id in ``received_messages`` (connection.py:238-259), so a late reply is never handed
# to another read; it would just sit there. ``_sweep_abandoned`` pops those ids from
# that dict. Plain dict pops, no socket read, no wait, no timeout change.
# At the cap the lookup stops sending ahead (serial, as before this change) until
# the set drains below the cap. It drains two ways: the replies turn up and are swept,
# or a serial round trip succeeds and ``_reclaim_lost`` retires what is still missing
# (see there).
_ABANDONED: list[tuple[Any, int]] = []
_ABANDONED_MAX = 64
# Retired (reply never seen, presumed lost) ids. Still swept, so a reply that does turn
# up after all is dropped, not parked for good. Newest 64 only; frees the pipeline slots.
_RETIRED: list[tuple[Any, int]] = []


def _sweep_ids(entries: list[tuple[Any, int]]) -> None:
    keep: list[tuple[Any, int]] = []
    for conn, req_id in entries:
        buf = getattr(conn, "received_messages", None)
        if isinstance(buf, dict) and req_id in buf:
            buf.pop(req_id, None)
        elif isinstance(buf, dict):
            keep.append((conn, req_id))
    entries[:] = keep


def _sweep_abandoned() -> None:
    """Drop buffered replies of abandoned requests. Never touches the socket.

    BeamNGpy 1.36.x only: ``received_messages`` is that version's private buffer.
    """
    if not _beamngpy_136():
        return
    _sweep_ids(_ABANDONED)
    _sweep_ids(_RETIRED)


def _reclaim_lost() -> None:
    """A serial player-id round trip just succeeded: retire abandoned ids still unanswered.

    Every id in ``_ABANDONED`` was sent before that request. The socket and the game both
    keep order, so every reply that was coming came ahead of the one just read, and
    ``recv`` parked it (the sweep drops those). What is still missing is lost (a socket
    reconnect), so its slot is freed and the pipeline can send ahead again. The id moves
    to ``_RETIRED``, still swept, instead of being forgotten. No wait, no socket read.
    """
    if not _ABANDONED or not _beamngpy_136():
        return
    _sweep_abandoned()
    _RETIRED.extend(_ABANDONED)
    del _RETIRED[:-_ABANDONED_MAX]
    _ABANDONED.clear()


def _pipeline_open() -> bool:
    """Send ahead only while fewer than ``_ABANDONED_MAX`` replies are outstanding."""
    return len(_ABANDONED) < _ABANDONED_MAX


def _abandon(pending: Any) -> None:
    """Give up on a sent-ahead reply without reading it (no blocking recv). 1.36.x only."""
    if not _beamngpy_136():
        return
    conn = getattr(pending, "connection", None)
    req_id = getattr(pending, "req_id", None)
    if conn is None or req_id is None:
        return
    _ABANDONED.append((conn, req_id))
    _sweep_abandoned()


def _ask_player_id(api: Any) -> Any:
    ident = getattr(api, "get_player_vehicle_id", None) if api is not None else None
    return ident() if callable(ident) else None


def _reply_or_ask(pending: Any, ask: Any) -> Any:
    """The sent-ahead player id (``{id, vid}`` as beamngpy 1.36 returns), else ``ask()``.

    A wait that timed out (``OSError``) is not repeated: main waits once for the player id
    and so do we, so the reply is abandoned and the player is unknown (``None``, as when
    main's own ask fails). Any other failure came from a reply already read, with no wait,
    so the serial ``ask()`` is main's one wait.
    """
    if pending is None:
        return ask()
    try:
        resp = pending.recv("getPlayerVehicleID")
        return {"id": int(resp["id"]), "vid": resp["vid"]}
    except OSError:
        _abandon(pending)
        return None
    except Exception:  # noqa: BLE001
        return ask()


def _connected_by_name(bng: Any) -> dict[str, Any]:
    """Non-player beamngpy vehicles keyed by name. The player is never included."""
    api = getattr(bng, "vehicles", None)
    current: dict[str, Any] = {}
    # The player id is written before get_current waits, so the game answers both on
    # one frame (one GE round-trip, not two). Same request and reply as beamngpy 1.36
    # ``get_player_vehicle_id``; any failure falls back to that call.
    player_ahead = _send_player_id_ahead(bng, api)
    try:
        getter = getattr(api, "get_current", None) if api is not None else None
        # Names only. include_config would pull each vehicle's jbeam.
        cur = getter(include_config=False) if callable(getter) else None
        if isinstance(cur, dict):
            current = {str(key): value for key, value in cur.items() if value is not None}
    except Exception:
        # get_current may have raised because the sim stalled or the socket dropped, so
        # do not wait for the sent-ahead reply: mark it abandoned and drop it from the
        # buffer whenever it turns up (see _ABANDONED).
        _abandon(player_ahead)
        return {}
    player_ids: set[str] = set()
    player = None
    try:
        info = _reply_or_ask(player_ahead, lambda: _ask_player_id(api))
        if player_ahead is None and isinstance(info, dict):
            _reclaim_lost()  # a serial round trip worked: ids still missing were lost
        vid = info.get("vid") or info.get("name") if isinstance(info, dict) else info
        if vid:
            player_ids.add(str(vid))
            player = current.get(str(vid))
    except Exception:
        player = None
    found: dict[str, Any] = {}
    for vid, veh in current.items():
        if vid in player_ids or (player is not None and veh is player):
            continue
        found.setdefault(_object_name(veh, vid), veh)
    return found


def _try_attach(veh: Any) -> str | None:
    """``None`` when Electrics is attached. Otherwise a short reason.

    Do not use ``"electrics" in sensors``. beamngpy's Sensors implements
    ``__getitem__`` but not ``__contains__``, so membership iterates
    ``sensors[0]`` and raises ``KeyError: 0`` (IQU45 30 min bughunt,
    ``gvd_traffic_0``), and attach never runs.
    """
    sensors = getattr(veh, "sensors", None)
    attach = getattr(sensors, "attach", None) if sensors is not None else None
    if not callable(attach):
        return "no sensors.attach"
    try:
        sensors["electrics"]
        return None
    except (KeyError, TypeError):
        # KeyError: not attached. TypeError: not a mapping; still try attach.
        # (Do not use ``in``: that raises KeyError: 0 on beamngpy Sensors.)
        pass
    except Exception as exc:  # noqa: BLE001
        return f"electrics lookup failed: {type(exc).__name__}: {exc}"
    try:
        from beamngpy.sensors import Electrics  # type: ignore

        attach("electrics", Electrics())
    except Exception as exc:  # noqa: BLE001 — scenetree objects are not Vehicles
        return f"Electrics attach failed: {type(exc).__name__}: {exc}"
    return None


def _read_brake_lights(veh: Any) -> tuple[Any, str | None]:
    poll = getattr(veh, "poll_sensors", None)
    if callable(poll):
        try:
            poll()
        except Exception as exc:  # noqa: BLE001
            return None, f"electrics poll failed: {type(exc).__name__}: {exc}"
    sensors = getattr(veh, "sensors", None)
    try:
        el = sensors["electrics"] if sensors is not None else None
    except Exception as exc:  # noqa: BLE001
        return None, f"electrics read failed: {type(exc).__name__}: {exc}"
    data = getattr(el, "data", None)
    if not isinstance(data, dict):
        data = el if isinstance(el, dict) else None
    if not isinstance(data, dict):
        return None, "electrics data missing"
    if "brake_lights" in data:
        return data["brake_lights"], None
    if "brakelights" in data:
        return data["brakelights"], None
    return None, "brake_lights absent after Electrics attach"


def _brake_lights_for(name: str, handles: dict[str, Any]) -> Any:
    """This vehicle's lamp, or None when Electrics cannot be read. Never the ego lamp."""
    label = name or "(unnamed)"
    veh = handles.get(name)
    if veh is None:
        _log_once(
            "not_connected",
            f"no connected beamngpy vehicle for scenetree traffic ({label}); "
            f"brake_lights null. {_FOLLOWUP}",
        )
        return None
    try:
        why = _try_attach(veh)
        if why:
            _log_once(
                "attach",
                f"{why} for {label}; brake_lights null. {_FOLLOWUP}",
            )
            return None
        value, missing = _read_brake_lights(veh)
        if missing:
            _log_once("absent", f"{missing} for {label}; brake_lights null.")
            return None
        return value
    except Exception as exc:  # noqa: BLE001
        _log_once(
            "error",
            f"{type(exc).__name__}: {exc} for {label}; brake_lights null. {_FOLLOWUP}",
        )
        return None


def with_brake_lights(
    cars: list[dict[str, Any]] | None, bng: Any, stats: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Copy each traffic row and store that vehicle's ``brake_lights`` (or null).

    No traffic rows means no lamp to read, so the vehicle lookup (two GE round-trips
    every traffic read, IQU45 bench 2026-12-02: always ``[]``) is skipped. The
    output is the same ``[]`` either way. Each such skip adds 1 to
    ``stats["lamps_skipped"]`` when a ``stats`` dict is given (the recorder's
    ``ctl_reads``, printed and saved per run).
    """
    _sweep_abandoned()
    rows = [car for car in list(cars or []) if isinstance(car, dict)]
    if not rows:
        if isinstance(stats, dict):
            stats["lamps_skipped"] = int(stats.get("lamps_skipped") or 0) + 1
        return []
    try:
        handles = _connected_by_name(bng)
    except Exception:
        handles = {}
    # get_current may have parked a late abandoned reply; drop it now, not next call.
    _sweep_abandoned()
    out: list[dict[str, Any]] = []
    for car in rows:
        name = str(car.get("name") or "")
        # Every parsed field rides along (id, heading, dims from recorder v2).
        out.append({**car, "name": name, "brake_lights": _brake_lights_for(name, handles)})
    return out
