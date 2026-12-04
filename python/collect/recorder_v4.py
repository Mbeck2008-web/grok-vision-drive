"""Labels v4 recorder extras: per-tick signals and traffic brake lights.

Training only. A missing signal API or a traffic Electrics attach that
cannot run is masked. Nothing here invents a lamp.

Lua-spawned ``gvd_traffic_*`` cars are scenetree objects
(``python/collect/spawn_mix.py``), not connected beamngpy Vehicles, so
``sensors.attach("electrics")`` may fail. The row then stores
``brake_lights: null`` and the reason is logged once. Connecting each
traffic vehicle via beamngpy, then attaching Electrics, is a follow-up
for after the IQU45 check shows the field stays null.

Cost (``gvd/recorder-veh-fast``). The vehicle lookup behind the lamps is two
serial game-frame waits (``vehicles.get_current`` + ``get_player_vehicle_id``).
On main it ran on every 0.5 s traffic read, even with no cars, and on
beamngpy 1.36 every handle it returns is unconnected, so the lamp read that
follows raises ``Not connected`` before it sends anything. Now:

* no traffic rows: no lookup (0 waits);
* a car whose lamp cannot be read (no handle, unconnected handle, attach
  failure, no lamp key) is not asked again for ``LAMP_RETRY_S``; while every
  car is in that state there is no lookup at all;
* the name -> handle map is reused for ``HANDLE_TTL_S`` unless a car it does
  not know shows up or a read on a handle fails.

A lookup reply that never starts arriving is waited for at most
``LOOKUP_TIMEOUT_S`` (main waited the whole widened socket timeout, then
another ~10 s after beamngpy's reconnect, or forever on a socket without
one). For the lookup the engine socket's timeout is lowered to
``LOOKUP_TIMEOUT_S`` and beamngpy 1.36's swallow-and-reconnect on a recv
timeout is suppressed, so the first silent wait raises on the same socket
(no second TCP connection). A frame that had started arriving keeps
beamngpy's own reconnect (a half-read frame would desync the stream), with
the new socket also at ``LOOKUP_TIMEOUT_S``. Bounds (real beamngpy 1.36
Connection, loopback, ``scripts/test_recorder_veh_fast.py``): silent engine
<= ``LOOKUP_TIMEOUT_S`` per lookup; both replies late but each just inside
the limit < 2 x ``LOOKUP_TIMEOUT_S``; a half-sent frame then silence
<= 2 x ``LOOKUP_TIMEOUT_S`` for that wait. A peer that trickles a byte
every < ``LOOKUP_TIMEOUT_S`` is not bounded by any socket timeout. The live
socket's own timeout (the collector's widened 120 s) and beamngpy's
reconnect timeout are put back afterwards, on the socket beamngpy uses then.
A lookup that times out backs off (``LOOKUP_BACKOFF_S``, doubling per
timeout in a row, max ``LAMP_RETRY_S``); reads meanwhile write null lamps and
blame no car. A lookup that fails at once (disconnect) costs no wait and is
simply tried again on the next read, so a reconnect gets lamps back at once.

Lamp values are never cached. A value is only written by the call that read
it, and ``brake_lights_t`` is that car's own sim time from the same sensor
poll (beamngpy's State ``time``, read in one request with Electrics), i.e.
the frame the lamp came from, which can be later than the row's ego.sim_t.
A lamp not read in this call is ``brake_lights: null`` and
``brake_lights_t: null``, never the last value. A lamp read from a handle
that reports no sim time keeps its value with ``brake_lights_t: null``
(unstamped, as every lamp was on main).
"""
from __future__ import annotations

import json
import socket
import sys
import time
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


def _connected_by_name(bng: Any, strict: bool = False) -> dict[str, Any]:
    """Non-player beamngpy vehicles keyed by name. The player is never included.

    ``strict`` re-raises a failed or timed-out ``get_current`` /
    ``get_player_vehicle_id`` (the caller backs off) instead of masking it.
    """
    api = getattr(bng, "vehicles", None)
    current: dict[str, Any] = {}
    try:
        getter = getattr(api, "get_current", None) if api is not None else None
        # Names only. include_config would pull each vehicle's jbeam.
        cur = getter(include_config=False) if callable(getter) else None
        if isinstance(cur, dict):
            current = {str(key): value for key, value in cur.items() if value is not None}
    except Exception:
        if strict:
            raise
        return {}
    player_ids: set[str] = set()
    player = None
    try:
        ident = getattr(api, "get_player_vehicle_id", None) if api is not None else None
        info = ident() if callable(ident) else None
        vid = info.get("vid") or info.get("name") if isinstance(info, dict) else info
        if vid:
            player_ids.add(str(vid))
            player = current.get(str(vid))
    except (OSError, TimeoutError, socket.timeout):
        if strict:
            raise  # a lost reply: do not trust (or block on) this socket again soon
        player = None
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


# A car whose lamp cannot be read is asked again after this long (s).
LAMP_RETRY_S = 30.0
# The name -> handle map from one lookup is reused this long (s).
HANDLE_TTL_S = 5.0
# Longest wait for one lookup reply (s).
LOOKUP_TIMEOUT_S = 2.0
# After a failed lookup, wait this long before the next one; doubles per failure in a
# row, capped at LAMP_RETRY_S. A session that comes back gets its lamps within seconds.
LOOKUP_BACKOFF_S = 2.5

# Run totals for the collector's end-of-run ``collect lamp_reads`` line.
LAMP_STATS: dict[str, int] = {
    "calls": 0, "lookups": 0, "lookup_fail": 0, "car_reads": 0,
    "skipped_empty": 0, "skipped_unreadable": 0, "skipped_lookup_down": 0,
}


class _LampCache:
    """Per-``bng`` lookup state. A new ``bng`` (a reconnect, another test) starts empty."""

    def __init__(self, bng: Any) -> None:
        self.bng = bng
        self.handles: dict[str, Any] | None = None
        self.handles_at = 0.0
        self.lookup_down_until = float("-inf")
        self.lookup_fails = 0  # failed lookups in a row
        self.unreadable: dict[str, float] = {}  # name -> monotonic time to ask again


_CACHE: list[_LampCache] = []


def _cache_for(bng: Any) -> _LampCache:
    if _CACHE and _CACHE[0].bng is bng:
        return _CACHE[0]
    _CACHE[:] = [_LampCache(bng)]
    return _CACHE[0]


def reset_lamp_cache() -> None:
    """Forget every cached handle and unreadable car (tests; a new clip)."""
    _CACHE.clear()


def _engine_socket(bng: Any) -> Any:
    """The engine connection's OS socket (beamngpy 1.36: ``bng.connection.skt.skt``), or None."""
    conn = getattr(bng, "connection", None)
    wrapped = getattr(conn, "skt", None) if conn is not None else None
    sock = getattr(wrapped, "skt", wrapped)
    if callable(getattr(sock, "settimeout", None)) and callable(getattr(sock, "gettimeout", None)):
        return sock
    return None


def _quiet_timeout_guard(wrapped: Any) -> Any:
    """Make beamngpy 1.36's ``PrefixedLengthSocket`` raise a quiet recv timeout.

    ``_recv_exactly`` catches ``socket.error`` (``socket.timeout`` included),
    calls ``reconnect()`` and recv's again on a new socket with the
    Connection's constructor timeout (10 s by default), so the first timeout
    never reached the caller. While installed, a timeout with no byte of the
    current frame received raises ``TimeoutError`` on the same socket instead.
    A frame that had started (header partly or fully read) still goes through
    beamngpy's own reconnect: dropping its tail would desync the stream.

    Returns an undo callable, or None when ``wrapped`` is not shaped like 1.36
    (nothing is patched then). Only instance attributes are set; undo removes them.
    """
    cls_attrs = ("_recv_exactly", "reconnect", "recv_buffer", "HEADER_BYTES")
    if wrapped is None or not all(hasattr(wrapped, name) for name in cls_attrs):
        return None
    own = vars(wrapped) if hasattr(wrapped, "__dict__") else None
    if own is None or "_recv_exactly" in own or "reconnect" in own:
        return None  # already patched (or not a plain object): leave it alone
    orig_exact = wrapped._recv_exactly
    orig_reconnect = wrapped.reconnect
    state = {"header_next": True, "in_header": False}

    def recv_exactly(length: int) -> bytes:
        # beamngpy's recv() reads one frame as two calls: header, then body.
        state["in_header"] = state["header_next"]
        state["header_next"] = not state["header_next"]
        try:
            return orig_exact(length)
        except BaseException:
            state["header_next"] = True  # the frame is abandoned
            raise

    def reconnect() -> None:
        exc = sys.exc_info()[1]
        quiet = (
            isinstance(exc, TimeoutError)  # socket.timeout is TimeoutError (3.10+)
            and state["in_header"]
            and not wrapped.recv_buffer  # no byte of this frame arrived
        )
        if quiet:
            raise TimeoutError(f"no engine reply within {LOOKUP_TIMEOUT_S:g} s") from exc
        orig_reconnect()

    wrapped._recv_exactly = recv_exactly
    wrapped.reconnect = reconnect

    def undo() -> None:
        for name in ("_recv_exactly", "reconnect"):
            vars(wrapped).pop(name, None)

    return undo


def _bounded_lookup(bng: Any) -> dict[str, Any]:
    """``_connected_by_name`` with a silent reply wait capped at ``LOOKUP_TIMEOUT_S``.

    Raises on a timeout (or any lookup failure) so the caller can back off.
    The engine socket's timeout is lowered for the lookup and beamngpy's
    swallow-and-reconnect on a quiet recv timeout is suppressed
    (``_quiet_timeout_guard``), so a lookup against an engine that stops
    replying raises after ``LOOKUP_TIMEOUT_S`` on the same socket. Measured on
    real beamngpy 1.36 (loopback): see the module docstring for the bounds.
    Afterwards, even on a raise, the socket timeout is put back on the socket
    beamngpy is using then (it may have replaced the old one on the
    half-frame reconnect path), and beamngpy's reconnect timeout is restored.
    """
    sock = _engine_socket(bng)
    conn = getattr(bng, "connection", None)
    wrapped = getattr(conn, "skt", None) if conn is not None else None
    old: Any = None
    undo = None
    wrapped_timeout: Any = None
    if sock is not None:
        try:
            old = sock.gettimeout()
            if old is None or old > LOOKUP_TIMEOUT_S:
                sock.settimeout(LOOKUP_TIMEOUT_S)
            else:
                sock = None  # already at least as tight: leave it alone
        except Exception:  # noqa: BLE001
            sock = None
    if sock is not None and wrapped is not None and wrapped is not sock:
        undo = _quiet_timeout_guard(wrapped)
        if undo is not None:
            # A half-frame reconnect makes its new socket with this: keep that one bounded too.
            wrapped_timeout = wrapped.timeout if hasattr(wrapped, "timeout") else None
            try:
                wrapped.timeout = LOOKUP_TIMEOUT_S
            except Exception:  # noqa: BLE001
                pass
    try:
        return _connected_by_name(bng, strict=True)
    finally:
        if undo is not None:
            undo()
            try:
                wrapped.timeout = wrapped_timeout
            except Exception:  # noqa: BLE001
                pass
        if sock is not None:
            live = _engine_socket(bng)
            for target in (live, sock) if live is not sock else (sock,):
                if target is None:
                    continue
                try:
                    target.settimeout(old)
                except Exception:  # noqa: BLE001
                    pass
            if live is not None and live is not sock:
                try:
                    sock.close()  # orphaned by beamngpy's reconnect, which never closes it
                except Exception:  # noqa: BLE001
                    pass


def _is_unconnected(veh: Any) -> bool:
    """True only when the handle says so. beamngpy 1.36 ``get_current`` handles do."""
    probe = getattr(veh, "is_connected", None)
    if not callable(probe):
        return False
    try:
        return probe() is False
    except Exception:  # noqa: BLE001
        return False


def _own_sim_t(veh: Any) -> float | None:
    """The car's sim time from the poll that just read its lamp (State ``time``), or None."""
    try:
        state = getattr(veh, "state", None)
        value = state.get("time") if isinstance(state, dict) else None
        if isinstance(value, bool) or value is None:
            return None
        out = float(value)
        return out if out == out else None
    except Exception:  # noqa: BLE001
        return None


def _read_lamp(name: str, handles: dict[str, Any]) -> tuple[Any, bool, float | None, str | None]:
    """``(value, read, sim_t, why)`` for one car. ``read`` is True only for a lamp read now.

    ``why`` is ``"unreadable"`` when asking again soon cannot help (no handle,
    unconnected handle, attach failure, lamp key absent), ``"not_connected"``
    when a handle that said it was connected raised "Not connected" (stale after a
    reconnect, or never connected), and ``"failed"`` when the read raised on a
    handle that may work next time.
    """
    label = name or "(unnamed)"
    veh = handles.get(name)
    if veh is None:
        _log_once(
            "not_connected",
            f"no connected beamngpy vehicle for scenetree traffic ({label}); "
            f"brake_lights null. {_FOLLOWUP}",
        )
        return None, False, None, "unreadable"
    if _is_unconnected(veh):
        # beamngpy raises "Not connected to the vehicle!" before it sends anything.
        _log_once(
            "unconnected",
            f"beamngpy handle for {label} is not connected (Not connected to the vehicle); "
            f"brake_lights null, asked again every {LAMP_RETRY_S:.0f} s. {_FOLLOWUP}",
        )
        return None, False, None, "unreadable"
    try:
        why = _try_attach(veh)
        if why:
            _log_once(
                "attach",
                f"{why} for {label}; brake_lights null. {_FOLLOWUP}",
            )
            return None, False, None, "unreadable"
        LAMP_STATS["car_reads"] += 1
        value, missing = _read_brake_lights(veh)
        if missing:
            _log_once("absent", f"{missing} for {label}; brake_lights null.")
            if "Not connected" in missing:
                return None, False, None, "not_connected"
            return None, False, None, "unreadable" if "brake_lights absent" in missing else "failed"
        return value, True, _own_sim_t(veh), None
    except Exception as exc:  # noqa: BLE001
        _log_once(
            "error",
            f"{type(exc).__name__}: {exc} for {label}; brake_lights null. {_FOLLOWUP}",
        )
        return None, False, None, "failed"


def _brake_lights_for(name: str, handles: dict[str, Any]) -> Any:
    """This vehicle's lamp, or None when Electrics cannot be read. Never the ego lamp."""
    return _read_lamp(name, handles)[0]


def with_brake_lights(
    cars: list[dict[str, Any]] | None, bng: Any, now: float | None = None,
) -> list[dict[str, Any]]:
    """Copy each traffic row and store that vehicle's ``brake_lights`` (or null).

    ``brake_lights_t`` is the car's own sim time of the poll that read the lamp
    in this call, otherwise null. ``now`` is the monotonic clock for the retry
    and handle timers (tests pass a fake one).
    """
    LAMP_STATS["calls"] += 1
    rows = [car for car in list(cars or []) if isinstance(car, dict)]
    if not rows:
        LAMP_STATS["skipped_empty"] += 1
        return []
    clock = time.monotonic() if now is None else float(now)
    cache = _cache_for(bng)
    names = [str(car.get("name") or "") for car in rows]
    due = {name for name in names if clock >= cache.unreadable.get(name, clock)}

    def lookup() -> bool:
        """One bounded lookup into the cache. False (and maybe a backoff) when it fails."""
        LAMP_STATS["lookups"] += 1
        try:
            cache.handles = _bounded_lookup(bng)
            cache.handles_at = clock
            cache.lookup_fails = 0
            return True
        except Exception as exc:  # noqa: BLE001 — timeout, disconnect, bad reply
            LAMP_STATS["lookup_fail"] += 1
            cache.handles = None
            if isinstance(exc, TimeoutError):  # socket.timeout too: a wait was paid
                cache.lookup_fails += 1
                backoff = min(LAMP_RETRY_S, LOOKUP_BACKOFF_S * 2 ** (cache.lookup_fails - 1))
                cache.lookup_down_until = clock + backoff
            # Any other failure raised without waiting (disconnect, bad reply): it costs
            # no frame, so the next read simply looks up again (a reconnect recovers).
            _log_once(
                "lookup",
                f"vehicle lookup failed ({type(exc).__name__}: {exc}); brake_lights null, "
                f"lookup retried after {LOOKUP_BACKOFF_S:g} s (doubling, max {LAMP_RETRY_S:.0f} s).",
            )
            return False

    fresh = False  # cache.handles come from a lookup made in this call
    if not due:
        LAMP_STATS["skipped_unreadable"] += 1
    elif clock < cache.lookup_down_until and cache.handles is None:
        LAMP_STATS["skipped_lookup_down"] += 1
        due = set()  # the last lookup timed out: no lamp reads, and no car is blamed
    elif (
        cache.handles is None
        or clock - cache.handles_at >= HANDLE_TTL_S
        or any(name not in cache.handles for name in due)
    ):
        fresh = lookup()
        if not fresh:
            due = set()  # no car is blamed for a failed lookup
    results: dict[str, tuple[Any, bool, float | None, str | None]] = {}
    handles = cache.handles or {}  # one map for every car of this call
    stale: list[str] = []
    for name in names:
        if name in due and name not in results:
            results[name] = _read_lamp(name, handles)
            if results[name][3] == "not_connected" and not fresh:
                stale.append(name)
    if stale:
        # Cached handles that say "Not connected" went stale (a GE reconnect): one fresh
        # lookup now, and those cars once more on the new handles.
        if lookup():
            fresh, handles = True, cache.handles or {}
            for name in stale:
                results[name] = _read_lamp(name, handles)
        else:
            for name in stale:
                results[name] = (None, False, None, None)
    refresh = False
    for name, (_value, _read, _t, why) in results.items():
        if why == "not_connected":
            # Only left on a handle from this call's own lookup (stale ones were looked
            # up again above): it cannot be read. Back off.
            why = "unreadable"
        if why == "unreadable":
            cache.unreadable[name] = clock + LAMP_RETRY_S
        else:
            cache.unreadable.pop(name, None)
            refresh = refresh or why == "failed"
    if refresh:
        cache.handles = None  # look the handles up again next read
    out: list[dict[str, Any]] = []
    for car, name in zip(rows, names):
        value, read, sim_t, _why = results.get(name, (None, False, None, None))
        # Every parsed field rides along (id, heading, dims from recorder v2).
        out.append({
            **car, "name": name, "brake_lights": value if read else None,
            "brake_lights_t": sim_t if read else None,
        })
    return out
