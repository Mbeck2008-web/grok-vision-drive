"""Send the per-tick whole-map signal request ahead of the vehicle poll; read its reply after the row is submitted.

Recorder only (training labels). This module is imported only by ``scripts/collect_scene_lanes.py``.
It is not imported by ``python/run_vision.py`` or ``python/control/*``. The live heartbeat, AEB and
engage path is ``run_vision.main``'s ``while True`` (``python/run_vision.py``), which calls
``actuate.heartbeat_fresh`` / ``may_drive`` / ``safe_command`` / ``latch_aeb_park_hold``. The
collector's ``collect_heartbeat.json`` (``RunStop.beat``, kind ``collect_heartbeat``) is a status
file for the recording job, not that live heartbeat. ``stepper.engage()`` pauses a stepped collect
(``python/collect/stepped.py``), it is not ``BotEngage``.

Main (``recorder_v4.append_signal_tick``) writes ``GetTrafficSignalMapNodes`` AFTER the row is
submitted and blocks one game frame for the reply. Here the request is written (BeamNGpy's ``_send``,
which does not wait) right before the vehicle poll, so the game answers it on the poll's own frame.
``settle`` takes the reply after that poll (normally already in BeamNGpy's buffer) with a bounded
wait; ``finish`` writes it with the same ``append_signal_row`` main uses, so ``signals.jsonl`` bytes
do not change on the normal path.

STAMP: the snapshot is sampled in the SAME game frame as the tick's vehicle poll / ego pose
(``ego.pc_before <= sig.pc_send <= ego.pc_after``, unchanged from Spec C). Non-stepped cameras are
read AFTER that wait (call site only; ``_poll_cameras`` internals untouched) so ``stream_raw`` sees
the same completed game frame (offset 0). Main / ``serial`` is two frames newer. Pinned by
``scripts/test_signals_prefetch.py`` (``check_h_light_flip_pairing``).

Bounded wait: BeamNGpy's ``PrefixedLengthSocket._recv_exactly`` reconnects on any ``socket.error``,
including ``socket.timeout`` (``beamngpy/connection/prefixed_length_socket.py``), so this does not
shorten the socket timeout. ``settle`` pops a reply already in ``received_messages`` / ``replies``,
or ``select``-waits up to ``TIMEOUT_WAIT_S`` (default 1 s) for the socket to become readable, then
``recv`` as today. If nothing is ready, the row is ``sig.mode == "timeout"``, an ``{t, err}`` signals
row is written, the request id is abandoned (late replies are dropped from the buffer, never retried),
and ``recv`` is not called. A freeze mid-message, after ``select`` said readable, is still BeamNGpy's
reconnect path; we do not set a socket timeout for that.
"""
from __future__ import annotations

import select
import time
from pathlib import Path
from typing import Any, Callable

from python.collect.recorder_v4 import append_signal_row, append_signal_tick

MSG_TYPE = "GetTrafficSignalMapNodes"  # beamngpy.api.beamng.traffic_signals.get_map_node_signals
REPLY_TYPE = "TrafficSignalMapNodes"
MODE_VEH_FRAME = "veh_frame"
MODE_SERIAL = "serial"
MODE_TIMEOUT = "timeout"  # bounded wait expired; signals row is {t, err}, no invented lamps
MODE_LEGACY = "legacy_after_submit"  # rows recorded before this change: sampled one game frame after the vehicle poll
TIMEOUT_WAIT_S = 1.0
_MAX_ABANDONED = 8
_KNOWN_MODES = (MODE_VEH_FRAME, MODE_SERIAL, MODE_TIMEOUT)


def row_signals_mode(row: Any) -> str:
    """How a state row's signal snapshot was fetched: ``veh_frame``, ``serial``, ``timeout``, or ``legacy_after_submit``."""
    sig = row.get("sig") if isinstance(row, dict) else None
    mode = sig.get("mode") if isinstance(sig, dict) else None
    return mode if mode in _KNOWN_MODES else MODE_LEGACY


def _raw_socket(conn: Any) -> Any:
    """The OS socket under a BeamNGpy ``Connection`` (``conn.skt`` is a ``PrefixedLengthSocket``)."""
    wrapped = getattr(conn, "skt", None)
    if wrapped is None:
        return None
    inner = getattr(wrapped, "skt", None)
    sock = inner if inner is not None else wrapped
    return sock if hasattr(sock, "fileno") else None



def _conn_and_rid(pending: Any) -> tuple[Any, Any]:
    """BeamNGpy ``Response`` uses ``connection`` / ``req_id``; the collect stub's ``_Resp`` uses ``conn`` / ``rid``."""
    conn = getattr(pending, "connection", None)
    if conn is None:
        conn = getattr(pending, "conn", None)
    rid = getattr(pending, "req_id", None)
    if rid is None:
        rid = getattr(pending, "rid", None)
    return conn, rid


class SignalsPrefetch:
    def __init__(
        self,
        enabled: bool = True,
        clock: Callable[[], float] = time.perf_counter,
        wait_s: float = TIMEOUT_WAIT_S,
    ) -> None:
        self.enabled = bool(enabled)
        self.clock = clock
        self.wait_s = float(wait_s)
        self.pending: Any = None
        self.pc_send: float | None = None
        self._abandoned: list[tuple[Any, Any]] = []
        self._settled = False
        self._mode = MODE_SERIAL
        self._result: tuple[Any, str | None] | None = None

    def send(self, bng: Any) -> bool:
        """Write the request without waiting. ``False`` (nothing sent) when off, unsupported or the write fails."""
        if self.pending is not None or self._settled:
            self.drain()
        self._collect_abandoned()
        self.pc_send = None
        self._settled = False
        self._mode = MODE_SERIAL
        self._result = None
        if not self.enabled:
            return False
        send = getattr(getattr(bng, "traffic_signals", None), "_send", None)
        if not callable(send):
            return False
        pc = self.clock()
        try:
            self.pending = send({"type": MSG_TYPE})
        except Exception:  # noqa: BLE001 — the row falls back to the serial call
            self.pending = None
            return False
        self.pc_send = pc
        return True

    def settle(self) -> str:
        """Bounded take of the pending reply, after the vehicle poll. Idempotent until ``finish``/``drain``."""
        if self._settled:
            return self._mode
        pending, self.pending = self.pending, None
        if pending is None:
            self._mode = MODE_SERIAL
            self._result = None
            self._settled = True
            return self._mode
        if not self._reply_ready(pending, self.wait_s):
            self._abandon(pending)
            self._mode = MODE_TIMEOUT
            self._result = (None, "get_map_node_signals failed: timed out")
            self._settled = True
            return self._mode
        raw, err = self._read(pending)
        self._collect_abandoned()
        self._mode = MODE_VEH_FRAME
        self._result = (raw, err)
        self._settled = True
        return self._mode

    def tag(self) -> dict[str, Any]:
        """The ``sig`` block of this tick's state row. Call ``settle`` after the vehicle poll first."""
        if not self._settled:
            if self.pending is not None and self.pc_send is not None:
                return {"mode": MODE_VEH_FRAME, "pc_send": round(float(self.pc_send), 6)}
            return {"mode": MODE_SERIAL}
        out: dict[str, Any] = {"mode": self._mode}
        if self.pc_send is not None and self._mode in (MODE_VEH_FRAME, MODE_TIMEOUT):
            out["pc_send"] = round(float(self.pc_send), 6)
        return out

    def finish(self, path: Path | str | None, bng: Any, t: Any, write: bool) -> str:
        """Write this tick's already-settled reply (or fall back). Returns what happened."""
        mode = self.settle()
        result, self._result = self._result, None
        self._settled = False
        self._mode = MODE_SERIAL
        if mode == MODE_SERIAL or result is None:
            if write and path is not None:
                append_signal_tick(path, bng, t)
                return MODE_SERIAL
            return "none"
        if not write or path is None:
            return "discarded"
        raw, err = result
        append_signal_row(path, t, raw, err)
        return mode

    def drain(self) -> None:
        """A request whose tick never reached its row (abort, respawn, warm-up): take or abandon its reply, do not write."""
        if self.pending is not None or self._settled:
            self.finish(None, None, None, False)

    def _reply_ready(self, pending: Any, wait_s: float) -> bool:
        """True when the reply is already buffered, or the socket becomes readable within ``wait_s``. Never sets a socket timeout."""
        conn, rid = _conn_and_rid(pending)
        if conn is None:
            return False
        for name in ("received_messages", "replies"):
            buf = getattr(conn, name, None)
            if isinstance(buf, dict) and rid in buf:
                return True
        # Unit-test ``_BufConn``: unread bytes live in ``inbox``, not on an OS socket.
        inbox = getattr(conn, "inbox", None)
        if isinstance(inbox, list):
            return any(isinstance(msg, dict) and msg.get("_id") == rid for msg in inbox)
        sock = _raw_socket(conn)
        if sock is None:
            return False
        try:
            readable, _, _ = select.select([sock], [], [], max(0.0, float(wait_s)))
        except (ValueError, OSError, TypeError):
            return False
        return bool(readable)

    def _read(self, pending: Any) -> tuple[Any, str | None]:
        """``read_map_node_signals`` for a request already sent: same ``(raw, err)``, same error text."""
        try:
            return pending.recv(REPLY_TYPE)["data"], None
        except Exception as exc:  # noqa: BLE001 — a live dump must not invent labels
            self._abandon(pending)
            return None, f"get_map_node_signals failed: {exc}"

    def _abandon(self, pending: Any) -> None:
        self._abandoned.append(_conn_and_rid(pending))
        del self._abandoned[:-_MAX_ABANDONED]
        self._collect_abandoned()

    def _collect_abandoned(self) -> None:
        """Drop late replies of abandoned requests from BeamNGpy's buffer (the ones that arrived by now)."""
        keep = []
        for conn, rid in self._abandoned:
            if rid is not None:
                for name in ("received_messages", "replies"):
                    buf = getattr(conn, name, None)
                    if isinstance(buf, dict):
                        buf.pop(rid, None)
            keep.append((conn, rid))
        self._abandoned = keep
