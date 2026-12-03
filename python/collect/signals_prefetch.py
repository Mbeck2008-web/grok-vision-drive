"""Send the per-tick whole-map signal request ahead of the vehicle poll; read its reply after the row is submitted.

Recorder only (training labels). Main (``recorder_v4.append_signal_tick``) writes ``GetTrafficSignalMapNodes``
AFTER the row is submitted and blocks one game frame for the reply: ``signals_s``, ~25.8 ms of ``other_s`` at 8
cameras on IQU45. Here the request is written (BeamNGpy's ``_send``, which does not wait) right before the
vehicle poll, so the game answers it on the poll's own frame, exactly as the control probe and the traffic read
already ride it (``collect_scene_lanes._read_vehicle_ctl``). The reply is read at the old place, then written by
the same ``append_signal_row`` main uses, so ``signals.jsonl`` bytes do not change.

One thread, one connection, send first and ``recv`` later. BeamNGpy matches replies by request id and buffers
the ones it is not waiting for, so the reply may arrive in any order relative to the probe, traffic and poll.
Used only where the control pipeline is (BeamNGpy 1.36.x, ``collect_scene_lanes._beamngpy_pipeline_ok``);
anywhere else, or if the send fails, the row falls back to ``append_signal_tick`` at the old place.

STAMP (what moves, stated; pinned by ``scripts/test_signals_prefetch.py``): the snapshot is sampled in the
SAME game frame as the tick's vehicle poll / ego pose (``ego.pc_before <= sig.pc_send <= ego.pc_after``), where main
sampled it one frame LATER, after the submit. Row ``t`` (the ``signs.jsonl`` join key), the camera stamps
(``cams.*.cap_*``, set in the untouched poll block) and the payload are unchanged. Each new row carries
``sig = {"mode": "veh_frame", "pc_send": <perf_counter>}`` (``mode`` ``"serial"`` when it fell back);
rows without ``sig`` were recorded before this change (``row_signals_mode``).

Failure: an error reply or a socket timeout writes the same ``{t, err}`` row main writes, never retries (one
request per row) and never waits a second time. BeamNGpy keeps a late reply for an abandoned request id; it is dropped
from its buffer on the next tick, and a new request has a new id, so it cannot be taken for the next reply.
A timeout itself is BeamNGpy's (``socket_timeout``): this waits where main waited, once per tick.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from python.collect.recorder_v4 import append_signal_row, append_signal_tick

MSG_TYPE = "GetTrafficSignalMapNodes"  # beamngpy.api.beamng.traffic_signals.get_map_node_signals
REPLY_TYPE = "TrafficSignalMapNodes"
MODE_VEH_FRAME = "veh_frame"
MODE_SERIAL = "serial"
MODE_LEGACY = "legacy_after_submit"  # rows recorded before this change: sampled one game frame after the vehicle poll
_MAX_ABANDONED = 8


def row_signals_mode(row: Any) -> str:
    """How a state row's signal snapshot was fetched: ``veh_frame``, ``serial``, or ``legacy_after_submit`` (no ``sig``)."""
    sig = row.get("sig") if isinstance(row, dict) else None
    mode = sig.get("mode") if isinstance(sig, dict) else None
    return mode if mode in (MODE_VEH_FRAME, MODE_SERIAL) else MODE_LEGACY


class SignalsPrefetch:
    def __init__(self, enabled: bool = True, clock: Callable[[], float] = time.perf_counter) -> None:
        self.enabled = bool(enabled)
        self.clock = clock
        self.pending: Any = None
        self.pc_send: float | None = None
        self._abandoned: list[tuple[Any, Any]] = []

    # -- before the vehicle poll
    def send(self, bng: Any) -> bool:
        """Write the request without waiting. ``False`` (nothing sent) when off, unsupported or the write fails."""
        if self.pending is not None:
            self.drain()
        self._collect_abandoned()
        self.pc_send = None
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

    def tag(self) -> dict[str, Any]:
        """The ``sig`` block of this tick's state row."""
        if self.pending is not None and self.pc_send is not None:
            return {"mode": MODE_VEH_FRAME, "pc_send": round(float(self.pc_send), 6)}
        return {"mode": MODE_SERIAL}

    # -- after the row is submitted
    def finish(self, path: Path | str | None, bng: Any, t: Any, write: bool) -> str:
        """Take this tick's reply (or fall back) and write the row. Returns what happened."""
        pending, self.pending = self.pending, None
        if pending is None:
            if write and path is not None:
                append_signal_tick(path, bng, t)
                return MODE_SERIAL
            return "none"
        raw, err = self._read(pending)
        self._collect_abandoned()
        if not write or path is None:
            return "discarded"
        append_signal_row(path, t, raw, err)
        return MODE_VEH_FRAME

    def drain(self) -> None:
        """A request whose tick never reached its row (abort, respawn, warm-up): consume its reply and drop it."""
        if self.pending is not None:
            self.finish(None, None, None, False)

    # -- internals
    def _read(self, pending: Any) -> tuple[Any, str | None]:
        """``read_map_node_signals`` for a request already sent: same ``(raw, err)``, same error text."""
        try:
            return pending.recv(REPLY_TYPE)["data"], None
        except Exception as exc:  # noqa: BLE001 — a live dump must not invent labels
            self._abandon(pending)
            return None, f"get_map_node_signals failed: {exc}"

    def _abandon(self, pending: Any) -> None:
        self._abandoned.append((getattr(pending, "connection", None), getattr(pending, "req_id", None)))
        del self._abandoned[:-_MAX_ABANDONED]
        self._collect_abandoned()

    def _collect_abandoned(self) -> None:
        """Drop late replies of abandoned requests from BeamNGpy's buffer (the ones that arrived by now)."""
        keep = []
        for conn, rid in self._abandoned:
            buf = getattr(conn, "received_messages", None)
            if isinstance(buf, dict) and rid is not None:
                buf.pop(rid, None)
            keep.append((conn, rid))
        self._abandoned = keep
