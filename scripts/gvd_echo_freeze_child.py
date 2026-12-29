#!/usr/bin/env python3
"""Test-only supervisor launcher for check_echo_stale_disengages.

Before the deliberate freeze, both echo gates advance only with the fake mod's echoes.
The child acknowledges echoes seen by both gates while engaged. Once the parent freezes
the echo, both gates use real monotonic elapsed time and the unchanged production threshold.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.control import echo_link  # noqa: E402

CLOCK = Path(os.environ["GVD_TEST_ECHO_CLOCK_FILE"])
ACK = CLOCK.with_name("echo_ack.json")
_REAL_GATE = echo_link.EchoGate.observe
_REAL_SESSION = echo_link.SessionEcho.observe
_clock = {"t": 0.0}
_seen: dict = {}
_published = None
_in_session = False


def read_clock() -> float:
    global _clock
    try:
        data = json.loads(CLOCK.read_text(encoding="utf-8"))
        float(data["t"])
        if "frozen_mono" in data:
            float(data["frozen_mono"])
        _clock = data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    t = float(_clock["t"])
    if "frozen_mono" in _clock:
        t += max(0.0, time.monotonic() - float(_clock["frozen_mono"]))
    return t


def _publish(kind: str, seq) -> None:
    global _published
    _seen[kind] = seq
    if "session" not in _seen or "gate" not in _seen:
        return
    ack = dict(_seen)
    if ack == _published:
        return
    tmp = ACK.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(ack), encoding="utf-8")
        os.replace(tmp, ACK)
    except PermissionError:
        # Windows reader holds the file; retry on the next observation.
        return
    _published = ack


def _gate(self, *, engaged, ego_fb, now):  # noqa: ARG001
    result = _REAL_GATE(self, engaged=engaged, ego_fb=ego_fb, now=read_clock())
    if not _in_session and engaged and "frozen_mono" not in _clock:
        if result.status in (echo_link.STATUS_FRESH, echo_link.STATUS_REPEAT):
            _publish("gate", result.seq)
    return result


def _session(self, *, ego_fb, now):  # noqa: ARG001
    global _in_session
    _in_session = True
    try:
        result = _REAL_SESSION(self, ego_fb=ego_fb, now=now)
    finally:
        _in_session = False
    if "frozen_mono" not in _clock and result.status in (echo_link.STATUS_FRESH, echo_link.STATUS_REPEAT):
        _seen["session"] = result.seq
    return result


def main() -> None:
    echo_link.EchoGate.observe = _gate
    echo_link.SessionEcho.observe = _session
    script = ROOT / "python" / "run_vision.py"
    sys.argv = [str(script), *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
