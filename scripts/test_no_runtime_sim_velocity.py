"""Guard: the live path never reads the BeamNG state sensor's body velocity.

GVD rule (Swarm ruling 2026-11-30): runtime / live paths use cameras + wheel
speed only; sim state (state sensor pos / vel / dir) is for offline labels and
grading. Live chain on main b2ffec1:

  run_vision.py:1177  respawn_watch = RespawnWatch()
  run_vision.py:1189  --lane-source scene, gvd_cam_age=1 model, not --cam-age-baseline
  run_vision.py:1212  cam_age_live = True (after backend.enable_live_hold())
  run_vision.py:1393  respawn_watch.observe(vdata, ...) every live tick
  live_hold.py:216    speed = _body_speed(vdata)
  live_hold.py:163-171 _body_speed: |vdata.vel| (state sensor) ahead of speed_mps

A spurious reset (from body velocity) drops every held side frame
(reset_live_hold + scrub_after_respawn), which changes the scene net's input
on that tick, i.e. lane_x / steering.

The two guards are xfail(strict=True) until the fix lands (issue: "live path
uses state-sensor body velocity (live_hold.py:164) - must be wheel speed");
strict means they turn the suite red the moment they start passing, so the
marker must be removed with the fix. ``pytest --runxfail`` shows them failing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.sensors.live_hold import RespawnWatch, _body_speed  # noqa: E402

XFAIL_REASON = (
    "issue: live path uses state-sensor body velocity (live_hold.py:164) - must be wheel speed; "
    "runtime = cameras + wheel speed only"
)


class _VData:
    """poll_vehicle stand-in that records every read of the state-sensor ``vel``."""

    def __init__(self, *, pos_x: float, vel: float, wheel: float | None) -> None:
        self.connected = True
        self.vid = "ego"
        self.pos = (pos_x, 0.0, 0.0)
        self.speed_mps = wheel
        self.note = ""
        self._vel = (vel, 0.0, 0.0)
        self.vel_reads = 0

    @property
    def vel(self):  # noqa: D401 - state sensor body velocity
        self.vel_reads += 1
        return self._vel


def test_live_chain_reaches_respawn_watch() -> None:
    """The live loop calls RespawnWatch.observe on the polled vehicle data (the chain above)."""
    src = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8")
    assert "from python.sensors.live_hold import (" in src and "    RespawnWatch,\n" in src
    assert "respawn_watch = RespawnWatch()" in src
    assert "vdata = backend.poll_vehicle()" in src
    i_live = src.index("if cam_age_live:\n                # A respawn or reset")
    assert "respawn_watch.observe(vdata," in src[i_live : i_live + 400]
    hold_src = (ROOT / "python" / "sensors" / "live_hold.py").read_text(encoding="utf-8")
    assert "speed = _body_speed(vdata)" in hold_src


@pytest.mark.xfail(strict=True, reason=XFAIL_REASON)
@pytest.mark.parametrize("wheel", [10.0, None], ids=["wheel_present", "wheel_missing"])
def test_live_respawn_watch_never_reads_state_sensor_vel(wheel: float | None) -> None:
    w = RespawnWatch()
    a = _VData(pos_x=0.0, vel=10.0, wheel=wheel)
    b = _VData(pos_x=0.66, vel=10.0, wheel=wheel)
    w.observe(a, None, mono=0.0)
    w.observe(b, 0.066, mono=0.066)
    reads = a.vel_reads + b.vel_reads
    assert reads == 0, f"RespawnWatch.observe read vdata.vel {reads}x (wheel={wheel})"
    probe = _VData(pos_x=0.0, vel=3.0, wheel=wheel)
    got = _body_speed(probe)
    assert probe.vel_reads == 0, f"_body_speed read vdata.vel (wheel={wheel}, returned {got})"


@pytest.mark.xfail(strict=True, reason=XFAIL_REASON)
def test_live_reset_not_decided_by_state_sensor_vel() -> None:
    """Wheel speed steady at 10 m/s, car moved 0.66 m in 66 ms (consistent). Only the state
    sensor's vel drops 10 -> 0.27: the live reset must not fire on sim state alone."""
    w = RespawnWatch()
    assert w.observe(_VData(pos_x=0.0, vel=10.0, wheel=10.0), None, mono=0.0) is None
    got = w.observe(_VData(pos_x=0.66, vel=0.27, wheel=10.0), 0.066, mono=0.066)
    assert got is None, f"live reset fired from state-sensor vel with wheel speed steady: {got!r}"
