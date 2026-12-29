#!/usr/bin/env python3
"""Known AEB respawn bug, issue #464.

Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md

The three bug tests assert that the documented bug is present, so they pass on
main. If the documented behavior changes, the corresponding test fails and asks to be
flipped. When a class of bug in #464 is fixed, pass fixed=True to that test's
helper to require braking. Controls always require braking.

Run: python scripts/test_tracker_gate_dropframe.py
"""
from __future__ import annotations

import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.perception.cipv import select_cipv  # noqa: E402
from python.perception.detect import Detection  # noqa: E402
from python.perception.pipeline import ModularPerception  # noqa: E402
from python.perception.track import IoUTracker  # noqa: E402

WALL0 = 1800000000.0
EGO = 10.0
RANK = {"off": 0, "warn": 1, "brake": 2}
PATHS = ("direct", "pipeline")


@dataclass(frozen=True)
class Case:
    closing: float
    end_y: float
    drops: int
    jitter: bool
    warm: int
    resumed_y: float


DROP3 = Case(closing=16.75, end_y=10.799999999999997, drops=3, jitter=False, warm=8, resumed_y=4.1)
DROP5 = Case(closing=8.25, end_y=12.790068528184559, drops=5, jitter=True, warm=6, resumed_y=8.0)
FAST = Case(closing=37.0, end_y=12.018561813199847, drops=0, jitter=True, warm=40, resumed_y=8.0)


def _schedule(jitter: bool) -> list[float]:
    """10 Hz; jitter is uniform +/-30%, seed 449, as in the evidence run."""
    rng = random.Random(449)
    ts = [0.0]
    for _ in range(80):
        dt = 1.0 / 10
        if jitter:
            dt *= rng.uniform(0.7, 1.3)
        ts.append(ts[-1] + dt)
    return ts


def _det(y: float) -> Detection:
    return Detection(cls="vehicle", x=0.0, y=float(y), yaw=0.0, conf=0.9, xyxy=(0, 0, 10, 10))


class _Detector:
    name = "stub_det"

    def __init__(self) -> None:
        self.dets: list[Detection] = []

    def detect(self, _image):
        return list(self.dets)


class _Driver:
    def __init__(self, path: str) -> None:
        self.path = path
        if path == "pipeline":
            self.detector = _Detector()
            self.perc = ModularPerception(allow_synthetic=True, detector_id="synthetic")
            self.perc.set_detector(self.detector)
            self.tracker = self.perc.tracker
            self.image = np.zeros((32, 32, 3), np.uint8)
        else:
            self.tracker = IoUTracker()

    def step(self, t: float, y: float) -> dict:
        dets = [_det(y)] if y >= 0 else []
        plan = None
        if self.path == "pipeline":
            self.detector.dets = dets
            with mock.patch.object(time, "time", lambda: WALL0 + t):
                out = self.perc.tick(self.image, ego_speed_mps=EGO, dt_s=0.1)
            tracks = out.tracks
            plan = out.planner.get("aeb")
        else:
            self.tracker.update(dets, WALL0 + t)
            tracks = self.tracker.as_dicts()
        c = select_cipv(tracks, path_width=2.0, ego_speed_mps=EGO)
        lead = None
        if c.track is not None:
            lead = dict(id=c.track["id"], y=c.track["y"], v=c.track["speed_mps"])
        state = dict(t=t, y=y, aeb=c.aeb, ttc=c.ttc_lead, lead=lead,
                     tracks=[dict(id=x["id"], y=x["y"], v=x["speed_mps"]) for x in tracks])
        if self.path == "pipeline":
            state["plan_aeb"] = plan
        return state


def _run(case: Case, path: str, control: bool = False) -> tuple[dict, dict]:
    ts = _schedule(case.jitter)
    k = case.warm - 1
    j = k + case.drops + 1
    samples: list[tuple[float, int | None]] = []
    for i in range(j + 1):
        # The 37 m/s case already drops nothing. Its control is the same physical
        # trajectory sampled twice as often, which keeps the lead trackable.
        if control and case.drops == 0 and i > 0:
            samples.append(((ts[i - 1] + ts[i]) / 2.0, None))
        samples.append((ts[i], i))

    driver = _Driver(path)
    before = None
    after = None
    for t, i in samples:
        if not control and i is not None and k < i < j:
            continue  # dropped frames never reach the tracker
        y = case.end_y - case.closing * (t - ts[k])
        if i == j:
            after = driver.step(t, y)
        else:
            s = driver.step(t, y)
            if i == k:
                before = s
    assert before is not None and after is not None
    assert abs(after["y"] - case.resumed_y) < 1e-8, after
    return before, after


def _fmt(s: dict) -> str:
    lead = s["lead"]
    lead_s = "none" if lead is None else "id=%s y=%.2f v=%.2f" % (lead["id"], lead["y"], lead["v"])
    ttc = "none" if s["ttc"] is None else "%.3f" % s["ttc"]
    text = "aeb=%s true_y=%.2f lead(%s) ttc=%s" % (s["aeb"], s["y"], lead_s, ttc)
    if "plan_aeb" in s:
        text += " fused=%s" % s["plan_aeb"]
    return text


def _truth(y: float, closing: float) -> str | None:
    track = {"id": 0, "class": "vehicle", "x": 0.0, "y": y, "speed_mps": -closing}
    return select_cipv([track], path_width=2.0, ego_speed_mps=EGO).aeb


def _spawned_in_brake_envelope(before: dict, after: dict, closing: float) -> bool:
    old = {t["id"] for t in before["tracks"]}
    for t in after["tracks"]:
        if t["id"] not in old and t["y"] >= 4.0 and _truth(t["y"], closing) == "brake":
            return True
    return False


def _invariant_holds(before: dict, after: dict, closing: float) -> bool:
    """A new track inside the brake envelope never lowers AEB below the previous lead's state."""
    if not _spawned_in_brake_envelope(before, after, closing):
        return True
    keys = ("aeb", "plan_aeb") if "plan_aeb" in after else ("aeb",)
    return all(RANK[after[key]] >= RANK[before[key]] for key in keys)


def _check_control(case: Case) -> None:
    for path in PATHS:
        before, after = _run(case, path, control=True)
        print("  control %s: before [%s]; at target [%s]" % (path, _fmt(before), _fmt(after)))
        assert after["aeb"] == "brake", (path, before, after)
        assert after["ttc"] is not None, (path, after)
        if path == "pipeline":
            assert after["plan_aeb"] == "brake", (path, after)
        assert _invariant_holds(before, after, case.closing), (path, before, after)


def _brakes(s: dict) -> bool:
    return s["aeb"] == "brake" or s.get("plan_aeb") == "brake"


def _respawned_zero(before: dict, after: dict) -> bool:
    lead = after["lead"]
    return bool(
        lead is not None
        and lead["id"] not in {t["id"] for t in before["tracks"]}
        and lead["v"] == 0.0
    )


def _check_respawn(case: Case, fixed: bool = False) -> None:
    for path in PATHS:
        before, after = _run(case, path)
        print("  %s: before [%s]; resume [%s]" % (path, _fmt(before), _fmt(after)))
        holds = _invariant_holds(before, after, case.closing)
        print("  %s invariant (new track in brake envelope never lowers AEB): %s" % (
            path, "holds" if holds else "violated"))

        if fixed:
            assert after["aeb"] == "brake", (path, before, after)
            if path == "pipeline":
                assert after["plan_aeb"] == "brake", (path, after)
            assert holds, (path, before, after)
            continue

        message = "#464 fixed (respawn brake->off), flip this test (%s): before [%s]; resume [%s]" % (
            path, _fmt(before), _fmt(after))
        assert before["aeb"] == "brake", message
        assert after["aeb"] == "off", message
        lead = after["lead"]
        assert lead is not None and lead["id"] not in {t["id"] for t in before["tracks"]}, message
        assert lead["v"] == 0.0 and after["ttc"] is None, message
        if path == "pipeline":
            assert before["plan_aeb"] == "brake" and after["plan_aeb"] == "off", message
        assert not holds, message


def _check_missed_brake(case: Case, fixed: bool = False) -> None:
    for path in PATHS:
        _, control = _run(case, path, control=True)
        before, after = _run(case, path)
        print("  %s: before [%s]; resume [%s]; control [%s]" % (
            path, _fmt(before), _fmt(after), _fmt(control)))
        # Diagnostic only: removing a respawn need not itself restore braking.
        print("  %s resume lead is a respawned v=0 track: %s" % (
            path, _respawned_zero(before, after)))

        assert control["t"] == after["t"], (path, after, control)
        assert control["aeb"] == "brake", ("control did not brake", path, control)
        if fixed:
            assert after["aeb"] == "brake", (path, before, after)
            if path == "pipeline":
                assert after["plan_aeb"] == "brake", (path, after)
            continue

        if _brakes(after):
            raise AssertionError("#464 missed-brake case fixed, flip this test (%s): %s" % (
                path, _fmt(after)))
        assert before["aeb"] == "off", (path, before, after)
        assert after["aeb"] == "off", (path, before, after)


def test_control_dropframe_16p75mps() -> None:
    """Same noise-free 16.75 m/s trajectory with no dropped frames brakes.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_control(DROP3)


def test_control_dropframe_8p25mps_jitter() -> None:
    """Same jittered 8.25 m/s trajectory with no dropped frames brakes.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_control(DROP5)


def test_control_nodrop_37mps_jitter() -> None:
    """Same 37 m/s trajectory and jittered timestamps, plus midpoint samples, brakes.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_control(FAST)


def test_dropframe_16p75mps_3drops_brake_not_released() -> None:
    """RESPAWN: 16.75 m/s at 10 Hz, 3 dropped frames, AEB drops brake -> off at 4.10 m.

    Unlike the missed-brake cases, AEB is already braking before the gap. The
    resume lead is a new v=0 track with no TTC, and active braking is released.
    Desired behavior: AEB stays brake on the resume tick.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_respawn(DROP3)


def test_missed_brake_8p25mps_5drops_jitter() -> None:
    """MISSED BRAKE: 8.25 m/s at 10 Hz with +/-30% jitter, 5 dropped frames.

    AEB is off both before the gap and on resume, while the no-drop control
    brakes at the same time. This is not a brake -> off respawn drop like the
    16.75 m/s case. The root cause may differ: velocity lag before the gap
    versus respawning a track at resume. Respawn is recorded, not asserted.
    Desired behavior: brake by the resume tick.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_missed_brake(DROP5)


def test_missed_brake_37mps_nodrop_jitter() -> None:
    """MISSED BRAKE: 37 m/s at jittered 10 Hz, no drops, 40 warmup frames.

    AEB is off both before and at frame 40, while the densely sampled control
    brakes at the same time. This is not a brake -> off respawn drop like the
    16.75 m/s case. The root cause may differ: velocity lag before this tick
    versus respawning a track at this tick. Respawn is recorded, not asserted.
    Desired behavior: brake at frame 40.

    issue: #464
    Evidence: /workspace/swarm/swarm-4/p6-simt-r3-attack-evidence/I1_SPLIT_MAIN.md
    """
    _check_missed_brake(FAST)


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print("FAIL %s" % name)
            err = traceback.format_exc()
            print(err.encode("ascii", "backslashreplace").decode("ascii"))
        else:
            print("PASS %s" % name)
    print("test_tracker_gate_dropframe: %d passed, %d failed" % (len(tests) - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
