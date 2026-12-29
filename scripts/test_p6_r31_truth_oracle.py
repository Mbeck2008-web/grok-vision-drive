#!/usr/bin/env python3
"""Frozen R3.1 true-kinematics oracle and self-contained sweep scenarios.

ORACLE (fixed before running the R3.1 sweep):
- A lead starts at (x=0, y=y0). During the episode its true relative velocity is
  constant and equals true_v; it may differ from the tracker's initial velocity.
- Physical time is the largest timestamp seen so far, starting at 0. Repeated or
  backwards clock ticks do not move physical time.
- True range = y0 + true_v * physical time. No tracker output enters the oracle.
- Ego speed is 10 m/s. If true range < 4 m, or true_v >= -0.05 m/s, truth is off
  and true TTC is +inf (no closing collision in the CIPV corridor).
- Otherwise true TTC = true range / -true_v: brake if TTC < 1.2 s, warn if
  1.2 s <= TTC < 2.5 s, off if TTC >= 2.5 s. These are the CIPV thresholds.
- Rank: off=0, warn=1, brake=2. Under-brake means a lower rank than truth;
  over-brake means a higher rank than truth.
- EPISODE: one seeded scenario. An initial full tick at physical time 0 creates
  the track, followed by the scenario's generated ticks. Each episode is
  independent. The next_full_tick family scores only its following full tick,
  as in the previous extended sweep; all other families score every generated
  tick. After the generated ticks, a diagnostic continuation runs 300 full ticks
  at 100 ms intervals, or stops early once true range <= 0, to measure brake
  onset. Continuation ticks are not added to the per-cell counts.
- Continuation may end early once the true brake onset and both trackers' brake onsets are recorded, once true range falls below 4 m without a true brake, or when the lead is not closing.
- ONSET: true onset is the first tick (generated or continuation) where truth is
  brake. Tracker onset is its first brake at or after that tick. Delay is the
  physical-time difference in ms. If a tracker never brakes, delay is unbounded.
- t2 compares the first brake of each tracker from the start of the episode
  through the continuation, for episodes where both miss at least one true brake.
- Pinned CIPV encodes no collision as None. It is recorded separately and
  normalized to +inf; NaN and negative TTC are invalid.
"""

from __future__ import annotations

import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

SEEDS = (449, 450)
FAMILIES = (
    "original_larger_range", "opening_held_true_closing", "consecutive_2",
    "consecutive_3", "consecutive_5", "boundary_minus_eps", "boundary_exact",
    "boundary_plus_eps", "next_full_tick",
)
RANK = {"off": 0, "warn": 1, "brake": 2, None: -1}
MIN_DT = 0.05
EPS = 1e-6


def oracle(true_y: float, true_v: float) -> tuple[str, float]:
    if true_y < 4.0 or true_v >= -0.05:
        return "off", math.inf
    ttc = true_y / -true_v
    if ttc < 1.2:
        return "brake", ttc
    if ttc < 2.5:
        return "warn", ttc
    return "off", ttc


def generate(family: str, seed: int, limit: int) -> Any:
    rng = random.Random(seed)
    for n in range(limit):
        if family == "original_larger_range":
            v = rng.uniform(-30.0, 10.0)
            y = rng.uniform(4.0, 60.0)
            jump = rng.uniform(0.001, 3.5)
            delta = rng.choice([0.0, 0.001, 0.005, 0.01, 0.02, 0.049, -0.1])
            yield dict(n=n, y=y, v=v, true_v=v, ticks=[("skip", delta, y + jump)])
            continue
        y = rng.uniform(4.0, 60.0)
        v = rng.uniform(-30.0, 10.0)
        true = v
        if family == "opening_held_true_closing":
            v = rng.uniform(0.01, 10.0)
            true = rng.uniform(-30.0, -1.0)
        if family.startswith("consecutive_"):
            count = int(family.split("_")[1])
            times = sorted(rng.uniform(0.001, 0.049) for _ in range(count))
            mode = rng.choice(["forward", "duplicate", "mixed"])
            if mode == "duplicate":
                times = [0.0] * count
            elif mode == "mixed":
                times = [rng.choice([0.0, -0.01, times[-1]]) for _ in range(count)]
        elif family == "boundary_minus_eps":
            times = [MIN_DT - EPS]
        elif family == "boundary_exact":
            times = [MIN_DT]
        elif family == "boundary_plus_eps":
            times = [MIN_DT + EPS]
        else:
            times = [rng.choice([0.0, 0.001, 0.005, 0.01, 0.02, 0.049, -0.1])]
        ticks = []
        physical = 0.0
        for tm in times:
            physical = max(physical, tm)
            ticks.append(("skip", tm, y + true * physical + rng.uniform(-0.5, 0.5)))
        if family == "next_full_tick":
            ticks.append(("next", 0.1, y + true * 0.1))
        yield dict(n=n, y=y, v=v, true_v=true, ticks=ticks)


def detection(y: float) -> Any:
    from python.perception.detect import Detection
    return Detection(cls="vehicle", x=0.0, y=y, yaw=0.0, conf=0.9, xyxy=(0, 0, 10, 10))


def decision(tracker: Any) -> dict[str, Any]:
    from python.perception.cipv import select_cipv
    c = select_cipv(tracker.as_dicts(), path_width=2.0, ego_speed_mps=10.0)
    return dict(aeb=c.aeb, ttc=c.ttc_lead,
                y=None if c.track is None else c.track["y"],
                v=None if c.track is None else c.track["speed_mps"])


def bits(value: float) -> bytes:
    return struct.pack("<d", float(value))


def initial(cls: Any, y: float, v: float, *, current: bool) -> Any:
    tr = cls()
    step(tr, y, 0.0, current=current)
    tr.tracks[0].speed_mps = v
    return tr


def step(tr: Any, y: float, stamp: float, *, current: bool) -> None:
    if current:
        tr.update([detection(y)], now=stamp, sim_t=stamp)
    else:
        tr.update([detection(y)], now=stamp)


def run_episode(ep: dict[str, Any], family: str, current_cls: Any, main_cls: Any,
                *, continuation: bool = False, check_held: bool = True) -> dict[str, Any]:
    a = initial(current_cls, ep["y"], ep["v"], current=True)
    b = initial(main_cls, ep["y"], ep["v"], current=False)
    rows: list[dict[str, Any]] = []
    physical = 0.0
    held_errors = 0
    continuation_state: list[int] = []
    seen: set[str] = set()

    def tick(kind: str, stamp: float, meas: float, scored: bool) -> None:
        nonlocal physical, held_errors
        physical = max(physical, stamp)
        before = {tr.id: (bits(tr.vx), bits(tr.speed_mps)) for tr in a.tracks}
        anchor = getattr(a, "_last_vel_t", None)
        step(a, meas, stamp, current=True)
        step(b, meas, stamp, current=False)
        if check_held and anchor is not None and a._last_vel_t == anchor:
            for tr in a.tracks:
                if tr.id in before and before[tr.id] != (bits(tr.vx), bits(tr.speed_mps)):
                    held_errors += 1
        true_y = ep["y"] + ep["true_v"] * physical
        truth, true_ttc = oracle(true_y, ep["true_v"])
        rows.append(dict(tick=len(rows) + 1, kind=kind, stamp=stamp, physical=physical,
                         scored=scored, true_y=true_y, meas=meas, truth=truth,
                         true_ttc=true_ttc, r31=decision(a), main=decision(b),
                         r31_tracks=[(tr.y, tr.speed_mps) for tr in a.tracks]))

    for kind, stamp, meas in ep["ticks"]:
        tick(kind, stamp, meas, not (family == "next_full_tick" and kind == "skip"))
    if continuation:
        for _ in range(300):
            stamp = physical + 0.1
            true_y = ep["y"] + ep["true_v"] * stamp
            if true_y <= 0.0:
                break
            tick("continuation", stamp, true_y, False)
            # Once all onsets are recorded, later continuation ticks cannot change them.
            if not continuation_state:
                for i, row in enumerate(rows):
                    if row["truth"] == "brake":
                        continuation_state.append(i)
                        break
            if continuation_state:
                for row in rows[continuation_state[0]:]:
                    for name in ("r31", "main"):
                        if row[name]["aeb"] == "brake":
                            seen.add(name)
                if len(seen) == 2:
                    break
            elif ep["true_v"] >= -0.05:
                break
            last_truth = oracle(true_y, ep["true_v"])[0]
            if not continuation_state and last_truth == "off" and true_y < 4.0:
                break
    return dict(rows=rows, held_errors=held_errors)


def first_brake(rows: list[dict[str, Any]], name: str, start: int = 0) -> dict[str, Any] | None:
    for row in rows[start:]:
        value = row["truth"] if name == "truth" else row[name]["aeb"]
        if value == "brake":
            return row
    return None


def valid_ttc(value: Any) -> bool:
    if value is None:
        return True
    return not math.isnan(value) and value >= 0.0


def accumulate(c: Counter, ep_result: dict[str, Any]) -> None:
    c["held_velocity_errors"] += ep_result["held_errors"]
    both_miss = False
    for row in ep_result["rows"]:
        if not row["scored"]:
            continue
        c["ticks"] += 1
        tr = row["truth"]
        a, b = row["r31"], row["main"]
        for name, out in (("r31", a), ("main", b)):
            d = RANK[out["aeb"]] - RANK[tr]
            c[name + ("_under" if d < 0 else "_over" if d > 0 else "_correct")] += 1
            if not valid_ttc(out["ttc"]):
                c[name + "_invalid_ttc"] += 1
            if out["ttc"] is None:
                c[name + "_none_ttc"] += 1
        d = RANK[a["aeb"]] - RANK[b["aeb"]]
        c["vs_main_" + ("less" if d < 0 else "more" if d > 0 else "same")] += 1
        if tr == "brake":
            ma, mb = a["aeb"] != "brake", b["aeb"] != "brake"
            if ma and not mb:
                c["t1"] += 1
            elif ma and mb:
                c["both_miss_brake"] += 1
                both_miss = True
            elif mb:
                c["main_only_miss_brake"] += 1
        ua, ub = RANK[a["aeb"]] < RANK[tr], RANK[b["aeb"]] < RANK[tr]
        if ua and ub:
            c["both_under"] += 1
        elif ua:
            c["r31_only_under"] += 1
        elif ub:
            c["main_only_under"] += 1
    if both_miss:
        c["both_miss_episodes"] += 1
        fa = first_brake(ep_result["rows"], "r31")
        fb = first_brake(ep_result["rows"], "main")
        ta = math.inf if fa is None else fa["tick"]
        tb = math.inf if fb is None else fb["tick"]
        if ta > tb:
            c["t2"] += 1


def _trackers() -> tuple[Any, Any]:
    from python.perception.track import IoUTracker
    from test_p6_simt_egomotion import _R3MainTracker
    return IoUTracker, _R3MainTracker


def test_oracle_thresholds() -> None:
    assert oracle(11.9, -10.0)[0] == "brake"
    assert oracle(12.0, -10.0)[0] == "warn"
    assert oracle(24.9, -10.0)[0] == "warn"
    assert oracle(25.0, -10.0)[0] == "off"
    assert oracle(10.0, 0.0) == ("off", math.inf)
    assert oracle(10.0, 3.0) == ("off", math.inf)
    assert oracle(3.9, -10.0)[0] == "off"


def test_truth_oracle_t1_t3() -> None:
    """CI subset: first 40 episodes from every seed and family, plus R3 engage-refit."""
    current_cls, main_cls = _trackers()
    failures = []
    for seed in SEEDS:
        for family in FAMILIES:
            c: Counter = Counter()
            for ep in generate(family, seed, 40):
                accumulate(c, run_episode(ep, family, current_cls, main_cls))
            if c["t1"]:
                failures.append((seed, family, "t1", c["t1"]))
            if c["t2"]:
                failures.append((seed, family, "t2", c["t2"]))
            if c["r31_under"] > c["main_under"]:
                failures.append((seed, family, "under", c["r31_under"], c["main_under"]))
            if c["r31_over"] > c["main_over"]:
                failures.append((seed, family, "t3", c["r31_over"], c["main_over"]))
    from test_p6_simt_egomotion import _r3_engage
    for mode in ("sim", "wall"):
        rows = _r3_engage(mode)
        refit = next(row for row in rows if row["label"] == "engage-refit")
        assert refit["aeb"] == "off" and refit["plan_aeb"] == "off", (mode, refit)
    assert not failures, failures


def test_truth_oracle_t4_validity_held_velocity_determinism_and_anchor() -> None:
    current_cls, main_cls = _trackers()
    for seed in SEEDS:
        for family in FAMILIES:
            for ep in generate(family, seed, 15):
                first = run_episode(ep, family, current_cls, main_cls)
                second = run_episode(ep, family, current_cls, main_cls)
                assert first == second or repr(first) == repr(second)
                assert first["held_errors"] == 0, (seed, family, ep)
                for row in first["rows"]:
                    assert valid_ttc(row["r31"]["ttc"]), row
    for extra in ((0.0,), (0.02,), (0.01, 0.02, 0.03), (0.01, -0.01, 0.01, 0.02, 0.04)):
        trk = [initial(current_cls, 20.0, -8.0, current=True) for _ in range(2)]
        for stamp in extra:
            step(trk[0], 20.0 - 8.0 * max(stamp, 0.0), stamp, current=True)
            assert bits(trk[0].tracks[0].speed_mps) == bits(-8.0)
        for tr in trk:
            step(tr, 19.2, 0.1, current=True)
        assert bits(trk[0].tracks[0].speed_mps) == bits(trk[1].tracks[0].speed_mps)
        assert bits(trk[0].tracks[0].vx) == bits(trk[1].tracks[0].vx)


ALL_TESTS = [
    test_oracle_thresholds,
    test_truth_oracle_t1_t3,
    test_truth_oracle_t4_validity_held_velocity_determinism_and_anchor,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
