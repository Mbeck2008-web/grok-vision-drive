#!/usr/bin/env python3
"""A map bump is not an impact: speed alone no longer fires ``ImpactWatch``.

Smoke 2 (6bbddf0): the car dropped 8.8 -> 6.7 m/s in one tick on a map bump with
``ego.damage`` 0 in every row, ``ImpactWatch`` called it an impact, and
``clip_qc`` demoted the whole 600 s clip to ``pretrain_only`` on that one row.

* An impact needs ego damage rising within IMPACT_CONFIRM_S of a hard-decel
  tick, or the hard decel ending in a near-stop (under STALL_SPEED_MPS) in
  that window.
* ``classify_clip`` demotes on ego damage or a real impact. A lone non-damage
  bump stays a row mask only.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gvd_test_env  # noqa: E402,F401
from python.collect.liveness import IMPACT_CONFIRM_S, PRE_IMPACT_S, ImpactWatch  # noqa: E402
from python.train.clip_qc import analyze_rows, classify_clip  # noqa: E402

DT = 0.1


def _replay(speeds: list[float], damage: list[float] | None = None) -> list[tuple[int, float, str | None]]:
    watch = ImpactWatch()
    hits = []
    for i, speed in enumerate(speeds):
        got = watch.update(DT, speed, damage=None if damage is None else damage[i])
        if got is not None:
            hits.append((i, round(got, 1), watch.how))
    return hits


def check_bump_is_not_impact() -> None:
    # The smoke-2 bump: cruising at 8.8, 6.7 one tick later (21 m/s^2), damage 0 in every row.
    trace = [8.8] * 20 + [6.7] + [6.9] * 40
    assert _replay(trace, [0.0] * len(trace)) == []
    assert _replay(trace) == []  # no damage reading at all
    # Same bump, slower after: braking afterwards but never near a stop inside the window.
    trace = [8.8] * 20 + [6.7, 5.0, 3.5, 2.5, 2.0] + [2.0] * 40
    assert _replay(trace, [0.0] * len(trace)) == []
    print("bump replay 8.8->6.7 m/s, damage 0: no impact OK")


def check_real_impacts() -> None:
    # Damage rises on the decel tick.
    trace = [14.0] * 10 + [9.0] + [8.0] * 20
    dmg = [0.0] * 10 + [40.0] + [40.0] * 20
    assert _replay(trace, dmg) == [(10, 50.0, "damage")]
    # Damage lands two ticks after the speed drop (still inside the window).
    dmg = [0.0] * 12 + [40.0] * 19
    assert _replay(trace, dmg) == [(12, 50.0, "damage")]
    # Damage after the window is not tied to the bump.
    longer = trace + [8.0] * 10
    first_late = 10 + int(IMPACT_CONFIRM_S / DT) + 2
    late = [0.0] * first_late + [40.0] * (len(longer) - first_late)
    assert _replay(longer, late) == []
    # Hard decel into a stop in one tick, damage unread.
    assert _replay([14.0] * 10 + [0.4] + [0.0] * 10) == [(10, 136.0, "near_stop")]
    # Sustained hard decel that ends in a near-stop, no damage reading.
    assert _replay([14.0] * 10 + [9.0, 4.0, 0.5, 0.0] + [0.0] * 10) == [(12, 50.0, "near_stop")]
    # A damage rise with no hard decel is not an impact (liveness already aborts on damage).
    assert _replay([10.0] * 20, [0.0] * 10 + [30.0] * 10) == []
    print("real damage and hard stop: impact kept OK")


def check_runup_anchor() -> None:
    # The run-up is counted from the hard-decel tick, not from the later confirmation.
    watch = ImpactWatch()
    hit = None
    for k in range(60):
        watch.note_row(100.0 + DT * k, k)
        speed = 12.0 if k < 50 else (6.0 if k == 50 else (3.0 if k == 51 else 0.2))
        got = watch.update(DT, speed)
        if got is not None:
            hit = (k, watch.pre_window())
            break
    assert hit is not None and hit[0] == 52, hit
    _t0, i0 = hit[1]
    # Hard decel on tick 50 (clock 5.1 s): the first row inside 3 s is row 21, not row 23 (3 s before the stop).
    assert i0 == 21, hit
    print("run-up anchored at the hard-decel tick OK")


def _row(i: int, speed: float, damage: float = 0.0) -> dict:
    return {
        "i": i, "t": 100.0 + 0.1 * i, "dt_s": 0.1,
        "ego": {"pos": [10.0 * i, 0.0, 0.0], "vel": [speed, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
                "speed_mps": speed, "damage": damage},
    }


def check_clip_qc_demotion() -> None:
    n = 300
    base = {"duration_s": 30.0, "edge_case_observed": True}

    def run(rows, impacts):
        analysis = analyze_rows(rows, impacts=impacts, warmup_s=0.0, settle_s=0.0)
        return analysis, classify_clip(Path("."), analysis, rows, tags=base, check_images=False)

    # The smoke-2 clip: a bump row flagged impact (old detector), damage 0 everywhere.
    rows = [_row(i, 8.8 if i < 150 else 6.8) for i in range(n)]
    rows[150]["impact"] = True
    bump = {"kind": "impact", "t": rows[150]["t"], "i": 150, "speed_before_mps": 8.8, "speed_after_mps": 6.7}
    analysis, (cls, reasons) = run(rows, [bump])
    assert analysis["reason_counts"]["impact"] > 0  # the rows around the bump stay masked
    assert "ego_damaged_or_impact" not in reasons, (cls, reasons)
    # Real damage demotes.
    hurt = [_row(i, 8.8, 25.0 if i >= 150 else 0.0) for i in range(n)]
    _a, (cls, reasons) = run(hurt, [])
    assert cls == "pretrain_only" and "ego_damaged_or_impact" in reasons, (cls, reasons)
    # A real impact record demotes even without a damage reading.
    stop = {"kind": "impact", "t": rows[150]["t"], "i": 150, "speed_before_mps": 12.0, "speed_after_mps": 0.2,
            "confirmed": "near_stop"}
    _a, (cls, reasons) = run(rows, [stop])
    assert "ego_damaged_or_impact" in reasons, (cls, reasons)
    print("clip_qc: bump masks rows only; damage or a real impact demotes OK")


def main() -> None:
    check_bump_is_not_impact()
    check_real_impacts()
    check_runup_anchor()
    check_clip_qc_demotion()
    print("false impact ok")


if __name__ == "__main__":
    main()
