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
import python.collect.liveness as liveness  # noqa: E402
from python.collect.liveness import IMPACT_DEBOUNCE_S, PRE_IMPACT_S, ImpactWatch  # noqa: E402
from python.train.clip_qc import analyze_rows, classify_clip, real_impact  # noqa: E402

DT = 0.1


def _replay(
    speeds: list[float], damage: list[float] | None = None, dt: float = DT
) -> list[tuple[int, float, str | None]]:
    watch = ImpactWatch()
    hits = []
    for i, speed in enumerate(speeds):
        got = watch.update(dt, speed, damage=None if damage is None else damage[i])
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
    # The confirm window is 1.0 s, written as literals: damage 0.8 s after the decel tick counts,
    # damage 1.2 s after does not (the constant is not read here).
    longer = trace + [8.0] * 10
    assert _replay(longer, [0.0] * 18 + [40.0] * (len(longer) - 18)) == [(18, 50.0, "damage")]
    assert _replay(longer, [0.0] * 22 + [40.0] * (len(longer) - 22)) == []
    # Tighter, on a 0.05 s tick: damage 0.95 s after counts, 1.05 s after does not (window is 1.0 s).
    fine = [14.0] * 10 + [9.0] + [8.0] * 40
    assert _replay(fine, [0.0] * 29 + [40.0] * 22, dt=0.05) == [(29, 100.0, "damage")]
    assert _replay(fine, [0.0] * 31 + [40.0] * 20, dt=0.05) == []
    # Exactly 1.0 s (0.25 s ticks, exact in binary) is inside the window; one tick more is outside.
    quarter = [14.0] * 4 + [10.0] + [9.0] * 8
    assert _replay(quarter, [0.0] * 8 + [40.0] * 5, dt=0.25) == [(8, 16.0, "damage")]
    assert _replay(quarter, [0.0] * 9 + [40.0] * 4, dt=0.25) == []
    # The decel threshold is 15 m/s^2, exclusive (`>`, inherited from main): 14 does not
    # start a candidate, 16 does, and exactly 15.0 does not. 3.75/0.25 is exact in binary.
    assert _replay([10.0] * 5 + [8.6] * 5, [0.0] * 5 + [40.0] * 5) == []
    assert [h[0] for h in _replay([10.0] * 5 + [8.4] * 5, [0.0] * 5 + [40.0] * 5)] == [5]
    assert _replay([10.0] * 5 + [6.25] * 5, [0.0] * 5 + [40.0] * 5, dt=0.25) == []
    # Hard decel into a stop in one tick, damage unread.
    assert _replay([14.0] * 10 + [0.4] + [0.0] * 10) == [(10, 136.0, "near_stop")]
    # Sustained hard decel that ends in a near-stop, no damage reading.
    assert _replay([14.0] * 10 + [9.0, 4.0, 0.5, 0.0] + [0.0] * 10) == [(12, 50.0, "near_stop")]
    # A damage rise with no hard decel is not an impact (liveness already aborts on damage).
    assert _replay([10.0] * 20, [0.0] * 10 + [30.0] * 10) == []
    print("real damage and hard stop: impact kept OK")




def check_expired_bump_then_delayed_confirm() -> None:
    """pending_s is reset to 0 when a new candidate starts.

    An expired bump leaves pending_s > IMPACT_CONFIRM_S. Without zeroing it, the
    next hard-decel's delayed damage confirm is dropped (pending_s is still over
    the window on the next tick). Probe: speeds [10]*5+[7]+[7]*14+[10]*3+[7]+[7]*10,
    damage rising 3 ticks after the second decel (tick 23) -> [(26, "damage")].
    """
    speeds = [10.0] * 5 + [7.0] + [7.0] * 14 + [10.0] * 3 + [7.0] + [7.0] * 10
    damage = [0.0] * len(speeds)
    # Second decel is at index 23; damage from index 26.
    for k in range(26, len(speeds)):
        damage[k] = 40.0
    assert _replay(speeds, damage) == [(26, 30.0, "damage")]
    print("expired bump then delayed confirm on a later crash OK")


def check_runup_rows_kept_through_confirm_delay() -> None:
    """The deque keeps PRE_IMPACT_S + IMPACT_CONFIRM_S + 1 s of rows.

    A confirm 1 s after the hard-decel tick still names the 3 s run-up after the
    confirm tick (and the next one) are noted. A window of only PRE_IMPACT_S + 1 s
    evicts the first run-up row once the clock is more than 4 s past it.
    """
    watch = ImpactWatch()
    for k in range(80):
        watch.update(DT, 14.0, damage=0.0)
        watch.note_row(10.0 + DT * k, k)
    assert watch.update(DT, 8.0, damage=0.0) is None  # candidate; clock 8.1
    watch.note_row(18.0, 80)
    for k in range(9):
        watch.update(DT, 8.0, damage=0.0)
        watch.note_row(18.1 + DT * k, 81 + k)
    assert watch.update(DT, 8.0, damage=40.0) is not None  # confirm at 1.0 s
    t0, i0 = watch.pre_window()
    # Run-up starts 3 s before the hard-decel tick (clock 8.1): first row at clock 5.1, i=50.
    assert i0 == 50, (t0, i0)
    watch.note_row(19.1, 90)
    # One more tick (clock 9.2): a window of only PRE_IMPACT_S+1 s evicts clock 5.1;
    # PRE_IMPACT_S+IMPACT_CONFIRM_S+1 s still keeps it. pre_window is only called on
    # the confirm tick, so this asserts the deque itself.
    watch.update(DT, 8.0, damage=40.0)
    watch.note_row(19.2, 91)
    kept = [i for _c, _t, i in watch.rows]
    assert 50 in kept, kept[:8]
    print("run-up rows kept through a 1 s confirm delay OK")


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


def check_thresholds() -> None:
    """Boundaries written as literals: damage 0.05, stop 1.0 m/s, settle, first reading, debounce, speed_before."""
    drop = [14.0] * 10 + [9.0] + [8.0] * 12

    def dmg(step: float) -> list[float]:
        return [0.0] * 10 + [step] * (len(drop) - 10)

    assert _replay(drop, dmg(0.04)) == [], "a 0.04 damage change is noise"
    assert _replay(drop, dmg(0.06)) == [(10, 50.0, "damage")], "a 0.06 damage rise counts"
    # Near-stop: 0.9 m/s after the hard decel counts, 1.1 m/s does not.
    assert _replay([14.0] * 10 + [0.9] + [0.9] * 5) == [(10, 131.0, "near_stop")]
    assert _replay([14.0] * 10 + [1.1] + [1.1] * 15) == []
    assert _replay([14.0] * 10 + [1.0] + [1.0] * 15) == [], "exactly 1.0 m/s is not a stop (STALL_SPEED_MPS is a strict bound)"
    # A first damage reading (or None until the decel tick) is not a rise.
    assert _replay(drop, [None] * 10 + [30.0] * (len(drop) - 10)) == []
    assert _replay(drop, [30.0] * len(drop)) == []
    # Settling drops the pending candidate: a rise after the settle tick is not tied to the old decel.
    watch = ImpactWatch()
    for k in range(10):
        watch.update(DT, 14.0, damage=0.0)
    assert watch.update(DT, 9.0, damage=0.0) is None  # candidate
    assert watch.update(DT, 9.0, settling=True, damage=0.0) is None  # settle clears it
    assert watch.update(DT, 9.0, damage=40.0) is None
    # reset() (a new segment) drops a pending candidate too.
    watch = ImpactWatch()
    for k in range(10):
        watch.update(DT, 14.0, damage=0.0)
    assert watch.update(DT, 9.0, damage=0.0) is None
    watch.reset()
    watch.update(DT, 9.0, damage=0.0)
    assert watch.update(DT, 9.0, damage=40.0) is None
    # Back-to-back stops: the second inside the 2 s debounce is not a new impact, one after it is.
    watch = ImpactWatch()
    hits = []
    cycle = [14.0] * 5 + [0.4]  # decel into a stop on the last tick
    seq = cycle + [14.0, 0.4]  # 0.2 s later: inside the debounce
    seq += [14.0] * int(IMPACT_DEBOUNCE_S / DT) + [0.4]  # 2.0 s later: outside it
    for i, sp in enumerate(seq):
        if watch.update(DT, sp) is not None:
            hits.append(i)
    assert hits == [5, len(seq) - 1], (hits, len(seq))
    # speed_before is the speed before the hard-decel tick, not before the confirming tick.
    watch = ImpactWatch()
    for sp in [14.0] * 10 + [9.0, 4.0]:
        watch.update(DT, sp)
    assert watch.update(DT, 0.5) is not None and watch.speed_before == 14.0, watch.speed_before
    print("thresholds, settle, first reading, debounce, speed_before OK")



def check_exact_damage_min_boundary() -> None:
    """A rise of exactly IMPACT_DAMAGE_MIN is not an impact (`>`, not `>=`).

    0.05 is not exact in binary, so the module constant is patched to 0.25
    (exact) for this case and restored after.
    """
    old = liveness.IMPACT_DAMAGE_MIN
    liveness.IMPACT_DAMAGE_MIN = 0.25
    try:
        drop = [14.0] * 10 + [9.0] + [8.0] * 12
        assert _replay(drop, [0.0] * 10 + [0.25] * (len(drop) - 10)) == []
        assert _replay(drop, [0.0] * 10 + [0.3] * (len(drop) - 10)) == [(10, 50.0, "damage")]
    finally:
        liveness.IMPACT_DAMAGE_MIN = old
    print("exact damage-min 0.25 is not an impact, 0.3 is OK")


def check_real_impact_branches() -> None:
    def rows(speed: float = 6.0, damage: float = 0.0, flag: bool = False) -> list[dict]:
        row: dict = {"i": 0, "t": 1.0, "ego": {"speed_mps": speed, "damage": damage}}
        if flag:
            row["impact"] = True
        return [row]

    def rec(**kw) -> dict:
        return {"kind": "impact", "t": 1.0, **kw}

    assert not real_impact(rows(), [])
    assert real_impact(rows(damage=0.5), [])  # row damage
    # confirmed records demote even with the car moving and no row damage
    assert real_impact(rows(), [rec(confirmed="damage", speed_after_mps=6.0)])
    assert real_impact(rows(), [rec(confirmed="near_stop", speed_after_mps=6.0)])
    # legacy records (no `confirmed`): stopped demotes, moving does not, unknown speed demotes
    assert real_impact(rows(), [rec(speed_after_mps=0.2)])
    assert real_impact(rows(), [rec(speed_after_mps=0.9)])
    assert not real_impact(rows(), [rec(speed_after_mps=1.1)])
    assert not real_impact(rows(), [rec(speed_after_mps=6.7)])
    assert real_impact(rows(), [rec()])
    # only kind == impact counts
    assert not real_impact(rows(), [{"kind": "impact_end", "t": 1.0, "speed_after_mps": 0.2}])
    assert not real_impact(rows(), [{"kind": "impact_end", "t": 1.0, "confirmed": "damage"}])
    # row impact flag: demotes when the ego is stopped (or unread), not when it keeps moving; no flag, no demotion
    assert real_impact(rows(speed=0.2, flag=True), [])
    assert real_impact(rows(speed=0.9, flag=True), [])
    assert not real_impact(rows(speed=1.1, flag=True), [])
    assert not real_impact(rows(speed=6.0, flag=True), [])
    assert real_impact([{"i": 0, "t": 1.0, "impact": True, "ego": {}}], [])
    assert not real_impact(rows(speed=0.2), [])
    print("real_impact branches OK")


def main() -> None:
    check_bump_is_not_impact()
    check_real_impacts()
    check_runup_anchor()
    check_expired_bump_then_delayed_confirm()
    check_runup_rows_kept_through_confirm_delay()
    check_thresholds()
    check_exact_damage_min_boundary()
    check_real_impact_branches()
    check_clip_qc_demotion()
    print("false impact ok")


if __name__ == "__main__":
    main()
