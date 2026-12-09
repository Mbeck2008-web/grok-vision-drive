#!/usr/bin/env python3
"""The echo gate's gap-run rule on the supervisor, with the skips injected by the test.

python/control/echo_link.py: GAP_RUN_MAX advancing reads in a row that each skipped at least
one echo_seq make the read stale, so the supervisor disengages with echo_stale while the echo
is still moving (since_ms 0). This runs run_vision.py headless (stub backend, retail cmd_json
bus) and drives that rule from the fake mod, the same way on a fast or a slow runner:

* The supervisor, the fake mod and the echo gate run on one test-owned clock
  (scripts/gvd_sim_clock.py through scripts/gvd_clock_child.py): one supervisor tick per
  step, the mod echoing every FAKE_ECHO_PERIOD_S of that clock. So the supervisor reads every
  echo the test writes, and only the skips the test writes.
* The echo gate's clock is that same clock (the gvd_echo_clock_child wrap). Echoes come every
  100 ms of it, so the 300 ms timer cannot fire on a slow runner, and an echo_stale here can
  only be the gap run.

1. Control: GAP_RUN_MAX - 1 skips, a clean echo, GAP_RUN_MAX - 1 skips, clean echoes. The
   supervisor reads each skip (skipped 1) and stays engaged: the run must be consecutive.
2. GAP_RUN_MAX skips in a row: the first GAP_RUN_MAX - 1 read fresh and engaged; the read of
   the last one is the disengage, echo_stale on gvd_engage / gvd_state / gvd_cmd (thr 0 /
   brk 0). On that tick an echo gate (gvd_state.ego_echo, the session echo that is read first,
   or gvd_state.echo) reads status stale at that seq with skipped >= 1 and since_ms 0.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import test_unknown_ego as T  # noqa: E402
from gvd_sim_clock import SimClock  # noqa: E402
from gvd_test_env import isolated_home  # noqa: E402
from python.control.actuate import cmd_path, write_engage_flag  # noqa: E402
from python.control.echo_link import GAP_RUN_MAX  # noqa: E402
from python.runtime.state_io import state_path  # noqa: E402
from python.run_vision import echo_rates_path  # noqa: E402

ENGAGE_AT_S = 0.5
SETTLE_S = 1.0  # engaged this long on clean echoes before the control run starts
CONTROL = [1] * (GAP_RUN_MAX - 1) + [0] + [1] * (GAP_RUN_MAX - 1) + [0] * 4
HANG_GUARD_S = 30.0


class _SkipMod(T._Mod):
    """The fake mod on the test's clock; `plan` lists the skips for the next echoes."""

    def __init__(self) -> None:
        super().__init__()
        self.echoing = True
        self.plan: list[int] = []  # echo_seq values skipped before each next echo (0 = clean)
        self.written: list[tuple[int, int]] = []  # (echo_seq, skipped) of every echo written

    def echo(self, t_spawn: float) -> None:
        m6 = T._m6()
        now = self._mono()
        if now < self.next_echo:
            return
        self.next_echo = now + m6.FAKE_ECHO_PERIOD_S
        gap = self.plan.pop(0) if self.plan else 0
        cmd = T._read(cmd_path())
        seq = int(cmd.get("seq", 0) or 0) if float(cmd.get("heartbeat_mtime") or 0.0) >= t_spawn - 0.5 else 0
        self.k += 1 + gap
        m6._write_ego(
            seq, applying=bool(seq), speed=self.speed, steer_in=float(cmd.get("steer", 0.0) or 0.0),
            throttle_in=float(cmd.get("throttle", 0.0) or 0.0), brake_in=float(cmd.get("brake", 0.0) or 0.0),
            echo_seq=self.k,
        )
        self.written.append((self.k, gap))


def _echo(snap: dict) -> dict:
    e = snap["state"].get("echo")
    return e if isinstance(e, dict) else {}


def _run() -> tuple[list[dict], dict, _SkipMod]:
    mark: dict = {}
    with isolated_home(prefix="gvd-gaprun-"):
        write_engage_flag(False)
        mod = _SkipMod()

        def caught_up(st: dict) -> bool:
            tele = st.get("ego_echo")
            return isinstance(tele, dict) and tele.get("seq") == mod.k

        def step(t: float) -> None:
            if "on" not in mark:
                if t >= ENGAGE_AT_S:
                    mark["on"] = t
                    write_engage_flag(True)
                return
            st = T._read(state_path())
            if st.get("engaged") is not True:
                return
            mark.setdefault("live", t)
            if "control" not in mark:
                if t >= mark["live"] + SETTLE_S and caught_up(st):
                    mark["control"] = t
                    mark["control_k"] = mod.k
                    mod.plan = list(CONTROL)
            elif "inject" not in mark and not mod.plan and caught_up(st):
                mark["inject"] = t
                mark["inject_k"] = mod.k
                mod.plan = [1] * GAP_RUN_MAX

        def until(snap: dict) -> bool:
            if "inject" not in mark:
                return False
            if snap["engage"].get("engaged") is False:
                mark.setdefault("off", snap["t"])
                return snap["t"] >= mark["off"] + 0.5  # a few more ticks: the refusal on every surface
            if not mod.plan and caught_up(snap["state"]):
                mark.setdefault("read_all", snap["t"])
            # Every injected echo was read and the supervisor is still engaged: give it 1 s more.
            return "read_all" in mark and snap["t"] >= mark["read_all"] + 1.0

        seen = T._session(HANG_GUARD_S, mod, step, until=until, clock=SimClock())
        rp = echo_rates_path()
        mark["rates_file"] = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    return seen, mark, mod


def check_gap_run_disengages_supervisor() -> None:
    assert GAP_RUN_MAX == 3, GAP_RUN_MAX
    seen, mark, mod = _run()
    assert "control" in mark, ("never engaged on clean echoes", sorted({str(s["state"].get("disengage_reason"))
                                                                        for s in seen}))
    k0, k1 = mark["control_k"], mark["inject_k"]
    by_seq: dict[int, list[dict]] = {}
    for s in seen:
        seq = _echo(s).get("seq")
        if isinstance(seq, int):
            by_seq.setdefault(seq, []).append(s)

    # 1. Control: every skip was read as one (skipped 1, fresh) and the supervisor stayed engaged.
    control = [(k, gap) for k, gap in mod.written if k0 < k <= k1]
    assert [gap for _k, gap in control] == CONTROL, ("control echoes written", control)
    for k, gap in control:
        reads = [s for s in by_seq.get(k, []) if _echo(s).get("status") == "fresh"]
        assert reads, ("the supervisor never read control echo", k, gap)
        assert all(_echo(s).get("skipped") == gap for s in reads), ("control skipped", k, [_echo(s) for s in reads])
    window = [s for s in seen if mark["control"] <= s["t"] <= mark["inject"]]
    dropped = [(round(s["t"], 2), s["state"].get("disengage_reason"), _echo(s)) for s in window
               if s["state"].get("engaged") is not True]
    assert not dropped, ("disengaged during the control run (not GAP_RUN_MAX in a row)", dropped[:3])

    # 2. GAP_RUN_MAX in a row: the last one is the disengage, nothing earlier.
    run = [(k, gap) for k, gap in mod.written if k > k1][:GAP_RUN_MAX]
    assert [gap for _k, gap in run] == [1] * GAP_RUN_MAX, ("skip echoes written", run)
    for k, _gap in run[:-1]:
        reads = by_seq.get(k, [])
        ok = (any(_echo(s).get("status") == "fresh" and _echo(s).get("skipped") == 1 for s in reads)
              and all(s["state"].get("engaged") is True and _echo(s).get("status") in ("fresh", "repeat")
                      for s in reads))
        assert ok, ("before the last skip", k, [(_echo(s), s["state"].get("engaged")) for s in reads])
    last = run[-1][0]
    off = [s for s in seen if s["t"] >= mark["inject"] and s["state"].get("disengage_reason") == "echo_stale"]
    assert off, ("no echo_stale after GAP_RUN_MAX skips", sorted({str(s["state"].get("disengage_reason"))
                                                                  for s in seen if s["t"] >= mark["inject"]}))
    # Both gates are EchoGates: the session echo (ego speed, read first in the tick) and the
    # engaged link gate. Whichever reads the run first names echo_stale; the other may already
    # be reset to off. The read that did it carries the gap-run signature.
    gates = {name: off[0]["state"].get(name) for name in ("ego_echo", "echo")}
    print(f"  disengage tick (skip echoes {[k for k, _g in run]}): {gates}")
    hit = [name for name, tele in gates.items() if isinstance(tele, dict) and tele.get("status") == "stale"
           and tele.get("seq") == last and int(tele.get("skipped") or 0) >= 1 and tele.get("since_ms") == 0.0]
    assert hit, ("no gate read stale at the last skip with since_ms 0 and skipped >= 1", last, gates)
    T._refusal([s for s in seen if s["t"] >= mark["inject"]], "echo_stale", "gap run")

    # 3. #130 wiring: the rate meter runs only while engaged on the echo bus, its session stats
    # ride on gvd_state.echo.rates every tick, and the disengage writes the summary file.
    rates = [(s["t"], s["state"]["echo"].get("rates")) for s in seen if isinstance(s["state"].get("echo"), dict)]
    assert rates and all(isinstance(r, dict) for _t, r in rates), ("echo.rates missing from gvd_state", rates[:2])
    before_on = [r["ticks"] for t, r in rates if t < mark["on"]]
    assert all(n == 0 for n in before_on), ("meter counted ticks before engage", before_on[:5])
    live = [r for t, r in rates if mark["control"] <= t <= mark["inject"]]
    assert live and live[-1]["ticks"] > live[0]["ticks"] and live[-1]["fresh"] > 0, ("meter idle while engaged", live[:1], live[-1:])
    assert live[-1]["longest_gap_run"] == GAP_RUN_MAX - 1, ("control run longest gap run", live[-1])
    after = [r["ticks"] for t, r in rates if t >= off[0]["t"] + 0.2]
    assert after and len(set(after)) == 1, ("meter kept counting after the disengage", after[:5])
    f = mark.get("rates_file")
    assert isinstance(f, dict) and f.get("written_at") == "disengaged", ("no echo rate summary written on disengage", f)
    # The read that disengaged (whichever gate saw it first) is counted once, as a gap-run trip.
    assert f["engagements"] == 1 and f["ticks"] == after[0], f
    assert f["longest_gap_run"] == GAP_RUN_MAX and f["stale_gap_run"] == 1 and f["stale_timer"] == 0, f
    print(f"  echo rates file: {f}")


def _run_exit_engaged() -> tuple[list[dict], dict]:
    """Engage on clean echoes, then end the session while still engaged (normal shutdown)."""
    mark: dict = {}
    with isolated_home(prefix="gvd-rates-exit-"):
        write_engage_flag(False)
        mod = _SkipMod()

        def step(t: float) -> None:
            if "on" not in mark and t >= ENGAGE_AT_S:
                mark["on"] = t
                write_engage_flag(True)

        def until(snap: dict) -> bool:
            if snap["state"].get("engaged") is True:
                mark.setdefault("live", snap["t"])
            return "live" in mark and snap["t"] >= mark["live"] + 2.0

        seen = T._session(HANG_GUARD_S, mod, step, until=until, clock=SimClock(), graceful=True)
        rp = echo_rates_path()
        mark["rates_file"] = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    return seen, mark


def check_exit_while_engaged_writes_summary() -> None:
    # #130 / Skeptic faefbdf Minor: the supervisor exits while engaged; the exit path writes the summary.
    seen, mark = _run_exit_engaged()
    assert "live" in mark, ("never engaged", sorted({str(s["state"].get("disengage_reason")) for s in seen}))
    dropped = [(round(s["t"], 2), s["state"].get("disengage_reason")) for s in seen
               if s["t"] >= mark["live"] and s["state"].get("engaged") is not True]
    assert not dropped, ("disengaged before the exit", dropped[:3])
    f = mark.get("rates_file")
    assert isinstance(f, dict) and f.get("written_at") == "exit", ("no echo rate summary written at exit", f)
    assert f["engagements"] == 1 and f["ticks"] > 0 and f["fresh"] > 0, f
    assert f["stale_gap_run"] == 0 and f["stale_timer"] == 0 and f["gap_reads"] == 0, f
    # The meter steps on the supervisor's time.monotonic() while this harness runs the gate on
    # the fake mod's clock, so the rate here is wall-paced. Its exact value is pinned by
    # test_echo_rates.check_echo_hz_exact; this check owns the exit write.
    assert f["echo_hz"] is not None and f["echo_hz"] > 0, f
    print(f"  echo rates file at exit: {f}")


CHECKS = (check_gap_run_disengages_supervisor, check_exit_while_engaged_writes_summary)


def main() -> None:
    failed: list[str] = []
    for fn in CHECKS:
        try:
            fn()
            print(f"{fn.__name__}: ok", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append(fn.__name__)
            kind = "FAIL" if isinstance(exc, AssertionError) else f"ERROR {type(exc).__name__}"
            print(f"{fn.__name__}: {kind} {exc!r}"[:2000], flush=True)
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
    if failed:
        raise SystemExit("test_gap_run_disengage failed: " + ", ".join(failed))
    print("test_gap_run_disengage: OK")


if __name__ == "__main__":
    main()
