#!/usr/bin/env python3
"""``--traffic N`` must place cars or fail loudly (non-zero exit with a reason line).

IQU45 loopprof 2026-12-02: ``--map west_coast_usa --traffic 2`` (single level) recorded 0 cars on
6677 ticks and exited 0. Cars come only from the deck spawn, which a ``--maps`` rotation takes at
each segment start and a single-level run never does. Offline; reuses the collector mocks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scripts.test_collect_spawn_fix as sf  # noqa: E402
import scripts.test_collect_stops as tcs  # noqa: E402
from python.collect.spawn_mix import CITY, HIGHWAY, RAMP  # noqa: E402
from python.collect.traffic_gate import TrafficGate, traffic_unplaceable_reason  # noqa: E402

CAR = {"name": "gvd_traffic_0", "id": 7, "pos": [0.4, 40.0, 0.5], "vel": [0.0, 8.0, 0.0], "dir": [0.0, 1.0, 0.0]}


def _stops(text: str) -> list[str]:
    return [x for x in text.splitlines() if x.startswith("collect stop")]


def check_helpers() -> None:
    assert traffic_unplaceable_reason(None, ()) is None  # flag absent: old default, no failure
    assert traffic_unplaceable_reason(0, ()) is None
    assert traffic_unplaceable_reason(2, ("west_coast_usa",)) is None
    why = traffic_unplaceable_reason(2, ())
    assert why and "--maps" in why and "--traffic 0" in why, why
    assert traffic_unplaceable_reason(1, ()) is not None  # bare --traffic is 1
    g = TrafficGate(seen_within_s=10.0)
    assert g.unseen_reason(99.0) is None  # nothing asked
    g.placement(0, 0, 0.0)
    assert g.placements == 0 and not g.first_placement_empty(0, 0)
    assert g.first_placement_empty(2, 0) is False  # counted only after placement()
    g.placement(2, 0, 1.0)
    assert g.first_placement_empty(2, 0) and g.first_placed_s is None
    g.placement(2, 2, 5.0)
    assert not g.first_placement_empty(2, 0) and g.first_placed_s == 5.0
    assert g.unseen_reason(99.0) is None  # no parsed read yet: cannot say
    g.read(0)
    assert g.unseen_reason(14.9) is None and "n_traffic stayed 0" in (g.unseen_reason(15.0) or "")
    g.read(1)
    assert g.unseen_reason(99.0) is None  # a car was seen
    print("traffic gate helpers ok")


def _single_level(extra: list[str]):
    calls = {"n": 0}
    return tcs._with_west_deck(
        tcs._stub_enter(calls, fail_from=99),
        lambda: sf._run_collector({"speed_at": lambda n: 10.0, "stop_at": 200}, ["--map", "west_coast_usa"] + extra),
    )


def check_single_level_traffic_fails_at_startup() -> None:
    code, text, out = _single_level(["--no-vary-env", "--no-excursions", "--traffic", "2", "--minutes", "1"])
    stops = _stops(text)
    assert code == 2, (code, text[-2500:])
    assert len(stops) == 1 and stops[0].startswith("collect stop reason=traffic_unplaceable --traffic 2 places no cars without --maps"), stops
    assert "collect first tick" not in text and "collect cameras live" not in text, text[-2000:]  # failed before any recording
    print(f"single-level --traffic 2: exit {code}: {stops[0][:110]}")
    # Unchanged: no --traffic flag and an explicit 0 still run single-level, exit 0.
    for extra in ([], ["--traffic", "0"]):
        code, text, out = _single_level(["--no-vary-env", "--no-excursions", "--minutes", "1"] + extra)
        assert code == 0 and "traffic_unplaceable" not in text, (extra, code, text[-1500:])
    print("single-level without --traffic or with --traffic 0 still exits 0")


def _rotation(extra: list[str], pools: dict | None = None, stop_at: int = 200, lua=None):
    prev = sf._Bng.queue_lua_command
    if lua is not None:
        sf._Bng.queue_lua_command = lua
    try:
        return sf._run_west_coast(sf._Paint(lambda x, y: x > 1000.0), pools or sf._west_pools(),
                                  ["--traffic", "2", "--minutes", "1"] + extra, stop_at)
    finally:
        sf._Bng.queue_lua_command = prev


def check_rotation_logs_requested_placed() -> None:
    code, text, out = _rotation([])
    assert code == 0, text[-2500:]
    lines = [x for x in text.splitlines() if x.startswith("collect traffic requested=")]
    assert lines and lines[0] == "collect traffic requested=2 placed=2 segment=west_coast_usa#0", lines
    print(f"rotation: {lines[0]}")


def check_first_spawn_with_no_cars_fails() -> None:
    short = [sf._road(f"s{j}", [(5000 + 50 * j, 0), (5000 + 50 * j, 12)]) for j in range(12)]
    pools = {CITY: [sf._road("here", [(0.4, -300), (0.4, 600)])] + short, HIGHWAY: [], RAMP: []}
    code, text, out = _rotation([], pools)
    placed0 = [x for x in text.splitlines() if x.startswith("collect traffic requested=2 placed=0")]
    assert placed0, text[-3000:]
    assert code == 2, (code, text[-3000:])
    stops = _stops(text)
    assert any("--traffic 2 placed 0 cars at the first spawn" in x for x in stops), stops
    status = json.loads((out / "collect.json").read_text(encoding="utf-8"))
    assert status["stop_reason"] == "spawn_failed" and status["stop_code"] == 2, status
    print(f"first spawn placed none: exit {code}; {placed0[0]}")


def _lua(reply):
    def fn(self, command, *args):
        self.commands.append(command)
        return reply if args and args[0] else None  # only the reading calls (response=True) get a reply

    return fn


def check_cars_never_read_fails() -> None:
    code, text, out = _rotation([], stop_at=400, lua=_lua("[]"))
    stops = _stops(text)
    assert code == 2, (code, text[-3000:])
    assert any("placed=2 of requested=2 but n_traffic stayed 0" in x for x in stops), stops
    status = json.loads((out / "collect.json").read_text(encoding="utf-8"))
    assert status["stop_reason"] == "traffic_missing" and status["stop_code"] == 2, status
    print(f"placed cars never read: exit {code}: {stops[0][:130]}")


def check_cars_read_keeps_running() -> None:
    code, text, out = _rotation([], stop_at=400, lua=_lua(json.dumps([CAR])))
    assert code == 0 and "traffic_missing" not in text, (code, text[-3000:])
    print(f"cars read: exit {code}, no traffic_missing")


def main() -> None:
    check_helpers()
    check_single_level_traffic_fails_at_startup()
    check_rotation_logs_requested_placed()
    check_first_spawn_with_no_cars_fails()
    check_cars_never_read_fails()
    check_cars_read_keeps_running()
    print("traffic placed ok")


if __name__ == "__main__":
    main()
