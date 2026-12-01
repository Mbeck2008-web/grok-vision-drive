#!/usr/bin/env python3
"""#126: the mod's command-stream dead-man, checked against its spec, not its code (no BeamNG).

Spec (docs: /workspace/shared-cache/gvd-126-deadman.md, issue #126 + critic ruling):

* G1 stale -> brake. While engaged in-game, once no new ``seq`` has arrived for
  ``CMD_STALE_S`` the mod holds the car: steer 0, throttle 0, park brake 1. No gating on the
  last file's ``heartbeat_only``, a missing ``heartbeat_mtime``, the file being missing / empty /
  torn / not JSON, or the car's speed. The one thing that is not a dead driver is a parseable
  ``engaged: false``: the supervisor's clean hands-off releases and never brakes (``check_handoff``,
  the contract test_tech_supervisor_deadman already pins).
* G2 dead -> release + disengage. Once stale for ``CMD_DEAD_S`` (or the file is a leftover from
  an old session) the mod releases, disengages and writes gvd_engage.json engaged=false, whether
  or not it was holding the car. Never stuck engaged with nothing driving.
* G4 staleness is frame time: a wall clock jump backward does not delay either.

Runs the real main.lua in ``scripts/gvd_lua_sim.lua``. The harness plays the supervisor by
writing gvd_cmd.json itself, then stops (or leaves a bad file) and steps the mod at 20 ms
frames. Limits come from main.lua's constants: the hold must start in
[CMD_STALE_S, CMD_STALE_S + CMD_POLL_S + dt] after the last new seq the mod saw and the disengage by
CMD_DEAD_S + CMD_POLL_S + dt; the hold must come before the disengage.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import isolated_env  # noqa: E402

MAIN_LUA = ROOT / "beamng_mod" / "lua" / "ge" / "extensions" / "gvd" / "main.lua"
SIM_LUA = ROOT / "scripts" / "gvd_lua_sim.lua"
DT = 0.02
WALL0 = 1_800_000_000.0
SPEEDS = (0.0, 15.0, 40.0)  # parked, the issue's 15 m/s, motorway


def _const(name: str) -> float:
    m = re.search(rf"local {name}\s*=\s*([0-9.]+)", MAIN_LUA.read_text(encoding="utf-8"))
    assert m, name
    return float(m.group(1))


CMD_STALE_S = _const("CMD_STALE_S")
CMD_DEAD_S = _const("CMD_DEAD_S")
CMD_POLL_S = _const("CMD_POLL_S")


def _cmd(seq: int, wall: float, **kw) -> str:
    d = {"steer": 0.3, "throttle": 0.4, "brake": 0.0, "seq": seq, "engaged": True,
         "heartbeat_mtime": wall, "reason": "ok"}
    d.update(kw)
    return json.dumps({k: v for k, v in d.items() if v is not None})


# Last thing the dead supervisor leaves on disk. Each must end in hold -> disengage.
#   value: (text written as the final new seq, or None = no new write) ; "rm" = file deleted
def _final(kind: str, seq: int, wall: float):
    return {
        "last_good": None,  # supervisor just stops writing
        "engaged_false": _cmd(seq, wall, engaged=False, throttle=0.0),  # check_handoff only
        "heartbeat_only": _cmd(seq, wall, heartbeat_only=True),
        "no_heartbeat_mtime": _cmd(seq, wall, heartbeat_mtime=None),
        "deleted": "rm",
        "empty": "",
        "torn": _cmd(seq, wall)[:23],
        "not_json": "\x00\x00garbage",
    }[kind]


FINALS = ("last_good", "heartbeat_only", "no_heartbeat_mtime", "deleted", "empty", "torn", "not_json")


class Sim:
    def __init__(self) -> None:
        lua = shutil.which("lua5.1") or shutil.which("lua")
        assert lua, "lua5.1 is not on PATH (the mod harness needs it; not a skip)"
        self.root = Path(tempfile.mkdtemp(prefix="gvd-126-"))
        env = isolated_env(os.environ, self.root)
        env["GVD_PRODUCT"] = "drive"
        user = Path(env["LOCALAPPDATA"]) / "BeamNG" / "BeamNG.drive" / "current"
        self.bus = user / "Documents" / "GVD"
        self.bus.mkdir(parents=True, exist_ok=True)
        self.cmd = self.bus / "gvd_cmd.json"
        self.p = subprocess.Popen([lua, str(SIM_LUA)], cwd=str(ROOT), env={**env, "GVD_SIM_USER": str(user)},
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self.lua_bus = None
        self.read()

    def read(self):
        ev, st = [], False
        while True:
            line = self.p.stdout.readline()
            assert line, "gvd_lua_sim.lua exited"
            parts = line.split()
            if parts[0] == "ok":
                return ev, st
            if parts[0] == "ev":
                ev.append((parts[1], float(parts[2])))
            elif parts[0] == "st":
                st = parts[1] == "1"

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.read()

    def write(self, text: str) -> None:
        if text == "rm":
            self.cmd.unlink(missing_ok=True)
        else:
            self.cmd.write_text(text, encoding="utf-8")

    def beat(self, wall: float, seq: int) -> None:
        """The supervisor's state writer stays alive: only the cmd stream dies (no other rescue)."""
        if self.lua_bus is None:
            link = json.loads((self.bus / "gvd_link.json").read_text(encoding="utf-8"))
            self.lua_bus = link["lua_bus"]
        (self.bus / "gvd_state.json").write_text(json.dumps({
            "engaged": True, "disengage_reason": "none", "heartbeat_mtime": wall, "policy": "modular",
            "loop_hz": 15, "python_bus": self.lua_bus, "lua_bus": self.lua_bus, "product": "drive",
            "cmd_seq": seq}), encoding="utf-8")

    def engage_file(self) -> str:
        p = self.bus / "gvd_engage.json"
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def close(self) -> None:
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()
        shutil.rmtree(self.root, ignore_errors=True)


def run_case(final: str, speed: float, wall_jump: float = 0.0) -> dict:
    sim = Sim()
    try:
        sim.send(f"speed {speed}")
        wall = WALL0
        seq = 1
        sim.write(_cmd(seq, wall))
        sim.beat(wall, seq)
        sim.send(f"step {DT!r} {wall!r}")
        _, st = sim.send("engage")
        assert st, "Alt+G in the sim did not engage"
        drove = False
        for _ in range(10):  # 0.5 s of live driving; one mod poll per frame, each sees a new seq
            seq += 1
            sim.write(_cmd(seq, wall))
            sim.beat(wall, seq)
            wall += CMD_POLL_S
            ev, st = sim.send(f"step {CMD_POLL_S!r} {wall!r}")
            drove |= any(k == "throttle" and abs(v - 0.4) < 1e-3 for k, v in ev)
        assert drove and st, f"{final}@{speed}: never drove before the stall"
        f = _final(final, seq + 1, wall)
        if f is not None:
            sim.write(f)  # the supervisor's last act (a new seq when it parses), then silence
        wall += wall_jump
        t = 0.0
        hold_t = dis_t = None
        applied_after_hold = False
        while t < CMD_DEAD_S + 1.0:
            sim.beat(wall, seq)
            wall += DT
            t += DT
            ev, st = sim.send(f"step {DT!r} {wall!r}")
            for k, v in ev:
                if hold_t is None and k == "parkingbrake" and v > 0.99:
                    hold_t = t
                if hold_t is not None and dis_t is None and k == "throttle" and v > 1e-3:
                    applied_after_hold = True
            if dis_t is None and not st:
                dis_t = t
        return {"hold_t": hold_t, "dis_t": dis_t, "engage_file": sim.engage_file(), "applied_after_hold": applied_after_hold}
    finally:
        sim.close()


def check_case(final: str, speed: float, wall_jump: float = 0.0) -> None:
    r = run_case(final, speed, wall_jump)
    tag = f"[{final} @ {speed:g} m/s, wall jump {wall_jump:+g} s]"
    # The last live frame was a poll that saw a new seq: staleness starts at t=0. A final write
    # that still parses is one more new seq, seen at the first stall poll (the first frame whose
    # summed dt reaches CMD_POLL_S), so staleness starts there instead.
    new_seq = final in ("heartbeat_only", "no_heartbeat_mtime")
    origin = math.ceil(CMD_POLL_S / DT - 1e-9) * DT if new_seq else 0.0
    lo_hold, hi_hold = origin + CMD_STALE_S, origin + CMD_STALE_S + CMD_POLL_S + DT + 1e-9
    hi_dis = origin + CMD_DEAD_S + CMD_POLL_S + DT + 1e-9
    assert r["hold_t"] is not None, f"{tag} G1: stream stale, no park-brake hold ever ({r})"
    assert lo_hold - 1e-9 <= r["hold_t"] <= hi_hold, f"{tag} G1: hold at {r['hold_t']:.3f}s, want [{lo_hold}, {hi_hold:.3f}]"
    assert not r["applied_after_hold"], f"{tag} G1: throttle applied after the hold started"
    assert r["dis_t"] is not None, f"{tag} G2: still engaged {CMD_DEAD_S + 1.0:.1f}s after the stream died ({r})"
    assert r["hold_t"] < r["dis_t"] <= hi_dis, f"{tag} G2: disengage at {r['dis_t']:.3f}s (hold {r['hold_t']:.3f}s), want ({r['hold_t']:.3f}, {hi_dis:.3f}]"
    assert '"engaged":false' in r["engage_file"].replace(" ", ""), f"{tag} G2: gvd_engage.json not written false: {r['engage_file']!r}"
    print(f"ok   {tag} hold {r['hold_t']:.2f}s, disengage {r['dis_t']:.2f}s", flush=True)


def check_handoff(speed: float) -> None:
    """Not the dead-man: a parseable engaged=false is the supervisor's clean hands-off (#125 rule:
    driver in control). It must release and never brake, before or after the stream goes quiet.
    Same contract as test_tech_supervisor_deadman.check_clean_disengage_then_silence (retail file)."""
    sim = Sim()
    try:
        sim.send(f"speed {speed}")
        wall, seq = WALL0, 1
        sim.write(_cmd(seq, wall))
        sim.beat(wall, seq)
        sim.send(f"step {CMD_POLL_S!r} {wall!r}")
        _, st = sim.send("engage")
        assert st
        for _ in range(10):
            seq += 1
            sim.write(_cmd(seq, wall))
            sim.beat(wall, seq)
            wall += CMD_POLL_S
            sim.send(f"step {CMD_POLL_S!r} {wall!r}")
        sim.write(_final("engaged_false", seq + 1, wall))
        t, bad, released = 0.0, [], False
        while t < CMD_DEAD_S + 1.0:
            sim.beat(wall, seq)
            wall += DT
            t += DT
            ev, _ = sim.send(f"step {DT!r} {wall!r}")
            released |= any(k == "throttle" and abs(v) < 1e-6 for k, v in ev)
            bad += [(round(t, 2), k, v) for k, v in ev if k in ("parkingbrake", "brake", "throttle") and v > 1e-6]
        tag = f"[handoff engaged=false @ {speed:g} m/s]"
        assert released, f"{tag} inputs never released"
        assert not bad, f"{tag} input after a clean hands-off: {bad[:3]}"
        assert "command_stream_dead" not in sim.engage_file(), f"{tag} {sim.engage_file()!r}"
        print(f"ok   {tag} released, no brake, no command_stream_dead", flush=True)
    finally:
        sim.close()


def check_leftover_at_engage() -> None:
    """G2/G5: Alt+G with only an old session's file on disk -> never applied, never stuck engaged."""
    sim = Sim()
    try:
        wall = WALL0
        sim.write(_cmd(7, wall - 100.0))
        sim.beat(wall, 7)
        sim.send(f"step {DT!r} {wall!r}")
        _, st = sim.send("engage")
        assert st, "Alt+G in the sim did not engage"
        t, dis_t, applied = 0.0, None, False
        while t < CMD_DEAD_S + 1.0:
            sim.beat(wall, 7)
            wall += DT
            t += DT
            ev, st = sim.send(f"step {DT!r} {wall!r}")
            applied |= any(k == "throttle" and v > 1e-3 for k, v in ev)
            if dis_t is None and not st:
                dis_t = t
        assert not applied, "G5: leftover cmd from an old session was applied"
        assert dis_t is not None and dis_t <= CMD_DEAD_S + CMD_POLL_S + 2 * DT, f"G2: stuck engaged on a leftover file (dis_t={dis_t})"
        assert '"engaged":false' in sim.engage_file().replace(" ", ""), f"G2: engage file not false: {sim.engage_file()!r}"
        print(f"ok   [leftover file at Alt+G] never applied, disengaged at {dis_t:.2f}s", flush=True)
    finally:
        sim.close()


def main() -> None:
    cases = [(check_case, (final, speed)) for final in FINALS for speed in SPEEDS]
    cases += [(check_case, ("last_good", 15.0, -3600.0)),  # G4: clock jumps back an hour mid-stall
              (check_case, ("heartbeat_only", 15.0, -3600.0)),
              (check_case, ("deleted", 15.0, -3600.0))]
    cases += [(check_handoff, (speed,)) for speed in SPEEDS]
    cases += [(check_leftover_at_engage, ())]
    failed = []
    for fn, args in cases:  # every case runs; one summary, so a fail-first run shows the whole gap
        try:
            fn(*args)
        except AssertionError as e:
            print(f"FAIL {e}", flush=True)
            failed.append(str(e))
    assert not failed, f"{len(failed)}/{len(cases)} dead-man cases failed"
    print(f"test_deadman_unconditional: OK ({len(cases)} cases)", flush=True)


def test_deadman_unconditional() -> None:
    main()


if __name__ == "__main__":
    main()
