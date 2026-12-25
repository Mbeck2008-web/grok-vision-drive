#!/usr/bin/env python3
"""Open Supervisor button: GVD app UI contract, gvd_main Lua request, host launcher guards.

Standalone (no pytest import), poison-pytest safe, cp1252 safe.
Run: python3 scripts/test_ui_open_supervisor.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP = ROOT / "beamng_mod" / "ui" / "modules" / "apps" / "GVD"
LUA = ROOT / "beamng_mod" / "lua" / "ge" / "extensions" / "gvd" / "main.lua"
LAUNCHER = ROOT / "python" / "runtime" / "supervisor_launcher.py"

from python.runtime import supervisor_launcher as sl  # noqa: E402

NOW = 1_800_000_000.0


def _req(bus: Path, **kw) -> Path:
    body = {"action": "open_supervisor", "seq": 1, "ts": NOW, "product": "drive"}
    body.update(kw)
    p = bus / sl.REQUEST_NAME
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


class Spy:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path]] = []
        self.focus_calls = 0

    def spawn(self, script: Path, root: Path) -> bool:
        self.calls.append((Path(script), Path(root)))
        return True

    def focus(self) -> bool:
        self.focus_calls += 1
        return False


def _mk(tmp: Path, **kw):
    bus = tmp / "bus"
    bus.mkdir(exist_ok=True)
    repo = tmp / "repo"
    repo.mkdir(exist_ok=True)
    (repo / "play_gvd.bat").write_text("@echo off\r\n", encoding="ascii")
    (repo / "play_gvd_tech.bat").write_text("@echo off\r\n", encoding="ascii")
    spy = Spy()
    ln = sl.Launcher([bus], repo, spawn=spy.spawn, focus=spy.focus, **kw)
    return bus, repo, spy, ln


# ---------------------------------------------------------------- UI contract
def test_ui_contract() -> None:
    html = (APP / "app.html").read_text(encoding="utf-8")
    js = (APP / "app.js").read_text(encoding="utf-8")
    lua = LUA.read_text(encoding="utf-8")
    m = re.search(r'<button[^>]*class="gvd-launch[^"]*"[^>]*ng-click="openSupervisor\(\)"[^>]*>(.*?)</button>', html, re.S)
    assert m, "app.html: Open Supervisor button with ng-click=openSupervisor() missing"
    assert "OPEN SUPERVISOR" in m.group(1), "button label OPEN SUPERVISOR missing"
    assert "SUPERVISOR LIVE" in m.group(1) and "ui.link === 'live'" in m.group(1), "live label missing"
    assert "launchNote" in m.group(1), "status feedback (launchNote) missing"
    assert ".gvd-launch" in html and "var(--ice" in html.split(".gvd-launch {", 1)[1][:400], "ice-blue style missing"
    fn = re.search(r"scope\.openSupervisor = function \(\) \{(.*?)\n      \};", js, re.S)
    assert fn, "app.js: scope.openSupervisor missing"
    body = fn.group(1)
    assert "gvdLua('requestOpenSupervisor()')" in body, "openSupervisor must call gvdLua('requestOpenSupervisor()')"
    assert "< 2000" in body and "return;" in body, "client debounce ~2 s missing"
    assert "Launching..." in body, "Launching... feedback missing"
    assert "function M.requestOpenSupervisor()" in lua, "main.lua requestOpenSupervisor missing"
    for path in (APP / "app.html", APP / "app.js"):
        bad = [c for c in path.read_text(encoding="utf-8") if ord(c) > 127]
        assert not bad, f"{path.name}: non-ASCII {sorted(set(bad))!r}"
    node = shutil.which("node")
    if node:
        r = subprocess.run([node, "--check", str(APP / "app.js")], capture_output=True, text=True)
        assert r.returncode == 0, "node --check app.js: " + r.stderr


# ---------------------------------------------------------------- Lua
LUA_HARNESS = r'''
local user = assert(os.getenv('GVD_TEST_USER'))
local product = os.getenv('GVD_TEST_PRODUCT') or 'drive'
function log() end
local realOpen = io.open
local function disk(path)
  local p = tostring(path or ''):gsub('\\', '/')
  local name = p:match('([^/]+)$')
  if name and p:find('Documents/GVD', 1, true) then return user .. '/Documents/GVD/' .. name end
  return nil
end
function writeFile(path, data)
  local d = disk(path); if not d then return false end
  local f = realOpen(d, 'wb'); if not f then return false end
  f:write(data); f:close(); return true
end
function readFile(path)
  local d = disk(path); if not d then return nil end
  local f = realOpen(d, 'rb'); if not f then return nil end
  local s = f:read('*a'); f:close(); return s
end
FS = {
  directoryCreate = function() end,
  getUserPath = function() return 'C:/Users/N/AppData/Local/BeamNG/BeamNG.' .. product .. '/current' end,
}
guihooks = { trigger = function() end }
local M = dofile('beamng_mod/lua/ge/extensions/gvd/main.lua')
assert(type(M.requestOpenSupervisor) == 'function', 'requestOpenSupervisor missing')
local clock = 1000
M.setWallClockForTest(nil)
os.time = function() return clock end
local r1 = M.requestOpenSupervisor()
local r2 = M.requestOpenSupervisor()   -- same second: cooldown
clock = 1001
local r3 = M.requestOpenSupervisor()   -- 1 s later: still cooldown
clock = 1002
local r4 = M.requestOpenSupervisor()   -- 2 s later: allowed
print(string.format('R %s %s %s %s', tostring(r1), tostring(r2), tostring(r3), tostring(r4)))
'''


def _lua_exe() -> str | None:
    return shutil.which("lua5.1") or shutil.which("lua")


def test_lua() -> None:
    exe = _lua_exe()
    r = subprocess.run([exe or "lua5.1", "-e", "assert(loadfile([[" + str(LUA) + "]]))"],
                       capture_output=True, text=True) if exe else None
    if exe:
        assert r.returncode == 0, "main.lua syntax: " + r.stderr
    else:
        print("skip lua: no lua5.1")
        return
    for product in ("drive", "tech"):
        with tempfile.TemporaryDirectory() as td:
            bus = Path(td) / "Documents" / "GVD"
            bus.mkdir(parents=True)
            harness = Path(td) / "h.lua"
            harness.write_text(LUA_HARNESS, encoding="ascii")
            env = dict(os.environ, GVD_TEST_USER=td, GVD_TEST_PRODUCT=product)
            env.pop("GVD_DOCS_DIR", None)
            p = subprocess.run([exe, str(harness)], cwd=str(ROOT), env=env, capture_output=True, text=True)
            assert p.returncode == 0, "lua harness: " + p.stderr
            assert "R true false false true" in p.stdout, "lua cooldown/returns: " + p.stdout
            data = json.loads((bus / "gvd_launch_supervisor.json").read_text(encoding="utf-8"))
            assert data["action"] == "open_supervisor", data
            assert data["seq"] == 2, ("seq must be monotonic across writes", data)
            assert data["ts"] == 1002, data
            assert data["product"] == product, data
            assert not (bus / "gvd_launch_supervisor.json.tmp").exists(), "atomic tmp left behind"
            req, why = sl.read_request(bus / "gvd_launch_supervisor.json")
            assert req is not None, ("launcher rejects Lua output", why)


# ---------------------------------------------------------------- launcher validation
def test_valid_drive_and_tech() -> None:
    for product, name in (("drive", "play_gvd.bat"), ("tech", "play_gvd_tech.bat")):
        with tempfile.TemporaryDirectory() as td:
            bus, repo, spy, ln = _mk(Path(td))
            p = _req(bus, product=product)
            assert ln.poll(NOW) == ["launched"], product
            assert len(spy.calls) == 1 and spy.calls[0][0] == (repo / name).resolve(), spy.calls
            assert not p.exists(), "handled request must be consumed"


def test_tech_falls_back_to_drive_script() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        (repo / "play_gvd_tech.bat").unlink()
        _req(bus, product="tech")
        assert ln.poll(NOW) == ["launched"]
        assert spy.calls[0][0].name == "play_gvd.bat"


def test_script_must_live_inside_repo() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        outside = Path(td) / "outside.bat"
        outside.write_text("@echo off\r\n", encoding="ascii")
        (repo / "play_gvd.bat").unlink()
        try:
            (repo / "play_gvd.bat").symlink_to(outside)
        except (OSError, NotImplementedError):
            return
        _req(bus)
        assert ln.poll(NOW) == ["no_script"]
        assert spy.calls == []


def test_spawn_uses_shell_false_and_fixed_argv() -> None:
    seen = {}
    real = subprocess.Popen

    class Fake:
        def __init__(self, argv, **kw):
            seen["argv"] = list(argv)
            seen["kw"] = kw

    subprocess.Popen = Fake
    try:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            script = repo / "play_gvd.bat"
            script.write_text("@echo off", encoding="ascii")
            assert sl.spawn_script(script, repo) is True
    finally:
        subprocess.Popen = real
    assert seen["kw"].get("shell") is False, seen
    argv = seen["argv"]
    assert argv[0].lower().endswith("cmd.exe") and str(script) in argv, argv
    assert all(isinstance(a, str) for a in argv)


def test_rejections() -> None:
    cases = {
        "unknown_action": json.dumps({"action": "rm_rf", "seq": 1, "ts": NOW, "product": "drive"}),
        "missing_action": json.dumps({"seq": 1, "ts": NOW}),
        "list": json.dumps([{"action": "open_supervisor", "seq": 1, "ts": NOW}]),
        "string": json.dumps("open_supervisor"),
        "nan": '{"action":"open_supervisor","seq":1,"ts":NaN,"product":"drive"}',
        "inf": '{"action":"open_supervisor","seq":1,"ts":Infinity,"product":"drive"}',
        "ninf": '{"action":"open_supervisor","seq":1,"ts":-Infinity,"product":"drive"}',
        "nan_extra": '{"action":"open_supervisor","seq":1,"ts":%d,"extra":NaN}' % NOW,
        "inf_extra": '{"action":"open_supervisor","seq":1,"ts":%d,"extra":[Infinity]}' % NOW,
        "nan_seq": '{"action":"open_supervisor","seq":NaN,"ts":%d}' % NOW,
        "bad_json": "{not json",
        "seq_float": json.dumps({"action": "open_supervisor", "seq": 1.5, "ts": NOW}),
        "seq_str": json.dumps({"action": "open_supervisor", "seq": "1", "ts": NOW}),
        "seq_bool": json.dumps({"action": "open_supervisor", "seq": True, "ts": NOW}),
        "seq_missing": json.dumps({"action": "open_supervisor", "ts": NOW}),
        "ts_str": json.dumps({"action": "open_supervisor", "seq": 1, "ts": "now"}),
        "ts_missing": json.dumps({"action": "open_supervisor", "seq": 1}),
        "ts_bool": json.dumps({"action": "open_supervisor", "seq": 1, "ts": True}),
        "bad_product": json.dumps({"action": "open_supervisor", "seq": 1, "ts": NOW,
                                   "product": "drive\" & calc"}),
        "stale": json.dumps({"action": "open_supervisor", "seq": 1, "ts": NOW - 31}),
        "future": json.dumps({"action": "open_supervisor", "seq": 1, "ts": NOW + 31}),
    }
    for name, text in cases.items():
        with tempfile.TemporaryDirectory() as td:
            bus, repo, spy, ln = _mk(Path(td))
            p = bus / sl.REQUEST_NAME
            p.write_text(text, encoding="utf-8")
            res = ln.poll(NOW)[0]
            assert res.startswith("rejected"), (name, res)
            assert spy.calls == [], (name, "spawned")
            assert not p.exists(), (name, "rejected request not consumed")
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        p = bus / sl.REQUEST_NAME
        pad = " " * 9000
        p.write_text('{"action":"open_supervisor","seq":1,"ts":%d,"pad":"%s"}' % (NOW, pad), encoding="utf-8")
        assert ln.poll(NOW) == ["rejected:oversized"]
        assert spy.calls == [] and not p.exists()
    # Boundary: exactly at max age is still accepted.
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        _req(bus, ts=NOW - 30)
        assert ln.poll(NOW) == ["launched"]


def test_duplicate_and_cooldown() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td), cooldown_s=5.0)
        body = json.dumps({"action": "open_supervisor", "seq": 7, "ts": NOW, "product": "drive"})
        (bus / sl.REQUEST_NAME).write_text(body, encoding="utf-8")
        assert ln.poll(NOW) == ["launched"]
        # Same request reappears (unlink race / replay): no second spawn.
        (bus / sl.REQUEST_NAME).write_text(body, encoding="utf-8")
        assert ln.poll(NOW + 1) == ["duplicate"]
        assert len(spy.calls) == 1
        assert not (bus / sl.REQUEST_NAME).exists()
        # New click inside cooldown: held, not spawned, kept for later.
        _req(bus, seq=8, ts=NOW + 2)
        assert ln.poll(NOW + 2) == ["cooldown"]
        assert len(spy.calls) == 1
        assert (bus / sl.REQUEST_NAME).exists()
        # After cooldown the held request launches once.
        assert ln.poll(NOW + 6) == ["launched"]
        assert len(spy.calls) == 2


def test_already_live() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        (bus / sl.STATE_NAME).write_text(json.dumps({"heartbeat_mtime": NOW - 1.0}), encoding="utf-8")
        p = _req(bus)
        assert ln.poll(NOW) == ["already_live"]
        assert spy.calls == [] and spy.focus_calls == 1
        assert not p.exists()
    # Stale heartbeat: supervisor is not live, so launch.
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        (bus / sl.STATE_NAME).write_text(json.dumps({"heartbeat_mtime": NOW - 60}), encoding="utf-8")
        _req(bus)
        assert ln.poll(NOW) == ["launched"]
        assert len(spy.calls) == 1
    # heartbeat_unix fallback.
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        (bus / sl.STATE_NAME).write_text(json.dumps({"heartbeat_unix": int(NOW)}), encoding="utf-8")
        _req(bus)
        assert ln.poll(NOW) == ["already_live"]
    # Corrupt state is not "live".
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        (bus / sl.STATE_NAME).write_text('{"heartbeat_mtime":NaN}', encoding="utf-8")
        _req(bus)
        assert ln.poll(NOW) == ["launched"]


def test_restart_does_not_replay() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        _req(bus)
        assert ln.poll(NOW) == ["launched"]
        spy2 = Spy()
        ln2 = sl.Launcher([bus], repo, spawn=spy2.spawn, focus=spy2.focus)
        assert ln2.poll(NOW + 1) == ["none"]
        assert spy2.calls == []


def test_focus_never_fails_off_windows() -> None:
    if sys.platform != "win32":
        assert sl.focus_supervisor_window() is False


def _cli(args, env=None):
    return subprocess.run([sys.executable, str(LAUNCHER)] + args, capture_output=True, text=True,
                          env=env, timeout=30)


def test_cli_once_and_dry_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        now = time.time()
        p = _req(bus, ts=now)
        r = _cli(["--bus-dir", str(bus), "--repo-root", str(repo), "--once", "--dry-run"])
        assert r.returncode == 0, r.stderr
        assert "dry_run" in r.stdout and "play_gvd.bat" in r.stdout, r.stdout
        assert p.exists(), "dry-run must not consume the request"
        r = _cli(["--bus-dir", str(bus), "--repo-root", str(repo), "--once"])
        assert r.returncode == 0, r.stderr
        # On Linux cmd.exe is absent: spawn fails cleanly, request kept. On Windows it launches.
        assert ("launched" in r.stdout) or ("spawn_failed" in r.stdout), r.stdout
        r = _cli(["--bus-dir", str(bus), "--repo-root", str(repo), "--once", "--poll-s", "nan"])
        assert r.returncode != 0, "nan poll must be rejected"
        r = _cli(["--help"])
        assert r.returncode == 0 and "--max-age-s" in r.stdout and "--cooldown-s" in r.stdout


def test_default_bus_dirs_use_paths_helper() -> None:
    with tempfile.TemporaryDirectory() as td:
        env_backup = dict(os.environ)
        try:
            os.environ["GVD_DOCS_DIR"] = td
            assert sl.default_bus_dirs() == [Path(td)]
            os.environ.pop("GVD_DOCS_DIR")
            os.environ["LOCALAPPDATA"] = td
            drive = Path(td).joinpath("BeamNG", "BeamNG.drive", "current", "Documents", "GVD")
            tech = Path(td).joinpath("BeamNG", "BeamNG.tech", "current", "Documents", "GVD")
            drive.mkdir(parents=True)
            tech.mkdir(parents=True)
            got = sl.default_bus_dirs()
            assert drive in got and tech in got, got
        finally:
            os.environ.clear()
            os.environ.update(env_backup)


def test_window_title_excludes_launcher() -> None:
    f = sl.is_supervisor_window_title
    for bad in ("GVD supervisor launcher", "gvd supervisor launcher", "GVD SUPERVISOR LAUNCHER",
                "GVD supervisor launch", "gvd supervisor launch", "Administrator: GVD supervisor launcher",
                "GVD Play", "GVD Tech", "", "BeamNG.drive"):
        assert f(bad) is False, bad
    for good in ("GVD supervisor", "gvd supervisor", "Administrator: GVD supervisor",
                 "GVD VISION", "GVD VISION - REALITY VIEW"):
        assert f(good) is True, good
    assert f(None) is False  # type: ignore[arg-type]
    src = LAUNCHER.read_text(encoding="utf-8")
    assert "is_supervisor_window_title(buf.value)" in src, "focus must use the title helper"
    bat = (ROOT / "start_gvd_launcher.bat").read_text(encoding="ascii")
    assert "title GVD supervisor launcher" in bat and f("GVD supervisor launcher") is False


def _same(p: Path, before: bytes) -> bool:
    return p.exists() and p.read_bytes() == before


def test_dry_run_never_removes_any_branch() -> None:
    def check(name, setup, expect):
        with tempfile.TemporaryDirectory() as td:
            bus, repo, spy, ln = _mk(Path(td), dry_run=True)
            p = setup(bus, repo, ln)
            before = p.read_bytes()
            res = ln.poll(NOW)[0]
            assert res == expect or (expect == "rejected" and res.startswith("rejected")), (name, res)
            assert _same(p, before), (name, "dry-run removed or changed the request")
            assert spy.calls == [], (name, "dry-run spawned")
            assert spy.focus_calls == 0, (name, "dry-run focused")

    def valid(bus, repo, ln):
        return _req(bus)

    def bad_json(bus, repo, ln):
        p = bus / sl.REQUEST_NAME
        p.write_text("{not json", encoding="utf-8")
        return p

    def unknown(bus, repo, ln):
        return _req(bus, action="rm_rf")

    def oversized(bus, repo, ln):
        p = bus / sl.REQUEST_NAME
        p.write_text('{"action":"open_supervisor","seq":1,"ts":%d,"pad":"%s"}' % (NOW, " " * 9000),
                     encoding="utf-8")
        return p

    def stale(bus, repo, ln):
        return _req(bus, ts=NOW - 31)

    def future(bus, repo, ln):
        return _req(bus, ts=NOW + 31)

    def duplicate(bus, repo, ln):
        ln.handled[bus] = {(1, NOW)}
        return _req(bus)

    def already_live(bus, repo, ln):
        (bus / sl.STATE_NAME).write_text(json.dumps({"heartbeat_mtime": NOW - 1.0}), encoding="utf-8")
        return _req(bus)

    def no_script(bus, repo, ln):
        (repo / "play_gvd.bat").unlink()
        (repo / "play_gvd_tech.bat").unlink()
        return _req(bus)

    def cooldown(bus, repo, ln):
        ln.last_spawn[bus] = NOW - 1.0
        return _req(bus, seq=9)

    check("valid", valid, "dry_run")
    check("bad_json", bad_json, "rejected")
    check("unknown_action", unknown, "rejected")
    check("oversized", oversized, "rejected")
    check("stale", stale, "rejected:stale")
    check("future", future, "rejected:stale")
    check("duplicate", duplicate, "duplicate")
    check("already_live", already_live, "already_live")
    check("no_script", no_script, "no_script")
    check("cooldown", cooldown, "cooldown")
    # CLI --dry-run on a rejected request also leaves it on disk.
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        p = bus / sl.REQUEST_NAME
        p.write_text("{not json", encoding="utf-8")
        r = _cli(["--bus-dir", str(bus), "--repo-root", str(repo), "--once", "--dry-run"])
        assert r.returncode == 0, r.stderr
        assert p.exists() and p.read_text(encoding="utf-8") == "{not json", "CLI dry-run removed bad JSON"
    # Non-dry-run still consumes (no regression of consume-once).
    with tempfile.TemporaryDirectory() as td:
        bus, repo, spy, ln = _mk(Path(td))
        p = bus / sl.REQUEST_NAME
        p.write_text("{not json", encoding="utf-8")
        assert ln.poll(NOW) == ["rejected:bad_json"] and not p.exists()


def test_bat_wrapper() -> None:
    bat = ROOT / "start_gvd_launcher.bat"
    text = bat.read_bytes()
    assert b"supervisor_launcher.py" in text
    assert b"\r\n" in text
    text.decode("ascii")


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {t.__name__}")
    print(f"test_ui_open_supervisor: {len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
