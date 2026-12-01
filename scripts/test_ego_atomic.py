"""#123: gvd_ego.json torn reads.

The mod used to truncate gvd_ego.json in place, then write it, so a supervisor read could
land on an empty or cut-off file. Two halves are pinned here:

* Lua (scripts/test_m6_lua_cmd.lua section 16): the echo is written to gvd_ego.json.tmp and
  renamed over the target; never written in place while FS:renameFile exists.
* Python: read_ego_feedback() reads again (bounded, a few ms) when the file exists but does
  not parse yet, instead of dropping that tick's echo.

Run: python scripts/test_ego_atomic.py   (or pytest)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.control import actuate  # noqa: E402

GOOD = {"speed_mps": 6.5, "steering_input": 0.1, "throttle_input": 0.2, "brake_input": 0.0,
        "applied_seq": 12, "echo_seq": 3, "applying": True, "mtime": 0}


def _with_ego(texts: list[str]):
    """Real gvd_ego.json on disk; read_text returns `texts` in order (last one repeats)."""
    tmp = Path(tempfile.mkdtemp(prefix="gvd123_"))
    p = tmp / "gvd_ego.json"
    p.write_text(json.dumps(GOOD), encoding="utf-8")
    calls = {"n": 0}
    real = Path.read_text

    def fake_read_text(self, *a, **kw):
        if self == p:
            i = min(calls["n"], len(texts) - 1)
            calls["n"] += 1
            return texts[i]
        return real(self, *a, **kw)

    return tmp, p, calls, fake_read_text


def test_torn_ego_read_is_read_again() -> None:
    full = json.dumps(GOOD)
    for torn in ("", full[: len(full) // 2]):
        tmp, p, calls, fake = _with_ego([torn, full])
        try:
            with mock.patch.object(actuate, "ego_path", return_value=p), \
                 mock.patch.object(Path, "read_text", fake):
                fb = actuate.read_ego_feedback(now=time.time())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        assert fb is not None, f"torn read ({torn!r:.20}) dropped the echo for the tick"
        assert abs(fb.speed_mps - 6.5) < 1e-9 and fb.applied_seq == 12, fb


def test_persistently_bad_ego_is_none_and_bounded() -> None:
    tmp, p, calls, fake = _with_ego(["{\"speed_mps\": 6."])
    try:
        with mock.patch.object(actuate, "ego_path", return_value=p), \
             mock.patch.object(Path, "read_text", fake):
            t0 = time.perf_counter()
            fb = actuate.read_ego_feedback(now=time.time())
            dt = time.perf_counter() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert fb is None
    assert calls["n"] <= 3, f"read {calls['n']} times; bound is 3"
    assert dt < 0.020, f"bad file cost {dt * 1000:.1f} ms (tick budget; see #143)"


def test_missing_ego_is_none_without_retry() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="gvd123_"))
    try:
        with mock.patch.object(actuate, "ego_path", return_value=tmp / "gvd_ego.json"):
            t0 = time.perf_counter()
            assert actuate.read_ego_feedback() is None
            assert time.perf_counter() - t0 < 0.005
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lua_ego_write_is_atomic() -> None:
    lua = next((shutil.which(e) for e in ("lua5.1", "luajit", "lua") if shutil.which(e)), None)
    if lua is None:
        print("  (lua interpreter not found — Lua half skipped)")
        return
    res = subprocess.run([lua, "scripts/test_m6_lua_cmd.lua"], cwd=str(ROOT),
                         capture_output=True, text=True, timeout=60)
    out = res.stdout + res.stderr
    assert res.returncode == 0 and "test_m6_lua_cmd: OK" in res.stdout, out[-1500:]
    assert "ok   #123 gvd_ego.json is never written in place" in res.stdout, out[-1500:]


def main() -> None:
    for fn in (test_torn_ego_read_is_read_again, test_persistently_bad_ego_is_none_and_bounded,
               test_missing_ego_is_none_without_retry, test_lua_ego_write_is_atomic):
        fn()
        print(f"ok   {fn.__name__}")
    print("test_ego_atomic: OK")


if __name__ == "__main__":
    main()
