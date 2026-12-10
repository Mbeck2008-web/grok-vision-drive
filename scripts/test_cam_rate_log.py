#!/usr/bin/env python3
"""Per-camera update-rate log (python/sensors/cam_rate_log.py) and its recorder hook.

* C1  attach row: requested_update_s / update_priority from the getters, once per camera object.
* C2  cadence on a fake clock: getters at attach and every 30 s only (never per tick); regime at 1 Hz.
* C3  getters raising / returning junk: counted, value null, the loop never sees an exception.
* C4  old beamngpy (no getters): null values, ``getters`` false, no error counted.
* C5  rolling repeat% == the analyzer definition (frame_sig equal to the previous frame's):
      exact window cases, a hypothesis property over random signature sequences, and parity with
      ``capture_bracket``'s cap_how == 'repeat' count.
* C6  render fps: 'unmeasured' + reason exactly once, never a proxy; an injected getter is read at 1 Hz, guarded.
* C7  sink / echo failures counted, never raised.
* C8  recorder hook (``collect_scene_lanes._poll_cameras``): stub shared-memory cams, only 'main'
      attached, no per-tick getter call, unconfigured = no-op, a raising getter cannot stop a poll.
* C9  ``_main`` itself (stub/offline cameras, no BeamNG): writes ``cam_rate.jsonl`` with attach rows.
      The AST pin of ``cam_rate_log.configure`` is kept, but is not enough on its own.
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep (requirements-dev.txt)
    given = None

from python.sensors import cam_rate_log as CR  # noqa: E402


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class GetterCam:
    def __init__(self, rut: float = 0.1, prio: float = 0.0) -> None:
        self.rut, self.prio = rut, prio
        self.n_rut = self.n_prio = 0

    def get_requested_update_time(self) -> float:
        self.n_rut += 1
        return self.rut

    def get_update_priority(self) -> float:
        self.n_prio += 1
        return self.prio


class RaisingCam(GetterCam):
    def get_requested_update_time(self) -> float:
        self.n_rut += 1
        raise RuntimeError("ge socket gone")

    def get_update_priority(self) -> float:
        self.n_prio += 1
        raise TimeoutError("ge busy")


class OldCam:
    """beamngpy before the getters existed."""


def _log(tmp: str, clock: Clock | None = None, **kw):
    lines: list[str] = []
    sink = Path(tmp) / "cam_rate.jsonl"
    log = CR.CamRateLog(sink, clock=clock or Clock(), wall=lambda: 1.7e9, echo=lines.append, **kw)
    return log, sink, lines


def _rows(sink: Path) -> list[dict]:
    if not sink.is_file():
        return []
    return [json.loads(x) for x in sink.read_text(encoding="utf-8").splitlines() if x.strip()]


def _ev(rows: list[dict], ev: str) -> list[dict]:
    return [r for r in rows if r.get("ev") == ev]


def ref_repeat_counts(sigs: list, window: int) -> tuple[int, int]:
    """(n, n_repeat) of the last ``window`` signed frames: repeat = equal to the previous signed frame."""
    signed = [s for s in sigs if s is not None]
    flags = [1 if i > 0 and signed[i] == signed[i - 1] else 0 for i in range(len(signed))]
    tail = flags[-window:]
    return len(tail), sum(tail)


def check_attach_row() -> None:
    with tempfile.TemporaryDirectory() as td:
        log, sink, lines = _log(td)
        cam = GetterCam(rut=0.1, prio=0.0)
        log.observe("main", cam, "a")
        log.observe("main", cam, "b")
        rows = _rows(sink)
        att = _ev(rows, "attach")
        assert len(att) == 1, rows
        a = att[0]
        assert a["kind"] == "cam_rate" and a["cam"] == "main", a
        assert a["requested_update_s"] == 0.1 and a["update_priority"] == 0.0, a
        assert a["getters"] == {"rut": True, "prio": True}, a
        assert (cam.n_rut, cam.n_prio) == (1, 1), (cam.n_rut, cam.n_prio)
        assert any(x.startswith("collect cam_rate ") and '"ev":"attach"' in x for x in lines), lines
        # a new camera object under the same id (respawn re-attach) logs a new attach and restarts the chain
        cam2 = GetterCam(rut=0.2, prio=0.5)
        log.observe("main", cam2, "b")
        att = _ev(_rows(sink), "attach")
        assert len(att) == 2 and att[1]["requested_update_s"] == 0.2 and att[1]["update_priority"] == 0.5, att
        reg = log._cams["main"].regime()
        assert reg["n"] == 1 and reg["n_repeat"] == 0, reg  # first frame of the new sensor is not a repeat
    print("  attach row once per camera object; re-attach starts a new chain")


def check_cadence_fake_clock() -> None:
    with tempfile.TemporaryDirectory() as td:
        clk = Clock()
        log, sink, _ = _log(td, clk)
        cam, cam2 = GetterCam(), GetterCam()
        for i in range(1001):  # 100 s at 10 Hz
            clk.t = 1000.0 + i * 0.1
            log.observe("main", cam, f"s{i}")
            log.observe("wide", cam2, f"s{i}")
        rows = _rows(sink)
        sweeps = _ev(rows, "getters")
        # t = 30, 60, 90 (+ the two attach reads): 4 reads per getter, never 1001
        assert len(sweeps) == 3, [r["t_mono"] for r in sweeps]
        assert (cam.n_rut, cam.n_prio, cam2.n_rut, cam2.n_prio) == (4, 4, 4, 4), (cam.n_rut, cam.n_prio)
        ts = [r["t_mono"] for r in sweeps]
        assert all(abs((b - a) - 30.0) < 0.15 for a, b in zip(ts, ts[1:])), ts
        assert ts[0] - 1000.0 >= 30.0 - 1e-6 and ts[0] - 1000.0 < 30.2, ts
        assert set(sweeps[0]["cams"]) == {"main", "wide"}, sweeps[0]
        for k in ("requested_update_s", "update_priority", "repeat_pct", "n"):
            assert k in sweeps[0]["cams"]["main"], sweeps[0]["cams"]["main"]
        reg = _ev(rows, "regime")
        assert 99 <= len(reg) <= 101, len(reg)
        gaps = [b["t_mono"] - a["t_mono"] for a, b in zip(reg, reg[1:])]
        assert all(0.99 <= g <= 1.11 for g in gaps), (min(gaps), max(gaps))
        assert set(reg[0]["cams"]) == {"main", "wide"}, reg[0]
        # all signatures distinct -> every regime row says 0 % repeat
        assert all(r["cams"]["main"]["repeat_pct"] == 0.0 for r in reg), reg[-1]
    print("  getters at attach + every 30 s (4 reads in 100 s, not per tick); regime rows 1 Hz")


def check_getters_raising() -> None:
    with tempfile.TemporaryDirectory() as td:
        clk = Clock()
        log, sink, _ = _log(td, clk)
        cam = RaisingCam()
        for i in range(700):  # 70 s: attach + sweeps at 30 and 60
            clk.t = 1000.0 + i * 0.1
            log.observe("main", cam, "x")
        rows = _rows(sink)
        a = _ev(rows, "attach")[0]
        assert a["requested_update_s"] is None and a["update_priority"] is None, a
        assert a["getters"] == {"rut": True, "prio": True}, a
        assert log.getter_errors == {"main": {"rut": 3, "prio": 3}}, log.getter_errors
        last = _ev(rows, "getters")[-1]
        assert last["getter_errors"]["main"] == {"rut": 3, "prio": 3}, last
        assert log.internal_errors == 0
        assert log._cams["main"].regime()["n"] == 100, "frames keep being counted while getters raise"
        # junk return values are errors too, not numbers
        for bad in (True, "n/a", float("nan"), float("inf"), None):
            c = GetterCam(rut=bad)  # type: ignore[arg-type]
            log2 = CR.CamRateLog(None, clock=Clock(), echo=lambda s: None)
            log2.observe("main", c, "a")
            assert log2.getter_errors["main"]["rut"] == 1, bad
    print("  raising / junk getters: null values, counted, no exception, frames still counted")


def check_old_beamngpy_no_getters() -> None:
    with tempfile.TemporaryDirectory() as td:
        log, sink, _ = _log(td)
        log.observe("main", OldCam(), "a")
        a = _ev(_rows(sink), "attach")[0]
        assert a["requested_update_s"] is None and a["update_priority"] is None, a
        assert a["getters"] == {"rut": False, "prio": False}, a
        assert log.getter_errors["main"] == {"rut": 0, "prio": 0} and log.internal_errors == 0
    print("  no getters: null values, getters=false, zero errors")


def check_repeat_window_exact() -> None:
    log = CR.CamRateLog(None, clock=Clock(), window=4, echo=lambda s: None)
    cam = GetterCam()
    seq = ["a", "a", "a", "b", "b", "c", "c", "c", "c"]
    want = []  # (n, n_repeat) after each frame, window 4
    for i, s in enumerate(seq):
        log.observe("main", cam, s)
        want.append(ref_repeat_counts(seq[: i + 1], 4))
        reg = log._cams["main"].regime()
        assert (reg["n"], reg["n_repeat"]) == want[-1], (i, reg, want[-1])
    reg = log._cams["main"].regime()
    assert reg["n"] == 4 and reg["n_repeat"] == 3 and reg["repeat_pct"] == 75.0, reg
    # frames with no signature are skipped and do not break the chain
    log2 = CR.CamRateLog(None, clock=Clock(), window=10, echo=lambda s: None)
    for s in ("a", None, "a", None, "b"):
        log2.observe("main", cam, s)
    st_ = log2._cams["main"]
    assert (st_.regime()["n"], st_.regime()["n_repeat"], st_.n_nosig) == (3, 1, 2), (st_.regime(), st_.n_nosig)
    # empty window reads None, never a division error
    assert CR.CamRateLog(None, clock=Clock())._cams == {}
    log3 = CR.CamRateLog(None, clock=Clock(), echo=lambda s: None)
    log3.observe("main", cam, None)
    assert log3._cams["main"].regime()["repeat_pct"] is None
    print("  rolling window exact (75% in the last 4); None signatures skipped; empty window = null")


def check_repeat_property() -> None:
    if given is None:
        skip_check("check_repeat_property", "hypothesis not installed (dev-only dep)")
        return

    @settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        st.lists(st.one_of(st.none(), st.integers(0, 3).map(str)), max_size=80),
        st.integers(1, 12),
    )
    def prop(seq, window):
        log = CR.CamRateLog(None, clock=Clock(), window=window, echo=lambda s: None)
        cam = GetterCam()
        for i, s in enumerate(seq):
            log.observe("main", cam, s)
        if not any(s is not None for s in seq):
            assert log._cams["main"].regime()["repeat_pct"] is None if seq else "main" not in log._cams
            return
        reg = log._cams["main"].regime()
        n, rep = ref_repeat_counts(seq, window)
        assert (reg["n"], reg["n_repeat"]) == (n, rep), (seq, window, reg, (n, rep))
        assert reg["repeat_pct"] == 100.0 * rep / n
        assert 0.0 <= reg["repeat_pct"] <= 100.0

    prop()
    print("  hypothesis: rolling repeat% == reference over random signature sequences and windows")


def check_parity_with_cap_how() -> None:
    from python.data.capture_stamp import capture_bracket, frame_sig

    rng = np.random.default_rng(7)
    frames = [np.full((4, 4, 3), v, np.uint8) for v in rng.integers(0, 3, 60)]
    prev, hows, t = None, [], 0.0
    log = CR.CamRateLog(None, clock=Clock(), window=1000, echo=lambda s: None)
    cam = GetterCam()
    for f in frames:
        sig = frame_sig(f)
        fields, prev = capture_bracket(prev, t, t + 0.01, sig)
        hows.append(fields["cap_how"])
        log.observe("main", cam, sig)
        t += 0.1
    reg = log._cams["main"].regime()
    # capture_bracket calls the frame right after a 'first' 'changed' even if equal (no lower bound
    # yet); from the third frame on 'repeat' == signature equal to the previous frame.
    want = sum(1 for i in range(2, len(frames)) if hows[i] == "repeat")
    mine = sum(1 for i in range(2, len(frames)) if frame_sig(frames[i]) == frame_sig(frames[i - 1]))
    assert want == mine, (want, mine)
    assert reg["n_repeat"] - (1 if frame_sig(frames[1]) == frame_sig(frames[0]) else 0) == want, (reg, want)
    print(f"  parity with capture_bracket cap_how=='repeat' ({want} repeats in 60 frames, frames 3+)")


def check_render_unmeasured_and_getter() -> None:
    with tempfile.TemporaryDirectory() as td:
        clk = Clock()
        log, sink, lines = _log(td, clk)
        cam = GetterCam()
        for i in range(300):
            clk.t = 1000.0 + i * 0.1
            log.observe("main", cam, f"s{i}")
        rows = _rows(sink)
        r = _ev(rows, "render")
        assert len(r) == 1 and r[0]["render_fps"] == "unmeasured" and "no game-engine" in r[0]["reason"], r
        assert r[0]["reason"] == CR.RENDER_UNMEASURED_REASON
        assert sum('"ev":"render"' in x for x in lines) == 1
        for row in rows:  # no proxy of any kind, no render number anywhere
            assert "render_fps" not in row or row["ev"] == "render", row
            assert not any("sim" in k for k in row), row
        assert all("render_fps" not in x for x in _ev(rows, "regime"))
    # injected getter: read at 1 Hz, guarded
    with tempfile.TemporaryDirectory() as td:
        clk = Clock()
        calls = {"n": 0}

        def getter():
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("no fps")
            return 59.5

        log, sink, _ = _log(td, clk, render_fps_getter=getter)
        cam = GetterCam()
        for i in range(100):  # 10 s at 10 Hz
            clk.t = 1000.0 + i * 0.1
            log.observe("main", cam, f"s{i}")
        rows = _rows(sink)
        assert not _ev(rows, "render"), "getter present: no 'unmeasured' row"
        reg = _ev(rows, "regime")
        assert 9 <= calls["n"] <= 10 and calls["n"] == len(reg), (calls, len(reg))
        assert log.render_getter_errors == 1 and sum(r["render_fps"] is None for r in reg) == 1, log.render_getter_errors
        assert sum(r["render_fps"] == 59.5 for r in reg) == len(reg) - 1
    print("  render_fps='unmeasured' + reason once, no proxy; injected getter read at 1 Hz, guarded")


def check_sink_and_echo_failures() -> None:
    def boom(_s: str) -> None:
        raise ValueError("log closed")

    # sink only: the render row and the attach row both fail to write
    log = CR.CamRateLog("/nonexistent-dir-xyz/cam_rate.jsonl", clock=Clock(), echo=lambda s: None)
    cam = GetterCam()
    log.observe("main", cam, "a")
    log.observe("main", cam, "a")
    assert log.sink_errors == 2 and log.internal_errors == 0 and log.rows == 2, (log.sink_errors, log.internal_errors, log.rows)
    # echo only: the same two rows are echoed and both echoes fail
    with tempfile.TemporaryDirectory() as td:
        log = CR.CamRateLog(Path(td) / "c.jsonl", clock=Clock(), echo=boom)
        cam = GetterCam()
        log.observe("main", cam, "a")
        assert log.sink_errors == 2 and log.internal_errors == 0, (log.sink_errors, log.internal_errors)
        assert len(_rows(Path(td) / "c.jsonl")) == 2

    class BadClock:
        def __call__(self) -> float:
            raise RuntimeError("clock")

    log = CR.CamRateLog(None, clock=BadClock(), echo=lambda s: None)
    log.observe("main", GetterCam(), "a")  # must not raise
    assert log.internal_errors == 1
    print("  sink / echo / clock failures counted, never raised")


class _ShmCam:
    resolution = (8, 8)

    def __init__(self) -> None:
        self.v = 1
        self.rut_calls = 0
        self.prio_calls = 0

    def stream_raw(self) -> dict:
        return {"colour": np.full((8, 8, 3), self.v, np.uint8)}

    def get_requested_update_time(self) -> float:
        self.rut_calls += 1
        return 0.1

    def get_update_priority(self) -> float:
        self.prio_calls += 1
        return 0.0


def check_recorder_hook() -> None:
    import scripts.collect_scene_lanes as collect

    CR.reset()
    collect._CAP_PREV.clear()
    # unconfigured: a no-op
    cam = _ShmCam()
    collect._poll_cameras({"main": cam})
    assert CR.current() is None and cam.rut_calls == 0 and cam.prio_calls == 0
    with tempfile.TemporaryDirectory() as td:
        sink = Path(td) / "cam_rate.jsonl"
        log = CR.configure(sink, echo=lambda s: None)
        try:
            # attach_only=['main']: only the attached camera is in the dict the recorder polls
            main = _ShmCam()
            for k in range(30):
                if k % 3 != 2:
                    main.v += 1  # every third read repeats the previous picture
                collect._poll_cameras({"main": main})
            rows = _rows(sink)
            assert {r["cam"] for r in _ev(rows, "attach")} == {"main"}, rows
            assert (main.rut_calls, main.prio_calls) == (1, 1), "getters: attach only, not per poll"
            reg = log._cams["main"].regime()
            assert reg["n"] == 30 and reg["n_repeat"] == 10, reg  # polls 2, 5, ..., 29 re-read the picture
            # a raising getter and a camera that stops reading never stop a poll
            bad = RaisingCam()
            bad.stream_raw = lambda: {"colour": np.full((8, 8, 3), 5, np.uint8)}  # type: ignore[attr-defined]
            frames, stamps, _ = collect._poll_cameras({"main": bad})
            assert "main" in frames and "cap_how" in stamps["main"], (frames.keys(), stamps)
            assert log.getter_errors["main"] == {"rut": 1, "prio": 1}, log.getter_errors
        finally:
            CR.reset()
            collect._CAP_PREV.clear()
    print("  hook: only attached cams, getters not per poll, no-op when unconfigured, raising getter harmless")



def check_main_writes_attach_rows() -> None:
    """Run ``collect_scene_lanes._main`` on stub cameras and require attach rows in cam_rate.jsonl."""
    import io

    import python.sensors.tech as tech
    import scripts.collect_scene_lanes as collect
    from gvd_test_env import collect_root
    from python.collect.auto_mode import stop_file
    from python.collect.level_session import OpenedLevel
    from python.debug.gt_geom import RoadPoly

    class _Veh:
        model = "etk800"

        def __init__(self, stop: Path, stop_on: int = 6) -> None:
            self.state = {
                "pos": [0.4, 12.0, 0.5],
                "dir": [0.0, 1.0, 0.0],
                "vel": [0.0, 10.0, 0.0],
                "electrics": {
                    "wheelspeed": 10.0,
                    "steering_input": 0.0,
                    "throttle_input": 0.2,
                    "brake_input": 0.0,
                },
            }
            self.stop = stop
            self.stop_on = stop_on
            self.polls = 0

        def poll_sensors(self) -> None:
            self.polls += 1
            if self.polls >= self.stop_on:
                self.stop.write_text("stop", encoding="utf-8")

        def queue_lua_command(self, command: str, *args: object) -> None:
            del command, args

        def connect(self, bng: object) -> None:
            del bng

        def is_connected(self) -> bool:
            return True

    class _Bng:
        def queue_lua_command(self, command: str, *args: object) -> None:
            del command, args

    CR.reset()
    collect._CAP_PREV.clear()
    cam = _ShmCam()
    with collect_root() as root:
        out = root / "scene"
        veh = _Veh(stop_file(out), stop_on=6)
        bng = _Bng()
        roads = [RoadPoly("r", [(0.0, 0.0), (0.0, 80.0)], 7.0)]

        def _enter(session, level, cfg, cams):
            del session, level, cfg, cams
            return OpenedLevel(vehicle=veh, roads=roads, spawn=(0.4, 12.0, 0.5), cameras={"main": cam})

        previous = (
            tech.open_tech_beamngpy,
            tech.widen_socket_timeout,
            tech.release_tech_beamngpy,
            collect.enter_map,
            collect.time.sleep,
            collect.tick_sleep_s,
        )
        tech.open_tech_beamngpy = lambda *a, **k: bng  # type: ignore[assignment]
        tech.widen_socket_timeout = lambda *a, **k: None  # type: ignore[assignment]
        tech.release_tech_beamngpy = lambda *a, **k: None  # type: ignore[assignment]
        collect.enter_map = _enter  # type: ignore[assignment]
        collect.time.sleep = lambda _s: None  # type: ignore[method-assign]
        collect.tick_sleep_s = lambda *_a, **_k: 0.0  # type: ignore[assignment]
        buf = io.StringIO()
        argv = [
            "--minutes", "1", "--smoke-s", "0", "--no-excursions", "--min-paint-cov", "0",
            "--data-dir", str(root), "--out", str(out), "--host", "127.0.0.1", "--port", "1",
        ]
        old = sys.stdout
        sys.stdout = buf
        code = None
        try:
            run = collect.RunStop()
            run.pin = collect.code_pin(argv=argv)
            code = collect._main(argv, run)
            run.finish(code)
        finally:
            sys.stdout = old
            (
                tech.open_tech_beamngpy,
                tech.widen_socket_timeout,
                tech.release_tech_beamngpy,
                collect.enter_map,
                collect.time.sleep,
                collect.tick_sleep_s,
            ) = previous
            leftover = CR.current()
            CR.reset()
            collect._CAP_PREV.clear()
            del leftover
        sink = out / "cam_rate.jsonl"
        text_out = buf.getvalue()
        assert sink.is_file(), f"_main did not write cam_rate.jsonl (code={code}): {text_out[-2000:]}"
        rows = _rows(sink)
        att = _ev(rows, "attach")
        assert att, f"no attach rows in cam_rate.jsonl: {rows!r}\n{text_out[-2000:]}"
        assert {r["cam"] for r in att} == {"main"}, att
        a = att[0]
        assert a["kind"] == "cam_rate" and a["ev"] == "attach", a
        assert a["requested_update_s"] == 0.1 and a["update_priority"] == 0.0, a
        assert a["getters"] == {"rut": True, "prio": True}, a
        assert (cam.rut_calls, cam.prio_calls) == (1, 1), (cam.rut_calls, cam.prio_calls)
    print("  _main() writes cam_rate.jsonl attach rows on a stub offline run")


def check_main_configures_the_log() -> None:
    """AST pin: ``_main`` must call ``cam_rate_log.configure(out / "cam_rate.jsonl")`` once. Behavioral cover is ``check_main_writes_attach_rows``."""
    import ast

    tree = ast.parse((ROOT / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_main")
    hits = []
    for n in ast.walk(fn):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "configure"
                and isinstance(n.func.value, ast.Name) and n.func.value.id == "cam_rate_log" and len(n.args) == 1):
            a = n.args[0]
            if (isinstance(a, ast.BinOp) and isinstance(a.op, ast.Div) and isinstance(a.left, ast.Name)
                    and a.left.id == "out" and isinstance(a.right, ast.Constant) and a.right.value == "cam_rate.jsonl"):
                hits.append(n)
    assert len(hits) == 1, "_main() must call cam_rate_log.configure(out / 'cam_rate.jsonl') once"
    print("  _main() configures the log at out/cam_rate.jsonl (AST pin; see also check_main_writes_attach_rows)")


def main() -> int:
    failed = 0
    for check in (check_attach_row, check_cadence_fake_clock, check_getters_raising, check_old_beamngpy_no_getters,
                  check_repeat_window_exact, check_repeat_property, check_parity_with_cap_how,
                  check_render_unmeasured_and_getter, check_sink_and_echo_failures, check_recorder_hook,
                  check_main_configures_the_log, check_main_writes_attach_rows):
        try:
            check()
            print(f"ok   {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc(limit=3, file=sys.stdout)
    print("test_cam_rate_log:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


# Pytest entrypoints (for mutmut 3.8.1)
def test_attach_row() -> None:
    check_attach_row()


def test_cadence_fake_clock() -> None:
    check_cadence_fake_clock()


def test_getters_raising() -> None:
    check_getters_raising()


def test_old_beamngpy_no_getters() -> None:
    check_old_beamngpy_no_getters()


def test_repeat_window_exact() -> None:
    check_repeat_window_exact()


def test_repeat_property() -> None:
    check_repeat_property()


def test_parity_with_cap_how() -> None:
    check_parity_with_cap_how()


def test_render_unmeasured_and_getter() -> None:
    check_render_unmeasured_and_getter()


def test_sink_and_echo_failures() -> None:
    check_sink_and_echo_failures()


def test_recorder_hook() -> None:
    check_recorder_hook()


def test_main_configures_the_log() -> None:
    check_main_configures_the_log()


def test_main_writes_attach_rows() -> None:
    check_main_writes_attach_rows()
