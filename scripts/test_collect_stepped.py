#!/usr/bin/env python3
"""``collect_scene_lanes.py --stepped``: step count, settle rule, one clock, resume, and an unchanged unstepped run.

Offline: a fake BeamNG whose sim clock, camera render lag and ``control`` calls are recorded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import collect_root, skip_check  # noqa: E402
import scripts.collect_scene_lanes as collect  # noqa: E402
import scripts.test_collect_tick as tick  # noqa: E402
from python.collect import stepped  # noqa: E402
from python.collect.auto_mode import stop_file  # noqa: E402

STATE_AHEAD_S = 0.667  # live: State.time runs this far ahead of the Timer sensor


class _Sim:
    """Sim clock (the Timer) and the render state the fake camera reads."""

    def __init__(self) -> None:
        self.timer = 0.0
        self.steps = 0
        self.calls: list[tuple] = []
        self.reads_since_step = 0
        self.fail_step_at: int | None = None
        self.always_changing = False
        self.cam_reads = 0
        self.events: list[tuple] = []  # ("cam"|"step"|"poll", Timer seconds[, State.time])


class _Control:
    def __init__(self, sim: _Sim) -> None:
        self.sim = sim

    def pause(self) -> None:
        self.sim.calls.append(("pause",))

    def resume(self) -> None:
        self.sim.calls.append(("resume",))

    def step(self, count: int, wait: bool = True) -> None:
        sim = self.sim
        if sim.fail_step_at is not None and sim.steps >= sim.fail_step_at:
            raise RuntimeError("fake step failure")
        sim.calls.append(("step", count, wait))
        sim.steps += 1
        sim.timer += count / 60.0
        sim.events.append(("step", sim.timer))
        sim.reads_since_step = 0


class _Settings:
    def __init__(self, sim: _Sim) -> None:
        self.sim = sim

    def set_deterministic(self, fps: int) -> None:
        self.sim.calls.append(("set_deterministic", fps))


class _SimCam:
    """The first read after a step is the previous step's picture; later reads are current."""

    def __init__(self, sim: _Sim) -> None:
        self.sim = sim

    def poll(self) -> dict[str, np.ndarray]:
        sim = self.sim
        sim.cam_reads += 1
        sim.events.append(("cam", sim.timer))
        stale = sim.reads_since_step == 0
        sim.reads_since_step += 1
        picture = sim.steps - (1 if stale else 0)
        if sim.always_changing:
            picture = 1000 + sim.cam_reads
        image = np.full((8, 8, 3), 50, dtype=np.uint8)
        image[0, 0] = (picture % 256, picture // 256, 7)
        return {"colour": image}


class _SimVehicle(tick._Vehicle):
    def __init__(self, stop: Path, sim: _Sim, stop_after: int) -> None:
        super().__init__(stop, stop_after)
        self.sim = sim

    def poll_sensors(self) -> None:
        super().poll_sensors()
        self.state["time"] = self.sim.timer + STATE_AHEAD_S


class _SimBng(tick._Bng):
    def __init__(self, vehicle: tick._Vehicle, sim: _Sim, *, poison: bool = False) -> None:
        super().__init__(vehicle)
        if poison:
            return  # no .control / .settings: any stepped call raises AttributeError
        self.control = _Control(sim)
        self.settings = _Settings(sim)


def _collect_with_sim_cam(extra: list[str], *, stop_after: int = 6, setup=None, poison: bool = False):
    """One collector run with the render-lag camera; returns (sim, rows, collect.json, error, stdout)."""
    import contextlib
    import io

    sim = _Sim()
    if setup is not None:
        setup(sim)
    with collect_root() as root:
        out = root / "scene"
        vehicle = _SimVehicle(stop_file(out), sim, stop_after)
        bng = _SimBng(vehicle, sim, poison=poison)
        orig = tick._Cam
        tick._Cam = lambda: _SimCam(sim)  # type: ignore[assignment]
        buf = io.StringIO()
        error = None
        try:
            with contextlib.redirect_stdout(buf):
                tick._collect(root, out, bng, extra)
        except Exception as exc:  # noqa: BLE001 - the caller checks it
            error = exc
        finally:
            tick._Cam = orig  # type: ignore[assignment]
        path = out / "state.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
        status_path = out / "collect.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    return sim, rows, status, error, buf.getvalue()


# --- units ---------------------------------------------------------------------------------

def check_steps_locked_to_period() -> None:
    assert stepped.steps_per_tick(0.1, 60) == 6  # the tick period is 0.1 s: 6 steps at 60 fps
    assert stepped.steps_per_tick(0.1, 120) == 12
    assert stepped.steps_per_tick(0.1, 50) == 5
    assert stepped.steps_per_tick(0.05, 60) == 3
    for period, fps in ((0.1, 45), (0.1, 25), (0.01, 60)):
        try:
            stepped.steps_per_tick(period, fps)
        except ValueError:
            continue
        raise AssertionError(f"{period} s at {fps} fps is not a whole number of steps")
    s = stepped.Stepper(object(), period_s=0.1, fps=60)
    assert (s.steps, s.meta["steps_per_tick"], s.period_s) == (6, 6, 0.1)
    import contextlib
    import io

    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            collect.main(["--stepped", "--step-fps", "45", "--minutes", "1"])
    except SystemExit as exc:
        assert exc.code == 2 and "whole number of steps" in err.getvalue(), (exc.code, err.getvalue()[-200:])
    else:
        raise AssertionError("--step-fps 45 must be refused (4.5 steps per tick)")
    print("steps locked: 0.1 s at 60 fps = 6, 45 fps refused")


def _seq_poll(seqs: dict[str, list[int]]):
    """A poll() that serves ``seqs[cid][read]`` as a picture (the last value repeats)."""
    n = [0]

    def poll():
        i = n[0]
        n[0] += 1
        frames = {cid: np.full((2, 2, 3), v[min(i, len(v) - 1)], dtype=np.uint8) for cid, v in seqs.items()}
        return frames, {cid: {"read": i} for cid in seqs}, {}

    return poll, n


def check_settle_rule() -> None:
    clock = [0.0]
    naps: list[float] = []

    def sleep(s: float) -> None:
        naps.append(s)
        clock[0] += s

    kw = dict(sleep=sleep, now=lambda: clock[0], max_reads=6, gap_s=0.1)
    sig = stepped._local_signature
    # first read stale, then two equal: settles on read 3, 0.2 s in
    poll, n = _seq_poll({"main": [1, 2, 2]})
    frames, stamps, _r, info = stepped.settle_frames(poll, sig, **kw)
    assert n[0] == 3 and info["main"]["reads"] == 3 and info["main"]["settled"] is True, info
    assert info["main"]["first_differs"] is True and abs(info["main"]["settle_s"] - 0.2) < 1e-9, info
    assert int(frames["main"][0, 0, 0]) == 2 and stamps["main"]["read"] == 2  # the last read is returned
    assert naps == [0.1, 0.1], naps  # a gap between reads, none after the last
    # already stable: two reads
    clock[0], naps[:] = 0.0, []
    poll, n = _seq_poll({"main": [5, 5]})
    _f, _s, _r, info = stepped.settle_frames(poll, sig, **kw)
    assert n[0] == 2 and info["main"]["reads"] == 2 and info["main"]["first_differs"] is False, info
    # never stable: cap, unsettled, never marked settled
    clock[0], naps[:] = 0.0, []
    poll, n = _seq_poll({"main": [1, 2, 3, 4, 5, 6, 7, 8]})
    _f, _s, _r, info = stepped.settle_frames(poll, sig, **kw)
    assert n[0] == 6 and info["main"]["settled"] is False and info["main"]["reads"] == 6, info
    block = stepped.stepped_block(12.5, 6, info, {})
    assert block["unsettled"] == ["main"] and block["cams"]["main"]["settled"] is False, block
    # a match that breaks again counts from the read that began the final run (main matches at 2, changes at 3, matches at 4)
    poll, n = _seq_poll({"main": [1, 1, 2, 2, 2], "rear": [1, 2, 3, 3, 3]})
    _f, _s, _r, info = stepped.settle_frames(poll, sig, **kw)
    assert n[0] == 4 and info["main"]["reads"] == 4 and info["rear"]["reads"] == 4 and info["main"]["settled"], info
    # two cameras: one settles at read 2, the other at read 4; both settled, one more read for the first
    poll, n = _seq_poll({"main": [1, 1, 1, 1, 1], "rear": [1, 2, 3, 4, 4]})
    _f, _s, _r, info = stepped.settle_frames(poll, sig, **kw)
    assert n[0] == 5 and info["main"]["reads"] == 2 and info["rear"]["reads"] == 5, info
    assert info["main"]["settled"] and info["rear"]["settled"], info
    print("settle rule: stale first read -> 3 reads; cap -> unsettled; a broken match counts from the last run")


def check_signature() -> None:
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    assert stepped._local_signature(a) == stepped._local_signature(b)
    b[0, 0, 0] = 1
    assert stepped._local_signature(a) != stepped._local_signature(b)
    assert stepped._local_signature(a) != stepped._local_signature(a.astype(np.int16))
    assert stepped._local_signature(a) != stepped._local_signature(a.reshape(2, 8, 3))
    fn, name = stepped.signature_fn()
    try:
        from python.train.stale_frame_qc import frame_signature as qc_signature
    except ImportError:
        skip_check("signature agrees with stale_frame_qc", "python.train.stale_frame_qc is not on main yet")
    else:
        for arr in (a, b, a.astype(np.int16), a.reshape(2, 8, 3)):
            assert qc_signature(arr) == fn(arr), "stale_frame_qc and the recorder signature must agree"
    print(f"signature ok: {name}")


def check_one_clock_validator() -> None:
    good = {"ego": {"sim_t": 10.667}, "stepped": {"clock": "state.time", "sim_t": 10.667}}
    stepped.check_one_clock(good)
    mixed = {"ego": {"sim_t": 10.667}, "stepped": {"clock": "state.time", "sim_t": 10.667 - STATE_AHEAD_S}}
    for name, row in (
        ("timer stamp against State.time pose", mixed),
        ("clock label timer", {"ego": {"sim_t": 1.0}, "stepped": {"clock": "timer", "sim_t": 1.0}}),
        ("no ego sim_t", {"ego": {"sim_t": None}, "stepped": {"clock": "state.time", "sim_t": 1.0}}),
        ("no stamp", {"ego": {"sim_t": 1.0}, "stepped": {"clock": None, "sim_t": None}}),
        ("no block", {"ego": {"sim_t": 1.0}}),
    ):
        try:
            stepped.check_one_clock(row)
        except ValueError:
            continue
        raise AssertionError(f"check_one_clock must reject: {name}")
    assert stepped.stepped_block(None, 6, {}, {})["clock"] is None  # no sim clock: fail closed downstream
    print("one clock: State.time stamp passes; Timer/None/mixed rejected")


def check_phase_guard() -> None:
    class _B:
        class settings:
            set_deterministic = staticmethod(lambda fps: None)

        class control:
            pause = resume = staticmethod(lambda: None)
            step = staticmethod(lambda n, wait=True: None)

    st = stepped.Stepper(_B(), period_s=0.1, fps=60)
    for what in ("idle", "paused", "stepped"):
        if what == "paused":
            st.engage()
        if what == "stepped":
            st.step()
        try:
            st.require_settled("traffic")
        except RuntimeError:
            continue
        raise AssertionError(f"a poll in phase {what!r} (before the settle) must be refused")
    st.mark_settled()
    st.require_settled("traffic")
    st.step()
    try:
        st.require_settled("traffic")
    except RuntimeError:
        print("phase guard: poll refused before the settle and after the next step")
        return
    raise AssertionError("a poll after the next step, before its settle, must be refused")


def check_poll_block_after_settle() -> None:
    """Pose and a per-tick traffic-style read come after the settle, share one sim time with the cam stamp.

    ``_read_vehicle_ctl`` is the poll block (vehicle state plus the traffic read). It is wrapped to log
    when it runs and what clock its sample carries, as a per-tick traffic row (gvd/traffic-label-sync)
    would be stamped.
    """
    holder: dict = {}
    real = collect._read_vehicle_ctl

    def wrapped(vehicle, bng, *a, **kw):
        out = real(vehicle, bng, *a, **kw)
        sim = holder["sim"]
        sim.events.append(("poll", sim.timer, out[0].get("sim_t")))
        return out

    collect._read_vehicle_ctl = wrapped  # type: ignore[assignment]
    try:
        def setup(sim):
            holder["sim"] = sim

        sim, rows, _status, error, _text = _collect_with_sim_cam(["--stepped"], stop_after=5, setup=setup)
    finally:
        collect._read_vehicle_ctl = real  # type: ignore[assignment]
    assert error is None, error
    ev = sim.events
    # Order per tick: ... step | cam reads (settle) | poll | step | cam reads | poll ...
    polls = [i for i, e in enumerate(ev) if e[0] == "poll"]
    assert len(polls) >= len(rows) >= 3, (len(polls), len(rows))
    for i in polls:
        before = ev[i - 1]
        assert before[0] == "cam", ("poll must follow the settle reads, not a step", ev[max(0, i - 3): i + 1])
        assert ev[i][1] == before[1], "no sim time passed between the last cam read and the poll"
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        assert nxt is None or nxt[0] == "step", ("the next event after the poll block is the step", nxt)
    # Agreement: pose stamp (State.time), cam stamp and the traffic-style read are one clock, within one tick
    for row, i in zip(rows, polls):
        blk, ego_t, poll_t = row["stepped"]["sim_t"], row["ego"]["sim_t"], ev[i][2]
        assert blk == ego_t == poll_t, (blk, ego_t, poll_t)
        assert abs(ev[i][1] + STATE_AHEAD_S - blk) < 1e-6  # State.time = Timer + 0.667 on this fake
        stamp_timer = max(e[1] for e in ev[:i] if e[0] == "cam")
        assert abs((poll_t - STATE_AHEAD_S) - stamp_timer) <= 0.1, (poll_t, stamp_timer)
    # The guard is wired: a poll between the step and the settle would raise.
    print(f"poll block after settle: ticks={len(polls)} order step->cam..->poll ok, stamp==pose==traffic clock")


def check_poll_before_settle_fails() -> None:
    """A traffic read put before the settle (the order the hook forbids) fails the run loudly."""
    import python.collect.stepped as st

    real_mark = st.Stepper.mark_settled
    st.Stepper.mark_settled = lambda self: None  # type: ignore[assignment]  # emulates a poll that ran before the settle
    try:
        _sim, _rows, _status, error, _text = _collect_with_sim_cam(["--stepped"], stop_after=3)
    finally:
        st.Stepper.mark_settled = real_mark  # type: ignore[assignment]
    assert isinstance(error, RuntimeError) and "before the camera settle" in str(error), error
    print("poll before settle refused: run raised")


# --- end to end ----------------------------------------------------------------------------

def check_stepped_run() -> None:
    sim, rows, status, error, text = _collect_with_sim_cam(["--stepped"], stop_after=5)
    assert error is None, error
    assert len(rows) >= 3, (len(rows), text[-800:])
    calls = sim.calls
    # set_deterministic(60) and pause once, before the first step; resume last; every step is step(6, wait=True)
    assert calls[0] == ("set_deterministic", 60) and calls[1] == ("pause",), calls[:3]
    steps = [c for c in calls if c[0] == "step"]
    assert steps and all(c == ("step", 6, True) for c in steps), steps
    assert calls[-1] == ("resume",), calls[-3:]
    assert [c for c in calls if c[0] in ("set_deterministic", "pause")] == [("set_deterministic", 60), ("pause",)], calls
    ticks_run = sim.steps
    assert ticks_run >= len(rows), (ticks_run, len(rows))
    # rows: one clock (State.time), stamped, settled, 0.1 s of sim per row
    sim_ts = []
    for row in rows:
        stepped.check_one_clock(row)
        blk = row["stepped"]
        assert blk["steps"] == 6 and blk["clock"] == "state.time" and blk["unsettled"] == [], blk
        cam = blk["cams"]["main"]
        assert cam["settled"] is True and cam["reads"] == 3, cam
        assert cam["first_differs"] is (row is not rows[0]), cam  # row 0 is read before the first step
        assert cam["settle_s"] > 0 and blk["reads"] == 3, blk
        sim_ts.append(row["ego"]["sim_t"])
    timer_ts = [round(t - STATE_AHEAD_S, 6) for t in sim_ts]
    assert all(abs(b - a - 0.1) < 1e-6 for a, b in zip(sim_ts, sim_ts[1:])), sim_ts
    assert all(abs(row["stepped"]["sim_t"] - row["ego"]["sim_t"]) == 0.0 for row in rows)
    assert all(row["stepped"]["sim_t"] != t for row, t in zip(rows, timer_ts)), "stamp must not be the Timer clock"
    # clip meta
    meta = status.get("stepped")
    assert isinstance(meta, dict), sorted(status)
    assert meta["stepped"] is True and meta["steps_per_tick"] == 6 and meta["fps"] == 60, meta
    assert meta["settle_rule"].startswith("two_consecutive_equal_signatures(max_reads=6") and meta["clock"] == "state.time", meta
    assert meta["stamp_mode"] == "stepped_sim_t" and meta["signature"] and meta["unsettled_frames"] == 0, meta
    assert meta["ticks"] >= len(rows) and meta["max_reads_seen"] == 3, meta
    done = status.get("done_s")
    assert done is not None and abs(done / 0.1 - round(done / 0.1)) < 1e-6 and done >= 0.1 * len(rows) - 1e-6, done
    assert "collect stepped" in text
    print(f"stepped run ok: rows={len(rows)} steps={ticks_run} calls={calls[:3]}..{calls[-1]} done_s={done}")


def check_unsettled_flagged() -> None:
    sim, rows, status, error, _text = _collect_with_sim_cam(
        ["--stepped"], stop_after=4, setup=lambda s: setattr(s, "always_changing", True),
    )
    assert error is None, error
    assert rows, "an unsettled frame is flagged, not dropped silently"
    for row in rows:
        blk = row["stepped"]
        assert blk["unsettled"] == ["main"] and blk["cams"]["main"]["settled"] is False, blk
        assert blk["cams"]["main"]["reads"] == 6, blk  # the cap
    assert status["stepped"]["unsettled_frames"] >= len(rows), status["stepped"]
    assert sim.calls[-1] == ("resume",)
    print(f"unsettled flagged: rows={len(rows)} unsettled_frames={status['stepped']['unsettled_frames']}")


def check_resume_on_exception() -> None:
    sim, rows, _status, error, _text = _collect_with_sim_cam(
        ["--stepped"], stop_after=50, setup=lambda s: setattr(s, "fail_step_at", 3),
    )
    assert isinstance(error, RuntimeError) and "fake step failure" in str(error), error
    assert sim.calls[-1] == ("resume",), sim.calls[-4:]
    assert sum(1 for c in sim.calls if c == ("resume",)) == 1, sim.calls
    print(f"resume on exception ok: steps_before_failure={sim.steps}")


def check_unstepped_unchanged() -> None:
    """No --stepped: nothing of this feature is touched (a fake without .control/.settings would raise)."""
    sim, rows, status, error, text = _collect_with_sim_cam([], stop_after=4, poison=True)
    assert error is None, error
    assert len(rows) >= 2 and sim.calls == [] and sim.steps == 0, (len(rows), sim.calls)
    assert all("stepped" not in row for row in rows), [list(r) for r in rows[:1]]
    assert "stepped" not in status and "collect stepped" not in text, sorted(status)
    stepped_rows = _collect_with_sim_cam(["--stepped"], stop_after=3)[1]
    extra = set(stepped_rows[0]) - set(rows[0])
    assert extra == {"stepped"}, extra  # the only new key; every old key is still there
    print(f"unstepped unchanged: rows={len(rows)} no stepped key, no control calls; stepped adds only {sorted(extra)}")


def check_lag_probe_stub() -> None:
    """scripts/stepped_lag_probe.py --stub: a 1-step lag shows as ~1 m on the first read, settled passes; never-settled is not a pass."""
    import contextlib
    import io
    import tempfile

    import scripts.stepped_lag_probe as probe

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        code1 = probe.main(["--stub", "--ticks", "12", "--out", f"{tmp}/a"])
        res1 = json.loads(Path(f"{tmp}/a/probe.json").read_text())["summary"]
        code0 = probe.main(["--stub", "--ticks", "12", "--stub-lag-steps", "0", "--out", f"{tmp}/b"])
        res0 = json.loads(Path(f"{tmp}/b/probe.json").read_text())["summary"]
    assert code1 == 0 and res1["verdict"] == "PASS" and res1["settled_read"]["p95_worst_m"] <= 0.25, res1
    assert abs(res1["lag_m"] - 1.0) < 0.1 and res1["first_read"]["p95_along_m"] > 0.9, res1  # 1 step at 10 m/s = 1 m
    assert res1["first_equals_prev_settled_ticks"] >= 11 and res1["unsettled_ticks"] == 0, res1
    assert code0 == 0 and abs(res0["lag_m"]) < 0.05, res0
    # a camera that never settles must not pass
    cam = probe.Cam({"pos_m": [0.0, 1.2, 1.26], "yaw_deg": 0.0, "pitch_deg": -6.0, "resolution": [640, 480],
                     "intrinsics": {"fx": 785.0, "fy": 785.0}}, (480, 640))
    lms = probe.landmarks_from({"pos": [0.0, 0.0, 0.5], "dir": [0.0, 1.0, 0.0]})
    class _Churn(probe.StubWorld):
        def poll(self):
            frames, stamps, reasons = super().poll()
            frames["main"][0, 0] = (self.reads * 7 % 256, self.reads // 3, self.steps)  # a picture that never stops changing
            return frames, stamps, reasons

    world = _Churn(cam, 10.0, 1, lms)
    world.reads = 0
    rows = probe.run_ticks(world, cam, lms, 6, 4, 0.1, 0.0)
    assert not any(r["settled"] for r in rows)
    assert probe.summarize(cam, rows, lms, (255, 255, 255), 40, 10.0)["verdict"] == "UNPROVEN"
    print(f"lag probe stub: lag1 -> lag_m={res1['lag_m']} settled p95_worst_m={res1['settled_read']['p95_worst_m']} PASS; lag0 -> {res0['lag_m']}; never settled -> UNPROVEN")


def main() -> None:
    check_steps_locked_to_period()
    check_settle_rule()
    check_signature()
    check_one_clock_validator()
    check_phase_guard()
    check_stepped_run()
    check_poll_block_after_settle()
    check_poll_before_settle_fails()
    check_unsettled_flagged()
    check_resume_on_exception()
    check_unstepped_unchanged()
    check_lag_probe_stub()
    print("collect stepped ok")


if __name__ == "__main__":
    main()
