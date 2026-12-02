#!/usr/bin/env python3
"""Capture stamp clock: ``cams.<cid>.cap_est`` is on the SAME clock as the pose it is paired with.

* ``--stepped``: the frame is read paused after ``step``; its stamp is the pose
  row's own ``ego.sim_t`` (BeamNG State.time, clock name ``sim_state``) and the
  bracket [cap_lo, cap_hi] contains the sim time the stub rendered.
* Unstepped: perf_counter bracket (clock ``perf``), the same clock as
  ``ego.pc_before/pc_after``; cap_est is the bracket middle, never fitted.
* A stamp in another clock, outside the ego samples, or missing: unstamped
  (row pose, fail closed), never converted, never extrapolated.
* Stale or off-frame ``CapturedFrame`` from a capture worker never enters a tick.

Each check runs on its own so a failure on the pre-change head shows which part is missing.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scripts.collect_scene_lanes as collect  # noqa: E402
import scripts.test_collect_stepped as stub  # noqa: E402

STATE_AHEAD_S = stub.STATE_AHEAD_S  # live: State.time = Timer + 0.667 s


def _picture(image: np.ndarray) -> int:
    """The stub writes (n % 256, n // 256, 7) into pixel (0, 0); the PNG reader may return it BGR."""
    px = [int(v) for v in np.asarray(image)[0, 0]]
    lo = px[0] if px[2] == 7 else px[2]
    assert 7 in (px[0], px[2]), px
    return lo + 256 * px[1]


def _stepped_rows(**kw):
    sim, rows, status, error, text = stub._collect_with_sim_cam(["--stepped"], **kw)
    assert error is None, error
    assert len(rows) >= 3, (len(rows), text[-600:])
    return sim, rows, status


def check_stepped_cap_est_is_pose_clock() -> None:
    """Every stepped row: cap_clock sim_state, cap_est == ego.sim_t (the pose's own clock), unc 0."""
    _sim, rows, _status = _stepped_rows(stop_after=5)
    for row in rows:
        meta = row["cams"]["main"]
        assert meta.get("cap_clock") == "sim_state", meta
        assert meta.get("cap_est") is not None and meta["cap_est"] == row["ego"]["sim_t"], (meta.get("cap_est"), row["ego"]["sim_t"])
        assert meta["cap_lo"] == meta["cap_est"] == meta["cap_hi"] and meta["cap_unc_s"] == 0.0, meta
        assert meta["cap_how"] == "stepped", meta
        # never the Timer clock (State.time - 0.667)
        assert abs(meta["cap_est"] - (row["ego"]["sim_t"] - STATE_AHEAD_S)) > 0.5, meta
    print(f"  stepped: {len(rows)} rows, cap_est == ego.sim_t (sim_state), unc 0")


def check_stepped_bracket_contains_render() -> None:
    """The stub renders picture n at Timer n*0.1 s (State.time n*0.1 + 0.667); the stored bracket holds it."""
    from python.data.raw_frames import read_image_file

    with stub.collect_root() as root:
        sim = stub._Sim()
        out = root / "scene"
        vehicle = stub._SimVehicle(stub.stop_file(out), sim, 5)
        bng = stub._SimBng(vehicle, sim)
        orig = stub.tick._Cam
        stub.tick._Cam = lambda: stub._SimCam(sim)  # type: ignore[assignment]
        import contextlib
        import io
        import json

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                stub.tick._collect(root, out, bng, ["--stepped"])
        finally:
            stub.tick._Cam = orig  # type: ignore[assignment]
        rows = [json.loads(x) for x in (out / "state.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) >= 3, len(rows)
        for row in rows:
            meta = row["cams"]["main"]
            img = read_image_file(out / meta["file"])
            assert img is not None, meta["file"]
            render_state_t = _picture(img) * 0.1 + STATE_AHEAD_S
            lo, hi = meta.get("cap_lo"), meta.get("cap_hi")
            assert lo is not None and hi is not None, meta
            assert lo - 1e-6 <= render_state_t <= hi + 1e-6, (row["i"], render_state_t, lo, hi)
    print(f"  stepped: rendered sim time inside [cap_lo, cap_hi] on {len(rows)} rows")


def check_unstepped_cap_est_is_perf_mid() -> None:
    """Unstepped rows: cap_clock perf (= ego.pc_* clock), cap_est is the bracket middle (no fit)."""
    _sim, rows, _status, error, _text = stub._collect_with_sim_cam([], stop_after=5, poison=True)
    assert error is None, error
    stamped = 0
    for row in rows:
        meta = row["cams"]["main"]
        ego = row["ego"]
        assert ego.get("pc_before") is not None and ego.get("pc_after") is not None, ego
        if meta.get("cap_lo") is None:
            assert meta.get("cap_est") is None and meta.get("cap_clock") is None, meta  # no lower bound: unstamped
            continue
        stamped += 1
        assert meta["cap_clock"] == "perf", meta
        assert meta["cap_lo"] <= meta["cap_est"] <= meta["cap_hi"], meta
        assert abs(meta["cap_est"] - 0.5 * (meta["cap_lo"] + meta["cap_hi"])) < 2e-6, meta
        assert abs(meta["cap_unc_s"] - 0.5 * (meta["cap_hi"] - meta["cap_lo"])) < 2e-6, meta
        assert meta["cap_hi"] <= ego["pc_before"] + 1e-6, (meta, ego)  # frames are read before the pose
    assert stamped >= 1, [r["cams"]["main"] for r in rows]
    print(f"  unstepped: {stamped}/{len(rows)} rows stamped on perf, cap_est = bracket middle")


def _row(i: int, *, sim_t: float, pc: float, x: float, cam: dict) -> dict:
    return {"i": i, "segment": "s0", "ego": {"pos": [x, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "sim_t": sim_t,
                                            "pc_before": pc - 0.005, "pc_after": pc + 0.005},
            "cams": {"main": cam}}


def _sim_rows(n: int = 5, v: float = 10.0) -> list[dict]:
    return [_row(k, sim_t=10.0 + 0.1 * k, pc=500.0 + 0.3 * k, x=v * 0.1 * k,
                 cam={"cap_lo": 10.0 + 0.1 * k, "cap_hi": 10.0 + 0.1 * k, "cap_est": 10.0 + 0.1 * k,
                      "cap_unc_s": 0.0, "cap_how": "stepped", "cap_clock": "sim_state"}) for k in range(n)]


def check_mixed_clock_is_unstamped() -> None:
    """A stamp whose declared clock is not the pose clock, or a sim stamp that is not the row's sim_t: unstamped."""
    from python.data.capture_stamp import pose_bracket, stamp_clock_ok

    rows = _sim_rows()
    got = pose_bracket(rows, 2, "main")
    assert got["how"] == "stamped" and got["clock"] == "sim_state" and got["unc_m"] == 0.0, got
    assert got["poses"][1]["pos"] == rows[2]["ego"]["pos"], got
    assert got["lo"] == got["hi"] == rows[2]["ego"]["sim_t"], got  # sim_state: exact, no widening
    bad = [
        {"cap_clock": "timer"},  # unknown clock: never converted
        {"cap_clock": None},
        {"cap_clock": "perf"},  # declares perf but holds sim seconds: outside every ego perf sample
        {"cap_est": rows[2]["ego"]["sim_t"] - STATE_AHEAD_S,  # Timer value under a sim_state label
         "cap_lo": rows[2]["ego"]["sim_t"] - STATE_AHEAD_S, "cap_hi": rows[2]["ego"]["sim_t"] - STATE_AHEAD_S},
    ]
    for change in bad:
        r = [dict(x, cams={"main": dict(x["cams"]["main"])}) for x in rows]
        r[2]["cams"]["main"].update(change)
        assert stamp_clock_ok(r[2], "main") is False, change
        got = pose_bracket(r, 2, "main")
        assert got["how"] == "unstamped" and got["poses"][0]["pos"] == rows[2]["ego"]["pos"], (change, got)
    print("  mixed / unknown / Timer-valued clock -> unstamped row pose")


def check_no_extrapolation() -> None:
    from python.data.capture_stamp import pose_bracket

    rows = _sim_rows()
    for t in (rows[0]["ego"]["sim_t"] - 0.05, rows[-1]["ego"]["sim_t"] + 0.05):
        r = [dict(x, cams={"main": dict(x["cams"]["main"])}) for x in rows]
        k = 0 if t < rows[0]["ego"]["sim_t"] else len(rows) - 1
        r[k]["cams"]["main"].update(cap_lo=t, cap_hi=t, cap_est=t, cap_how="changed")
        got = pose_bracket(r, k, "main")
        assert got["how"] == "unstamped", (t, got)
    # perf: a bracket reaching past the last ego read is not extrapolated
    perf = [_row(k, sim_t=10.0 + 0.1 * k, pc=500.0 + 0.3 * k, x=3.0 * k,
                 cam={"cap_lo": 500.0 + 0.3 * k - 0.2, "cap_hi": 500.0 + 0.3 * k - 0.01,
                      "cap_est": 500.0 + 0.3 * k - 0.105, "cap_unc_s": 0.095, "cap_how": "changed",
                      "cap_clock": "perf"}) for k in range(4)]
    assert pose_bracket(perf, 0, "main")["how"] == "unstamped"  # lo is before the first ego read
    mid = pose_bracket(perf, 2, "main")
    assert mid["how"] == "stamped" and mid["clock"] == "perf", mid
    assert mid["lo"] <= mid["poses"][1]["t"] <= mid["hi"], mid
    # perf: widened by the ego read's half window (0.005 s here: the pose was read somewhere inside it)
    c = perf[2]["cams"]["main"]
    assert abs(mid["lo"] - (c["cap_lo"] - 0.005)) < 1e-9 and abs(mid["hi"] - (c["cap_hi"] + 0.005)) < 1e-9, mid
    print("  stamps outside the ego samples -> unstamped (never extrapolated)")


def check_missing_fails_closed() -> None:
    from python.data.capture_stamp import clip_label_grade, pose_bracket, stepped_stamp

    rows = _sim_rows()
    for drop in ("cap_est", "cap_lo", "cap_hi", "cap_clock"):
        r = [dict(x, cams={"main": dict(x["cams"]["main"])}) for x in rows]
        r[2]["cams"]["main"].pop(drop)
        assert pose_bracket(r, 2, "main")["how"] == "unstamped", drop
    settled = {"settled": True, "same_as_prev_tick": False}
    assert stepped_stamp(12.3, settled, 8.0)["cap_est"] == 12.3
    for info, sim_t, speed, why in (
        ({"settled": False, "same_as_prev_tick": False}, 12.3, 8.0, "unsettled"),
        ({"settled": True, "same_as_prev_tick": True}, 12.3, 8.0, "stale"),  # moving car, same picture
        (settled, None, 8.0, "no_sim_t"),
        (settled, float("nan"), 8.0, "no_sim_t"),
        ({"settled": True, "same_as_prev_tick": True}, 12.3, None, "stale"),  # speed unknown: cannot clear it
    ):
        got = stepped_stamp(sim_t, info, speed)
        assert got["cap_est"] is None and got["cap_lo"] is None and got["cap_clock"] is None, got
        assert got["cap_how"] == why, (why, got)
    still = stepped_stamp(12.3, {"settled": True, "same_as_prev_tick": True}, 0.0)
    assert still["cap_est"] == 12.3, still  # standing still: the same picture is the current one
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        assert clip_label_grade(d)["label_grade"] is False
    print("  missing stamp / unsettled / stale / no sim_t -> unstamped; no qc -> not label-grade")


def check_signature_definition() -> None:
    """One signature: stale_frame_qc's definition (sha256 over repr((shape, dtype.str)) + bytes), also before it is on main."""
    import hashlib

    from python.collect.stepped import signature_fn
    from python.data.capture_stamp import frame_sig

    arr = (np.arange(4 * 5 * 3) % 251).astype(np.uint8).reshape(4, 5, 3)
    h = hashlib.sha256()
    h.update(repr((tuple(int(v) for v in arr.shape), arr.dtype.str)).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    want = h.hexdigest()  # origin/gvd/stale-frame-qc 399e655 frame_signature on an array
    assert frame_sig(arr) == want, frame_sig(arr)
    assert signature_fn()[0](arr) == want
    try:
        from python.train.stale_frame_qc import frame_signature  # type: ignore[import-not-found]
    except ImportError:
        frame_signature = None
    if frame_signature is not None:
        assert frame_signature(arr) == want
    print("  recorder signature == stale_frame_qc.frame_signature definition")


def check_captured_frame_gate() -> None:
    """Capture-worker contract: stale (seq not newer than the step) or off-frame (>1 sim frame) never enters a tick."""
    from dataclasses import FrozenInstanceError

    from python.data.capture_stamp import CapturedFrame, admit_captured

    img = np.zeros((2, 2, 3), np.uint8)
    ok = CapturedFrame(frame=img, seq=8, sim_frame_id=120, cap_est=2.0, sig="a")
    try:
        ok.seq = 9  # type: ignore[misc]
        raise AssertionError("CapturedFrame must be frozen")
    except FrozenInstanceError:
        pass
    assert admit_captured(ok, after_seq=7, pose_sim_frame_id=120) == (ok, None)
    assert admit_captured(ok, after_seq=7, pose_sim_frame_id=121) == (ok, None)  # 1 frame: allowed
    for cf, kw, why in (
        (None, {"after_seq": 7, "pose_sim_frame_id": 120}, "missing"),
        (ok, {"after_seq": 8, "pose_sim_frame_id": 120}, "stale"),
        (ok, {"after_seq": 9, "pose_sim_frame_id": 120}, "stale"),
        (ok, {"after_seq": 7, "pose_sim_frame_id": 122}, "off_frame"),
        (ok, {"after_seq": 7, "pose_sim_frame_id": None}, "off_frame"),
        (CapturedFrame(img, 8, None, 2.0, "a"), {"after_seq": 7, "pose_sim_frame_id": 120}, "off_frame"),
        (CapturedFrame(img, 8, 120, float("nan"), "a"), {"after_seq": 7, "pose_sim_frame_id": 120}, "no_cap_est"),
    ):
        got, reason = admit_captured(cf, **kw)
        assert got is None and reason == why, (kw, reason)
    print("  CapturedFrame: stale / off-frame / missing / no cap_est -> recorded missing")


def main() -> int:
    failed = 0
    for check in (check_stepped_cap_est_is_pose_clock, check_stepped_bracket_contains_render,
                  check_unstepped_cap_est_is_perf_mid, check_mixed_clock_is_unstamped, check_no_extrapolation,
                  check_missing_fails_closed, check_signature_definition, check_captured_frame_gate):
        collect._CAP_PREV.clear() if hasattr(collect, "_CAP_PREV") else None
        try:
            check()
            print(f"ok   {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc(limit=3, file=sys.stdout)
    print("test_capture_clock:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
