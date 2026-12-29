#!/usr/bin/env python3
"""Live RL good/bad tag overlay: sticky events, colors, integration, safety isolation."""
from __future__ import annotations

import ast
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.rl import label_taxonomy as tax
from python.viz import rl_live_tags as tags


def obs(t, **kw):
    base = dict(timestamp_s=float(t), speed_mps=10.0, lane_offset_m=0.0, lane_width_m=3.6)
    base.update(kw)
    return tax.FrameObservation(**base)


def test_initially_empty_and_no_events_hold():
    d = tags.StickyTagDisplay()
    frame = np.zeros((480, 640, 3), np.uint8)
    assert d.current is None
    assert d.update(None) is False
    assert np.array_equal(d.render(frame), frame)


def test_bad_and_good_colors_for_every_label():
    frame = np.zeros((480, 640, 3), np.uint8)
    d = tags.StickyTagDisplay()
    for i, label in enumerate(tax.ALL_LABELS):
        sev = tax.TAXONOMY[label].default_severity
        assert d.update(tags.RLTagEvent(f"b{i}", label, sev, float(i)))
        assert d.current.label == label
        out = d.render(frame)
        assert np.any(np.all(out == tags.RED_BGR, axis=2)), label
        assert not np.any(np.all(out == tags.GREEN_BGR, axis=2)), label
        b, g, r = tags.RED_BGR
        assert r > 150 and r > g * 2 and r > b * 2
    for i, label in enumerate(tags.GOOD_LABELS):
        assert d.update(tags.RLTagEvent(f"g{i}", label, "good", 100.0 + i))
        out = d.render(frame)
        assert np.any(np.all(out == tags.GREEN_BGR, axis=2)), label
        assert not np.any(np.all(out == tags.RED_BGR, axis=2)), label
        b, g, r = tags.GREEN_BGR
        assert g > 100 and g > r * 1.4 and g > b * 1.4


def test_sticky_duplicate_and_stale_events():
    d = tags.StickyTagDisplay()
    first = tags.RLTagEvent("e1", "lane_drift_left", "non_ideal", 1.0)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert d.update(first)
    with mock.patch.object(cv2, "putText", wraps=cv2.putText) as put:
        a = d.render(frame)
        assert put.call_count > 0
        assert put.call_args_list[0][0][1] == "lane_drift_left"
        n = put.call_count
        for t in (1.0, 1.1, 2.0):
            assert not d.update(tags.RLTagEvent("e1", "lane_drift_left", "non_ideal", t))
            assert d.current is first
            assert not d.update(None)
            assert np.array_equal(d.render(frame), a)
        assert put.call_count == n
    assert d.updates == 1
    assert not frame.any()  # input frame is not modified

    good = tags.RLTagEvent("e2", "clean_lane_keep", "good", 3.0)
    assert d.update(good.to_dict())
    assert d.current == good
    assert not d.update(first)  # delayed duplicate never replaces a newer tag
    assert d.current == good
    again = tags.RLTagEvent("e3", "lane_drift_left", "non_ideal", 4.0)
    assert d.update(again)  # a genuinely new occurrence of the same label
    assert d.updates == 3


def test_timestamp_only_events():
    d = tags.StickyTagDisplay()
    e = {"label": "stop_sign_overshoot", "severity": "bad", "timestamp_s": 5.0}
    assert d.update(e)
    assert not d.update(dict(e))
    assert d.update({**e, "timestamp_s": 8.0})
    assert d.updates == 2


def test_reject_generic_and_inconsistent_labels():
    d = tags.StickyTagDisplay()
    bad = [
        ("lane_drift", "bad"),
        ("good", "good"),
        ("bad", "bad"),
        ("lane_drift_left", "good"),
        ("clean_lane_keep", "bad"),
        ("unknown_label", "bad"),
    ]
    for label, sev in bad:
        try:
            tags.RLTagEvent("x", label, sev, 0.0)
        except ValueError:
            continue
        raise AssertionError((label, sev))
    try:
        tags.RLTagEvent("x", "clean_lane_keep", "good", float("nan"))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN timestamp accepted")
    assert d.current is None


def test_stream_merges_ongoing_events_and_emits_good():
    s = tags.LiveRLTagStream(session_id="test")
    events = []

    def feed(start, n, **kw):
        for i in range(n):
            e = s.observe(obs(start + i * 0.25, **kw))
            if e is not None:
                events.append(e)

    feed(0, 9)
    assert [e.label for e in events] == ["clean_lane_keep"]
    feed(2.25, 8, lane_offset_m=-0.9)
    feed(4.25, 1)  # brief gap
    feed(4.5, 4, lane_offset_m=-1.0)
    assert [e.label for e in events] == ["clean_lane_keep", "lane_drift_left"]
    feed(5.5, 10)
    assert [e.label for e in events] == ["clean_lane_keep", "lane_drift_left", "clean_lane_keep"]
    feed(8.0, 1, lane_offset_m=0.9)
    assert events[-1].label == "clean_lane_keep"  # one isolated non-ideal sample is debounced
    feed(8.25, 1, lane_offset_m=0.9)
    assert events[-1].label == "lane_drift_right"
    feed(8.5, 10, lane_offset_m=0.0, lead_dist_m=30.0)
    assert events[-1].label == "safe_following_gap"
    assert len({e.event_id for e in events}) == len(events)


def test_missing_telemetry_does_not_claim_good():
    s = tags.LiveRLTagStream()
    for i in range(40):
        assert s.observe(tax.FrameObservation(timestamp_s=i * 0.25)) is None
    parked = tags.LiveRLTagStream()
    for i in range(40):
        assert parked.observe(obs(i * 0.25, speed_mps=0.0)) is None


def test_smooth_stop():
    s = tags.LiveRLTagStream()
    events = []
    for i in range(40):
        t = i * 0.25
        speed = max(0.0, 4.0 - t)
        e = s.observe(obs(t, speed_mps=speed))
        if e:
            events.append(e.label)
    assert events[-1] == "smooth_stop"
    assert events.count("smooth_stop") == 1


def test_record_rows_and_small_frames():
    s = tags.LiveRLTagStream(session_id="rows")
    e = s.observe_row({"i": 0, "t": 0.0, "ego": {"speed_mps": 10.0}}, extra={"lane_offset_m": 2.0})
    assert e is not None and e.label == "crossed_shoulder_right"
    d = tags.StickyTagDisplay()
    d.update(tax.MistakeEvent("m1", "c", "red_light_violation", "intersection", "critical", "none", "RED", 0, 1, 0.0, 1.0))
    assert d.current.label == "red_light_violation"
    for shape in ((1, 1, 3), (20, 40, 3), (480, 150, 3), (800, 1280, 3)):
        frame = np.zeros(shape, np.uint8)
        out = d.render(frame)
        assert out.shape == frame.shape and out.dtype == frame.dtype


def live_state(offset=0.0, engaged=True):
    return {
        "engaged": engaged,
        "ego": {"speed_mps": 10.0, "yaw_rate": 0.0, "throttle": 0.2, "brake": 0.0},
        "planner": {"corridor_width": 3.6, "curvature": 0.0, "ttc_lead": None, "aeb": "off", "lane_source": "pair"},
        "path_ego": [{"x": -offset, "y": float(y)} for y in range(0, 12)],
        "path_debug_preview": False,
        "tracks": [],
        "signs": [],
    }


def test_supervisor_overlay_and_sidecar():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        o = tags.SupervisorRLTags(p)
        _settle(o)
        frame = np.zeros((800, 1280, 3), np.uint8)
        writes = 0
        reader = tags.TagFileReader(p)
        for i in range(12):
            st = live_state(-0.8)
            before = copy.deepcopy(st)
            out = o.tick_and_render(frame, st, steer=0.0, now=100.0 + i * 0.25)
            _settle(o)
            assert st == before  # display only: supervisor state is read-only
            if i == 1:
                writes = p.stat().st_mtime_ns
                content = p.read_bytes()
            if i >= 1:
                assert p.read_bytes() == content
        assert o.display.current.label == "lane_drift_left"
        assert o.display.updates == 1
        assert p.stat().st_mtime_ns == writes
        assert not np.array_equal(out, frame)
        assert reader.read()["label"] == "lane_drift_left"

        for i in range(12, 24):
            o.tick_and_render(frame, live_state(0.0), steer=0.0, now=100.0 + i * 0.25)
        assert o.display.current.label == "clean_lane_keep"
        current = o.display.current
        o.tick_and_render(frame, live_state(0.9, engaged=False), steer=0.0, now=107.0)
        assert o.display.current is current

        # Malformed telemetry must not raise into the supervisor loop.
        out = o.tick_and_render(frame, {"engaged": True, "ego": "bad"}, steer=None, now=108.0)
        assert out.shape == frame.shape
        o.close()
        assert reader.read() is None


def test_live_adapter_directions_and_lead():
    s = tags.SupervisorRLTags(None)
    frame = np.zeros((480, 640, 3), np.uint8)
    s.tick_and_render(frame, live_state(0.8), steer=0.0, now=0.0)
    assert s.display.current is None
    s.tick_and_render(frame, live_state(0.8), steer=0.0, now=0.2)
    assert s.display.current.label == "lane_drift_right"
    s = tags.SupervisorRLTags(None)
    st = live_state()
    st["tracks"] = [{"id": 3, "class": "vehicle", "x": 0.0, "y": 8.0, "speed_mps": -6.0}]
    st["planner"].update(cipv_id=3, ttc_lead=1.2)
    s.tick_and_render(frame, st, steer=0.0, now=0.0)
    assert s.display.current.label in ("late_braking_lead_car", "tailgating_lead_car")
    assert s.display.current.severity != "good"


def test_rl_view_replay_and_live_http():
    import urllib.request
    from python.viz import rl_view_ui as ui

    cam = ui.camera_model_from_pose()
    frames = [
        ui._record_to_frame({"frame_idx": i, "timestamp_s": float(i), "labels": lbl, **extra}, i)
        for i, (lbl, extra) in enumerate([
            (["late_braking_lead_car"], {}),
            (["late_braking_lead_car"], {}),
            (["clean_lane_keep"], {}),
            (["clean_lane_keep"], {}),
            (["late_braking_lead_car"], {}),
        ])
    ]
    art = ui.RLRunArtifacts("run", {}, frames, cam, "")
    idx = ui.RLTimelineIndex(frames)
    replay = tags.timeline_tags(frames)
    assert replay[0] == replay[1]
    assert replay[1].label == "late_braking_lead_car"
    assert replay[2] == replay[3] and replay[2].label == "clean_lane_keep"
    assert replay[4].event_id != replay[0].event_id

    raw = np.zeros((cam.height, cam.width, 3), np.uint8)
    d = tags.StickyTagDisplay()
    d.update(replay[0])
    rendered = ui.render_rl_view_frame(raw, frames[0], cam, timeline=idx, tag_display=d)
    plain = ui.render_rl_view_frame(raw, frames[0], cam, timeline=idx, show_overlay=False)
    assert np.array_equal(plain, raw)
    assert np.any(np.all(rendered == tags.RED_BGR, axis=2))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        o = tags.SupervisorRLTags(p)
        o.tick_and_render(raw, live_state(-0.8), steer=0.0, now=0.0)
        o.tick_and_render(raw, live_state(-0.8), steer=0.0, now=0.2)
        _settle(o)
        with ui.RLViewServer(art, port=0, live_tags_path=p) as srv:
            def get(path):
                with urllib.request.urlopen(srv.base_url + path, timeout=5) as r:
                    return r.read()
            live = json.loads(get("/api/live-tags"))
            assert live["enabled"] is True and live["tag"]["label"] == "lane_drift_left"
            assert json.loads(get("/api/frame/2"))["tag"]["label"] == "clean_lane_keep"
            html = get("/").decode("utf-8")
            assert 'id="rlTag"' in html and "showRLTag" in html
        o.close()


def test_supervisor_flag_default_off_and_wiring():
    from python.run_vision import build_parser

    ap = build_parser()
    assert ap.parse_args([]).rl_live_tags is False
    assert ap.parse_args(["--rl-live-tags"]).rl_live_tags is True
    src = (ROOT / "python/run_vision.py").read_text(encoding="utf-8")
    assert "rl_tags.tick_and_render(" in src
    assert src.index("rl_tags.tick_and_render(") < src.index("cv2.imshow(win, stage_frame)")


def test_display_only_imports():
    import subprocess

    path = ROOT / "python/viz/rl_live_tags.py"
    src = path.read_text(encoding="utf-8")
    src.encode("ascii")
    forbidden = ("python.control", "python.runtime.state_io", "python.runtime.frame_gate",
                 "python.data.record", "torch", "beamngpy", "python.run_vision")
    for node in ast.walk(ast.parse(src)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            assert not n.startswith(forbidden), n
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys, python.viz.rl_live_tags; import python.rl.label_taxonomy; "
         "bad=[m for m in sys.modules if m.startswith('python.control') or m in ('torch','beamngpy','python.runtime.state_io')]; "
         "assert not bad, bad"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )
    assert probe.returncode == 0, probe.stderr


def test_browser_tag_changes_only_for_new_event():
    import re
    import shutil
    import subprocess
    from python.viz.rl_view_ui import build_rl_view_html

    html = build_rl_view_html("test", live_tags=True)
    assert "const liveTags = true;" in html
    assert "const liveTags = false;" in build_rl_view_html("test")
    node = shutil.which("node")
    if node is None:
        print("SKIP browser JavaScript test: node not available")
        return
    start = html.index("let shownTag = null;")
    end = html.index("async function pollLiveTag")
    script = (
        "let writes=0, content=''; const el={style:{},hidden:true};\n"
        "Object.defineProperty(el,'textContent',{get(){return content;},set(v){writes++;content=v;}});\n"
        "const document={getElementById(){return el;}}; const liveTags=true;\n"
        + html[start:end]
        + """
const a = {event_id:'1', label:'lane_drift_left', color_hex:'#d22828'};
const b = {event_id:'2', label:'clean_lane_keep', color_hex:'#148c3c'};
showRLTag(a); showRLTag({...a}); showRLTag({...a});
if (writes !== 1 || el.textContent !== a.label || el.style.background !== a.color_hex) throw new Error('duplicate');
showRLTag(b);
if (writes !== 2 || el.textContent !== b.label || el.style.background !== b.color_hex) throw new Error('new event');
"""
    )
    res = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr
    full = re.search(r"<script>(.*?)<\/script>", html, re.S)
    assert full is not None
    res = subprocess.run([node, "--check", "-"], input=full.group(1), capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr


def test_real_recorded_clips():
    clips = [
        Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"),
        Path("/workspace/rv-preview-run/clips/clip015"),
    ]
    available = [p for p in clips if (p / "state.jsonl").is_file()]
    if not available:
        print("SKIP real recorded clips: not available")
        return
    for clip in available:
        states = tax.carry_forward_sparse_traffic(tax._read_jsonl(clip / "state.jsonl"))
        gt = tax._read_jsonl(clip / "gt.jsonl") if (clip / "gt.jsonl").is_file() else []
        sig = tax._read_jsonl(clip / "signals.jsonl") if (clip / "signals.jsonl").is_file() else []
        stream = tags.LiveRLTagStream(session_id=clip.name)
        display = tags.StickyTagDisplay()
        polarities = set()
        for i, row in enumerate(states):
            before = display.current
            ev = stream.observe_row(row, gt_row=gt[i] if i < len(gt) else None,
                                    signal_row=sig[i] if i < len(sig) else None)
            changed = display.update(ev)
            assert changed == (ev is not None)
            if ev is None:
                assert display.current is before
            else:
                assert ev.label in tax.TAXONOMY or ev.label in tags.GOOD_LABELS
                polarities.add(ev.severity == "good")
        assert polarities == {True, False}, (clip, polarities)


def _settle(o):
    # Read the sidecar only after the background writer finishes.
    assert o.flush(5.0), "sidecar writer did not settle"


def _labels(s, frames):
    out = []
    for t, kw in frames:
        e = s.observe(obs(t, **kw))
        if e is not None:
            out.append((t, e.label))
    return out


def _wait_until(predicate, timeout=5.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_reject_empty_event_id():
    try:
        tags.RLTagEvent("", "clean_lane_keep", "good", 0.0)
    except ValueError:
        return
    raise AssertionError("empty event_id accepted")


def test_positive_label_boundaries_and_directions():
    p = tags.positive_label
    assert p(obs(0, lead_dist_m=12.0)) == "clean_lane_keep"
    assert p(obs(0, lead_dist_m=15.0)) == "safe_following_gap"
    assert p(obs(0, speed_mps=20.0, lead_dist_m=60.0)) == "safe_following_gap"
    assert p(obs(0, speed_mps=20.0, lead_dist_m=100.0)) == "clean_lane_keep"
    assert p(obs(0, speed_mps=20.0, lead_dist_m=100.0, lane_offset_m=None)) is None
    assert p(obs(0, curvature_inv_m=0.03)) == "smooth_left_turn"
    assert p(obs(0, curvature_inv_m=-0.03)) == "smooth_right_turn"

    cruise = dict(lane_offset_m=None, a_lon_mps2=0.0, steer_rate_per_s=0.0)
    assert p(obs(0, **cruise)) == "smooth_cruising"
    assert p(obs(0, **{**cruise, "a_lon_mps2": 3.0})) is None
    assert p(obs(0, **{**cruise, "a_lon_mps2": -3.0})) is None
    assert p(obs(0, **{**cruise, "steer_rate_per_s": 2.0})) is None
    assert p(obs(0, **{**cruise, "steer_rate_per_s": -2.0})) is None
    assert p(obs(0, **{**cruise, "speed_mps": 1.5})) is None
    assert p(obs(0, **{**cruise, "speed_mps": 2.0})) == "smooth_cruising"


def _stop_sequence(lane=0.0):
    return (
        [(i * 0.25, dict(speed_mps=3.0, a_lon_mps2=0.0, lane_offset_m=lane)) for i in range(3)]
        + [(0.75 + i * 0.25, dict(speed_mps=1.5, a_lon_mps2=-0.2)) for i in range(8)]
        + [(2.75 + i * 0.25, dict(speed_mps=0.0, a_lon_mps2=0.0)) for i in range(8)]
    )


def test_stop_after_mistake_is_not_smooth_stop():
    good = _labels(tags.LiveRLTagStream("good"), _stop_sequence())
    assert good[-1] == (3.25, "smooth_stop"), good
    bad = _labels(tags.LiveRLTagStream("bad"), _stop_sequence(lane=-0.9))
    assert bad == [(0.25, "lane_drift_left")], bad


def test_no_lane_keep_tag_mid_stop():
    seq = [(i * 0.25, dict(speed_mps=3.0, a_lon_mps2=0.0)) for i in range(6)]
    seq += [(1.5 + i * 0.25, dict(speed_mps=1.5, a_lon_mps2=-0.2)) for i in range(12)]
    seq += [(4.5 + i * 0.25, dict(speed_mps=0.0, a_lon_mps2=0.0)) for i in range(6)]
    s = tags.LiveRLTagStream("stop")
    got = _labels(s, seq)
    assert got == [(1.0, "clean_lane_keep"), (5.0, "smooth_stop")], got

    seq = [(0.0, dict(speed_mps=3.0, a_lon_mps2=0.0))]
    seq += [(0.25 + i * 0.25, dict(speed_mps=1.5, a_lon_mps2=-0.2)) for i in range(12)]
    assert _labels(tags.LiveRLTagStream("early"), seq) == []


def test_isolated_nonideal_does_not_reset_good_candidate():
    seq = [(0.0, {}), (0.25, {}), (0.5, {"lane_offset_m": 0.9}), (0.75, {}), (1.0, {}), (1.25, {})]
    s = tags.LiveRLTagStream("debounce")
    assert _labels(s, seq) == [(1.0, "clean_lane_keep")]
    assert s._stop_clean


def test_severity_priority_stream_and_timeline():
    from types import SimpleNamespace

    red = dict(red_light_active=True, red_light_dist_m=-1.0, speed_mps=5.0)
    seq = [(t, red) for t in (0.0, 0.25, 0.5)]
    seq += [(0.75 + i * 0.25, {"lane_offset_m": -0.9}) for i in range(4)]
    assert _labels(tags.LiveRLTagStream("a"), seq) == [(0.0, "red_light_violation")]

    seq = [(i * 0.25, {"lane_offset_m": -0.9}) for i in range(2)]
    seq += [(0.5, {**red, "lane_offset_m": -0.9})]
    assert _labels(tags.LiveRLTagStream("b"), seq) == [
        (0.25, "lane_drift_left"), (0.5, "red_light_violation")
    ]

    frames = [SimpleNamespace(labels=["lane_drift_left", "red_light_violation"], timestamp_s=0.0),
              SimpleNamespace(labels=["red_light_violation", "lane_drift_left"], timestamp_s=1.0)]
    assert [(e.label, e.severity) for e in tags.timeline_tags(frames)] == [
        ("red_light_violation", "critical"), ("red_light_violation", "critical")
    ]


def test_repeated_mistake_after_recovery_is_new_event():
    seq = [(i * 0.25, {"lane_offset_m": -0.9 if (i < 2 or i >= 12) else 0.0}) for i in range(14)]
    got = _labels(tags.LiveRLTagStream("repeat"), seq)
    assert [x for x in got if x[1] == "lane_drift_left"] == [
        (0.25, "lane_drift_left"), (3.25, "lane_drift_left")
    ], got


def test_time_reversal_reemits_mistake():
    s = tags.LiveRLTagStream("reverse")
    events = [s.observe(obs(t, lane_offset_m=-0.9)) for t in (1.0, 1.25, 0.0, 0.25)]
    assert [None if e is None else (e.timestamp_s, e.label) for e in events] == [
        None, (1.25, "lane_drift_left"), None, (0.25, "lane_drift_left")
    ]
    assert events[1].event_id != events[3].event_id


def test_duplicate_timestamp_is_ignored():
    s = tags.LiveRLTagStream("dup")
    first = obs(0.0)
    assert s.observe(first) is None
    assert s.observe(obs(0.0, lane_offset_m=-0.9)) is None
    assert s._prev is first
    assert s.observe(obs(0.25, lane_offset_m=-0.9)) is None  # only one distinct sample so far
    e = s.observe(obs(0.5, lane_offset_m=-0.9))
    assert e is not None and e.label == "lane_drift_left"


def test_supervisor_ignores_stale_frames():
    s = tags.SupervisorRLTags(None)
    st = live_state(-0.9)
    st["frame_stale"] = True
    for i in range(10):
        s.tick_and_render(None, st, steer=0.0, now=i * 0.1)
    assert s.display.current is None
    assert s.stream.current is None
    st["frame_stale"] = False
    s.tick_and_render(None, st, steer=0.0, now=2.0)
    s.tick_and_render(None, st, steer=0.0, now=2.1)
    assert s.display.current is not None and s.display.current.label == "lane_drift_left"


def test_supervisor_turn_directions():
    for curv, expected in ((-0.03, "smooth_left_turn"), (0.03, "smooth_right_turn")):
        s = tags.SupervisorRLTags(None)
        st = live_state()
        st["planner"]["curvature"] = curv
        for i in range(20):
            s.tick_and_render(None, st, steer=0.0, now=i * 0.1)
        assert s.display.current is not None and s.display.current.label == expected, (curv, s.display.current)


def test_supervisor_lead_lane_and_relative_speed():
    def captured(tracks):
        s = tags.SupervisorRLTags(None)
        st = live_state()
        st["tracks"] = tracks
        s.tick_and_render(None, st, steer=0.0, now=0.0)
        assert s.errors == 0
        o = s.stream._prev
        return (o.lead_dist_m, o.lead_rel_speed_mps)

    for side in (-3.0, 3.0):
        adjacent = {"id": 7, "class": "vehicle", "x": side, "y": 4.0, "speed_mps": 0.0}
        assert captured([adjacent]) == (None, None)
        ahead = {"id": 8, "class": "vehicle", "x": 1.0, "y": 30.0, "speed_mps": -2.0}
        assert captured([adjacent, ahead]) == (30.0, 2.0)

    assert captured([{"id": 1, "class": "vehicle", "x": 0.0, "y": 20.0, "speed_mps": -3.0}]) == (20.0, 3.0)
    assert captured([{"id": 1, "class": "vehicle", "x": 0.0, "y": 20.0, "speed_mps": 3.0}]) == (20.0, -3.0)

    s = tags.SupervisorRLTags(None)
    st = live_state()
    st["tracks"] = [{"id": 7, "class": "vehicle", "x": 3.0, "y": 4.0, "speed_mps": 0.0}]
    for i in range(20):
        s.tick_and_render(None, st, steer=0.0, now=i * 0.1)
    assert s.display.current is not None and s.display.current.label == "clean_lane_keep"


def test_supervisor_throttles_to_ten_hz():
    s = tags.SupervisorRLTags(None)
    st = live_state(-0.9)
    for t in (0.0, 0.02, 0.04, 0.06, 0.08):
        s.tick_and_render(None, st, steer=0.0, now=t)
    assert s.stream._prev.timestamp_s == 0.0
    assert s.display.current is None
    s.tick_and_render(None, st, steer=0.0, now=0.1)
    assert s.stream._prev.timestamp_s == 0.1
    assert s.display.current.label == "lane_drift_left"


def test_sidecar_rejects_nan_and_preserves_previous():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        assert tags._write_sidecar(p, {"active": True, "tag": None})
        before = p.read_bytes()
        for value in (float("nan"), float("inf"), float("-inf")):
            try:
                tags._write_sidecar(p, {"active": True, "tag": None, "value": value})
            except ValueError:
                pass
            else:
                raise AssertionError(f"non-finite value written: {value}")
            assert p.read_bytes() == before


def test_sidecar_atomic_replacement():
    import errno

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        assert tags._write_sidecar(p, {"active": True, "tag": None})
        before = p.read_bytes()
        new = {"active": True, "tag": tags.RLTagEvent("n", "clean_lane_keep", "good", 1.0).to_dict()}
        real_replace = os.replace
        seen = []

        def replace(src, dst):
            # Until replacement, readers still see the complete old file.
            seen.append((Path(dst), p.read_bytes(), json.loads(Path(src).read_text(encoding="utf-8"))))
            return real_replace(src, dst)

        if os.name == "posix":
            with open(p, "rb") as old_reader:
                with mock.patch("os.replace", side_effect=replace):
                    assert tags._write_sidecar(p, new)
                # An existing open handle keeps the old inode; the target is replaced, not rewritten.
                assert old_reader.read() == before
        else:
            with mock.patch("os.replace", side_effect=replace):
                assert tags._write_sidecar(p, new)
        assert seen == [(p, before, new)], seen
        assert json.loads(p.read_text(encoding="utf-8")) == new

        saved = p.read_bytes()
        with mock.patch("os.replace", side_effect=OSError(errno.ENOSPC, "full")):
            assert tags._write_sidecar(p, {"active": False, "tag": None}) is False
        assert p.read_bytes() == saved
        assert sorted(os.listdir(td)) == [tags.SIDECAR_NAME]


def test_sidecar_contains_write_errors():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        assert tags._write_sidecar(p, {"active": True, "tag": None})
        saved = p.read_bytes()
        for err in (PermissionError("denied"), OSError(28, "full"), FileNotFoundError("gone")):
            with mock.patch("os.replace", side_effect=err):
                assert tags._write_sidecar(p, {"active": False, "tag": None}) is False
            assert p.read_bytes() == saved
            assert sorted(x.name for x in Path(td).iterdir()) == [tags.SIDECAR_NAME]


def test_sidecar_refuses_control_bus_files():
    names = ("gvd_state.json", "gvd_cmd.json", "gvd_engage.json", "gvd_bot_engage.json", "gvd_link.json", "gvd_ego.json")
    with tempfile.TemporaryDirectory() as td:
        for name in names:
            for variant in (name, name.upper()):
                p = Path(td) / variant
                p.write_text("control", encoding="utf-8")
                try:
                    o = tags.SupervisorRLTags(p)
                except ValueError:
                    pass
                else:
                    _settle(o)
                    o.close()
                    raise AssertionError(f"control bus file accepted: {variant}")
                assert p.read_text(encoding="utf-8") == "control"


def test_sidecar_reader_limits_and_inactive():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        tag = tags.RLTagEvent("q", "lane_drift_left", "non_ideal", 1.0).to_dict()
        reader = tags.TagFileReader(p)
        assert tags._write_sidecar(p, {"active": True, "tag": tag})
        assert reader.read() == tag
        assert tags._write_sidecar(p, {"active": False, "tag": tag, "padding": "inactive"})
        assert reader.read() is None
        assert tags._write_sidecar(p, {"tag": tag})
        assert reader.read() is None

        base = json.dumps({"active": True, "tag": tag})
        p.write_text(base + " " * (16384 - len(base)), encoding="utf-8")
        assert p.stat().st_size == 16384
        assert reader.read() == tag
        p.write_text(base + " " * (16385 - len(base)), encoding="utf-8")
        assert reader.read() is None


def _browser_script(live):
    import shutil
    from python.viz.rl_view_ui import build_rl_view_html

    node = shutil.which("node")
    if node is None:
        print("SKIP browser JavaScript test: node not available")
        return None, ""
    html = build_rl_view_html("test", live_tags=live)
    assert f"const liveTags = {'true' if live else 'false'};" in html
    script = (
        """
const assert = require('assert');
const els = {};
const document = {getElementById(id) {
  if (!els[id]) els[id] = {style:{}, textContent:'', hidden:true, checked:true, value:'', replaceChildren(){}, appendChild(){}};
  return els[id];
}};
function setTimeout() {}
function makeElement() { return {style:{}}; }
function renderKeyValues() {}
let current = null;
let frames = [];
let curPos = 0;
async function fetchJson(url) {
  if (url === '/api/live-tags') return {tag: current};
  const i = Number(url.split('/').pop());
  return {index:i, frame_id:String(i), timestamp_s:i, speed_mps:0, lat_div_m:null,
          delta:null, note:'', badges:[], tag:frames[i].tag};
}
"""
        + f"const liveTags = {'true' if live else 'false'};\n"
        + html[html.index("let shownTag = null;"):html.index("async function fetchJson")]
        + html[html.index("async function showFrame(pos)"):html.index("async function reloadFrames()")]
    )
    return node, script


def _run_browser(live, body, data=None):
    import subprocess

    node, script = _browser_script(live)
    if node is None:
        return
    script += "frames = " + json.dumps(data or []) + ";\n"
    script += "(async () => {\n" + body + "\n})().catch(e => { console.error(e); process.exit(1); });"
    res = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stderr


def test_browser_recorded_scrub_before_first_tag():
    from types import SimpleNamespace

    timeline = tags.timeline_tags([
        SimpleNamespace(labels=l, timestamp_s=float(i))
        for i, l in enumerate([[], [], ["late_braking_lead_car"], []])
    ])
    assert timeline[0] is None and timeline[1] is None
    data = [{"index": i, "tag": None if e is None else e.to_dict()} for i, e in enumerate(timeline)]
    _run_browser(False, """
const el = document.getElementById('rlTag');
await showFrame(0);
assert.strictEqual(el.hidden, true);
await showFrame(2);
assert.strictEqual(el.hidden, false);
assert.strictEqual(el.textContent, 'late_braking_lead_car');
await showFrame(3);
assert.strictEqual(el.hidden, false);
assert.strictEqual(el.textContent, 'late_braking_lead_car');
await showFrame(0);
assert.strictEqual(el.hidden, true, 'recorded tag must clear before the first tag');
assert.strictEqual(shownTag, null);
await showFrame(2);
assert.strictEqual(el.hidden, false);
assert.strictEqual(el.textContent, 'late_braking_lead_car');
""", data)


def test_browser_live_null_clears_and_same_event_can_return():
    _run_browser(True, """
const el = document.getElementById('rlTag');
const a = {event_id:'1', label:'lane_drift_left', color_hex:'#d22828'};
current = a;
await pollLiveTag();
assert.strictEqual(el.hidden, false);
assert.strictEqual(el.textContent, a.label);
current = null;
await pollLiveTag();
assert.strictEqual(el.hidden, true, 'live null tag must clear');
assert.strictEqual(shownTag, null);
current = a;
await pollLiveTag();
assert.strictEqual(el.hidden, false);
assert.strictEqual(el.style.background, a.color_hex);
""")


def test_sidecar_stalled_write_does_not_block_loop():
    import threading
    import time

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        real = tags._write_sidecar
        entered = threading.Event()
        finished = threading.Event()
        release = threading.Event()
        gate = {"on": False}

        def slow(path, payload):
            if gate["on"] and not entered.is_set():
                entered.set()
                release.wait(0.3)
                try:
                    return real(path, payload)
                finally:
                    finished.set()
            return real(path, payload)

        o = None
        with mock.patch.object(tags, "_write_sidecar", side_effect=slow):
            try:
                o = tags.SupervisorRLTags(p)
                _settle(o)
                gate["on"] = True
                start = time.perf_counter()
                o.tick_and_render(None, live_state(-0.8), steer=0.0, now=0.0)
                o.tick_and_render(None, live_state(-0.8), steer=0.0, now=0.2)
                assert entered.wait(5.0)
                heartbeats = 0
                for i in range(10):
                    heartbeats += 1  # stands for the next supervisor heartbeat
                    o.tick_and_render(None, {"engaged": False}, now=0.3 + i * 0.2)
                elapsed = time.perf_counter() - start
                assert elapsed < 0.25, f"display loop waited {elapsed:.3f}s for a stalled sidecar write"
                assert heartbeats == 10
                assert o.display.current.label == "lane_drift_left"
                assert finished.wait(5.0)
                _settle(o)
                assert tags.TagFileReader(p).read()["label"] == "lane_drift_left"
            finally:
                release.set()
                if o is not None:
                    o.close()
        assert json.loads(p.read_text(encoding="utf-8"))["active"] is False


def test_sidecar_latest_wins_and_close_is_final():
    import threading

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        real = tags._write_sidecar
        entered = threading.Event()
        release = threading.Event()
        calls = []
        main_thread = threading.get_ident()

        def slow(path, payload):
            calls.append((threading.get_ident(), copy.deepcopy(dict(payload))))
            if len(calls) == 1:
                entered.set()
                release.wait(5.0)
            return real(path, payload)

        o = None
        with mock.patch.object(tags, "_write_sidecar", side_effect=slow):
            try:
                o = tags.SupervisorRLTags(p)
                assert entered.wait(5.0)
                # Initial write is also off the calling thread.
                assert calls[0][0] != main_thread
                for i in range(20):
                    o.display.update(tags.RLTagEvent(f"e{i}", "clean_lane_keep", "good", float(i)))
                    o._pending = True
                    o._publish()
                assert len(calls) == 1
                release.set()
                _settle(o)
                ids = [None if c[1].get("tag") is None else c[1]["tag"]["event_id"] for c in calls]
                assert ids == [None, "e19"], ids
                assert json.loads(p.read_text(encoding="utf-8"))["tag"]["event_id"] == "e19"

                entered.clear()
                release.clear()
                calls.clear()
                o.display.update(tags.RLTagEvent("last", "clean_lane_keep", "good", 30.0))
                o._pending = True
                o._publish()
                assert entered.wait(5.0)
                releaser = threading.Timer(0.05, release.set)
                releaser.start()
                try:
                    o.close()
                finally:
                    releaser.join()
                assert _wait_until(lambda: len(calls) >= 2)
                assert calls[-1][1]["active"] is False, calls
                assert json.loads(p.read_text(encoding="utf-8"))["active"] is False
                assert all(c[0] != main_thread for c in calls)
            finally:
                release.set()
                if o is not None:
                    o.close()


def _publish_test_tag(o, event_id, label="clean_lane_keep"):
    o.display.update(tags.RLTagEvent(event_id, label, "good", 3.0))
    o._pending = True
    o._publish()


def test_sidecar_failed_write_is_retried_with_throttle():
    import time

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        real_replace = os.replace
        o = tags.SupervisorRLTags(p)
        try:
            _settle(o)
            attempts = []

            def fail_first(src, dst):
                attempts.append(time.monotonic())
                if len(attempts) <= 2:
                    raise PermissionError("transient sharing violation")
                return real_replace(src, dst)

            with mock.patch("os.replace", side_effect=fail_first):
                _publish_test_tag(o, "retry")
                for i in range(10):
                    o.tick_and_render(None, {"engaged": False}, now=1.0 + i)
                    time.sleep(0.005)
                assert _wait_until(lambda: len(attempts) >= 3, 3.0)
                _settle(o)
            assert json.loads(p.read_text(encoding="utf-8"))["tag"]["event_id"] == "retry"
            assert len(attempts) == 3, attempts
            assert attempts[1] - attempts[0] >= 0.45, attempts
            assert attempts[2] - attempts[1] >= 0.45, attempts
            assert o.errors == 0
        finally:
            o.close()


def test_sidecar_newer_tag_replaces_failed_retry():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        o = tags.SupervisorRLTags(p)
        try:
            _settle(o)
            with mock.patch.object(tags, "_write_sidecar", return_value=False) as w:
                _publish_test_tag(o, "old")
                assert _wait_until(lambda: w.call_count >= 1)
                assert o.flush(5.0)

            # The failed payload remains queued for retry; a new event replaces it immediately.
            real = tags._write_sidecar
            calls = []

            def record(path, payload):
                calls.append(copy.deepcopy(dict(payload)))
                return real(path, payload)

            with mock.patch.object(tags, "_write_sidecar", side_effect=record):
                _publish_test_tag(o, "new")
                assert o.flush(5.0)
                assert [c["tag"]["event_id"] for c in calls] == ["new"], calls
            assert tags.TagFileReader(p).read()["event_id"] == "new"
        finally:
            o.close()


def test_sidecar_background_error_is_contained_and_close_is_bounded():
    import threading
    import time

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / tags.SIDECAR_NAME
        o = tags.SupervisorRLTags(p)
        release = threading.Event()
        entered = threading.Event()
        try:
            _settle(o)
            with mock.patch.object(tags, "_write_sidecar", side_effect=ValueError("bad payload")) as w:
                _publish_test_tag(o, "bad")
                assert _wait_until(lambda: w.call_count >= 1)
                assert o.flush(5.0)
                assert o._writer.errors == 1

            real = tags._write_sidecar

            def stuck(path, payload):
                entered.set()
                release.wait(5.0)
                return real(path, payload)

            with mock.patch.object(tags, "_write_sidecar", side_effect=stuck):
                _publish_test_tag(o, "stuck")
                assert entered.wait(5.0)
                start = time.perf_counter()
                o.close()
                elapsed = time.perf_counter() - start
                assert elapsed < 2.5, elapsed
                assert o._writer._thread.daemon
                release.set()
                o.close()
            assert json.loads(p.read_text(encoding="utf-8"))["active"] is False
            assert not o._writer._thread.is_alive()
        finally:
            release.set()
            o.close()


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK {len(tests)}/{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
