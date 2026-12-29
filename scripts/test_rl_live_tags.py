#!/usr/bin/env python3
"""Live RL good/bad tag overlay: sticky events, colors, integration, safety isolation."""
from __future__ import annotations

import ast
import copy
import json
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
        frame = np.zeros((800, 1280, 3), np.uint8)
        writes = 0
        reader = tags.TagFileReader(p)
        for i in range(12):
            st = live_state(-0.8)
            before = copy.deepcopy(st)
            out = o.tick_and_render(frame, st, steer=0.0, now=100.0 + i * 0.25)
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


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK {len(tests)}/{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
