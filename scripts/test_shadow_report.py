#!/usr/bin/env python3
"""``shadow_report.py`` (B4): grade one shadow drive log against painted GT.

Input is the ``--drive-log PATH --drive-log-gt`` file of a ``--no-engage``
run: one header row, then one row per tick with ``model_lane_x`` (scene net)
and ``gt_lane_x`` (painted center at 8 m, the training-label path).

* score: ``score_centers`` over unmasked ticks with both values; no pass bar,
  ``UNPROVEN (report-only)``, exit 0.
* masks, by reason: the row's own ``mask``, ``scene_state`` (stop/hold/refused),
  and, derived offline from pose and speed with the existing constants,
  ``respawn`` (``RespawnWatch``), ``settle`` (``SETTLE_FLAG_S`` after it) and
  ``impact`` (``ImpactWatch``). Junction / near-black are listed as not masked.
* refusals (exit 2, no score): no header; map not west_coast_usa; model not
  main-camera or ``gvd_ctl_cond``; no / unknown / mixed ``gvd_gt_origin``; a GT
  row in another frame; any row engaged or with ``engaged`` missing; a nonzero
  command; ``GVD_LIVE_TONE`` set; a commit that is not a descendant of the A2
  merge, or ancestry that cannot be checked.
* the drive log writes the header and the new per-row fields; empty obs stays null.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ORIGIN = "body_centreline"
N = 40
GOOD_SHA = "a" * 40


def _header(**over):
    h = {
        "header": True,
        "kind": "gvd_shadow_drive_log",
        "map": "west_coast_usa",
        "model_path": "m.onnx",
        "model_sha256": "f" * 64,
        "model_cams": ["main"],
        "onnx_meta": {"gvd_gt_origin": ORIGIN, "gvd_gt_labeler": "v103", "gvd_cams": "main"},
        "commit": GOOD_SHA,
        "gvd_live_tone": None,
        "no_engage": True,
        "declared_driver": "beamng_ai",
    }
    h.update(over)
    return h


def _rows():
    rows = []
    x = 0.0
    for i in range(N):
        t = 100.0 + 0.1 * i
        x += 1.5  # 15 m/s along x
        pos = [x, 0.0, 0.0]
        speed = 15.0
        if i == 20:
            x += 500.0  # teleport: respawn, then 3 s settle (ticks 20..49 -> 20..39)
            pos = [x, 0.0, 0.0]
        rows.append({
            "wall": t, "frame_id": i, "pos": pos, "speed_mps": speed,
            "model_lane_x": 0.1 * (i % 5), "gt_lane_x": 0.2, "gt_origin": ORIGIN,
            "engaged": False, "steer_cmd": 0.0, "throttle": 0.0, "brake": 0.0,
            "cmd_reason": "not_engaged", "cmd_applied": False, "model_conf": 0.9, "scene_state": None,
        })
    rows[3]["scene_state"] = "stop"
    rows[3]["cmd_reason"] = "scene_lane_low"  # a guard stop while disengaged is a release, allowed
    rows[4]["gt_lane_x"] = None  # no paint: invalid, not a centered lane
    rows[5]["model_lane_x"] = None
    rows[6]["mask"] = "junction"
    # impact: 15 -> 13 m/s in 0.1 s is 20 m/s^2 > 15 (dv 2 m/s stays under RespawnWatch's reset rule),
    # with damage rising on that tick (a speed drop alone is a bump, not an impact)
    rows[9]["damage"] = 0.0
    rows[10]["speed_mps"] = 13.0
    rows[10]["damage"] = 30.0
    return rows


def _write(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _grade(rows):
    from python.debug.shadow_summary import grade

    return grade(rows, is_descendant=lambda sha: True if sha == GOOD_SHA else None)


def check_score() -> None:
    from python.debug.lane_targets import score_centers

    rows = [_header()] + _rows()
    rep = _grade(rows)
    assert rep["refused"] == [], rep["refused"]
    m = rep["masked"]
    assert m.get("scene_stop") == 1, m
    assert m.get("junction") == 1, m
    assert m.get("respawn") == 1, m
    assert m.get("settle", 0) >= 19, m  # 2.0 s of the 3 s window is inside the log
    assert m.get("impact") == 1, m
    assert rep["unscored"].get("no_gt") == 1 and rep["unscored"].get("no_pred") == 1, rep["unscored"]
    masked_i = {3, 6, 10} | set(range(20, N))
    keep = [r for i, r in enumerate(rows[1:]) if i not in masked_i and i not in (4, 5)]
    want = score_centers([r["model_lane_x"] for r in keep], [r["gt_lane_x"] for r in keep])
    got = rep["score"]
    assert got["n"] == want["n"] == len(keep), (got, want)
    assert math.isclose(got["rms"], want["rms"]) and math.isclose(got["bias"], want["bias"]), (got, want)
    assert rep["scored"] == len(keep) and rep["ticks"] == N
    assert "junction" in rep["not_masked"] and "near_black" in rep["not_masked"], rep["not_masked"]
    print("score: score_centers over unmasked ticks; masks counted by reason")


def check_refusals() -> None:
    cases = {
        "no header": _rows(),
        "map": [_header(map="italy")] + _rows(),
        "cams": [_header(model_cams=["main", "wide"])] + _rows(),
        "ctl": [_header(onnx_meta={"gvd_gt_origin": ORIGIN, "gvd_ctl_cond": "1"})] + _rows(),
        "origin missing": [_header(onnx_meta={"gvd_gt_labeler": "v103"})] + _rows(),
        "origin unknown": [_header(onnx_meta={"gvd_gt_origin": "unknown"})] + _rows(),
        "origin mixed": [_header(onnx_meta={"gvd_gt_origin": "body_centreline,ref_node"})] + _rows(),
        "tone": [_header(gvd_live_tone="1")] + _rows(),
        "commit unknown": [_header(commit="b" * 40)] + _rows(),
        "commit none": [_header(commit=None)] + _rows(),
    }
    r = _rows(); r[7]["engaged"] = True
    cases["engaged"] = [_header()] + r
    r = _rows(); del r[8]["engaged"]
    cases["engaged missing"] = [_header()] + r
    r = _rows(); r[9]["gt_origin"] = "ref_node"
    cases["frame mismatch"] = [_header()] + r
    r = _rows(); r[11]["gt_origin"] = "body_centreline_unavailable"; r[11]["gt_lane_x"] = None
    cases["frame unavailable"] = [_header()] + r
    r = _rows(); r[12]["throttle"] = 0.3
    cases["nonzero cmd"] = [_header()] + r
    r = _rows()
    for row in r:
        row["gt_lane_x"] = None
    cases["no scored ticks"] = [_header()] + r
    cases["no_engage false"] = [_header(no_engage=False)] + _rows()
    h = _header(); del h["no_engage"]
    cases["no_engage missing"] = [h] + _rows()
    r = _rows(); del r[13]["gt_origin"]
    cases["gt no frame"] = [_header()] + r
    r = _rows(); r[14]["gt_origin"] = None
    cases["gt null frame"] = [_header()] + r
    r = _rows(); r[15]["cmd_applied"] = True
    cases["applied"] = [_header()] + r
    r = _rows(); del r[16]["cmd_applied"]
    cases["applied missing"] = [_header()] + r
    r = _rows(); r[17]["cmd_reason"] = "ok"
    cases["reason ok"] = [_header()] + r
    r = _rows(); r[18]["cmd_reason"] = "aeb_brake"
    cases["reason aeb"] = [_header()] + r
    r = _rows(); r[19]["cmd_reason"] = None
    cases["reason missing"] = [_header()] + r
    want = {
        "no header": "no header", "map": "map", "cams": "main-camera", "ctl": "gvd_ctl_cond",
        "origin missing": "gvd_gt_origin", "origin unknown": "gvd_gt_origin", "origin mixed": "gvd_gt_origin",
        "tone": "GVD_LIVE_TONE", "commit unknown": "cannot be checked", "commit none": "cannot be checked",
        "engaged": "engaged", "engaged missing": "no engaged field", "frame mismatch": "GT frame",
        "frame unavailable": "GT frame", "nonzero cmd": "nonzero",
        "no scored ticks": "no scored ticks", "no_engage false": "--no-engage", "no_engage missing": "--no-engage",
        "gt no frame": "no gt_origin", "gt null frame": "no gt_origin", "applied": "applied",
        "applied missing": "applied", "reason ok": "cmd_reason", "reason aeb": "cmd_reason",
        "reason missing": "cmd_reason",
    }
    assert set(want) == set(cases)
    for name, rows in cases.items():
        rep = _grade(rows)
        assert rep["refused"], name
        assert any(want[name] in why for why in rep["refused"]), (name, rep["refused"])
        assert rep["score"] is None, name
    print(f"refusals: {len(cases)} cases refuse with no score")


def check_cli(tmp: Path) -> None:
    import shadow_report

    good = _write(tmp / "drive.jsonl", [_header(commit=None)] + _rows())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = shadow_report.main([str(good), "--json", str(tmp / "rep.json")])
    text = out.getvalue()
    assert rc == 2 and "REFUSED" in text and "UNPROVEN" not in text, (rc, text)
    from python.debug import shadow_summary

    real = shadow_summary.git_is_descendant
    try:
        shadow_summary.git_is_descendant = lambda sha: True
        _write(good, [_header()] + _rows())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = shadow_report.main([str(good), "--json", str(tmp / "rep.json")])
    finally:
        shadow_summary.git_is_descendant = real
    text = out.getvalue()
    assert rc == 0 and "UNPROVEN (report-only)" in text, (rc, text)
    assert "PASS" not in text and "FAIL" not in text, text
    rep = json.loads((tmp / "rep.json").read_text(encoding="utf-8"))
    assert rep["score"]["n"] > 0 and rep["refused"] == []
    from python.debug.drive_log_report import main as report_main

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert report_main([str(good)]) == 0
    assert out.getvalue().startswith(f"ticks {N}\n"), out.getvalue()[:80]
    print("cli: refused exits 2 without UNPROVEN; scored exits 0, report-only, json written")


def check_bad_lines(tmp: Path) -> None:
    """A torn or non-object line mid-file refuses (it could be an engaged tick); a torn last line
    (crash tail) is reported and does not."""
    import shadow_report

    rows = [_header()] + _rows()
    lines = [json.dumps(r) for r in rows]
    cases = {
        "torn mid": lines[:10] + ['{"wall": 1.0, "engaged": tr'] + lines[10:],
        "non-object mid": lines[:10] + ["[1, 2]"] + lines[10:],
    }
    from python.debug import shadow_summary

    real = shadow_summary.git_is_descendant
    shadow_summary.git_is_descendant = lambda sha: True
    try:
        for name, body in cases.items():
            path = tmp / f"bad_{name.replace(' ', '_')}.jsonl"
            path.write_text("\n".join(body) + "\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = shadow_report.main([str(path)])
            assert rc == 2 and "REFUSED" in out.getvalue() and "unreadable" in out.getvalue(), (name, rc, out.getvalue())
        tail = tmp / "bad_tail.jsonl"
        tail.write_text("\n".join(lines + ['{"wall": 9.9, "frame_'] ) + "\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = shadow_report.main([str(tail), "--json", str(tmp / "tail.json")])
        text = out.getvalue()
        assert rc == 0 and "UNPROVEN (report-only)" in text and "torn last line" in text, (rc, text)
        assert json.loads((tmp / "tail.json").read_text(encoding="utf-8"))["bad_lines"] == [len(lines) + 1]
    finally:
        shadow_summary.git_is_descendant = real
    print("bad lines: torn / non-object mid-file refuses; a torn last line is reported, not refused")


def check_caveats() -> None:
    from python.debug.shadow_summary import render

    rows = [_header()] + _rows()
    for i, r in enumerate(rows[1:]):
        r["frame_age_s"] = 0.01 * (i % 10)  # 0.00 .. 0.09 s
    rep = _grade(rows)
    text = render(rep)
    first = text.splitlines()[0]
    assert "first look (live GT), not spec baseline" in first, first
    assert rep["label"] == "first look (live GT), not spec baseline"
    assert any("tick pose" in c and "frame_t" in c for c in rep["caveats"]), rep["caveats"]
    assert any("hop mask" in c for c in rep["caveats"]), rep["caveats"]
    fa = rep["frame_age_s"]
    ages = sorted(0.01 * (i % 10) for i, _r in enumerate(rows[1:]) if i not in {3, 6, 10} | set(range(20, N)) and i not in (4, 5))
    assert fa["n"] == len(ages) and math.isclose(fa["median"], ages[len(ages) // 2] if len(ages) % 2 else (ages[len(ages) // 2 - 1] + ages[len(ages) // 2]) / 2), (fa, ages)
    assert fa["p90"] is not None and fa["max"] == max(ages), fa
    assert "frame_age_s" in text and "tick pose" in text, text
    print("caveats: first-look label, tick-pose and hop-mask caveats, frame_age_s over scored ticks")


def check_git_ancestry() -> None:
    from gvd_test_env import skip_check
    from python.debug.shadow_summary import A2_MERGE, git_is_descendant

    assert git_is_descendant("0" * 40) is None or git_is_descendant("0" * 40) is False
    if git_is_descendant(A2_MERGE) is None:
        skip_check("shadow_report git ancestry", "A2 merge not in this checkout (shallow clone)")
        return
    assert git_is_descendant(A2_MERGE) is True
    print("git: A2 merge is its own descendant; an unknown sha is not")


def check_drive_log_fields(tmp: Path) -> None:
    from python.control.actuate import DriveCommand
    from python.debug.drive_log import DriveLog, record_drive_tick, shadow_header

    log = DriveLog(tmp / "d2.jsonl")
    row = record_drive_tick(log, DriveCommand(steer=0.0, throttle=0.0, brake=0.0, seq=1, reason="not_engaged"), {})
    for key in ("engaged", "model_conf", "cmd_reason", "cmd_applied", "scene_state"):
        assert key in row and row[key] is None, (key, row)
    row = record_drive_tick(
        log, DriveCommand(steer=0.0, throttle=0.0, brake=0.0, seq=2, reason="not_engaged"),
        {"engaged": False, "model_conf": 0.7, "cmd_reason": "not_engaged", "scene_state": "hold"},
    )
    assert row["engaged"] is False and row["model_conf"] == 0.7 and row["cmd_reason"] == "not_engaged"
    assert row["scene_state"] == "hold"
    log.close()
    onnx = tmp / "m.onnx"
    onnx.write_bytes(b"abc")
    h = shadow_header(
        level="west_coast_usa", model_path=onnx, onnx_meta={"gvd_gt_origin": ORIGIN, "gvd_cams": "main"},
        model_cams=("main",), no_engage=True, declared_driver="beamng_ai", gt_origin=ORIGIN, commit=GOOD_SHA,
        env={"GVD_LIVE_TONE": ""},
    )
    assert h["header"] is True and h["map"] == "west_coast_usa" and h["model_cams"] == ["main"]
    assert h["model_sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", h
    assert h["gvd_live_tone"] is None and h["no_engage"] is True and h["commit"] == GOOD_SHA
    assert h["declared_driver"] == "beamng_ai" and h["gt_origin"] == ORIGIN
    json.dumps(h, allow_nan=False)
    src = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8")
    assert "shadow_header(" in src and "--declared-driver" in src, "run_vision does not write the header"
    print("drive log: header and engaged/model_conf/cmd_reason/scene_state fields")


def check_live_scene_header(tmp: Path) -> None:
    """Stub supervisor with a main-camera --scene-onnx stamped body_centreline: the header
    records the model and the drive-log GT takes the model's frame, not the ref node.

    The stub has no vehicle jbeam, so the centreline frame resolves to
    ``body_centreline_unavailable`` (GT null), which the grader refuses as a frame mismatch.
    """
    import hashlib

    from gvd_test_env import skip_check

    try:
        import torch  # noqa: F401
    except ImportError:
        skip_check("shadow_report live scene header", "torch not installed")
        return
    from test_live_default_path import run_supervisor

    from python.train.scene_net import SceneNet, export_scene_onnx

    model = tmp / "scene_main.onnx"
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        export_scene_onnx(model, SceneNet(cams=("main",)), cams=("main",), heads=("lane_gt",),
                          gt_frame={"gvd_gt_origin": ORIGIN, "gvd_gt_labeler": "v103"})
    log = tmp / "shadow.jsonl"
    text, _states = run_supervisor(
        ["--lane-source", "scene", "--scene-onnx", str(model), "--no-engage", "--drive-log", str(log),
         "--drive-log-gt", "--declared-driver", "beamng_ai"],
        seconds=2.0,
    )
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    head = rows[0]
    assert head.get("header") is True, (head, text[-1500:])
    assert head["model_cams"] == ["main"] and head["onnx_meta"].get("gvd_gt_origin") == ORIGIN, head
    assert head["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest(), head
    assert head["no_engage"] is True and head["declared_driver"] == "beamng_ai", head
    assert head["gt_origin"] == "body_centreline_unavailable", head
    ticks = rows[1:]
    assert ticks and all(r["engaged"] is False for r in ticks), ticks[:2]
    # The stub's NullActuator.stop is a brake-1 stop_command; Tech's BeamNGPyActuator.stop
    # returns the brake-0 release. Only the reason is common to both.
    assert all(r["cmd_reason"] == "not_engaged" and r["cmd_applied"] is False for r in ticks), ticks[:2]
    assert all(r["gt_origin"] == "body_centreline_unavailable" and r["gt_lane_x"] is None for r in ticks)
    rep = _grade(rows)
    assert any("GT frame" in why for why in rep["refused"]), rep["refused"]
    print(f"live: {len(ticks)} stub ticks; header records the main-cam model; GT takes the model's frame")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        check_score()
        check_refusals()
        check_cli(t)
        check_bad_lines(t)
        check_caveats()
        check_git_ancestry()
        check_drive_log_fields(t)
        check_live_scene_header(t)
    print("shadow report OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
