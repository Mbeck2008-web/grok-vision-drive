#!/usr/bin/env python3
"""Recorder-bench summary.json gate: collect_scene_lanes.py --bench-summary (scripts/bench_summary.py).

The entry-point tests run the real ``collect_scene_lanes.main()`` against the
test_liveness fake BeamNG session. A run that asked for a bench summary must
write a valid summary.json and exit 0, or exit 2 with one ``bench FAIL`` line
when it is missing, unparseable, or incomplete; a collect that already failed
keeps its own code. Without the flag nothing changes.
"""
from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_summary as B  # noqa: E402
from gvd_test_env import skip_check  # noqa: E402


def valid_summary(**over: object) -> dict:
    body: dict = {
        "state_span_s": 10.0,
        "active_s": 9.5,
        "cams": {"main": {"saved": 95, "unique_consec": 90, "unique_hz": 9.47, "unique_hz_span": 9.0}},
    }
    body.update(over)
    return body


def write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def gate(run_dir: Path) -> tuple[int, str]:
    """finalize_bench without the writer: the gate on whatever summary.json is there."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = B.finalize_bench(run_dir, write=False)
    return rc, buf.getvalue().strip()


def test_gate_reasons() -> None:
    torn = json.dumps(valid_summary())[:-4]
    cases = [
        (None, "bench FAIL: summary.json missing"),
        ("", "bench FAIL: summary.json unparseable"),
        (torn, "bench FAIL: summary.json unparseable"),
        *[(j, "bench FAIL: summary.json unparseable") for j in ("[", "null", "[]", '"x"', "not json", "{'cams': {}}")],
        (json.dumps({"cams": {"main": {"saved": 1, "unique_hz": 1.0}}}), "bench FAIL: summary.json missing keys=state_span_s,active_s"),
        (json.dumps({"state_span_s": 1.0, "active_s": 1.0, "cams": {}}), "bench FAIL: summary.json missing keys=cams"),
        (json.dumps({"state_span_s": 1.0, "active_s": 1.0, "cams": {"main": {"saved": 1}}}), "bench FAIL: summary.json missing keys=cams.main.unique_hz"),
        (json.dumps({"state_span_s": 1.0, "active_s": 1.0, "cams": {"main": {"unique_hz": 1}}}), "bench FAIL: summary.json missing keys=cams.main.saved"),
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for content, want in cases:
            (root / "summary.json").unlink(missing_ok=True)
            if content is not None:
                write_text(root / "summary.json", content)
            rc, out = gate(root)
            assert rc == B.EXIT_BAD_SUMMARY == 2 and out == want, (content, rc, out)
    buf = io.StringIO()
    with redirect_stdout(buf):  # a run that never attached an out dir
        assert B.finalize_bench(None) == B.EXIT_BAD_SUMMARY
    assert buf.getvalue().strip() == "bench FAIL: summary.json missing"


def test_valid_and_extra_keys_exit_zero() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_json(root / "summary.json", valid_summary())
        assert gate(root) == (0, "")
        # span/active unique-hz names only (no unique_hz), plus unknown extra keys
        body = valid_summary(extra={"resource_n": 12}, unique_hz_span_min=9.0)
        del body["cams"]["main"]["unique_hz"]
        write_json(root / "summary.json", body)
        assert gate(root) == (0, "")


def test_write_from_collect_dir_then_ok() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "run"
        (root / "raw" / "main").mkdir(parents=True)
        for i, blob in enumerate((b"PNG-fake-0", b"PNG-fake-0", b"PNG-fake-1")):
            (root / "raw" / "main" / f"{i}.png").write_bytes(blob)
        rows = [{"t": t, "cams": {"main": {}}} for t in (1.0, 2.0, 3.0)]
        (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (root / "ticks.jsonl").write_text(json.dumps({"dt": 0.1, "poll_s": 0.02}) + "\n", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = B.finalize_bench(root)
        assert rc == 0, (rc, buf.getvalue())
        data = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        cam = data["cams"]["main"]
        assert (cam["saved"], cam["unique_consec"], cam["dup_consec"]) == (3, 2, 1), cam
        assert data["state_span_s"] == 2.0 and data["active_s"] == 2.0
        assert abs(cam["unique_hz"] - 1.0) < 1e-9, cam
        assert data["loop"]["n"] == 1 and "poll_s" in data["tick_parts"]
        assert set(data["cams"]) == set(B.CAMS) and data["cams"]["rear"]["saved"] == 0


# --- the real entry point: scripts/collect_scene_lanes.py main(), stub BeamNG (test_liveness rig) ---

def run_collect(
    extra: list[str],
    state: dict,
    *,
    stop_on: int = 0,
    before=None,
    collect: object | None = None,
) -> tuple[int, str, dict[str, str]]:
    """collect.main() against the test_liveness fake session; returns (code, stdout, {file: text} of the out dir).

    ``collect`` defaults to the HEAD ``scripts.collect_scene_lanes`` module.
    Pass main's module (see ``load_main_collect``) to pin the no-flag path.
    """
    import test_liveness as L
    import python.debug.gt_logger as gt_logger
    import python.sensors.tech as tech
    from python.collect.auto_mode import stop_file
    from python.debug.gt_geom import RoadPoly
    from gvd_test_env import collect_root

    if collect is None:
        import scripts.collect_scene_lanes as collect  # type: ignore[no-redef]

    with collect_root() as root:
        out = root / "scene"
        vehicle = L._Vehicle(state, stop_file(out) if stop_on else None, stop_on=stop_on)
        bng = L._Bng(vehicle)
        cams = {"main": L._Cam(1), "wide": L._Cam(2)}
        previous = (
            tech.open_tech_beamngpy,
            tech.widen_socket_timeout,
            tech.release_tech_beamngpy,
            gt_logger.load_road_polys,
            collect._attach_cameras,
            collect.time.sleep,
            collect.time.monotonic,
            collect.tick_sleep_s,
        )

        def _open(*args: object, **kwargs: object):
            del args, kwargs
            return bng

        def _roads(session: object):
            del session
            return [RoadPoly("r", [(0.0, 0.0), (0.0, 80.0)], 7.0)], ""

        def _cams(session: object, veh: object, cfg: object):
            del session, veh, cfg
            return cams

        tech.open_tech_beamngpy = _open  # type: ignore[assignment]
        tech.widen_socket_timeout = lambda *a, **k: None  # type: ignore[assignment]
        tech.release_tech_beamngpy = lambda *a, **k: None  # type: ignore[assignment]
        gt_logger.load_road_polys = _roads  # type: ignore[assignment]
        collect._attach_cameras = _cams  # type: ignore[method-assign]
        collect.time.sleep = lambda _s: None  # type: ignore[method-assign]
        if before:
            before(out)
        argv = ["--minutes", "1", "--smoke-s", "0", "--data-dir", str(root), "--out", str(out),
                "--host", "127.0.0.1", "--port", "1", *extra]
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            code = collect.main(argv)
        finally:
            sys.stdout = old
            (
                tech.open_tech_beamngpy,
                tech.widen_socket_timeout,
                tech.release_tech_beamngpy,
                gt_logger.load_road_polys,
                collect._attach_cameras,
                collect.time.sleep,
                collect.time.monotonic,
                collect.tick_sleep_s,
            ) = previous
        files = {p.name: p.read_text(encoding="utf-8") for p in out.glob("*") if p.is_file()}
        return code, buf.getvalue(), files


MAIN_SHA = "6bbddf0"
_MAIN_COLLECT = None
TAIL_N = 12
_SCRATCH = Path("/workspace/swarm/swarm-4/scratch")


def load_main_collect():
    """Main's collect_scene_lanes.py (git show 6bbddf0) as a temp module. ROOT stays this checkout."""
    global _MAIN_COLLECT
    if _MAIN_COLLECT is not None:
        return _MAIN_COLLECT
    src = subprocess.check_output(
        ["git", "show", f"{MAIN_SHA}:scripts/collect_scene_lanes.py"],
        cwd=ROOT,
        text=True,
    )
    needle = "ROOT = Path(__file__).resolve().parents[1]"
    if src.count(needle) != 1:
        raise AssertionError(f"baseline {MAIN_SHA} ROOT assignment not unique")
    src = src.replace(needle, f"ROOT = Path({str(ROOT)!r})", 1)
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    path = _SCRATCH / "collect_scene_lanes_6bbddf0.py"
    path.write_text(src, encoding="utf-8")
    name = "collect_scene_lanes_6bbddf0"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _MAIN_COLLECT = mod
    return mod


def _norm_line(line: str) -> str:
    """Drop run-to-run noise: temp paths, SHAs, PIDs, timestamps, settle hz/polls.

    collect_root names a fresh gvd-collect-<id> under the suite test-data root when that
    is set (the Windows IQU45 lane: E:\\...\\gvd-collect-<id>\\...), else
    under tempfile.gettempdir() (/tmp/gvd-collect-<id> on this box). Only the
    directory id is run-to-run noise; match it in any path shape.
    """
    line = re.sub(r"gvd-collect-[A-Za-z0-9_]+", "gvd-collect-<id>", line)
    line = re.sub(r"\bpid=\d+", "pid=<pid>", line)
    line = re.sub(r"\b[0-9a-f]{40}\b", "<sha>", line)
    line = re.sub(r"\bhz=\d+(?:\.\d+)?", "hz=<hz>", line)
    line = re.sub(r"\bpolls=\d+", "polls=<n>", line)
    line = re.sub(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?",
        "<ts>",
        line,
    )
    return line


def stdout_tail(text: str, n: int = TAIL_N) -> str:
    return "\n".join(_norm_line(line) for line in text.splitlines()[-n:])


def test_norm_line_collect_paths() -> None:
    """collect dir ids must collapse on Unix temp paths and Windows test-data-root paths.

    IQU45 brk-benchsum-suite-70c968c failed test_entry_without_flag_is_unchanged
    on the moving case because _norm_line only rewrote /tmp/gvd-collect-*.
    These tails are the exact head vs main 6bbddf0 stdout from that job log.
    """
    unix_a = "collect status=/tmp/gvd-collect-abc123/status/collect.json"
    unix_b = "collect status=/tmp/gvd-collect-xyz789/status/collect.json"
    assert _norm_line(unix_a) == _norm_line(unix_b) == "collect status=/tmp/gvd-collect-<id>/status/collect.json"
    win_a = (
        r"collect status=E:\GVD_data\testlane\data\brk-benchsum-suite-70c968c"
        r"\gvd-suite-b2j8gcfh\gvd-collect-8v591cb1\status\collect.json"
    )
    win_b = (
        r"collect status=E:\GVD_data\testlane\data\brk-benchsum-suite-70c968c"
        r"\gvd-suite-b2j8gcfh\gvd-collect-9ictc8ue\status\collect.json"
    )
    assert _norm_line(win_a) == _norm_line(win_b)
    assert "gvd-collect-<id>" in _norm_line(win_a) and "gvd-collect-8v591cb1" not in _norm_line(win_a)
    # Mixed separators also appear if a Path is printed with as_posix().
    mixed = "collect status=E:/GVD_data/tmp/gvd-collect-aaaa/status/collect.json"
    assert _norm_line(mixed) == "collect status=E:/GVD_data/tmp/gvd-collect-<id>/status/collect.json"

    head = (
        r"collect status=E:\GVD_data\testlane\data\brk-benchsum-suite-70c968c\gvd-suite-b2j8gcfh\gvd-collect-8v591cb1\status\collect.json"
        "\ncollect ctl pipeline off: beamngpy __version__=None is not 1.36.x; probe and traffic reads use separate round-trips"
        "\ncollect speed_range seg=current#0 kind=level range=8-17 src=default"
        "\ncollect vehicle width current#0 source=etk800 width=1.80m half=0.90m (no get_bbox)"
        "\ncollect cam drop wide=poll unrendered (all zeros)"
        "\ncollect cameras live ['main', 'wide']"
        "\ncollect first tick cams=['main', 'wide'] bytes=384"
        "\ncollect driving current#0"
        "\ncollect ai speed=8 m/s route=span excursion=cruise"
        "\ncollect stop requested"
        "\ncollect ctl_reads pipelined=false probes=2 probe_null=2 traffic_reads=1 traffic_null=1"
        "\ncollect stop reason=requested code=0 done_s=0.0 target_s=60.0 stop file "
        r"E:\GVD_data\testlane\data\brk-benchsum-suite-70c968c\gvd-suite-b2j8gcfh\gvd-collect-8v591cb1\scene\STOP"
    )
    main = head.replace("gvd-collect-8v591cb1", "gvd-collect-9ictc8ue")
    assert stdout_tail(head) == stdout_tail(main)
    assert "gvd-collect-8v591cb1" not in stdout_tail(head)

    # Negative: only the id inside the gvd-collect-<id> segment collapses. Tails that
    # differ anywhere else (parent dir, file name, subdir, extension) must stay different.
    for other in (
        head.replace("\\gvd-suite-b2j8gcfh\\", "\\gvd-suite-OTHERDIR\\"),
        head.replace("\\status\\collect.json", "\\status\\collect2.json"),
        head.replace("\\status\\collect.json", "\\stat\\collect.json"),
        head.replace("\\scene\\STOP", "\\scene\\STOP.txt"),
        head.replace("brk-benchsum-suite-70c968c", "brk-benchsum-suite-WRONG"),
    ):
        assert other != head, "negative case must actually change the tail"
        assert stdout_tail(other) != stdout_tail(main), other
    assert _norm_line("a/gvd-collect-x1/b.json") != _norm_line("a/gvd-collect-x1/c.json")
    assert _norm_line("p/gvd-collect-x1/f") != _norm_line("q/gvd-collect-x2/f")


MOVING = {
    "pos": [0.4, 12.0, 0.5],
    "dir": [0.0, 1.0, 0.0],
    "electrics": {"wheelspeed": 8.0, "steering_input": 0.1, "throttle_input": 0.2, "brake_input": 0.0},
}
TIPPED = {"pos": [0.4, 12.0, 0.5], "dir": [0.0, 0.1, 0.97], "electrics": {"wheelspeed": 0.1}}


def test_entry_writes_valid_summary() -> None:
    code, text, files = run_collect(["--bench-summary"], MOVING, stop_on=2)
    assert code == 0, (code, text)
    assert "state.jsonl" in files, "the stub run must record a row"
    assert "summary.json" in files, (sorted(files), text)
    data = json.loads(files["summary.json"])
    assert (data["state_rows"], data["tick_rows"]) == (1, 2), data
    assert data["cams"]["main"]["saved"] == 1 and data["cams"]["wide"]["saved"] == 1, data["cams"]
    assert not B.missing_keys(data), B.missing_keys(data)


def test_entry_without_flag_is_unchanged() -> None:
    """No --bench-summary: same exit code and stdout tail as main 6bbddf0; no summary.json.

    Pins both a successful moving run and the tipped-car nonzero-rc path.
    """
    baseline = load_main_collect()
    cases = (("moving", MOVING, 2), ("tipped", TIPPED, 0))
    for name, state, stop_on in cases:
        code, text, files = run_collect([], state, stop_on=stop_on)
        want_code, want_text, _ = run_collect([], state, stop_on=stop_on, collect=baseline)
        assert "summary.json" not in files, (name, sorted(files))
        assert code == want_code, (name, code, want_code, text[-800:], want_text[-800:])
        got, want = stdout_tail(text), stdout_tail(want_text)
        assert got == want, (name, f"head rc={code}\n{got}", f"main rc={want_code}\n{want}")


def test_entry_fails_closed_when_summary_missing_or_bad() -> None:
    import scripts.bench_summary as BS

    real = BS.write_summary
    cases = {
        "missing": (lambda root, *a, **k: None, "bench FAIL: summary.json missing"),
        "unparseable": (lambda root, *a, **k: write_text(Path(root) / "summary.json", "{torn"), "bench FAIL: summary.json unparseable"),
        "keys": (lambda root, *a, **k: write_text(Path(root) / "summary.json", "{}"), "bench FAIL: summary.json missing keys="),
        "writer raises": (lambda root, *a, **k: 1 / 0, "bench FAIL: summary.json unparseable"),
    }
    try:
        for name, (fake, want) in cases.items():
            BS.write_summary = fake  # type: ignore[assignment]
            code, text, _files = run_collect(["--bench-summary"], MOVING, stop_on=2)
            assert code == 2, (name, code, text)
            assert want in text, (name, text)
    finally:
        BS.write_summary = real  # type: ignore[assignment]


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_entry_nonzero_collect_rc_is_kept() -> None:
    """A failed collect keeps its own rc; a leftover valid summary does not make it green."""
    code, text, _files = run_collect(
        ["--bench-summary"], TIPPED,
        before=lambda out: write_json(out / "summary.json", valid_summary()),
    )
    assert code == 2, (code, text)
    assert "collect stop reason=segment_fail code=2" in text, text
    assert "bench FAIL" not in text


def _oracle(path: Path) -> int:
    """Independent validity: 0 iff the file exists, parses as an object, and has the required keys."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return B.EXIT_BAD_SUMMARY
    if not isinstance(data, dict) or any(k not in data for k in B.REQUIRED_TOP_KEYS):
        return B.EXIT_BAD_SUMMARY
    cams = data["cams"]
    if not isinstance(cams, dict) or not cams:
        return B.EXIT_BAD_SUMMARY
    for rec in cams.values():
        if not isinstance(rec, dict) or "saved" not in rec or not any(k in rec for k in B.UNIQUE_HZ_KEYS):
            return B.EXIT_BAD_SUMMARY
    return 0


def test_property_gate_matches_oracle() -> None:
    try:
        from hypothesis import given, settings
        from hypothesis import strategies as st
    except ImportError:
        skip_check("test_property_gate_matches_oracle", "hypothesis not installed (requirements-dev.txt)")
        return

    @settings(max_examples=80, deadline=None)
    @given(
        kind=st.sampled_from(["missing", "empty", "truncated", "junk", "drop", "valid", "valid_extra"]),
        cut=st.integers(min_value=0, max_value=400),
        extra=st.dictionaries(st.from_regex(r"[a-z]{1,8}", fullmatch=True), st.integers(-10, 10), max_size=4),
        drop=st.sampled_from(["state_span_s", "active_s", "cams", "cams-empty", "saved", "unique"]),
        junk=st.binary(min_size=1, max_size=40),
        unique_key=st.sampled_from(list(B.UNIQUE_HZ_KEYS)),
    )
    def prop(kind: str, cut: int, extra: dict, drop: str, junk: bytes, unique_key: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "summary.json"
            if kind == "empty":
                path.write_bytes(b"")
            elif kind == "truncated":
                raw = json.dumps(valid_summary(**extra))
                path.write_text(raw[: cut % (len(raw) + 1)], encoding="utf-8")
            elif kind == "junk":
                path.write_bytes(junk)
            elif kind == "drop":
                body = valid_summary()
                if drop in ("state_span_s", "active_s", "cams"):
                    body.pop(drop)
                elif drop == "cams-empty":
                    body["cams"] = {}
                elif drop == "saved":
                    body["cams"]["main"].pop("saved")
                else:
                    for k in B.UNIQUE_HZ_KEYS:
                        body["cams"]["main"].pop(k, None)
                write_json(path, body)
            elif kind == "valid":
                write_json(path, {"state_span_s": 1.0, "active_s": 1.0, "cams": {"main": {"saved": 3, unique_key: 8.5}}})
            elif kind == "valid_extra":
                write_json(path, valid_summary(**extra))
            rc, out = gate(path.parent)
            assert rc == _oracle(path), (kind, rc, out)
            assert (out == "") == (rc == 0) and (rc == 0 or out.startswith("bench FAIL: summary.json ")), out

    prop()


def main() -> int:
    names = sorted(n for n in globals() if n.startswith("test_"))
    for name in names:
        globals()[name]()
        print(f"ok {name}")
    print("test_bench_summary_exit: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
