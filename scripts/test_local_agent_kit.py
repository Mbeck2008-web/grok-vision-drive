#!/usr/bin/env python3
"""Offline checks for the local-agent kit.

Covers LOCAL_AGENT.md (every cited repo path exists, ASCII only, size),
python/common/run_handoff.py (atomic strict-JSON handoff files, byte cap,
corrupt / missing files, invalid input refusal, CLI --read) and
scripts/gvd_verify.py (routing, safety-pin trigger, JSON schema, bad args,
failing test -> non-zero exit).

Runs standalone (stdlib only, no pytest needed) and under pytest. Offline.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from python.common import run_handoff as rh  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


gv = _load("gvd_verify_under_test", ROOT / "scripts" / "gvd_verify.py")
DOC = ROOT / "LOCAL_AGENT.md"
ENV = dict(os.environ, PYTHONIOENCODING="cp1252")

TOP_LEVEL = {"python", "scripts", "tests", "docs", "config", "beamng_mod", "cpp", "models", "tools", ".github"}
ROOT_FILES = {"LOCAL_AGENT.md", "AGENTS.md", "README.md", "requirements.txt", "VERSION", "LICENSE",
              "DEBUGGING.md", "play_gvd.bat", "play_gvd_tech.bat", "install.bat", "uninstall.bat"}


def cited_paths(text: str) -> list[str]:
    """Repo paths named inside backticks in a markdown file."""
    out = []
    for span in re.findall(r"`([^`\n]+)`", text):
        for tok in span.split():
            tok = tok.strip("(),;:\"'")
            if not tok or "<" in tok or "*" in tok:
                continue
            head = tok.split("/", 1)[0]
            if ("/" in tok and head in TOP_LEVEL) or tok in ROOT_FILES:
                out.append(tok)
    return out


# ------------------------------------------------------------ LOCAL_AGENT.md

def test_doc_exists_ascii_and_compact():
    assert DOC.is_file(), "LOCAL_AGENT.md missing"
    raw = DOC.read_bytes()
    raw.decode("ascii")  # raises if any non-ASCII byte
    n = raw.count(b"\n")
    assert 120 <= n <= 260, n
    text = raw.decode("ascii")
    for host in ("Desktop-IQU45", "IQU45", "/workspace/", "/home/"):
        assert host not in text, "machine-specific path or host: " + host


def test_doc_cited_paths_exist():
    paths = cited_paths(DOC.read_text(encoding="ascii"))
    assert len(paths) >= 80, len(paths)
    missing = sorted({p for p in paths if not (ROOT / p).exists()})
    assert not missing, "LOCAL_AGENT.md cites missing paths: %r" % missing


def test_doc_routes_every_subsystem():
    text = DOC.read_text(encoding="ascii")
    for needle in (
        "python/run_vision.py", "python/control/actuate.py", "python/planning/path_predictor.py",
        "python/perception/lanes.py", "python/collect/recorder_v4.py", "python/train/train_scene.py",
        "python/train/model_size.py", "python/rl/mistake_flagger.py", "python/collect/route_hindsight.py",
        "python/viz/rl_view.py", "python/viz/rv_distance_density.py", "python/train/status_window.py",
        "python/common/run_handoff.py", "scripts/gvd_verify.py", "scripts/run_offline_suite.py",
        ".github/workflows/tests.yml", "config/hardware.yaml", "run_summary.json",
        "python python/common/run_handoff.py --read", "cp1252", "pytest",
    ):
        assert needle in text, "LOCAL_AGENT.md does not mention " + needle


def test_doc_path_extractor_catches_missing():
    got = cited_paths("see `python/nope/missing.py` and `scripts/gvd_verify.py --json` and `origin/main`")
    assert got == ["python/nope/missing.py", "scripts/gvd_verify.py"], got


def test_kit_sources_are_ascii():
    for rel in ("python/common/run_handoff.py", "python/common/__init__.py", "scripts/gvd_verify.py",
                "scripts/test_local_agent_kit.py"):
        (ROOT / rel).read_bytes().decode("ascii")


# ------------------------------------------------------------ run_handoff

def _strict(path: Path):
    def bad(c):
        raise AssertionError("non-strict JSON constant " + c)
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=bad)


def test_status_roundtrip_and_nan_to_null():
    with tempfile.TemporaryDirectory() as d:
        p = rh.write_status(d, run_id="r1", kind="train", state="running", step=5, total_steps=10,
                            elapsed_s=1.5, metrics={"loss": float("nan"), "a": float("inf"),
                                                    "b": float("-inf"), "ok": 0.25})
        obj = _strict(p)
        assert obj["metrics"] == {"loss": None, "a": None, "b": None, "ok": 0.25}, obj
        assert obj["step"] == 5 and obj["state"] == "running" and obj["kind"] == "train"
        got = rh.read_handoff(d)
        assert got["status"] == obj and got["summary"] is None
        assert any("not finished" in w for w in got["warnings"]), got


def test_atomic_write_leaves_no_temp_files():
    with tempfile.TemporaryDirectory() as d:
        for i in range(5):
            rh.write_status(d, run_id="r", kind="rl", state="running", step=i)
        rh.write_run_summary(d, run_id="r", kind="rl", state="done")
        names = sorted(os.listdir(d))
        assert names == ["run_summary.json", "status.json"], names


def test_atomic_write_failure_keeps_old_file():
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "x.json"
        rh.atomic_write_json(target, {"v": 1})
        # A non-empty directory at the target path makes os.replace fail.
        sub = Path(d) / "dir_target"
        sub.mkdir()
        (sub / "keep").write_text("k")
        try:
            rh.atomic_write_json(sub, {"v": 2})
        except OSError:
            pass
        else:
            raise AssertionError("replace onto a non-empty directory should fail")
        assert (sub / "keep").read_text() == "k"
        assert not [n for n in os.listdir(d) if n.endswith(".tmp")], os.listdir(d)
        assert _strict(target) == {"v": 1}


def test_sanitize_cycle_becomes_null():
    cyc: dict = {}
    cyc["self"] = cyc
    json.dumps(rh.sanitize(cyc), allow_nan=False)  # terminates, strict JSON
    lst: list = []
    lst.append(lst)
    json.dumps(rh.sanitize(lst), allow_nan=False)


def test_summary_under_2048_bytes_with_huge_inputs():
    with tempfile.TemporaryDirectory() as d:
        p = rh.write_run_summary(
            d, run_id="r" * 10000, kind="rl", state="done", duration_s=99.0,
            best_checkpoint="b" * 5000, latest_checkpoint="l" * 5000, config_path="c" * 5000,
            error="e" * 20000,
            metrics={"metric_%04d" % i: "v" * 500 for i in range(500)},
            top_mistakes=[{"label": "lane_drift_left", "count": i, "note": "n" * 400} for i in range(300)],
            clip_paths=["clip/" + "p" * 800 for _ in range(300)],
            next_hints=["h" * 800 for _ in range(100)],
        )
        size = p.stat().st_size
        assert size <= 2048, size
        obj = _strict(p)
        assert obj["truncated"] is True
        assert obj["kind"] == "rl" and obj["state"] == "done"


def test_summary_small_not_truncated_and_nan_metrics():
    with tempfile.TemporaryDirectory() as d:
        p = rh.write_run_summary(d, run_id="r", kind="eval", state="done",
                                 metrics={"score": float("nan")}, top_mistakes=["tailgating"],
                                 clip_paths=["clips/a"], next_hints=["retry"])
        obj = _strict(p)
        assert obj["truncated"] is False and obj["metrics"] == {"score": None}
        assert obj["top_mistakes"] == ["tailgating"]
        assert p.stat().st_size <= 2048


def test_summary_custom_cap_and_bad_cap():
    with tempfile.TemporaryDirectory() as d:
        p = rh.write_run_summary(d, run_id="x" * 300, kind="train", state="failed",
                                 metrics={"m%d" % i: i for i in range(100)}, max_bytes=256)
        assert p.stat().st_size <= 256
        for bad in (255, 0, -1, True, 300.0, "300"):
            try:
                rh.write_run_summary(d, run_id="x", kind="train", state="done", max_bytes=bad)
            except rh.HandoffError:
                continue
            raise AssertionError("max_bytes %r accepted" % (bad,))


def test_invalid_enum_and_types_refused():
    cases = [
        dict(run_id="r", kind="bogus", state="running"),
        dict(run_id="r", kind="train", state="bogus"),
        dict(run_id="r", kind=None, state="running"),
        dict(run_id="", kind="train", state="running"),
        dict(run_id=5, kind="train", state="running"),
        dict(run_id="r", kind="train", state="running", step=True),
        dict(run_id="r", kind="train", state="running", step=-1),
        dict(run_id="r", kind="train", state="running", step=1.5),
        dict(run_id="r", kind="train", state="running", elapsed_s=float("nan")),
        dict(run_id="r", kind="train", state="running", elapsed_s=float("inf")),
        dict(run_id="r", kind="train", state="running", elapsed_s=-0.1),
        dict(run_id="r", kind="train", state="running", metrics=[1, 2]),
    ]
    with tempfile.TemporaryDirectory() as d:
        for kw in cases:
            try:
                rh.write_status(d, **kw)
            except rh.HandoffError:
                pass
            else:
                raise AssertionError("accepted %r" % (kw,))
        for rd in (None, "", "   ", 7, b"bytes", True):
            try:
                rh.write_status(rd, run_id="r", kind="train", state="running")
            except rh.HandoffError:
                continue
            raise AssertionError("accepted run_dir %r" % (rd,))
        assert os.listdir(d) == [], "refused writes must not create files"
        try:
            rh.write_run_summary(d, run_id="r", kind="train", state="done", top_mistakes="oops")
        except rh.HandoffError:
            pass
        else:
            raise AssertionError("string top_mistakes accepted")


def test_read_missing_corrupt_and_non_object():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        got = rh.read_handoff(rd)
        assert got["status"] is None and got["summary"] is None
        assert "status.json: missing" in got["warnings"] and "run_summary.json: missing" in got["warnings"]
        (rd / "status.json").write_text("{not json", encoding="utf-8")
        (rd / "run_summary.json").write_text("[1, 2]", encoding="utf-8")
        got = rh.read_handoff(rd)
        assert got["status"] is None and got["summary"] is None
        assert any("corrupt" in w for w in got["warnings"]), got
        assert any("not a JSON object" in w for w in got["warnings"]), got
        (rd / "status.json").write_bytes(b"\xff\xfe\x00")
        assert any("corrupt" in w for w in rh.read_handoff(rd)["warnings"])
    got = rh.read_handoff(Path(tempfile.gettempdir()) / "gvd_no_such_run_dir_zz")
    assert got["status"] is None and "run_dir: missing or not a directory" in got["warnings"]
    assert rh.read_handoff(None)["status"] is None


def test_cli_read():
    cli = str(ROOT / "python" / "common" / "run_handoff.py")
    with tempfile.TemporaryDirectory() as d:
        rh.write_status(d, run_id="r", kind="train", state="done")
        rh.write_run_summary(d, run_id="r", kind="train", state="done", metrics={"v": 1})
        out = subprocess.run([sys.executable, cli, "--read", d], capture_output=True, env=ENV, timeout=60)
        assert out.returncode == 0, out.stderr
        obj = json.loads(out.stdout.decode("cp1252"))
        assert obj["status"]["run_id"] == "r" and obj["summary"]["metrics"] == {"v": 1}
        assert out.stdout.count(b"\n") == 1
    miss = subprocess.run([sys.executable, cli, "--read", os.path.join(tempfile.gettempdir(), "gvd_missing_zz")],
                          capture_output=True, env=ENV, timeout=60)
    assert miss.returncode == 1
    assert json.loads(miss.stdout.decode("cp1252"))["summary"] is None
    noargs = subprocess.run([sys.executable, cli], capture_output=True, env=ENV, timeout=60)
    assert noargs.returncode == 2


# ------------------------------------------------------------ gvd_verify

def _expected_always() -> set:
    exp = set(gv.ALWAYS)
    if os.environ.get("GVD_VERIFY_INNER") == "1":
        exp.discard("scripts/test_local_agent_kit.py")
    return exp


def test_verify_always_includes_gates():
    tests, pin = gv.select_tests([])
    assert _expected_always() <= set(tests), tests
    assert "scripts/test_cp1252_prints.py" in tests
    assert pin is False


def test_verify_routing_by_subsystem_and_stem():
    tests, _ = gv.select_tests(["python/perception/lanes.py"])
    assert "scripts/test_painted_lanes.py" in tests, tests
    assert "scripts/test_rv_safety_isolation.py" in tests, tests
    tests, _ = gv.select_tests(["python/rl/mistake_flagger.py"])
    assert "scripts/test_rl_contract_fuzz.py" in tests, tests
    tests, _ = gv.select_tests(["python/viz/rv_distance_density.py"])
    assert "scripts/test_rv_contract.py" in tests and "scripts/test_rv_distance_density.py" in tests, tests
    tests, _ = gv.select_tests(["python/data/raw_frames.py"])
    assert "scripts/test_raw_frames.py" in tests, tests
    tests, _ = gv.select_tests(["LOCAL_AGENT.md"])
    assert _expected_always() <= set(tests), tests
    tests, _ = gv.select_tests(["scripts/test_rl_view.py"])
    assert "scripts/test_rl_view.py" in tests
    # absolute paths and ./ prefixes normalize
    a, _ = gv.select_tests([str(ROOT / "python" / "planning" / "corridor.py")])
    b, _ = gv.select_tests(["./python/planning/corridor.py"])
    assert a == b, (a, b)


def test_verify_safety_pin_trigger():
    for f in ("python/control/engage_io.py", "python/planning/speed.py", "python/train/fit.py",
              "python/control/actuate.py", "python/planning/path_predictor.py",
              "python/perception/pipeline.py", "scripts/test_trainer2_recipe.py"):
        tests, pin = gv.select_tests([f])
        assert pin is True, f
        assert "scripts/test_trainer2_stop_events.py" in tests, (f, tests)
    tests, pin = gv.select_tests(["python/viz/stage.py"])
    assert pin is False and "scripts/test_trainer2_stop_events.py" not in tests
    tests, pin = gv.select_tests([], all_fast=True)
    assert pin is True and "scripts/test_trainer2_stop_events.py" in tests
    assert "scripts/test_runtime_safety_fuzz.py" in tests


def test_verify_selected_tests_exist_and_sorted():
    tests, _ = gv.select_tests(["python/control/actuate.py", "tests/test_rl_checkpoint_selector.py"], all_fast=True)
    assert tests == sorted(set(tests))
    for t in tests:
        assert (ROOT / t).is_file(), t


def _cli(*args: str, timeout: int = 600):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "gvd_verify.py"), *args],
                          cwd=str(ROOT), capture_output=True, env=ENV, timeout=timeout)


def test_verify_json_schema_and_pass():
    out = _cli("--files", "LOCAL_AGENT.md", "scripts/gvd_verify.py", "python/common/run_handoff.py", "--json")
    assert out.returncode == 0, out.stdout[-800:] + out.stderr[-800:]
    obj = json.loads(out.stdout.decode("cp1252"))
    assert set(obj) >= {"ok", "passed", "failed", "duration_s", "checks"}, obj.keys()
    assert obj["ok"] is True and obj["failed"] == 0 and obj["passed"] == len(obj["checks"])
    names = [c["name"] for c in obj["checks"]]
    assert names == sorted(names)
    assert "scripts/test_cp1252_prints.py" in names
    # Run standalone the kit test is part of the gate; inside the gate it is
    # skipped so the gate cannot recurse into itself.
    if os.environ.get("GVD_VERIFY_INNER") == "1":
        assert "scripts/test_local_agent_kit.py" not in names, names
    else:
        assert "scripts/test_local_agent_kit.py" in names, names
    for c in obj["checks"]:
        assert set(c) == {"name", "ok", "rc", "duration_s", "tail"}, c
        assert isinstance(c["ok"], bool) and isinstance(c["rc"], int)
    assert isinstance(obj["duration_s"], (int, float)) and math.isfinite(obj["duration_s"])


def test_verify_invalid_timeout_and_args():
    for bad in ("0", "-1", "nan", "inf", "-inf", "abc", "1e999"):
        out = _cli("--timeout", bad, "--no-git", "--json")
        assert out.returncode == 2, (bad, out.returncode)
    out = _cli("--since", "HEAD", "--no-git")
    assert out.returncode == 2
    out = _cli("--since", "no_such_ref_zz", "--files", "LOCAL_AGENT.md")
    assert out.returncode == 2, out.returncode
    out = _cli("--bogus")
    assert out.returncode == 2


def test_verify_no_git_runs_always_on():
    tests, pin = gv.select_tests([])
    assert _expected_always() <= set(tests), tests


def test_verify_failing_and_timeout_checks_fail():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "bad_check.py"
        bad.write_text("import sys\nprint('boom')\nsys.exit(3)\n", encoding="ascii")
        slow = Path(d) / "slow_check.py"
        slow.write_text("import time\ntime.sleep(30)\n", encoding="ascii")
        old_root = gv.ROOT
        try:
            gv.ROOT = Path(d)
            r1 = gv.run_check("bad_check.py", 60)
            assert r1["ok"] is False and r1["rc"] == 3 and "boom" in r1["tail"], r1
            r2 = gv.run_check("slow_check.py", 1.0)
            assert r2["ok"] is False and r2["rc"] == 124 and "timeout" in r2["tail"], r2
        finally:
            gv.ROOT = old_root


def test_verify_main_nonzero_when_a_check_fails():
    import io
    import contextlib
    orig = gv.run_check
    gv.run_check = lambda test, timeout: {"name": test, "ok": False, "rc": 1, "duration_s": 0.0, "tail": "x"}
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gv.main(["--no-git", "--json"])
    finally:
        gv.run_check = orig
    obj = json.loads(buf.getvalue())
    assert rc == 1 and obj["ok"] is False and obj["failed"] == len(obj["checks"]) >= 1, obj


def test_verify_since_lists_changes():
    try:
        files = gv.changed_since("HEAD")
    except gv.UsageProblem:
        return  # not a git checkout (zip extract)
    assert isinstance(files, list)




# ------------------------------------------------------------ R2 regressions

def test_verify_backslash_paths_route_and_pin():
    bs = "python" + chr(92) + "control" + chr(92) + "actuate.py"
    assert gv._rel(bs) == "python/control/actuate.py"
    assert gv.select_tests([bs]) == gv.select_tests(["python/control/actuate.py"])
    tests, pin = gv.select_tests([bs])
    assert pin is True and "scripts/test_trainer2_stop_events.py" in tests, (pin, tests)
    out = _cli("--files", bs, "--json")
    assert out.returncode == 0, out.stdout[-400:] + out.stderr[-400:]
    obj = json.loads(out.stdout.decode("cp1252"))
    assert obj["safety_pin"] is True and obj["files"] == ["python/control/actuate.py"], obj


def test_verify_nonexistent_files_refused():
    for extra in ([], ["--json"]):
        out = _cli("--files", "does/not/exist_zz.py", *extra)
        assert out.returncode != 0, out.returncode
        text = (out.stdout + out.stderr).decode("cp1252")
        assert "does/not/exist_zz.py" in text and "do not exist" in text, text
        if extra:
            obj = json.loads(out.stdout.decode("cp1252"))
            assert obj["ok"] is False and "does/not/exist_zz.py" in obj["error"], obj
    out = _cli("--files", "LOCAL_AGENT.md", "nope" + chr(92) + "missing_zz.py", "--json")
    assert out.returncode != 0
    assert json.loads(out.stdout.decode("cp1252"))["ok"] is False


def test_read_deeply_nested_json_never_crashes():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        for payload in ("[" * 5000 + "]" * 5000, "[" * 200000 + "]" * 200000,
                        '{"a":' * 50000 + "1" + "}" * 50000):
            (rd / "status.json").write_text(payload, encoding="ascii")
            got = rh.read_handoff(rd)
            assert got["status"] is None and got["warnings"], got
        (rd / "status.json").write_text("[" * 200000 + "]" * 200000, encoding="ascii")
        out = subprocess.run([sys.executable, str(ROOT / "python" / "common" / "run_handoff.py"), "--read", d],
                             capture_output=True, env=ENV, timeout=60)
        assert b"Traceback" not in out.stderr, out.stderr[-400:]
        json.loads(out.stdout.decode("cp1252"))


def test_read_rejects_nan_infinity_constants_cli():
    cli = str(ROOT / "python" / "common" / "run_handoff.py")
    for const in ("NaN", "Infinity", "-Infinity"):
        with tempfile.TemporaryDirectory() as d:
            rd = Path(d)
            (rd / "status.json").write_text('{"schema": 1, "metrics": {"loss": ' + const + "}}", encoding="ascii")
            (rd / "run_summary.json").write_text('{"schema": 1, "duration_s": ' + const + "}", encoding="ascii")
            got = rh.read_handoff(rd)
            assert got["status"] is None and got["summary"] is None, (const, got)
            assert sum("corrupt JSON" in w for w in got["warnings"]) == 2, (const, got)
            out = subprocess.run([sys.executable, cli, "--read", d], capture_output=True, env=ENV, timeout=60)
            assert out.returncode == 1, (const, out.returncode, out.stderr[-300:])
            raw = out.stdout.decode("cp1252")
            assert "NaN" not in raw and "Infinity" not in raw, raw
            obj = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
            assert obj["status"] is None and obj["summary"] is None
            assert any("corrupt JSON" in w for w in obj["warnings"]), obj



def test_cli_read_overflow_float_is_strict_json():
    # 1e999 parses to inf without parse_constant; the CLI must still print strict JSON (null).
    cli = str(ROOT / "python" / "common" / "run_handoff.py")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "status.json").write_text('{"schema": 1, "metrics": {"x": 1e999, "y": -1e999}}', encoding="ascii")
        out = subprocess.run([sys.executable, cli, "--read", d], capture_output=True, env=ENV, timeout=60)
        assert out.returncode == 0, (out.returncode, out.stderr[-300:])
        raw = out.stdout.decode("cp1252")
        assert "Infinity" not in raw and "NaN" not in raw, raw
        obj = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
        assert obj["status"]["metrics"] == {"x": None, "y": None}, obj

def test_atomic_write_uses_os_replace_from_same_dir():
    calls = []
    real_replace = os.replace
    real_mkstemp = tempfile.mkstemp
    mk_dirs = []

    def spy_replace(src, dst, *a, **kw):
        src_p, dst_p = Path(src), Path(dst)
        # before the swap the target must still hold the OLD complete content
        before = dst_p.read_bytes() if dst_p.exists() else None
        calls.append((src_p, dst_p, before, src_p.read_bytes()))
        return real_replace(src, dst, *a, **kw)

    def spy_mkstemp(*a, **kw):
        mk_dirs.append(kw.get("dir"))
        return real_mkstemp(*a, **kw)

    import tempfile as _tf
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        rh.write_status(rd, run_id="r", kind="train", state="running", step=1)
        old = (rd / "status.json").read_bytes()
        os.replace = spy_replace
        _tf.mkstemp = spy_mkstemp
        try:
            rh.write_status(rd, run_id="r", kind="train", state="running", step=2)
            rh.write_run_summary(rd, run_id="r", kind="train", state="done")
        finally:
            os.replace = real_replace
            _tf.mkstemp = real_mkstemp
        assert len(calls) == 2, "os.replace must perform each handoff write: %r" % (calls,)
        (src1, dst1, before1, new1), (src2, dst2, before2, new2) = calls
        assert dst1 == rd / "status.json" and dst2 == rd / "run_summary.json"
        assert before1 == old, "target changed before os.replace (non-atomic write)"
        assert before2 is None
        assert json.loads(new1)["step"] == 2 and json.loads(new2)["state"] == "done"
        for src, dst, _, _ in calls:
            assert src.parent == dst.parent == rd, (src, dst)
            assert src != dst
        assert len(mk_dirs) == 2 and all(m is not None and Path(m) == rd for m in mk_dirs), mk_dirs
        assert (rd / "status.json").read_bytes() == new1


def test_run_dir_that_is_a_file_raises_handoff_error():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "file.txt"
        f.write_text("x")
        for rd in (str(f), str(f / "sub")):
            for writer, kw in ((rh.write_status, dict(state="running")), (rh.write_run_summary, dict(state="done"))):
                try:
                    writer(rd, run_id="r", kind="train", **kw)
                except rh.HandoffError:
                    continue
                except OSError as exc:
                    raise AssertionError("raw %s leaked for %r" % (exc.__class__.__name__, rd))
                raise AssertionError("accepted run_dir %r" % (rd,))
        assert f.read_text() == "x"


def test_handoff_files_are_0644_on_posix():
    if os.name == "nt":
        return
    with tempfile.TemporaryDirectory() as d:
        a = rh.write_status(d, run_id="r", kind="train", state="running")
        b = rh.write_run_summary(d, run_id="r", kind="train", state="done")
        for p in (a, b):
            mode = p.stat().st_mode & 0o777
            assert mode == 0o644, (p.name, oct(mode))


def _all_tests():
    return [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    tests = _all_tests()
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL %s: %s: %s" % (fn.__name__, exc.__class__.__name__, exc))
        else:
            print("PASS " + fn.__name__)
    print("test_local_agent_kit: %d/%d OK" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
