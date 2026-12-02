#!/usr/bin/env python3
"""Fail-closed recorder-bench summary.json gate (scripts/bench_summary.py).

A finished bench without a valid summary.json must exit non-zero. No opt-in
flag. Exit 2 is reserved for missing / unparseable / missing-keys; a --wrap
child's non-zero rc is propagated unchanged. Extra keys on a valid summary
are allowed.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_summary as B  # noqa: E402

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    HAVE_HYPOTHESIS = True
except ImportError:
    HAVE_HYPOTHESIS = False
    given = None  # type: ignore[assignment]


def valid_summary(**over: object) -> dict:
    body: dict = {
        "state_span_s": 10.0,
        "active_s": 9.5,
        "cams": {
            "main": {
                "saved": 95,
                "unique_consec": 90,
                "unique_hz": 9.47,
                "unique_hz_span": 9.0,
                "unique_hz_active": 9.47,
                "dup_rate": 0.05,
                "missing_rate": 0.05,
            }
        },
    }
    body.update(over)
    return body


def write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def capture_check(path: Path) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = B.require_summary(path)
    return rc, buf.getvalue()


def cli(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "bench_summary.py"), *args],
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT)},
    )


def test_missing_exits_nonzero() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "summary.json"
        rc, out = capture_check(path)
        assert rc == B.EXIT_BAD_SUMMARY and rc != 0, rc
        assert out.strip() == "bench FAIL: summary.json missing", out


def test_empty_and_truncated_unparseable() -> None:
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td) / "summary.json"
        empty.write_text("", encoding="utf-8")
        rc, out = capture_check(empty)
        assert rc == B.EXIT_BAD_SUMMARY, rc
        assert out.strip() == "bench FAIL: summary.json unparseable", out

        torn = Path(td) / "torn.json"
        torn.write_text(json.dumps(valid_summary())[:-4], encoding="utf-8")
        rc, out = capture_check(torn)
        assert rc == B.EXIT_BAD_SUMMARY, rc
        assert out.strip() == "bench FAIL: summary.json unparseable", out

        for junk in ("[", "null", "[]", '"x"', "not json", "{'cams': {}}" ):
            p = Path(td) / "junk.json"
            p.write_text(junk, encoding="utf-8")
            rc, out = capture_check(p)
            assert rc == B.EXIT_BAD_SUMMARY, (junk, rc, out)
            assert "bench FAIL: summary.json unparseable" in out, (junk, out)


def test_missing_keys() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "summary.json"
        write_json(path, {"cams": {"main": {"saved": 1, "unique_hz": 1.0}}})  # no span/active
        rc, out = capture_check(path)
        assert rc == B.EXIT_BAD_SUMMARY, rc
        assert out.strip().startswith("bench FAIL: summary.json missing keys="), out
        assert "state_span_s" in out and "active_s" in out, out

        write_json(path, {"state_span_s": 1.0, "active_s": 1.0, "cams": {}})
        rc, out = capture_check(path)
        assert rc == B.EXIT_BAD_SUMMARY and "missing keys=" in out and "cams" in out, out

        write_json(path, {"state_span_s": 1.0, "active_s": 1.0, "cams": {"main": {"saved": 1}}})
        rc, out = capture_check(path)
        assert rc == B.EXIT_BAD_SUMMARY and "unique_hz" in out, out


def test_valid_and_extra_keys_exit_zero() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "summary.json"
        write_json(path, valid_summary())
        rc, out = capture_check(path)
        assert rc == 0 and out.strip() == "", (rc, out)

        # extract_ntfs64k schema: span/active unique-hz names, no unique_hz
        extract = valid_summary()
        del extract["cams"]["main"]["unique_hz"]
        extract["extra"] = {"resource_n": 12}
        extract["unique_hz_span_min"] = 9.0
        write_json(path, extract)
        rc, out = capture_check(path)
        assert rc == 0 and out.strip() == "", (rc, out)


def test_write_from_collect_dir_then_ok() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "run"
        (root / "raw" / "main").mkdir(parents=True)
        (root / "raw" / "main" / "0.png").write_bytes(b"PNG-fake-0")
        (root / "raw" / "main" / "1.png").write_bytes(b"PNG-fake-1")
        (root / "state.jsonl").write_text(
            json.dumps({"t": 1.0, "cams": {"main": {}}}) + "\n"
            + json.dumps({"t": 2.0, "cams": {"main": {}}}) + "\n",
            encoding="utf-8",
        )
        (root / "ticks.jsonl").write_text(
            json.dumps({"dt": 0.1, "poll_s": 0.02, "veh_s": 0.01}) + "\n",
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = B.finalize_bench(root)
        summary = root / "summary.json"
        assert rc == 0, (rc, buf.getvalue())
        assert summary.is_file(), "writer must land summary.json in the run dir"
        data = json.loads(summary.read_text(encoding="utf-8"))
        assert data["cams"]["main"]["saved"] == 2
        assert data["cams"]["main"]["unique_consec"] == 2
        assert "unique_hz" in data["cams"]["main"]
        assert "state_span_s" in data and "active_s" in data


def test_wrap_propagates_child_rc() -> None:
    """A failed child must not be reported as success, even with a valid leftover summary."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_json(root / "summary.json", valid_summary())
        proc = cli(
            ["--dir", str(root), "--wrap", "--", sys.executable, "-c", "raise SystemExit(7)"],
        )
        assert proc.returncode == 7, (proc.returncode, proc.stdout, proc.stderr)


def test_wrap_zero_child_requires_valid_summary() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # child 0, no collect artifacts, no summary → must not exit 0
        proc = cli(
            ["--dir", str(root), "--check", "--wrap", "--", sys.executable, "-c", "raise SystemExit(0)"],
        )
        assert proc.returncode == B.EXIT_BAD_SUMMARY, (proc.returncode, proc.stdout)
        assert "bench FAIL: summary.json missing" in proc.stdout, proc.stdout

        write_json(root / "summary.json", valid_summary())
        proc = cli(
            ["--dir", str(root), "--check", "--wrap", "--", sys.executable, "-c", "raise SystemExit(0)"],
        )
        assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)


def _oracle(path: Path) -> int:
    """Independent validity: 0 iff file exists, parses as object, required keys present."""
    if not path.is_file():
        return B.EXIT_BAD_SUMMARY
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return B.EXIT_BAD_SUMMARY
    if not isinstance(data, dict):
        return B.EXIT_BAD_SUMMARY
    missing: list[str] = [k for k in B.REQUIRED_TOP_KEYS if k not in data]
    cams = data.get("cams")
    if not isinstance(cams, dict) or not cams:
        if "cams" not in missing:
            missing.append("cams")
    else:
        for cid, rec in cams.items():
            if not isinstance(rec, dict):
                missing.append(f"cams.{cid}")
                continue
            if "saved" not in rec:
                missing.append(f"cams.{cid}.saved")
            if not any(k in rec for k in B.UNIQUE_HZ_KEYS):
                missing.append(f"cams.{cid}.unique_hz")
    return 0 if not missing else B.EXIT_BAD_SUMMARY


def _assert_matches_oracle(path: Path) -> None:
    want = _oracle(path)
    rc, out = capture_check(path)
    assert rc == want, (want, rc, out, path.is_file(), path.read_bytes()[:80] if path.is_file() else None)
    if rc == 0:
        assert out.strip() == "", out
    else:
        assert out.strip().startswith("bench FAIL: summary.json "), out


def test_property_or_seeded_fuzz() -> None:
    if HAVE_HYPOTHESIS:
        _hypothesis_properties()
        return
    # hypothesis is a dev-only dep; fall back to a seeded fuzz if it is absent.
    import random

    rng = random.Random(20261202)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for i in range(80):
            path = base / f"s{i}.json"
            if path.exists():
                path.unlink()
            kind = rng.choice(
                ["missing", "empty", "truncated", "junk", "missing_keys", "valid", "valid_extra"]
            )
            if kind == "missing":
                pass
            elif kind == "empty":
                path.write_bytes(b"")
            elif kind == "truncated":
                raw = json.dumps(valid_summary())
                cut = rng.randint(0, max(0, len(raw) - 1))
                path.write_text(raw[:cut], encoding="utf-8")
            elif kind == "junk":
                path.write_bytes(bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 40))))
            elif kind == "missing_keys":
                body = valid_summary()
                drop = rng.choice(["state_span_s", "active_s", "cams", "saved", "unique"])
                if drop in ("state_span_s", "active_s"):
                    body.pop(drop)
                elif drop == "cams":
                    if rng.choice([True, False]):
                        body.pop("cams")
                    else:
                        body["cams"] = {}
                elif drop == "saved":
                    body["cams"]["main"].pop("saved")
                else:
                    for k in B.UNIQUE_HZ_KEYS:
                        body["cams"]["main"].pop(k, None)
                write_json(path, body)
            elif kind == "valid":
                write_json(path, valid_summary())
            else:
                body = valid_summary(extra_flag=rng.random(), note="ok")
                write_json(path, body)
            _assert_matches_oracle(path)
    print("test_bench_summary_exit: seeded fuzz 80 cases OK (no hypothesis)")


def _hypothesis_properties() -> None:
    unique_ok = st.sampled_from(list(B.UNIQUE_HZ_KEYS))

    @settings(max_examples=80, deadline=None)
    @given(
        kind=st.sampled_from(
            ["missing", "empty", "truncated", "junk", "missing_keys", "valid", "valid_extra", "partial"]
        ),
        cut=st.integers(min_value=0, max_value=400),
        extra=st.dictionaries(st.from_regex(r"[a-z]{1,8}", fullmatch=True), st.integers(-10, 10), max_size=4),
        drop=st.sampled_from(["state_span_s", "active_s", "cams", "cams-empty", "saved", "unique"]),
        junk=st.binary(min_size=1, max_size=40),
        unique_key=unique_ok,
    )
    def prop(kind: str, cut: int, extra: dict, drop: str, junk: bytes, unique_key: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "summary.json"
            if kind == "missing":
                pass
            elif kind == "empty":
                path.write_bytes(b"")
            elif kind in ("truncated", "partial"):
                raw = json.dumps(valid_summary(**extra))
                path.write_text(raw[: cut % (len(raw) + 1) if raw else 0], encoding="utf-8")
            elif kind == "junk":
                path.write_bytes(junk)
            elif kind == "missing_keys":
                body = valid_summary()
                if drop in ("state_span_s", "active_s"):
                    body.pop(drop)
                elif drop == "cams":
                    body.pop("cams")
                elif drop == "cams-empty":
                    body["cams"] = {}
                elif drop == "saved":
                    body["cams"]["main"].pop("saved")
                else:
                    for k in B.UNIQUE_HZ_KEYS:
                        body["cams"]["main"].pop(k, None)
                write_json(path, body)
            elif kind == "valid":
                cam = {"saved": 3, unique_key: 8.5}
                write_json(path, {"state_span_s": 1.0, "active_s": 1.0, "cams": {"main": cam}})
            else:
                write_json(path, valid_summary(**extra))
            _assert_matches_oracle(path)

    prop()
    print("test_bench_summary_exit: hypothesis properties OK")


def main() -> int:
    test_missing_exits_nonzero()
    test_empty_and_truncated_unparseable()
    test_missing_keys()
    test_valid_and_extra_keys_exit_zero()
    test_write_from_collect_dir_then_ok()
    test_wrap_propagates_child_rc()
    test_wrap_zero_child_requires_valid_summary()
    test_property_or_seeded_fuzz()
    print("test_bench_summary_exit: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
