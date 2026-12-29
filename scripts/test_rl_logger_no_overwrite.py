#!/usr/bin/env python3
"""Regression tests: continuous RL logger preserves prior and interrupted sessions."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gvd_test_env  # noqa: E402,F401

from python.rl.continuous_logger import ContinuousLogger, ContinuousLoggerConfig  # noqa: E402


def _cfg(root: Path, **kw) -> ContinuousLoggerConfig:
    kw.setdefault("fsync_on_finalize", False)
    return ContinuousLoggerConfig(root_dir=root, enabled=True, **kw)


def _rows(root: Path) -> list[dict]:
    out = []
    for p in sorted(root.rglob("chunks/*/state.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _tags(root: Path) -> list[str]:
    return [r["tag"] for r in _rows(root)]


def _crash(root: Path, *, finalized: bool = False) -> None:
    """Exit a child without closing the logger, leaving a torn row in staging."""
    code = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
from python.rl.continuous_logger import ContinuousLogger, ContinuousLoggerConfig
lg = ContinuousLogger(ContinuousLoggerConfig(root_dir=sys.argv[2], enabled=True,
                      session_id="crashed", fsync_on_finalize=False))
if sys.argv[3] == "1":
    lg.log_frame({"t": 0.0, "tag": "done"}, gt_row={"g": "done"})
    lg.rotate()
for i in range(3):
    lg.log_frame({"t": float(i + 1), "tag": f"c{i}"}, gt_row={"g": f"c{i}"})
lg._state_fh.write('{"i": 99, "tag": "torn')
lg._gt_fh.write('{"i": 99, "g": "torn')
lg._state_fh.flush()
lg._gt_fh.flush()
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(ROOT), str(root), "1" if finalized else "0"],
        check=True, timeout=60,
    )


def test_second_logger_preserves_first_finalized_session() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        with ContinuousLogger(_cfg(root)) as first:
            for i in range(3):
                first.log_frame({"t": float(i), "tag": f"first{i}"}, gt_row={"g": i})
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        second = ContinuousLogger(_cfg(root))
        second.log_frame({"t": 10.0, "tag": "second0"})
        second.rotate()
        second.log_frame({"t": 11.0, "tag": "second1"})
        second.close()
        assert sorted(_tags(root)) == sorted(["first0", "first1", "first2", "second0", "second1"]), _tags(root)
        for rel, data in before.items():
            assert (root / rel).read_bytes() == data, f"changed prior file {rel}"


def test_concurrent_loggers_preserve_active_staging_chunks() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        a = ContinuousLogger(_cfg(root, session_id="same"))
        a.log_frame({"t": 1.0, "tag": "a0"})
        b = ContinuousLogger(_cfg(root, session_id="same"))
        b.log_frame({"t": 2.0, "tag": "b0"})
        a.log_frame({"t": 3.0, "tag": "a1"})
        a.close()
        b.log_frame({"t": 4.0, "tag": "b1"})
        b.close()
        assert sorted(_tags(root)) == ["a0", "a1", "b0", "b1"], _tags(root)


def test_interrupted_chunk_recovers_complete_rows() -> None:
    from python.rl.continuous_logger import iter_session_rows, iter_session_gt_rows, load_session_chunks
    for finalized in (False, True):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "shared"
            _crash(root, finalized=finalized)
            with ContinuousLogger(_cfg(root)) as nxt:
                nxt.log_frame({"t": 20.0, "tag": "next"})
            expected = (["done"] if finalized else []) + ["c0", "c1", "c2", "next"]
            assert sorted(_tags(root)) == sorted(expected), _tags(root)
            sessions = [root] + sorted(p.parent for p in root.rglob("session_manifest.json") if p.parent != root)
            rows = [r["tag"] for s in sessions for _, r in iter_session_rows(s)]
            gts = [g["g"] for s in sessions for _, g in iter_session_gt_rows(s)]
            assert rows == expected[: -1] + ["next"], rows
            assert gts == expected[:-1], gts
            chunks = load_session_chunks(root)
            assert [c["session_id"] for c in chunks] == ["crashed"] * (2 if finalized else 1)


def test_live_session_is_not_recovered_and_retention_is_isolated() -> None:
    from python.rl.continuous_logger import list_session_dirs, load_session_chunks, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        first = ContinuousLogger(_cfg(root))
        first.log_frame({"t": 1.0, "tag": "live0"})
        assert recover_interrupted_session(root, fsync=False) == []
        assert load_session_chunks(root) == []
        first.rotate()
        first.log_frame({"t": 2.0, "tag": "live1"})
        second = ContinuousLogger(_cfg(root, max_total_bytes=1))
        for i in range(2):
            second.log_frame({"t": float(i), "tag": f"second{i}"})
            second.rotate()
        (root / "STOP").write_text("stop", encoding="utf-8")
        assert second.poll_stop() and first.poll_stop()
        first.close()
        second.close()
        assert _tags(root) == ["live0", "live1", "second1"], _tags(root)
        assert list_session_dirs(root) == [root, second.root_dir]
        assert [r["tag"] for _, r in iter_rows(second.root_dir)] == ["second1"]


def iter_rows(path: Path):
    from python.rl.continuous_logger import iter_session_rows
    return iter_session_rows(path)


def test_finalization_collision_preserves_both_chunks() -> None:
    from python.rl.continuous_logger import load_session_chunks, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        logger = ContinuousLogger(_cfg(root))
        logger.log_frame({"t": 1.0, "tag": "staged"})
        dest = root / "chunks" / "chunk_000000"
        dest.mkdir()
        (dest / "sentinel").write_text("existing", encoding="utf-8")
        try:
            logger.rotate()
        except FileExistsError:
            pass
        else:
            raise AssertionError("expected collision to fail")
        logger.close()
        assert (dest / "sentinel").read_text(encoding="utf-8") == "existing"
        assert (root / ".staging" / "chunk_000000" / "state.jsonl").is_file()
        recovered = recover_interrupted_session(root, fsync=False)
        assert len(recovered) == 1
        assert (dest / "sentinel").read_text(encoding="utf-8") == "existing"
        assert _tags(root) == ["staged"]
        assert len(load_session_chunks(root)) == 1
        assert recover_interrupted_session(root, fsync=False) == []


def test_recovery_repairs_manifest_after_interrupted_finalize() -> None:
    import hashlib
    from python.rl.continuous_logger import load_session_chunks, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "legacy"
        _crash(root, finalized=True)
        # Simulate a legacy session from before session lock files were introduced.
        (root / ".continuous_logger.lock").unlink()
        stage = root / ".staging" / "chunk_000001"
        # Interrupt a UTF-8 character at the end of the state stream.
        with (stage / "state.jsonl").open("ab") as fh:
            fh.write(b"\xe2\x82")
        recovered = recover_interrupted_session(root, fsync=False)
        assert len(recovered) == 1 and recovered[0]["n_rows"] == 3
        assert _tags(root) == ["done", "c0", "c1", "c2"]
        dest = root / "chunks" / "chunk_000001"
        assert (dest / "state.jsonl.unrecovered").read_bytes().endswith(b"\xe2\x82")
        for c in load_session_chunks(root):
            data = (root / "chunks" / c["chunk_id"] / "state.jsonl").read_bytes()
            assert hashlib.sha256(data).hexdigest() == c["state_sha256"]

        # Crash after moving a chunk into chunks/, before updating the manifest.
        mp = root / "session_manifest.json"
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        manifest["chunks"] = manifest["chunks"][:1]
        manifest["active"] = True
        mp.write_text(json.dumps(manifest), encoding="utf-8")
        assert recover_interrupted_session(root, fsync=False) == []
        updated = json.loads(mp.read_text(encoding="utf-8"))
        assert updated["total_rows"] == 4 and updated["active"] is False


def test_simultaneous_process_starts_get_separate_sessions() -> None:
    from python.rl.continuous_logger import list_session_dirs, iter_session_rows

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        code = r"""
import sys
sys.path.insert(0, sys.argv[1])
from python.rl.continuous_logger import ContinuousLogger, ContinuousLoggerConfig
sys.stdin.readline()
with ContinuousLogger(ContinuousLoggerConfig(root_dir=sys.argv[2], enabled=True, fsync_on_finalize=False)) as lg:
    for i in range(3):
        lg.log_frame({"t": float(i), "tag": sys.argv[3]})
"""
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", code, str(ROOT), str(root), str(i)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            for i in range(4)
        ]
        try:
            for p in procs:
                assert p.stdin is not None
                p.stdin.write("go\n")
                p.stdin.flush()
            for p in procs:
                _, err = p.communicate(timeout=60)
                assert p.returncode == 0, err
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                p.communicate()
        sessions = list_session_dirs(root)
        assert len(sessions) == 4, sessions
        tags = []
        for s in sessions:
            rows = [r["tag"] for _, r in iter_session_rows(s)]
            assert len(rows) == 3 and len(set(rows)) == 1, rows
            tags.append(rows[0])
        assert sorted(tags) == ["0", "1", "2", "3"]


def test_protected_retention_is_read_only() -> None:
    from python.rl.continuous_logger import plan_protected_retention
    from test_rl_continuous_logger import _make_clean_stream

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        root = base / "session"
        source = base / "source_clip"
        source.mkdir()
        (source / "state.jsonl").write_text("source data", encoding="utf-8")
        rows = _make_clean_stream(300, dt=1.0)
        rows[250]["ego"]["damage"] = 0.5
        with ContinuousLogger(_cfg(root, chunk_duration_s=10.0)) as logger:
            for row in rows:
                logger.log_frame(row)
        before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
        plan = plan_protected_retention(root, 1)
        assert plan["dry_run"] is True
        assert "chunk_000025" in plan["protected"], plan
        assert "chunk_000024" in plan["protected"], plan
        assert "chunk_000000" in plan["candidates"], plan
        assert not set(plan["protected"]) & set(plan["candidates"])
        after = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
        assert before == after


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception:
            import traceback
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
        else:
            print(f"PASS {fn.__name__}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
