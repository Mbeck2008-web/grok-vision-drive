#!/usr/bin/env python3
"""Regression tests: continuous RL logger preserves prior and interrupted sessions."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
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


def _manifest(session: Path) -> dict:
    return json.loads((session / "session_manifest.json").read_text(encoding="utf-8"))


def test_sigkill_preserves_unrotated_rows() -> None:
    from python.rl.continuous_logger import iter_session_rows, recover_interrupted_session

    if not hasattr(signal, "SIGKILL"):
        gvd_test_env.skip_check("test_sigkill_preserves_unrotated_rows", "SIGKILL is not available")
        return
    code = r"""
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from python.rl.continuous_logger import ContinuousLogger, ContinuousLoggerConfig
lg = ContinuousLogger(ContinuousLoggerConfig(root_dir=sys.argv[2], enabled=True,
                      fsync_on_finalize=False))
for i in range(3):
    lg.log_frame({"t": float(i), "tag": f"k{i}"})
Path(sys.argv[2], "ready").write_text("ready", encoding="utf-8")
time.sleep(120)
"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        env = dict(os.environ)
        env.pop("PYTHONUNBUFFERED", None)
        proc = subprocess.Popen(
            [sys.executable, "-c", code, str(ROOT), str(root)],
            env=env, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 30
            while not (root / "ready").exists():
                if proc.poll() is not None:
                    raise AssertionError(f"child exited early: {proc.stderr.read() if proc.stderr else ''}")
                if time.monotonic() > deadline:
                    raise AssertionError("child did not write its rows")
                time.sleep(0.02)
            os.kill(proc.pid, signal.SIGKILL)
            assert proc.wait(timeout=30) == -signal.SIGKILL, proc.returncode
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stderr is not None:
                proc.stderr.close()
        stage = root / ".staging" / "chunk_000000" / "state.jsonl"
        staged = [json.loads(line)["tag"] for line in stage.read_text(encoding="utf-8").splitlines()]
        assert staged == ["k0", "k1", "k2"], staged
        recovered = recover_interrupted_session(root, fsync=False)
        assert [c["n_rows"] for c in recovered] == [3], recovered
        assert [r["tag"] for _, r in iter_session_rows(root)] == ["k0", "k1", "k2"]


def test_restart_after_empty_closed_session_uses_new_session() -> None:
    from python.rl.continuous_logger import list_session_dirs

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        with ContinuousLogger(_cfg(root, session_id="empty")):
            pass
        assert not any((root / "chunks").iterdir())
        assert not any((root / ".staging").iterdir())
        before = (root / "session_manifest.json").read_bytes()
        with ContinuousLogger(_cfg(root, session_id="second")) as second:
            assert second.root_dir == root / "sessions" / "session_000001", second.root_dir
            second.log_frame({"t": 1.0, "tag": "second"})
        assert (root / "session_manifest.json").read_bytes() == before
        assert list_session_dirs(root) == [root, second.root_dir]
        assert _tags(second.root_dir) == ["second"]


def test_restart_recovers_staging_without_manifest() -> None:
    from python.rl.continuous_logger import iter_session_rows

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "legacy"
        _crash(root)
        (root / "session_manifest.json").unlink()
        (root / ".continuous_logger.lock").unlink()
        assert not any((root / "chunks").iterdir())
        assert (root / ".staging" / "chunk_000000" / "state.jsonl").is_file()
        with ContinuousLogger(_cfg(root)) as nxt:
            assert nxt.root_dir == root / "sessions" / "session_000001", nxt.root_dir
            nxt.log_frame({"t": 20.0, "tag": "next"})
        assert [r["tag"] for _, r in iter_session_rows(root)] == ["c0", "c1", "c2"]
        assert _tags(nxt.root_dir) == ["next"]
        assert (root / "chunks" / "chunk_000000" / "state.jsonl.unrecovered").read_bytes() == b'{"i": 99, "tag": "torn'


def test_recovered_chunks_are_marked_recovered() -> None:
    from python.rl.continuous_logger import load_session_chunks, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        _crash(root, finalized=True)
        recovered = recover_interrupted_session(root, fsync=False)
        assert len(recovered) == 1
        assert recovered[0].get("recovered") is True, recovered
        normal, chunk = load_session_chunks(root)
        assert "recovered" not in normal, normal
        assert chunk["chunk_id"] == "chunk_000001"
        assert chunk.get("recovered") is True, chunk
        assert _manifest(root)["chunks"] == [normal, chunk]


def test_recovery_quarantines_nonfinite_json_constants() -> None:
    from python.rl.continuous_logger import iter_session_gt_rows, iter_session_rows, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        _crash(root)
        stage = root / ".staging" / "chunk_000000"
        expected: dict[str, bytes] = {}
        for stream in ("state.jsonl", "gt.jsonl"):
            path = stage / stream
            lines = path.read_bytes().splitlines(keepends=True)
            bad = [
                b'{"i": 10, "t": 10, "value": ' + value + b"}\n"
                for value in (b"NaN", b"Infinity", b"-Infinity")
            ]
            path.write_bytes(lines[0] + b"".join(bad) + b"".join(lines[1:]))
            expected[stream] = b"".join(bad) + lines[-1]
        recovered = recover_interrupted_session(root, fsync=False)
        assert [c["n_rows"] for c in recovered] == [3], recovered

        def reject(value: str):
            raise AssertionError(f"non-finite constant kept in recovered rows: {value}")

        dest = root / "chunks" / "chunk_000000"
        for stream, backup in expected.items():
            assert (dest / (stream + ".unrecovered")).read_bytes() == backup
            rows = [
                json.loads(line, parse_constant=reject)
                for line in (dest / stream).read_text(encoding="utf-8").splitlines()
            ]
            assert len(rows) == 3, rows
        assert [r["tag"] for _, r in iter_session_rows(root)] == ["c0", "c1", "c2"]
        assert [g["g"] for _, g in iter_session_gt_rows(root)] == ["c0", "c1", "c2"]


def test_restart_refuses_symlinked_sessions_directory() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        outside = Path(td) / "outside"
        outside.mkdir()
        sentinel = outside / "sentinel"
        sentinel.write_bytes(b"untouched")
        with ContinuousLogger(_cfg(root)) as first:
            first.log_frame({"t": 1.0, "tag": "first"})
        link = root / "sessions"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt":
                raise
            gvd_test_env.skip_check("test_restart_refuses_symlinked_sessions_directory", str(exc))
            return
        before = (root / "session_manifest.json").read_bytes()
        try:
            try:
                with ContinuousLogger(_cfg(root)):
                    pass
            except OSError as exc:
                assert "symlinked" in str(exc), str(exc)
            else:
                raise AssertionError("expected restart to refuse symlinked sessions directory")
            assert link.is_symlink()
            assert list(outside.iterdir()) == [sentinel]
            assert sentinel.read_bytes() == b"untouched"
            assert (root / "session_manifest.json").read_bytes() == before
        finally:
            if os.name == "nt":
                os.rmdir(link)
            else:
                link.unlink()


def test_repeated_recovery_collisions_get_unique_chunk_names() -> None:
    import shutil
    from python.rl.continuous_logger import iter_session_rows, recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        with ContinuousLogger(_cfg(root)) as first:
            first.log_frame({"t": 0.0, "tag": "previous"})

        stage = root / ".staging" / "chunk_000000"
        _crash(Path(td) / "source")
        shutil.move(str(Path(td) / "source" / ".staging" / "chunk_000000"), str(stage))

        # A previous recovery already used the first alternative name.
        previous_recovery = root / "chunks" / "chunk_000000_recovered001"
        shutil.copytree(root / "chunks" / "chunk_000000", previous_recovery)
        meta_path = previous_recovery / "chunk_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["chunk_id"] = previous_recovery.name
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        before = {p: p.read_bytes() for p in (root / "chunks").rglob("*") if p.is_file()}
        recovered = recover_interrupted_session(root, fsync=False)
        assert [c["chunk_id"] for c in recovered] == ["chunk_000000_recovered002"], recovered
        for p, data in before.items():
            assert p.read_bytes() == data, f"changed prior file {p}"
        rows = [(cid, r["tag"]) for cid, r in iter_session_rows(root)]
        assert rows == [
            ("chunk_000000", "previous"),
            ("chunk_000000_recovered001", "previous"),
            ("chunk_000000_recovered002", "c0"),
            ("chunk_000000_recovered002", "c1"),
            ("chunk_000000_recovered002", "c2"),
        ], rows
        assert not stage.exists()


def test_close_and_rotate_preserve_partial_first_write() -> None:
    import errno

    class PartialWriter:
        def __init__(self, fh):
            self.fh = fh

        def write(self, text: str) -> int:
            self.fh.write(text[:12])
            self.fh.flush()
            raise OSError(errno.ENOSPC, "simulated disk full")

        def __getattr__(self, name: str):
            return getattr(self.fh, name)

    for finish in ("close", "rotate"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "shared"
            logger = ContinuousLogger(_cfg(root))
            try:
                logger._open_new_chunk()
                assert logger._state_fh is not None
                assert logger._active_dir is not None
                stage = logger._active_dir
                logger._state_fh = PartialWriter(logger._state_fh)
                try:
                    logger.log_frame({"t": 1.0, "tag": "partial"})
                except OSError as exc:
                    assert exc.errno == errno.ENOSPC
                else:
                    raise AssertionError("expected the partial write to fail")
                path = stage / "state.jsonl"
                partial = path.read_bytes()
                assert len(partial) == 12 and not partial.endswith(b"\n"), partial
                assert getattr(logger, finish)() is None
                assert path.is_file(), f"{finish} deleted the partial staging chunk"
                assert path.read_bytes() == partial
            finally:
                logger.close()
            assert (stage / "state.jsonl").read_bytes() == partial
            assert not any((root / "chunks").iterdir())

    # An opened chunk with no bytes is still discarded.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "empty"
        logger = ContinuousLogger(_cfg(root))
        logger._open_new_chunk()
        logger.close()
        assert not any((root / ".staging").iterdir())


def test_recovery_marks_manifest_stop_reason_recovered() -> None:
    from python.rl.continuous_logger import recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        _crash(root)
        assert _manifest(root)["active"] is True
        recover_interrupted_session(root, fsync=False)
        manifest = _manifest(root)
        assert manifest["active"] is False
        assert manifest["stop_reason"] == "recovered", manifest
        with ContinuousLogger(_cfg(root)):
            pass
        assert _manifest(root)["stop_reason"] == "recovered"

    # A normally closed session keeps its own stop reason if its manifest is repaired.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "closed"
        with ContinuousLogger(_cfg(root)) as logger:
            logger.log_frame({"t": 1.0, "tag": "closed"})
        manifest = _manifest(root)
        assert manifest["stop_reason"] == "closed"
        manifest["chunks"] = []
        (root / "session_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        recover_interrupted_session(root, fsync=False)
        repaired = _manifest(root)
        assert repaired["total_rows"] == 1
        assert repaired["stop_reason"] == "closed", repaired


def test_recovery_preserves_existing_unrecovered_backups() -> None:
    from python.rl.continuous_logger import recover_interrupted_session

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "shared"
        _crash(root)
        stage = root / ".staging" / "chunk_000000"
        old = b"OLD BACKUP"
        new = {
            "state.jsonl": b'{"i": 99, "tag": "torn',
            "gt.jsonl": b'{"i": 99, "g": "torn',
        }
        for stream in new:
            (stage / (stream + ".unrecovered")).write_bytes(old)
        assert len(recover_interrupted_session(root, fsync=False)) == 1
        dest = root / "chunks" / "chunk_000000"
        for stream, fragment in new.items():
            name = stream + ".unrecovered"
            assert (dest / name).read_bytes() == old, f"overwrote existing {name}"
            backups = sorted(p.read_bytes() for p in dest.glob(name + "*"))
            assert backups == sorted([old, fragment]), backups
        assert _tags(root) == ["c0", "c1", "c2"]

    # Also preserve an earlier backup of a corrupt manifest.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "manifest"
        _crash(root)
        old_manifest = root / "session_manifest.json.unrecovered"
        old_manifest.write_bytes(b"OLD MANIFEST")
        (root / "session_manifest.json").write_bytes(b"{broken")
        recover_interrupted_session(root, fsync=False)
        assert old_manifest.read_bytes() == b"OLD MANIFEST"
        backups = sorted(p.read_bytes() for p in root.glob("session_manifest.json.unrecovered*"))
        assert backups == sorted([b"OLD MANIFEST", b"{broken"]), backups
        assert _manifest(root)["total_rows"] == 3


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
