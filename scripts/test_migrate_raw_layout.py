#!/usr/bin/env python3
"""Tests for scripts/migrate_raw_layout.py (stdlib-fallback, cp1252-safe).

Runs both directly ('python scripts/test_migrate_raw_layout.py') and via
'pytest -W error scripts/test_migrate_raw_layout.py'.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python.data import raw_frames
from scripts import migrate_raw_layout as mod


def _minimal_png_bytes(width: int = 4, height: int = 4) -> bytes:
    """Build a valid tiny RGB PNG using stdlib zlib (no cv2 required to create)."""
    raw_scanlines = b"".join(b"\x00" + b"\x20\x40\x60" * width for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_scanlines))
        + _chunk(b"IEND", b"")
    )


_PNG_BYTES = _minimal_png_bytes()


def _write_frame(
    root: Path,
    cam: str,
    subdir: str | None,
    index: int,
    suffix: str = ".png",
) -> Path:
    folder = root / "raw" / cam if subdir is None else root / "raw" / cam / subdir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index:06d}{suffix}"
    if suffix == ".png":
        path.write_bytes(_PNG_BYTES)
    elif suffix == ".npy":
        np.save(path, np.zeros((4, 4), dtype=np.float32))
    else:
        path.write_bytes(b"bad")
    return path


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = mod.main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 2
    return rc, out.getvalue(), err.getvalue()


def _writer_reference_bytes(per_dir: int) -> bytes:
    """Bytes that python/data/raw_frames.write_raw_layout writes (independent of the tool)."""
    with tempfile.TemporaryDirectory() as ref_td:
        ref_root = Path(ref_td)
        ref_path = raw_frames.write_raw_layout(ref_root, per_dir)
        return Path(ref_path).read_bytes()


def _assert_raises_migration(fn, *args, match: str = "", **kwargs) -> str:
    try:
        fn(*args, **kwargs)
    except mod.MigrationError as exc:
        msg = str(exc)
        if match and match not in msg:
            raise AssertionError(f"expected {match!r} in error {msg!r}") from exc
        return msg
    raise AssertionError(f"expected MigrationError (match={match!r}) but succeeded")


def test_unambiguous_inference_write_and_raw_frames_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # per_dir = 10: bucket 000 has 0, 9; bucket 001 has 10, 19; bucket 002 has 20
        _write_frame(root, "main", "000", 0, ".png")
        _write_frame(root, "main", "000", 9, ".png")
        _write_frame(root, "main", "001", 10, ".png")
        _write_frame(root, "main", "001", 19, ".png")
        _write_frame(root, "main", "002", 20, ".png")
        _write_frame(root, "depth", "000", 0, ".npy")
        _write_frame(root, "depth", "001", 10, ".npy")

        # Confirm raw_frames refuses before migration
        try:
            raw_frames.check_raw_layout(root)
            raise AssertionError("expected RawLayoutError before migration")
        except raw_frames.RawLayoutError:
            pass

        # Dry-run infers 10 and writes nothing
        rc, out, err = _run_cli([str(root), "--dry-run"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "DRY-RUN" in out and "raw_frames_per_dir=10 (inferred)" in out, out
        assert "cameras=2" in out and "sharded_frames=7" in out, out
        assert not (root / mod.RAW_LAYOUT_FILE).exists()
        assert not list(root.glob(".*.tmp"))

        # Write atomically (verify fsync + replace) and verify with raw_frames.py
        with mock.patch("scripts.migrate_raw_layout.os.fsync", wraps=os.fsync) as fsync_mock:
            rc, out, err = _run_cli([str(root), "--write"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert fsync_mock.call_count == 1
        assert "WROTE" in out and "raw_frames_per_dir=10 (inferred)" in out, out
        assert "verified_samples=4" in out, out
        assert not list(root.glob(".*.tmp"))

        # Exact byte-for-byte schema match with raw_frames.write_raw_layout
        layout_file = root / mod.RAW_LAYOUT_FILE
        raw_bytes = layout_file.read_bytes()
        # Compare against the real writer, not the tool's own serializer.
        assert raw_bytes == _writer_reference_bytes(10), raw_bytes
        assert b"\n" not in raw_bytes
        parsed = json.loads(raw_bytes.decode("utf-8"))
        assert parsed == {
            "kind": "gvd_raw_layout",
            "raw_frames_per_dir": 10,
            "path": "raw/<cam>/<index // raw_frames_per_dir as 3 digits>/<index>.<png|npy>",
        }

        assert raw_frames.check_raw_layout(root) == 10
        assert raw_frames.read_raw_frames_per_dir(root) == 10
        imgs = raw_frames.list_raw_images(root)
        assert len(imgs) == 7
        for idx in (0, 9, 10, 19, 20):
            img = raw_frames.load_raw_camera(root, "main", idx)
            assert img is not None and img.shape == (4, 4, 3)
        d0 = raw_frames.load_raw_camera(root, "depth", 10)
        assert d0 is not None and d0.shape == (4, 4)


def test_clip015_shaped_bucket0_ambiguous_refused_then_explicit_succeeds() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Mirrors clip015: only bucket 000 with 8 cameras, indices up to 205
        for cam in ("main", "narrow", "wide"):
            for idx in (0, 1, 205):
                _write_frame(root, cam, "000", idx, ".png")
        for cam in ("pillarL", "pillarR", "rear", "repeatL", "repeatR"):
            _write_frame(root, cam, "000", 1, ".png")

        # Inference MUST refuse (valid range is >= 206)
        rc, out, err = _run_cli([str(root)])
        assert rc == mod.EXIT_REFUSED, (rc, out, err)
        assert "ambiguous frames_per_dir" in err and ">= 206" in err, err
        assert not (root / mod.RAW_LAYOUT_FILE).exists()

        # Explicit --frames-per-dir 205 must be refused (frame 205 -> bucket 001 != 000)
        rc, out, err = _run_cli([str(root), "--frames-per-dir", "205", "--dry-run"])
        assert rc == mod.EXIT_REFUSED, (rc, out, err)
        assert "belongs in 001/" in err, err

        # Explicit --frames-per-dir 10000 succeeds
        rc, out, err = _run_cli([str(root), "--frames-per-dir", "10000", "--write"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "raw_frames_per_dir=10000 (explicit)" in out, out
        assert "cameras=8" in out and "sharded_frames=14" in out, out
        assert raw_frames.check_raw_layout(root) == 10000
        assert len(raw_frames.list_raw_images(root)) == 14


def test_sparse_gap_ambiguous_range_and_exact_boundary() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # bucket 000 max=99 (lo >= 100), bucket 001 min=105 (hi <= 105), max=199 (lo >= 100)
        _write_frame(root, "main", "000", 99, ".png")
        _write_frame(root, "main", "001", 105, ".png")
        _write_frame(root, "main", "001", 199, ".png")

        msg = _assert_raises_migration(mod.inspect_recording, root, match="[100, 105]")
        assert "ambiguous frames_per_dir" in msg

        # Explicit 100 and 105 both valid; 99 and 106 invalid
        info100 = mod.inspect_recording(root, frames_per_dir=100)
        assert info100.frames_per_dir == 100 and not info100.inferred
        info105 = mod.inspect_recording(root, frames_per_dir=105)
        assert info105.frames_per_dir == 105
        _assert_raises_migration(mod.inspect_recording, root, frames_per_dir=99, match="belongs in 001/")
        _assert_raises_migration(mod.inspect_recording, root, frames_per_dir=106, match="belongs in 000/")

    # Boundary frames_per_dir == 1 (positive integer lower bound)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 0, ".png")
        _write_frame(root, "main", "001", 1, ".png")
        info = mod.inspect_recording(root, frames_per_dir=1)
        assert info.frames_per_dir == 1 and not info.inferred
        assert mod.validate_frames_per_dir(1) == 1


def test_overwrite_protection_and_force_and_dry_run_notes() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        layout = root / mod.RAW_LAYOUT_FILE
        original = b'{"kind":"gvd_raw_layout","raw_frames_per_dir":999}'
        layout.write_bytes(original)

        # Dry-run without --force reports existing and warns write will refuse
        rc, out, err = _run_cli([str(root), "--dry-run"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "already exists (existing=999)" in out and "will refuse without --force" in out, out
        assert layout.read_bytes() == original

        # Dry-run with --force reports would overwrite and still does not touch file
        rc, out, err = _run_cli([str(root), "--dry-run", "--force"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "already exists (existing=999)" in out and "would overwrite (--force set)" in out, out
        assert layout.read_bytes() == original

        # Write without --force refuses and preserves original bytes
        rc, out, err = _run_cli([str(root), "--write"])
        assert rc == mod.EXIT_REFUSED, (rc, out, err)
        assert "already exists" in err and "--force" in err, err
        assert layout.read_bytes() == original

        # Corrupt existing raw_layout.json: still refused without --force, existing=None
        layout.write_bytes(b"not-json")
        rc, out, err = _run_cli([str(root), "--write"])
        assert rc == mod.EXIT_REFUSED
        assert "existing=None" in err or "raw_frames_per_dir=None" in err
        assert layout.read_bytes() == b"not-json"

        # Invalid values (bool / zero) vs boundary valid value (1) in existing raw_layout.json
        layout.write_bytes(b'{"raw_frames_per_dir": true}')
        info = mod.inspect_recording(root)
        assert info.layout_exists and info.existing_per_dir is None
        layout.write_bytes(b'{"raw_frames_per_dir": 0}')
        info = mod.inspect_recording(root)
        assert info.layout_exists and info.existing_per_dir is None
        layout.write_bytes(b'{"raw_frames_per_dir": 1}')
        info = mod.inspect_recording(root)
        assert info.layout_exists and info.existing_per_dir == 1

        # Write with --force atomically replaces it
        rc, out, err = _run_cli([str(root), "--write", "--force"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert raw_frames.check_raw_layout(root) == 5
        assert layout.read_bytes() == _writer_reference_bytes(5), layout.read_bytes()


def test_mutually_exclusive_flags_and_invalid_frames_per_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 0, ".png")

        # --dry-run and --write together must be rejected by argparse (exit 2)
        rc, out, err = _run_cli([str(root), "--dry-run", "--write"])
        assert rc == 2 and "not allowed with argument" in err, (rc, out, err)

        # Invalid --frames-per-dir values
        for bad in (0, -1, True, False, "10", 1.5):
            _assert_raises_migration(mod.validate_frames_per_dir, bad, match="positive integer")
        rc, out, err = _run_cli([str(root), "--frames-per-dir", "0"])
        assert rc == mod.EXIT_REFUSED and "positive integer" in err, (rc, out, err)
        rc, out, err = _run_cli([str(root), "--frames-per-dir", "-5"])
        assert rc == mod.EXIT_REFUSED and "positive integer" in err, (rc, out, err)


def test_corrupt_and_malformed_layouts_refused() -> None:
    # 1. Missing root directory
    _assert_raises_migration(mod.inspect_recording, Path("/nonexistent/gvd_migrate_root_xyz"), match="not found")

    # 2. Missing raw/ directory
    with tempfile.TemporaryDirectory() as td:
        _assert_raises_migration(mod.inspect_recording, Path(td), match="missing raw/")

    # 3. Empty raw/ directory
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "raw").mkdir()
        _assert_raises_migration(mod.inspect_recording, root, match="no camera directories")

    # 4. Non-directory file directly under raw/
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "raw").mkdir()
        (root / "raw" / "stray.txt").write_text("x", encoding="utf-8")
        _assert_raises_migration(mod.inspect_recording, root, match="unexpected non-directory under raw/")

    # 5. Flat-only recording (no numbered subfolders) -> refused
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", None, 0, ".png")
        _assert_raises_migration(mod.inspect_recording, root, match="no numbered subfolders")

    # 6. Stray non-frame file directly under raw/<cam>/
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 0, ".png")
        (root / "raw" / "main" / "notes.txt").write_text("x", encoding="utf-8")
        _assert_raises_migration(mod.inspect_recording, root, match="unexpected entry under raw/main/")

    # 7. Non-canonical subfolder names (incl. Unicode superscript digits where isdigit() is True but int() raises)
    for bad_sub in ("0", "00", "0000", "abc", "\u00b2\u00b2\u00b2"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_frame(root, "main", bad_sub, 0, ".png")
            _assert_raises_migration(mod.inspect_recording, root, match="non-canonical subfolder")

    # 8. Empty numbered subfolder
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "raw" / "main" / "000").mkdir(parents=True)
        _assert_raises_migration(mod.inspect_recording, root, match="empty numbered subfolder")

    # 9. Nested directory inside numbered subfolder
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "raw" / "main" / "000" / "nested").mkdir(parents=True)
        _assert_raises_migration(mod.inspect_recording, root, match="unexpected non-file")

    # 10. Bad frame filenames inside numbered subfolder (wrong ext, wrong padding, unicode superscript digits)
    for bad_name in ("000000.jpg", "0.png", "0000000.png", "abc.png", "\u00b2\u00b2\u00b2\u00b2\u00b2\u00b2.png"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "raw" / "main" / "000"
            sub.mkdir(parents=True)
            (sub / bad_name).write_bytes(_PNG_BYTES)
            _assert_raises_migration(mod.inspect_recording, root, match="unexpected frame file")

    # 11. Duplicate frame index in same camera (png + npy)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 1, ".png")
        _write_frame(root, "main", "000", 1, ".npy")
        _assert_raises_migration(mod.inspect_recording, root, match="duplicate frame index 000001")

    # 12. Inconsistent buckets (cross-camera mismatch: lo > hi)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 10, ".png")   # lo >= 11
        _write_frame(root, "wide", "001", 10, ".png")   # hi <= 10 -> lo=11 > hi=10
        _assert_raises_migration(mod.inspect_recording, root, match="inconsistent sharded layout")

    # 13. Bucket > 0 with index 0 (hi=0 < lo=1)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "001", 0, ".png")
        _assert_raises_migration(mod.inspect_recording, root, match="inconsistent sharded layout")

    # 14. Valid flat legacy frame alongside valid sharded frames is tolerated
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", None, 0, ".png")
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        info = mod.inspect_recording(root)
        assert info.frames_per_dir == 5 and info.sharded_count == 2


def test_atomic_write_cleanup_and_verify_rollback() -> None:
    # 1. Atomic write cleans up temp file when os.replace fails
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        target = root / mod.RAW_LAYOUT_FILE
        with mock.patch("scripts.migrate_raw_layout.os.replace", side_effect=OSError("disk full")):
            try:
                mod._atomic_write_bytes(target, b"{}")
                raise AssertionError("expected OSError")
            except OSError:
                pass
        assert not target.exists()
        assert not list(root.glob(".*.tmp"))

    # 2. Corrupt PNG fails raw_frames verification and rolls back newly written raw_layout.json
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sub0 = root / "raw" / "main" / "000"
        sub1 = root / "raw" / "main" / "001"
        sub0.mkdir(parents=True)
        sub1.mkdir(parents=True)
        (sub0 / "000004.png").write_bytes(b"not-a-valid-png")
        (sub1 / "000005.png").write_bytes(_PNG_BYTES)

        _assert_raises_migration(
            mod.migrate_recording, root, write=True, match="failed to decode"
        )
        assert not (root / mod.RAW_LAYOUT_FILE).exists()

        # When raw_layout.json already existed and --force fails verify, file is NOT unlinked
        (root / mod.RAW_LAYOUT_FILE).write_bytes(mod.layout_payload_bytes(5))
        _assert_raises_migration(
            mod.migrate_recording, root, write=True, force=True, match="failed to decode"
        )
        assert (root / mod.RAW_LAYOUT_FILE).exists()

    # 3. Verification catches check_raw_layout mismatch / RawLayoutError / candidate mismatch
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        p0 = _write_frame(root, "main", "000", 4, ".png")
        p1 = _write_frame(root, "main", "001", 5, ".png")
        info = mod.inspect_recording(root)
        # Missing raw_layout.json triggers RawLayoutError inside verify_with_raw_frames
        _assert_raises_migration(
            mod.verify_with_raw_frames, root, 5, info.sample_frames, match="raw_frames verification failed"
        )
        # Wrong stored per_dir triggers mismatch
        (root / mod.RAW_LAYOUT_FILE).write_bytes(mod.layout_payload_bytes(10))
        _assert_raises_migration(
            mod.verify_with_raw_frames, root, 5, info.sample_frames, match="verification mismatch"
        )
        # Candidate path mismatch when sample path points elsewhere
        (root / mod.RAW_LAYOUT_FILE).write_bytes(mod.layout_payload_bytes(5))
        bad_sample = (mod.ShardedFrame("main", 0, "000", 4, ".png", p1),)
        _assert_raises_migration(
            mod.verify_with_raw_frames, root, 5, bad_sample, match="candidate mismatch"
        )
        # Single-frame camera uses 1 sample (covers ordered[-1] == ordered[0])
        assert len(mod._select_sample_frames([mod.ShardedFrame("main", 0, "000", 4, ".png", p0)])) == 1


def test_compute_valid_range_tightening() -> None:
    # Verify both lo and hi tighten monotonically across multiple frames
    frames = [
        mod.ShardedFrame("main", 0, "000", 5, ".png", Path("a")),   # lo=6, hi=None
        mod.ShardedFrame("main", 0, "000", 9, ".png", Path("b")),   # lo=10, hi=None
        mod.ShardedFrame("main", 1, "001", 15, ".png", Path("c")),  # lo=10, hi=15
        mod.ShardedFrame("main", 1, "001", 12, ".png", Path("d")),  # lo=10, hi=12
        mod.ShardedFrame("main", 2, "002", 20, ".png", Path("e")),  # lo=10, hi=10
    ]
    assert mod.compute_valid_range(frames) == (10, 10)
    # 4-digit bucket (1000) is canonical: f"{1000:03d}" == "1000"
    assert mod._parse_canonical_subdir("1000") == 1000
    assert mod._parse_canonical_frame(Path("1000000.png")) == (1000000, ".png")


def test_writer_bytes_mode_and_mixed_flat_camera() -> None:
    # 1. Written sidecar is byte-identical to raw_frames.write_raw_layout (compact separators)
    #    and has the same POSIX mode as the writer's output.
    #    Mode is checked under umask 0o027 (-> 0o640) and umask 0o000 (-> 0o644, never 0o666:
    #    at 0o027 both 0o644 & ~mask and 0o666 & ~mask give 0o640, so only umask 0 sees it).
    mode_umasks = (0o027,) if os.name == "nt" else (0o027, 0o000)
    for mode_umask in mode_umasks:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "clip"
            _write_frame(root, "main", "000", 4, ".png")
            _write_frame(root, "main", "001", 5, ".png")
            old_umask = os.umask(mode_umask)
            try:
                rc, out, err = _run_cli([str(root), "--write"])
                assert rc == mod.EXIT_OK, (rc, out, err)
                ref_root = Path(td) / "ref"
                ref_root.mkdir()
                ref_path = Path(raw_frames.write_raw_layout(ref_root, 5))
                written = root / mod.RAW_LAYOUT_FILE
                assert written.read_bytes() == ref_path.read_bytes(), written.read_bytes()
                assert b'"kind":"gvd_raw_layout"' in written.read_bytes()
                if os.name != "nt":
                    got_mode = stat.S_IMODE(written.stat().st_mode)
                    ref_mode = stat.S_IMODE(ref_path.stat().st_mode)
                    assert got_mode == ref_mode == (0o644 & ~mode_umask), (
                        oct(mode_umask),
                        oct(got_mode),
                        oct(ref_mode),
                    )
                    if mode_umask == 0o000:
                        assert got_mode == 0o644, oct(got_mode)
            finally:
                os.umask(old_umask)
            assert not list(root.glob(".*.tmp"))

    # 2. Mixed recording: sharded 'main' + flat-only 'wide' -> cameras counts sharded cams only
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        _write_frame(root, "wide", None, 0, ".png")
        _write_frame(root, "wide", None, 1, ".png")
        info = mod.inspect_recording(root)
        assert info.cameras == ("main",), info.cameras
        assert info.sharded_count == 2, info.sharded_count
        rc, out, err = _run_cli([str(root), "--dry-run"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "cameras=1 " in out and "cameras=2" not in out, out
        assert "sharded_frames=2" in out, out
        rc, out, err = _run_cli([str(root), "--write"])
        assert rc == mod.EXIT_OK, (rc, out, err)
        assert "WROTE" in out and "cameras=1 " in out and "cameras=2" not in out, out


def _assert_cli_os_error(argv: list[str]) -> str:
    rc, out, err = _run_cli(argv)
    assert rc == mod.EXIT_REFUSED, (rc, out, err)
    assert err.startswith("ERROR: "), (rc, out, err)
    assert "Traceback" not in err, err
    return err


def test_os_errors_reported_as_error_exit_refused() -> None:
    # 1. raw_layout.json is a directory: --force --write hits IsADirectoryError on replace
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        (root / mod.RAW_LAYOUT_FILE).mkdir()
        err = _assert_cli_os_error([str(root), "--write", "--force"])
        assert "IsADirectoryError" in err or "directory" in err.lower(), err
        assert (root / mod.RAW_LAYOUT_FILE).is_dir()
        assert not list(root.glob(".*.tmp"))

    posix_nonroot = os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0
    if not posix_nonroot:
        return

    # 2. Read-only recording root on --write -> PermissionError
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "clip"
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        os.chmod(root, 0o555)
        try:
            err = _assert_cli_os_error([str(root), "--write"])
            assert "PermissionError" in err, err
            assert not (root / mod.RAW_LAYOUT_FILE).exists()
            assert not list(root.glob(".*.tmp"))
        finally:
            os.chmod(root, 0o755)

    # 3. Unreadable numbered bucket dir -> PermissionError
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_frame(root, "main", "000", 4, ".png")
        _write_frame(root, "main", "001", 5, ".png")
        bucket = root / "raw" / "main" / "001"
        os.chmod(bucket, 0o000)
        try:
            err = _assert_cli_os_error([str(root)])
            assert "PermissionError" in err, err
            assert not (root / mod.RAW_LAYOUT_FILE).exists()
        finally:
            os.chmod(bucket, 0o755)


ALL_TESTS = [
    test_unambiguous_inference_write_and_raw_frames_roundtrip,
    test_clip015_shaped_bucket0_ambiguous_refused_then_explicit_succeeds,
    test_sparse_gap_ambiguous_range_and_exact_boundary,
    test_overwrite_protection_and_force_and_dry_run_notes,
    test_mutually_exclusive_flags_and_invalid_frames_per_dir,
    test_corrupt_and_malformed_layouts_refused,
    test_atomic_write_cleanup_and_verify_rollback,
    test_compute_valid_range_tightening,
    test_writer_bytes_mode_and_mixed_flat_camera,
    test_os_errors_reported_as_error_exit_refused,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
    print(f"test_migrate_raw_layout: {len(ALL_TESTS)}/{len(ALL_TESTS)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
