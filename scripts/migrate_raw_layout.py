#!/usr/bin/env python3
"""Migrate legacy sharded raw/ recordings missing raw_layout.json (sweep bug B1).

Usage:
    python scripts/migrate_raw_layout.py <recording_root> [--frames-per-dir N] [--dry-run | --write] [--force]

Defaults to dry-run (read-only). Refuses ambiguous or inconsistent shard layouts
instead of guessing a folder size. Writes raw_layout.json atomically and verifies
that python/data/raw_frames.py loads the migrated recording cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RAW_LAYOUT_FILE = "raw_layout.json"
ALLOWED_SUFFIXES = (".png", ".npy")
LAYOUT_KIND = "gvd_raw_layout"
LAYOUT_PATH_SPEC = "raw/<cam>/<index // raw_frames_per_dir as 3 digits>/<index>.<png|npy>"
EXIT_OK = 0
EXIT_REFUSED = 2


class MigrationError(RuntimeError):
    """Raised when a recording cannot be safely or unambiguously migrated."""


@dataclass(frozen=True)
class ShardedFrame:
    cam: str
    bucket: int
    subdir: str
    index: int
    suffix: str
    path: Path


@dataclass(frozen=True)
class LayoutInspection:
    root: Path
    frames_per_dir: int
    inferred: bool
    cameras: tuple[str, ...]
    sharded_count: int
    buckets: tuple[int, ...]
    layout_exists: bool
    existing_per_dir: int | None
    sample_frames: tuple[ShardedFrame, ...]


def validate_frames_per_dir(value: object) -> int:
    """Validate that frames_per_dir is a positive integer (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MigrationError(f"frames_per_dir must be a positive integer, got {value!r}")
    return int(value)


def _parse_canonical_subdir(name: str) -> int | None:
    if not (name.isascii() and name.isdigit()):
        return None
    bucket = int(name)
    if name != f"{bucket:03d}":
        return None
    return bucket


def _parse_canonical_frame(path: Path) -> tuple[int, str] | None:
    if path.suffix not in ALLOWED_SUFFIXES:
        return None
    stem = path.stem
    if not (stem.isascii() and stem.isdigit()):
        return None
    index = int(stem)
    if stem != f"{index:06d}":
        return None
    return index, path.suffix


def scan_sharded_frames(root: Path) -> tuple[tuple[str, ...], list[ShardedFrame]]:
    """Scan raw/<cam>/<NNN>/<NNNNNN>.<png|npy> and reject malformed layouts."""
    if not root.is_dir():
        raise MigrationError(f"recording directory not found: {root}")
    raw = root / "raw"
    if not raw.is_dir():
        raise MigrationError(f"missing raw/ directory under {root}")

    raw_entries = sorted(raw.iterdir(), key=lambda p: p.name)
    if not raw_entries:
        raise MigrationError(f"no camera directories found under {raw}")

    cameras: list[str] = []
    frames: list[ShardedFrame] = []
    for cam_dir in raw_entries:
        if not cam_dir.is_dir():
            raise MigrationError(f"unexpected non-directory under raw/: {cam_dir.name}")
        seen_indices: set[int] = set()
        cam_has_shards = False
        for entry in sorted(cam_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                if _parse_canonical_frame(entry) is None:
                    raise MigrationError(
                        f"unexpected entry under raw/{cam_dir.name}/: {entry.name}"
                    )
                continue
            bucket = _parse_canonical_subdir(entry.name)
            if bucket is None:
                raise MigrationError(
                    f"non-canonical subfolder under raw/{cam_dir.name}/: {entry.name!r}"
                )
            children = sorted(entry.iterdir(), key=lambda p: p.name)
            if not children:
                raise MigrationError(
                    f"empty numbered subfolder: raw/{cam_dir.name}/{entry.name}/"
                )
            cam_has_shards = True
            for child in children:
                if not child.is_file():
                    raise MigrationError(
                        f"unexpected non-file in raw/{cam_dir.name}/{entry.name}/: {child.name}"
                    )
                parsed = _parse_canonical_frame(child)
                if parsed is None:
                    raise MigrationError(
                        f"unexpected frame file in raw/{cam_dir.name}/{entry.name}/: {child.name}"
                    )
                index, suffix = parsed
                if index in seen_indices:
                    raise MigrationError(
                        f"duplicate frame index {index:06d} under raw/{cam_dir.name}/"
                    )
                seen_indices.add(index)
                frames.append(
                    ShardedFrame(
                        cam=cam_dir.name,
                        bucket=bucket,
                        subdir=entry.name,
                        index=index,
                        suffix=suffix,
                        path=child,
                    )
                )
        if cam_has_shards:
            cameras.append(cam_dir.name)

    if not frames:
        raise MigrationError(f"no numbered subfolders with sharded frames found under {raw}")
    return tuple(cameras), frames


def compute_valid_range(frames: list[ShardedFrame]) -> tuple[int, int | None]:
    """Return exact integer interval [lo, hi] of valid frames_per_dir values.

    hi is None when no bucket > 0 is present (unbounded above).
    If hi is not None and lo > hi, no positive integer satisfies all frames.
    """
    lo = 1
    hi: int | None = None
    for frame in frames:
        frame_lo = (frame.index // (frame.bucket + 1)) + 1
        if frame_lo > lo:
            lo = frame_lo
        if frame.bucket > 0:
            frame_hi = frame.index // frame.bucket
            if hi is None or frame_hi < hi:
                hi = frame_hi
    return lo, hi


def _read_existing_per_dir(layout_file: Path) -> int | None:
    try:
        data = json.loads(layout_file.read_text(encoding="utf-8"))
        val = data.get("raw_frames_per_dir")
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        return None
    return int(val)


def _select_sample_frames(frames: list[ShardedFrame]) -> tuple[ShardedFrame, ...]:
    by_cam: dict[str, list[ShardedFrame]] = {}
    for frame in frames:
        by_cam.setdefault(frame.cam, []).append(frame)
    samples: list[ShardedFrame] = []
    for cam in sorted(by_cam):
        ordered = sorted(by_cam[cam], key=lambda f: (f.bucket, f.index))
        samples.append(ordered[0])
        if ordered[-1] != ordered[0]:
            samples.append(ordered[-1])
    return tuple(samples)


def inspect_recording(
    root: Path | str,
    frames_per_dir: int | None = None,
) -> LayoutInspection:
    """Inspect a recording and infer or verify raw_frames_per_dir strictly."""
    root_path = Path(root)
    cameras, frames = scan_sharded_frames(root_path)
    lo, hi = compute_valid_range(frames)

    if frames_per_dir is not None:
        per_dir = validate_frames_per_dir(frames_per_dir)
        for frame in frames:
            expected_bucket = frame.index // per_dir
            if frame.bucket != expected_bucket:
                expected_sub = f"{expected_bucket:03d}"
                raise MigrationError(
                    f"frame raw/{frame.cam}/{frame.subdir}/{frame.path.name} belongs in "
                    f"{expected_sub}/ for frames_per_dir={per_dir}, not {frame.subdir}/"
                )
        inferred = False
    else:
        if hi is not None and lo > hi:
            raise MigrationError(
                f"inconsistent sharded layout under {root_path / 'raw'}: "
                f"no frames_per_dir satisfies all buckets (required >= {lo} and <= {hi})"
            )
        if hi is None:
            raise MigrationError(
                f"ambiguous frames_per_dir under {root_path / 'raw'}: "
                f"valid range is >= {lo} (only bucket 000 present); "
                "pass --frames-per-dir explicitly"
            )
        if lo < hi:
            raise MigrationError(
                f"ambiguous frames_per_dir under {root_path / 'raw'}: "
                f"valid range is [{lo}, {hi}]; pass --frames-per-dir explicitly"
            )
        per_dir = lo
        inferred = True

    layout_file = root_path / RAW_LAYOUT_FILE
    layout_exists = layout_file.exists()
    existing_per_dir = _read_existing_per_dir(layout_file) if layout_exists else None
    buckets = tuple(sorted({f.bucket for f in frames}))
    return LayoutInspection(
        root=root_path,
        frames_per_dir=per_dir,
        inferred=inferred,
        cameras=cameras,
        sharded_count=len(frames),
        buckets=buckets,
        layout_exists=layout_exists,
        existing_per_dir=existing_per_dir,
        sample_frames=_select_sample_frames(frames),
    )


def layout_payload_bytes(per_dir: int) -> bytes:
    """Serialize raw_layout.json matching python/data/raw_frames.py byte-for-byte."""
    size = validate_frames_per_dir(per_dir)
    payload = {
        "kind": LAYOUT_KIND,
        "raw_frames_per_dir": size,
        "path": LAYOUT_PATH_SPEC,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            # Match binary_io.write_atomic, which creates with mode 0o644 & ~umask
            # (NamedTemporaryFile would otherwise leave the sidecar at 0o600).
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(tmp_path, 0o644 & ~mask)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def verify_with_raw_frames(
    root: Path,
    expected_per_dir: int,
    sample_frames: tuple[ShardedFrame, ...],
) -> int:
    """Verify the migrated recording loads cleanly via python/data/raw_frames.py."""
    from python.data.raw_frames import (
        RawLayoutError,
        check_raw_layout,
        list_raw_images,
        load_raw_camera,
        raw_frame_candidates,
    )

    try:
        checked = check_raw_layout(root)
        list_raw_images(root)
    except RawLayoutError as exc:
        raise MigrationError(f"raw_frames verification failed: {exc}") from exc

    if checked != expected_per_dir:
        raise MigrationError(
            f"raw_frames verification mismatch: expected {expected_per_dir}, got {checked!r}"
        )

    raw_dir = root / "raw"
    for frame in sample_frames:
        cands = raw_frame_candidates(raw_dir, frame.cam, frame.index, frame.suffix)
        if cands[0] != frame.path:
            raise MigrationError(
                f"raw_frames candidate mismatch for {frame.path}: got {cands[0]}"
            )
        image = load_raw_camera(root, frame.cam, frame.index)
        if image is None:
            raise MigrationError(
                f"raw_frames.load_raw_camera failed to decode {frame.path}"
            )
    return len(sample_frames)


def migrate_recording(
    root: Path | str,
    *,
    frames_per_dir: int | None = None,
    write: bool = False,
    force: bool = False,
) -> tuple[LayoutInspection, int]:
    """Inspect and optionally write + verify raw_layout.json for a recording."""
    info = inspect_recording(root, frames_per_dir=frames_per_dir)
    if not write:
        return info, 0

    target = info.root / RAW_LAYOUT_FILE
    if info.layout_exists and not force:
        raise MigrationError(
            f"{target} already exists (raw_frames_per_dir={info.existing_per_dir!r}); "
            "pass --force to overwrite"
        )

    payload = layout_payload_bytes(info.frames_per_dir)
    _atomic_write_bytes(target, payload)
    try:
        verified = verify_with_raw_frames(info.root, info.frames_per_dir, info.sample_frames)
    except Exception:
        if not info.layout_exists:
            try:
                target.unlink()
            except OSError:
                pass
        raise
    return info, verified


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Infer or verify raw_frames_per_dir and write raw_layout.json for legacy sharded recordings."
    )
    parser.add_argument("root", type=Path, help="Recording root directory containing raw/.")
    parser.add_argument(
        "--frames-per-dir",
        type=int,
        default=None,
        help="Explicit positive integer frames per subfolder; verified against every sharded frame.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report without writing raw_layout.json (default).",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Atomically write raw_layout.json and verify with python/data/raw_frames.py.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing raw_layout.json when --write is set.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        info, verified = migrate_recording(
            args.root,
            frames_per_dir=args.frames_per_dir,
            write=bool(args.write),
            force=bool(args.force),
        )
    except MigrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as exc:
        # e.g. read-only root, unreadable bucket dir, raw_layout.json is a directory
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    source = "inferred" if info.inferred else "explicit"
    if args.write:
        print(
            f"WROTE {info.root / RAW_LAYOUT_FILE} "
            f"raw_frames_per_dir={info.frames_per_dir} ({source}) "
            f"cameras={len(info.cameras)} sharded_frames={info.sharded_count} "
            f"verified_samples={verified}"
        )
    else:
        print(
            f"DRY-RUN {info.root / RAW_LAYOUT_FILE} "
            f"raw_frames_per_dir={info.frames_per_dir} ({source}) "
            f"cameras={len(info.cameras)} sharded_frames={info.sharded_count}"
        )
        if info.layout_exists:
            if args.force:
                print(
                    f"NOTE: {RAW_LAYOUT_FILE} already exists "
                    f"(existing={info.existing_per_dir!r}); --write would overwrite (--force set)"
                )
            else:
                print(
                    f"NOTE: {RAW_LAYOUT_FILE} already exists "
                    f"(existing={info.existing_per_dir!r}); --write will refuse without --force"
                )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
