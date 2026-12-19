#!/usr/bin/env python3
"""Guard: GVD ships exactly one requirements file.

(a) The repo root holds only `requirements.txt` among `requirements*.txt`.
(b) No tracked file outside `docs/` names an old per-feature requirements file.
(c) `foxglove-sdk>=0.8` is listed and active in `requirements.txt`.

Offline, no BeamNG, no network.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Built by joining so this file never contains the literal it searches for.
OLD_PREFIX = "requirements" + "-"
FOXGLOVE_LINE = "foxglove-sdk>=0.8"


def _tracked_files() -> list[str]:
    """Repo-relative tracked paths (`git ls-files`), else a walk of the tree (e.g. an extracted zip)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"],
            capture_output=True,
            check=True,
            timeout=60,
        ).stdout
        names = [name for name in out.decode("utf-8", errors="replace").split("\0") if name]
        if names:
            return names
    except (OSError, subprocess.SubprocessError):
        pass
    skip = {".git", "__pycache__", ".venv", "venv", "node_modules", "build"}
    names = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in skip for part in rel.parts):
            continue
        if path.is_file():
            names.append(rel.as_posix())
    return names


def check_root_has_single_requirements_file() -> None:
    found = sorted(p.name for p in ROOT.glob("requirements*.txt") if p.is_file())
    assert found == ["requirements.txt"], f"repo root requirements*.txt: {found}"


def check_no_old_requirements_refs() -> None:
    names = _tracked_files()
    assert "requirements.txt" in names and "play_gvd.bat" in names, len(names)
    needle = OLD_PREFIX.encode("ascii")
    hits: list[str] = []
    for name in names:
        if name.startswith("docs/"):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        if needle in data.lower():
            for lineno, line in enumerate(data.splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{name}:{lineno}")
    assert not hits, f"stale per-feature requirements references outside docs/: {hits}"


def check_foxglove_active() -> None:
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    active = [ln.split("#", 1)[0].strip() for ln in reqs.splitlines()]
    assert FOXGLOVE_LINE in active, f"{FOXGLOVE_LINE} missing or commented out in requirements.txt: {active}"


def main() -> None:
    check_root_has_single_requirements_file()
    check_no_old_requirements_refs()
    check_foxglove_active()
    print("test_requirements_single: OK")


if __name__ == "__main__":
    sys.exit(main())
