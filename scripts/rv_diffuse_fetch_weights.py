#!/usr/bin/env python3
"""Fetch pinned pretrained weights for gvd.rv_diffuse with a disk guard, hash refusal and an offline SKIP path.

Reads the same manifest as scripts/rv_diffuse_fetch.py (gvd/rv_diffuse/checkpoints.json): every source is an HF repo at an exact
40-char commit, every file has size + sha256. Files go to <cache>/<name>/<base revision>/<subdir>/<file> (cache OUTSIDE the repo,
$GVD_RV_DIFFUSE_WEIGHTS or /workspace/gvd-data/rv_diffuse/weights). Weights are never committed.

Differences to rv_diffuse_fetch.py:
  * disk guard: abort (exit 3) before any download if free space after the download would be < --min-free-gb (default 3 GiB);
  * a file that fails its size/sha256 is refused (exit 2), its .part removed, nothing is left under the final name;
  * offline (no route to huggingface.co, or GVD_OFFLINE=1): prints SKIP and exits 0 without downloading; files already present
    and verified need no network at all;
  * --dry-run prints the plan (files, bytes to fetch, free space) and changes nothing.

    python scripts/rv_diffuse_fetch_weights.py [--name sdxs-512-dreamshaper] [--dest DIR] [--min-free-gb 3] [--dry-run] [--verify-only]
Exit codes: 0 ok / skipped offline, 1 verify problems, 2 hash mismatch or bad arguments, 3 not enough disk.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import socket
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gvd.rv_diffuse.weights import CHUNK, checkpoint_dir, iter_files, load_manifest, sha256_file, verify  # noqa: E402

HF = "https://huggingface.co"
GIB = 1 << 30
OFFLINE_ENV = "GVD_OFFLINE"


class HashMismatch(Exception):
    """Downloaded bytes do not match the pinned size/sha256; the file was discarded."""


class SpaceError(Exception):
    """Not enough free disk (free - needed < floor); nothing was downloaded."""


@dataclass
class Item:
    repo: str
    fname: str
    url: str
    path: Path
    size: int
    sha256: str
    present: bool


def network_up(base_url: str = HF) -> bool:
    if os.environ.get(OFFLINE_ENV) == "1":
        return False
    if base_url.startswith("file:"):
        return True
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=3):
            return True
    except OSError:
        return False


def plan_downloads(name: str, dest, manifest: dict | None = None, base_url: str = HF) -> list[Item]:
    manifest = manifest or load_manifest()
    items = []
    for src, fname, meta, p in iter_files(name, dest, manifest):
        present = p.is_file() and p.stat().st_size == meta["size"] and sha256_file(p) == meta["sha256"]
        url = f"{base_url}/{src['repo']}/resolve/{src['revision']}/{fname}"
        items.append(Item(src["repo"], fname, url, p, int(meta["size"]), meta["sha256"], present))
    return items


def _free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def check_space(items: list[Item], dest, min_free_bytes: int = 3 * GIB, free_fn=None) -> None:
    """Raise SpaceError unless (free - bytes still to fetch) >= min_free_bytes. Present files cost nothing."""
    need = sum(i.size for i in items if not i.present)
    if need == 0:
        return
    free = (free_fn or _free_bytes)(dest)
    if free - need < min_free_bytes:
        raise SpaceError(f"free {free / GIB:.2f} GiB - need {need / GIB:.2f} GiB = {(free - need) / GIB:.2f} GiB < floor {min_free_bytes / GIB:.2f} GiB")


def download_file(url: str, out: Path, sha256: str, size: int, opener=None, timeout: int = 60) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    h = hashlib.sha256()
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": "gvd-rv-diffuse-fetch-weights"})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout) as resp, open(part, "wb") as fh:
            for block in iter(lambda: resp.read(CHUNK), b""):
                fh.write(block)
                h.update(block)
                n += len(block)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    if h.hexdigest() != sha256 or n != size:
        part.unlink(missing_ok=True)
        raise HashMismatch(f"{url}: got {n} bytes sha256 {h.hexdigest()[:16]}..., pinned {size} bytes sha256 {sha256[:16]}...")
    os.replace(part, out)


def fetch(name: str, dest=None, manifest: dict | None = None, base_url: str = HF, min_free_gb: float = 3.0, dry_run: bool = False,
          free_fn=None, opener_log: list | None = None) -> str:
    """Returns 'ok', 'skip-offline' or 'dry-run'. Raises HashMismatch / SpaceError / ValueError (cache inside repo)."""
    manifest = manifest or load_manifest()
    base = checkpoint_dir(name, dest, manifest)  # ValueError if inside the repo
    items = plan_downloads(name, dest, manifest, base_url)
    missing = [i for i in items if not i.present]
    if missing:
        if not network_up(base_url):
            print(f"SKIP: offline, {len(missing)} of {len(items)} files of {name} missing or unverified; nothing downloaded", flush=True)
            return "skip-offline"
        check_space(items, base, int(min_free_gb * GIB), free_fn)
        if dry_run:
            need = sum(i.size for i in missing)
            print(f"dry-run: would fetch {len(missing)} files, {need / 1e6:.1f} MB into {base}")
            return "dry-run"
        for i in missing:
            print(f"get  {i.repo}/{i.fname} ({i.size / 1e6:.1f} MB)", flush=True)
            if opener_log is not None:
                opener_log.append(i.url)
            download_file(i.url, i.path, i.sha256, i.size)
    elif dry_run:
        print(f"dry-run: all {len(items)} files present and verified in {base}")
    lines = []
    for src in manifest["checkpoints"][name]["sources"]:
        lines += [f"{src['repo']}@{src['revision']}", f"  license: {src['license']}  {src['license_url']}", f"  source: {src['source_url']}"]
    if not dry_run and base.is_dir():
        (base / "GVD_LICENSE_NOTE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch a pinned, sha256-verified rv_diffuse checkpoint (disk guard, offline SKIP).")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dest", default=None, help="cache root outside the repo")
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args(argv)
    manifest = load_manifest()
    name = a.name or manifest["default"]
    if name not in manifest["checkpoints"]:
        print(f"unknown checkpoint {name}", file=sys.stderr)
        return 2
    for src in manifest["checkpoints"][name]["sources"]:
        print(f"{name}: {src['repo']}@{src['revision']}  license: {src['license']} ({src['license_url']})  source: {src['source_url']}")
    try:
        if a.verify_only:
            problems = verify(name, a.dest, manifest)
            print("verified" if not problems else "PROBLEMS: " + ", ".join(problems))
            return 0 if not problems else 1
        st = fetch(name, a.dest, manifest, min_free_gb=a.min_free_gb, dry_run=a.dry_run)
    except ValueError as e:
        print(f"rv_diffuse_fetch_weights: {e}", file=sys.stderr)
        return 2
    except HashMismatch as e:
        print(f"rv_diffuse_fetch_weights: REFUSED, {e}", file=sys.stderr)
        return 2
    except SpaceError as e:
        print(f"rv_diffuse_fetch_weights: ABORT, {e}", file=sys.stderr)
        return 3
    print(f"status: {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
