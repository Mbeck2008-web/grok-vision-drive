#!/usr/bin/env python3
"""Fetch a pinned pretrained checkpoint for gvd.rv_diffuse (Reality View smoother).

Reads gvd/rv_diffuse/checkpoints.json: each checkpoint lists one or more sources, each an HF repo
at an exact 40-char commit (revision) with its license, license URL, source URL, and every file
with its size and sha256. Files are downloaded from
https://huggingface.co/<repo>/resolve/<revision>/<file> into

    <cache>/<name>/<base revision>/<source subdir>/<file>

where <cache> is --dest, else $GVD_RV_DIFFUSE_WEIGHTS, else /workspace/gvd-data/rv_diffuse/weights.
The cache must be OUTSIDE the repo (weights are never committed). A file that already exists
with the right sha256 is not downloaded again; a mismatch is an error (the .part is removed).

Only the standard library is used, so this runs without diffusers/transformers installed.

    python scripts/rv_diffuse_fetch.py [--name sd-turbo] [--dest DIR] [--verify-only]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gvd.rv_diffuse.weights import (  # noqa: E402  (standard library only)
    CHUNK,
    checkpoint_dir,
    iter_files,
    load_manifest,
    sha256_file,
    verify,
)


def _download(url: str, out: Path, want_sha: str, want_size: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "gvd-rv-diffuse-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as fh:
        for block in iter(lambda: resp.read(CHUNK), b""):
            fh.write(block)
            h.update(block)
    if h.hexdigest() != want_sha or part.stat().st_size != want_size:
        part.unlink(missing_ok=True)
        raise SystemExit(f"rv_diffuse_fetch: checksum mismatch for {url}")
    os.replace(part, out)


def fetch(name: str, dest: str | None = None) -> Path:
    manifest = load_manifest()
    ck = manifest["checkpoints"][name]
    try:
        base = checkpoint_dir(name, dest, manifest)
        files = list(iter_files(name, dest, manifest))
    except ValueError as exc:
        raise SystemExit(f"rv_diffuse_fetch: {exc}")
    for src, fname, meta, p in files:
        if p.is_file() and p.stat().st_size == meta["size"] and sha256_file(p) == meta["sha256"]:
            print(f"ok   {src['repo']}/{fname}")
            continue
        url = f"https://huggingface.co/{src['repo']}/resolve/{src['revision']}/{fname}"
        print(f"get  {src['repo']}/{fname} ({meta['size'] / 1e6:.1f} MB)", flush=True)
        _download(url, p, meta["sha256"], meta["size"])
    lines = []
    for src in ck["sources"]:
        lines += [f"{src['repo']}@{src['revision']}", f"  license: {src['license']}  {src['license_url']}",
                  f"  {src.get('license_note', '')}"]
    (base / "GVD_LICENSE_NOTE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch a pinned, sha256-verified rv_diffuse checkpoint.")
    ap.add_argument("--name", default=None, help="checkpoint name in checkpoints.json (default: its 'default')")
    ap.add_argument("--dest", default=None, help="cache root outside the repo")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    manifest = load_manifest()
    name = args.name or manifest["default"]
    ck = manifest["checkpoints"][name]
    for src in ck["sources"]:
        print(f"{name}: {src['repo']}@{src['revision']}  license: {src['license']} ({src['license_url']})")
    if args.verify_only:
        try:
            problems = verify(name, args.dest, manifest)
        except ValueError as exc:
            raise SystemExit(f"rv_diffuse_fetch: {exc}")
        print("verified" if not problems else "PROBLEMS: " + ", ".join(problems))
        return 0 if not problems else 1
    base = fetch(name, args.dest)
    total = sum(m["size"] for src in ck["sources"] for m in src["files"].values())
    print(f"done: {base} ({total / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
