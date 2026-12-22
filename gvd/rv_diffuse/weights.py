"""Pinned checkpoint manifest + weight cache location (standard library only).

gvd/rv_diffuse/checkpoints.json lists each allowed checkpoint: HF repo, exact 40-char commit, license
name + URL, source URL, and every file with size + sha256. Only few-step distilled bases are allowed
(few_step: true). Weights live in <cache>/<name>/<revision>/, cache = $GVD_RV_DIFFUSE_WEIGHTS or
/workspace/gvd-data/rv_diffuse/weights, and must be outside the repo. Never commit weights.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).resolve().with_name("checkpoints.json")
DEFAULT_CACHE = "/workspace/gvd-data/rv_diffuse/weights"
WEIGHTS_ENV = "GVD_RV_DIFFUSE_WEIGHTS"
CHUNK = 1 << 20


SOURCE_KEYS = ("repo", "revision", "license", "license_url", "source_url", "files")


def load_manifest(path: Path = MANIFEST) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, ck in data["checkpoints"].items():
        if ck.get("few_step") is not True:
            raise ValueError(f"checkpoint {name}: only few-step distilled bases are allowed")
        if not ck.get("sources"):
            raise ValueError(f"checkpoint {name}: no sources")
        for src in ck["sources"]:
            for key in SOURCE_KEYS:
                if not src.get(key):
                    raise ValueError(f"checkpoint {name}: source missing {key}")
            rev = src["revision"]
            if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
                raise ValueError(f"checkpoint {name}: revision must be a full 40-char commit hash")
            for fname, meta in src["files"].items():
                if len(meta.get("sha256", "")) != 64 or int(meta.get("size", 0)) <= 0:
                    raise ValueError(f"checkpoint {name}: {fname} needs size + sha256")
    if data.get("default") not in data["checkpoints"]:
        raise ValueError("manifest default is not a listed checkpoint")
    return data


def cache_root(dest: str | os.PathLike | None = None) -> Path:
    root = Path(dest or os.environ.get(WEIGHTS_ENV) or DEFAULT_CACHE).resolve()
    if root == ROOT or ROOT in root.parents:
        raise ValueError(f"weight cache {root} is inside the repo; weights must live outside it")
    return root


def checkpoint_dir(name: str | None = None, dest=None, manifest: dict | None = None) -> Path:
    """<cache>/<name>/<base revision>: the base source's files; other sources in their subdir."""
    manifest = manifest or load_manifest()
    name = name or manifest["default"]
    return cache_root(dest) / name / manifest["checkpoints"][name]["sources"][0]["revision"]


def iter_files(name: str | None = None, dest=None, manifest: dict | None = None):
    """(source, file name, meta, local path) for every pinned file of a checkpoint."""
    manifest = manifest or load_manifest()
    name = name or manifest["default"]
    base = checkpoint_dir(name, dest, manifest)
    for src in manifest["checkpoints"][name]["sources"]:
        for fname, meta in sorted(src["files"].items()):
            yield src, fname, meta, base / src.get("subdir", "") / fname


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(name: str | None = None, dest=None, manifest: dict | None = None, *, hash_files: bool = True) -> list[str]:
    """Problems with the cached copy (empty = complete; sizes always, sha256 when hash_files)."""
    problems = []
    for _src, fname, meta, p in iter_files(name, dest, manifest):
        if not p.is_file():
            problems.append(f"missing {fname}")
        elif p.stat().st_size != meta["size"]:
            problems.append(f"size {fname}")
        elif hash_files and sha256_file(p) != meta["sha256"]:
            problems.append(f"sha256 {fname}")
    return problems
