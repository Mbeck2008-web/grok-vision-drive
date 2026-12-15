#!/usr/bin/env python3
"""Export the RV diffusion 3-D conditioning (depth + BEV + 7 geo planes, fp16) for every pair of a frozen split.

  python scripts/rv_diff_cond_export.py --pairs-dir /workspace/gvd-data/rv_diffuse/pairs --split data/rv_diffuse_split_v2.json \
      --clip clip000=DIR --clip clip015=DIR --out /workspace/rv_cond_cache

One <split>/<pair name>.npz per pair (keys depth HxW fp16, bev HxWx4 fp16, geo HxWx7 fp16, meta JSON), manifest.json (sha256 of
every file + of its pair file) and manifest.sha256. Only each pair's meta member is read (never its target/rv arrays); the
target camera is held out of its own conditioning (python/viz/rv_diff_cond.held_out). Exit 2 = refused (split sha mismatch,
a pair in a split its clip is not in, unknown clip), exit 3 = stopped by the projected cache size. Prereg:
docs/rv_diff_cond_prereg.md + docs/rv_diff_cond_prereg_amend1.md. Opt-in --memory-fill [--memory-warmup N, default 12]: draw static
remembered cells from the N earlier ticks (#369 BevMemory); default off = byte-identical arrays to before. Review / Reality-View only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rv_far_preview as P  # noqa: E402
from python.viz import rv_diff_cond as C  # noqa: E402

SPLIT_V2_SHA = "b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a"
SPLITS = ("train", "val", "holdout")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def refuse(msg: str) -> None:
    print(f"refused: {msg}", file=sys.stderr)
    raise SystemExit(2)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def list_pairs(pairs_dir: Path, split: dict, allow_holdout: bool = False) -> list[dict]:
    out = []
    for sp in SPLITS:
        d = pairs_dir / sp
        if not d.is_dir():
            continue
        if sp == "holdout" and not allow_holdout and any(d.glob("*.npz")):
            refuse("holdout pairs present: pass --allow-holdout to export them (never read for GT here; parity with #361)")
        allowed = set(split.get(sp) or [])
        for f in sorted(d.glob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            if meta.get("clip") not in allowed:
                refuse(f"pair {sp}/{f.name} has clip {meta.get('clip')!r}, not in split {sp} {sorted(allowed)}")
            out.append({"split": sp, "path": f, "meta": meta})
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--split", required=True, help="frozen split manifest json")
    ap.add_argument("--expected-split-sha", default=SPLIT_V2_SHA)
    ap.add_argument("--clip", action="append", required=True, help="NAME=DIR (a clip dir rv_far_preview.Clip loads); repeat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="export only the first N pairs (smoke / size projection)")
    ap.add_argument("--max-cache-gb", type=float, default=1.5, help="stop (exit 3) when the projected cache exceeds this")
    ap.add_argument("--allow-holdout", action="store_true", help="export holdout pairs too (refused by default, #361 parity)")
    ap.add_argument("--only-clip", default=None, help="export only the pairs of this clip name (speed: run clips in parallel into separate --out dirs)")
    ap.add_argument("--memory-fill", action="store_true", help="opt-in: memory fill from earlier ticks (#369 BevMemory); default off")
    ap.add_argument("--memory-warmup", type=int, default=C.MEMORY_WARMUP_TICKS, help="earlier ticks ingested per pair with --memory-fill (prereg: 12)")
    ap.add_argument("--object-memory", action="store_true", help="opt-in: hidden-object memory planes (bev_obj, rv-bev-objmem); default off")
    ap.add_argument("--project-after", type=int, default=8, help="files written before the size projection is checked")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    t_start = time.time()
    split_path = Path(a.split)
    sha = sha256_file(split_path)
    if sha != a.expected_split_sha:
        refuse(f"split sha256 {sha} != expected {a.expected_split_sha}")
    split = json.loads(split_path.read_text())
    clips = {}
    for spec in a.clip:
        name, _, d = spec.partition("=")
        if not name or not d:
            refuse(f"--clip {spec!r} is not NAME=DIR")
        clips[name] = Path(d)
    pairs = list_pairs(Path(a.pairs_dir), split, a.allow_holdout)
    if a.only_clip is not None:
        pairs = [p for p in pairs if p["meta"]["clip"] == a.only_clip]
        if not pairs:
            refuse(f"--only-clip {a.only_clip!r} matches no pair")
    missing = sorted({p["meta"]["clip"] for p in pairs} - set(clips))
    if missing:
        refuse(f"no --clip for {missing}")
    if a.limit is not None:
        pairs = pairs[: max(0, int(a.limit))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if a.memory_warmup < 1:
        refuse(f"--memory-warmup must be >= 1, got {a.memory_warmup}")
    mem_ticks = int(a.memory_warmup) if a.memory_fill else 0
    entries, runlog, written_bytes = [], [], 0
    loaded: dict = {}
    gather_cache: dict = {}
    for n, pr in enumerate(pairs, 1):
        m = pr["meta"]
        name = m["clip"]
        if name not in loaded:
            loaded.clear()  # one clip in memory at a time
            loaded[name] = P.Clip(clips[name])
        clip = loaded[name]
        t0 = time.time()
        arrs, info = C.export_pair(P, clip, int(m["row"]), m["cam"], m["crop"], int(m["size"]), memory_ticks=mem_ticks,
                                   gather_cache=gather_cache, **({"object_memory": True} if a.object_memory else {}))
        meta = {"pair": f"{pr['split']}/{pr['path'].name}", "pair_sha256": sha256_file(pr["path"]), "clip": name, "cam": m["cam"],
                "row": int(m["row"]), "crop": list(m["crop"]), "size": int(m["size"]), "split": pr["split"],
                "source_cams": info["source_cams"], "pair_source_cams": sorted(m.get("source_cams") or []),
                "depth_kind": C.DEPTH_KIND, "pose": "row ego pose (= the pair's rv / target pose; #365 table not applied)",
                "contract": "origin/gvd/rv-diff-lora 5e10cb6 gvd/rv_diffuse/geometry.py", "head": head,
                "n_points": info["n_points"], "n_fills": info["n_fills"]}
        if mem_ticks:  # memory keys only when on: flag-off meta is unchanged
            meta["memory_fill"] = {"warmup_ticks": mem_ticks, **{k: info[k] for k in sorted(info) if k.startswith(("px_", "mem_"))}}
        if a.object_memory:  # object keys only when on: flag-off meta is unchanged
            meta["object_memory"] = {k: info[k] for k in sorted(info) if k.startswith("obj_")}
        dst = out / pr["split"] / pr["path"].name
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, meta=np.array(json.dumps(meta, sort_keys=True)), **arrs)
        written_bytes += dst.stat().st_size
        entries.append({"file": meta["pair"], "sha256": sha256_file(dst), "bytes": dst.stat().st_size, "pair_sha256": meta["pair_sha256"]})
        runlog.append({"pair": meta["pair"], "s": round(time.time() - t0, 3), "rss_mb": peak_rss_mb(),
                       "source_match": info["source_cams"] == meta["pair_source_cams"], **meta.get("memory_fill", {}),
                       "cov": round(float((arrs["depth"] > 0).mean()), 5), "load1": round(os.getloadavg()[0], 1)})
        print(f"[{n}/{len(pairs)}] {meta['pair']} {runlog[-1]['s']} s peak {runlog[-1]['rss_mb']} MB", flush=True)
        if n == a.project_after or (n == len(pairs) and n < a.project_after):
            proj_gb = written_bytes / n * len(pairs) / 1e9
            print(f"projected cache {proj_gb:.3f} GB for {len(pairs)} pairs (after {n})", flush=True)
            if proj_gb > a.max_cache_gb:
                print(f"stopped: projected {proj_gb:.3f} GB > {a.max_cache_gb} GB", file=sys.stderr)
                raise SystemExit(3)
    man = {"memory_fill": bool(mem_ticks), "memory_warmup": mem_ticks, "split": str(split_path), "split_sha256": sha, "pairs_dir": str(a.pairs_dir), "head": head, "n_files": len(entries),
           "keys": {"depth": "HxW fp16 m, planar z, 0 = no point, else [0.5, 200]",
                    "bev": "HxWx4 fp16 [height m above ego ground clipped +-4 (NaN unknown), r, g, b]",
                    "geo": "HxWx7 fp16 = geo_planes(depth, bev) (5e10cb6 order)"},
           "total_bytes": written_bytes, "files": entries}
    if a.object_memory:  # manifest keys only when on
        man["object_memory"] = True
        man["keys"]["bev_obj"] = "HxWx3 fp16 [occupancy x confidence 0..1, vx, vy m/s ego frame] of remembered objects (rv-bev-objmem)"
    mp = out / "manifest.json"
    mp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    msha = sha256_file(mp)
    (out / "manifest.sha256").write_text(f"{msha}  manifest.json\n")
    run = {"head": head, "n": len(entries), "wall_s": round(time.time() - t_start, 1), "peak_rss_mb": peak_rss_mb(),
           "total_bytes": written_bytes, "manifest_sha256": msha,
           "source_mismatch": [r["pair"] for r in runlog if not r["source_match"]], "per_pair": runlog}
    (out / "export_run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "per_pair"}))


if __name__ == "__main__":
    main()
