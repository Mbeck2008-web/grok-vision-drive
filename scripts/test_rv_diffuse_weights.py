#!/usr/bin/env python3
"""Offline CPU checks for the pinned weight fetch + zero-shot runner (rv_diffuse_fetch_weights.py, rv_diffuse_zeroshot.py).

Never touches the network: downloads are exercised through file:// URLs; the offline path is forced with GVD_OFFLINE=1.
F1 hash mismatch refused: no final file, no .part left, HashMismatch (and CLI exit 2)
F2 size mismatch refused the same way
F3 good bytes accepted; an already-verified file is not downloaded again
F4 disk guard: aborts when free - needed < 3 GiB (boundary exact), before any download starts
F5 offline: GVD_OFFLINE=1 with missing files -> SKIP, exit 0, nothing downloaded; with all files present it verifies and exits 0
F6 cache inside the repo refused
F7 manifest pins: 40-hex revision, 64-hex sha256 + size per file, license + URLs, few_step only; docs list every source
F8 no weight files tracked in git, none under the repo tree
Z1 zero-shot runner: outputs NPZ keys rv, valid, target, meta, out (+ layer/mem_valid); out HxWx3 uint8 == rv shape (tiny backbone)
Z2 crop resize: crop N != pair size gives N x N outputs; valid/layer stay in range
Z3 split sha pinned: a manifest with another sha256 is refused; train clips are never processed
Z4 report JSON: p50/p95/peak_rss_mb/threads/load/n; threads capped at 6
Z5 real SDXS 1 frame at 256 px (only with diffusers + verified cache; skips visibly otherwise)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

import rv_diffuse_fetch_weights as FW  # noqa: E402  (fails first: module does not exist yet)

HAVE_TORCH = importlib.util.find_spec("torch") is not None
RES: list[bool] = []
GIB = 1 << 30


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


def raised(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("  wrong exception", repr(e))
        return False
    return False


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def mirror(td: Path, files: dict[str, bytes], repo="o/r", rev="a" * 40):
    """file:// mirror of an HF repo + the matching manifest dict."""
    srv = td / "srv"
    for f, b in files.items():
        p = srv / repo / "resolve" / rev / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    manifest = {"default": "ck", "checkpoints": {"ck": {"few_step": True, "sources": [{
        "repo": repo, "revision": rev, "license": "mit", "license_url": "u", "source_url": "u", "subdir": "",
        "files": {f: {"size": len(b), "sha256": sha(b)} for f, b in files.items()}}]}}}
    return srv.as_uri(), manifest


def f1_f3_download():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        good = b"weights-bytes" * 100
        base, man = mirror(td, {"a.bin": good})
        out = td / "cache" / "a.bin"
        url = f"{base}/o/r/resolve/{'a' * 40}/a.bin"
        bad_sha = "0" * 64
        check("F1 hash mismatch refused", raised(lambda: FW.download_file(url, out, bad_sha, len(good)), FW.HashMismatch))
        check("F1 no final file / no .part after refusal", not out.exists() and not out.with_name("a.bin.part").exists())
        check("F2 size mismatch refused", raised(lambda: FW.download_file(url, out, sha(good), len(good) + 1), FW.HashMismatch))
        check("F2 no final file after size refusal", not out.exists() and not out.with_name("a.bin.part").exists())
        FW.download_file(url, out, sha(good), len(good))
        check("F3 good bytes accepted", out.read_bytes() == good)
        calls = []
        st = FW.fetch("ck", dest=td / "cache2", manifest=man, base_url=base, min_free_gb=0, opener_log=calls)
        n1 = len(calls)
        st2 = FW.fetch("ck", dest=td / "cache2", manifest=man, base_url=base, min_free_gb=0, opener_log=calls)
        check("F3 fetch downloads once, verified file skipped second time", n1 == 1 and len(calls) == 1 and st == "ok" and st2 == "ok", f"{n1} {len(calls)}")
        # tampered cached file is not trusted
        p = next((td / "cache2").rglob("a.bin"))
        p.write_bytes(b"tampered")
        FW.fetch("ck", dest=td / "cache2", manifest=man, base_url=base, min_free_gb=0, opener_log=calls)
        check("F3 tampered cache file re-fetched and fixed", p.read_bytes() == good and len(calls) == 2)
        # same-size tamper (size check alone would pass): sha256 must catch it
        p.write_bytes(b"Z" * len(good))
        FW.fetch("ck", dest=td / "cache2", manifest=man, base_url=base, min_free_gb=0, opener_log=calls)
        check("F3 same-size tampered cache file re-fetched (sha256, not just size)", p.read_bytes() == good and len(calls) == 3, str(len(calls)))
        # corrupt mirror: fetch refuses and leaves nothing
        (td / "srv" / "o" / "r" / "resolve" / ("a" * 40) / "a.bin").write_bytes(b"corrupt!" * 100)
        check("F1 fetch refuses a corrupt mirror", raised(lambda: FW.fetch("ck", dest=td / "cache3", manifest=man, base_url=base, min_free_gb=0), FW.HashMismatch))
        check("F1 corrupt mirror leaves no file", not list((td / "cache3").rglob("a.bin")))


def f4_space():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        good = b"x" * 1000
        base, man = mirror(td, {"a.bin": good})
        items = FW.plan_downloads("ck", td / "c", man, base)
        need = sum(i.size for i in items if not i.present)
        check("F4 plan needs the file bytes", need == 1000, str(need))
        free = lambda _p: need + 3 * GIB  # noqa: E731  exactly the floor: allowed
        FW.check_space(items, td / "c", min_free_bytes=3 * GIB, free_fn=free)
        check("F4 boundary free-need == 3 GiB allowed", True)
        free2 = lambda _p: need + 3 * GIB - 1  # noqa: E731
        check("F4 one byte below the floor aborts", raised(lambda: FW.check_space(items, td / "c", min_free_bytes=3 * GIB, free_fn=free2), FW.SpaceError))
        calls = []
        check("F4 fetch aborts before any download", raised(lambda: FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=3,
                                                                              free_fn=free2, opener_log=calls), FW.SpaceError) and calls == [])
        # already present files need no space
        FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=0)
        items2 = FW.plan_downloads("ck", td / "c", man, base)
        FW.check_space(items2, td / "c", min_free_bytes=3 * GIB, free_fn=lambda _p: 3 * GIB)
        check("F4 present files need no extra space", all(i.present for i in items2))


def f5_offline():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        good = b"y" * 500
        base, man = mirror(td, {"a.bin": good})
        calls = []
        os.environ["GVD_OFFLINE"] = "1"
        try:
            st = FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=0, opener_log=calls)
            check("F5 offline + missing -> skip, nothing downloaded", st == "skip-offline" and calls == [] and not list((td / "c").rglob("a.bin")), st)
        finally:
            del os.environ["GVD_OFFLINE"]
        FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=0)
        os.environ["GVD_OFFLINE"] = "1"
        try:
            st = FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=0)
            check("F5 offline + all present -> verified ok", st == "ok", st)
            p = next((td / "c").rglob("a.bin"))
            p.write_bytes(b"bad")
            st = FW.fetch("ck", dest=td / "c", manifest=man, base_url=base, min_free_gb=0)
            check("F5 offline + corrupt cache -> skip (never trusts it)", st == "skip-offline", st)
        finally:
            del os.environ["GVD_OFFLINE"]
        env = dict(os.environ, GVD_OFFLINE="1")
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_fetch_weights.py"), "--name", "sdxs-512-dreamshaper", "--dest",
                             str(td / "cli_cache"), "--min-free-gb", "0"], capture_output=True, text=True, env=env)
        check("F5 CLI offline exits 0 with SKIP", cp.returncode == 0 and "SKIP" in cp.stdout, (cp.stdout + cp.stderr)[-200:])
        check("F5 CLI offline downloaded nothing", not list((td / "cli_cache").rglob("*.safetensors")))


def f6_repo_cache():
    cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_fetch_weights.py"), "--dest", str(ROOT / "weights_here"), "--dry-run"],
                        capture_output=True, text=True)
    check("F6 cache inside repo refused", cp.returncode != 0 and not (ROOT / "weights_here").exists(), (cp.stdout + cp.stderr)[-200:])


def f7_manifest_docs():
    from gvd.rv_diffuse.weights import load_manifest

    man = load_manifest()
    doc = (ROOT / "docs" / "rv_diffuse_weights.md").read_text(encoding="utf-8")
    ok = True
    for name, ck in man["checkpoints"].items():
        for s in ck["sources"]:
            ok &= len(s["revision"]) == 40 and all(c in "0123456789abcdef" for c in s["revision"])
            ok &= all(len(m["sha256"]) == 64 and m["size"] > 0 for m in s["files"].values())
            ok &= s["repo"] in doc and s["revision"] in doc and s["license"] in doc and s["source_url"].split("/tree/")[0] in doc
    check("F7 every source: pinned rev, per-file sha256+size, listed in docs/rv_diffuse_weights.md with license + URL", ok)
    check("F7 docs say weights are never committed", "never committed" in doc.lower())


def f8_no_weights():
    cp = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    bad = [f for f in cp.stdout.splitlines() if f.endswith((".safetensors", ".ckpt", ".pt", ".pth", ".bin"))]
    big = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix in (".safetensors", ".ckpt")]
    check("F8 no weight files tracked or in the tree", not bad and not big, str(bad[:3] + big[:3]))


def _mk_pairs(td: Path, n=3, size=64, clips=("v1",)):
    from gvd.rv_diffuse.data import save_pair

    pd = td / "pairs"
    pd.mkdir()
    rng = np.random.default_rng(0)
    k = 0
    for clip in clips:
        for i in range(n):
            rv = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            valid = (rng.random((size, size)) > 0.3).astype(np.uint8)
            tgt = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            meta = {"clip": clip, "t": float(k), "cam": "pillarL", "row": k, "size": size}
            save_pair(pd / f"{clip}__pillarL__r{k:05d}.npz", rv, valid, tgt, meta)
            k += 1
    return pd


def z_runner():
    if not HAVE_TORCH:
        for nm in ("Z1", "Z2", "Z3", "Z4"):
            skip_check(nm, "torch is not installed")
        return
    import rv_diffuse_zeroshot as ZS
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd = _mk_pairs(td, 3, 64, ("v1", "t1"))
        man = td / "split.json"
        man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
        msha = hashlib.sha256(man.read_bytes()).hexdigest()
        sm = RVSmoother(TinyBackbone(), strength=0.5)
        out = td / "out"
        rep = ZS.run_zeroshot(pd, out, 64, sm, man, msha, backend="tiny", threads=2, warmup=1)
        files = sorted(out.glob("*.npz"))
        check("Z1 one output per VAL pair, train clip skipped", len(files) == 3 and all("v1" in f.name for f in files), str([f.name for f in files]))
        z = np.load(files[0], allow_pickle=False)
        check("Z1 keys rv, valid, target, meta, out", {"rv", "valid", "target", "meta", "out"} <= set(z.files), str(z.files))
        check("Z1 out HxWx3 uint8 == rv shape", z["out"].dtype == np.uint8 and z["out"].shape == z["rv"].shape == (64, 64, 3))
        check("Z1 meta still json with clip", json.loads(str(z["meta"]))["clip"] == "v1")
        out2 = td / "out2"
        ZS.run_zeroshot(pd, out2, 96, sm, man, msha, backend="tiny", threads=2, warmup=0)
        z2 = np.load(sorted(out2.glob("*.npz"))[0], allow_pickle=False)
        check("Z2 crop 96: rv/valid/target/out all 96", z2["out"].shape == (96, 96, 3) and z2["rv"].shape == (96, 96, 3) and z2["valid"].shape == (96, 96)
              and z2["target"].shape == (96, 96, 3) and z2["valid"].max() <= 1)
        check("Z3 wrong split sha refused", raised(lambda: ZS.run_zeroshot(pd, td / "o3", 64, sm, man, "0" * 64, backend="tiny", threads=2), ValueError))
        check("Z3 refused run wrote nothing", not (td / "o3").exists() or not list((td / "o3").glob("*.npz")))
        for k in ("n", "p50_s", "p95_s", "peak_rss_mb", "threads", "load_start", "load_end", "crop", "backend", "warmup_s", "params", "cpu_p50_s", "cpu_p95_s"):
            if k not in rep:
                check(f"Z4 report key {k}", False)
        check("Z4 report fields", rep["n"] == 3 and rep["threads"] <= 6 and rep["crop"] == 64 and rep["p50_s"] > 0 and rep["p95_s"] >= rep["p50_s"], str(rep)[:200])
        check("Z4 thread cap: >6 requested clamps to 6", ZS.clamp_threads(32) == 6 and ZS.clamp_threads(0) == 1 and ZS.clamp_threads(3) == 3)
        saved = json.loads((out / "report.json").read_text())
        check("Z4 report.json written", saved["n"] == 3)
        check("Z4 report records split sha, version, pair count, indicative-only", saved["split_sha256"] == msha and saved["split_version"] == 1
              and saved["val_pair_count"] == 3 and saved["indicative_only"] is True, str({k: saved.get(k) for k in ("split_sha256", "split_version", "val_pair_count")}))
        import rv_diffuse_zeroshot as ZS2
        check("Z4 default split is v2 (sha b6771fd8...)", ZS2.PINNED_SPLIT_SHA.startswith("b6771fd8") and ZS2.DEFAULT_MANIFEST_REF.endswith("rv_diffuse_split_v2.json"))


def z5_real():
    name = "Z5 real SDXS 256px 1 frame"
    if not HAVE_TORCH or importlib.util.find_spec("diffusers") is None or importlib.util.find_spec("transformers") is None:
        skip_check(name, "diffusers/transformers/torch not installed (optional extra)")
        return
    from gvd.rv_diffuse.weights import verify
    if verify("sdxs-512-dreamshaper", hash_files=False):
        skip_check(name, "weights not fetched (scripts/rv_diffuse_fetch_weights.py)")
        return
    import rv_diffuse_zeroshot as ZS
    from gvd.rv_diffuse.model import RVSmoother

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd = _mk_pairs(td, 1, 256, ("v1",))
        man = td / "split.json"
        man.write_text(json.dumps({"train": ["t1"], "val": ["v1"]}))
        sm = RVSmoother.from_pretrained("sdxs-512-dreamshaper")
        ZS.run_zeroshot(pd, td / "o", 256, sm, man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="sdxs", threads=4, warmup=0)
        z = np.load(next((td / "o").glob("*.npz")), allow_pickle=False)
        check(name, z["out"].dtype == np.uint8 and z["out"].shape == (256, 256, 3))


def main() -> None:
    for fn in (f1_f3_download, f4_space, f5_offline, f6_repo_cache, f7_manifest_docs, f8_no_weights, z_runner, z5_real):
        fn()
    nf = RES.count(False)
    print(f"test_rv_diffuse_weights: {len(RES) - nf} passed, {nf} failed", flush=True)
    if nf:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
