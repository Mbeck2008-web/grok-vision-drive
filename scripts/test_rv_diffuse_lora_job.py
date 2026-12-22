"""Training UI entrypoint for the RV diffusion LoRA (gvd.rv_diffuse.lora_job) + #370 cond-cache join in training.

J1 describe_job() is JSON-serializable and lists the config fields and tiers
J2 tiny synthetic job: status.json ends "done", result.json ok, progress callback gets one JSON event per step
J3 bad config (unknown key, bad steps/lr/tier, cond without input) raises ValueError
J4 a failing job (missing manifest) ends state "failed" with an error, never leaves "running"
J5 real pairs: cond cache joined by file name puts depth/bev on the training crops; without cond_dir none
J6 missing cond file raises (never silently trains with zero 3D planes)
J7 CLI --describe prints JSON; CLI job exit code 0 on success
Runs under pytest and as a stdlib script (python scripts/test_rv_diffuse_lora_job.py).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

PAIRS = Path(os.environ.get("GVD_RV_DIFFUSE_PAIRS", "/workspace/gvd-data/rv_diffuse/pairs"))
COND = Path(os.environ.get("GVD_RV_COND_CACHE", "/workspace/rv_cond_cache"))
MANIFEST = ROOT / "data" / "rv_diffuse_split_v2.json"


def test_j1_describe_json():
    from gvd.rv_diffuse.lora_job import describe_job
    d = json.loads(json.dumps(describe_job()))
    assert {"input_dir", "output_dir", "steps", "lr", "rank", "tier"} <= set(d["fields"])
    assert d["tiers"]["small"] == "sdxs-512-dreamshaper"


def test_j2_tiny_job_status_and_progress():
    from gvd.rv_diffuse.lora_job import run_lora_job
    out = Path(tempfile.mkdtemp(prefix="rvdlm_j2_"))
    try:
        seen = []
        res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 3, "rank": 4}, progress=seen.append)
        assert res["ok"] is True and Path(res["ckpt"]).is_file()
        st = json.loads((out / "status.json").read_text())
        assert st["state"] == "done" and st["step"] == 3 and st["steps"] == 3
        assert [e["step"] for e in seen] == [1, 2, 3]
        json.dumps(seen)
        assert json.loads((out / "result.json").read_text())["ok"] is True
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_j3_bad_config_raises():
    from gvd.rv_diffuse.lora_job import LoraTrainConfig, resolve_backbone, run_lora_job
    bad = [{"output_dir": "/tmp/x", "bogus": 1}, {"output_dir": "/tmp/x", "steps": 0},
           {"output_dir": "/tmp/x", "lr": float("nan")}, {"output_dir": "/tmp/x", "cond_dir": "/tmp"},
           {"output_dir": "/tmp/x", "device": "tpu"}, {}]
    for d in bad:
        try:
            if "bogus" in d or not d:
                LoraTrainConfig.from_dict(d)
            run_lora_job(d)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad config {d}")
    try:
        resolve_backbone("large")
    except ValueError:
        pass
    else:
        raise AssertionError("tier large must be refused")
    assert resolve_backbone("small") == "sdxs-512-dreamshaper"


def test_j4_failure_reported_in_status():
    from gvd.rv_diffuse.lora_job import run_lora_job
    out = Path(tempfile.mkdtemp(prefix="rvdlm_j4_"))
    pairs = Path(tempfile.mkdtemp(prefix="rvdlm_j4p_"))
    try:
        res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 1, "input_dir": str(pairs),
                            "manifest": str(out / "nope.json")})
        assert res["ok"] is False and "error" in res
        st = json.loads((out / "status.json").read_text())
        assert st["state"] == "failed" and st["error"]
    finally:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(pairs, ignore_errors=True)


def _real_available() -> bool:
    return PAIRS.is_dir() and COND.is_dir() and MANIFEST.is_file()


def test_j5_cond_cache_joined():
    if not _real_available():
        import pytest
        pytest.skip("real pairs / cond cache not on this machine")
    import numpy as np
    from gvd.rv_diffuse.data import PairStream, load_split_manifest
    ss = load_split_manifest(MANIFEST, (ROOT / "data" / "rv_diffuse_split_v2.sha256").read_text().split()[0])
    a = PairStream(PAIRS, ss, "train")
    b = PairStream(PAIRS, ss, "train", cond_dir=COND)
    assert len(a) == len(b) > 0
    got = 0
    for s in range(6):
        ca = a.sample(np.random.default_rng(s), 128)
        cb = b.sample(np.random.default_rng(s), 128)
        assert "depth" not in ca and "bev" not in ca
        assert cb["depth"].shape == cb["rv"].shape[:2] and cb["bev"].shape == cb["rv"].shape[:2] + (4,)
        assert np.array_equal(ca["rv"], cb["rv"])
        got += int((cb["depth"] > 0).any())
    assert got > 0, "cond cache joined but every crop has empty depth"


def test_j6_missing_cond_raises():
    if not _real_available():
        import pytest
        pytest.skip("real pairs not on this machine")
    import numpy as np
    from gvd.rv_diffuse.data import PairStream, load_split_manifest
    ss = load_split_manifest(MANIFEST, (ROOT / "data" / "rv_diffuse_split_v2.sha256").read_text().split()[0])
    empty = tempfile.mkdtemp(prefix="rvdlm_j6_")
    try:
        b = PairStream(PAIRS, ss, "train", cond_dir=empty)
        try:
            b.sample(np.random.default_rng(0), 128)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing cond file did not raise")
    finally:
        shutil.rmtree(empty, ignore_errors=True)


def test_j7_cli():
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    p = subprocess.run([sys.executable, "-m", "gvd.rv_diffuse.lora_job", "--describe"], cwd=ROOT, capture_output=True, env=env)
    assert p.returncode == 0
    json.loads(p.stdout.decode("cp1252"))
    out = Path(tempfile.mkdtemp(prefix="rvdlm_j7_"))
    try:
        p = subprocess.run([sys.executable, "-m", "gvd.rv_diffuse.lora_job", "--output-dir", str(out), "--tier", "tiny",
                            "--steps", "2"], cwd=ROOT, capture_output=True, env=env)
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")[-500:]
        assert json.loads((out / "status.json").read_text())["state"] == "done"
    finally:
        shutil.rmtree(out, ignore_errors=True)


TESTS = [test_j1_describe_json, test_j2_tiny_job_status_and_progress, test_j3_bad_config_raises,
         test_j4_failure_reported_in_status, test_j5_cond_cache_joined, test_j6_missing_cond_raises, test_j7_cli]


def main() -> int:
    from gvd_test_env import skip_check
    ran = skipped = failed = 0
    for fn in TESTS:
        if not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        if fn in (test_j5_cond_cache_joined, test_j6_missing_cond_raises) and not _real_available():
            skip_check(fn.__name__, "real pairs / cond cache not on this machine")
            skipped += 1
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_lora_job] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
