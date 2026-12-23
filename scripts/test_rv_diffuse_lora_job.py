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
        if fn in (test_j5_cond_cache_joined, test_j6_missing_cond_raises,
                  test_r2_cond_multipair_shard_refused_and_attach_guards) and not _real_available():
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



def _strict(path: Path) -> dict:
    def bad(c):
        raise AssertionError(f"non-strict JSON constant {c} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)


def _rejects(d, why: str, msg: str | None = None) -> None:
    """Config d (dict or LoraTrainConfig) must raise ValueError; msg, if given, must be in the message."""
    from gvd.rv_diffuse.lora_job import run_lora_job
    try:
        run_lora_job(d)
    except ValueError as e:
        assert msg is None or msg in str(e), f"{why}: wrong ValueError {e}"
        return
    raise AssertionError(f"accepted bad config ({why}): {d}")


def _tmp(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def test_r2_strict_json_nonfinite_loss():
    """B1: a NaN training loss -> ok False, status failed, status.json/result.json strict JSON (no NaN literal)."""
    from gvd.rv_diffuse import train as T
    from gvd.rv_diffuse.lora_job import run_lora_job
    out = _tmp("rvdlm_nan_")
    real = T.train
    try:
        def fake(**kw):
            s = dict(real(**kw))
            s["losses"] = [float("nan")] + list(s["losses"])
            return s
        T.train = fake
        res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 1})
        assert res["ok"] is False, res
        st = _strict(out / "status.json")
        assert st["state"] == "failed"
        r = _strict(out / "result.json")
        assert r["losses"][0] is None
    finally:
        T.train = real
        shutil.rmtree(out, ignore_errors=True)


def test_r2_write_json_strict_and_atomic():
    """B1 + M05: _write_json sanitizes non-finite floats and leaves no .tmp behind."""
    from gvd.rv_diffuse.lora_job import _write_json
    out = _tmp("rvdlm_wj_")
    try:
        _write_json(out / "x.json", {"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": float("-inf")}})
        assert _strict(out / "x.json") == {"a": None, "b": [None, 1.5], "c": {"d": None}}
        assert not (out / "x.json.tmp").exists()
        assert sorted(p.name for p in out.iterdir()) == ["x.json"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_r2_validation_edges():
    """M06 M07 M09 M10 + m1: every bad scalar is refused with ValueError before anything is written."""
    base = _tmp("rvdlm_val_")
    try:
        o = str(base / "o")
        _rejects({"output_dir": ""}, "M06 empty output_dir", "output_dir is required")
        from gvd.rv_diffuse.lora_job import LoraTrainConfig, run_lora_job
        try:
            run_lora_job(LoraTrainConfig(output_dir=""))
        except ValueError as e:
            assert "output_dir is required" in str(e), str(e)
        else:
            raise AssertionError("M06: empty output_dir accepted")
        for k in ("steps", "rank", "batch", "accum", "crop"):
            _rejects({"output_dir": o, "tier": "tiny", k: True}, f"M07 bool {k}")
            _rejects({"output_dir": o, "tier": "tiny", k: 0}, f"zero {k}")
        _rejects({"output_dir": o, "tier": "tiny", "lr": True}, "M09 bool lr")
        _rejects({"output_dir": o, "tier": "tiny", "lr": 0.0}, "M10 zero lr")
        _rejects({"output_dir": o, "tier": "tiny", "lr": float("inf")}, "inf lr")
        for m in (float("nan"), float("inf"), -1.0, 0, True):
            _rejects({"output_dir": o, "tier": "tiny", "minutes": m}, f"minutes {m!r}")
        for t in (True, -1, 0, 1.5):
            _rejects({"output_dir": o, "tier": "tiny", "threads": t}, f"threads {t!r}")
        for s in (True, -1):
            _rejects({"output_dir": o, "tier": "tiny", "save_every": s}, f"save_every {s!r}")
            _rejects({"output_dir": o, "tier": "tiny", "seed": s}, f"seed {s!r}")
        assert not Path(o).exists(), "bad config must not create output_dir"
        try:
            LoraTrainConfig.from_dict([])
        except ValueError:
            pass
        else:
            raise AssertionError("N2: non-dict config accepted")
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_r2_minutes_nan_never_reaches_status():
    """B1 repro (a): minutes=nan is refused up front, nothing written."""
    base = _tmp("rvdlm_min_")
    try:
        o = base / "o"
        _rejects({"output_dir": str(o), "tier": "tiny", "minutes": float("nan")}, "minutes nan")
        assert not o.exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_r2_path_guards():
    """M12 M13 M15: missing dirs / missing manifest refused."""
    base = _tmp("rvdlm_pg_")
    try:
        o = str(base / "o")
        man = str(MANIFEST)
        _rejects({"output_dir": o, "tier": "tiny", "input_dir": str(base / "nope"), "manifest": man}, "M12 missing input_dir")
        _rejects({"output_dir": o, "tier": "tiny", "input_dir": str(base)}, "M13 input_dir without manifest")
        _rejects({"output_dir": o, "tier": "tiny", "input_dir": str(base), "manifest": man,
                  "cond_dir": str(base / "nocond")}, "M15 missing cond_dir")
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_r2_backbone_id_and_device_auto_threads():
    """M04 backbone id accepted; M16 auto -> cpu without CUDA; M17 threads applied."""
    import torch
    from gvd.rv_diffuse.lora_job import resolve_backbone, run_lora_job
    assert resolve_backbone("sdxs-512-dreamshaper") == "sdxs-512-dreamshaper"
    assert resolve_backbone("sd15-inpaint-lcm") == "sd15-inpaint-lcm"
    out = _tmp("rvdlm_dev_")
    old = torch.get_num_threads()
    cuda = torch.cuda.is_available
    try:
        torch.cuda.is_available = lambda: False
        res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 1, "device": "auto", "threads": 2})
        assert res["ok"] is True
        assert res["config"]["device_used"] == "cpu", res["config"]["device_used"]
        assert torch.get_num_threads() == 2, torch.get_num_threads()
    finally:
        torch.cuda.is_available = cuda
        torch.set_num_threads(old)
        shutil.rmtree(out, ignore_errors=True)


def test_r2_ok_false_when_base_changed_or_lora_unchanged():
    """M19: ok is False when base_frozen is False or lora_changed is False."""
    from gvd.rv_diffuse import train as T
    from gvd.rv_diffuse.lora_job import run_lora_job
    real = T.train
    try:
        for key in ("base_frozen", "lora_changed"):
            out = _tmp("rvdlm_ok_")

            def fake(_k=key, **kw):
                s = dict(real(**kw))
                s[_k] = False
                return s
            T.train = fake
            try:
                res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 1})
                assert res["ok"] is False, (key, res)
                assert _strict(out / "status.json")["state"] == "failed"
            finally:
                T.train = real
                shutil.rmtree(out, ignore_errors=True)
    finally:
        T.train = real


def _cli(args: list[str]) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    return subprocess.run([sys.executable, "-m", "gvd.rv_diffuse.lora_job", *args], cwd=ROOT, capture_output=True, env=env)


def test_r2_cli_rc_and_config():
    """M21 failing job -> rc 1; M22 --config JSON is read; N2 non-dict --config -> rc 2 clean ValueError."""
    base = _tmp("rvdlm_cli_")
    try:
        pairs = base / "pairs"
        pairs.mkdir()
        p = _cli(["--output-dir", str(base / "fail"), "--tier", "tiny", "--steps", "1", "--input-dir", str(pairs),
                  "--manifest", str(base / "missing.json")])
        assert p.returncode == 1, (p.returncode, p.stdout, p.stderr[-300:])
        cfg = base / "job.json"
        cfg.write_text(json.dumps({"output_dir": str(base / "cfgout"), "tier": "tiny", "steps": 2, "rank": 4}))
        p = _cli(["--config", str(cfg)])
        assert p.returncode == 0, (p.returncode, p.stdout, p.stderr[-300:])
        assert (base / "cfgout" / "lora_tiny_r4_s2.safetensors").is_file(), sorted(x.name for x in (base / "cfgout").iterdir())
        lst = base / "list.json"
        lst.write_text("[]")
        p = _cli(["--config", str(lst)])
        assert p.returncode == 2, (p.returncode, p.stderr[-300:])
        assert b"ValueError" in p.stdout and b"Traceback" not in p.stderr
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _shard2(dst: Path, src: Path) -> None:
    import numpy as np
    z = np.load(src, allow_pickle=False)
    arrs = {k: np.stack([z[k], z[k]]) for k in z.files if k != "meta"}
    m = str(z["meta"])
    np.savez_compressed(dst, meta=np.array([m, m]), **arrs)


def test_r2_cond_multipair_shard_refused_and_attach_guards():
    """M2: PairStream.sample refuses a 2-pair shard when cond_dir is set; C01 attach_cond refuses 4D rv;
    C03 attach_cond refuses a cond NPZ missing 'bev'."""
    if not _real_available():
        import pytest
        pytest.skip("real pairs / cond cache not on this machine")
    import numpy as np
    from gvd.rv_diffuse.data import PairStream, attach_cond, iter_pairs, load_split_manifest
    ss = load_split_manifest(MANIFEST, (ROOT / "data" / "rv_diffuse_split_v2.sha256").read_text().split()[0])
    base = _tmp("rvdlm_shard_")
    try:
        (base / "pairs" / "train").mkdir(parents=True)
        (base / "cond" / "train").mkdir(parents=True)
        src = sorted((PAIRS / "train").glob("*.npz"))[0]
        _shard2(base / "pairs" / "train" / src.name, src)
        shutil.copy(COND / "train" / src.name, base / "cond" / "train" / src.name)
        st = PairStream(base / "pairs", ss, "train", cond_dir=base / "cond")
        assert len(st) == 1
        try:
            st.sample(np.random.default_rng(0), 128)
        except ValueError as e:
            assert "one pair per NPZ" in str(e), str(e)
        else:
            raise AssertionError("M2: 2-pair shard accepted with cond_dir")
        st0 = PairStream(base / "pairs", ss, "train")
        assert st0.sample(np.random.default_rng(0), 128)["rv"].shape == (128, 128, 3)
        try:
            attach_cond({"rv": np.zeros((2, 8, 8, 3), np.uint8)}, base / "pairs" / "train" / src.name, base / "pairs", base / "cond")
        except ValueError as e:
            assert "one pair per NPZ" in str(e), "C01: refused for the wrong reason: " + str(e)
        else:
            raise AssertionError("C01: attach_cond accepted 4D rv")
        (base / "nobev" / "train").mkdir(parents=True)
        c = np.load(COND / "train" / src.name, allow_pickle=False)
        np.savez_compressed(base / "nobev" / "train" / src.name, depth=c["depth"])
        pair = next(iter_pairs(src))
        try:
            attach_cond(pair, src, PAIRS, base / "nobev")
        except ValueError as e:
            assert "bev" in str(e), str(e)
        else:
            raise AssertionError("C03: cond NPZ without bev accepted")
    finally:
        shutil.rmtree(base, ignore_errors=True)




TESTS += [test_r2_strict_json_nonfinite_loss, test_r2_write_json_strict_and_atomic, test_r2_validation_edges,
          test_r2_minutes_nan_never_reaches_status, test_r2_path_guards, test_r2_backbone_id_and_device_auto_threads,
          test_r2_ok_false_when_base_changed_or_lora_unchanged, test_r2_cli_rc_and_config,
          test_r2_cond_multipair_shard_refused_and_attach_guards]


# ---------------------------------------------------------------- R3 (Skeptic 2cf57ebe): R19 output_dir type, R07 progress finite

def test_r3_output_dir_must_be_path_string():
    """R19: a truthy non-path output_dir (int, float, list) is refused with ValueError 'output_dir must be a path string'."""
    from gvd.rv_diffuse.lora_job import LoraTrainConfig, run_lora_job
    base = _tmp("rvdlm_odt_")
    try:
        for v in (5, 3.5, ["x"]):
            for cfg in (LoraTrainConfig(output_dir=v, tier="tiny"), {"output_dir": v, "tier": "tiny"}):
                try:
                    run_lora_job(cfg)
                except ValueError as e:
                    assert "output_dir must be a path string" in str(e), f"output_dir {v!r}: wrong ValueError {e}"
                else:
                    raise AssertionError(f"R19: output_dir {v!r} accepted")
        assert not any(base.iterdir())
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_r3_progress_nan_loss_reaches_callback_as_none():
    """R07: a progress event with loss=nan / +-inf reaches the progress callback as None (not nan)."""
    import math
    from gvd.rv_diffuse import train as T
    from gvd.rv_diffuse.lora_job import run_lora_job
    out = _tmp("rvdlm_pgnan_")
    real = T.train
    seen = []
    try:
        def fake(**kw):
            for bad in (float("nan"), float("inf"), float("-inf")):
                kw["progress"]({"step": 0, "steps": 1, "loss": bad})
            return real(**kw)
        T.train = fake
        res = run_lora_job({"output_dir": str(out), "tier": "tiny", "steps": 1}, progress=lambda st: seen.append(dict(st)))
        assert res["ok"] is True, res
        assert len(seen) >= 4, seen
        for ev in seen[:3]:
            assert ev["loss"] is None, f"R07: callback got non-finite loss {ev['loss']!r}"
        last = seen[-1]["loss"]
        assert isinstance(last, float) and math.isfinite(last), last
        json.dumps(seen, allow_nan=False)
    finally:
        T.train = real
        shutil.rmtree(out, ignore_errors=True)


TESTS += [test_r3_output_dir_must_be_path_string, test_r3_progress_nan_loss_reaches_callback_as_none]

if __name__ == "__main__":
    raise SystemExit(main())



# ---------------------------------------------------------------- R2 (Skeptic 39a6e59f): strict JSON, validation, mutants
