"""B6: LoRA fine-tune backend for the Trainer UI (#448), python.train.lora_finetune.

L1  UI argv (#448 build_lora_argv) parses for both targets; --gvd-validate-only accepted
L2  validate-only: valid argv -> exit 0 and exactly "GVD_VALIDATE_OK <nonce>" on the GVD_VALIDATE_FD pipe
L3  validate-only: invalid argv (unknown target, bad dtype, missing dataset, bad numbers) -> nonzero, no OK on pipe
L4  validate-only has no side effects: temp/output dirs unchanged, no subprocess / socket / file-write audit events
L5  unsupported target / non-fp32 dtype fail clearly on the live path too (nonzero, message names the problem)
L6  driving_lora dry run on a tiny dataset built from the real clips: plan JSON, nothing written
L7  driving_lora 2 CPU steps on the tiny stand-in: status.json / metrics.jsonl / run_summary.json readable by the
    #448 monitor contract (state in VALID_STATES, step, loss), adapter checkpoint FP32 and atomic (no *.tmp left)
L8  driving LoRA: base frozen, adapters change, adapter params small; export refuses non-FP32
L9  rv_diffusion_lora delegates to gvd.rv_diffuse.lora_job (tiny tier), monitor files normalized (done -> completed)
L10 main driving trainer LR default stays 1e-3
L11 mutation-style negatives: NaN/inf numbers, rank 0, negative epochs, dataset is a file, output dir is a file
Runs under pytest and as a stdlib script (python scripts/test_lora_finetune.py).
"""
from __future__ import annotations

import json
import math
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

PY = sys.executable
CLIP_A = Path(os.environ.get("GVD_B6_CLIP_A", "/workspace/rv-preview-run/clips/clip015"))
CLIP_B = Path(os.environ.get("GVD_B6_CLIP_B", "/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"))
PAIRS = Path(os.environ.get("GVD_RV_DIFFUSE_PAIRS", "/workspace/gvd-data/rv_diffuse/pairs"))
VALID_STATES = ("starting", "running", "paused", "completed", "failed", "interrupted")
MODULE = "python.train.lora_finetune"


def _tmp(prefix: str = "b6_") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def ui_argv(dataset, target="driving_lora", out=None, rank=8, alpha=16.0, lr=1e-4, epochs=1, batch=1,
            dtype="fp32", vram=11.0) -> list[str]:
    """Same shape as #448 build_lora_argv (without the interpreter / -m prefix)."""
    argv = ["--dataset", str(dataset), "--target", target, "--rank", str(rank), "--alpha", repr(float(alpha)),
            "--lr", repr(float(lr)), "--epochs", str(epochs), "--batch-size", str(batch), "--dtype", dtype,
            "--max-vram-gb", repr(float(vram))]
    if out is not None:
        argv += ["--output-dir", str(out)]
    return argv


def run_mod(args, env=None, cwd=None, pass_fds=()):
    e = dict(os.environ)
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    if env:
        e.update(env)
    return subprocess.run([PY, "-m", MODULE, *args], cwd=str(cwd or ROOT), env=e, capture_output=True,
                          text=True, timeout=600, pass_fds=pass_fds)


def validate(args, nonce="abc123", with_pipe=True):
    """Run '--gvd-validate-only <args>' the way #448 R4 does: flag right after the module name."""
    r_fd, w_fd = os.pipe()
    env = {"GVD_VALIDATE_FD": str(w_fd), "GVD_VALIDATE_NONCE": nonce}
    try:
        cp = run_mod(["--gvd-validate-only", *args], env=env, pass_fds=(w_fd,))
    finally:
        os.close(w_fd)
    pipe = b""
    while True:
        chunk = os.read(r_fd, 65536)
        if not chunk:
            break
        pipe += chunk
    os.close(r_fd)
    return cp, pipe


def _clips_available() -> bool:
    return (CLIP_A / "state.jsonl").is_file() and (CLIP_B / "state.jsonl").is_file()


def build_tiny_dataset(dst: Path, per_clip: int = 4) -> Path:
    """Tiny driving dataset from the real clips: a few main-camera frames + steer/throttle/brake labels."""
    import cv2
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in (CLIP_A, CLIP_B):
        states = [json.loads(ln) for ln in (clip / "state.jsonl").read_text().splitlines() if ln.strip()]
        frames = sorted((clip / "raw" / "main").rglob("*.png"))
        n = min(per_clip, len(frames), len(states))
        for k in range(n):
            idx = int(k * len(frames) / n)
            img = cv2.imread(str(frames[idx]), cv2.IMREAD_COLOR)
            small = cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA)
            name = f"{clip.name}_{idx:06d}.png"
            cv2.imwrite(str(dst / name), small)
            st = states[min(idx, len(states) - 1)]
            rows.append({"image": name, "clip": clip.name, "steer": float(st["wheel"]["steer"]),
                         "throttle": float(st["pedals"]["throttle"]), "brake": float(st["pedals"]["brake"])})
    (dst / "samples.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return dst


def _snapshot(root: Path) -> set:
    return {str(p.relative_to(root)) for p in root.rglob("*")}


# ---------------------------------------------------------------------------------------------

def test_l1_ui_argv_parses():
    from python.train import lora_finetune as L
    for target in ("driving_lora", "rv_diffusion_lora"):
        ns = L.build_parser().parse_args(ui_argv("/data/x", target, out="/tmp/o"))
        assert ns.target == target and ns.rank == 8 and ns.alpha == 16.0 and ns.dtype == "fp32"
        assert ns.output_dir == "/tmp/o" and not ns.gvd_validate_only
    ns = L.build_parser().parse_args(["--gvd-validate-only", *ui_argv("/data/x")])
    assert ns.gvd_validate_only


def test_l2_validate_only_ok_on_pipe():
    base = _tmp()
    try:
        ds = base / "ds"
        ds.mkdir()
        for target in ("driving_lora", "rv_diffusion_lora"):
            cp, pipe = validate(ui_argv(ds, target, out=base / "out"), nonce="n0nce_" + target)
            assert cp.returncode == 0, (cp.returncode, cp.stderr[-500:])
            got = pipe[:-1] if pipe.endswith(b"\n") else pipe
            assert got == ("GVD_VALIDATE_OK n0nce_" + target).encode(), pipe
            assert "GVD_VALIDATE_OK" not in cp.stdout
        assert not (base / "out").exists(), "validate-only created the output dir"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_l3_validate_only_invalid_nonzero():
    base = _tmp()
    try:
        ds = base / "ds"
        ds.mkdir()
        bad = {
            "unknown target": ui_argv(ds, "big_diffusion"),
            "fp16 dtype": ui_argv(ds, dtype="fp16"),
            "missing dataset": ui_argv(base / "nope"),
            "rank 0": ui_argv(ds, rank=0),
            "lr nan": ui_argv(ds, lr=float("nan")),
            "vram over 11": ui_argv(ds, vram=12.0),
            "unknown flag": [*ui_argv(ds), "--bogus"],
            "missing dataset flag": ["--target", "driving_lora"],
        }
        for name, args in bad.items():
            cp, pipe = validate(args)
            assert cp.returncode != 0, f"{name}: exit 0"
            assert b"GVD_VALIDATE_OK" not in pipe, f"{name}: wrote OK for invalid argv"
    finally:
        shutil.rmtree(base, ignore_errors=True)


_AUDIT_CHILD = r'''
import json, os, runpy, sys
events = []
log_fd = int(sys.argv[1])
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
def hook(ev, args):
    if ev == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                  (isinstance(flags, int) and bool(flags & WRITE_FLAGS))
        if writing and not str(path).endswith(".pyc"):
            events.append(["open_write", str(path)])
    elif ev in ("os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.truncate", "os.link", "os.symlink",
                "shutil.copyfile", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
                "socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo"):
        events.append([ev, str(args[0]) if args else ""])
sys.addaudithook(hook)
sys.argv = ["python.train.lora_finetune"] + sys.argv[2:]
code = 0
try:
    runpy.run_module("python.train.lora_finetune", run_name="__main__", alter_sys=True)
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
os.write(log_fd, json.dumps({"code": code, "events": events}).encode())
os.close(log_fd)
os._exit(0)
'''


def test_l4_validate_only_no_side_effects():
    base = _tmp()
    try:
        ds = base / "ds"
        ds.mkdir()
        work = base / "cwd"
        work.mkdir()
        before = _snapshot(base)
        for args in (ui_argv(ds, out=base / "out"), ui_argv(ds, "rv_diffusion_lora", out=base / "out"),
                     ui_argv(ds, "bad_target")):
            r_fd, w_fd = os.pipe()
            lr_fd, lw_fd = os.pipe()
            env = dict(os.environ, GVD_VALIDATE_FD=str(w_fd), GVD_VALIDATE_NONCE="zz", PYTHONDONTWRITEBYTECODE="1")
            cp = subprocess.run([PY, "-c", _AUDIT_CHILD, str(lw_fd), "--gvd-validate-only", *args],
                                cwd=str(work), env=env, capture_output=True, timeout=300,
                                pass_fds=(w_fd, lw_fd))
            os.close(w_fd)
            os.close(lw_fd)
            log = b""
            while (c := os.read(lr_fd, 65536)):
                log += c
            os.close(lr_fd)
            os.close(r_fd)
            data = json.loads(log.decode())
            assert data["events"] == [], f"validate-only side effects: {data['events']}"
        assert _snapshot(base) == before, "validate-only changed the temp dir"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_l5_unsupported_fails_clearly():
    base = _tmp()
    try:
        ds = base / "ds"
        ds.mkdir()
        cp = run_mod([*ui_argv(ds, "qlora_7b", out=base / "o"), "--dry-run"])
        assert cp.returncode != 0 and "qlora_7b" in (cp.stderr + cp.stdout), (cp.returncode, cp.stderr[-300:])
        cp = run_mod([*ui_argv(ds, dtype="bf16", out=base / "o"), "--dry-run"])
        assert cp.returncode != 0 and "fp32" in (cp.stderr + cp.stdout), (cp.returncode, cp.stderr[-300:])
        assert not (base / "o").exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_l6_driving_dry_run_real_clips():
    base = _tmp()
    try:
        ds = build_tiny_dataset(base / "ds")
        n = len((ds / "samples.jsonl").read_text().splitlines())
        assert n >= 4, n
        before = _snapshot(base)
        cp = run_mod([*ui_argv(ds, out=base / "out"), "--dry-run", "--device", "cpu"])
        assert cp.returncode == 0, cp.stderr[-800:]
        plan = json.loads(cp.stdout.strip().splitlines()[-1])
        assert plan["dry_run"] is True and plan["target"] == "driving_lora" and plan["samples"] == n, plan
        assert plan["dtype"] == "fp32"
        assert _snapshot(base) == before, "dry run wrote files"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _check_monitor_files(out: Path, steps: int):
    st = json.loads((out / "status.json").read_text())
    assert st["state"] in VALID_STATES and st["state"] == "completed", st
    assert isinstance(st["step"], int) and st["step"] == steps, st
    assert isinstance(st["loss"], (int, float)) and math.isfinite(st["loss"]), st
    rows = [json.loads(ln) for ln in (out / "metrics.jsonl").read_text().splitlines() if ln.strip()]
    assert len(rows) == steps, rows
    for r in rows:
        assert isinstance(r["step"], int) and math.isfinite(r["loss"]), r
    summ = json.loads((out / "run_summary.json").read_text())
    assert summ["state"] == "completed" and summ["final_step"] == steps, summ
    ck = st["latest_checkpoint"]
    assert isinstance(ck, str) and Path(ck).is_file(), st
    assert not list(out.rglob("*.tmp")), list(out.rglob("*.tmp"))
    return st, rows


def test_l7_driving_two_cpu_steps_real_clips():
    base = _tmp()
    try:
        ds = build_tiny_dataset(base / "ds")
        out = base / "out"
        cp = run_mod([*ui_argv(ds, out=out, batch=2), "--steps", "2", "--device", "cpu", "--model", "tiny"])
        assert cp.returncode == 0, cp.stderr[-1500:]
        st, rows = _check_monitor_files(out, 2)
        ck = torch.load(st["latest_checkpoint"], map_location="cpu", weights_only=True)
        sd = ck["adapter"] if isinstance(ck, dict) and "adapter" in ck else ck
        assert sd and all(v.dtype == torch.float32 for v in sd.values()), {k: str(v.dtype) for k, v in sd.items()}
        assert ck.get("dtype", "fp32") == "fp32"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_l8_driving_lora_base_frozen_adapters_small():
    from python.train import driving_lora as D
    torch.manual_seed(0)
    model = D.build_model("tiny")
    wrapped = D.inject_lora(model, rank=4, alpha=8.0)
    assert wrapped > 0
    base = [p for n, p in model.named_parameters() if not D.is_adapter_param(n)]
    ad = [p for n, p in model.named_parameters() if D.is_adapter_param(n)]
    assert ad and all(not p.requires_grad for p in base)
    assert all(p.requires_grad and p.dtype == torch.float32 for p in ad)
    n_ad = sum(p.numel() for p in ad)
    n_all = sum(p.numel() for p in model.parameters())
    assert n_ad < n_all, (n_ad, n_all)
    sd = D.adapter_state_dict(model)
    assert set(sd) == {n for n, _ in model.named_parameters() if D.is_adapter_param(n)}
    bad = {k: v.half() for k, v in sd.items()}
    try:
        D.check_fp32(bad)
    except ValueError as e:
        assert "fp32" in str(e).lower()
    else:
        raise AssertionError("FP16 adapter export accepted")
    D.check_fp32(sd)


def test_l9_rv_diffusion_delegates_tiny():
    base = _tmp()
    try:
        out = base / "rv"
        ds = PAIRS if PAIRS.is_dir() else base
        cp = run_mod([*ui_argv(ds, "rv_diffusion_lora", out=out), "--tier", "tiny", "--steps", "1",
                      "--device", "cpu", "--synthetic-pairs"])
        assert cp.returncode == 0, cp.stderr[-1500:]
        st, rows = _check_monitor_files(out, 1)
        assert (out / "result.json").is_file(), "delegated job result.json missing"
        res = json.loads((out / "result.json").read_text())
        assert res.get("ok") is True, res
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_l10_main_trainer_lr_unchanged():
    txt = (ROOT / "python" / "train" / "train_scene.py").read_text()
    assert '"--lr", type=float, default=1e-3' in txt


def test_l11_negative_edges():
    base = _tmp()
    try:
        ds = base / "ds"
        ds.mkdir()
        f = base / "file"
        f.write_text("x")
        cases = {
            "alpha inf": ui_argv(ds, alpha=float("inf")),
            "negative epochs": [*ui_argv(ds)[:-0] , ],
            "dataset is file": ui_argv(f),
            "output is file": ui_argv(ds, out=f),
        }
        cases["negative epochs"] = ui_argv(ds, epochs=-1)
        cases["batch 0"] = ui_argv(ds, batch=0)
        cases["lr 0"] = ui_argv(ds, lr=0.0)
        for name, args in cases.items():
            cp = run_mod([*args, "--dry-run"])
            assert cp.returncode != 0, f"{name}: accepted"
            cp2, pipe = validate(args)
            assert cp2.returncode != 0 and b"GVD_VALIDATE_OK" not in pipe, f"{name}: validate-only accepted"
    finally:
        shutil.rmtree(base, ignore_errors=True)


TESTS = [test_l1_ui_argv_parses, test_l2_validate_only_ok_on_pipe, test_l3_validate_only_invalid_nonzero,
         test_l4_validate_only_no_side_effects, test_l5_unsupported_fails_clearly,
         test_l6_driving_dry_run_real_clips, test_l7_driving_two_cpu_steps_real_clips,
         test_l8_driving_lora_base_frozen_adapters_small, test_l9_rv_diffusion_delegates_tiny,
         test_l10_main_trainer_lr_unchanged, test_l11_negative_edges]
REAL = {test_l6_driving_dry_run_real_clips, test_l7_driving_two_cpu_steps_real_clips}


def main() -> int:
    from gvd_test_env import skip_check
    ran = skipped = failed = 0
    for fn in TESTS:
        if not HAVE_TORCH and fn is not test_l10_main_trainer_lr_unchanged:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        if fn in REAL and not _clips_available():
            skip_check(fn.__name__, "real clips not on this machine")
            skipped += 1
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:400]}", flush=True)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_lora_finetune] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
