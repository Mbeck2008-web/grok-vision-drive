"""Preset selection, BeamNG reserve, and the runtime step-down. No GPU required."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.train.model_size import (  # noqa: E402
    LIVE_PRESET_ORDER,
    PRESET_ORDER,
    GpuFacts,
    GpuPressureMonitor,
    PresetBudgetError,
    PresetMismatch,
    checkpoint_preset,
    drive_loop_pressure_tick,
    pick_accel,
    prepare_backend,
    refuse_preset_mismatch,
    resolve_precision,
    scene_net_kwargs,
    select_model,
    step_down_for_pressure,
)


def _gpu(name: str, vram: float, major: int, minor: int, **extra) -> GpuFacts:
    return GpuFacts(name=name, vram_gb=vram, capability=(major, minor), **extra)


def check_mocked_gpus() -> None:
    ti = select_model("auto", _gpu("GeForce GTX 1080 Ti", 11, 6, 1))
    low = select_model("auto", _gpu("GeForce GTX 1060", 6, 6, 1))
    big = select_model("auto", _gpu("GeForce RTX 3090", 24, 8, 6))
    ada = select_model("auto", _gpu("GeForce RTX 4090", 24, 8, 9))
    cpu = select_model("auto", GpuFacts())
    assert ti.preset == "large", ti
    assert ti.vision_budget_gb <= 4.0 + 1e-6
    assert ti.reserve_source == "tier default"
    assert ti.game_reserve_gb == 6.0
    assert low.preset == "small", low
    assert big.preset == "xl", big
    assert ada.preset == "xl", ada
    assert cpu.preset == "tiny", cpu
    assert ti.preset in LIVE_PRESET_ORDER and big.preset in LIVE_PRESET_ORDER
    assert PRESET_ORDER.index(low.preset) < PRESET_ORDER.index(ti.preset) <= PRESET_ORDER.index(big.preset)


def check_default_stays_small() -> None:
    plan = select_model("small", _gpu("GeForce RTX 3090", 24, 8, 6))
    assert plan.preset == "small"
    assert plan.net_kwargs == scene_net_kwargs("small")
    assert plan.net_kwargs["preset"] == "small"
    assert plan.net_kwargs["gru_hidden"] == 1280
    assert plan.auto_preset == "xl"
    assert plan.warnings == []


def check_game_reserve_knob() -> None:
    card = _gpu("GeForce GTX 1080 Ti", 11, 6, 1)
    held_small = select_model("auto", card, game_reserve_gb=9.5)
    assert held_small.reserve_source == "flag"
    assert held_small.game_reserve_gb == 9.5
    assert held_small.preset == "small", held_small
    held_tiny = select_model("auto", card, game_reserve_gb=10.0)
    assert held_tiny.reserve_source == "flag"
    assert held_tiny.game_reserve_gb == 10.0
    assert held_tiny.preset == "tiny", held_tiny
    measured = select_model("auto", _gpu("GeForce RTX 3090", 24, 8, 6), measured_beamng_vram_gb=20)
    assert measured.reserve_source == "measured"
    assert measured.preset == "xl", measured
    flag_wins = select_model(
        "auto",
        _gpu("GeForce GTX 1060", 6, 6, 1),
        game_reserve_gb=1.0,
        measured_beamng_vram_gb=5.0,
    )
    assert flag_wins.reserve_source == "flag"


def check_ram_and_cpu_headroom() -> None:
    ram = select_model("auto", _gpu("GeForce RTX 3090", 24, 8, 6, ram_gb=9.0))
    assert ram.preset == "small", ram
    cores = select_model("auto", _gpu("GeForce RTX 3090", 24, 8, 6, cpu_count=4))
    assert cores.preset == "small", cores


def check_low_free_vram_picks_smaller() -> None:
    card = _gpu("GeForce RTX 3090", 24, 8, 6)
    roomy = select_model("auto", card, free_vram_gb=20.0)
    tight = select_model("auto", card, free_vram_gb=1.8)
    assert roomy.preset == "xl", roomy
    assert tight.preset == "tiny", tight
    assert PRESET_ORDER.index(tight.preset) < PRESET_ORDER.index(roomy.preset)


def check_manual_over_budget_warns() -> None:
    plan = select_model("xl", _gpu("GeForce GTX 1060", 6, 6, 1))
    assert plan.preset == "xl"
    assert plan.warnings
    assert any("xl" in note and "BeamNG" in note for note in plan.warnings)
    try:
        select_model("big_boy", _gpu("GeForce GTX 1080 Ti", 11, 6, 1))
    except PresetBudgetError as exc:
        assert "big_boy" in str(exc) and "offline" in str(exc).lower()
    else:
        raise AssertionError("big_boy must be refused on GTX 1080 Ti live budget")


def check_pascal_precision() -> None:
    applied, notes = resolve_precision("fp16", (6, 1))
    assert applied == "fp32"
    assert notes
    applied, notes = resolve_precision("auto", (6, 1), "GeForce GTX 1080 Ti")
    assert applied == "fp32"
    assert any("Pascal" in note for note in notes)
    applied, notes = resolve_precision("fp16", (8, 6))
    assert applied == "fp16" and notes == []
    applied, notes = resolve_precision("auto", (7, 5), "GeForce GTX 1660 Ti")
    assert applied == "fp32" and notes
    applied, notes = resolve_precision("int8", (8, 6))
    assert applied == "fp32"
    assert any("INT8" in note or "int8" in note for note in notes)
    applied, _notes = resolve_precision("auto", (8, 6), "GeForce RTX 3090")
    assert applied == "bf16"


def check_accel_paths() -> None:
    pascal = pick_accel((6, 1), "GeForce GTX 1080 Ti")
    assert pascal.applied_precision == "fp32"
    assert pascal.tensor_cores is False
    assert pascal.prefer_precision == "int8"
    assert "fp16" not in pascal.tensor_precisions
    assert any("Pascal" in note or "fp32" in note for note in pascal.notes)
    turing = pick_accel((7, 5), "GeForce RTX 2080 Ti")
    assert turing.tensor_cores is True
    assert turing.applied_precision == "fp16"
    assert "fp16" in turing.tensor_precisions and "int8" in turing.tensor_precisions
    assert turing.backend_applied in ("eager", "torch_compile")
    sixteen = pick_accel((7, 5), "GeForce GTX 1660")
    assert sixteen.tensor_cores is False
    assert sixteen.applied_precision == "fp32"
    ampere = pick_accel((8, 6), "GeForce RTX 3090")
    assert "bf16" in ampere.tensor_precisions and "tf32" in ampere.tensor_precisions
    assert ampere.applied_precision == "bf16"
    ada = pick_accel((8, 9), "GeForce RTX 4090")
    assert "fp8" in ada.tensor_precisions
    assert ada.applied_precision == "bf16"
    blackwell = pick_accel((12, 0), "GeForce RTX 5090")
    assert "fp4" in blackwell.tensor_precisions and "fp8" in blackwell.tensor_precisions
    net, used, notes = prepare_backend(object(), "tensorrt")
    assert used == "eager" and notes
    net, used, notes = prepare_backend(object(), "onnxruntime")
    assert used == "eager" and notes


def check_benchmark_latency_budget() -> None:
    card = GpuFacts(name="NVIDIA A100", vram_gb=80, capability=(8, 0))
    bench = {"tiny": 5.0, "small": 12.0, "medium": 28.0, "large": 55.0, "xl": 140.0}
    roomy = select_model("auto", card, bench_ms=bench, target_hz=10)
    assert roomy.preset == "large", roomy
    assert roomy.bench_source == "benchmark"
    tight = select_model("auto", card, bench_ms=bench, max_infer_ms=30)
    assert tight.preset == "medium", tight
    assert tight.limit_ms == 30


def check_latency_step_down() -> None:
    nxt, stepped, why = step_down_for_pressure("large", infer_ms=40, max_infer_ms=20)
    assert stepped and nxt == "medium" and "latency" in why
    nxt, stepped, why = step_down_for_pressure("medium", loop_hz=6, target_hz=10)
    assert stepped and nxt == "small" and "Hz" in why
    nxt, stepped, _why = step_down_for_pressure("small", infer_ms="slow", max_infer_ms=10)  # type: ignore[arg-type]
    assert nxt == "small" and not stepped
    nxt, stepped, why = step_down_for_pressure("large", loop_hz=0, target_hz=10, infer_ms=5, max_infer_ms=20)
    assert nxt == "large" and not stepped and why == "headroom ok"


def check_step_down_never_raises() -> None:
    nxt, stepped, why = step_down_for_pressure("large", free_vram_gb=0.2)
    assert stepped and nxt == "medium" and "free VRAM" in why
    nxt, stepped, why = step_down_for_pressure("small", game_fps=12)
    assert stepped and nxt == "tiny" and "fps" in why
    nxt, stepped, _why = step_down_for_pressure("tiny", free_vram_gb=0.1, game_fps=1)
    assert nxt == "tiny" and not stepped
    nxt, stepped, _why = step_down_for_pressure("large", free_vram_gb="not-a-number")  # type: ignore[arg-type]
    assert nxt == "large" and not stepped
    nxt, stepped, why = step_down_for_pressure("medium", free_vram_gb=8, game_fps=60)
    assert nxt == "medium" and not stepped and why == "headroom ok"



def _old_train_amp(train_precision: str, capability) -> bool:
    """The pre-fix _arm path: capability only, no GPU name."""
    from python.train.scene_net import precision_for_capability

    amp = precision_for_capability(capability) == "amp"
    if str(train_precision) == "fp32":
        amp = False
    return amp


def check_train_amp_follows_size_plan() -> None:
    from python.train.train_scene import train_amp_enabled

    sixteen, _ = resolve_precision("auto", (7, 5), "GeForce GTX 1660 Ti")
    assert sixteen == "fp32"
    rtx, _ = resolve_precision("auto", (7, 5), "GeForce RTX 2080 Ti")
    assert rtx == "fp16"
    pascal, _ = resolve_precision("auto", (6, 1), "GeForce GTX 1080 Ti")
    assert pascal == "fp32"

    # Old wiring (recorded): a 1660-class name at cc 7.5 trains with AMP under auto.
    assert _old_train_amp("auto", (7, 5)) is True
    assert _old_train_amp("auto", (6, 1)) is False

    assert train_amp_enabled(
        "auto", sixteen, device_type="cuda", capability=(7, 5), gpu_name="GeForce GTX 1660 Ti"
    ) is False
    assert train_amp_enabled(
        "auto", None, device_type="cuda", capability=(7, 5), gpu_name="GeForce GTX 1660"
    ) is False
    assert train_amp_enabled(
        "auto", rtx, device_type="cuda", capability=(7, 5), gpu_name="GeForce RTX 2080 Ti"
    ) is True
    assert train_amp_enabled(
        "auto", None, device_type="cuda", capability=(7, 5), gpu_name="GeForce RTX 2080 Ti"
    ) is True
    assert train_amp_enabled(
        "auto", pascal, device_type="cuda", capability=(6, 1), gpu_name="GeForce GTX 1080 Ti"
    ) is False
    assert train_amp_enabled(
        "auto", None, device_type="cuda", capability=(6, 1), gpu_name="GeForce GTX 1080 Ti"
    ) is False
    assert train_amp_enabled("fp32", "fp16", device_type="cuda") is False
    assert train_amp_enabled("auto", "fp16", device_type="cpu") is False



def check_drive_loop_never_calls_vram_probe() -> None:
    import threading
    import time

    calls = {"n": 0, "threads": set()}

    def probe() -> float:
        calls["n"] += 1
        calls["threads"].add(threading.get_ident())
        return 4.0

    mon = GpuPressureMonitor(interval_s=60.0, probe=probe)
    # Tick 0, before the background thread starts: cache is None (fail-closed).
    nxt, stepped, why = drive_loop_pressure_tick(mon, "small")
    assert calls["n"] == 0, calls
    assert nxt == "small" and not stepped
    drive_loop_pressure_tick(mon, "small", infer_ms=5.0, max_infer_ms=20.0)
    assert calls["n"] == 0, calls
    mon.start()
    deadline = time.time() + 2.0
    while calls["n"] == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert calls["n"] >= 1, calls
    assert threading.get_ident() not in calls["threads"]
    n = calls["n"]
    for _ in range(5):
        drive_loop_pressure_tick(mon, "large", infer_ms=10.0, max_infer_ms=20.0, loop_hz=12.0, target_hz=10.0)
    assert calls["n"] == n, (calls, n)
    mon.stop()


def check_run_vision_loop_has_no_sync_probe() -> None:
    src = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8")
    assert "read_free_vram_gb" not in src
    assert "GpuPressureMonitor" in src
    assert "drive_loop_pressure_tick" in src


def check_old_checkpoint_is_small() -> None:
    assert checkpoint_preset({}) == "small"
    assert checkpoint_preset({"preset": None}) == "small"
    assert checkpoint_preset({"preset": "tiny"}) == "tiny"
    refuse_preset_mismatch("small", {})
    refuse_preset_mismatch(None, {"preset": "large"})
    try:
        refuse_preset_mismatch("medium", {})
    except PresetMismatch as exc:
        text = str(exc)
        assert "small" in text and "medium" in text
    else:
        raise AssertionError("a medium request against an old checkpoint must fail")


def main() -> None:
    check_mocked_gpus()
    check_default_stays_small()
    check_game_reserve_knob()
    check_ram_and_cpu_headroom()
    check_low_free_vram_picks_smaller()
    check_manual_over_budget_warns()
    check_pascal_precision()
    check_accel_paths()
    check_benchmark_latency_budget()
    check_latency_step_down()
    check_step_down_never_raises()
    check_old_checkpoint_is_small()
    check_train_amp_follows_size_plan()
    check_drive_loop_never_calls_vram_probe()
    check_run_vision_loop_has_no_sync_probe()
    print("test_gpu_model_size: ok")


if __name__ == "__main__":
    main()
