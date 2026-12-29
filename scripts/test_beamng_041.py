#!/usr/bin/env python3
"""BeamNG.tech 0.41 / BeamNGpy 1.38 compatibility (offline, no live BeamNG).

BeamNGpy 1.38 is the release marked compatible with BeamNG.tech 0.41
(https://github.com/BeamNG/BeamNGpy/releases/tag/v1.38). Checks here are
offline: pins, the hold-gate pin check, the collector send-ahead gate, the
Camera kwargs GVD builds, and the `Vehicle.ai.set_line` signature the
collector calls. Live 0.41 behaviour is not proven by this script.

Signature checks run against the installed beamngpy when it is 1.38.x;
otherwise they print a skip line (the suite venv does not install beamngpy).
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PIN = "1.38"
TECH = "0.41"


def _installed_beamngpy_138() -> str | None:
    try:
        from importlib.metadata import version

        v = version("beamngpy")
    except Exception:
        return None
    return v if re.fullmatch(r"1\.38(?:\.\d+)?", v.strip()) else None


def check_pins() -> None:
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    active = [ln.split("#", 1)[0].strip() for ln in req.splitlines()]
    bnp = [ln for ln in active if ln.startswith("beamngpy")]
    assert bnp == ["beamngpy>=1.38,<1.39"], bnp

    import yaml

    cfg = yaml.safe_load((ROOT / "config" / "tech.yaml").read_text(encoding="utf-8"))
    assert str(cfg.get("beamngpy_pin")) == PIN, cfg.get("beamngpy_pin")

    from python.sensors import tech

    assert tech.BEAMNGPY_FOR_TECH.get(PIN) == TECH, tech.BEAMNGPY_FOR_TECH
    print("pins ok: requirements beamngpy>=1.38,<1.39; tech.yaml 1.38; Tech 0.41")


def check_hold_gate_pin() -> None:
    from python.sensors.tech import beamngpy_pin_ok

    for good in ("1.38", "1.38.0", "1.38.2"):
        assert beamngpy_pin_ok(good, PIN), good
    for bad in ("1.36", "1.36.2", "1.37", "1.37.0", "1.39.0", "1.380", None, ""):
        assert not beamngpy_pin_ok(bad, PIN), bad
    print("hold-gate pin ok: 1.38.x accepted, 1.36.x/1.37.x refused")


def check_pipeline_gate() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import collect_scene_lanes as collect

    for good in ("1.36", "1.36.0", "1.38", "1.38.0", "1.38.1"):
        assert collect._beamngpy_pipeline_ok(good), good
    for bad in ("1.37", "1.37.0", "1.39.0", "1.35.2", "1.380", "1.38rc1", "", None, 1.38):
        assert not collect._beamngpy_pipeline_ok(bad), bad
    print("pipeline gate ok: 1.36.x and 1.38.x send ahead; 1.37.x/1.39 sequential")


def _camera_kwargs() -> list[dict]:
    from python.sensors.cameras import beamng_camera_sensor_kwargs

    out = []
    for shmem in (True, False):
        for rgb_only, gt in ((True, False), (False, False), (True, True)):
            out.append(
                beamng_camera_sensor_kwargs(
                    pos=(0.0, -1.2, 1.3),
                    direction=(0.0, -1.0, 0.0),
                    up=(0.0, 0.0, 1.0),
                    fov_v=70.0,
                    resolution=(640, 480),
                    update_s=0.067,
                    near_m=0.05,
                    far_m=1000.0,
                    shmem=shmem,
                    streaming=True,
                    rgb_only=rgb_only,
                    update_priority=0.5,
                    cid="main",
                    train_gt=gt,
                )
            )
    return out


def check_camera_kwargs_invariants() -> None:
    for kw in _camera_kwargs():
        assert "is_static" not in kw and "is_dir_world_space" not in kw, kw
        assert kw["is_streaming"] is True
    from python.sensors.tech import gvd_to_bng_vehicle

    # GVD (+X right, +Y forward, +Z up) -> BeamNG vehicle space (+X left, +Y back, +Z up).
    assert gvd_to_bng_vehicle(0.3, 1.2, 1.4) == (-0.3, -1.2, 1.4)
    print("camera kwargs invariants ok: attached, vehicle-space dir (1.38 defaults)")


def check_collector_camera_vehicle_space() -> None:
    import types
    from unittest.mock import patch

    sys.path.insert(0, str(ROOT / "scripts"))
    import collect_scene_lanes as collect

    made: dict[str, dict] = {}
    bng = types.SimpleNamespace()
    vehicle = object()

    class _Cam:
        def __init__(self, name, got_bng, got_vehicle, **kwargs):
            assert got_bng is bng and got_vehicle is vehicle
            made[name] = kwargs

    sensors = types.ModuleType("beamngpy.sensors")
    sensors.Camera = _Cam
    beamngpy = types.ModuleType("beamngpy")
    beamngpy.sensors = sensors

    # Independent expected vectors in BeamNG vehicle space:
    # GVD (+X right, +Y forward, +Z up) -> (+X left, +Y back, +Z up).
    cams = [
        ("main", 90.0, 0.0, (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("narrow", 0.0, 0.0, (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ("rear", 180.0, 0.0, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ("pillarL", -90.0, -30.0, (0.8660254037844386, 0.0, -0.5), (0.5, 0.0, 0.8660254037844386)),
    ]
    cfg = {
        "origin_offset": [0.1, 0.2, 0.3],
        "cameras": [
            {"id": cid, "pos_m": [0.3, 1.2, 1.4], "yaw_deg": yaw, "pitch_deg": pitch}
            for cid, yaw, pitch, _, _ in cams
        ],
        "chase_camera": {
            "enabled": True,
            "pos_m": [-0.4, -8.0, 4.0],
            "yaw_deg": 0.0,
            "pitch_deg": -30.0,
        },
    }
    with patch.dict(sys.modules, {"beamngpy": beamngpy, "beamngpy.sensors": sensors}):
        attached = collect._attach_cameras(bng, vehicle, cfg)

    expected = {
        cid: ((-0.4, -1.4, 1.7), direction, up)
        for cid, _, _, direction, up in cams
    }
    expected["chase"] = (
        (0.4, 8.0, 4.0),
        (0.0, -0.8660254037844386, -0.5),
        (0.0, -0.5, 0.8660254037844386),
    )
    assert set(attached) == set(expected), attached
    for cid, (pos, direction, up) in expected.items():
        kw = made[f"gvd_collect_{cid}"]
        for key, want in (("pos", pos), ("dir", direction), ("up", up)):
            got = tuple(kw[key])
            assert len(got) == 3 and all(abs(a - b) < 1e-9 for a, b in zip(got, want)), (
                cid, key, got, want
            )
        assert "is_static" not in kw and "is_dir_world_space" not in kw, (cid, kw)
    print("collector camera attachment ok: pos, dir and up in BeamNG vehicle space")


def check_camera_signature_138() -> None:
    v = _installed_beamngpy_138()
    if v is None:
        print("skip: camera signature vs beamngpy 1.38 (installed beamngpy is not 1.38.x)")
        return
    from beamngpy.sensors import Camera

    sig = inspect.signature(Camera.__init__)
    for kw in _camera_kwargs():
        sig.bind("gvd_main", None, None, **kw)
    # 1.37+ defaults: attached sensor, vehicle-space dir/up, auto exposure on.
    p = sig.parameters
    assert p["is_static"].default is False
    assert p["is_dir_world_space"].default is False
    assert p["auto_exposure"].default is True
    print(f"camera signature ok against beamngpy {v}")


def check_sensor_signatures_138() -> None:
    v = _installed_beamngpy_138()
    if v is None:
        print("skip: GPS/Lidar/Radar/IMU signatures vs beamngpy 1.38 (installed beamngpy is not 1.38.x)")
        return
    from beamngpy.sensors import GPS, AdvancedIMU, Lidar, Radar

    inspect.signature(GPS.__init__).bind(
        None, "gvd_gps", None, None, pos=(0, 0, 1.7), ref_lon=8.8, ref_lat=53.0,
        is_visualised=False, is_snapping_desired=False, gfx_update_time=0.05,
    )
    for cls in (Lidar, Radar, AdvancedIMU):
        inspect.signature(cls.__init__).bind(
            None, "gvd_x", None, None, pos=(0, 0, 1.0), dir=(0, -1, 0),
            is_visualised=False, is_snapping_desired=False,
        )
    print(f"GPS/Lidar/Radar/IMU signatures ok against beamngpy {v}")


def check_set_line_signature_138() -> None:
    v = _installed_beamngpy_138()
    if v is None:
        print("skip: ai.set_line signature vs beamngpy 1.38 (installed beamngpy is not 1.38.x)")
        return
    from beamngpy.api.vehicle.ai import AIApi

    line = [{"pos": (0.0, 0.0, 0.0), "speed": 10.0}]
    inspect.signature(AIApi.set_line).bind(None, line, cling=True)
    print(f"ai.set_line(line, cling=True) ok against beamngpy {v}")


def check_lua_mod_invariants() -> None:
    lua = ROOT / "beamng_mod" / "lua" / "ge" / "extensions" / "gvd" / "main.lua"
    src = lua.read_text(encoding="utf-8")
    assert (ROOT / "beamng_mod" / "scripts" / "gvd" / "modScript.lua").is_file()
    # The mod must not pin itself to one Tech build.
    assert not re.search(r"beamng[_ ]?version\s*==", src, re.I)
    print("lua mod invariants ok")


def main() -> int:
    check_pins()
    check_hold_gate_pin()
    check_pipeline_gate()
    check_camera_kwargs_invariants()
    check_collector_camera_vehicle_space()
    check_camera_signature_138()
    check_sensor_signatures_138()
    check_set_line_signature_138()
    check_lua_mod_invariants()
    print("test_beamng_041 ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
