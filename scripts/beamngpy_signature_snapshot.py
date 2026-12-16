#!/usr/bin/env python3
"""Dev-only: write scripts/beamngpy_signatures_1_36.json from the installed beamngpy (system python3).

    python3 scripts/beamngpy_signature_snapshot.py
Pins the beamngpy call signatures the scenario adapter and FakeBeamNG use (round 4).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

TARGETS = {
    "VehiclesApi.spawn": ("beamngpy.api.beamng.vehicles", "VehiclesApi", "spawn"),
    "AIApi.set_line": ("beamngpy.api.vehicle.ai", "AIApi", "set_line"),
    "AIApi.set_script": ("beamngpy.api.vehicle.ai", "AIApi", "set_script"),
    "AIApi.set_speed": ("beamngpy.api.vehicle.ai", "AIApi", "set_speed"),
    "AIApi.set_mode": ("beamngpy.api.vehicle.ai", "AIApi", "set_mode"),
    "ControlApi.step": ("beamngpy.api.beamng.control", "ControlApi", "step"),
    "Vehicle.queue_lua_command": ("beamngpy.vehicle.vehicle", "Vehicle", "queue_lua_command"),
}


def live_signatures() -> dict[str, str]:
    import importlib

    import beamngpy

    out = {}
    for key, (mod, cls, fn) in TARGETS.items():
        obj = getattr(getattr(importlib.import_module(mod), cls), fn)
        src = inspect.getsourcefile(obj)
        line = inspect.getsourcelines(obj)[1]
        rel = Path(src).relative_to(Path(beamngpy.__file__).parent).as_posix()
        out[key] = {"signature": str(inspect.signature(obj)), "source": f"{rel}:{line}"}
    return out


def main() -> None:
    import beamngpy

    root = Path(beamngpy.__file__).parent
    version = (root / "version.txt").read_text(encoding="utf-8").strip()
    doc = {"beamngpy_version": version, "generated_from": str(root), "signatures": live_signatures()}
    path = Path(__file__).resolve().parent / "beamngpy_signatures_1_36.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path} (beamngpy {version})")


if __name__ == "__main__":
    main()
