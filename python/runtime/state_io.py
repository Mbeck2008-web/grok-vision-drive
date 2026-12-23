"""Read/write gvd_state.json for BeamNG path ribbon + HUD."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

# All GVD bus writers/readers go through paths.py (GVD_DOCS_DIR, then the
# running product sandbox: Tech → BeamNG.tech\current\Documents\GVD;
# Drive → BeamNG.drive\current\Documents\GVD). Lua reads that same folder as
# relative Documents/GVD via VFS / FS:readFile. Not USERPROFILE Documents.
# Not OneDrive. Steam GELua does not inherit GVD_DOCS_DIR.
from python.runtime.paths import bus_identity as bus_identity
from python.runtime.paths import gvd_docs_dir as gvd_docs_dir

_last_py_bus_print = 0.0


def print_py_bus(state_file: Path, state: dict[str, Any] | None = None, *, force: bool = False) -> None:
    """Once per second: the folder Python actually wrote. Steam Lua does not inherit env."""
    global _last_py_bus_print
    now = time.time()
    if not force and now - _last_py_bus_print < 1.0:
        return
    _last_py_bus_print = now
    exists = False
    mtime: object = "--"
    try:
        exists = state_file.is_file()
        if exists:
            mtime = f"{state_file.stat().st_mtime:.3f}"
    except OSError:
        exists = False
    engaged = bool((state or {}).get("engaged"))
    print(
        f"[GVD][PY]  bus= {state_file.parent}  state= {str(exists).lower()}  "
        f"mtime= {mtime}  engaged= {str(engaged).lower()}",
        flush=True,
    )

def state_path() -> Path:
    return gvd_docs_dir() / "gvd_state.json"

def steer_preview_path_ego(steer_deg: float = 0.0, length_m: float = 15.0, step: float = 1.0) -> list[dict[str, float]]:
    """Short debug ribbon in vehicle frame (+X right, +Y forward, +Z up)."""
    curvature = (steer_deg / 30.0) * 0.05
    pts: list[dict[str, float]] = []
    x = 0.0
    y = 0.0
    heading = 0.0
    n = int(length_m / step)
    for _ in range(n + 1):
        pts.append({"x": x, "y": y, "z": 0.0})
        y += step
        heading += curvature
        x += math.sin(heading) * step * 0.15
    return pts

def default_state(**overrides: Any) -> dict[str, Any]:
    steer = float(overrides.get("steer_deg", 0.0))
    st: dict[str, Any] = {
        "schema": 1,
        "policy": "modular",
        "engaged": False,
        "disengage_reason": "none",
        # Sticky: the last refusal or disengage reason. not_engaged never overwrites it; the
        # next engage attempt (off->on edge) or a successful engage clears it to "none".
        "last_refusal_reason": "none",
        "loop_hz": 0.0,
        "camera_hz": 0.0,
        "infer_ms": 0.0,
        "grab_ms": 0.0,
        "grab_phase": -1,
        "grab_poll_free": True,
        "companion_inflight": 0,
        "grab_read_blocked": False,
        "sensors_poll_ms": 0.0,
        "poll_gps_ms": 0.0,
        "poll_gps_sent": False,
        "electrics_ms": 0.0,
        "viz_ms": 0.0,
        "heartbeat_ms": 0.0,
        "heartbeat_unix": int(time.time()),  # match Lua os.time() seconds
        "heartbeat_mtime": time.time(),
        "gpu_vram_used_gb": 0.0,
        "gpu_vram_total_gb": 11.0,
        "gpu_name": "GTX 1080 Ti",
        "capture_backend": "stub",
        "capture_note": "",
        "rss_mb": 0.0,
        "viz_window": False,
        "viz_screen": "auto",
        "viz_note": "",
        "cam_health": {
            "narrow": "missing",
            "main": "missing",
            "wide": "missing",
            "pillarL": "missing",
            "pillarR": "missing",
            "repeatL": "missing",
            "repeatR": "missing",
            "rear": "missing",
        },
        "lane_conf": 0.0,
        "bev_coverage": 0.0,
        "objects_n": 0,
        "tracks_n": 0,
        "ego": {
            "speed_mps": None,  # unknown until measured this session (shown as "na")
            "steer_deg": steer,
            "throttle": 0.0,
            "brake": 0.0,
            "yaw_rate": 0.0,
            "accel": 0.0,
        },
        "vehicle": {
            "vid": None,
            "model": None,
            "connected": False,
            "damage": None,
            "gear": None,
            "rpm": None,
            "pose_ok": False,
        },
        "nav": {
            "mode": "missing",
            "drive_to_pin": False,
            "gps": None,
            "pin": None,
            "range_m": None,
            "bearing_deg": None,
            "bearing_rel_deg": None,
            "note": "retail / no Tech GPS",
        },
        "sensors": {
            "imu": "missing",
            "gps": "missing",
            "lidar": "missing",
            "radar": "missing",
            "foxglove": "off",
            "drive_uses": "vision",
            "lidar_lua": False,
        },
        "planner": {
            "corridor_width": 2.0,
            "curvature": 0.0,
            "target_v": 0.0,
            "ttc_lead": None,
            "aeb": "off",
        },
        "path_ego": steer_preview_path_ego(steer),
        "path_width": 2.0,
        "path_conf": 0.4,
        "path_debug_preview": True,
        "gvd_show_path": True,
        "show_agent_ghosts": False,
        "agents": [],
        "tracks": [],
        "lanes_bev": [],
        # Viz road model: lanes_ext entries carry kind detected|predicted|stub, road_edges are
        # always predicted (no kerb detector), signs come straight from the detector.
        "lanes_ext": [],
        "road_edges": [],
        "signs": [],
        "occupancy": None,
        "last_clip_trigger": "none",
        "shadow": {"steer": 0.0, "throttle": 0.0, "brake": 0.0},
        "e2e_ok": True,
        "veto_reason": "none",
        "e2e_backend": "stub",
        "missing_state_keys": [
            "tracks",
            "lanes_bev",
            "occupancy",
            "real path_ego from planner",
            "nav",
        ],
    }
    st.update(overrides)
    return st

# #143: retry budget per write. The tick writes cmd + state + sensors, so three failing
# writes must stay well inside the heartbeat period P = 66.7 ms.
ATOMIC_WRITE_BUDGET_S = 0.010


def atomic_write_json(
    p: Path, payload: Any, *, indent: int | None = 2, attempts: int = 6, budget_s: float | None = None
) -> bool:
    """Write JSON via tmp + replace so GELua never reads a half-written file.

    On Windows `replace` fails with PermissionError while Lua has the target open for
    reading (it polls gvd_cmd.json at 20 Hz), so retry briefly instead of crashing the
    supervisor. Retries stop at ATOMIC_WRITE_BUDGET_S and never sleep after the last
    attempt. An OS error returns False (the tick skips that write) and removes the tmp.
    The tmp name is per process and thread, so two writers on one target never share it.
    ``budget_s`` overrides the tick budget for rare event writes (forced disengage).
    Engage-file writes (``ENGAGE_FILES`` with an ``engaged`` key) go through
    ``_write_engage_file``: their own budget, and a dropped disengage is kept pending.
    """
    if p.name in ENGAGE_FILES and isinstance(payload, dict) and "engaged" in payload:
        return _write_engage_file(p, payload, indent=indent, budget_s=budget_s)
    return _atomic_write(p, payload, indent=indent, attempts=attempts, budget_s=budget_s)


def _atomic_write(
    p: Path, payload: Any, *, indent: int | None = 2, attempts: int = 6, budget_s: float | None = None
) -> bool:
    text = json.dumps(payload, indent=indent)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    deadline = time.monotonic() + (ATOMIC_WRITE_BUDGET_S if budget_s is None else float(budget_s))
    n = max(1, attempts)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            try:
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(p)
                return True
            except OSError:  # includes PermissionError
                pass
            left = deadline - time.monotonic()
            if i == n - 1 or left <= 0:
                break
            time.sleep(min(0.002 * (i + 1), left))
    except OSError:
        pass
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False


# #143 rework 3: gvd_engage.json / gvd_bot_engage.json are held open by Lua while the
# latch is on, so a forced disengage can hit PermissionError for longer than the 10 ms
# tick budget. Engage-file writes get their own budget, and a disengage that still does
# not land is kept pending here: python.control.engage_io reports OFF and retries it on
# every read until it lands. Never silent. (Lives here so actuate.py, pinned by the
# hand-rule guard, stays byte-identical to main: its writers already call
# atomic_write_json.)
ENGAGE_FILES = frozenset({"gvd_engage.json", "gvd_bot_engage.json"})
ENGAGE_WRITE_BUDGET_S = 0.030
ENGAGE_WRITE_ATTEMPTS = 20
_pending_disengage: dict[str, tuple[Path, dict, int | None]] = {}


def reset_pending_disengage() -> None:
    _pending_disengage.clear()


def disengage_pending(name: str) -> bool:
    """True while a forced disengage to the engage file ``name`` has not landed."""
    return name in _pending_disengage


def _write_engage_file(p: Path, payload: dict, *, indent: int | None, budget_s: float | None) -> bool:
    ok = _atomic_write(
        p,
        payload,
        indent=indent,
        attempts=ENGAGE_WRITE_ATTEMPTS,
        budget_s=ENGAGE_WRITE_BUDGET_S if budget_s is None else budget_s,
    )
    if ok:
        _pending_disengage.pop(p.name, None)
    elif not bool(payload["engaged"]):
        if p.name not in _pending_disengage:
            print(f"[GVD][PY] disengage write to {p.name} did not land; pending, retry every tick", flush=True)
        _pending_disengage[p.name] = (p, dict(payload), indent)
    return ok


def flush_pending_disengage(name: str) -> bool:
    """Retry a pending disengage on the tick budget. True while it is still pending."""
    item = _pending_disengage.get(name)
    if item is None:
        return False
    path, payload, indent = item
    payload = dict(payload, mtime=time.time())
    if _atomic_write(path, payload, indent=indent):
        _pending_disengage.pop(name, None)
        print(f"[GVD][PY] pending disengage landed in {path.name}", flush=True)
        return False
    return True


def attach_bus_identity(state: dict[str, Any]) -> dict[str, Any]:
    """Stamp python_bus / lua_bus / product / bus_link so Lua can refuse a mismatch."""
    ident = bus_identity()
    state["python_bus"] = ident.python_bus_s
    state["lua_bus"] = ident.lua_bus_s
    state["product"] = ident.product
    state["bus_link"] = ident.link
    state["bus_note"] = ident.note
    if ident.leftover:
        state["bus_leftover"] = [str(p) for p in ident.leftover]
    return state


def mismatch_paint_state(reason: str, ident: Any | None = None) -> dict[str, Any]:
    """Empty stage payload — VISION must not invent a corridor from the wrong tree."""
    ident = ident or bus_identity()
    return {
        "schema": 1,
        "policy": "modular",
        "engaged": False,
        "python_bus": ident.python_bus_s,
        "lua_bus": ident.lua_bus_s,
        "product": ident.product,
        "bus_link": "MISMATCH",
        "link": "mismatch",
        "bus_note": reason,
        "path_ego": [],
        "path_world": [],
        "tracks": [],
        "lanes_ext": [],
        "lanes_bev": [],
        "road_edges": [],
        "agents": [],
        "signs": [],
        "path_debug_preview": False,
        "viz_smoke": False,
        "gvd_show_path": False,
        "show_agent_ghosts": False,
    }


def load_paint_state(path: Path | None = None) -> dict[str, Any]:
    """Paint source: the shared gvd_state.json only. Missing / other tree → MISMATCH."""
    ident = bus_identity()
    p = path or (ident.python_bus / "gvd_state.json")
    other = ident.other_state
    try:
        exists = p.is_file()
    except OSError:
        exists = False
    if not exists:
        reason = "gvd_state.json missing"
        if other is not None:
            reason = f"gvd_state.json is in the other product tree ({other})"
        return mismatch_paint_state(reason, ident)
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError, RecursionError):
        return mismatch_paint_state("gvd_state.json unreadable", ident)
    if not isinstance(st, dict):
        return mismatch_paint_state("gvd_state.json unreadable", ident)
    if not ident.matched:
        return mismatch_paint_state(ident.note, ident)
    st["python_bus"] = ident.python_bus_s
    st["lua_bus"] = ident.lua_bus_s
    st["product"] = ident.product
    st["bus_link"] = ident.link
    return st


def write_state(state: dict[str, Any], path: Path | None = None) -> Path:
    p = path or state_path()
    state = dict(state)
    attach_bus_identity(state)
    # Stamp the folder this write actually used so Lua can refuse a mismatch.
    state["python_bus"] = str(p.parent)
    state["heartbeat_unix"] = int(time.time())  # match Lua os.time() seconds
    state["heartbeat_mtime"] = time.time()  # high-res for Lua dead-man
    atomic_write_json(p, state)
    print_py_bus(p, state)
    return p


def read_state(path: Path | None = None) -> dict[str, Any] | None:
    p = path or state_path()
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
