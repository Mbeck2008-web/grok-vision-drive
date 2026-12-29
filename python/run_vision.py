"""GVD supervisor — cameras + perception + actuation + M4 clips + M5 shadow/E2E + gvd_state.json."""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.control.actuate import (
    attach_electrics,
    curve_speed_mps,
    curve_steer,
    follow_lane_steer,
    lane_sample_hold_reason,
    LaneSteerState,
    last_electrics_ms,
    make_actuator,
    read_ego_feedback,
    read_electrics_inputs,
    soft_esc_state_write_due,
    soft_esc_state_write_mark,
    soft_esc_state_write_skips,
    steer_sample_point,
    release_command,
    stop_command,
    write_engage_flag,
    latch_aeb_park_hold,
)
from python.control.ego_speed import UNKNOWN_EGO_REASONS, engage_gate, resolve_ego
from python.control.engage_io import BotEngage, read_engage_flag  # #143: OFF while a disengage is pending
from python.sensors.tech import (
    VehicleData,
    apply_nav_missing,
    nav_heading_from_sources,
    nav_snapshot,
    path_ego_to_world,
    run_probe,
)
from python.sensors.extras import ExtraSensors, load_sensors_config, nav_hint_from_bundle, write_sensors_snapshot
from python.sensors.route_intent import Graph, intent_from_pose, merge_nav_intent
from python.viz.foxglove_bridge import FoxgloveBridge
from python.control.e2e import make_e2e
from python.control.override import (
    OverrideDetector,
    config_mirror,
    load_override_config,
)
from python.control.echo_link import MIN_MOD_VERSION, STATUS_OUTDATED, EchoGate, EchoRateMeter, SessionEcho, outdated_message
from python.data.record import ClipRecorder, choose_encoder
from python.perception.pipeline import ModularPerception
from python.perception.lane_select import (
    build_lane_selector,
    lane_strip_for,
    log_lane_head_change,
)
from python.perception.stitch360 import stitch_frames
from python.perception.road_model import lanes_ext_for_live, road_edges
from python.viz.debug_draw import cabin_drive_word
from python.control.launch_guard import (
    LaunchGuard,
    apply_lane_exit_brake,
    longitudinal_mps,
    moving_backward,
    apply_stale_speed_cap,
)
from python.debug.gt_geom import heading_from_dir
from python.debug.gt_logger import GroundTruthLogger, gt_log_enabled
from python.viz.review_log import ReviewCapture
from python.viz.nerd import image_point_from_window_mouse
# scene_live, not scene_net / scene_lane_runtime: those import torch at load (~0.8 s), and
# the supervisor only needs torch-free helpers here. The scene runtime is imported lazily below.
from python.train.scene_live import SCENE_SHAPE_HOLD, live_strip_fields
from python.viz.stage import drawn_lane_records
from python.sensors.cameras import CAM_IDS, CamHealth, CameraFrameBundle, bundle_tick_frames
from python.runtime.debug_opts import apply_to_command, apply_to_perception
from python.runtime.hw_probe import ema_hz, gpu_vram_used_gb, probe, refuse_live_start, unique_frame_hz_inst
from python.runtime.models import ModelRuntime
from python.runtime.shadow import ShadowConfig, load_shadow_config, shadow_tick
from python.runtime.state_io import (
    atomic_write_json,
    default_state,
    load_paint_state,
    print_py_bus,
    read_state,
    state_path,
    steer_preview_path_ego,
    write_state,
)
from python.runtime.paths import bus_identity
from python.sensors.cameras import camera_ge_socket_busy, make_backend, resolve_backend_name
from python.sensors.frame_slot import (
    AgeWindow,
    CapturePump,
    LatestFrameSlot,
    bundle_frame_age_s,
    format_latency_line,
    process_rss_mb,
)
from python.runtime.frame_gate import (
    DEFAULT_MAX_FRAME_AGE_MS,
    STALE_CAPTION,
    frame_is_stale,
    gate_drive_command,
    require_max_frame_age_ms,
)
from python.sensors.live_hold import (
    RespawnWatch,
    StaleEgo,
    ages_text,
    bundle_ages,
    main_exposure,
    reads_text,
    scrub_after_respawn,
    uniq_text,
)
from python.data.cam_hold import CAM_AGE_ORDER
from python.viz.monitors import place_opencv_window
from python.viz.stage import STAGE_W, STAGE_H, VizUI, render_stage, smoke
from python.viz.view_select import ViewChoice, render_main_view, resolve_view



def _load_control_yaml() -> dict:
    try:
        import yaml  # type: ignore

        p = ROOT / "config" / "control.yaml"
        if p.is_file():
            return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        pass
    return {}


def _rss_mb() -> float:
    """Current supervisor RSS in MiB. Linux statm, Windows working set, then psutil."""
    return process_rss_mb()



def _path_world_from_vehicle(path_ego: list, vehicle, vdata: VehicleData | None = None) -> list[dict[str, float]] | None:
    """Kinematics-only world path from Tech pose (honesty: not a map)."""
    if vdata is not None and vdata.pose_ok:
        return path_ego_to_world(path_ego, vdata.pos, vdata.dir, vdata.up)
    if not path_ego or vehicle is None:
        return None
    try:
        pos = None
        fwd = None
        up = None
        if hasattr(vehicle, "state") and isinstance(vehicle.state, dict):
            pos = vehicle.state.get("pos")
            fwd = vehicle.state.get("dir") or vehicle.state.get("forward")
            up = vehicle.state.get("up")
        if pos is None and hasattr(vehicle, "get_position"):
            pos = vehicle.get_position()
        if pos is None or fwd is None:
            return None
        p = (float(pos[0]), float(pos[1]), float(pos[2]))
        d = (float(fwd[0]), float(fwd[1]), float(fwd[2]))
        u = (float(up[0]), float(up[1]), float(up[2])) if up is not None else (0.0, 0.0, 1.0)
        return path_ego_to_world(path_ego, p, d, u)
    except Exception:
        return None



def _ask_strip_folder() -> str | None:
    """Pick a strip folder. Cancel leaves the current folder in place."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    root = tk.Tk()
    root.withdraw()
    try:
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askdirectory(title="GVD training strips")
    except Exception:
        return None
    finally:
        try:
            root.destroy()
        except Exception:
            pass
    text = str(chosen or "").strip()
    return text or None


def _read_ui_prefs() -> dict:
    """Documents/GVD/gvd_ui_prefs.json — UI toggles; honor over forced defaults."""
    try:
        from python.runtime.state_io import gvd_docs_dir
        import json
        p = gvd_docs_dir() / "gvd_ui_prefs.json"
        if not p.is_file():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _forecast_agents(tracks: list, max_agents: int = 6, stride: int = 3) -> list[dict]:
    """Mode-0 constant-yaw-rate fans for the in-game scene (same toy math as the OpenCV view)."""
    if not tracks:
        return []
    try:
        from python.viz.forecast import predict_modes
    except Exception:
        return []
    out: list[dict] = []
    for tr in tracks[:max_agents]:
        try:
            if abs(float(tr.get("speed_mps", 0.0))) < 0.5:
                continue  # a parked car's fan is just noise on screen
            modes = predict_modes(tr, max_modes=1)
            if not modes:
                continue
            pts = modes[0]["points"][::stride]
            if len(pts) < 2:
                continue
            out.append({
                "id": tr.get("id"),
                "path_ego": [{"x": round(float(px), 2), "y": round(float(py), 2)} for px, py in pts],
            })
        except Exception:
            continue
    return out


def _ui_request_is_live(prefs: dict, start_unix: float) -> bool:
    """In-game policy / screen picks apply to the running session only, so a pref left
    over from a past session never silently overrides --policy at launch."""
    try:
        return float(prefs.get("mtime") or 0) >= start_unix - 1.5
    except Exception:
        return False


def _finite_xy(x: Any, y: Any) -> tuple[float, float] | None:
    try:
        fx, fy = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if math.isfinite(fx) and math.isfinite(fy):
        return fx, fy
    return None


def load_route_graph(path: str | None, level: str | None = None) -> Graph | None:
    """Optional offline graph for #203 ``intent_from_pose``. None if unset or unreadable."""
    raw = str(path or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(Path(raw).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "levels" in data:
            name = (level or "").strip() or next(iter(data["levels"]))
            return Graph.from_fixture(data, name)
        nodes = {str(k): (float(v[0]), float(v[1])) for k, v in data["nodes"].items()}
        edges = tuple((str(e["a"]), str(e["b"]), bool(e.get("oneway", False))) for e in data["edges"])
        return Graph(nodes=nodes, edges=edges)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[GVD] WARNING: route graph unreadable ({raw}): {exc}", flush=True)
        return None


def ego_xy_for_intent(vdata: Any, extras_bundle: Any, nav: dict[str, Any] | None) -> tuple[float, float] | None:
    """Pose for ``intent_from_pose``: vehicle pose, then GPS metres, then nav hint."""
    if vdata is not None:
        pos = getattr(vdata, "pos", None)
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            xy = _finite_xy(pos[0], pos[1])
            if xy is not None:
                return xy
        xy = _finite_xy(getattr(vdata, "gps_x", None), getattr(vdata, "gps_y", None))
        if xy is not None:
            return xy
    if extras_bundle is not None:
        gps = getattr(extras_bundle, "gps", None)
        if gps is not None:
            xy = _finite_xy(getattr(gps, "x", None), getattr(gps, "y", None))
            if xy is not None:
                return xy
    if isinstance(nav, dict):
        gps = nav.get("gps") if isinstance(nav.get("gps"), dict) else None
        if isinstance(gps, dict):
            xy = _finite_xy(gps.get("x"), gps.get("y"))
            if xy is not None:
                return xy
    return None


def goal_from_pin(graph: Graph, nav: dict[str, Any] | None, vdata: Any = None) -> str | None:
    """Route pin / named goal if it is a graph node. Not a planner target."""
    candidates: list[Any] = []
    if isinstance(nav, dict):
        pin = nav.get("pin") if isinstance(nav.get("pin"), dict) else {}
        candidates.extend([nav.get("goal"), pin.get("name") if isinstance(pin, dict) else None, nav.get("pin_name")])
    if vdata is not None:
        candidates.append(getattr(vdata, "pin_name", None))
    for raw in candidates:
        name = str(raw or "").strip()
        if name and name in graph.nodes:
            return name
    return None


def heading_rad_for_intent(vdata: Any, ego_fb: Any = None) -> float | None:
    direc = getattr(vdata, "dir", None) if vdata is not None else None
    if isinstance(direc, (list, tuple)) and len(direc) >= 2:
        try:
            dx, dy = float(direc[0]), float(direc[1])
        except (TypeError, ValueError):
            dx, dy = 0.0, 0.0
        if math.hypot(dx, dy) > 1e-6:
            return math.atan2(dy, dx)
    deg = nav_heading_from_sources(vdata, ego_fb)
    if deg is None:
        return None
    try:
        value = float(deg)
    except (TypeError, ValueError):
        return None
    return math.radians(value) if math.isfinite(value) else None


def live_route_intent(
    graph: Graph | None,
    vdata: Any,
    extras_bundle: Any,
    nav: dict[str, Any] | None,
    ego_fb: Any = None,
) -> dict[str, Any] | None:
    """#203 intent from pose + pin. None when the graph, pose, or pin is missing."""
    if graph is None:
        return None
    xy = ego_xy_for_intent(vdata, extras_bundle, nav)
    goal = goal_from_pin(graph, nav, vdata)
    if xy is None or goal is None:
        return None
    return intent_from_pose(graph, xy, goal=goal, heading=heading_rad_for_intent(vdata, ego_fb))


def _ms_text(value: Any) -> str:
    return "na" if value is None else f"{float(value):.3f}"


def detector_runtime(detector: Any) -> str:
    """``name:providers`` for an onnxruntime detector, ``name:device`` for Ultralytics, else the name."""
    name = str(getattr(detector, "name", type(detector).__name__))
    session = getattr(detector, "session", None)
    if session is not None and hasattr(session, "get_providers"):
        try:
            return f"{name}:{'+'.join(session.get_providers())}"
        except Exception:
            return f"{name}:na"
    model = getattr(detector, "model", None)
    if model is not None:
        device = getattr(model, "device", None)
        if device is None:
            inner = getattr(model, "model", None)
            try:
                device = next(inner.parameters()).device if inner is not None else None
            except Exception:
                device = None
        return f"{name}:{device if device is not None else 'na'}"
    return name


def cpp_viz_unlocked(args: argparse.Namespace, cameras: dict[str, Any] | None = None) -> bool:
    """Whether the disabled C++ early-FSD-beta viewer may open.

    Same pattern as classic view: ``--enable-viz-cpp`` or
    ``viz.cpp_viz_enabled: true`` (literal True only). No env path.
    Unknown or garbage config is a safe off and never raises.
    """
    if bool(getattr(args, "enable_viz_cpp", False)):
        return True
    if cameras is None:
        try:
            from python.viz.stage import _load_viz_files

            cameras, _ = _load_viz_files()
        except Exception:
            return False
    viz = cameras.get("viz") if isinstance(cameras, dict) else None
    return isinstance(viz, dict) and viz.get("cpp_viz_enabled") is True


def start_cpp_viz(args: argparse.Namespace, cameras: dict[str, Any] | None = None) -> Any:
    """``--viz-cpp``: a CppVizPublisher (and gvd_viz if built), else None.

    The C++ early-FSD-beta viewer stays off unless explicitly opted in
    (``--enable-viz-cpp`` or ``viz.cpp_viz_enabled: true``). ``--viz-cpp``
    alone does not open it. Fail-safe: any error here leaves the C++ viz off
    and the supervisor running.
    """
    if not bool(getattr(args, "viz_cpp", False)):
        return None
    if not cpp_viz_unlocked(args, cameras):
        print(
            "[GVD] viz-cpp: disabled (pass --enable-viz-cpp or viz.cpp_viz_enabled: true)",
            flush=True,
        )
        return None
    try:
        from python.viz.cpp_publisher import CppVizPublisher

        pub = CppVizPublisher(port=int(getattr(args, "viz_cpp_port", 47800) or 47800))
        import atexit

        atexit.register(pub.close)  # also stops gvd_viz if setup fails before the loop's finally
        if not bool(getattr(args, "viz_cpp_no_launch", False)):
            pub.launch(str(getattr(args, "viz_cpp_exe", "") or "") or None)
        print(f"[GVD] {pub.note or 'viz-cpp: publishing to udp://127.0.0.1:%d' % pub.addr[1]}", flush=True)
        return pub
    except Exception as exc:  # noqa: BLE001 - the viz must never stop the supervisor
        print(f"[GVD] viz-cpp: off ({exc!r})", flush=True)
        return None


def _reality_view_flag_on(args: argparse.Namespace, cameras: dict[str, Any] | None = None) -> bool:
    """Resolve RV live-boundary flag (literal True only, no env bypass) without importing rv_contract."""
    if getattr(args, "reality_view", False) is True:
        return True
    if cameras is None:
        from python.viz.stage import _load_viz_files

        cameras, _vram = _load_viz_files()
    from collections.abc import Mapping

    if not isinstance(cameras, Mapping):
        return False
    viz = cameras.get("viz")
    return isinstance(viz, Mapping) and viz.get("reality_view_enabled") is True


def start_reality_view(args: argparse.Namespace, cameras: dict[str, Any] | None = None) -> Any:
    """``--reality-view`` / ``viz.reality_view_enabled``: separate RV child or None.

    Default OFF (returns None; viz pane stays the bit-identical #242 placeholder).
    When enabled, spawns only a separate child process (no in-process renderer)
    and never blocks or stops the supervisor.
    """
    if not _reality_view_flag_on(args, cameras):
        return None
    try:
        import atexit
        from python.viz.rv_contract import RvClient, reality_view_enabled

        if cameras is None:
            from python.viz.stage import _load_viz_files

            cameras, _vram = _load_viz_files()
        if not reality_view_enabled(cameras, cli_reality_view=getattr(args, "reality_view", False) is True):
            return None
        client = RvClient()
        atexit.register(client.close)
        client.launch()
        if client.note:
            print(f"[GVD] {client.note}", flush=True)
        return client
    except Exception as exc:  # noqa: BLE001 - viz never stops the supervisor
        print(f"[GVD] reality-view: off ({exc!r})", flush=True)
        return None


def resolve_main_view(args: argparse.Namespace) -> ViewChoice:
    """Main view from config/cameras.yaml viz.* and --view / --enable-classic-view."""
    from python.viz.stage import _load_viz_files

    cams, _vram = _load_viz_files()
    return resolve_view(
        cams,
        cli_view=getattr(args, "view", None),
        cli_enable_classic=bool(getattr(args, "enable_classic_view", False)),
    )


def draw_vision_frame(
    view_choice: ViewChoice,
    paint: dict[str, Any],
    ui: Any,
    main: Any,
    bundle: Any,
    pout: Any,
) -> Any:
    """Live GVD VISION frame. Window width and hit-testing match classic.

    Always uses STAGE_W x STAGE_H for the main pane and forwards main_frame,
    cam_frames and dets so the PIP, PIP boxes and camera tiles stay intact.
    """
    return render_main_view(
        view_choice,
        paint,
        render_stage,
        width=STAGE_W,
        height=STAGE_H,
        ui=ui,
        main_frame=main,
        cam_frames=getattr(bundle, "frames", None),
        dets=getattr(pout, "dets", None),
    )


def build_parser() -> argparse.ArgumentParser:
    """CLI for ``python.run_vision``. Default ``--no-conf-gate`` is off."""
    ap = argparse.ArgumentParser(description="GVD supervisor + M2/M3/M4/M5")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument(
        "--rl-live-tags",
        action="store_true",
        help="RL driving display: sticky red/green good/bad action tags (display only, default OFF).",
    )
    ap.add_argument(
        "--rl-tags-file",
        default=None,
        help="Optional output file for --rl-live-tags, read by scripts/rl_view.py --live-tags.",
    )
    ap.add_argument(
        "--view",
        default=None,
        choices=["reality", "classic"],
        help="Main view for --viz. Default: viz.main_view in config/cameras.yaml, else reality. "
        "classic is the old stage view and needs --enable-classic-view (or viz.classic_view_enabled).",
    )
    ap.add_argument(
        "--enable-classic-view",
        action="store_true",
        help="Allow the disabled classic stage view (off by default; Reality View is the main view).",
    )
    ap.add_argument(
        "--viz-cpp",
        action="store_true",
        help="Request the C++ visualizer (gvd_viz) over localhost UDP. "
        "Disabled unless also passed --enable-viz-cpp (or viz.cpp_viz_enabled: true). Never "
        "blocks the loop; frames drop when the renderer is slow or absent (docs/specs/viz_cpp.md).",
    )
    ap.add_argument(
        "--enable-viz-cpp",
        action="store_true",
        help="Allow the disabled C++ visualizer (gvd_viz). Off by default; "
        "--viz-cpp does nothing unless this flag or viz.cpp_viz_enabled: true is set.",
    )
    ap.add_argument("--viz-cpp-port", type=int, default=47800, help="UDP port for --viz-cpp (127.0.0.1 only)")
    ap.add_argument("--viz-cpp-exe", default="", help="gvd_viz path for --viz-cpp (default: cpp/viz/build)")
    ap.add_argument("--viz-cpp-no-launch", action="store_true", help="--viz-cpp: publish only, do not start gvd_viz")
    ap.add_argument(
        "--reality-view",
        action="store_true",
        help="Enable Reality View separate-process boundary (default OFF; viz.reality_view_enabled: true or --reality-view).",
    )
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--backend", default="auto", choices=["auto", "beamngpy", "window", "stub"])
    ap.add_argument("--vision-only", action="store_true")
    ap.add_argument(
        "--allow-synthetic-detect",
        action="store_true",
        help="Allow synthetic detections without YOLO weights (default: smoke only)",
    )
    ap.add_argument(
        "--detector",
        default="auto",
        help="Detector catalog id: auto (default), synthetic, empty, a yolox*.onnx id if present, or a yolov8*-onnx/ultra file in models/",
    )
    ap.add_argument(
        "--e2e-model",
        default="auto",
        dest="e2e_model",
        help="E2E catalog id: auto (default), stub, or an e2e*.onnx stem in models/",
    )
    ap.add_argument(
        "--allow-preview-drive",
        action="store_true",
        help="Allow actuation when path_debug_preview=true (default: blocked)",
    )
    ap.add_argument(
        "--force-engage",
        action="store_true",
        help="Dev only: treat as engaged without Alt+G gvd_engage.json (never default)",
    )
    _ctrl_yaml = _load_control_yaml()
    _policy_default = str(_ctrl_yaml.get("policy_default") or "modular").lower()
    if _policy_default not in ("modular", "e2e", "shadow"):
        _policy_default = "modular"
    ap.add_argument(
        "--policy",
        default=_policy_default,
        choices=["modular", "e2e", "shadow"],
        help="M5: modular (default supervisor) | e2e | shadow (compute both; actuate modular unless e2e). "
        "Default from config/control.yaml policy_default.",
    )
    ap.add_argument(
        "--encode",
        default="auto",
        choices=["auto", "qsv", "cpu", "nvenc"],
        help="Clip encode: auto prefers h264_qsv then libx264; nvenc only with --encode nvenc",
    )
    ap.add_argument(
        "--viz-screen",
        default="auto",
        help="GVD VISION monitor: auto|1|2 (or GVD_VIZ_MONITOR). auto->non-primary if present",
    )
    ap.add_argument("--viz-fullscreen", action="store_true", help="Fullscreen GVD VISION on chosen monitor")
    ap.add_argument(
        "--tech-probe",
        action="store_true",
        help="Connect to BeamNG.tech, poll vehicle electrics/pose/damage, exit. No fake cameras.",
    )
    ap.add_argument(
        "--tech-hold",
        action="store_true",
        help="Tech hold preflight only: port LISTENING, mod, vehicle, fresh lua_bus, buses_same. No cameras, no Hz.",
    )
    ap.add_argument(
        "--foxglove",
        action="store_true",
        help="Publish extras to a local Foxglove WebSocket (ws://127.0.0.1:8765). Planner stays vision-only.",
    )
    ap.add_argument(
        "--gt-log",
        action="store_true",
        help="Sim ground truth JSONL under logs/ (or set GVD_GT_LOG=1). Off in normal play.",
    )
    ap.add_argument(
        "--drive-log",
        default="",
        help="Append one JSONL row per supervisor tick (lane_x, steer, pose, BeamNG applied steer). "
        "Off unless a path is set. Does not change the command.",
    )
    ap.add_argument(
        "--drive-log-gt",
        action="store_true",
        help="With --drive-log, also record the painted-lane center at 8 m "
        "(the training-label geometry). Logged only: not a steer, pedal, or viz input. "
        "Visualizer ground truth stays behind --debug-gt.",
    )
    ap.add_argument(
        "--declared-driver",
        default="",
        help="With --drive-log, what drives the car this run (for example beamng_ai), "
        "written to the log header for scripts/shadow_report.py. Logged only.",
    )
    ap.add_argument(
        "--debug-gt",
        action="store_true",
        help="DEBUG ONLY, off by default: draw sim/map overlays that use BeamNG ground "
        "truth, the game vehicle pose, or the AI/map path (for example path_world). "
        "Clips and the default viz never show them. This is not a driving signal.",
    )
    ap.add_argument(
        "--lane-source",
        default=os.environ.get("GVD_LANE_SOURCE", "hough"),
        choices=["hough", "scene", "gt"],
        help="hough keeps the pixel lane finder. scene reads lane_x from models/e2e_scene.onnx "
        "and stops when that confidence is low. gt feeds the road-network center at 8 m "
        "as lane_x (GVD_LANE_SOURCE=gt). A missing road hit stops.",
    )
    ap.add_argument(
        "--learned-lanes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="With --lane-source hough: feed the planner the SceneNet lane head (lanes/lane_valid, "
        "painted lanes only; curbs kept apart) and use Hough only as a reported fallback "
        "(missing/refused model, low confidence, non-finite output). A paint gate vetoes lines "
        "on frames with no painted stripe. Default OFF (env GVD_LEARNED_LANES=1): no trained "
        "lane weights or held-out eval vs Hough exist yet (scripts/eval_learned_lanes.py).",
    )
    ap.add_argument(
        "--canonical-warp",
        action="store_true",
        help="Opt-in fixed per-camera canonical pose warp across all 8 cameras (default OFF).",
    )
    ap.add_argument(
        "--scene-onnx",
        default="",
        help="Scene-net ONNX path. Empty uses models/e2e_scene.onnx.",
    )
    ap.add_argument(
        "--scene-ckpt",
        default="",
        help="Load a train_scene epoch .npz and run SceneNet on the live camera frames the checkpoint lists (all 8 for an 8-cam ckpt; CPU). "
        "Default is shadow: draw lane_gt, block engage, never actuate. "
        "Pass --scene-ckpt-drive to let lane_x steer through the modular controller.",
    )
    ap.add_argument(
        "--scene-ckpt-drive",
        action="store_true",
        help="Opt-in: feed --scene-ckpt lane_x into the modular lateral controller. "
        "Heartbeat, AEB/CIPV, and the confidence veto stay live. Shadow remains the default. "
        "Never feeds ctl-cond.",
    )
    ap.add_argument(
        "--scene-ckpt-drive-speed",
        type=float,
        default=15.0,
        help="Conservative speed cap in m/s while --scene-ckpt-drive is on (default 15).",
    )
    ap.add_argument(
        "--live-long-side",
        type=int,
        default=0,
        help="Override hardware.yaml live_input_long_side (pixels). 0 keeps the yaml value. "
        "320-480 lowers camera resolution to raise loop Hz.",
    )
    ap.add_argument(
        "--clip-pre-s",
        type=float,
        default=0.0,
        help="Seconds of ring buffer kept before a clip trigger (0 = default 4). "
        "Use ~90 to capture a continuous minute-plus drive.",
    )
    ap.add_argument(
        "--clip-post-s",
        type=float,
        default=0.0,
        help="Seconds after a clip trigger before flush (0 = default 2).",
    )
    ap.add_argument(
        "--no-engage",
        action="store_true",
        default=os.environ.get("GVD_NO_ENGAGE", "").strip().lower() in ("1", "true", "yes"),
        help="Hard engage disable (or GVD_NO_ENGAGE=1): engage is impossible whatever the keys, UI, "
        "bot file or --force-engage say. For captures.",
    )
    ap.add_argument(
        "--cam-age-baseline",
        action="store_true",
        help="Capture baseline, cam-age model OFF: log the per-tick cam_age telemetry with the hold off. "
        "With a non-age scene model (e.g. the default main-only one) it is that model; a gvd_cam_age=1 "
        "model gets main-only ages.",
    )
    ap.add_argument(
        "--run-seconds",
        type=float,
        default=0.0,
        help="Stop the supervisor loop after this many seconds (0 = run until stopped). For captures.",
    )
    ap.add_argument(
        "--no-conf-gate",
        action="store_true",
        default=False,
        help="Opt-in: do not let low perception/lane/path confidence block Engage "
        "or force a hold/stop. The model keeps steering so you can watch what it "
        "does (sim toy). AEB, heartbeat, frame-staleness, missing-frame stops, "
        "user disengage, and Soft Esc stay on. Default off (today's vetoes).",
    )
    ap.add_argument(
        "--max-frame-age-ms",
        type=float,
        default=DEFAULT_MAX_FRAME_AGE_MS,
        help="Do not drive on a camera frame older than this (default 300). "
        "The tick is captioned STALE and logged. Heartbeat, AEB, and engage are unchanged.",
    )
    from python.train.model_size import add_model_size_args

    add_model_size_args(ap)
    ap.add_argument(
        "--route-graph",
        default=os.environ.get("GVD_ROUTE_GRAPH", ""),
        help="Optional road-graph JSON for GPS route intent (intent_from_pose). "
        "Empty keeps follow. Also GVD_ROUTE_GRAPH.",
    )
    ap.add_argument(
        "--route-level",
        default=os.environ.get("GVD_ROUTE_LEVEL", ""),
        help="Level key when --route-graph has multiple levels (or GVD_ROUTE_LEVEL).",
    )
    return ap


def echo_rates_path() -> Path:
    """#130 per-session echo rate summary, next to gvd_state.json."""
    return state_path().with_name("gvd_echo_rates.json")


def _persist_echo_rates(summary: dict, when: str) -> None:
    """Print and save the session's echo rate summary (telemetry only; never raises)."""
    try:
        print(f"[GVD] echo rates ({when}): {summary}", flush=True)
        atomic_write_json(echo_rates_path(), {**summary, "written_at": when, "wall": time.time()})
    except Exception:
        pass


def main(clock=None) -> None:
    """`clock` is test-only (scripts/gvd_clock_child.py). None keeps every stdlib clock call."""
    args = build_parser().parse_args()
    args.max_frame_age_ms = require_max_frame_age_ms(args.max_frame_age_ms)
    if bool(getattr(args, "no_conf_gate", False)):
        from python.runtime.conf_gate import STARTUP_WARNING

        print(STARTUP_WARNING, flush=True)
    route_graph = load_route_graph(getattr(args, "route_graph", None), getattr(args, "route_level", None))
    from python.train.model_size import PresetBudgetError, plan_from_namespace

    try:
        size_plan = plan_from_namespace(args, detect=None)
    except PresetBudgetError as exc:
        print(f"[GVD] model-size: {exc}", flush=True)
        raise SystemExit(2)
    except Exception as exc:
        print(f"[GVD] model-size: {exc}; staying on small", flush=True)
        size_plan = None
    else:
        from python.train.model_size import _sizing_requested

        if _sizing_requested(args):
            print(size_plan.line, flush=True)
            for warning in size_plan.warnings:
                print(f"[GVD] model-size warning: {warning}", flush=True)
        else:
            print("[GVD] model-size small (default)", flush=True)
        if str(getattr(args, "model_size", "small")) == "auto":
            from python.train.model_size import apply_runtime_knobs, detect_gpu

            seen = detect_gpu()
            for note in apply_runtime_knobs(seen.capability, seen.name, enabled=True):
                print(f"[GVD] model-size {note}", flush=True)
        asked = int(getattr(args, "live_input_long_side", 0) or 0)
        if asked > 0 and int(getattr(args, "live_long_side", 0) or 0) <= 0:
            args.live_long_side = asked
        elif (
            str(getattr(args, "model_size", "small")) == "auto"
            and int(getattr(args, "live_long_side", 0) or 0) <= 0
            and asked <= 0
        ):
            args.live_long_side = int(size_plan.long_side)
    scene_ckpt_path = str(getattr(args, "scene_ckpt", "") or "").strip()
    if bool(getattr(args, "scene_ckpt_drive", False)) and not scene_ckpt_path:
        print("[GVD] --scene-ckpt-drive requires --scene-ckpt <epoch.npz>", flush=True)
        raise SystemExit(2)
    drive_log_path = str(getattr(args, "drive_log", "") or "").strip()
    if bool(getattr(args, "drive_log_gt", False)) and not drive_log_path:
        print("[GVD] --drive-log-gt requires --drive-log PATH", flush=True)
        raise SystemExit(2)
    if scene_ckpt_path and not bool(getattr(args, "scene_ckpt_drive", False)):
        args.no_engage = True

    from python.data.data_root import DataDriveError, ensure_cache_dirs

    try:
        ensure_cache_dirs()
    except DataDriveError as exc:
        print(f"[GVD] {exc}", flush=True)
        raise SystemExit(2)

    scene_ckpt = None
    if str(getattr(args, "scene_ckpt", "") or "").strip():
        from python.train.scene_ckpt_runtime import SceneCkptRuntime

        try:
            pinned = "small" if size_plan is None else size_plan.preset
            scene_ckpt = SceneCkptRuntime(args.scene_ckpt, requested_preset=pinned)
            if str(getattr(args, "model_size", "small")) == "auto" and size_plan is not None:
                from python.train.model_size import prepare_backend

                wrapped, used, notes = prepare_backend(scene_ckpt.net, size_plan.backend)
                scene_ckpt.net = wrapped
                for note in notes:
                    print(f"[GVD] model-size backend: {note}", flush=True)
                if used != "eager":
                    print(f"[GVD] model-size backend {used}", flush=True)
        except (OSError, ValueError, KeyError) as exc:
            print(f"[GVD] scene-ckpt: {exc}", flush=True)
            raise SystemExit(2)
        if bool(getattr(args, "scene_ckpt_drive", False)):
            print(
                f"[GVD] scene-ckpt DRIVE: {scene_ckpt.path} CPU; "
                "lane_x steers via the modular controller; "
                f"speed cap {float(args.scene_ckpt_drive_speed):.1f} m/s; "
                "engage allowed; AEB/veto/heartbeat live",
                flush=True,
            )
        else:
            print(
                f"[GVD] scene-ckpt shadow: {scene_ckpt.path} CPU; "
                "engage blocked; prediction never actuates",
                flush=True,
            )

    if args.vision_only:
        os.environ["GVD_VISION_ONLY"] = "1"

    # Product bus matches the running backend (Python default is Drive/retail).
    if args.tech_hold or args.tech_probe or args.backend == "beamngpy":
        os.environ["GVD_BEAMNG"] = "1"
        os.environ["GVD_BACKEND"] = "beamngpy"
    elif args.backend == "window":
        os.environ["GVD_BACKEND"] = "window"

    if args.tech_hold:
        from python.sensors.tech import run_tech_hold

        raise SystemExit(run_tech_hold())

    if args.tech_probe:
        raise SystemExit(run_probe())

    if args.smoke:
        out = smoke(use_perception=True)
        # M4 dry-run: no BeamNG/QSV required
        rec = ClipRecorder(dry_run=True, encode_prefer="cpu", hz=args.hz)
        import numpy as np

        fake = np.zeros((240, 320, 3), dtype=np.uint8)
        for i in range(8):
            rec.push(fake, {"engaged": True, "planner": {"aeb": "off"}, "ego": {}}, now=time.time() + i * 0.05)
        path = rec.flush("smoke")
        # M5: stub E2E + shadow fields into state
        e2e = make_e2e()
        cfg = load_shadow_config()
        tick = shadow_tick(
            policy=args.policy,
            engaged=False,
            heartbeat_ok=True,
            path_debug_preview=True,
            allow_preview_drive=False,
            path_ego=None,
            planner={"aeb": "off", "target_v": None},
            ego_speed_mps=None,
            lane_conf=0.0,
            path_conf=0.0,
            seq=0,
            e2e_policy=e2e,
            main_bgr=fake,
            wide_bgr=fake,
            cfg=cfg,
        )
        # Keep the perception smoke state (tracks, lanes, signs, stub road model) and add the
        # M5 fields to it, instead of replacing it with a blank default_state.
        st = read_state() or default_state()
        st["policy"] = args.policy
        st["engaged"] = False
        st["shadow"] = {
            "steer": tick.shadow.get("steer", 0.0),
            "throttle": tick.shadow.get("throttle", 0.0),
            "brake": tick.shadow.get("brake", 0.0),
        }
        st["e2e_ok"] = bool(tick.e2e_ok)
        st["veto_reason"] = tick.veto_reason
        st["e2e_backend"] = e2e.backend
        write_state(st)
        print(f"[GVD] smoke frame -> {out}")
        print(f"[GVD] state -> {state_path()}")
        print(f"[GVD] clip dry-run -> {path} trigger={rec.last_clip_trigger} enc={rec.encoder}")
        print(f"[GVD] M5 policy={args.policy} e2e={e2e.name} shadow={st['shadow']} veto={st['veto_reason']}")
        return

    # Ego speed is known only from an echo that advanced in THIS session. Take the baseline
    # seq now, before backend and model init: whatever the mod echoes after this is new.
    session_echo = SessionEcho()
    session_echo.baseline(read_ego_feedback())

    backend_name = resolve_backend_name(None if args.backend == "auto" else args.backend)
    hw = probe(backend=backend_name)
    print(hw.boot_line())
    if hw.is_retail:
        print(
            "[GVD] RETAIL PATH: 1-cam window capture only (main/cam_main); other cam_health stay missing. "
            "Drive = gvd_cmd.json -> mod Lua on the player vehicle. 8-cam rig + direct control = BeamNG.tech + BeamNGpy."
        )
    reason = refuse_live_start(hw, vision_only=args.vision_only)
    if reason:
        print(f"[GVD] REFUSE: {reason}")
        raise SystemExit(1)

    if backend_name == "beamngpy":
        from python.sensors.tech import tech_hold_gate

        # Wait gate before any camera open or unique-frame Hz.
        # tech_hold_gate logs phase=attach / phase=Hello / phase=wait-gate.
        hold = tech_hold_gate(retain=True)
        if not hold.proceed:
            print(f"[GVD] REFUSE: {hold.note}")
            print(
                "[GVD] Tech hold failed before vision. Unique-frame Hz is not measured. "
                "One starter: install-root BeamNG.tech.exe -tcom -console -gfx vk already up, "
                "mod loaded, vehicle spawned. Attach only (GVD_TECH_LAUNCH=0). "
                "Hello timeout is REFUSE and is not a missing vehicle. "
                "Do not kill BeamNG.tech or CrashSender."
            )
            raise SystemExit(1)

    long_side = None
    if int(getattr(args, "live_long_side", 0) or 0) > 0:
        long_side = int(args.live_long_side)
        if long_side < 160 or long_side > 1920:
            print(f"[GVD] --live-long-side {long_side} is out of range (160-1920)", flush=True)
            raise SystemExit(2)
        print(f"[GVD] live_input_long_side={long_side} (--live-long-side)", flush=True)
    backend = make_backend(backend_name if args.backend != "auto" else backend_name, long_side=long_side)
    if scene_ckpt is not None and hasattr(backend, "set_needed_cameras"):
        # The ckpt's own cams: all 8 for an 8-cam ckpt (pinned by scripts/test_scene_ckpt_8cam.py).
        needed = tuple(getattr(scene_ckpt, "cams", ()) or ("main",))
        backend.set_needed_cameras(needed)
        print(
            f"[GVD] capture cameras={','.join(needed)} (active model; other rig cameras stay off)",
            flush=True,
        )
    backend.open()
    from python.sensors.tech import exit_if_tech_connect_failed

    exit_if_tech_connect_failed(backend, backend_name)
    perc = ModularPerception(allow_synthetic=args.allow_synthetic_detect, clock=clock)
    perc.lane_selector = build_lane_selector(args)
    e2e_policy = make_e2e()
    ui = VizUI()
    ui.record_browser = _ask_strip_folder
    ui.debug.detector_id = str(args.detector or "auto")
    ui.debug.e2e_id = str(args.e2e_model or "auto")
    models_rt = ModelRuntime(detector_id="", e2e_id="")
    perc, e2e_policy, model_notes = models_rt.sync(
        ui.debug, perc, e2e_policy, allow_synthetic=bool(args.allow_synthetic_detect)
    )
    for note in model_notes:
        print(f"[GVD] {note}")

    vehicle = getattr(backend, "vehicle", None)
    bng = getattr(backend, "bng", None)
    if vehicle is not None and not getattr(backend, "session", None):
        attach_electrics(vehicle, bng)
    actuator = make_actuator(vehicle, prefer_beamngpy=True)
    if backend_name == "beamngpy" and actuator.name != "beamngpy":
        print(
            "[GVD] Tech did not yield a vehicle.control handle; falling back to cmd_json "
            "(mod Lua). Cameras may still be missing until a vehicle is spawned."
        )
    _ctrl_yaml = _load_control_yaml()
    shadow_cfg = load_shadow_config(_ctrl_yaml)
    override_cfg = load_override_config(_ctrl_yaml)
    override = OverrideDetector(override_cfg)
    # Retail echo freshness: the filter only eats new echoes; a frozen or pre-contract echo
    # disengages / refuses instead of reading as "no override".
    echo_gate = EchoGate()
    echo_rates = EchoRateMeter()  # #130: tick vs echo rate, telemetry only
    echo_fault_prev: str | None = None

    allow_nvenc = args.encode == "nvenc"
    if args.encode == "nvenc":
        prefer = "nvenc"
    elif args.encode == "cpu":
        prefer = "cpu"
    else:
        prefer = "qsv"
    rec_pre = float(getattr(args, "clip_pre_s", 0.0) or 0.0)
    rec_post = float(getattr(args, "clip_post_s", 0.0) or 0.0)
    recorder = ClipRecorder(
        encode_prefer=prefer,
        allow_nvenc=allow_nvenc,
        hz=args.hz,
        dry_run=False,
        **({"pre_s": rec_pre} if rec_pre > 0 else {}),
        **({"post_s": rec_post} if rec_post > 0 else {}),
    )
    if rec_pre > 0 or rec_post > 0:
        print(
            f"[GVD] clip ring pre_s={recorder.pre_s:.1f} post_s={recorder.post_s:.1f}",
            flush=True,
        )

    print(f"[GVD] camera backend={backend.name} detector={perc.detector.name} actuator={actuator.name}")
    ident0 = bus_identity() if clock is None else bus_identity(now=clock.wall())
    print_py_bus(state_path(), force=True)
    if not ident0.matched:
        print(f"[GVD] link=MISMATCH {ident0.note} — refuse actuation. Steam GELua does not inherit GVD_DOCS_DIR.")
    if actuator.name == "cmd_json":
        print(
            "[GVD] actuator=cmd_json: Documents/GVD/gvd_cmd.json -> gvd_main.applyCmdJson -> player vehicle "
            "(input.event secondary Direct Drive wheel+pedals, source=gvd). Ego speed/inputs echo back via gvd_ego.json; "
            "cmd_applied is claimed only on a fresh Lua ack."
        )
    print(f"[GVD] M5 policy={args.policy} e2e={e2e_policy.name} (modular vetoes E2E; shadow writes both)")
    print(f"[GVD] clip encoder={recorder.encoder} (qsv prefer; never default nvenc)")
    print(f"[GVD] state path: {state_path()}")
    print("[GVD] Vision-only inference: RGB + ego kinematics + GPS nav hint. "
          "LiDAR/radar/IMU extras are Foxglove / future fusion only; the corridor planner ignores them. "
          "Pin is not a route.")
    print("[GVD] M3: no drive on preview unless --allow-preview-drive; engage via Alt+G (gvd_engage.json).")
    print("[GVD] M4: clips on disengage / AEB / near-miss / key C. Live QSV UNPROVEN until Windows smoke.")
    print(
        f"[GVD] player override on the steer residual: enter {override_cfg.steer_enter:.3f} / "
        f"exit {override_cfg.steer_exit:.3f} held {override_cfg.steer_hold_ms:.0f}ms, spike "
        f"{override_cfg.steer_spike:.2f}, lpf {override_cfg.lpf_tau_ms:.0f}ms (force-feedback "
        f"noise must not disengage; live FFB UNPROVEN). Pedals tight: brake "
        f"{override_cfg.brake_enter:.2f} / throttle {override_cfg.throttle_enter:.2f}."
    )
    if args.allow_preview_drive:
        print("[GVD] WARNING: --allow-preview-drive is ON")

    sensors_cfg = load_sensors_config()
    if args.foxglove:
        fox_cfg = dict(sensors_cfg.get("foxglove") or {}) if isinstance(sensors_cfg.get("foxglove"), dict) else {}
        fox_cfg["enabled"] = True
        sensors_cfg["foxglove"] = fox_cfg
    extras = ExtraSensors(sensors_cfg)
    fox = FoxgloveBridge(sensors_cfg)

    cpp_viz = start_cpp_viz(args)
    rv_client = start_reality_view(args)
    rl_tags = None
    if getattr(args, "rl_live_tags", False) is True:
        try:
            from python.viz.rl_live_tags import SIDECAR_NAME, SupervisorRLTags

            tag_path = getattr(args, "rl_tags_file", None)
            if not tag_path:
                from python.runtime.paths import gvd_docs_path

                tag_path = str(gvd_docs_path() / SIDECAR_NAME)
            rl_tags = SupervisorRLTags(tag_path)
            print("[GVD] rl tags: enabled", flush=True)
        except Exception as exc:  # noqa: BLE001 - viz never stops the supervisor
            print(f"[GVD] rl tags: off ({type(exc).__name__})", flush=True)
    win = "GVD VISION" if args.viz else None
    view_choice = resolve_main_view(args)
    if win is not None:
        print(f"[GVD] viz main view: {view_choice.view}" + (f" ({view_choice.note})" if view_choice.note else ""), flush=True)
    viz_screen_active = str(args.viz_screen)
    viz_note = ""
    if win:
        import cv2

        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, STAGE_W + ui.nerd_width, STAGE_H)
        viz_note = place_opencv_window(win, screen=args.viz_screen, fullscreen=bool(args.viz_fullscreen))

        def _on_mouse(event, x, y, flags, param):
            if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
                return
            # Highgui already mapped this point through the resized client
            # into the image last shown. getWindowImageRect is that client
            # (screen origin + client size). Do not scale the point again.
            img_w = STAGE_W + (ui.nerd_width if ui.show_nerd and 0 not in ui.layers else 0)
            img_h = STAGE_H
            window_rect = None
            try:
                rect = cv2.getWindowImageRect(win)
                window_rect = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
            except Exception:
                window_rect = None
            ix, iy = image_point_from_window_mouse(
                int(x), int(y), image_wh=(img_w, img_h), window_rect=window_rect,
            )
            if event == cv2.EVENT_MOUSEMOVE:
                ui.handle_hover(ix, iy, stage_w=STAGE_W)
                return
            ui.handle_click(ix, iy, stage_w=STAGE_W)

        cv2.setMouseCallback(win, _on_mouse)

    session_start = time.time()
    policy_active = args.policy
    frame_i = 0
    cmd_seq = 0
    cam_hz_ema = 0.0
    loop_hz_ema = 0.0
    last_cam_t = time.perf_counter()
    last_loop_t = time.perf_counter()
    if clock is not None:
        last_cam_t = last_loop_t = clock.perf()
    # Engage ON counts only on an off->on edge seen this session: a latch or bot file that is
    # already on at start belongs to an earlier session and is refused (latched_before_start).
    latch_seen_off = False
    bot_seen_off = False
    prev_requested = False
    ego_refusal_prev = None
    last_refusal_reason = "none"
    prev_force = bool(args.force_engage)
    prev_preview = bool(args.allow_preview_drive)
    prev_engaged = False
    bot_engage = BotEngage()
    prev_bot = False
    engage_arm_mono: float | None = None
    review_cap = ReviewCapture()
    lane_steer = LaneSteerState()
    launch_guard = LaunchGuard()
    gt_log = None
    drive_log = None
    drive_gt = None
    if gt_log_enabled(bool(args.gt_log)) or args.lane_source == "gt":
        gt_log = GroundTruthLogger.open()
        print(f"[GVD] ground truth -> {gt_log.path}", flush=True)
    if drive_log_path:
        from python.debug.drive_log import DriveLog, PaintLaneGt

        drive_log = DriveLog(drive_log_path)
        print(f"[GVD] drive log -> {drive_log.path}", flush=True)
        # A --scene-onnx model's label frame is read from its ONNX metadata after it loads (below).
        if bool(getattr(args, "drive_log_gt", False)) and not (scene_ckpt is None and args.lane_source == "scene"):
            ckpt_origin = None
            if scene_ckpt is not None:
                ckpt_origin = str((getattr(scene_ckpt, "meta", None) or {}).get("gvd_gt_origin") or "") or None
            drive_gt = PaintLaneGt(origin=ckpt_origin)
            drive_gt.load(bng)
            print("[GVD] drive-log GT: painted 8 m center, log only", flush=True)
    capture_slot = LatestFrameSlot()
    capture_pump: CapturePump | None = None
    age_window = AgeWindow()
    try:
        pressure_mon = None
        scene_lane = None
        scene_guard = None
        # Hold-last side cameras (a gvd_cam_age=1 scene model on BeamNG).
        cam_age_live = False
        # cam_age telemetry: the hold, or its --cam-age-baseline (cam-age model off).
        cam_age_log = False
        respawn_watch = RespawnWatch()
        # poll_vehicle handing back last-good (coalesced) ego: counted every tick;
        # engaged past one tick it takes the existing heartbeat_stale stop.
        stale_ego = StaleEgo()
        lane_head_seen = None
        prev_main_frame = None
        would_skip_control = False
        compose_ms = 0.0
        detector_seen = None
        if args.no_engage:
            print("[GVD] engage HARD-disabled (--no-engage / GVD_NO_ENGAGE): no key, UI or file can engage", flush=True)
        run_deadline = time.monotonic() + float(args.run_seconds) if float(args.run_seconds) > 0 else None
        if args.lane_source == "scene":
            from python.train.scene_lane_runtime import SceneLaneGuard, SceneLaneRuntime

            # SceneInputShapeError at load refuses Engage; mid-drive it is a HOLD.
            scene_guard = SceneLaneGuard()
            # A gvd_cam_age=1 model needs the 8 per-camera hold ages. Only the
            # BeamNG backend can feed them (all 8 cameras streamed, filtered by
            # the recorder's CameraSchedule); anything else refuses such a model.
            feeds_cam_age = bool(getattr(backend, "can_feed_cam_age", False))
            scene_lane = scene_guard.load(
                functools.partial(SceneLaneRuntime, feeds_cam_age=feeds_cam_age), args.scene_onnx or None
            )
            age_model = bool(getattr(scene_lane, "cam_age", False))
            if (age_model or args.cam_age_baseline) and scene_lane is not None and scene_guard.refused is None:
                cam_age_log = True
                # Per-camera read status / read ms and main_age_ms on the telemetry line.
                enable_read_log = getattr(backend, "enable_read_log", None)
                if callable(enable_read_log):
                    enable_read_log()
                if args.cam_age_baseline:
                    print("[GVD] cam-age: baseline, cam-age model OFF (hold off, telemetry only)", flush=True)
                else:
                    backend.enable_live_hold()
                    cam_age_live = True
                    print(
                        "[GVD] cam-age: all 8 cameras streamed every tick; side cameras held through the "
                        "recorder's CameraSchedule (ages logged per tick as '[GVD] cam_age')",
                        flush=True,
                    )
                try:
                    model_meta = dict(scene_lane.session.get_modelmeta().custom_metadata_map)
                except Exception:
                    model_meta = {}
                print(
                    f"[GVD] cam-age model gvd_cam_age={model_meta.get('gvd_cam_age', 'na')} "
                    f"cams={len(getattr(scene_lane, 'cams', ()) or ())} "
                    f"capture_untrained={model_meta.get('gvd_capture_untrained', '0')} "
                    f"hold={'on' if cam_age_live else 'off'} engage_disabled={int(bool(args.no_engage))}",
                    flush=True,
                )
                try:
                    scene_providers = ",".join(scene_lane.session.get_providers())
                except Exception:
                    scene_providers = "na"
                print(f"[GVD] cam-age providers scene={scene_providers}", flush=True)
            if scene_guard.refused is not None:
                print(f"[GVD] REFUSE ENGAGE: lane source=scene {scene_guard.refused}", flush=True)
            else:
                print(
                    f"[GVD] lane source=scene onnx={scene_lane.path} ready={scene_lane.ready} ({scene_lane.reason})",
                    flush=True,
                )
        elif args.lane_source == "gt":
            print("[GVD] lane source=gt road-network center at 8 m", flush=True)
        if drive_log is not None:
            from python.debug.drive_log import PaintLaneGt, repo_commit, shadow_header
            from python.debug.gt_logger import current_level

            onnx_meta: dict = {}
            if args.lane_source == "scene" and getattr(scene_lane, "session", None) is not None:
                try:
                    onnx_meta = dict(scene_lane.session.get_modelmeta().custom_metadata_map)
                except Exception:
                    onnx_meta = {}
            if bool(getattr(args, "drive_log_gt", False)) and drive_gt is None:
                # Same frame the scene net was trained in (E0 stamp), else the ref node.
                drive_gt = PaintLaneGt(origin=str(onnx_meta.get("gvd_gt_origin") or "") or None)
                drive_gt.load(bng)
                print("[GVD] drive-log GT: painted 8 m center, log only", flush=True)
            try:
                level = current_level(bng)
            except Exception:
                level = None
            drive_log.write(
                shadow_header(
                    level=level,
                    model_path=getattr(scene_lane, "path", None) if args.lane_source == "scene" else None,
                    onnx_meta=onnx_meta,
                    model_cams=getattr(scene_lane, "cams", ()) if args.lane_source == "scene" else (),
                    no_engage=bool(args.no_engage),
                    declared_driver=str(getattr(args, "declared_driver", "") or "") or None,
                    gt_origin=None if drive_gt is None else drive_gt.origin_label(),
                    commit=repo_commit(ROOT),
                )
            )
        active_preset = "small" if size_plan is None else size_plan.preset
        last_pressure = time.perf_counter()
        last_infer_ms = None
        pressure_target = float(getattr(args, "target_hz", 10.0) or 10.0)
        pressure_limit = None if size_plan is None else size_plan.limit_ms
        if getattr(args, "max_infer_ms", None):
            pressure_limit = float(args.max_infer_ms)
        pressure_mon = None
        try:
            from python.train.model_size import GpuPressureMonitor

            pressure_mon = GpuPressureMonitor(interval_s=5.0)
            pressure_mon.start()
        except Exception as exc:
            print(f"[GVD] model-size pressure monitor skipped: {exc}", flush=True)
        prev_nav: dict[str, Any] = {}
        if clock is None:
            # Capture stays off the control thread. The slot keeps one frame;
            # a slower infer loop drops the ones it did not take. The step
            # clock used by tests stays synchronous so a tick is one grab.
            capture_pump = CapturePump(capture_slot, backend.grab, idle_s=0.002)
            capture_pump.start()
        while True:
            steer_law = None
            if run_deadline is not None and time.monotonic() >= run_deadline:
                print(f"[GVD] --run-seconds {float(args.run_seconds):g} reached; stopping", flush=True)
                break
            loop_t0 = time.perf_counter()
            if clock is not None:
                loop_t0 = clock.perf()
            tick_dt: float | None = None
            if frame_i > 0:
                dt_loop = max(1e-6, loop_t0 - last_loop_t)
                tick_dt = dt_loop
                loop_hz_ema = ema_hz(loop_hz_ema, 1.0 / dt_loop)
            last_loop_t = loop_t0

            # In-game GVD app requests ride on the existing prefs file (no second bus).
            prefs = _read_ui_prefs()
            if _ui_request_is_live(prefs, session_start):
                want_policy = str(prefs.get("policy") or "").lower()
                if want_policy in ("modular", "e2e", "shadow") and want_policy != policy_active:
                    policy_active = want_policy
                    print(f"[GVD] policy -> {policy_active} (in-game GVD app; modular veto unchanged)")
                want_screen = str(prefs.get("viz_screen") or "").strip().lower()
                if win is not None and want_screen and want_screen != viz_screen_active:
                    viz_screen_active = want_screen
                    viz_note = place_opencv_window(
                        win, screen=want_screen, fullscreen=bool(args.viz_fullscreen)
                    )

            t_grab = time.perf_counter()
            if capture_pump is not None:
                held = capture_slot.take()
                if held is None and capture_slot.wait(0.05):
                    held = capture_slot.take()
                if held is None:
                    bundle = CameraFrameBundle(
                        backend=getattr(backend, "name", "stub"),
                        note="capture: waiting",
                    )
                else:
                    bundle = held.payload
            else:
                bundle = backend.grab()
            grab_ms = float(getattr(bundle, "grab_ms", 0.0) or 0.0)
            if grab_ms <= 0:
                grab_ms = (time.perf_counter() - t_grab) * 1000.0
            # Take-time age feeds the speed cap. The drive decision is recomputed
            # immediately before gate_drive_command, after AEB has already run
            # on this same bundle.
            frame_age_s_cap = bundle_frame_age_s(bundle)
            grab_phase = int(getattr(bundle, "grab_phase", -1))
            grab_poll_free = bool(getattr(bundle, "grab_poll_free", True))
            main = bundle.main_bgr()
            unique_gpu_n = int(getattr(bundle, "unique_gpu_n", 0) or 0)
            now = time.perf_counter()
            if frame_i > 0:
                dt_cam = max(1e-6, now - last_cam_t)
                cam_hz_ema = ema_hz(cam_hz_ema, unique_frame_hz_inst(unique_gpu_n, dt_cam))
            last_cam_t = now

            steer = 0.0
            ego_source = "none"
            ego_fb = None
            vdata = None
            if hasattr(backend, "poll_vehicle"):
                try:
                    vdata = backend.poll_vehicle()
                except Exception:
                    vdata = None
            ego_stale = stale_ego.observe(vdata)
            if time.perf_counter() - last_pressure >= 5.0:
                last_pressure = time.perf_counter()
                try:
                    from python.train.model_size import drive_loop_pressure_tick

                    game_fps = getattr(vdata, "fps", None) if vdata is not None else None
                    nxt, stepped, why = drive_loop_pressure_tick(
                        pressure_mon,
                        active_preset,
                        game_fps=game_fps,
                        infer_ms=last_infer_ms,
                        loop_hz=loop_hz_ema if frame_i > 0 else None,
                        max_infer_ms=pressure_limit,
                        target_hz=pressure_target,
                    )
                    if stepped and nxt != active_preset:
                        print(
                            f"[GVD] model-size step-down {active_preset} -> {nxt}: {why}. "
                            "The loaded net stays up; the next launch uses the smaller size.",
                            flush=True,
                        )
                        active_preset = nxt
                except Exception as exc:
                    print(f"[GVD] model-size step-down skipped: {exc}", flush=True)
            if cam_age_live:
                # A respawn or reset drops every held side frame; this tick's grab
                # (taken before the edge was seen) keeps main only.
                respawn = respawn_watch.observe(vdata, tick_dt, mono=time.monotonic())
                if respawn is not None:
                    backend.reset_live_hold()
                    scrub_after_respawn(bundle)
                    print(f"[GVD] cam-age: respawn ({respawn}); hold reset, side cameras black until a new frame is stored", flush=True)
            sensors_poll_ms = 0.0
            poll_gps_ms = 0.0
            poll_gps_sent = False
            if vdata is not None:
                sensors_poll_ms = float(getattr(vdata, "sensors_poll_ms", 0.0) or 0.0)
                poll_gps_ms = float(getattr(vdata, "poll_gps_ms", 0.0) or 0.0)
                poll_gps_sent = bool(getattr(vdata, "poll_gps_sent", False))
            el = read_electrics_inputs(vehicle)
            electrics_ms = last_electrics_ms()
            spd, steer_in = el.speed_mps, el.steering_input
            throttle_in, brake_in = el.throttle_input, el.brake_input
            yaw_rate = 0.0
            accel = 0.0
            if vdata is not None and vdata.connected:
                if vdata.speed_mps is not None:
                    spd = vdata.speed_mps
                if vdata.steering_input is not None:
                    steer_in = vdata.steering_input
                if vdata.throttle_input is not None:
                    throttle_in = vdata.throttle_input
                if vdata.brake_input is not None:
                    brake_in = vdata.brake_input
                if vdata.yaw_rate is not None:
                    yaw_rate = float(vdata.yaw_rate)
                if vdata.accel is not None:
                    accel = float(vdata.accel)
            if spd is not None or steer_in is not None:
                ego_source = "beamngpy"
            if vehicle is None:
                # Retail: the mod echoes electrics (wheelspeed, inputs) through gvd_ego.json.
                ego_fb = read_ego_feedback() if clock is None else read_ego_feedback(now=clock.wall())
                if ego_fb is not None and ego_fb.fresh:
                    spd, steer_in = ego_fb.speed_mps, ego_fb.steering_input
                    throttle_in, brake_in = ego_fb.throttle_input, ego_fb.brake_input
                    ego_source = "lua"
                    if ego_fb.yaw_rate is not None:
                        yaw_rate = float(ego_fb.yaw_rate)

            session = getattr(backend, "session", None)
            extras_bundle = extras.poll(vdata=vdata, ego_fb=ego_fb, session=session)
            extras_bundle.foxglove = fox.note if fox.enabled else "off"
            fox.publish(extras_bundle, frames=getattr(bundle, "frames", None))
            write_sensors_snapshot(extras_bundle)
            nav_now = prev_nav if isinstance(prev_nav, dict) else {}
            route_intent_result = live_route_intent(route_graph, vdata, extras_bundle, nav_now, ego_fb)

            # The one rule: ego speed is this session's fresh measurement, or None.
            if vehicle is None:
                session_echo.observe(ego_fb=ego_fb, now=time.monotonic())
                ego = resolve_ego(
                    echo_status=session_echo.status,
                    echo_speed_mps=session_echo.speed_mps,
                    tech_speed_mps=None,
                    tech_stale=None,
                )
            else:
                ego = resolve_ego(
                    echo_status=None,
                    echo_speed_mps=None,
                    tech_speed_mps=spd,
                    tech_stale=stale_ego.blocks_drive(True),
                )
            ego_v = ego.mps
            if steer_in is not None:
                steer = float(steer_in) * 30.0

            perc, e2e_policy, model_notes = models_rt.sync(
                ui.debug, perc, e2e_policy, allow_synthetic=bool(args.allow_synthetic_detect)
            )
            for note in model_notes:
                print(f"[GVD] {note}", flush=True)
            if cam_age_log and getattr(perc.detector, "name", None) != detector_seen:
                detector_seen = getattr(perc.detector, "name", None)
                print(f"[GVD] cam-age providers detector={detector_runtime(perc.detector)}", flush=True)

            # Loaded detector / lanes / planner / E2E shadow run every tick, engaged or not.
            # The stitch is this grab only: eight cameras, one timestamp.
            rig_view = (
                stitch_frames(bundle_tick_frames(bundle), canonical_warp=True)
                if bool(getattr(args, "canonical_warp", False))
                else stitch_frames(bundle_tick_frames(bundle))
            )
            pout = perc.tick(
                main,
                stitch_bgr=rig_view.bgr,
                ego_speed_mps=ego_v,
                steer_deg=steer,
                yaw_rate=yaw_rate,
                dt_s=tick_dt,
                lane_strip=lane_strip_for(perc, bundle),
            )
            pout = apply_to_perception(ui.debug, pout)
            lane_head_seen = log_lane_head_change(lane_head_seen, getattr(pout, "lane_head", None))

            if ui.debug.force_engage and not prev_force:
                print("[GVD] DEBUG force engage ON (sim toy; not Alt+G)", flush=True)
            if (not ui.debug.force_engage) and prev_force and not args.force_engage:
                print("[GVD] DEBUG force engage off", flush=True)
            if ui.debug.allow_preview and not prev_preview:
                print("[GVD] DEBUG drive-on-preview ON", flush=True)
            prev_force = bool(ui.debug.force_engage)
            prev_preview = bool(ui.debug.allow_preview)

            bot_on = bot_engage.poll() if clock is None else bot_engage.poll(now=clock.wall())
            if bot_on and not prev_bot:
                print("[GVD] bot engage ON (gvd_bot_engage.json)", flush=True)
            elif prev_bot and not bot_on:
                print("[GVD] bot engage off", flush=True)
            prev_bot = bot_on
            latch_on = (read_engage_flag(default=False) if clock is None
                        else read_engage_flag(default=False, now=clock.wall()))
            if not latch_on:
                latch_seen_off = True
            if not bot_on:
                bot_seen_off = True
            # --force-engage and the debug panel bit are this session's own requests.
            fresh_request = (
                bool(args.force_engage)
                or bool(ui.debug.force_engage)
                or (latch_on and latch_seen_off)
                or (bot_on and bot_seen_off)
            )
            requested = bool(args.force_engage) or bool(ui.debug.force_engage) or latch_on or bot_on
            if requested and not prev_requested:
                last_refusal_reason = "none"  # a new engage attempt clears the sticky reason
            prev_requested = requested
            engaged = requested
            if args.no_engage:
                engaged = False  # hard disable: nothing above can engage
            ident = bus_identity() if clock is None else bus_identity(now=clock.wall())
            if not ident.matched:
                engaged = False
                # Refuse actuation. Do not guess Drive vs Tech or honor a Python-only override.
            # One unknown-ego handler: no fresh speed this session (or an old latch) refuses
            # or disengages by name and releases the car (throttle 0, brake 0).
            ego_refusal = None
            if engaged:
                allow, why = engage_gate(True, fresh_request, ego)
                if not allow:
                    ego_refusal = why
                    if latch_on or bot_on or why != ego_refusal_prev:
                        bot_engage.clear()
                        write_engage_flag(False, disengage_reason=why)
                    if why != ego_refusal_prev:
                        if why == "lua_echo_outdated":
                            print(f"[GVD] REFUSE ENGAGE: {outdated_message(ego_fb)}", flush=True)
                        elif prev_engaged:
                            print(f"[GVD] DISENGAGED: {why} (ego speed unknown: {ego.why})", flush=True)
                        else:
                            print(f"[GVD] REFUSE ENGAGE: {why} (ego speed unknown: {ego.why})", flush=True)
                    engaged = False
            # A new refusal is flushed to gvd_state on its own tick, like a falling edge.
            refusal_new = ego_refusal is not None and ego_refusal != ego_refusal_prev
            ego_refusal_prev = ego_refusal
            scene_refuse = scene_guard is not None and scene_guard.refused is not None and engaged
            if scene_refuse:
                # The scene graph is the wrong size. Never engage on it, and do not fall back
                # to the pixel lane finder.
                engaged = False
                if (read_engage_flag(default=False) if clock is None
                        else read_engage_flag(default=False, now=clock.wall())) or bot_on:
                    bot_engage.clear()
                    write_engage_flag(False, disengage_reason="scene_input_shape")
            if engaged and not prev_engaged:
                # The tick above may have held a pre-engage one-side center.
                # Refit with the seed gate so that value cannot steer.
                perc.arm_lane_seed()
                pout = perc.tick(
                    main,
                    stitch_bgr=rig_view.bgr,
                    ego_speed_mps=ego_v,
                    steer_deg=steer,
                    yaw_rate=yaw_rate,
                    dt_s=tick_dt,
                    lane_strip=lane_strip_for(perc, bundle),
                )
                pout = apply_to_perception(ui.debug, pout)
            disengage_reason = "none" if ident.matched else "bus_mismatch"
            heartbeat_ok = True
            if stale_ego.blocks_drive(engaged):
                # Stale ego (coalesced poll_vehicle) for more than one tick while
                # engaged: the existing heartbeat_stale stop and disengage.
                heartbeat_ok = False
                print(f"[GVD] stale ego {stale_ego.run} ticks while engaged: heartbeat_stale stop", flush=True)
            allow_preview = bool(args.allow_preview_drive) or bool(ui.debug.allow_preview)
            policy_tick = ui.debug.effective_policy(policy_active)
            if engaged:
                if engage_arm_mono is None:
                    engage_arm_mono = time.monotonic()
                engage_age_s: float | None = time.monotonic() - engage_arm_mono
            else:
                engage_arm_mono = None
                engage_age_s = None
            tick_cfg = ShadowConfig(
                lane_conf_min=float(ui.debug.lane_conf_min),
                steer_disagree_max=shadow_cfg.steer_disagree_max,
                path_conf_min=shadow_cfg.path_conf_min,
                min_accept_hz=shadow_cfg.min_accept_hz,
                engage_hz_grace_s=shadow_cfg.engage_hz_grace_s,
                engage_hz_grace_floor=shadow_cfg.engage_hz_grace_floor,
                no_conf_gate=bool(getattr(args, "no_conf_gate", False)),
            )

            scene_stop = False
            scene_hold = False
            gt_stop = False
            gt_preview = None
            scene_lane_x = None
            scene_conf = None
            if args.lane_source == "gt":
                from python.train.scene_lane_runtime import straight_lane_path

                if gt_log is not None:
                    gt_preview = gt_log.curve_preview(
                        vdata,
                        bng,
                        socket_busy=bool(getattr(bundle, "grab_read_blocked", False)),
                        dt_s=tick_dt,
                    )
                if gt_preview is None:
                    gt_stop = True
                    pout.path_ego = []
                    pout.lane_conf = 0.0
                    pout.path_conf = 0.0
                    pout.lane_source = "gt/stop"
                else:
                    # LATERAL FRAME: GT preview lane_x is about the state pos (ref node).
                    pout.path_ego = straight_lane_path(float(gt_preview.lane_x))
                    pout.lane_conf = 1.0
                    pout.path_conf = 1.0
                    # Not "hold": the stale-speed cap treats that word as a frozen
                    # camera lane and would parking-brake above 6 m/s.
                    pout.lane_source = "gt"
                    pout.path_debug_preview = False
                    pout.frame_age_s = 0.0
            elif scene_lane is not None:
                from python.data.strip_writer import compose_strip
                from python.train.scene_lane_runtime import (
                    scene_lane_decision,
                    straight_lane_path,
                )

                frames = getattr(bundle, "frames", None)
                tick_ages = None
                if bool(getattr(scene_lane, "cam_age", False)):
                    # Hold-last strip and the 8 ages (python.sensors.live_hold).
                    frames, tick_ages = bundle_ages(bundle)
                t_compose = time.perf_counter()
                strip = compose_strip(
                    frames if isinstance(frames, dict) else None,
                    canonical_warp=bool(getattr(args, "canonical_warp", False)),
                )
                compose_ms = (time.perf_counter() - t_compose) * 1000.0
                was_hold = scene_guard.hold is not None
                route_vec = None
                if getattr(scene_lane, "wants_route", False):
                    from python.train.route_cond import runtime_route_vec

                    route_vec = runtime_route_vec(
                        st.get("nav") if isinstance(st.get("nav"), dict) else {}, route_intent_result
                    )
                lane_hat, conf = scene_guard.observe(scene_lane, strip, tick_dt, engaged=engaged, ages=tick_ages, route=route_vec)
                scene_hold = scene_guard.hold is not None
                if scene_hold and not was_hold and engaged:
                    print(f"[GVD] HOLD: scene_input_shape {scene_guard.hold}", flush=True)
                scene_lane_x = lane_hat
                scene_conf = conf
                if scene_lane_decision(lane_hat, conf, no_conf_gate=bool(getattr(args, "no_conf_gate", False))) != "lane":
                    scene_stop = True
                    pout.path_ego = []
                    pout.lane_conf = float(conf)
                    pout.lane_source = "scene/stop"
                else:
                    # LATERAL FRAME: lane_hat is in the frame the model was trained in (tech.gt_origin):
                    # ref node for v102 models, body centreline for v103 models.
                    pout.path_ego = straight_lane_path(float(lane_hat))
                    pout.lane_conf = float(conf)
                    pout.path_conf = float(conf)
                    pout.lane_source = "scene"
                    pout.path_debug_preview = False
            ckpt_pred = None
            ckpt_stop = False
            if scene_ckpt is not None:
                from python.train.scene_ckpt_runtime import (
                    SceneCkptInputError,
                    apply_scene_ckpt_lane,
                    prepare_scene_ckpt_drive_speed,
                )

                try:
                    route_vec = None
                    if getattr(scene_ckpt, "wants_route", False):
                        from python.train.route_cond import runtime_route_vec

                        route_vec = runtime_route_vec(
                            st.get("nav") if isinstance(st.get("nav"), dict) else {}, route_intent_result
                        )
                    ckpt_frames = getattr(bundle, "frames", None)
                    ckpt_pred = scene_ckpt.observe(
                        ckpt_frames, tick_dt, route=route_vec, canonical_warp=bool(getattr(args, "canonical_warp", False))
                    )
                except SceneCkptInputError as exc:
                    print(f"[GVD] scene-ckpt input: {exc}", flush=True)
                    ckpt_pred = None
                if bool(getattr(args, "scene_ckpt_drive", False)):
                    # same-tick observe then apply_scene_ckpt_lane(pout, ckpt_pred, drive=True)
                    if apply_scene_ckpt_lane(pout, ckpt_pred, drive=True, no_conf_gate=bool(getattr(args, "no_conf_gate", False))) == "stop":
                        ckpt_stop = True
                    else:
                        # Soft Esc / not-engaged grab note, not a stall
                        # flag (cameras.soft_esc_colour_main_only). The
                        # repeated-buffer / stall guard is unique_gpu_n.
                        hitch = "soft_esc_colour=hitch" in str(getattr(bundle, "note", "") or "")
                        prepare_scene_ckpt_drive_speed(
                            pout,
                            float(args.scene_ckpt_drive_speed),
                            ego_speed_mps=ego_v,
                            unique_gpu_n=unique_gpu_n,
                            hitch=hitch,
                            frame_fresh=not frame_is_stale(
                                frame_age_s_cap, float(args.max_frame_age_ms)
                            ),
                        )
                # frame_age_s from the pixel fitter is how long the hough lane
                # has been a non-take. This checkpoint is the lane, so the
                # stale-speed cap must see the camera content age instead.
                # A fresh main frame stays near 0. A repeated buffer climbs
                # and the cap still holds speed. Heartbeat and AEB are untouched.
                pout.frame_age_s = frame_age_s_cap
            cmd_seq += 1
            wide = None
            try:
                wide = bundle.frames.get("wide")
            except Exception:
                wide = None
            tick = shadow_tick(
                policy=policy_tick,
                engaged=engaged,
                heartbeat_ok=heartbeat_ok,
                path_debug_preview=bool(pout.path_debug_preview),
                allow_preview_drive=allow_preview,
                path_ego=pout.path_ego,
                planner=pout.planner,
                ego_speed_mps=ego_v,
                lane_conf=float(pout.lane_conf),
                path_conf=float(pout.path_conf),
                seq=cmd_seq,
                e2e_policy=e2e_policy,
                main_bgr=main,
                wide_bgr=wide,
                stitch_bgr=rig_view.bgr,
                steer_deg=steer,
                cfg=tick_cfg,
                loop_hz=loop_hz_ema,
                camera_hz=cam_hz_ema,
                engage_age_s=engage_age_s,
            )
            cmd = tick.applied
            if scene_hold:
                cmd = stop_command(seq=cmd_seq, reason=SCENE_SHAPE_HOLD)
            elif scene_stop:
                cmd = stop_command(seq=cmd_seq, reason="scene_lane_low")
            elif ckpt_stop:
                cmd = stop_command(seq=cmd_seq, reason="scene_ckpt_low")
            elif gt_stop:
                cmd = stop_command(seq=cmd_seq, reason="gt_lane_missing")

            if not ident.matched:
                disengage_reason = "bus_mismatch"
                cmd = stop_command(seq=cmd_seq, reason="bus_mismatch")
            elif ego_refusal:
                disengage_reason = ego_refusal
                cmd = release_command(seq=cmd_seq, reason=ego_refusal)
            elif not engaged:
                disengage_reason = "scene_input_shape" if scene_refuse else "not_engaged"
            elif scene_hold:
                # Engaged HOLD: brake on, wheel and throttle at 0. A shadow/e2e
                # low-confidence veto must not turn this into a release.
                disengage_reason = "scene_input_shape"
            elif tick.should_disengage:
                veto_name = str(tick.veto_reason or "veto")
                latch_aeb_park_hold(actuator, veto_name)
                if ui.debug.ignore_veto_disengage and veto_name != "heartbeat_stale":
                    disengage_reason = veto_name if veto_name != "none" else "veto"
                else:
                    engaged = False
                    disengage_reason = veto_name if veto_name != "none" else "veto"
                    bot_engage.clear()
                    write_engage_flag(False, disengage_reason=disengage_reason)
            elif cmd.reason == "preview_blocked":
                disengage_reason = "preview_blocked"
            elif cmd.reason == "heartbeat_stale":
                disengage_reason = "heartbeat_stale"
                engaged = False

            # Player override. Retail Direct Drive lock: when Lua saw a player device, electrics
            # are GVD's own command — use the physical lastInputs axes (absolute). Otherwise the
            # residual is still steering_input - aligned cmd.steer so FFB noise cannot disengage.
            # Soft Esc beamngpy is not source=gvd, so lastInputs / electrics can echo the command
            # we just sent. own_axes keeps the pedal residual, and the steer baseline follows
            # the resting wheel when the command changes, instead of the absolute player_* path.
            owns_axes = getattr(actuator, "name", "") == "beamngpy"
            # Retail cmd_json bus: the wheel only reaches us through the mod's 10 Hz echo, so
            # only a fresh echo is a new sample. BeamNGpy polls electrics itself every tick.
            echo_bus = vehicle is None and not owns_axes
            echo = echo_gate.observe(engaged=bool(engaged) and echo_bus, ego_fb=ego_fb, now=time.monotonic())
            rates_done = echo_rates.step(
                echo,
                time.monotonic(),
                active=bool(engaged) and echo_bus,
                trip=session_echo.read if vehicle is None else None,
            )
            if rates_done is not None:
                _persist_echo_rates(rates_done, "disengaged")
            echo_fault = echo.fault if engaged else None
            if echo_fault:
                # Link fault (echo frozen while engaged) or a mod too old to stamp its echo.
                # Same disengage path a player override takes. Speed is unknown: release, no brake.
                engaged = False
                disengage_reason = echo_fault
                bot_engage.clear()
                write_engage_flag(False, disengage_reason=echo_fault)
                cmd = release_command(seq=cmd_seq, reason=echo_fault)
                if echo_fault != echo_fault_prev:
                    if echo.status == STATUS_OUTDATED:
                        print(f"[GVD] REFUSE ENGAGE: {outdated_message(ego_fb)}", flush=True)
                    else:
                        why = (
                            f"no new electrics echo for {echo.since_ms:.0f} ms"
                            if echo.since_ms > 0.0
                            else "every recent echo arrived after a gap"
                        )
                        print(f"[GVD] DISENGAGED: {echo_fault} ({why})", flush=True)
            echo_fault_prev = echo_fault
            if owns_axes:
                ovr_steer, ovr_thr, ovr_brk, ovr_dev = steer_in, throttle_in, brake_in, False
            elif ego_fb is not None and ego_fb.fresh and ego_fb.player_device:
                ovr_steer, ovr_thr, ovr_brk, ovr_dev = (
                    ego_fb.player_steering, ego_fb.player_throttle, ego_fb.player_brake, True,
                )
            else:
                ovr_steer, ovr_thr, ovr_brk, ovr_dev = steer_in, throttle_in, brake_in, False
            ovr = override.update(
                engaged=engaged,
                steering_input=ovr_steer,
                throttle_input=ovr_thr,
                brake_input=ovr_brk,
                player_device=ovr_dev,
                own_axes=owns_axes,
                applied_seq=None if owns_axes else (
                    ego_fb.applied_seq if ego_fb is not None and ego_fb.fresh else None
                ),
                fresh=echo.fresh if echo_bus else True,
                gap=echo.gap if echo_bus else False,
                now=None if clock is None else clock.mono(),
            )
            if ovr.active and not ui.debug.ignore_override:
                engaged = False
                disengage_reason = ovr.reason
                bot_engage.clear()
                write_engage_flag(False, disengage_reason=ovr.reason)
                print(f"[GVD] DISENGAGED: {ovr.reason}", flush=True)
                # Gate reason rides along on the bus so the mod / nerd panel name it, not just
                # the generic not_engaged the following ticks write.
                cmd = stop_command(seq=cmd_seq, reason=ovr.reason)

            # Lookahead the steer law reads. Logged every tick. The PR 75
            # capture stored curvature and the clipped command, not this point.
            sample = steer_sample_point(pout.path_ego) if pout.path_ego else None
            lane_x = None if sample is None else float(sample.get("x", 0.0))
            lane_y = None if sample is None else float(sample.get("y", 0.0))
            frame_ts = None
            for _stamp_key in ("main", "cam_main"):
                _stamps = getattr(bundle, "timestamps", None) or {}
                if _stamp_key in _stamps:
                    try:
                        frame_ts = float(_stamps[_stamp_key])
                    except (TypeError, ValueError):
                        frame_ts = None
                    break
            if (
                frame_ts is None
                or frame_ts != frame_ts
                or frame_ts <= 0.0
                or frame_ts == float("inf")
            ):
                frame_cmd_ms = -1.0
            else:
                frame_cmd_ms = (time.monotonic() - frame_ts) * 1000.0
            # A missing sample, a point closer than 4 m, or a heading past a
            # lane, is not a command to center the wheel. Hold the last steer
            # (creeping toward 0) and say why. preview_blocked still brakes;
            # it no longer snaps steer to 0 while that hold is armed.
            miss = None
            if lane_x is None:
                miss = "lane_hold"
            elif lane_y is not None:
                miss = lane_sample_hold_reason(lane_x, lane_y)
            holding = False
            # GT curvature is not in the straight 8 m center. Steer Stanley
            # plus feedforward, and do not treat a large heading as lane_far:
            # that decay is what parked gt_ctrl1 sideways after the projection
            # jumped. A held sample keeps the last bend instead of centering.
            if (
                engaged
                and args.lane_source == "gt"
                and gt_preview is not None
                and cmd.reason == "ok"
                and ego_v is not None
            ):
                geometric = curve_steer(
                    gt_preview.offset_m,
                    gt_preview.heading_err_rad,
                    gt_preview.curvature,
                    ego_v,
                )
                cmd.steer = follow_lane_steer(geometric, gt_preview.lane_x, lane_steer, tick_dt)
                lane_steer.reason = "curve_hold" if gt_preview.held else "curve"
            elif engaged and cmd.reason == "ok" and miss is None:
                cmd.steer = follow_lane_steer(cmd.steer, lane_x, lane_steer, tick_dt)
            elif (
                engaged
                and cmd.reason in ("ok", "preview_blocked")
                and miss is not None
                and lane_steer.armed
            ):
                cmd.steer = follow_lane_steer(
                    0.0, None, lane_steer, tick_dt, miss_reason=miss,
                )
                holding = True
            else:
                # A gate hold or a disengage sends steer 0. Do not resume the
                # next path command from a value the car was not holding.
                lane_steer.reset()
            # Debug gain, invert, and the steer cap still have the last word
            # before the launch cap. A crash after that brakes and disengages.
            cmd = apply_to_command(ui.debug, cmd)
            # Lane-law output, before launch yaw may replace it. Logged only.
            steer_law = float(cmd.steer)
            hdg = None
            dmg = None
            pos_xy = None
            if vdata is not None:
                dmg = getattr(vdata, "damage", None)
                direction = getattr(vdata, "dir", None)
                if direction is not None and len(direction) >= 2:
                    hdg = heading_from_dir(float(direction[0]), float(direction[1]))
                pose = getattr(vdata, "pos", None)
                if pose is not None and len(pose) >= 2:
                    pos_xy = (float(pose[0]), float(pose[1]))
            crash_reason = launch_guard.update(
                cmd,
                engaged=bool(engaged) and (cmd.reason == "ok" or holding),
                dt_s=tick_dt,
                heading_rad=hdg,
                speed_mps=ego_v,
                damage=dmg,
                pos_xy=pos_xy,
            )
            lane_age_s = float(getattr(pout, "frame_age_s", 0.0) or 0.0)
            if engaged and gt_preview is not None and (cmd.reason == "ok" or holding):
                cap = curve_speed_mps(gt_preview.curvature)
                spd_cap = ego_v
                if spd_cap is not None and float(spd_cap) > cap:
                    cmd.throttle = 0.0
                if gt_preview.lost:
                    # Polyline end or a rejected jump. Brake now. The wheel
                    # stays on the held curve; stop_command would zero it,
                    # which is how gt_ctrl1 left the bend at 14 m/s.
                    cmd.throttle = 0.0
                    cmd.brake = max(float(cmd.brake), 1.0)
            if engaged and (cmd.reason == "ok" or holding):
                apply_stale_speed_cap(
                    cmd,
                    speed_mps=ego_v,
                    lane_age_s=lane_age_s,
                    lane_src=str(getattr(pout, "lane_source", "") or ""),
                )
                yaw_from_engage = None
                if launch_guard.heading is not None and launch_guard.heading0 is not None:
                    yaw_from_engage = float(launch_guard.heading) - float(launch_guard.heading0)
                apply_lane_exit_brake(
                    cmd, lane_x=lane_x, heading_err_rad=yaw_from_engage,
                )
            if crash_reason:
                engaged = False
                disengage_reason = crash_reason
                holding = False
                lane_steer.reset()
                launch_guard.reset()
                bot_engage.clear()
                write_engage_flag(False, disengage_reason=crash_reason)
                print(
                    f"[GVD] DISENGAGED: {crash_reason} damage={dmg}",
                    flush=True,
                )
                cmd = stop_command(seq=cmd_seq, reason=crash_reason)
            long_v = None
            if vdata is not None:
                long_v = longitudinal_mps(getattr(vdata, "vel", None), direction)
            if engaged and moving_backward(long_v):
                engaged = False
                disengage_reason = "reverse"
                holding = False
                lane_steer.reset()
                launch_guard.reset()
                bot_engage.clear()
                write_engage_flag(False, disengage_reason="reverse")
                print(
                    f"[GVD] DISENGAGED: reverse long_mps={long_v:.2f}",
                    flush=True,
                )
                cmd = stop_command(seq=cmd_seq, reason="reverse")
                if hasattr(actuator, "note_park_hold"):
                    actuator.note_park_hold()

            # Actuators only when engaged + command ok (path / tracks / shadow already on this tick).
            # cmd_json: Lua applies whatever we write only while `engaged` rides along in the payload.
            # beamngpy: note_engaged(False) makes stop() release once, then not call vehicle.control.
            # Decision-time age, not the sample taken at grab. A missing stamp is inf.
            frame_age_s_cap = bundle_frame_age_s(bundle)
            frame_age_ms = frame_age_s_cap * 1000.0
            frame_stale = frame_is_stale(frame_age_s_cap, float(args.max_frame_age_ms))
            if scene_ckpt is not None:
                pout.frame_age_s = frame_age_s_cap
            cmd, frame_gated = gate_drive_command(
                cmd, engaged=bool(engaged), stale=bool(frame_stale), holding=bool(holding),
            )
            if frame_gated:
                holding = False
                print(
                    f"[GVD] frame stale age_ms={frame_age_ms:.0f} "
                    f"max_ms={float(args.max_frame_age_ms):.0f} caption={STALE_CAPTION}",
                    flush=True,
                )
            if hasattr(actuator, "note_engaged"):
                actuator.note_engaged(engaged)
            if hasattr(actuator, "note_ack"):
                actuator.note_ack(ego_fb)
            # Capture telemetry (read only): would actuate skip vehicle.control this
            # tick because a camera GE call holds the socket? Counted with engage off too.
            would_skip_control = bool(cam_age_log) and camera_ge_socket_busy()
            if engaged and (cmd.reason == "ok" or holding):
                applied = actuator.apply(cmd)
            else:
                applied = actuator.stop(seq=cmd_seq, reason=cmd.reason)
            # Reference for the override residual, keyed by seq so the mod's ack can find the
            # command its echo belongs to. Gate holds ride along as brake=1 and the car echoes
            # those back just like a real command, so they have to be in here too.
            override.note_command(
                seq=applied.seq, steer=applied.steer, throttle=applied.throttle, brake=applied.brake,
                now=None if clock is None else clock.mono(),
            )

            st = default_state(
                engaged=engaged,
                disengage_reason=disengage_reason,
                policy=policy_tick,
                loop_hz=loop_hz_ema,
                camera_hz=cam_hz_ema,
                infer_ms=pout.infer_ms,
                grab_ms=grab_ms,
                path_conf=pout.path_conf,
                path_width=pout.path_width,
                path_debug_preview=pout.path_debug_preview,
                objects_n=pout.objects_n,
                tracks_n=pout.tracks_n,
                lane_conf=pout.lane_conf,
                planner=pout.planner,
                gpu_name=hw.dgpu,
                gpu_vram_total_gb=float(hw.dgpu_vram_gb or 11.0),
                gpu_vram_used_gb=gpu_vram_used_gb(),
            )
            try:
                last_infer_ms = float(pout.infer_ms)
            except (TypeError, ValueError):
                last_infer_ms = None
            st["ego"]["speed_mps"] = ego_v
            if not engaged and disengage_reason not in ("none", "not_engaged"):
                last_refusal_reason = disengage_reason  # sticky; not_engaged never overwrites it
            elif engaged and not prev_engaged:
                last_refusal_reason = "none"
            st["last_refusal_reason"] = last_refusal_reason
            st["ego_echo"] = session_echo.telemetry()
            st["ego"]["steer_deg"] = steer
            st["ego"]["throttle"] = float(applied.throttle)
            st["ego"]["brake"] = float(applied.brake)
            st["ego"]["yaw_rate"] = float(yaw_rate)
            st["ego"]["accel"] = float(accel)
            if vdata is not None:
                st["vehicle"] = {
                    "vid": vdata.vid,
                    "model": vdata.model,
                    "connected": bool(vdata.connected),
                    "damage": vdata.damage,
                    "gear": vdata.gear,
                    "rpm": vdata.rpm,
                    "pose_ok": bool(vdata.pose_ok),
                    "sensors": dict(vdata.sensors),
                    "note": vdata.note,
                }
            st["nav"] = nav_snapshot(vdata)
            if str((st.get("nav") or {}).get("mode") or "missing") == "missing" and extras_bundle.gps.ok:
                # Tech attach has no gvd_ego.json; ego_fb stays None until Lua retail echo.
                heading = nav_heading_from_sources(vdata, ego_fb)
                st["nav"] = nav_hint_from_bundle(extras_bundle, heading_deg=heading)
            st["nav"] = merge_nav_intent(
                st.get("nav") if isinstance(st.get("nav"), dict) else {}, route_intent_result
            )
            prev_nav = st["nav"] if isinstance(st.get("nav"), dict) else {}
            st["sensors"] = extras_bundle.health()
            # Real planner path wins. The 36 m steer preview is only the empty-path stand-in.
            st["path_ego"] = list(pout.path_ego) if pout.path_ego else steer_preview_path_ego(steer, length_m=36.0)
            if not pout.path_ego:
                st["path_debug_preview"] = True
            e2e_path = getattr(tick.e2e, "path", None)
            st["path_e2e"] = list(e2e_path) if e2e_path else []
            st["tracks"] = pout.tracks
            st["lanes_bev"] = pout.lanes_bev
            # Boundaries the fit returned. lanes_ext_for_live does not add a fan
            # from which side cameras delivered a frame.
            live_cams = {
                cid
                for cid in CAM_IDS
                if bundle.health.get(cid) in (CamHealth.OK, CamHealth.STALE)
            }
            st["lanes_ext"] = lanes_ext_for_live(pout.lanes_bev, pout.lane_conf, live_cams)
            st["road_edges"] = road_edges(st["lanes_ext"])
            st["signs"] = pout.signs
            st["agents"] = _forecast_agents(pout.tracks)
            if "show_agent_ghosts" in prefs:
                st["show_agent_ghosts"] = bool(prefs["show_agent_ghosts"])
            elif pout.tracks_n > 0:
                st["show_agent_ghosts"] = True
            if "show_path" in prefs:
                st["gvd_show_path"] = bool(prefs["show_path"])
            pw = _path_world_from_vehicle(st.get("path_ego") or [], vehicle, vdata)
            if pw:
                st["path_world"] = pw

            st["cam_health"] = bundle.health_str()
            st["capture_backend"] = bundle.backend
            st["capture_note"] = bundle.note
            st["rss_mb"] = _rss_mb()
            st["viz_window"] = win is not None
            st["viz_screen"] = viz_screen_active
            st["viz_note"] = viz_note
            st["debug_gt"] = bool(getattr(args, "debug_gt", False))
            st["detector"] = pout.detector_name
            st["actuator"] = actuator.name
            st["cmd_seq"] = int(applied.seq)
            st["cmd_reason"] = applied.reason
            st["cmd_applied"] = bool(applied.applied)
            if scene_guard is not None:
                st["scene_lane"] = scene_guard.status()
            if scene_ckpt is not None:
                from python.train.scene_ckpt_runtime import (
                    apply_scene_ckpt_to_command,
                    draw_scene_ckpt_overlay,
                    scene_ckpt_as_state,
                )

                applied = apply_scene_ckpt_to_command(applied, ckpt_pred)
                st["scene_ckpt"] = scene_ckpt_as_state(
                    ckpt_pred,
                    drive=bool(getattr(args, "scene_ckpt_drive", False)),
                    engaged=bool(engaged),
                    steer=float(applied.steer),
                    frame_stale=bool(frame_stale),
                )
                st["frame_stale"] = bool(frame_stale)
                main = draw_scene_ckpt_overlay(
                    main,
                    ckpt_pred,
                    drive=bool(getattr(args, "scene_ckpt_drive", False)),
                    frame_stale=bool(frame_stale),
                )
            st["lane_hold"] = {
                "lateral_m": None if lane_x is None else float(lane_x),
                "lookahead_y_m": None if lane_y is None else float(lane_y),
                "steer": float(applied.steer),
                "frame_cmd_ms": float(frame_cmd_ms),
                "why": lane_steer.reason,
                "source": getattr(pout, "lane_source", "none"),
            }
            st["lane_head"] = dict(getattr(pout, "lane_head", None) or {})
            st["ego_source"] = ego_source
            st["cmd_ack_seq"] = int(ego_fb.applied_seq) if ego_fb is not None else -1
            st["lua_applying"] = bool(ego_fb.applying and ego_fb.fresh) if ego_fb is not None else False
            # Mirrored so gvd_main runs the same override thresholds as config/control.yaml.
            st["override_cfg"] = config_mirror(override_cfg)
            st["override"] = {
                "channel": ovr.channel,
                "reason": ovr.reason,
                "steer_raw": ovr.steer_raw,
                "steer_filt": ovr.steer_filt,
                "steer_eff": ovr.steer_eff,
                "pedal_residual": ovr.pedal_residual,
                "steer_held_ms": ovr.steer_held_ms,
                "spike": bool(ovr.spike),
                "opposition": ovr.opposition,
                "ref_seq": ovr.ref_seq,
                "armed": bool(ovr.armed),
                "fresh": bool(ovr.fresh),
                "gap_hold": bool(ovr.gap_hold),
            }
            st["echo"] = {**echo.telemetry(), "min_mod_version": MIN_MOD_VERSION, "rates": echo_rates.summary()}
            if echo.status == STATUS_OUTDATED:
                st["echo"]["message"] = outdated_message(ego_fb)
            st["shadow"] = {
                "steer": float(tick.shadow.get("steer", 0.0)),
                "throttle": float(tick.shadow.get("throttle", 0.0)),
                "brake": float(tick.shadow.get("brake", 0.0)),
            }
            st["e2e_ok"] = bool(tick.e2e_ok)
            st["veto_reason"] = str(tick.veto_reason or "none")
            st["no_conf_gate"] = bool(getattr(args, "no_conf_gate", False))
            st["e2e_backend"] = e2e_policy.backend
            st["debug"] = ui.debug.as_dict()
            st["encode_backend"] = recorder.encoder
            miss = list(pout.missing)
            if pout.tracks_n > 0 and "tracks" in miss:
                miss = [m for m in miss if m != "tracks"]
            base_miss = [
                m
                for m in (st.get("missing_state_keys") or [])
                if m not in ("tracks", "lanes_bev", "real path_ego from planner")
            ]
            st["missing_state_keys"] = sorted(set(base_miss + miss))
            if pout.path_debug_preview is False:
                st["missing_state_keys"] = [m for m in st["missing_state_keys"] if "path_ego" not in m]
            st["missing_state_keys"] = apply_nav_missing(st["missing_state_keys"], st.get("nav"))
            h = extras_bundle.health()
            extra_miss: list[str] = []
            if h.get("lidar") == "missing" and (sensors_cfg.get("lidar") or sensors_cfg.get("lidar_lua")):
                extra_miss.append("lidar")
            if h.get("radar") == "missing" and sensors_cfg.get("radar"):
                extra_miss.append("radar")
            if extra_miss:
                st["missing_state_keys"] = sorted(set(st["missing_state_keys"] + extra_miss))
            st["grab_phase"] = grab_phase
            st["grab_poll_free"] = grab_poll_free
            companion_inflight = int(getattr(bundle, "companion_inflight", 0) or 0)
            grab_read_blocked = bool(getattr(bundle, "grab_read_blocked", False))
            st["companion_inflight"] = companion_inflight
            st["grab_read_blocked"] = grab_read_blocked
            st["sensors_poll_ms"] = sensors_poll_ms
            st["poll_gps_ms"] = poll_gps_ms
            st["poll_gps_sent"] = poll_gps_sent
            st["electrics_ms"] = electrics_ms
            st["heartbeat_ms"] = (time.perf_counter() - loop_t0) * 1000.0
            if cam_age_log:
                # Per-camera hold ages (cam_hold.CAM_AGE_ORDER; -1 = black), this
                # tick's duration and timers, would-skip-control, stale ego and
                # main exposure, for scripts/live_age_capture.py. Only with a
                # cam-age scene model or --cam-age-baseline: the default path logs
                # and writes nothing new. uniq=: per ok read, 1 = new frame,
                # 0 = identical to that camera's previous frame. tuniq=: the same
                # per frame the schedule took, against the previous taken frame
                # (the recorder's stored-frame view). Report only.
                _held, live_ages = bundle_ages(bundle)
                st["cam_ages"] = {cam: float(live_ages[k]) for k, cam in enumerate(CAM_AGE_ORDER)}
                st["stale_ego_n"] = int(stale_ego.total)
                main_now = bundle.main_bgr()
                main_luma, main_flash = main_exposure(main_now, prev_main_frame)
                if main_now is not None:
                    prev_main_frame = main_now
                timers = dict(getattr(scene_lane, "last_timers", None) or {})
                planner_d = pout.planner if isinstance(pout.planner, dict) else {}
                read_log = getattr(bundle, "read_log", None)
                read_log = read_log if isinstance(read_log, dict) else {}

                print(
                    f"[GVD] cam_age t={time.time():.3f} tick_ms={st['heartbeat_ms']:.2f} "
                    f"loop_dt_ms={'na' if tick_dt is None else f'{tick_dt * 1000.0:.2f}'} "
                    f"hold={int(getattr(bundle, 'cam_ages', None) is not None)} "
                    f"baseline={int(bool(args.cam_age_baseline))} engaged={int(bool(engaged))} "
                    f"engage_disabled={int(bool(args.no_engage))} would_skip={int(bool(would_skip_control))} "
                    f"stale_ego={int(bool(ego_stale))} stale_ego_n={stale_ego.total} reset_n={respawn_watch.count} "
                    f"main_luma={'na' if main_luma is None else f'{main_luma:.4f}'} main_flash={int(bool(main_flash))} "
                    f"compose_ms={compose_ms:.3f} prep_ms={_ms_text(timers.get('prep_ms'))} "
                    f"scene_ms={_ms_text(timers.get('scene_ms'))} post_ms={_ms_text(timers.get('post_ms'))} "
                    f"detect_ms={_ms_text(getattr(pout, 'detect_ms', None))} plan_ms={_ms_text(getattr(pout, 'plan_ms', None))} "
                    f"infer_ms={float(pout.infer_ms):.3f} aeb={planner_d.get('aeb', 'na')} "
                    f"grab_ms={_ms_text(getattr(bundle, 'grab_ms', None))} read_log_ms={_ms_text(read_log.get('log_ms'))} "
                    f"main_age_ms={_ms_text(read_log.get('main_age_ms'))} "
                    f"ages={ages_text(live_ages)} reads={reads_text(read_log or None)} "
                    f"uniq={uniq_text(read_log or None)} tuniq={uniq_text(read_log or None, 'tuniq')}",
                    flush=True,
                )
            # Soft Esc: gvd_state.json at most once per Lua pollEvery (0.10).
            # Max rewrite rate. A loop already slower than 100 ms writes at
            # the loop rate, so heartbeat age tracks the loop.
            # Engage writes every tick. The rising edge flushes this tick, and so
            # does the falling edge: the disengage reason is on that tick only.
            rising_engage = bool(engaged) and not prev_engaged
            falling_engage = prev_engaged and not bool(engaged)
            state_due = soft_esc_state_write_due(bool(engaged), rising=rising_engage, falling=falling_engage or refusal_new)
            prev_engaged = bool(engaged)
            state_skips = soft_esc_state_write_skips()
            rel_skips = int(getattr(actuator, "release_cmd_skips", 0) or 0)
            # Segment line is outside the stamp. grab_ms on a poll-free phase is
            # the stream_raw cost; a hitch-phase gap is the companion PollCamera.
            # heartbeat_ms - grab_ms - infer_ms is the ego-poll tail plus the
            # rest of the tick before this stamp. camera_hz is unchanged.
            # state_write_skip=1 is a Soft Esc rewrite that did not hit disk.
            print(
                f"[GVD] seg grab_ms={grab_ms:.2f} grab_phase={grab_phase} "
                f"grab_poll_free={int(grab_poll_free)} "
                f"companion_inflight={companion_inflight} "
                f"grab_read_blocked={int(grab_read_blocked)} "
                f"heartbeat_ms={st['heartbeat_ms']:.2f} "
                f"infer_ms={float(pout.infer_ms):.2f} "
                f"sensors_poll_ms={sensors_poll_ms:.2f} "
                f"poll_gps_ms={poll_gps_ms:.2f} poll_gps_sent={int(poll_gps_sent)} "
                f"electrics_ms={electrics_ms:.2f} "
                f"state_write_skip={0 if state_due else 1} "
                f"state_write_skips={state_skips} "
                f"release_cmd_skips={rel_skips} "
                f"lane_x={'na' if lane_x is None else f'{lane_x:.4f}'} "
                f"lane_y={'na' if lane_y is None else f'{lane_y:.2f}'} "
                f"model_lane_x={'na' if scene_lane_x is None else f'{float(scene_lane_x):.4f}'} "
                f"model_conf={'na' if scene_conf is None else f'{float(scene_conf):.3f}'} "
                f"steer={float(applied.steer):+.4f} "
                f"steer_why={lane_steer.reason} "
                f"lane_src={getattr(pout, 'lane_source', 'none')} "
                f"frame_age_s={float(getattr(pout, 'frame_age_s', 0.0) or 0.0):.3f} "
                f"frame_cmd_ms={frame_cmd_ms:.1f}",
                flush=True,
            )

            # Strip training is its own switch. Engage does not start or stop it.
            fields = live_strip_fields(
                lanes=pout.lanes_bev,
                tracks=pout.tracks,
                signs=pout.signs,
                steer=float(steer_in or 0.0),
                throttle=float(throttle_in or 0.0),
                brake=float(brake_in or 0.0),
                override_reason=ovr.reason,
            )
            strip_t = time.time()
            _strip_stamps = getattr(bundle, "timestamps", None) or {}
            _main_stamp = _strip_stamps.get("main", _strip_stamps.get("cam_main"))
            try:
                _main_stamp_f = float(_main_stamp)
            except (TypeError, ValueError):
                _main_stamp_f = None
            if (
                _main_stamp_f is not None
                and _main_stamp_f == _main_stamp_f
                and _main_stamp_f > 0.0
                and _main_stamp_f != float("inf")
            ):
                strip_t = _main_stamp_f
            ui.feed_strip(
                getattr(bundle, "frames", None),
                timestamps=getattr(bundle, "timestamps", None),
                t=strip_t,
                engaged=bool(engaged),
                ego={"speed_mps": ego_v},
                wheel=fields["wheel"],
                pedals=fields["pedals"],
                tech=fields["tech"],
            )

            # M4 ring + triggers
            wall = time.time()
            recorder.push(main, st, now=wall)
            trig = recorder.note_engage(engaged)
            if trig:
                recorder.request(trig, now=wall)
            if tick.clip_trigger:
                recorder.request(tick.clip_trigger, now=wall)
            aeb_trig = recorder.check_aeb(pout.planner if isinstance(pout.planner, dict) else None)
            if aeb_trig:
                recorder.request(aeb_trig, now=wall)
            flushed = recorder.maybe_flush(now=wall)
            if flushed:
                print(f"[GVD] clip flushed -> {flushed} ({recorder.last_clip_trigger})")
            st["last_clip_trigger"] = recorder.last_clip_trigger
            if recorder.last_clip_path:
                st["last_clip_path"] = recorder.last_clip_path

            # Call-site coalesce only. write_state itself still stamps the beat.
            # Mark after the write so the 100 ms cap is on the file, not the check.
            stage_frame = None
            if win is not None:
                # Reuse this tick's bus check. A second bus_identity() would
                # move the clock seam the retail tests count.
                paint = st if ident.matched else load_paint_state()
                stage_frame = draw_vision_frame(
                    view_choice,
                    paint,
                    ui,
                    main,
                    bundle,
                    pout,
                )
                st["viz_ms"] = float(paint.get("viz_ms") or 0.0)
            if cpp_viz is not None:
                cpp_viz.publish(st)  # non-blocking UDP; never raises
            age_window.add(frame_age_ms)
            tick_now = clock.perf() if clock is not None else time.perf_counter()
            print(
                format_latency_line(
                    capture_ms=grab_ms,
                    infer_ms=float(pout.infer_ms),
                    viz_ms=float(st.get("viz_ms") or 0.0),
                    total_ms=(tick_now - loop_t0) * 1000.0,
                    frame_age_ms=frame_age_ms,
                    frame_age_p50_ms=age_window.p50(),
                    frame_age_p90_ms=age_window.p90(),
                    rss_mb=float(st.get("rss_mb") or 0.0),
                    dropped=int(capture_slot.dropped),
                ),
                flush=True,
            )
            if state_due:
                write_state(st)
                soft_esc_state_write_mark()

            if drive_log is not None:
                from python.debug.drive_log import record_drive_tick

                gt_x = None
                gt_origin = None
                if drive_gt is not None:
                    # After the command is applied. The return value is the log row only.
                    gt_x, gt_origin = drive_gt.sample(
                        vdata,
                        bng,
                        socket_busy=bool(getattr(bundle, "grab_read_blocked", False)),
                    )
                model_x = None
                if ckpt_pred is not None and getattr(ckpt_pred, "lane_x", None) is not None:
                    model_x = getattr(ckpt_pred, "lane_x", None)
                elif scene_lane_x is not None:
                    model_x = scene_lane_x
                launch_yaw = None
                if (
                    launch_guard.active
                    and launch_guard.heading is not None
                    and launch_guard.heading0 is not None
                ):
                    launch_yaw = float(launch_guard.heading) - float(launch_guard.heading0)
                gear = getattr(vdata, "gear", None) if vdata is not None else None
                pose = getattr(vdata, "pos", None) if vdata is not None else None
                record_drive_tick(
                    drive_log,
                    applied,
                    {
                        "wall": time.time(),
                        "frame_id": int(frame_i),
                        "frame_age_s": frame_age_s_cap,
                        "lane_x": lane_x,
                        "lane_y": lane_y,
                        "steer_cmd": float(applied.steer),
                        "steer_why": lane_steer.reason,
                        "throttle": float(applied.throttle),
                        "brake": float(applied.brake),
                        "gear": gear,
                        "speed_mps": ego_v,
                        "yaw_rad": hdg,
                        "pos": pose,
                        "applied_steer": steer_in,
                        "loop_hz": None if frame_i == 0 else loop_hz_ema,
                        "camera_hz": None if frame_i == 0 else cam_hz_ema,
                        "model_lane_x": model_x,
                        "steer_law": steer_law,
                        "launch_yaw_rad": launch_yaw,
                        "engaged": bool(engaged),
                        "model_conf": scene_conf,
                        "cmd_reason": str(applied.reason),
                        "cmd_applied": bool(getattr(applied, "applied", False)),
                        "scene_state": (
                            "refused" if scene_guard is not None and scene_guard.refused is not None
                            else "hold" if scene_hold
                            else "stop" if scene_stop
                            else None
                        ),
                    },
                    include_gt=drive_gt is not None,
                    gt_lane_x=gt_x,
                    gt_origin=gt_origin,
                )

            if gt_log is not None:
                gt_log.write(
                    bng=bng,
                    vdata=vdata,
                    engaged=bool(engaged),
                    lane_x=lane_x,
                    lane_src=str(getattr(pout, "lane_source", "none") or "none"),
                    steer=float(applied.steer),
                    steer_why=lane_steer.reason,
                    frame_cmd_ms=float(frame_cmd_ms),
                    frame_age_s=float(getattr(pout, "frame_age_s", 0.0) or 0.0),
                    stitch=getattr(rig_view, "bgr", None),
                    lanes_bev=getattr(pout, "lanes_bev", None),
                    socket_busy=bool(getattr(bundle, "grab_read_blocked", False)),
                    model_lane_x=None if scene_lane_x is None else float(scene_lane_x),
                    model_conf=None if scene_conf is None else float(scene_conf),
                )

            review_cap.write(
                bool(ui.debug.review_record),
                lanes=drawn_lane_records(st),
                path=list(st.get("path_ego") or []),
                steer=float(applied.steer),
                throttle=float(applied.throttle),
                glance=cabin_drive_word(st)[0],
                disengage_reason=str(st.get("disengage_reason") or "none"),
                frames=getattr(bundle, "frames", None),
                brake=float(applied.brake),
                engaged=bool(st.get("engaged")),
                cmd_reason=str(st.get("cmd_reason") or ""),
            )

            if rl_tags is not None:
                # Display only, after this tick's actuation and state/heartbeat write.
                stage_frame = rl_tags.tick_and_render(stage_frame, st, steer=steer_in)

            if win is not None and stage_frame is not None:
                import cv2

                cv2.imshow(win, stage_frame)
                # Full key code. waitKey() & 0xFF folds Qt Up (65362) into 82,
                # which is also ASCII R, so Up toggled review capture.
                raw_key = cv2.waitKeyEx(1)
                key = -1 if raw_key is None else int(raw_key)
                # q and Esc leave the supervisor. close() disconnects only
                # (quit_on_close=false) and does not kill BeamNG.tech.
                if key in (ord("q"), 27):
                    break
                if key < 0:
                    pass
                elif ui.handle_key(key):
                    pass
                elif key == ord("v"):
                    ui.toggle_nerd()
                elif key == ord("?"):
                    ui.toggle_help()
                elif key == ord("t"):
                    ui.top_down = not ui.top_down
                elif key == ord("c"):
                    recorder.request("manual", now=time.time())
                    print("[GVD] manual clip requested (key C)")
                elif key in (ord("0"), ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    ui.set_layer(int(chr(key)))

            frame_i += 1
            dt = 1.0 / max(args.hz, 1.0)
            if clock is not None:
                # Test step barrier: report this tick done, block until the test releases the next.
                clock.sleep(max(0.0, dt - (clock.perf() - loop_t0)))
                continue
            time.sleep(max(0.0, dt - (time.perf_counter() - loop_t0)))
    except KeyboardInterrupt:
        print("[GVD] stopped.")
    finally:
        try:
            rates_end = echo_rates.finish()
            if rates_end is not None:
                _persist_echo_rates(rates_end, "exit")
        except Exception:
            pass
        try:
            if hasattr(actuator, "note_engaged"):
                actuator.note_engaged(False)  # cmd_json: Lua releases the car at once
            actuator.stop(seq=cmd_seq + 1, reason="shutdown")
        except Exception:
            pass
        try:
            bot_engage.clear()
            write_engage_flag(False, disengage_reason="shutdown")
        except Exception:
            pass
        if pressure_mon is not None:
            try:
                pressure_mon.stop()
            except Exception:
                pass
        if capture_pump is not None:
            capture_pump.stop()
        if drive_log is not None:
            try:
                drive_log.close()
            except Exception:
                pass
        backend.close()
        try:
            fox.close()
        except Exception:
            pass
        if cpp_viz is not None:
            cpp_viz.close()
        if rv_client is not None:
            rv_client.close()
        if locals().get("rl_tags") is not None:
            rl_tags.close()
        if win is not None:
            import cv2

            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
