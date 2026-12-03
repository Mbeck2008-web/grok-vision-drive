"""Control-input fields for collector rows: what the BeamNG AI asked for and what the car did.

Pure helpers, no BeamNG import. The collector sends ``VE_PROBE`` (vehicle Lua) and
``TRAFFIC_CHUNK`` (game-engine Lua) with ``response=True`` and parses the replies
here. The traffic chunk reads every non-player object. A probe value is ``None``
when the reply lacks it; it is never 0 by default.
The label recorded under ``*_ai`` is the AI controller's command, and that
controller uses information the cameras do not see (road geometry ahead, its
planned path, traffic).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

# Row key -> electrics names it is read from (beamngpy's renamed key first, raw Lua alias next).
ELECTRICS_KEEP: dict[str, tuple[str, ...]] = {
    "gear": ("gear",),
    "gear_index": ("gear_index", "gearIndex"),
    "is_shifting": ("is_shifting", "isShifting"),
    "rpm": ("rpm",),
    "engine_load": ("engine_load", "engineLoad"),
    "engine_throttle": ("engine_throttle", "engineThrottle"),
    "clutch_ratio": ("clutch_ratio", "clutchRatio"),
    "wheelspeed": ("wheelspeed",),
    "airspeed": ("airspeed",),
    "avg_wheel_av": ("avg_wheel_av", "avgWheelAV"),
    "abs_active": ("abs_active", "absActive"),
    "esc_active": ("esc_active", "escActive"),
    "tcs_active": ("tcs_active", "tcsActive"),
    "reverse": ("reverse",),
    "turnsignal": ("turnsignal",),
    "brakelights": ("brakelights", "brake_lights"),
    "ignition": ("ignition",),
    "running": ("running",),
}

_N = "local function n(x) x=tonumber(x);if x==nil or x~=x or x==math.huge or x==-math.huge then return nil end;return x end;"

# One vehicle-Lua call: input.lastInputs (sources + the ai command), raw and smoothed
# accelerations, and body angular rates. Each part is pcall'd so one failure nulls only itself.
VE_PROBE = (
    "local r={};" + _N
    + "pcall(function() local li=input and input.lastInputs;if type(li)=='table' then local s={};"
    "for k,_ in pairs(li) do s[#s+1]=tostring(k) end;table.sort(s);r.src=s;local a=li.ai;"
    "if type(a)=='table' then r.ai={steering=n(a.steering),throttle=n(a.throttle),brake=n(a.brake),"
    "parkingbrake=n(a.parkingbrake),clutch=n(a.clutch)} end end end);"
    "pcall(function() local s=sensors;if s then r.g={x=n(s.gx),y=n(s.gy),z=n(s.gz)};"
    "r.g2={x=n(s.gx2),y=n(s.gy2),z=n(s.gz2)} end end);"
    "pcall(function() r.w={yaw=n(obj:getYawAngularVelocity()),pitch=n(obj:getPitchAngularVelocity()),"
    "roll=n(obj:getRollAngularVelocity())} end);"
    "return jsonEncode(r)"
)

# Once per spawn: steering wheel lock (deg) and wheelbase (m): the spread of the wheel
# hub nodes along the car in the vehicle's own jbeam frame (y is along the car).
VE_META_PROBE = (
    "local r={};"
    "pcall(function() r.lock=tonumber(v.data.input.steeringWheelLock) end);"
    "pcall(function() local lo,hi=nil,nil;for _,w in pairs(v.data.wheels or {}) do "
    "local nd=v.data.nodes[w.node1];local y=nd and (nd.pos and nd.pos.y or nd.posY);"
    "if y then lo=math.min(lo or y,y);hi=math.max(hi or y,y) end end;"
    "if lo and hi then r.wb=hi-lo end end);"
    "return jsonEncode(r)"
)

TRAFFIC_EVERY_S = 0.5  # the ``traffic`` row and its brake-lamp lookup (own round-trips) stay 2 Hz
# On the pipelined BeamNGpy 1.36 wire the collector sends this chunk on every tick (it rides
# the sensor poll's frame, no wait of its own) for the per-row ``traffic_pose`` labels.
# Walks every non-player object. It does not look companions up by name.
# Recorder v2 adds the object id (``getID``) and its spawn-world oriented box
# (``getSpawnWorldOOBB``: half extents + three axes), each in its own pcall so
# an object without one still reports pos/vel/dir. Only the half extents feed
# the dimensions (pose-invariant); position and heading stay the live
# getPosition / getDirectionVector. ``up`` (getDirectionVectorUp, own pcall: null
# when missing) completes the rotation with ``dir``.
TRAFFIC_CHUNK = (
    "local out={};"
    "local player=nil;"
    "pcall(function() player=be:getPlayerVehicle(0) end);"
    "local n=0;"
    "pcall(function() n=be:getObjectCount() or 0 end);"
    "for i=0,n-1 do "
    "pcall(function() "
    "local o=be:getObject(i);"
    "if o and o~=player then "
    "local name='';"
    "pcall(function() name=tostring(o:getField('name',0) or '') end);"
    "if name=='' or name=='nil' then pcall(function() name=tostring(o:getName() or '') end) end;"
    "local p=o:getPosition();local v=o:getVelocity();local d=o:getDirectionVector();"
    "local up=nil;pcall(function() local q=o:getDirectionVectorUp();up={q.x,q.y,q.z} end);"
    "local id=nil;pcall(function() id=o:getID() end);"
    "local box=nil;pcall(function() local b=o:getSpawnWorldOOBB();local h=b:getHalfExtents();"
    "local ax={};for k=0,2 do local a=b:getAxis(k);ax[k+1]={a.x,a.y,a.z} end;"
    "box={half={h.x,h.y,h.z},ax=ax} end);"
    "out[#out+1]={name=name,id=id,pos={p.x,p.y,p.z},vel={v.x,v.y,v.z},dir={d.x,d.y,d.z},up=up,box=box} "
    "end end) end;"
    "return jsonEncode(out)"
)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _reply(reply: Any) -> Any:
    """The decoded Lua reply: a dict/list as sent, a JSON string decoded, anything else None."""
    if isinstance(reply, (bytes, bytearray)):
        reply = reply.decode("utf-8", "replace")
    if isinstance(reply, str):
        try:
            return json.loads(reply)
        except ValueError:
            return None
    return reply if isinstance(reply, (dict, list)) else None


def _part(blob: Any, key: str) -> Mapping[str, Any]:
    got = blob.get(key) if isinstance(blob, dict) else None
    return got if isinstance(got, dict) else {}


def electrics_subset(electrics: Mapping[str, Any] | None) -> dict[str, Any]:
    """Whitelisted electrics, under the row's names. Missing channels are left out."""
    if not isinstance(electrics, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, names in ELECTRICS_KEEP.items():
        for name in names:
            if name in electrics:
                value = electrics[name]
                if isinstance(value, float) and not math.isfinite(value):
                    value = None
                out[key] = value
                break
    return out


def probe_nulls() -> dict[str, Any]:
    """Probe fields for a row without a probe (or with a failed one)."""
    return parse_ve_probe(None)


def parse_ve_probe(reply: Any) -> dict[str, Any]:
    blob = _reply(reply)
    ai, g, g2, w = (_part(blob, k) for k in ("ai", "g", "g2", "w"))
    src = blob.get("src") if isinstance(blob, dict) else None
    return {
        "steer_ai": _num(ai.get("steering")),
        "throttle_ai": _num(ai.get("throttle")),
        "brake_ai": _num(ai.get("brake")),
        "parkingbrake_ai": _num(ai.get("parkingbrake")),
        "clutch_ai": _num(ai.get("clutch")),
        "imu": {
            "gx": _num(g.get("x")),
            "gy": _num(g.get("y")),
            "gz": _num(g.get("z")),
            "g_smoothed": {"x": _num(g2.get("x")), "y": _num(g2.get("y")), "z": _num(g2.get("z"))},
            "yaw_rate": _num(w.get("yaw")),
            "pitch_rate": _num(w.get("pitch")),
            "roll_rate": _num(w.get("roll")),
        },
        "ai_in_src": [str(s) for s in src] if isinstance(src, list) else None,
    }


def parse_ve_meta(reply: Any) -> dict[str, float | None]:
    blob = _reply(reply)
    blob = blob if isinstance(blob, dict) else {}
    return {"steer_lock_deg": _num(blob.get("lock")), "wheelbase_m": _num(blob.get("wb"))}


def _vec(value: Any) -> list[float | None] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    return [_num(v) for v in value[:3]]


def parse_traffic(reply: Any) -> list[dict[str, Any]] | None:
    """Traffic cars found by name. ``[]`` when none exist; ``None`` when the call gave nothing usable."""
    blob = _reply(reply)
    if isinstance(blob, dict) and not blob:
        return []  # an empty Lua table encodes as {}
    if not isinstance(blob, list):
        return None
    cars = []
    for car in blob:
        if isinstance(car, dict):
            direction = _vec(car.get("dir"))
            length, width, height = actor_dims(car.get("box"))
            raw_id = car.get("id")
            actor_id = int(raw_id) if isinstance(raw_id, (int, float)) and not isinstance(raw_id, bool) and math.isfinite(raw_id) else None
            cars.append({
                "name": str(car.get("name") or ""),
                "id": actor_id,
                "pos": _vec(car.get("pos")),
                "vel": _vec(car.get("vel")),
                "dir": direction,
                "up": _vec(car.get("up")),
                "heading_rad": (
                    None
                    if direction is None or direction[0] is None or direction[1] is None
                    or (direction[0] == 0.0 and direction[1] == 0.0)
                    else math.atan2(direction[1], direction[0])
                ),
                "length_m": length,
                "width_m": width,
                "height_m": height,
                "dims_source": None if length is None else "oobb_half_extents",
            })
    return cars


def actor_dims(box: Any) -> tuple[float | None, float | None, float | None]:
    """Length, width, height (m) from a ``{half, ax}`` OOBB; all None when any part is missing.

    Height is the extent along the axis closest to world up. Length is the
    longer of the other two (road vehicles are longer than wide), width the
    shorter. Only the half extents and the up-ness of the axes are used, so
    the result does not depend on whether the box follows the car's yaw.
    A zero, negative, or non-finite half extent is not a size: all None.
    """
    if not isinstance(box, dict):
        return None, None, None
    half = _vec(box.get("half"))
    axes = box.get("ax")
    if half is None or not isinstance(axes, list) or len(axes) != 3:
        return None, None, None
    vecs = [_vec(a) for a in axes]
    if any(v is None or None in v for v in vecs) or any(h is None or h <= 0.0 for h in half):
        return None, None, None
    up_i = max(range(3), key=lambda i: abs(vecs[i][2]) / max(1e-9, math.hypot(*vecs[i])))
    rest = sorted((2.0 * half[i] for i in range(3) if i != up_i), reverse=True)
    return round(rest[0], 6), round(rest[1], 6), round(2.0 * half[up_i], 6)


_SET = re.compile(r'^\s*ai\.(setMode|setSpeedMode|setSpeed)\((.*)\)\s*$', re.S)


def ai_cmd_state(state: Mapping[str, Any] | None = None, command: object = None) -> dict[str, Any]:
    """The collector's last AI commands, updated by one command it sent."""
    from python.collect.excursion import is_set_line

    out = dict(state) if state else {"mode": None, "set_speed_mps": None, "speed_mode": None, "line_active": False}
    if is_set_line(command):
        out["line_active"] = True
        return out
    match = _SET.match(command if isinstance(command, str) else "")
    if not match:
        return out
    name, arg = match.group(1), match.group(2).strip()
    if name == "setMode":
        out["mode"] = arg.strip("\"'")
        out["line_active"] = False
    elif name == "setSpeedMode":
        out["speed_mode"] = arg.strip("\"'")
    elif name == "setSpeed":
        out["set_speed_mps"] = _num(arg)
    return out


def road_tag(hit: Any, lanes_here: int | None) -> dict[str, Any] | None:
    """Road fields the collector already has for this tick. Fields it does not compute are left out."""
    if hit is None:
        return None
    out: dict[str, Any] = {}
    if getattr(hit, "road_id", None) is not None:
        out["road_id"] = str(hit.road_id)
    if lanes_here is not None:
        out["lanes_here"] = int(lanes_here)
    width = _num(getattr(hit, "lane_width_m", None))
    if width is not None:
        out["lane_width_m"] = width
    return out


def vehicle_fields(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """Tick-rate fields from the State and electrics the collector already polls (no game call)."""
    state = state if isinstance(state, Mapping) else {}
    electrics = state.get("electrics") if isinstance(state.get("electrics"), Mapping) else {}
    return {
        "steer_angle_deg": _num(electrics.get("steering")),
        "throttle_applied": _num(electrics.get("throttle")),
        "brake_applied": _num(electrics.get("brake")),
        "parkingbrake": _num(electrics.get("parkingbrake_input")),
        "clutch": _num(electrics.get("clutch_input")),
        "veh": electrics_subset(electrics),
        "vel": _vec(state.get("vel")),
    }
