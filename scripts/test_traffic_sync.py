#!/usr/bin/env python3
"""O14/O15: every recorded tick has traffic, and traffic boxes are matched to the image's capture time.

Recorder (fake BeamNG session, no game): traffic on 100% of written ticks,
answered in the ego poll's game frame (0 extra round-trips on BeamNGpy 1.36),
and the brake-lamp lookup (its own round-trips) stays at 2 Hz.

Labeler (synthetic rows): ego and traffic are interpolated to the camera stamp
between the two samples that bracket it, in ONE clock. A stamp in another
clock, or a fixed offset between clocks, is never used. No extrapolation. Null
traffic or an unmatched row is unknown for the objects head (the loss skips
it), not "no cars".
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# ---------------------------------------------------------------- recorder


def _tick_mod():
    import test_collect_tick as tct  # noqa: E402  (fakes for the collect loop)

    return tct


def _run_fake(stop_after: int, wire: bool):
    tct = _tick_mod()
    import scripts.collect_scene_lanes as collect

    real_version = collect._beamngpy_version
    collect._beamngpy_version = lambda: "1.36"  # type: ignore[assignment]
    lookups = {"n": 0}
    try:
        with tct.collect_root() as root:
            out = root / "scene"
            if wire:
                game = tct._Game()
                vehicle = tct._WireVehicle(tct.stop_file(out), game, stop_after=stop_after)
                bng = tct._WireBng(vehicle, game)
            else:
                game = None
                vehicle = tct._Vehicle(tct.stop_file(out), stop_after=stop_after)
                bng = tct._Bng(vehicle)
            real_get = bng.vehicles.get_current

            def _counted(*a, **k):
                lookups["n"] += 1
                return real_get(*a, **k)

            bng.vehicles.get_current = _counted
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = tct._collect(root, out, bng, ["--ctl-probe-every", "1"])
            assert code == 0, (code, buf.getvalue()[-1500:])
            rows = [json.loads(x) for x in (out / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    finally:
        collect._beamngpy_version = real_version  # type: ignore[assignment]
    return rows, lookups["n"], game, tct


def check_recorder_traffic_every_tick() -> None:
    rows, lamp_lookups, _game, tct = _run_fake(stop_after=12, wire=False)
    assert len(rows) >= 8, len(rows)
    have = [isinstance(r.get("traffic"), list) for r in rows]
    frac = sum(have) / len(rows)
    print(f"  recorder: traffic on {sum(have)}/{len(rows)} written ticks ({frac:.0%}); lamp lookups={lamp_lookups}")
    assert frac == 1.0, [r.get("traffic") for r in rows]
    for r in rows:
        car = r["traffic"][0]
        assert {k: car[k] for k in ("name", "pos", "vel", "dir")} == {
            k: tct.TRAFFIC_ROW[k] for k in ("name", "pos", "vel", "dir")
        }, car
        assert car["brake_lights"] is None  # masked on the fake (and off the lamp cadence)
    # The lamp lookup is its own round-trips: it stays at 2 Hz (fake clock ~0.1-0.2 s per tick), not per tick.
    assert 1 <= lamp_lookups <= len(rows) // 2, (lamp_lookups, len(rows))


def check_recorder_traffic_same_frame_as_ego() -> None:
    rows, _n, game, tct = _run_fake(stop_after=6, wire=True)
    kinds = [[tct._kind(d) for d in frame] for frame in game.frames]
    tick_frames = [k for k in kinds if {"poll", "probe", "traffic"} & set(k)]
    polls = sum(k.count("poll") for k in kinds)
    traffic = sum(k.count("traffic") for k in kinds)
    print(f"  recorder wire 1.36: polls={polls} traffic_reads={traffic} tick_waits={len(tick_frames)}")
    assert all(isinstance(r.get("traffic"), list) for r in rows), [r.get("traffic") for r in rows]
    # Every traffic read is answered in the same game frame as an ego poll: one sample time.
    assert all(("traffic" not in k) or ("poll" in k) for k in kinds), kinds
    assert traffic >= len(rows), (traffic, len(rows))
    assert len(tick_frames) == polls, kinds  # 0 extra round-trips for the per-tick read


# ---------------------------------------------------------------- labeler

EGO_V = 10.0   # m/s along +y
CAR_V = 20.0   # m/s along +y, 30 m ahead at t=0, same lane
DT = 0.1


def _clip(n: int = 6, *, wall_off: float = 1000.0, sim_off: float = 0.667, stamp_lag: float = 0.04,
          stamp_key: str = "cap_est") -> list[dict]:
    """Rows of one drive. perf sample time = k*DT; wall and sim clocks are offset copies.

    The main image is captured ``stamp_lag`` s before the row's sample (perf clock).
    """
    rows = []
    for k in range(n):
        tp = k * DT
        rows.append({
            "i": k, "segment": "s#0",
            "t": tp + wall_off,
            "ego": {"pos": [0.0, EGO_V * tp, 0.0], "dir": [0.0, 1.0, 0.0], "sim_t": tp + sim_off,
                    "pc_before": tp - 0.001, "pc_after": tp + 0.001},
            "cams": {"main": {"t": tp + wall_off - 0.2, "sensor_t": None, stamp_key: tp - stamp_lag}},
            "traffic": [{"name": "gvd_traffic_0", "id": 7, "pos": [0.0, 30.0 + CAR_V * tp, 0.5],
                         "vel": [0.0, CAR_V, 0.0], "dir": [0.0, 1.0, 0.0], "brake_lights": None}],
        })
    return rows


def _box_y(row: dict) -> float:
    from python.train.vehicle_labels import traffic_object_labels

    got = traffic_object_labels(row)
    assert float(got["objects_known"]) == 1.0, got.get("objects_known")
    assert int(got["object_valid"].sum()) == 1, got["object_valid"]
    return float(got["objects"][0, 1])


def check_labeler_interpolates_to_capture_stamp() -> None:
    from python.train.traffic_sync import sync_traffic_rows

    rows, counts = sync_traffic_rows(_clip())
    k = 3
    t_img = k * DT - 0.04
    want = (30.0 + CAR_V * t_img) - EGO_V * t_img  # car minus ego at the capture time
    state = 30.0 + (CAR_V - EGO_V) * k * DT
    got = _box_y(rows[k])
    print(f"  labeler: box y={got:.3f} want {want:.3f} (state-time {state:.3f}) counts={counts}")
    assert rows[k]["traffic_sync"]["status"] == "synced" and rows[k]["traffic_sync"]["clock"] == "perf"
    assert abs(got - want) < 1e-3, (got, want)
    assert abs(got - state) > 0.3  # the state-time pairing is what O14 measured


def check_labeler_one_clock_no_offset() -> None:
    """The sample time used is the stamp's clock. Mixing wall/sim (offset 1000 s / 0.667 s) must not change it."""
    from python.train.traffic_sync import FIELD_CLOCKS, sample_time, sync_traffic_rows

    assert FIELD_CLOCKS["cams.<cid>.t"] == FIELD_CLOCKS["row.t"] == "wall"
    assert FIELD_CLOCKS["ego.sim_t"] != FIELD_CLOCKS["cams.<cid>.sensor_t"]
    a, _ = sync_traffic_rows(_clip(wall_off=1000.0, sim_off=0.667))
    b, _ = sync_traffic_rows(_clip(wall_off=-55.0, sim_off=-3.0))
    assert _box_y(a[3]) == _box_y(b[3])
    # A camera stamp in a clock no sample is recorded in is never matched, even with a known offset.
    rows = _clip(stamp_key="sensor_t")
    for r in rows:  # camera Timer-like clock: sim_t minus the live 0.667 s
        r["cams"]["main"].pop("cap_est", None)
        r["cams"]["main"]["sensor_t"] = r["ego"]["sim_t"] - 0.667
    s, counts = sync_traffic_rows(rows, stamps=(("sensor_t", "camera_sensor"),))
    assert all(r["traffic_sync"]["status"] == "unsynced" for r in s), counts
    assert sample_time(rows[2], "camera_sensor") is None
    # Wall read stamps only match wall sample times, never perf or sim ones.
    w, counts = sync_traffic_rows(_clip(), stamps=(("t", "wall"),))
    assert w[3]["traffic_sync"]["clock"] == "wall", w[3]["traffic_sync"]
    assert w[3]["traffic_sync"]["status"] == "synced", w[3]["traffic_sync"]  # 0.2 s back: two rows earlier
    assert abs(w[3]["traffic_sync"]["ego"]["pos"][1] - EGO_V * (0.3 - 0.2)) < 1e-6, w[3]["traffic_sync"]
    for r in w:
        st = r["traffic_sync"]
        if st["status"] == "synced":
            assert abs(st["t_img"] - (r["t"] - 0.2)) < 1e-9
    print(f"  labeler: one clock only; foreign/offset clock -> unsynced; wall-mode counts={counts}")


def check_labeler_never_extrapolates() -> None:
    from python.train.traffic_sync import sync_traffic_rows
    from python.train.vehicle_labels import traffic_object_labels

    rows = _clip()
    rows[0]["cams"]["main"]["cap_est"] = -0.05  # before the first sample
    rows[5]["cams"]["main"]["cap_est"] = 0.65   # after the last sample
    gap = _clip()
    del gap[3]                                   # a dropped tick: rows 2 and 4 are not adjacent
    out, _ = sync_traffic_rows(rows)
    assert out[0]["traffic_sync"]["status"] == "unsynced" and out[5]["traffic_sync"]["status"] == "unsynced"
    assert out[0]["objects_label_unsafe"] == "traffic_unsynced"
    assert out[5]["objects_label_unsafe"] == "traffic_unsynced"
    assert float(traffic_object_labels(out[0])["objects_known"]) == 0.0  # before the first sample
    assert float(traffic_object_labels(out[5])["objects_known"]) == 0.0  # after the last sample
    g, _ = sync_traffic_rows(gap)
    assert g[3]["traffic_sync"]["status"] == "unsynced", g[3]["traffic_sync"]  # i=4, stamp in (0.3, 0.4)
    # A car seen in only one of the two samples is not guessed.
    one = _clip()
    one[2]["traffic"] = []
    o, _ = sync_traffic_rows(one)
    assert [o[j]["traffic_sync"]["status"] for j in (2, 3, 4)] == ["unsynced", "unsynced", "synced"], o
    print("  labeler: no extrapolation, gaps and one-sided cars -> unsynced")


def check_null_traffic_is_unknown_not_empty() -> None:
    import torch

    from python.train.scene_net import N_OBJECTS, OBJECT_CLASSES, OBJECT_FEAT, ScenePrediction, scene_loss
    from python.train.traffic_sync import sync_traffic_rows
    from python.train.vehicle_labels import traffic_object_labels

    rows = _clip()
    rows[2]["traffic"] = None
    for r in rows:
        r["cams"]["main"].pop("cap_est")  # unstamped recording
    out, counts = sync_traffic_rows(rows)
    assert counts.get("missing") == 1 and counts.get("unstamped") == 5, counts
    null = traffic_object_labels(out[2])
    empty = traffic_object_labels({**out[1], "traffic": [], "traffic_sync": {"status": "unstamped"}})
    assert float(null["objects_known"]) == 0.0 and float(empty["objects_known"]) == 1.0
    assert out[2]["objects_label_unsafe"] == "traffic_missing"
    # Unstamped rows keep the recorder's state-time pairing (the row pose every other label uses).
    assert abs(_box_y(out[3]) - (30.0 + (CAR_V - EGO_V) * 0.3)) < 1e-3

    def _pred():
        return ScenePrediction(
            lanes=torch.zeros(4, 10, 2), lane_valid=torch.full((4,), 0.5),
            curbs=torch.zeros(2, 10, 2), curb_valid=torch.full((2,), 0.5),
            objects=torch.zeros(N_OBJECTS, OBJECT_FEAT), object_class=torch.zeros(N_OBJECTS, len(OBJECT_CLASSES)),
            object_valid=torch.full((N_OBJECTS,), 0.9),
            signs=torch.zeros(8, 4), sign_class=torch.zeros(8, 4), sign_state=torch.zeros(8, 4),
            sign_valid=torch.zeros(8),
        )

    def _t(lab):
        return {k: torch.as_tensor(v) for k, v in lab.items()}

    l_null = scene_loss(_pred(), _t(null), ("objects",))
    l_empty = scene_loss(_pred(), _t(empty), ("objects",))
    print(f"  null traffic: objects loss={float(l_null['total']):.4f} vs [] {float(l_empty['total']):.4f}")
    assert float(l_null["total"]) == 0.0, l_null  # unknown: nothing pulls toward "no cars"
    assert float(l_empty["total"]) > 0.0          # a real empty sample still teaches "no cars"


def check_offtick_brake_lights_masked_not_off() -> None:
    """Skeptic 1: a 2 Hz lamp-cadence row's null brake_lights is masked, never a 0/'off' target."""
    import torch

    import python.collect.recorder_v4 as collect  # the collector imports with_brake_lights from here per run
    from python.train.scene_net import N_OBJECTS, OBJECT_CLASSES, OBJECT_FEAT, ScenePrediction, scene_loss
    from python.train.vehicle_labels import traffic_object_labels

    real = collect.with_brake_lights
    calls = {"n": 0}

    def _lamp_on(cars, bng):  # a connected car whose lamp reads 1 on lamp ticks
        calls["n"] += 1
        return [{**c, "brake_lights": 1.0} for c in cars]

    collect.with_brake_lights = _lamp_on
    try:
        rows, _n, _g, _t = _run_fake(stop_after=12, wire=False)
    finally:
        collect.with_brake_lights = real
    lamps = [r["traffic"][0]["brake_lights"] for r in rows]
    on, null = lamps.count(1.0), lamps.count(None)
    print(f"  lamps: lamp ticks={on} off-cadence null={null} of {len(rows)} (lookups={calls['n']})")
    assert on == calls["n"] >= 1 and null >= 1 and on + null == len(rows), lamps  # never 0 / False
    ego = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}
    for lamp in (None, 1.0):
        row = {"ego": ego, "traffic": [{**rows[0]["traffic"][0], "pos": [0.0, 20.0, 0.5], "brake_lights": lamp}]}
        lab = traffic_object_labels(row, brake_light_head=True)
        if lamp is None:
            assert float(lab["brake_lights_valid"][0]) == 0.0 and math.isnan(float(lab["brake_lights"][0])), lab
        else:
            assert float(lab["brake_lights_valid"][0]) == 1.0 and float(lab["brake_lights"][0]) == 1.0
    # scene_loss never reads the lamp channel: a masked NaN lamp cannot become a target or a NaN loss.
    pred = ScenePrediction(
        lanes=torch.zeros(4, 10, 2), lane_valid=torch.full((4,), 0.5), curbs=torch.zeros(2, 10, 2),
        curb_valid=torch.full((2,), 0.5), objects=torch.zeros(N_OBJECTS, OBJECT_FEAT),
        object_class=torch.zeros(N_OBJECTS, len(OBJECT_CLASSES)), object_valid=torch.full((N_OBJECTS,), 0.5),
        signs=torch.zeros(8, 4), sign_class=torch.zeros(8, 4), sign_state=torch.zeros(8, 4), sign_valid=torch.zeros(8))
    row = {"ego": ego, "traffic": [{**rows[0]["traffic"][0], "pos": [0.0, 20.0, 0.5], "brake_lights": None}]}
    lab = traffic_object_labels(row, brake_light_head=True)
    off = dict(lab, brake_lights=np.zeros_like(lab["brake_lights"]), brake_lights_valid=np.ones_like(lab["brake_lights"]))
    a = scene_loss(pred, {k: torch.as_tensor(v) for k, v in lab.items()}, ("objects",))["total"]
    b = scene_loss(pred, {k: torch.as_tensor(v) for k, v in off.items()}, ("objects",))["total"]
    assert math.isfinite(float(a)) and float(a) == float(b), (float(a), float(b))


def check_mask_summary_per_clip() -> None:
    """Skeptic 3: masked objects rows are counted per clip with their share, so a silent mask is visible."""
    from python.train.traffic_sync import describe_mask, mask_summary, sync_traffic_rows

    a = _clip()
    for r in a:
        r["source"] = "clipA"
    a[2]["traffic"] = None
    a[0]["cams"]["main"]["cap_est"] = -0.05  # before the first sample: unsynced
    b = _clip(4)
    for r in b:
        r["source"] = "clipB"
        r["cams"]["main"].pop("cap_est")
    c = [{"i": 0, "source": "clipC", "ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}}]  # no traffic key
    rows, _ = sync_traffic_rows(a + b + c)
    summ = mask_summary(rows)
    lines = describe_mask(summ)
    print("\n".join("  " + x for x in lines))
    # clipA: row0 unsynced; null row 2 -> rows 2 and 3 have no bracket (row 2's own image, row 3's stamp needs row 2).
    assert summ["clipA"]["rows"] == 6 and summ["clipA"]["objects_masked"] == 3, summ["clipA"]
    assert summ["clipA"]["masked_share"] == 0.5 and summ["clipA"]["status"]["unsynced"] == 3, summ["clipA"]
    assert summ["clipB"] == {"rows": 4, "objects_masked": 0, "status": {"unstamped": 4}, "masked_share": 0.0}
    assert summ["clipC"]["status"] == {"absent": 1} and summ["clipC"]["objects_masked"] == 0
    assert len(lines) == 3 and "clip=clipA rows=6 objects_masked=3 share=50.0%" in lines[0], lines


def stamp_perf(rows: list[dict], *, dt: float = 0.1, lag: float = 0.04, source: str = "stub_every_tick") -> list[dict]:
    """Write ``cams.main.cap_est`` and ``ego.pc_*`` on the perf clock (the default stamp clock).

    The image is ``lag`` s before the row's sample, clamped to the first sample so the first
    row still has a bracket (no extrapolation). Same named clock for traffic, ego, and the image.
    """
    for k, row in enumerate(rows):
        tp = k * dt
        ego = dict(row.get("ego") or {})
        ego["pc_before"] = tp - 0.001
        ego["pc_after"] = tp + 0.001
        row["ego"] = ego
        cams = dict(row.get("cams") or {})
        main = dict(cams.get("main") or {})
        main["cap_est"] = max(0.0, tp - lag)
        cams["main"] = main
        row["cams"] = cams
        row["source"] = source
    return rows


def check_every_tick_stub_clip_is_synced() -> None:
    """Skeptic r3: a clip from the every-tick recorder, with capture stamps, must not be hidden by the mask.

    The branch recorder writes traffic on every tick (fake beamngpy, no live game). Stamps are
    on the perf clock. Masked share must stay under 5%, and every non-null row is synced
    (objects_known=1). A mask that hides everything fails this.
    """
    from python.train.traffic_sync import describe_mask, mask_summary, sync_traffic_rows
    from python.train.vehicle_labels import traffic_object_labels

    rows, _n, _g, _t = _run_fake(stop_after=24, wire=False)
    assert len(rows) >= 20, len(rows)
    assert all(isinstance(r.get("traffic"), list) for r in rows), [r.get("traffic") for r in rows]
    out, counts = sync_traffic_rows(stamp_perf(rows))
    summ = mask_summary(out)
    lines = describe_mask(summ)
    non_null = [r for r in out if isinstance(r.get("traffic"), list)]
    synced = [r for r in out if (r.get("traffic_sync") or {}).get("status") == "synced"]
    c = next(iter(summ.values()))
    print(f"  stub every-tick: {lines[0]} synced={len(synced)} non_null={len(non_null)} counts={counts}")
    assert c["masked_share"] < 0.05, c
    assert len(synced) == len(non_null) == len(out), (len(synced), len(non_null), len(out), counts)
    for r in synced:
        assert float(traffic_object_labels(r)["objects_known"]) == 1.0
        assert not r.get("objects_label_unsafe")


def _two_row_gap(gap: float) -> list[dict]:
    """Two consecutive rows, perf samples ``gap`` s apart, image stamp in the open interval."""
    rows = []
    for k, tp in enumerate((0.0, gap)):
        rows.append({
            "i": k, "segment": "s#0", "source": "gap",
            "t": 1000.0 + tp,
            "ego": {"pos": [0.0, 10.0 * tp, 0.0], "dir": [0.0, 1.0, 0.0],
                    "pc_before": tp - 0.001, "pc_after": tp + 0.001},
            "cams": {"main": {"cap_est": 0.5 * gap}},  # strictly inside (0, gap)
            "traffic": [{"name": "gvd_traffic_0", "id": 7, "pos": [0.0, 30.0 + 20.0 * tp, 0.5],
                         "vel": [0.0, 20.0, 0.0], "dir": [0.0, 1.0, 0.0]}],
        })
    return rows


def check_bracket_gap_at_limit() -> None:
    """Skeptic r4: MAX_BRACKET_S is the gap limit. gap == limit and limit-eps sync; limit+eps is unsynced."""
    from python.train.traffic_sync import MAX_BRACKET_S, sync_traffic_rows

    eps = 1e-6
    cases = ((MAX_BRACKET_S, "synced"), (MAX_BRACKET_S - eps, "synced"), (MAX_BRACKET_S + eps, "unsynced"))
    for gap, want in cases:
        out, counts = sync_traffic_rows(_two_row_gap(gap))
        # The image stamp sits between the two samples; both rows share that one bracket.
        got = [r["traffic_sync"]["status"] for r in out]
        print(f"  gap={gap:.9f} (limit={MAX_BRACKET_S}) want={want} statuses={got} counts={counts}")
        assert all(s == want for s in got), (gap, want, got)
        if want == "unsynced":
            assert all(r.get("objects_label_unsafe") == "traffic_unsynced" for r in out), out


def check_stepped_gap_uses_sim_clock() -> None:
    """Skeptic r4: under --stepped the gap is in sim time, not perf/wall.

    Synthetic only (no recorder change, no capture_stamp module). Sim dt is 0.1 s while
    perf/wall dt is 0.6 s (a slow step). 0.6 > MAX_BRACKET_S, so a mutant that measures
    the gap on perf or wall masks every row. On STEPPED_STAMPS (cap_est in sim_state)
    every row syncs. (A perf dt of exactly 0.5 s would still pass the '>' check.)
    """
    from python.train.traffic_sync import MAX_BRACKET_S, STEPPED_STAMPS, sync_traffic_rows
    from python.train.vehicle_labels import traffic_object_labels

    sim_dt, perf_dt, lag, n = 0.1, 0.6, 0.04, 8
    assert perf_dt > MAX_BRACKET_S >= sim_dt
    rows = []
    for k in range(n):
        sim_t, perf_t = k * sim_dt, k * perf_dt
        rows.append({
            "i": k, "segment": "s#0", "source": "stepped_stub",
            "t": 5000.0 + perf_t,
            "ego": {"pos": [0.0, 10.0 * sim_t, 0.0], "dir": [0.0, 1.0, 0.0], "sim_t": sim_t,
                    "pc_before": perf_t - 0.001, "pc_after": perf_t + 0.001},
            "cams": {"main": {"t": 5000.0 + perf_t, "cap_est": max(0.0, sim_t - lag)}},
            "traffic": [{"name": "gvd_traffic_0", "id": 7, "pos": [0.0, 30.0 + 20.0 * sim_t, 0.5],
                         "vel": [0.0, 20.0, 0.0], "dir": [0.0, 1.0, 0.0]}],
        })
    out, counts = sync_traffic_rows(rows, stamps=STEPPED_STAMPS)
    statuses = [r["traffic_sync"]["status"] for r in out]
    print(f"  stepped sim_dt={sim_dt} perf_dt={perf_dt} statuses={statuses} counts={counts}")
    assert all(s == "synced" for s in statuses), (statuses, counts)
    assert all((r["traffic_sync"]["clock"] == "sim_state") for r in out)
    assert all(float(traffic_object_labels(r)["objects_known"]) == 1.0 for r in out)


CHECKS = [
    check_recorder_traffic_every_tick,
    check_recorder_traffic_same_frame_as_ego,
    check_labeler_interpolates_to_capture_stamp,
    check_labeler_one_clock_no_offset,
    check_labeler_never_extrapolates,
    check_null_traffic_is_unknown_not_empty,
    check_offtick_brake_lights_masked_not_off,
    check_mask_summary_per_clip,
    check_every_tick_stub_clip_is_synced,
    check_bracket_gap_at_limit,
    check_stepped_gap_uses_sim_clock,
]


def main() -> int:
    failed = []
    for fn in CHECKS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:  # noqa: BLE001 - report every check, then fail
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}\n{traceback.format_exc(limit=3)}")
    if failed:
        print(f"test_traffic_sync: {len(failed)} FAILED: {', '.join(failed)}")
        return 1
    print("test_traffic_sync: OK")
    return 0


def test_traffic_sync() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
