#!/usr/bin/env python3
"""Occupancy shards: WebDataset-format tar, read by seek, never loose PNGs.

* round trip: lossless RGB, labels and meta byte-equal; index sidecar offsets
  equal a fresh scan of the tar; a shard without its sidecar still reads.
* the loader refuses a recording folder / a PNG path / an empty folder, and
  reads every sample while any open() / np.fromfile / cv2.imread of a .png
  path raises (no loose-PNG fallback).
* shards roll over at ``max_bytes``; an existing shard name is never reused.
* ``recording_to_shards`` (offline, the one loose-frame reader) turns a tiny
  8-camera recording into shards with recovery flags and labels.
* O11: a staggered recording (front cams every tick, pillars / repeaters / rear
  every few ticks, as the recorder writes) yields one sample per front-cam
  tick; slower cams are held (last frame) with a per-camera age in meta, and
  labels use only the depth planes recorded on that tick.
* O12: the recording's own ``cameras.json`` rig projects the labels; the yaml
  is the logged fallback only when ``cameras.json`` is missing.
* O19: the map ground layer (drivable / other, map resolved from
  ``clip_tags.json`` when rows carry no map) is merged into the shard labels,
  so drivable keys exist beyond camera range; a row without a pose still
  writes camera labels with ``map_labels`` False.
"""
from __future__ import annotations

import builtins
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from python.data import occ_shards  # noqa: E402
from python.data.occ_shards import INDEX_SUFFIX, OccShardDataset, ShardOnlyError, ShardWriter, _scan_index, recording_to_shards  # noqa: E402
from python.perception.occ_geometry import rig_cams  # noqa: E402
from synthetic_occ import SEM_CLASSES, render  # noqa: E402

CFG = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))


def _sample(rng, i):
    imgs = {"main": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8), "rear": rng.integers(0, 255, (18, 32, 3), dtype=np.uint8)}
    lab = {"keys": np.sort(rng.choice(10 ** 6, 50, replace=False)).astype(np.int64), "cls": rng.integers(0, 3, 50).astype(np.uint8),
           "free": rng.normal(size=(40, 3)).astype(np.float32), "hid": rng.integers(0, 3, 50).astype(np.uint8)}
    return imgs, lab, {"t": float(i), "recovery": i % 4 == 0}


def check_roundtrip(tmp: Path) -> None:
    rng = np.random.default_rng(0)
    out = tmp / "sh"
    samples = [_sample(rng, i) for i in range(6)]
    with ShardWriter(out) as w:
        for i, (im, lab, meta) in enumerate(samples):
            w.write(f"k{i:03d}", im, lab, meta)
    paths = w.paths
    assert len(paths) == 1 and paths[0].name == "occ-000000.tar", paths
    ds = OccShardDataset(out)
    assert len(ds) == 6
    assert ds.recovery_flags().tolist() == [True, False, False, False, True, False]
    for i, (im, lab, meta) in enumerate(samples):
        got = ds[i]
        for cam in im:
            assert np.array_equal(got["images"][cam], im[cam]), cam
        assert np.array_equal(got["keys"], lab["keys"]) and got["keys"].dtype == np.int64
        assert np.array_equal(got["cls"], lab["cls"])
        assert np.allclose(got["free"], lab["free"].astype(np.float16).astype(np.float32))
        assert got["meta"]["t"] == meta["t"] and got["meta"]["cams"] == ["main", "rear"]
    idx = json.loads(Path(str(paths[0]) + INDEX_SUFFIX).read_text())["samples"]
    assert idx == _scan_index(paths[0]), "sidecar offsets differ from the tar"
    Path(str(paths[0]) + INDEX_SUFFIX).unlink()
    ds2 = OccShardDataset([paths[0]])
    assert np.array_equal(ds2[3]["keys"], samples[3][1]["keys"]) and ds2.recovery_flags().tolist() == ds.recovery_flags().tolist()
    ds.close(); ds2.close()
    print("shards: lossless round trip; sidecar offsets == tar scan; no-sidecar read OK")


def check_no_loose_png(tmp: Path) -> None:
    rec = tmp / "rec"
    (rec / "raw" / "main").mkdir(parents=True)
    cv2.imwrite(str(rec / "raw" / "main" / "000000.png"), np.zeros((4, 4, 3), np.uint8))
    (tmp / "empty").mkdir()
    for bad in (rec, rec / "raw" / "main" / "000000.png", tmp / "empty", tmp / "missing.tar"):
        try:
            OccShardDataset(bad)
        except ShardOnlyError:
            continue
        raise AssertionError(f"loader accepted {bad}")
    rng = np.random.default_rng(1)
    with ShardWriter(tmp / "sh2") as w:
        for i in range(3):
            w.write(f"k{i}", *_sample(rng, i))
    real_open, real_fromfile, real_imread = builtins.open, np.fromfile, cv2.imread
    calls = []

    def guard(fn):
        def inner(path, *a, **k):
            if str(path).lower().endswith(".png"):
                calls.append(str(path))
                raise AssertionError(f"loose PNG read: {path}")
            return fn(path, *a, **k)
        return inner

    builtins.open, np.fromfile, cv2.imread = guard(real_open), guard(real_fromfile), guard(real_imread)
    try:
        ds = OccShardDataset(tmp / "sh2")
        for i in range(len(ds)):
            assert ds[i]["images"]["main"].shape == (24, 32, 3)
        ds.close()
    finally:
        builtins.open, np.fromfile, cv2.imread = real_open, real_fromfile, real_imread
    assert not calls, calls
    print("shards: folders/PNG paths refused; reads succeed with every .png open blocked OK")


def check_rollover(tmp: Path) -> None:
    rng = np.random.default_rng(2)
    out = tmp / "sh3"
    out.mkdir()
    (out / "occ-000000.tar").write_bytes(b"keep")  # must not be overwritten
    with ShardWriter(out, max_bytes=12_000) as w:
        for i in range(8):
            w.write(f"k{i}", *_sample(rng, i))
    assert (out / "occ-000000.tar").read_bytes() == b"keep"
    assert len(w.paths) >= 3 and all(p.name != "occ-000000.tar" for p in w.paths), w.paths
    ds = OccShardDataset(w.paths)
    assert len(ds) == 8 and [ds[i]["meta"]["t"] for i in range(8)] == [float(i) for i in range(8)]
    ds.close()
    try:
        ShardWriter(tmp / "sh4").write("bad.key", *_sample(rng, 0))
    except ValueError:
        pass
    else:
        raise AssertionError("a '.' in the key must be refused")
    print(f"shards: {len(w.paths)} shards at max_bytes, existing name kept; dotted key refused OK")


def check_recording(tmp: Path) -> None:
    cams = {c.cam_id: c.scaled(64) for c in rig_cams(CFG)}
    rec = tmp / "rec8"
    rows = []
    for i in range(4):
        files = {}
        for cid, cam in cams.items():
            d, s, bgr = render(cam)
            for kind, arr in (("", bgr), ("_depth", d), ("_sem", s)):
                rel = f"raw/{cid}{kind}/{i:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel}
        tags = {"excursion": {"phase": "recover" if i == 2 else "cruise"}}
        rows.append({"i": i, "t": 0.1 * i, "cams": files, "tags": tags, "ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}})
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
    cfg = dict(CFG)
    cfg["cameras"] = [dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36]) for c in CFG["cameras"]]
    paths = recording_to_shards(rec, tmp / "rec8_sh", cfg, allow_yaml_rig=True)  # no cameras.json: explicit yaml rig
    ds = OccShardDataset(paths)
    assert len(ds) == 4 and ds.recovery_flags().tolist() == [False, False, True, False]
    s = ds[0]
    # O12: repeater depth is not used for labels (rig mismatch); their RGB still is input.
    assert sorted(s["images"]) == sorted(cams) and sorted(s["meta"]["label_cams"]) == sorted(set(cams) - {"repeatL", "repeatR"})
    assert sorted(s["meta"]["label_cams_skipped"]) == ["repeatL", "repeatR"], s["meta"]
    assert s["keys"].size > 50 and s["free"].shape[0] > 50
    ds.close()
    (tmp / "cams.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert occ_shards.main([str(rec), str(tmp / "rec8_cli"), "--cameras", str(tmp / "cams.yaml"), "--allow-yaml-rig", "--limit", "2"]) == 0
    cli = OccShardDataset(tmp / "rec8_cli")
    assert len(cli) == 2 and np.array_equal(cli[0]["keys"], s["keys"])
    cli.close()
    print(f"recording -> shards: 4 ticks x 8 cams, {s['keys'].size} cells, recovery flag kept, CLI same labels OK")


def _small_cfg() -> dict:
    cfg = dict(CFG)
    cfg["cameras"] = [dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36]) for c in CFG["cameras"]]
    return cfg


STAGGER = {"main": 1, "narrow": 1, "wide": 1, "pillarL": 3, "pillarR": 3, "repeatL": 5, "repeatR": 5, "rear": 5}


def _write_rec(rec: Path, cams: dict, ticks: int, *, every=None, ego=None, dt=0.2, start=None, shift=None, row_extra=None,
               cameras_json: bool = False, stamp: bool = True, renderer=None) -> None:
    """Loose-frame recording. ``every[cam]``: that cam (RGB + depth + sem) lands on ticks i % n == 0.
    ``start[cam]``: the cam has no frame before that tick. ``shift[(cam, i)]``: that frame is stamped that many
    seconds after its tick (look-ahead). ``row_extra(i)``: extra state.jsonl keys (session, recover, ...).
    The RGB of tick i is the rendered frame + i, so a held frame is identifiable.
    ``stamp``: rows carry the recorder's capture-stamp contract (``ego.pc_before/pc_after`` and
    ``cams.main.cap_est/cap_lo/cap_hi/cap_unc_s/cap_clock='perf'``), main captured at this row's
    pose read (no lag, no uncertainty)."""
    base = {cid: (renderer or render)(cam) for cid, cam in cams.items()}
    rows = []
    for i in range(ticks):
        files = {}
        for cid in cams:
            if (every and i % every.get(cid, 1)) or i < (start or {}).get(cid, 0):
                continue
            d, s, bgr = base[cid]
            for kind, arr in (("", (bgr.astype(np.int32) + i).clip(0, 255).astype(np.uint8)), ("_depth", d), ("_sem", s)):
                rel = f"raw/{cid}{kind}/{i:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel, "t": 100.0 + dt * i + (shift or {}).get((cid, i), 0.0)}
        row = {"i": i, "t": 100.0 + dt * i, "cams": files, "ego": ego if ego is not None else {"pos": [0, 0, 0], "dir": [0, 1, 0]}}
        if stamp and isinstance(row["ego"], dict) and "main" in files:
            pc = 500.0 + dt * i
            row["ego"] = dict(row["ego"], pc_before=pc - 0.001, pc_after=pc + 0.001)
            files["main"].update(cap_est=pc, cap_lo=pc, cap_hi=pc, cap_unc_s=0.0, cap_clock="perf")
        row.update(row_extra(i) if row_extra else {})
        rows.append(row)
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
    if cameras_json:
        from python.data.raw_frames import camera_sidecar

        (rec / "cameras.json").write_text(json.dumps({"kind": "gvd_raw_cameras", "cameras": [dict(r) for r in camera_sidecar(_small_cfg())]}))


def _stagger_rec(tmp: Path, name: str, ticks: int = 10, **kw) -> tuple[Path, dict]:
    cfg = _small_cfg()
    cams = {c.cam_id: c for c in rig_cams(cfg)}
    rec = tmp / name
    kw.setdefault("every", STAGGER)
    _write_rec(rec, cams, ticks, cameras_json=True, **kw)
    return rec, cfg


def _by_i(ds) -> dict:
    return {ds[k]["meta"]["i"]: ds[k] for k in range(len(ds))}


def check_stagger(tmp: Path) -> None:
    rec, cfg = _stagger_rec(tmp, "stag")
    cams = {c.cam_id: c for c in rig_cams(cfg)}
    ds = OccShardDataset(recording_to_shards(rec, tmp / "stag_sh", cfg, map_labels=False))
    assert len(ds) == 10, f"staggered recording: {len(ds)} samples for 10 front-cam ticks"
    by_i = _by_i(ds)
    s7 = by_i[7]
    m = s7["meta"]
    assert sorted(m["cams"]) == sorted(cams), m["cams"]  # held pillars/repeaters/rear present
    assert m["cam_age_ticks"] == {"main": 0, "narrow": 0, "wide": 0, "pillarL": 1, "pillarR": 1, "repeatL": 2, "repeatR": 2, "rear": 2}, m["cam_age_ticks"]
    want_s = {"main": 0.0, "narrow": 0.0, "wide": 0.0, "pillarL": 0.2, "pillarR": 0.2, "repeatL": 0.4, "repeatR": 0.4, "rear": 0.4}
    assert all(abs(m["cam_age_s"][c] - v) < 1e-6 for c, v in want_s.items()), m["cam_age_s"]
    assert m["cams_black"] == [] and m["rig_source"] == "cameras.json", m
    rear5 = (render(cams["rear"])[2].astype(np.int32) + 5).clip(0, 255).astype(np.uint8)
    assert np.array_equal(s7["images"]["rear"], rear5), "rear on tick 7 must be the held tick-5 frame"
    assert sorted(m["label_cams"]) == ["main", "narrow", "wide"], f"labels from stale planes: {m['label_cams']}"
    assert sorted(by_i[6]["meta"]["label_cams"]) == ["main", "narrow", "pillarL", "pillarR", "wide"], by_i[6]["meta"]["label_cams"]
    ds.close()
    print("stagger: 10/10 front-cam ticks written; held cams aged (ticks, s); labels from this tick's planes only OK")


def check_hold_rule(tmp: Path) -> None:
    """The shard builder IS ``cam_hold`` (the live rule): cap, 15 Hz quantisation, no look-ahead, reset, main never held."""
    from python.data import cam_hold

    cfg = _small_cfg()
    # (a) default cap = HOLD_CAP_S (1.5 s), not the old private 1.2 s: dt 0.7 s, rear every 4th tick.
    rec, _ = _stagger_rec(tmp, "hold_cap", 8, every={"rear": 4}, dt=0.7)
    by_i = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_cap_sh", cfg, map_labels=False)))
    assert by_i[1]["meta"]["cam_age_s"]["rear"] == cam_hold.quantise_age(0.7), by_i[1]["meta"]["cam_age_s"]["rear"]  # 15 Hz ages
    assert abs(by_i[2]["meta"]["cam_age_s"]["rear"] - 1.4) < 1e-9, "age 1.4 s is under HOLD_CAP_S 1.5: held, not dropped"
    assert by_i[3]["meta"]["cam_age_s"]["rear"] == cam_hold.NO_FRAME_AGE and "rear" in by_i[3]["meta"]["cams_black"], "age 2.1 s: black"
    assert not by_i[3]["images"]["rear"].any(), "a black sector is zeros"
    assert by_i[4]["meta"]["cam_age_s"]["rear"] == 0.0 and by_i[4]["meta"]["hold_cap_s"] == cam_hold.HOLD_CAP_S
    # (b) ages are quantised to the 15 Hz supervisor tick: 0.12 s -> 2/15
    rec, _ = _stagger_rec(tmp, "hold_q", 4, every={"pillarL": 2}, dt=0.12)
    q = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_q_sh", cfg, map_labels=False)))[1]["meta"]["cam_age_s"]["pillarL"]
    assert q == cam_hold.quantise_age(0.12) and abs(q - 2 / 15) < 1e-9, q  # raw 0.12 s, not 0.12
    # (c) a frame stamped AFTER its tick is look-ahead: black on that tick, held (aged) once it is in the past
    rec, _ = _stagger_rec(tmp, "hold_la", 8, every={"pillarL": 3}, shift={("pillarL", 3): 0.12})
    la = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_la_sh", cfg, map_labels=False)))
    assert la[3]["meta"]["cam_age_s"]["pillarL"] == cam_hold.NO_FRAME_AGE and "pillarL" in la[3]["meta"]["cams_black"], la[3]["meta"]
    assert abs(la[4]["meta"]["cam_age_s"]["pillarL"] - cam_hold.quantise_age(0.2 - 0.12)) < 1e-9, "next tick: the frame is 0.08 s old"
    assert la[0]["meta"]["cam_age_s"]["pillarL"] == 0.0 and la[6]["meta"]["cam_age_s"]["pillarL"] == 0.0
    # (d) a session change / recover / respawn drops every held frame (707 m respawn bug)
    sess = lambda i: {"session": "s0" if i < 4 else "s1", "recover": i == 8}  # noqa: E731
    rec, _ = _stagger_rec(tmp, "hold_ses", 10, every={"pillarL": 3, "repeatL": 5}, row_extra=sess)
    se = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_ses_sh", cfg, map_labels=False)))
    assert se[3]["meta"]["cam_age_s"]["pillarL"] == 0.0 and se[2]["meta"]["cam_age_s"]["pillarL"] > 0.0
    assert se[4]["meta"]["cam_age_s"]["pillarL"] == cam_hold.NO_FRAME_AGE, "s0's pillarL frame must not be shown in session s1"
    assert se[5]["meta"]["cam_age_s"]["repeatL"] == 0.0 and se[6]["meta"]["cam_age_s"]["repeatL"] > 0.0
    assert se[8]["meta"]["cam_age_s"]["repeatL"] == cam_hold.NO_FRAME_AGE, "a recover tick starts a new run: no held frame"
    assert se[8]["meta"]["cam_age_s"]["pillarL"] == cam_hold.NO_FRAME_AGE
    assert se[9]["meta"]["cam_age_s"]["pillarL"] == 0.0
    # (e) main is never held: a tick without a main frame is not written
    rec, _ = _stagger_rec(tmp, "hold_main", 10, every={"main": 2})
    ds = OccShardDataset(recording_to_shards(rec, tmp / "hold_main_sh", cfg, map_labels=False))
    assert sorted(_by_i(ds)) == [0, 2, 4, 6, 8], sorted(_by_i(ds))
    # (f) every sample carries every rig cam: before a cam's first frame it is black, age -1
    rec, _ = _stagger_rec(tmp, "hold_first", 6, every={}, start={"rear": 3, "repeatR": 2})
    fi = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_first_sh", cfg, map_labels=False)))
    assert sorted(fi[0]["images"]) == sorted(c.cam_id for c in rig_cams(cfg)), "all 8 cams in the very first sample"
    assert fi[0]["meta"]["cam_age_s"]["rear"] == -1.0 and sorted(fi[0]["meta"]["cams_black"]) == ["rear", "repeatR"], fi[0]["meta"]
    assert not fi[2]["images"]["rear"].any() and fi[2]["images"]["repeatR"].any() and sorted(fi[2]["meta"]["cams_black"]) == ["rear"]
    assert fi[3]["meta"]["cams_black"] == []
    # the builder's ages are cam_hold's own plan over the same rows
    from python.data.strip_writer import read_state_jsonl

    plan = cam_hold.hold_plan(read_state_jsonl(rec / "state.jsonl"))
    for i, smp in fi.items():
        for cam in cam_hold.CAM_AGE_ORDER:
            assert abs(smp["meta"]["cam_age_s"][cam] - plan[i][cam][1]) < 1e-9, (i, cam, smp["meta"]["cam_age_s"][cam], plan[i][cam])
    # (g) "now" is main's own stamp (cam_hold.row_now), not the row clock: main stamped 0.12 s before its row is still this tick's
    rec, _ = _stagger_rec(tmp, "hold_now", 8, shift={("main", i): -0.12 for i in range(8)})
    nw = _by_i(OccShardDataset(recording_to_shards(rec, tmp / "hold_now_sh", cfg, map_labels=False)))
    assert sorted(nw) == list(range(8)), f"main lagging the row clock must not drop ticks: {sorted(nw)}"
    assert nw[7]["meta"]["cam_age_s"]["main"] == 0.0 and abs(nw[7]["meta"]["cam_age_s"]["rear"] - cam_hold.quantise_age(0.4 - 0.12)) < 1e-9, nw[7]["meta"]["cam_age_s"]
    print("hold rule: cap 1.5 s (default), 15 Hz ages, look-ahead refused, session/recover reset, main never held, all 8 cams per sample, == hold_plan OK")


def check_rig_fails_closed(tmp: Path) -> None:
    """A missing / empty / partial / unknown cameras.json is an error, never a silent yaml rig or a shrunken sample."""
    cfg = _small_cfg()
    RigError = getattr(occ_shards, "RigError", None)

    def refuses(rec: Path, *words: str, **kw) -> None:
        try:
            recording_to_shards(rec, tmp / f"{rec.name}_{len(list(tmp.iterdir()))}", cfg, map_labels=False, **kw)
        except Exception as e:  # noqa: BLE001
            assert RigError is not None and isinstance(e, RigError), f"{rec.name}: wrong error {type(e).__name__}: {e}"
            assert all(w in str(e) for w in words), (words, str(e))
            return
        raise AssertionError(f"{rec.name}: built shards from a bad rig instead of failing")

    def rec_with(name: str, payload: object | None) -> Path:
        rec = tmp / name
        _write_rec(rec, {c.cam_id: c for c in rig_cams(cfg)}, 2)
        if payload is not None:
            (rec / "cameras.json").write_text(json.dumps(payload))
        return rec

    from python.data.raw_frames import camera_sidecar

    full = [dict(r) for r in camera_sidecar(cfg)]
    refuses(rec_with("rig_missing", None), "cameras.json", "missing")
    refuses(rec_with("rig_empty", {"kind": "gvd_raw_cameras", "cameras": []}), "no cameras")
    refuses(rec_with("rig_nokey", {"kind": "gvd_raw_cameras"}), "no cameras")
    refuses(rec_with("rig_unknown", {"cameras": [dict(full[0], id="dashcam")]}), "lacks rig cameras")
    refuses(rec_with("rig_partial", {"cameras": [r for r in full if r["id"] == "main"]}), "lacks rig cameras", "rear")
    refuses(rec_with("rig_noid", {"cameras": [{"pos_m": [0, 0, 1]}]}), "without an id")
    # the yaml rig is an explicit opt-in, and only for a MISSING file
    ds = OccShardDataset(recording_to_shards(rec_with("rig_yaml_ok", None), tmp / "rig_yaml_ok_sh", cfg, map_labels=False, allow_yaml_rig=True))
    assert ds[0]["meta"]["rig_source"] == "yaml_fallback" and len(ds[0]["images"]) == 8
    ds.close()
    short = dict(cfg, cameras=[c for c in cfg["cameras"] if c["id"] != "rear"])
    try:  # a yaml rig that lacks a requested camera is no rig either
        recording_to_shards(rec_with("rig_yaml_short", None), tmp / "rig_yaml_short_sh", short, map_labels=False, allow_yaml_rig=True)
    except Exception as e:  # noqa: BLE001
        assert RigError is not None and isinstance(e, RigError) and "rear" in str(e), (type(e), e)
    else:
        raise AssertionError("yaml rig without 'rear' accepted")
    refuses(rec_with("rig_empty_allow", {"cameras": []}), "no cameras", allow_yaml_rig=True)
    refuses(rec_with("rig_partial_allow", {"cameras": [r for r in full if r["id"] == "main"]}), "lacks rig cameras", allow_yaml_rig=True)
    # a smaller rig only on request: rgb_cams names it, and the partial file covers it
    ds = OccShardDataset(recording_to_shards(rec_with("rig_small", {"cameras": [r for r in full if r["id"] == "main"]}), tmp / "rig_small_sh", cfg,
                                             map_labels=False, rgb_cams=["main"]))
    assert ds[0]["meta"]["rig_source"] == "cameras.json" and sorted(ds[0]["images"]) == ["main"]
    ds.close()
    # the CLI refuses without the flag too
    try:
        occ_shards.main([str(tmp / "rig_missing"), str(tmp / "cli_refuse")])
    except Exception as e:  # noqa: BLE001
        assert RigError is not None and isinstance(e, RigError), type(e)
    else:
        raise AssertionError("CLI built shards without cameras.json")
    print("rig: missing / empty / no-key / unknown / partial / no-id cameras.json all raise RigError; yaml only with allow_yaml_rig for a missing file OK")


def check_cameras_json(tmp: Path) -> None:
    from python.data.raw_frames import camera_sidecar
    from python.perception.occ_geometry import cam_from_sidecar
    from python.train.occ_labels import build_occ_labels

    cfg = _small_cfg()
    recs = [dict(r) for r in camera_sidecar(cfg)]
    for r in recs:  # the recording's rig: every cam 0.5 m higher than the yaml
        r["pos_m"] = [r["pos_m"][0], r["pos_m"][1], r["pos_m"][2] + 0.5]
    jcams = {r["id"]: cam_from_sidecar(r) for r in recs}
    ycams = {c.cam_id: c for c in rig_cams(cfg)}
    rec = tmp / "rigjson"
    _write_rec(rec, {k: jcams[k] for k in ("main", "narrow", "wide")}, 2)
    (rec / "cameras.json").write_text(json.dumps({"kind": "gvd_raw_cameras", "cameras": recs}))
    ds = OccShardDataset(recording_to_shards(rec, tmp / "rigjson_sh", cfg, rgb_cams=["main"], map_labels=False))
    planes = {c: render(jcams[c])[:2] for c in ("main", "narrow", "wide")}
    rng = lambda: np.random.default_rng(0)  # noqa: E731
    want = build_occ_labels(planes, jcams, sem_classes=SEM_CLASSES, rng=rng())
    wrong = build_occ_labels(planes, {c: ycams[c] for c in planes}, sem_classes=SEM_CLASSES, rng=rng())
    assert not np.array_equal(want.keys, wrong.keys)
    s = ds[0]
    assert s["meta"]["rig_source"] == "cameras.json", s["meta"].get("rig_source")
    assert np.array_equal(s["keys"], want.keys), "labels not projected with the recording's cameras.json"
    ds.close()
    (rec / "cameras.json").unlink()
    ds = OccShardDataset(recording_to_shards(rec, tmp / "rigyaml_sh", cfg, rgb_cams=["main"], map_labels=False, allow_yaml_rig=True))
    assert ds[0]["meta"]["rig_source"] == "yaml_fallback" and np.array_equal(ds[0]["keys"], wrong.keys)
    ds.close()
    print("rig: cameras.json projects the labels; yaml only as an explicit (allow_yaml_rig) fallback OK")


def check_map_labels(tmp: Path) -> None:
    from python.collect.road_dump import load_road_dump
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    polys, _ = load_road_dump(ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz")
    road = max(polys, key=lambda p: len(p.xy))
    k = len(road.xy) // 2
    xy = np.asarray(road.xy, dtype=np.float64)
    z = float(road.z[k]) if road.z and road.z[k] is not None else 0.0
    d = xy[k + 1] - xy[k - 1]
    ego = {"pos": [float(xy[k, 0]), float(xy[k, 1]), z], "dir": [float(d[0]), float(d[1]), 0.0]}
    cfg = _small_cfg()
    cams = {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in ("main", "narrow", "wide")}
    rec = tmp / "maprec"
    _write_rec(rec, cams, 2, ego=ego, cameras_json=True)
    rows = [json.loads(line) for line in (rec / "state.jsonl").read_text().splitlines()]
    rows[1]["ego"] = None  # no pose this tick: camera labels only
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "clip_tags.json").write_text(json.dumps({"kind": "gvd_clip_tags", "map": "west_coast_usa"}))
    ds = OccShardDataset(recording_to_shards(rec, tmp / "map_sh", cfg, rgb_cams=["main"]))
    assert len(ds) == 2, len(ds)
    s0, s1 = ds[0], ds[1]
    assert s0["meta"]["map_labels"] is True and s0["meta"]["map_name"] == "west_coast_usa", s0["meta"]
    drv = OCC_CLASSES.index("drivable")
    ground = 5
    cells = G.cell_of_key(s0["keys"])
    behind = (cells[:, 2] == ground) & (s0["cls"] == drv) & (G.centers_of_keys(s0["keys"])[:, 1] < -2.0)
    assert behind.sum() > 50, f"map drivable behind the ego (beyond the front cams): {int(behind.sum())}"
    assert s0["meta"]["map_drivable_out_of_view"] > 0  # behind the ego: no front cam sees it (hid 2)
    hb = s0["hid"][behind]
    assert (hb == 2).all(), np.bincount(hb, minlength=3)
    assert s1["meta"]["map_labels"] is False and s1["keys"].size > 0
    cam_only = G.centers_of_keys(s1["keys"])[:, 1]
    assert (cam_only < -2.0).sum() == 0, "no-pose row must stay camera-only"
    ds.close()
    print(f"map: ground layer merged ({int(behind.sum())} drivable cells behind the ego, map from clip_tags); no-pose row camera-only OK")


def _poly(xy, z, width=7.0):
    from python.debug.gt_geom import RoadPoly

    return RoadPoly("t", [tuple(map(float, p)) for p in xy], float(width), 0, None if z is None else list(z))


EGO0 = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}


def _ego_rot(pose) -> np.ndarray:
    f = np.asarray(pose["dir"], np.float64)
    u = np.asarray(pose.get("up") or (0.0, 0.0, 1.0), np.float64)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    return np.stack([r, f / np.linalg.norm(f), np.cross(r, f / np.linalg.norm(f))])


def _render_world(cam, pose=None, prof=((-1e3, 0.2), (1e3, 0.2)), *, wall=None, road_x=None, cars=()):
    """(depth_cm, sem, bgr) of a world ground ``z = prof(y)`` (piecewise linear, flat past its ends), ASPHALT
    (GRASS outside ``road_x`` = (x0, x1)), plus an optional ``wall`` box (lo, hi) in the WORLD frame (GRASS: a
    non-road solid), seen by ``cam`` (ego frame) from ego ``pose`` (None: ego frame = world)."""
    from python.perception.occ_geometry import pixel_rays
    from synthetic_occ import SEM_BOX, SEM_GRASS, SEM_GROUND, SEM_SKY, _box_hit

    vs, us = np.mgrid[0:cam.height, 0:cam.width]
    d = pixel_rays(cam, us.reshape(-1), vs.reshape(-1))
    o = np.asarray(cam.pos, np.float64)
    if pose is not None:
        R = _ego_rot(pose)
        o, d = np.asarray(pose["pos"], np.float64) + o @ R, d @ R
    P = np.asarray(prof, np.float64)
    P = np.concatenate([[[-1e4, P[0, 1]]], P, [[1e4, P[-1, 1]]]])
    t = np.full(d.shape[0], np.inf)
    for (ya, za), (yb, zb) in zip(P[:-1], P[1:]):
        sl = (zb - za) / (yb - ya)
        den = d[:, 2] - sl * d[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (za + sl * (o[1] - ya) - o[2]) / den
        y = o[1] + tt * d[:, 1]
        ok = np.isfinite(tt) & (tt > 0) & (y >= ya) & (y <= yb)
        t = np.where(ok & (tt < t), tt, t)
    sem = np.full(d.shape[0], SEM_GROUND, np.int64)
    if wall is not None:
        tw = _box_hit(o[None, :], d, wall[0], wall[1])
        sem = np.where(tw < t, SEM_GRASS, sem)
        t = np.minimum(t, tw)
    for lo, hi in cars:  # world boxes, semantic CAR
        tc = _box_hit(o[None, :], d, lo, hi)
        sem = np.where(tc < t, SEM_BOX, sem)
        t = np.minimum(t, tc)
    p = o + d * np.where(np.isfinite(t), t, 0.0)[:, None]
    if road_x is not None:
        sem = np.where((sem == SEM_GROUND) & ((p[:, 0] < road_x[0]) | (p[:, 0] > road_x[1])), SEM_GRASS, sem)
    sky = ~np.isfinite(t) | (t >= cam.far_m)
    sem = np.where(sky, SEM_SKY, sem)
    cm = np.clip(np.rint(np.where(sky, cam.far_m, t) * 100.0), 0, 65535).astype(np.uint16)
    bgr = np.zeros((d.shape[0], 3), np.uint8)
    bgr[sem == SEM_GROUND] = (90, 90, 90)
    bgr[sem == SEM_GRASS] = (40, 140, 40)
    bgr[sem == SEM_BOX] = (30, 30, 200)
    bgr[sky] = (230, 180, 120)
    shape = (cam.height, cam.width)
    return cm.reshape(shape), sem.astype(np.uint8).reshape(shape), bgr.reshape(shape + (3,))


def _map_shards(tmp: Path, name: str, roads, *, ticks: int = 1, cams=("main", "narrow", "wide"), renderer=None, row_extra=None):
    """One-tick recording of the synthetic scene (flat ground at ego z 0.2, or ``renderer``) built with ``roads`` and without the map."""
    cfg = _small_cfg()
    rec = tmp / name
    _write_rec(rec, {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in cams}, ticks, ego=EGO0, cameras_json=True, renderer=renderer,
               row_extra=row_extra)
    on = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_map", cfg, rgb_cams=["main"], roads=roads))
    off = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_cam", cfg, rgb_cams=["main"], map_labels=False))
    return on, off


def check_map_ground(tmp: Path) -> None:
    """O19: the flat map ground layer is written on the ego's deck only; off-deck / unknown-height cells are UNKNOWN."""
    from python.data.occ_shards import map_roads_near

    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    # (1) clip_000 i=44-50 downhill: the ego lane is 0.4 m (y 15) to 1.9 m (y 55) BELOW the layer. Flat before y 15.
    ys = np.arange(-20.0, 61.0, 5.0)
    zs = np.where(ys <= 15.0, 0.0, -(0.4 + 1.5 * (ys - 15.0) / 40.0))
    zs[ys == 15.0] = -0.4
    # the camera sees the same descent (the ego frame's ground is 0.2 above the road z, as in the flat scene)
    on, off = _map_shards(tmp, "downhill", [_poly([(0, y) for y in ys], zs)], renderer=lambda cam: _render_world(cam, prof=list(zip(ys, zs + 0.2))))
    s, c = on[0], off[0]
    new = ~np.isin(s["keys"], c["keys"])
    ctr = G.centers_of_keys(s["keys"])
    mapd = (s["cls"] == drv) & new
    assert mapd.sum() > 100, f"the flat part of the road must still be labelled: {int(mapd.sum())}"
    # the measured surface (0.2) +- SURF_TOL_M (0.15) is left at z -0.15 (y 11.9): the piece ends there, plus its end cap
    assert ctr[new, 1].max() <= 12.0 + 3.5 + 3.0 + G.voxel_m, f"map cell at y={ctr[new, 1].max():.1f}: past the deck (the road is 0.4-1.9 m below the layer from y 15)"
    assert not (mapd & (ctr[:, 1] > 12.0 + 3.5 + G.voxel_m)).any(), "map-drivable cells on the descent (air over the road)"
    assert (mapd & (ctr[:, 1] > 8.0)).any(), "the stretch of the road still in the layer (y <= 12) is labelled, not dropped with its far vertex"
    far = (G.centers_of_keys(c["keys"])[:, 1] > 20.0)
    assert np.isin(c["keys"][far], s["keys"]).all(), "the map removed camera cells on the descent"
    from python.train.occ_map_labels import MapRoad, build_map_labels

    flat = build_map_labels([MapRoad(np.array([[0.0, y] for y in ys]), 7.0, zs)])  # the flat layer ignores z
    assert (flat.cls == 1).any() and (G.centers_of_keys(flat.drivable_keys)[:, 1] > 40.0).any(), "precondition: the flat layer labels the descent"
    assert s["meta"]["map_unknown_cells"] + s["meta"]["map_cells"] == G.shape[0] * G.shape[1] and s["meta"]["map_unknown_cells"] > 0
    on.close(); off.close()
    # (2) flat, then a 5.7 deg climb (10 %) from y 3, seen by the camera: the road is labelled up to where its surface
    # leaves the measured one by SURF_TOL_M (0.15 m: y 4.5), at the layer cell; beside it OTHER within reach
    cy = np.arange(-20.0, 36.0, 1.0)
    cz = np.where(cy <= 3.0, 0.0, 0.1 * (cy - 3.0))
    on, off = _map_shards(tmp, "slope", [_poly([(0, y) for y in cy], cz)], renderer=lambda cam: _render_world(cam, prof=list(zip(cy, cz + 0.2))))
    s, c = on[0], off[0]
    cells = G.cell_of_key(s["keys"])
    ctr = G.centers_of_keys(s["keys"])
    new = ~np.isin(s["keys"], c["keys"])
    mapd = (s["cls"] == drv) & new
    assert mapd.sum() > 20, int(mapd.sum())
    assert (cells[new, 2] == 5).all()
    assert (new & (s["cls"] != drv)).sum() > 20, "other cells beside the on-deck road (within reach) are written"
    assert ctr[mapd, 1].max() <= 4.5 + 3.5 + G.voxel_m, "map drivable on the climb past the measured surface band"
    on.close(); off.close()
    # (2b) the same map with a FLAT camera ground: the image contradicts the map's climb, the road is not written at all
    on, off = _map_shards(tmp, "slope_flatcam", [_poly([(0, y) for y in cy], 0.1 * cy)])  # a climb from y 0 the camera does not see
    assert on[0]["meta"]["map_labels"] is True and on[0]["meta"]["map_cells"] == 0, on[0]["meta"]["map_cells"]
    on.close(); off.close()
    # (3) a flat road that matches the camera ground (z 0.2 in the ego frame) removes no camera cell; free samples inside a labelled cell go
    flat_r = [_poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], [0.0] * 16)]
    on, off = _map_shards(tmp, "flat", flat_r)
    fk = G.keys_of(off[0]["free"].astype(np.float64))
    gone = np.isin(fk, on[0]["keys"])  # free samples that sit in a labelled cell
    assert gone.any(), "precondition: camera free samples fall in the map cells"
    assert on[0]["free"].shape[0] == int((~gone).sum()), "the map removed free samples that are not inside a labelled cell"
    assert not np.isin(G.keys_of(on[0]["free"].astype(np.float64)), on[0]["keys"]).any(), "a free sample is left inside a labelled cell"
    assert (G.cell_of_key(fk[gone])[:, 2] == 5).all(), "only free samples in the ground cell itself (z 0.0-0.4) may go on a matching road"
    assert np.isin(off[0]["keys"], on[0]["keys"]).all(), "map removed camera-labelled cells"
    assert on[0]["meta"]["map_drivable"] > 100
    on.close(); off.close()
    # (4) a second road 1 m ABOVE / BELOW the ego's road (another deck: the camera sees flat ground there) writes no cell
    ego_r = _poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], [0.0] * 16)
    for z in (1.0, -1.0):
        side = _poly([(12, y) for y in np.arange(-20.0, 60.0, 5.0)], [z] * 16)
        on, off = _map_shards(tmp, f"off{z:+.0f}", [ego_r, side])
        ctr = G.centers_of_keys(on[0]["keys"])
        new = ~np.isin(on[0]["keys"], off[0]["keys"])
        assert on[0]["meta"]["map_labels"] is True and on[0]["meta"]["map_drivable"] > 0, z
        assert not ((on[0]["cls"] == drv) & new & (ctr[:, 0] > 8.4)).any(), f"road on another deck ({z:+} m) labelled drivable"
        on.close(); off.close()
    # (5) heights unknown: a road without z, or a point without z, writes no map cell (never a guessed flat one)
    on, off = _map_shards(tmp, "noz", [_poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], None)])
    assert on[0]["meta"]["map_labels"] is True and on[0]["meta"]["map_cells"] == 0
    assert np.array_equal(on[0]["keys"], off[0]["keys"]) and np.array_equal(on[0]["cls"], off[0]["cls"]), "a road with no z must not label the flat layer"
    on.close(); off.close()
    part = map_roads_near([_poly([(0, 0), (0, 10), (0, 20)], [0.0, None, 0.0])], EGO0)
    assert len(part) == 1 and np.isnan(part[0].z[1]) and np.isfinite(part[0].z[[0, 2]]).all(), "a point with no height stays unknown"
    from python.train.occ_map_labels import CamSurface

    nosurf = CamSurface(np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool), np.zeros((0, 2)), 0.0, 0.4)
    assert occ_shards.map_deck_roads(part, nosurf) == [], "no camera surface: nothing is on the deck"
    # (6) deck gate: other decks (over / underpasses) are not this ground layer; the same road within the gate is
    for z, kept in ((6.0, 0), (-6.0, 0), (3.0, 1), (-3.0, 1), (0.0, 1)):
        got = map_roads_near([_poly([(0, 0), (0, 30)], [z, z])], EGO0)
        assert len(got) == kept, (z, len(got))
    assert len(map_roads_near([_poly([(0, 0), (0, 30)], [None, None])], EGO0)) == 1  # no z: judged in plan only here, then unknown
    # (7) radius: a long segment crossing the grid with both ends far away is kept (distance to the SEGMENT), a far road is not
    assert len(map_roads_near([_poly([(-60, 20), (60, 20)], [0, 0])], EGO0)) == 1
    assert len(map_roads_near([_poly([(-300, 20), (300, 20)], [0, 0])], EGO0)) == 1, "crosses the grid, ends at 300 m"
    assert len(map_roads_near([_poly([(-60, 200), (60, 200)], [0, 0])], EGO0)) == 0
    # (7b) the free filter sees the stored float16 value: 0.4000001 is z cell 6 as float32 but 0.3999 (cell 5) once stored
    key5 = G.keys_of(np.array([[1.0, 1.0, 0.2]]))
    kept = occ_shards.drop_free_in_labelled(np.array([[1.0, 1.0, 0.4000001], [1.0, 1.0, 1.0], [1.0, 1.0, 0.2]], np.float32), key5)
    assert kept.dtype == np.float16 and kept.shape == (1, 3) and float(kept[0, 2]) > 0.9, kept
    assert occ_shards.drop_free_in_labelled(np.zeros((0, 3), np.float32), key5).shape == (0, 3)
    # (8) the seam: deck_roads clips each segment to the stretch whose surface is in the layer voxel [lo, lo+0.4)
    from python.train.occ_map_labels import deck_roads

    lo = G.z_min + 5 * G.voxel_m
    v = G.voxel_m

    def spans(zv, ys=None, **kw):
        ys = np.arange(len(zv), dtype=float) * 12.0 if ys is None else ys
        got = deck_roads([MapRoad(np.array([[0.0, y] for y in ys]), 6.0, np.asarray(zv, float))], **kw)
        return [(round(float(g.xy[0, 1]), 6), round(float(g.xy[-1, 1]), 6)) for g in got]

    assert spans([lo - v, lo + 2 * v]) == [(4.0, 8.0)], spans([lo - v, lo + 2 * v])  # crosses the voxel: clipped at 1/3..2/3
    assert spans([lo + 2 * v, lo - v]) == [(4.0, 8.0)], "descending"
    assert spans([lo - 2 * v, lo + 0.5 * v, lo + 0.6 * v, lo + 3 * v]) == [(9.6, 26.0)], "clipped at both ends, the full segment between joins them"
    assert spans([lo + 0.1, lo + 0.2, lo + 0.3]) == [(0.0, 24.0)], "touching stretches are one piece"
    assert spans([lo, lo]) == [(0.0, 12.0)] and spans([lo + v - 1e-6, lo + v - 1e-6]) == [(0.0, 12.0)], "voxel bounds: low inclusive"
    assert spans([lo - 1e-6, lo - 1e-6]) == [] and spans([lo + v, lo + v]) == [], "voxel bounds: high exclusive, below out"
    assert spans([lo + 0.1, np.nan, lo + 0.1]) == [] and spans([lo + 0.1, lo + 0.1, np.nan, lo + 0.1, lo + 0.1]) == [(0.0, 12.0), (36.0, 48.0)], "NaN ends a piece"
    assert spans([lo + 0.2, lo + 0.2], z_bias_m=0.3) == [] and spans([lo - 0.3, lo - 0.3], z_bias_m=0.3) == [(0.0, 12.0)], "the bias moves the surface"
    assert deck_roads([MapRoad(np.array([[0.0, 0.0], [0.0, 12.0]]), 6.0, None)]) == [], "no z: not on the deck"
    ring = MapRoad(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]), 4.0, np.full(4, lo + 0.1), closed=True)
    assert len(deck_roads([ring])) == 1 and deck_roads([ring])[0].xy.shape[0] == 5, "a closed ring stays one run (first vertex repeated)"
    road = MapRoad(np.array([[0.0, 0.0], [0.0, 40.0]]), 6.0, np.array([lo + 0.1, lo + 0.1]))
    ml = build_map_labels([road], reach_m=3.0)
    xs = G.centers_of_keys(ml.keys)
    assert (G.cell_of_key(ml.keys)[:, 2] == 5).all() and 0 < ml.keys.size < G.shape[0] * G.shape[1]
    assert np.abs(xs[:, 0]).max() <= 3.0 + 3.0 + G.voxel_m and (ml.cls[np.abs(xs[:, 0]) > 3.0 + G.voxel_m] == 0).all(), "other cells only beside the road, within reach"
    assert (ml.cls[(np.abs(xs[:, 0]) < 2.5) & (xs[:, 1] > 2) & (xs[:, 1] < 38)] == 1).all()
    assert build_map_labels([road], reach_m=0.0).keys.size < ml.keys.size
    flat_ml = build_map_labels([road])  # reach None: the flat layer over the whole grid
    assert flat_ml.keys.size == G.shape[0] * G.shape[1] and (G.cell_of_key(flat_ml.keys)[:, 2] == 5).all()
    print("map ground: clip_000 downhill unlabelled past the deck (flat before), 10% climb only its on-deck piece, "
          "off-deck / no-z roads write nothing, free filter, deck gate +-3 in / +-6 out, radius, seam OK")


def check_trainer_reads_age(tmp: Path) -> None:
    """occ_train feeds the shard's per-camera frame ages to the net, and every staggered sample loads."""
    from python.perception.occ_sparse import AGE_TAU_S, cam_weights
    from python.train import occ_train
    from python.train.occ_train import QueryDataset

    cfg = _small_cfg()
    rec, _ = _stagger_rec(tmp, "age_rec", 10, start={"rear": 3, "repeatR": 2}, row_extra=lambda i: {"recover": i in (8, 9)})  # i=0,1,2 lack cams: black, not absent
    ds = OccShardDataset(recording_to_shards(rec, tmp / "age_sh", cfg, map_labels=False))
    ncams = rig_cams(cfg)
    qd = QueryDataset(ds, ncams, n_occ=64, n_free=64, n_coarse=64)
    ids = [c.cam_id for c in ncams]
    for j in range(len(ds)):  # KeyError at i=0 / i=2 before
        out = qd[j]
        ages = ds[j]["meta"]["cam_age_s"]
        assert np.array_equal(out["cam_w"], cam_weights(ids, ages_s=ages)), (j, out["cam_w"], ages)
    j0, j7 = [k for k in range(len(ds)) if ds[k]["meta"]["i"] == 0][0], [k for k in range(len(ds)) if ds[k]["meta"]["i"] == 7][0]
    w0, w7 = qd[j0]["cam_w"], qd[j7]["cam_w"]
    assert w0[ids.index("rear")] == 0.0 and w0[ids.index("main")] == 1.0, "a black cam weighs 0, main 1"
    assert abs(w7[ids.index("rear")] - np.exp(-0.4 / AGE_TAU_S)) < 1e-6 and 0 < w7[ids.index("rear")] < w7[ids.index("pillarL")] < 1.0, w7
    # a sample missing a rig cam's age is an error, never "fresh"
    try:
        occ_train.shard_cam_weights(ids, {"cam_age_s": {"main": 0.0}})
    except ValueError as e:
        assert "rear" in str(e)
    else:
        raise AssertionError("a partial cam_age_s was accepted")
    assert np.array_equal(occ_train.shard_cam_weights(ids, {}), np.ones(len(ids), np.float32)), "no ages at all (pre-stagger shard): all fresh"
    # train() hands the net the real ages (not only cam_drop's random ones)
    try:
        import torch
    except ImportError:
        from gvd_test_env import skip_check

        skip_check("trainer_reads_age.train_loop", "torch not installed")
        ds.close()
        print("trainer: QueryDataset over a staggered shard loads every sample; cam_w == cam_weights(ages) OK (train loop skipped: no torch)")
        return
    from python.train.occ_labels import OCC_CLASSES

    seen: list[np.ndarray] = []

    class Stub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cam_ids = ids
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, images, pts, cam_w=None):
            seen.append(None if cam_w is None else cam_w.detach().cpu().numpy().copy())
            n = pts.shape[:-1]
            return {"occ": self.p.expand(n), "any": self.p.expand(*n, len(occ_train.LEVELS)), "cls": self.p.expand(*n, len(OCC_CLASSES))}

    occ_train.train(ds, ncams, steps=2, batch_size=4, net=Stub(), n_occ=64, n_free=64, n_coarse=64, cam_drop=0.0)
    assert seen and all(w is not None and w.shape == (4, 8) for w in seen), "train() passed no per-camera weights without cam_drop"
    assert all(((w == 0).any(axis=1) | (w < 1).any(axis=1)).all() for w in seen), "weights carry stale / black cams"
    real = [w.copy() for w in seen]
    seen.clear()
    occ_train.train(ds, ncams, steps=2, batch_size=4, net=Stub(), n_occ=64, n_free=64, n_coarse=64, cam_drop=0.5)  # same seed: same batches
    assert len(seen) == len(real) and all(w.shape == (4, 8) for w in seen)
    assert all((w <= r + 1e-6).all() for w, r in zip(seen, real)), "cam_drop must multiply the recorded ages, never replace them (a black cam stays 0)"
    assert any((w < r - 1e-6).any() for w, r in zip(seen, real)), "cam_drop=0.5 dropped nothing"
    ds.close()
    print("trainer: every staggered sample loads (no KeyError); cam_w == cam_weights(recorded ages); train() passes them to the net, with and without cam_drop OK")


# ---------------- #298 r3 (Skeptic r2 verdict on e3b8353: Fix 1-4) ----------------

def _cam_rows(tmp: Path, name: str, poses, frames, *, stamps, cams=("main", "narrow", "wide"), roads=None, extra=None):
    """Recording whose row k has ego pose ``poses[k]`` (+ ``ego.pc_before/pc_after``, ``ego.sim_t``) and images
    ``frames(k, cid, cam)``; ``stamps(k)`` -> the main stamp fields (cap_*) or {}. Returns (map shards, camera shards)."""
    cfg = _small_cfg()
    geo = {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in cams}
    rec = tmp / name
    rows = []
    for k, pose in enumerate(poses):
        files = {}
        for cid, cam in geo.items():
            d, sm, bgr = frames(k, cid, cam)
            for kind, arr in (("", bgr), ("_depth", d), ("_sem", sm)):
                rel = f"raw/{cid}{kind}/{k:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel, "t": 100.0 + 0.1 * k}
        files["main"].update(stamps(k))
        ego = dict(pose, pc_before=500.0 + 0.1 * k - 0.001, pc_after=500.0 + 0.1 * k + 0.001, sim_t=20.0 + 0.1 * k)
        row = {"i": k, "t": 100.0 + 0.1 * k + 0.17, "cams": files, "ego": ego}
        row.update((extra or {}).get(k, {}))
        rows.append(row)
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
    from python.data.raw_frames import camera_sidecar

    (rec / "cameras.json").write_text(json.dumps({"kind": "gvd_raw_cameras", "cameras": [dict(r) for r in camera_sidecar(cfg)]}))
    on = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_map", cfg, rgb_cams=["main"], roads=roads))
    off = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_cam", cfg, rgb_cams=["main"], map_labels=False))
    return on, off, rec


def _ego_to_world(pose, pts):
    return np.asarray(pose["pos"], np.float64) + np.asarray(pts, np.float64) @ _ego_rot(pose)


def _prof_z(prof, y):
    P = np.asarray(prof, np.float64)
    return np.interp(y, P[:, 0], P[:, 1])


def _seg_dist2(pts, xy):
    from python.train.occ_map_labels import _seg_dist

    xy = np.asarray(xy, np.float64)
    return _seg_dist(np.asarray(pts, np.float64)[:, :2], xy[:-1], xy[1:])


def _map_added(on, off, j):
    a, b = on[j], off[j]
    new = ~np.isin(a["keys"], b["keys"])
    return a["keys"][new], a["cls"][new], a, b


# A pitched drive: flat world road (y < 0) then an 8 % climb; a cross road at y = 14 (world). The car runs at
# 15 m/s; every row's main image was CAPTURED 0.25 s (2.5 rows) BEFORE that row's pose read, at a pitch
# 1.5 deg different from the row's (pitch transition). Ground truth = the continuous pose at the capture time.
R3_PROF = [(-200.0, 0.0), (0.0, 0.0), (200.0, 16.0)]
R3_CROSS_Y = 14.0
R3_LAG = 0.25


def _r3_pose(t_s: float) -> dict:
    y = -6.0 + 15.0 * t_s
    g = 0.08 * float(np.clip((y + 1.5) / 3.0, 0.0, 1.0))  # the body pitches onto the grade over its 3 m wheelbase
    pitch = np.arctan(g) + np.radians(1.5) * np.sin(4.0 * t_s)  # body pitch oscillates on top of the grade
    f = np.array([0.0, np.cos(pitch), np.sin(pitch)])
    u = np.array([0.0, -np.sin(pitch), np.cos(pitch)])
    pos = np.array([0.0, y, _prof_z(R3_PROF, y)]) - 0.2 * u  # the camera ground sits at ego z +0.2 (as synthetic_occ)
    return {"pos": pos.tolist(), "dir": f.tolist(), "up": u.tolist()}


def _r3_roads():
    ys = np.arange(-60.0, 121.0, 2.0)
    main = _poly([(0, y) for y in ys], _prof_z(R3_PROF, ys))
    xs = np.arange(-60.0, 61.0, 4.0)
    cross = _poly([(x, R3_CROSS_Y) for x in xs], [float(_prof_z(R3_PROF, R3_CROSS_Y))] * len(xs))
    return [main, cross]


def _stamp(clock="perf", lag=R3_LAG, unc=0.0):
    def f(k):
        t = (500.0 if clock == "perf" else 20.0) + 0.1 * k - lag
        return {"cap_est": t, "cap_lo": t - unc, "cap_hi": t + unc, "cap_unc_s": unc, "cap_clock": clock}
    return f


def _r3_drive(tmp: Path, name: str, stamps, n: int = 8):
    poses = [_r3_pose(0.1 * k) for k in range(n)]
    frames = lambda k, cid, cam: _render_world(cam, _r3_pose(0.1 * k - R3_LAG), R3_PROF)  # noqa: E731
    return _cam_rows(tmp, name, poses, frames, stamps=stamps, roads=_r3_roads())


def check_r3_image_pose(tmp: Path) -> None:
    """Fix 1 (blocker): map labels are built at the CAPTURE pose of the image (cams.main.cap_est in its declared
    clock, interpolated between the bracketing pose reads), not at the row pose. Pitched synthetic drive, frame stamp
    0.25 s behind the row: every map cell written must match the image-time world (road / not road, ground in the cell)."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    roads = _r3_roads()
    checked = 0
    for clock, unc in (("perf", 0.0), ("sim_state", 0.0), ("perf", 0.02)):
        on, off, _ = _r3_drive(tmp, f"r3pose_{clock}{unc}", _stamp(clock, unc=unc))
        late_k = []
        for j in range(len(on)):
            m = on[j]["meta"]
            k = int(m["i"])
            if k < 3:  # the stamp is before the first pose read: no bracket, never extrapolated
                late_k.append((k, m.get("map_labels"), m.get("map_pose")))
                continue
            if unc > 0 and m.get("map_pose") == "pose_uncertain":  # the pitch transition inside the window: skipped
                assert m.get("map_labels") is False and float(m["map_layer_shift_m"]) > 0.2, m
                continue
            keys, cls, _, _ = _map_added(on, off, j)
            assert (cls == drv).sum() > 50, f"row {k}: too few map drivable cells to judge ({int((cls == drv).sum())})"
            truth = _r3_pose(0.1 * k - R3_LAG)
            ctr = G.centers_of_keys(keys)
            w = _ego_to_world(truth, ctr)
            dmin = np.min([_seg_dist2(w, r.xy) for r in roads], axis=0)
            vox = G.voxel_m * 0.71
            bad_d = (cls == drv) & (dmin > 3.5 + vox)
            bad_o = (cls != drv) & (dmin < 3.5 - vox)
            assert not bad_d.any(), f"row {k} ({clock}): {int(bad_d.sum())} map-drivable cells off the road at the image pose"
            assert not bad_o.any(), f"row {k} ({clock}): {int(bad_o.sum())} map-other cells on the road at the image pose"
            # the image-time ground under each cell (along the cell's ego z axis) is in the cell's z range +- 0.1
            col = ctr.copy()
            for _ in range(3):  # walk the ego z of the column onto the world surface
                ww = _ego_to_world(truth, col)
                col[:, 2] -= (ww[:, 2] - _prof_z(R3_PROF, ww[:, 1])) / _ego_rot(truth)[2, 2]
            lo = G.z_min + G.cell_of_key(keys)[:, 2] * G.voxel_m
            off_z = (col[:, 2] < lo - 0.1) | (col[:, 2] >= lo + G.voxel_m + 0.1)
            assert not off_z.any(), f"row {k} ({clock}): {int(off_z.sum())} map cells a voxel off the image-time ground"
            assert m.get("map_labels") is True and m.get("map_pose") == f"stamped:{clock}", (k, m)
            assert abs(float(m["map_pose_lag_s"]) - R3_LAG) < 1e-6, m
            checked += 1
        assert late_k and all(lab is False and why == "no_bracket" for _, lab, why in late_k), late_k
        on.close(); off.close()
    assert checked >= 10, checked
    print(f"r3 image pose: {checked} pitched samples (stamp {R3_LAG} s behind the row, perf + sim_state): map cells match the capture-pose world OK")


def check_r3_pose_fails_closed(tmp: Path) -> None:
    """Fix 1: no stamp / undeclared or unknown clock / stamp outside [cap_lo, cap_hi] / a capture window whose pose
    spread moves the layer > half a voxel: NO map labels on that sample (camera labels unchanged), reason in meta."""
    cases = {
        "nostamp": (lambda k: {}, "no_cap_est"),
        "wall": (lambda k: dict(_stamp()(k), cap_clock="wall"), "clock_mismatch"),
        "noclock": (lambda k: {key: v for key, v in _stamp()(k).items() if key != "cap_clock"}, "clock_mismatch"),
        "outside": (lambda k: dict(_stamp()(k), cap_hi=_stamp()(k)["cap_est"] - 0.01), "bad_bracket"),
        "wide": (_stamp(unc=0.12), "pose_uncertain"),
    }
    for name, (st, why) in cases.items():
        on, off, _ = _r3_drive(tmp, f"r3fc_{name}", st, n=6)
        late = [on[j] for j in range(len(on)) if on[j]["meta"]["i"] >= 3]
        assert late and all(s["meta"]["map_labels"] is False for s in late), (name, [s["meta"].get("map_pose") for s in late])
        got = [s["meta"].get("map_pose") for s in late]
        if name == "wide":  # the first rows' window starts before the first pose read: no bracket for it either
            assert set(got) <= {why, "no_bracket_window"} and why in got, (name, got)
        else:
            assert all(g == why for g in got), (name, why, got)
        for j in range(len(on)):
            assert np.array_equal(on[j]["keys"], off[j]["keys"]) and np.array_equal(on[j]["cls"], off[j]["cls"]), name
        on.close(); off.close()
    print("r3 pose fails closed: no stamp / wall or undeclared clock / stamp outside its window / pose-uncertain window -> camera labels only OK")


def check_r3_crest_depth_gate(tmp: Path) -> None:
    """Fix 1b: the map says flat, the camera sees a crest (the road drops 8 % from y 10, 0.2-0.4 m below the map
    at 13-15 m, as clip_000 i=46/48). No map cell may sit where the sample's own depth puts the ground below it, and the
    one-voxel bias gate is gone: the image decides."""
    from python.perception.occ_geometry import DEFAULT_GRID as G

    prof = [(-100.0, 0.2), (10.0, 0.2), (100.0, 0.2 - 0.08 * 90.0)]
    road = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [0.0] * 60)
    on, off = _map_shards(tmp, "r3crest", [road], renderer=lambda cam: _render_world(cam, prof=prof))
    keys, cls, a, _ = _map_added(on, off, 0)
    ctr = G.centers_of_keys(keys)
    ground = _prof_z(prof, ctr[:, 1])
    lo = G.z_min + G.cell_of_key(keys)[:, 2] * G.voxel_m
    below = ground < lo - 0.1
    assert not below.any(), f"{int(below.sum())} map cells over the crest: the ground is >0.1 m below them (max {float((lo - ground)[below].max()):.2f} m)"
    assert a["meta"]["map_labels"] is True and a["meta"]["map_pose"] == "stamped:perf", a["meta"]  # the gate, not the pose
    print(f"r3 crest: map flat, camera crest -> {keys.size} map cells, 0 with the ground below the cell OK")
    on.close(); off.close()


def check_r3_camera_beats_map_other(tmp: Path) -> None:
    """Fix 2: a cell the camera labels drivable is never turned OTHER by the map (nor any camera class changed)."""
    from python.train.occ_labels import OCC_CLASSES
    from python.train.occ_map_labels import MapLabels, merge_targets

    drv, oth = OCC_CLASSES.index("drivable"), OCC_CLASSES.index("other")
    ck = np.array([10, 20, 30], np.int64)
    cc = np.array([drv, oth, OCC_CLASSES.index("vehicle")], np.uint8)
    k, c = merge_targets(ck, cc, MapLabels(np.array([10, 20, 30, 40], np.int64), np.array([0, 1, 1, 1], np.uint8)))
    got = dict(zip(k.tolist(), c.tolist()))
    assert got == {10: drv, 20: oth, 30: OCC_CLASSES.index("vehicle"), 40: 1}, f"merge_targets let the map change camera cells: {got}"
    # a narrow map road (4 m) inside a wide camera-seen asphalt (16 m): map OTHER beside it lands on camera road
    road = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [0.0] * 60, width=4.0)
    on, off = _map_shards(tmp, "r3d2o", [road], renderer=lambda cam: _render_world(cam, road_x=(-8.0, 8.0)))
    a, b = on[0], off[0]
    pos = np.searchsorted(a["keys"], b["keys"])
    assert np.array_equal(a["keys"][pos], b["keys"]), "a camera cell vanished"
    d2o = int(((b["cls"] == drv) & (a["cls"][pos] != drv)).sum())
    changed = int((a["cls"][pos] != b["cls"]).sum())
    assert d2o == 0 and changed == 0, f"map overrode {changed} camera cells ({d2o} camera-drivable -> other)"
    assert a["meta"]["map_cells"] > 0, "precondition: the map wrote cells"
    on.close(); off.close()
    print("r3 camera beats map: 0 camera-drivable cells turned OTHER, 0 camera classes changed OK")


def check_r3_walltop_contradicted(tmp: Path) -> None:
    """Fix 3 (hidden-cell rule): a 3 m map path ON a retaining wall (clip_000 i=46): the camera sees the wall's
    top / face (a solid non-road surface 2.4 m above the layer) in the path's columns, so the depth CONTRADICTS
    the path and it gets no drivable cell. The same path BEHIND the wall (never seen, nothing contradicts it) is
    NOT dropped: its cells keep drivable with hid=1 (no support is not a reason to drop)."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import HID_HIDDEN, OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    ego_r = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [0.0] * 60)
    wall = ((-13.0, 14.0, 0.2), (-10.5, 40.0, 2.6))
    on_wall = _poly([(-12.0, y) for y in np.arange(14.0, 40.0, 2.0)], [0.0] * 13, width=3.0)  # same map z as the ego road
    behind = _poly([(-16.0, y) for y in np.arange(16.0, 38.0, 2.0)], [0.0] * 11, width=3.0)
    on, off = _map_shards(tmp, "r3wall", [ego_r, on_wall, behind],
                          renderer=lambda cam: _render_world(cam, wall=wall, road_x=(-3.5, 3.5)))
    keys, cls, a, _ = _map_added(on, off, 0)
    ctr = G.centers_of_keys(keys)
    assert (cls == drv).sum() > 50, "precondition: the ego road is labelled"
    top = (cls == drv) & (ctr[:, 0] < -10.0) & (ctr[:, 0] > -13.4)
    assert not top.any(), f"{int(top.sum())} map drivable cells on the wall top (depth contradicts them)"
    s0 = on[0]
    pos = np.searchsorted(s0["keys"], keys)
    hid = s0["hid"][pos]
    hp = (cls == drv) & (ctr[:, 0] < -14.4) & (ctr[:, 0] > -17.6) & (ctr[:, 1] > 18.0) & (ctr[:, 1] < 36.0)
    assert hp.sum() >= 20, f"the hidden path behind the wall was dropped ({int(hp.sum())} drivable cells)"
    assert (hid[hp] == HID_HIDDEN).all(), np.bincount(hid[hp], minlength=3)
    on.close(); off.close()
    print(f"r3 wall top: path on the wall contradicted by depth -> 0 drivable; path behind it kept, {int(hp.sum())} cells hid=1; "
          f"ego road {int((cls == drv).sum())} OK")


def check_r3_dip_floor_contradicted(tmp: Path) -> None:
    """Contradiction per cell: a 3 m dip (0.8 m deep) across a long straight road the map calls flat. The road as
    a whole agrees with the camera (kept); over the dip the cameras' rays pass BELOW the claimed ground cell (its
    floor is free space), so those map cells are dropped, not kept as drivable air."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    road = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [0.0] * 60)
    prof = ((-1e3, 0.2), (9.0, 0.2), (9.01, -0.6), (12.0, -0.6), (12.01, 0.2), (1e3, 0.2))
    on, off = _map_shards(tmp, "r3dip", [road], renderer=lambda cam: _render_world(cam, prof=prof, road_x=(-3.5, 3.5)))
    keys, cls, a, _ = _map_added(on, off, 0)
    ctr = G.centers_of_keys(keys)
    over = (cls == drv) & (np.abs(ctr[:, 0]) < 3.0) & (ctr[:, 1] > 10.6) & (ctr[:, 1] < 11.8)
    past = (cls == drv) & (np.abs(ctr[:, 0]) < 3.0) & (ctr[:, 1] > 13.0)
    assert past.sum() > 20, f"precondition: the road past the dip is still labelled ({int(past.sum())})"
    assert not over.any(), f"{int(over.sum())} map drivable cells over the dip, where camera rays pass below the cell"
    on.close(); off.close()
    print(f"r3 dip: map drivable over the dip 0 (rays pass below the cell); road past it {int(past.sum())} cells OK")


R3_CAR_A = ((-1.0, 7.75, 0.2), (1.0, 12.25, 2.0))   # front car (world box, ego frame = world)
R3_CAR_B = ((-0.9, 15.0, 0.2), (0.9, 19.0, 1.4))    # rear car, lower and narrower: fully behind A


def _r3_traffic(i):
    def car(name, box):
        (x0, y0, z0), (x1, y1, z1) = box
        return {"name": name, "pos": [0.5 * (x0 + x1), 0.5 * (y0 + y1), z0], "dir": [0.0, 1.0, 0.0],
                "length": y1 - y0, "width": x1 - x0, "height": z1 - z0}
    return {"tags": {"traffic": [car("A", R3_CAR_A), car("B", R3_CAR_B)]}}


def check_r3_hidden_cells(tmp: Path) -> None:
    """Hidden-cell rule, per depth ray: (a) the road behind a car keeps drivable with hid=1; (b) a car behind a car:
    the rear car's box cells keep vehicle with hid=1; (c) a camera-seen road cell beside them and the front car's
    visible face are hid=0. Out of every view (behind the ego) is hid=2."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import HID_HIDDEN, HID_OUT_OF_VIEW, HID_SEEN, OCC_CLASSES, _box_cells

    drv, veh = OCC_CLASSES.index("drivable"), OCC_CLASSES.index("vehicle")
    road = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [0.0] * 60)
    on, off = _map_shards(tmp, "r3hid", [road], row_extra=_r3_traffic,
                          renderer=lambda cam: _render_world(cam, road_x=(-3.5, 3.5), cars=(R3_CAR_A, R3_CAR_B)))
    s = on[0]
    assert s["meta"]["traffic_pose"] == "stamped:perf" and s["meta"]["traffic_boxes"] == 2, s["meta"]
    lab = dict(zip(s["keys"].tolist(), zip(s["cls"].tolist(), s["hid"].tolist())))

    def at(x, y, z):
        return lab.get(int(G.keys_of(np.array([[x, y, z]]))[0]))

    # (a) road right behind car A (y 12.25..15): map drivable, hidden by A
    gz = 0.2
    behind_a = [at(x, y, gz) for x in (-0.6, -0.2, 0.2, 0.6) for y in (12.6, 13.0, 13.4, 13.8, 14.2, 14.6)]
    assert all(v == (drv, HID_HIDDEN) for v in behind_a), f"road behind the car: {behind_a}"
    # (b) every box cell of car B: vehicle, hidden
    b_center = {"center": np.array([0.0, 17.0, 0.2]), "size": (4.0, 1.8, 1.2), "yaw": 0.0}
    bk = _box_cells(G, b_center)
    bk = bk[bk >= 0]
    got_b = [lab.get(int(k)) for k in bk]
    assert len(bk) > 20 and all(v == (veh, HID_HIDDEN) for v in got_b), f"rear car: {got_b[:8]} ..."
    # (c) seen: road beside car A, and A's face toward the ego
    beside = at(2.6, 9.8, gz)
    assert beside == (drv, HID_SEEN), f"seen road beside the car: {beside}"
    face = [at(x, 7.9, z) for x in (-0.6, 0.2) for z in (0.6, 1.0)]
    assert all(v == (veh, HID_SEEN) for v in face), f"front car's visible face: {face}"
    # out of view: map road behind the ego
    assert at(0.2, -12.0, gz) == (drv, HID_OUT_OF_VIEW), at(0.2, -12.0, gz)
    # map OTHER only within OTHER_REACH_M (3 m) of the road edge (x = +-3.5)
    keys, cls, _, _ = _map_added(on, off, 0)
    ox = np.abs(G.centers_of_keys(keys[cls == OCC_CLASSES.index("other")])[:, 0])
    assert ox.size and ox.max() <= 3.5 + 3.0 + G.voxel_m, f"map OTHER {ox.max():.1f} m from the centre line"
    on.close(); off.close()
    print(f"r3 hidden cells: road behind a car drivable hid=1 ({len(behind_a)}), rear car {len(bk)} cells vehicle hid=1, "
          "seen road / front face hid=0, behind the ego hid=2 OK")


def check_r3_traffic_at_capture(tmp: Path) -> None:
    """Hidden-cell rule 3: traffic boxes are placed at main's capture stamp (pose AND traffic lerped to cap_est),
    never at the row; no stamp or no traffic bracket: no boxes (fail closed)."""
    from python.data.occ_shards import image_pose, image_traffic

    def row(i, pc, ego_y, car_y, stamp=None):
        r = {"i": i, "t": 100.0 + 0.2 * i, "ego": {"pos": [0.0, ego_y, 0.0], "dir": [0.0, 1.0, 0.0], "pc_before": pc - 0.001,
             "pc_after": pc + 0.001}, "cams": {"main": {"file": "x", "t": 100.0 + 0.2 * i}},
             "tags": {"traffic": [{"name": "A", "pos": [3.0, car_y, 0.0], "dir": [0.0, 1.0, 0.0], "length": 4.5, "width": 2.0,
                                   "height": 1.5}]}}
        if stamp is not None:
            r["cams"]["main"].update(cap_est=stamp, cap_lo=stamp, cap_hi=stamp, cap_unc_s=0.0, cap_clock="perf")
        return r
    # ego at 10 m/s, car at 20 m/s; main captured 0.1 s before row 1's pose read
    rows = [row(0, 500.0, 0.0, 30.0), row(1, 500.2, 2.0, 34.0, stamp=500.1), row(2, 500.4, 4.0, 38.0)]
    pose, info = image_pose(rows, 1)
    veh, why = image_traffic(rows, 1, pose)
    assert why == "stamped:perf" and len(veh) == 1, (why, veh, info)
    c = veh[0]["center"]
    assert abs(c[1] - (32.0 - 1.0)) < 1e-6 and abs(c[0] - 3.0) < 1e-6, f"box at {c}: not at the capture stamp (row would be 32.0)"
    rows[1]["cams"]["main"] = {"file": "x", "t": 100.2}
    pose, info = image_pose(rows, 1)
    assert image_traffic(rows, 1, pose) == ([], "no_image_pose"), info
    rows = [row(0, 500.0, 0.0, 30.0), row(1, 500.2, 2.0, 34.0, stamp=500.1), row(2, 500.4, 4.0, 38.0)]
    for r in (rows[0], rows[2]):
        r["tags"] = {}
    pose, _ = image_pose(rows, 1)
    assert image_traffic(rows, 1, pose) == ([], "no_traffic_bracket")
    # end to end: an unstamped recording gets no traffic boxes
    cfg = _small_cfg()
    rec = tmp / "r3nostamp_tr2"
    _write_rec(rec, {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in ("main",)}, 1, ego=EGO0, cameras_json=True, stamp=False,
               row_extra=_r3_traffic, renderer=lambda cam: _render_world(cam, cars=(R3_CAR_A, R3_CAR_B)))
    ds = OccShardDataset(recording_to_shards(rec, tmp / "r3nostamp_tr2_sh", cfg, rgb_cams=["main"], map_labels=False))
    m = ds[0]["meta"]
    assert m["traffic_boxes"] == 0 and m["traffic_pose"] == "no_image_pose", m
    ds.close()
    print("r3 traffic at capture: box lerped to cap_est (31.0 m, row would put it at 32.0); no stamp / no bracket -> no boxes OK")


def _brow(i, pc, ego_y, car_y=None, stamp=None, unc=0.0, **extra):
    r = {"i": i, "t": 100.0 + 0.2 * i, "ego": {"pos": [0.0, ego_y, 0.0], "dir": [0.0, 1.0, 0.0], "pc_before": pc - 0.001,
         "pc_after": pc + 0.001}, "cams": {"main": {"file": "x", "t": 100.0 + 0.2 * i}}}
    if car_y is not None:
        r["tags"] = {"traffic": [{"name": "A", "pos": [3.0, car_y, 0.0], "dir": [0.0, 1.0, 0.0], "length": 4.5, "width": 2.0,
                                  "height": 1.5}]}
    if stamp is not None:
        r["cams"]["main"].update(cap_est=stamp, cap_lo=stamp - unc, cap_hi=stamp + unc, cap_unc_s=unc, cap_clock="perf")
    r.update(extra)
    return r


def check_r3_bracket_rules(tmp: Path) -> None:
    """Pose / traffic brackets: never across a respawn (session change), never over a gap wider than the declared
    limit (pose 0.5 s, traffic 0.6 s), never with a negative stamp uncertainty."""
    from python.data.occ_shards import image_pose, image_traffic

    ok = [_brow(0, 500.0, 0.0, 30.0), _brow(1, 500.2, 2.0, 34.0, stamp=500.1), _brow(2, 500.4, 4.0, 38.0)]
    pose, info = image_pose(ok, 1)
    assert pose is not None and abs(pose["pos"][1] - 1.0) < 1e-9, info
    assert image_traffic(ok, 1, pose)[1] == "stamped:perf"
    # a respawn between the two pose reads that bracket the stamp
    rs = [_brow(0, 500.0, 0.0, session="a"), _brow(1, 500.2, 50.0, stamp=500.1, session="b"), _brow(2, 500.4, 52.0, session="b")]
    assert image_pose(rs, 1) == (None, {"map_pose": "no_bracket"}), image_pose(rs, 1)
    # pose reads 0.8 s apart (> MAP_POSE_MAX_BRACKET_S)
    gap = [_brow(0, 500.0, 0.0), _brow(1, 500.8, 8.0, stamp=500.4)]
    assert image_pose(gap, 1) == (None, {"map_pose": "no_bracket"}), image_pose(gap, 1)
    # negative uncertainty
    neg = [_brow(0, 500.0, 0.0), _brow(1, 500.2, 2.0, stamp=500.1), _brow(2, 500.4, 4.0)]
    neg[1]["cams"]["main"]["cap_unc_s"] = -0.01
    assert image_pose(neg, 1) == (None, {"map_pose": "bad_bracket"}), image_pose(neg, 1)
    # traffic rows 1.0 s apart around the stamp (> TRAFFIC_MAX_GAP_S) while the pose brackets fine
    tg = [_brow(0, 499.6, -4.0, 30.0)] + [_brow(i, 499.6 + 0.2 * i, -4.0 + 2.0 * i, stamp=(500.1 if i == 3 else None))
                                           for i in range(1, 5)] + [_brow(5, 500.6, 6.0, 40.0)]
    pose, info = image_pose(tg, 3)
    assert pose is not None, info
    assert image_traffic(tg, 3, pose) == ([], "no_traffic_bracket"), image_traffic(tg, 3, pose)
    print("r3 brackets: respawn / 0.8 s pose gap / negative unc -> no pose; 1.0 s traffic gap -> no boxes OK")


def check_r3_ray_state(tmp: Path) -> None:
    """``ray_state`` per probe: sky rays are FREE (not hits); a probe beyond the ray's hit but in the SAME cell is
    HIT (the ray ends in that cell); one beyond the hit in another cell is BEHIND; outside the frustum OUT."""
    from python.perception.occ_geometry import DEFAULT_GRID as G, pixel_rays
    from python.train.occ_labels import FAR_FRAC, RAY_BEHIND, RAY_FREE, RAY_HIT, RAY_OUT, ray_state

    cam = [c for c in rig_cams(_small_cfg()) if c.cam_id == "main"][0]
    sky = np.full((cam.height, cam.width), int(cam.far_m * 100), np.uint16)
    o = np.asarray(cam.pos, np.float64)
    r = pixel_rays(cam, np.array([cam.width // 2]), np.array([cam.height // 2]))[0]  # one pixel's centre ray, planar scale
    u = r / np.linalg.norm(r)
    p_far = o + r * 20.0
    assert ray_state(p_far[None], G.keys_of(p_far[None]), {"main": (sky, None)}, {"main": cam})[0] == RAY_FREE
    # a wall at planar depth d; probe 0.25 m (planar) beyond it in the same cell / 1.5 m beyond (another cell)
    for d in np.arange(18.0, 22.0, 0.05):
        hit = o + r * d
        k = G.keys_of(hit[None])[0]
        same = o + r * (d + 0.25)
        if G.keys_of(same[None])[0] == k:
            break
    else:
        raise AssertionError("no depth with hit and probe in one cell")
    wall = np.full((cam.height, cam.width), int(round(d * 100)), np.uint16)
    far = o + r * (d + 1.5)
    pts = np.stack([same, far, o - 30.0 * u])
    st = ray_state(pts, G.keys_of(pts), {"main": (wall, None)}, {"main": cam})
    assert st.tolist() == [RAY_HIT, RAY_BEHIND, RAY_OUT], st
    assert FAR_FRAC < 1.0
    print("r3 ray_state: sky FREE, same-cell beyond-hit HIT, other-cell BEHIND, out of frustum OUT OK")


def check_r3_shard_schema(tmp: Path) -> None:
    """Contract: shard schema 2 carries ``hid`` per key; the trainer refuses an old-version sample, a sample without
    ``hid`` and a misaligned / out-of-range ``hid`` (no silent default to 0), and passes ``hid`` to its queries."""
    import tarfile

    from python.data.occ_shards import SHARD_SCHEMA, ShardSchemaError, _npy_bytes
    from python.train.occ_train import QueryDataset

    assert SHARD_SCHEMA == 2
    rng = np.random.default_rng(3)
    im, lab, meta = _sample(rng, 0)
    lab["keys"] = np.sort(rng.choice(128 * 160 * 16, 50, replace=False)).astype(np.int64)  # inside the grid
    bad = dict(lab)
    bad.pop("hid")
    try:
        ShardWriter(tmp / "schema_nohid").write("k0", im, bad, meta)
        raise AssertionError("writer accepted a sample without hid")
    except ShardSchemaError:
        pass
    with ShardWriter(tmp / "schema_ok") as w:
        w.write("k0", im, lab, meta)
    ds = OccShardDataset(tmp / "schema_ok")
    assert ds[0]["meta"]["shard_schema"] == 2 and np.array_equal(ds[0]["hid"], lab["hid"])
    ncams = [c.scaled(32) for c in rig_cams(CFG) if c.cam_id in ("main", "rear")]
    q = QueryDataset(ds, ncams, n_occ=32, n_free=16, n_coarse=8)[0]
    assert q["hid"].shape == (56,) and set(np.unique(q["hid"]).tolist()) <= {-1, 0, 1, 2}
    occ_tag = q["hid"][:32]
    k_of = G_keys(q["pts"][:32])
    want = lab["hid"][np.searchsorted(lab["keys"], k_of)]
    assert np.array_equal(occ_tag, want.astype(np.int8)), "query hid is not its cell's hid"
    ds.close()
    # an old (schema 1) shard: no hid member, no shard_schema
    old = tmp / "schema_old"
    old.mkdir()
    with tarfile.open(old / "occ-000000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
        for name, payload in (("k0.main.png", cv2.imencode(".png", im["main"])[1].tobytes()),
                              ("k0.rear.png", cv2.imencode(".png", im["rear"])[1].tobytes()),
                              ("k0.keys.npy", _npy_bytes(lab["keys"])), ("k0.cls.npy", _npy_bytes(lab["cls"])),
                              ("k0.free.npy", _npy_bytes(lab["free"].astype(np.float16))),
                              ("k0.meta.json", json.dumps(dict(meta, cams=["main", "rear"])).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    ds = OccShardDataset(old)
    refused = []
    fakes = {"old_version": ds[0],
             "no_hid": dict(ds[0], meta=dict(ds[0]["meta"], shard_schema=2)),
             "short_hid": dict(ds[0], meta=dict(ds[0]["meta"], shard_schema=2), hid=lab["hid"][:-1]),
             "bad_value": dict(ds[0], meta=dict(ds[0]["meta"], shard_schema=2), hid=np.full(50, 7, np.uint8)),
             "future": dict(ds[0], meta=dict(ds[0]["meta"], shard_schema=3), hid=lab["hid"])}
    for name, smp in fakes.items():
        try:
            QueryDataset([smp], ncams, n_occ=32, n_free=16, n_coarse=8)[0]
        except ShardSchemaError:
            refused.append(name)
    ds.close()
    assert refused == list(fakes), f"trainer accepted {sorted(set(fakes) - set(refused))}"
    print("r3 shard schema: v2 carries hid; writer refuses no-hid; trainer refuses old / no-hid / short / bad / future, "
          "queries carry their cell's hid OK")


def G_keys(pts):
    from python.perception.occ_geometry import DEFAULT_GRID as G

    return G.keys_of(np.asarray(pts, np.float64))


def check_r3_no_fitted_bias(tmp: Path) -> None:
    """Fix 4: no clip-fitted road-z bias constant. The map height is the sample's own camera surface: a dump whose
    z is off by +0.9 or -0.7 m (another clip, another map export) still lands on the deck the camera sees, and a
    second road that needs a different offset (another deck) is not written."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    for dz in (0.9, -0.7):
        ego_r = _poly([(0, y) for y in np.arange(-40.0, 80.0, 2.0)], [dz] * 60)
        other = _poly([(12, y) for y in np.arange(-40.0, 80.0, 2.0)], [dz + 1.0] * 60)
        on, off = _map_shards(tmp, f"r3bias{dz:+.1f}", [ego_r, other])
        keys, cls, a, _ = _map_added(on, off, 0)
        ctr = G.centers_of_keys(keys)
        behind = (cls == drv) & (np.abs(ctr[:, 0]) < 3.0) & (ctr[:, 1] < -3.0)
        assert behind.sum() > 30, f"dz {dz}: the ego road behind the car is not labelled ({int(behind.sum())})"
        assert (G.cell_of_key(keys)[:, 2] == 5).all()
        assert not ((cls == drv) & (ctr[:, 0] > 8.4)).any(), f"dz {dz}: the other-deck road was written"
        on.close(); off.close()
    assert not hasattr(occ_shards, "MAP_ROAD_Z_BIAS_M"), "a clip-fitted bias constant is still there"
    print("r3 no fitted bias: dump z +0.9 / -0.7 m both land on the camera's deck; the other deck is not written OK")



# --- r3 survivor kills: targeted unit checks of the road-level gate (#298 r3, mutants_r3 survivors) ---
def _hand_surf(groups, *, free_cols=None, free_z=None):
    """A CamSurface built by hand: ``groups`` = [(xs, ys, z, road)], one column per (x, y) column centre."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_map_labels import CamSurface, _col_xy

    cols, zs, rd = [], [], []
    for xs, ys, z, road in groups:
        for x in xs:
            for y in ys:
                c = G.cell_of(np.array([[x, y, 0.2]]))[0]
                cols.append(int(c[0] * G.shape[1] + c[1])); zs.append(float(z)); rd.append(bool(road))
    cols = np.asarray(cols, np.int64)
    o = np.argsort(cols)
    assert np.unique(cols).size == cols.size, "one column per point"
    gk = int(np.floor((0.2 - G.z_min) / G.voxel_m))
    lo = G.z_min + gk * G.voxel_m
    kw = {} if free_cols is None else {"free_cols": np.asarray(free_cols, np.int64), "free_z": np.asarray(free_z, np.float64)}
    return CamSurface(cols[o], np.asarray(zs)[o], np.asarray(rd)[o], _col_xy(cols[o]), lo, lo + G.voxel_m, **kw)


R4_XS = (-1.0, -0.2, 0.6)                         # column centres (x_min -25.6, 0.4 m cells)


def _ys(a, b):
    return tuple(-12.6 + 0.4 * k for k in range(int(round((a + 12.6) / 0.4)), int(round((b + 12.6) / 0.4)) + 1))


def check_r3_deck_band_clip(tmp: Path) -> None:
    """``deck_roads(band=...)`` clips a road to the camera-measured surface band, not to the whole voxel: a ramp
    z 0.0 -> 0.4 over y 0..10 with band (0.1, 0.2) keeps y 2.5..5.0 only (the rest is another height)."""
    from python.train.occ_map_labels import MapRoad, deck_roads

    r = MapRoad(np.array([[0.0, 0.0], [0.0, 10.0]]), 7.0, np.array([0.0, 0.4]))
    whole = deck_roads([r], ground_z=0.2)
    assert len(whole) == 1 and abs(whole[0].xy[0, 1]) < 1e-9, [p.xy for p in whole]
    got = deck_roads([r], ground_z=0.2, band=(0.1, 0.2))
    assert len(got) == 1, [p.xy for p in got]
    y = got[0].xy[:, 1]
    assert abs(y.min() - 2.5) < 1e-6 and abs(y.max() - 5.0) < 1e-6, y
    assert np.allclose(got[0].z, [0.1, 0.2]), got[0].z
    print("r3 deck band clip: ramp clipped to the surface band (y 2.5..5.0), not the whole voxel OK")


def check_r3_agree_tolerance(tmp: Path) -> None:
    """A seen column AGREES with the map only within SURF_TOL_M (0.15 m) on EITHER side: +0.05 agrees, +0.4 m
    (a kerb / wall top) and -0.4 m (a dip) do not, and a road seen only 0.4 m above or below is contradicted."""
    from python.train.occ_map_labels import MapRoad, SURF_TOL_M, _agree, _footprint, _supported

    assert SURF_TOL_M == 0.15
    road = MapRoad(np.array([[0.0, -10.0], [0.0, 30.0]]), 7.0, np.array([0.2, 0.2]))
    for dz, want in ((0.05, True), (-0.1, True), (0.4, False), (-0.4, False), (0.3, False), (-0.3, False)):
        s = _hand_surf([(R4_XS, _ys(0.0, 6.0), 0.2 + dz, True)])
        n_ag, n_sup, n_ev = _agree(s, _footprint(s, road), road, 0.0)
        assert n_ev == s.cols.size > 10, (dz, n_ev)
        assert (n_ag == n_ev) is want and (n_ag == 0) is (not want), f"dz {dz:+.2f}: {n_ag}/{n_ev} agree"
        assert _supported(n_ag, n_sup, n_ev) is want, dz
    print("r3 agree tolerance: +-0.15 m both sides; +-0.3 / +-0.4 m columns contradict the road OK")


def check_r3_piece_recheck(tmp: Path) -> None:
    """``surface_deck_roads`` re-checks every clipped piece: a road that agrees overall (150 of 170 seen columns)
    but whose far piece (after a hump the band cuts out) sits 0.6 m below the camera surface keeps only its near
    piece; the contradicted far piece is not written."""
    from python.train.occ_map_labels import MapRoad, surface_deck_roads

    ys = np.arange(-20.0, 41.0, 1.0)
    z = np.interp(ys, [-20, 10, 14, 18, 22, 40], [0.2, 0.2, 1.2, 1.2, 0.2, 0.2])
    road = MapRoad(np.c_[np.zeros_like(ys), ys], 7.0, z)
    s = _hand_surf([(R4_XS, _ys(-9.8, 9.8), 0.2, True), ((-0.2, 0.6), _ys(24.2, 27.8), 0.8, False)])
    got = surface_deck_roads([road], s)
    assert got, "the near piece (agreeing) was dropped"
    ymax = max(float(p.xy[:, 1].max()) for p in got)
    ymin = min(float(p.xy[:, 1].min()) for p in got)
    assert ymin <= -19.0 and ymax < 12.0, f"pieces span y {ymin:.1f}..{ymax:.1f}: the contradicted far piece was kept"
    print(f"r3 piece re-check: near piece kept (y {ymin:.1f}..{ymax:.1f}), contradicted far piece dropped OK")


def check_r3_surface_rules(tmp: Path) -> None:
    """``camera_surface`` on rendered depth: (1) vehicles are not ground (a car's roof is no column surface);
    (2) a column's surface is its LOWEST solid seen (10th pct), not a wall's top; (3) road needs mostly road hits
    (grass at road height is not road); (4) sky rays below the horizon are FREE: over a drop-off the map road
    ahead is contradicted by free rays (no hit at all)."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_map_labels import MapRoad, _agree, _footprint, _supported, camera_surface

    cam = [c for c in rig_cams(_small_cfg()) if c.cam_id == "main"][0]
    cams = {"main": cam}

    def surf(**kw):
        d, sem, _ = _render_world(cam, **kw)
        return camera_surface({"main": (d, sem)}, cams, sem_classes=SEM_CLASSES, ground_z=0.2)

    def in_box(s, lo, hi):
        return (s.xy[:, 0] > lo[0]) & (s.xy[:, 0] < hi[0]) & (s.xy[:, 1] > lo[1]) & (s.xy[:, 1] < hi[1])

    # (1) a car (roof 1.0 m) on the road: none of its columns gets a surface above the ground voxel
    car = ((-1.2, 6.0, 0.2), (1.2, 10.0, 1.0))
    s = surf(cars=[car])
    assert s.cols.size > 100
    assert s.z.max() < s.hi, f"a vehicle hit became ground: max column surface {s.z.max():.2f} m"
    inside = in_box(s, (-1.0, 6.2), (1.0, 9.8))
    assert not inside.any(), f"{int(inside.sum())} columns under the car roof have a surface"
    # (2) a wall (z 0.2..2.0) face mid-cell: its columns' surface is the low end, not the top
    wall = ((-3.0, 8.2, 0.2), (3.0, 8.6, 2.0))
    s = surf(wall=wall, road_x=(-3.5, 3.5))
    w = in_box(s, (-2.8, 8.0), (2.8, 8.4))
    assert w.sum() >= 8, int(w.sum())
    assert s.z[w].max() < 0.8, f"wall columns' surface {s.z[w].max():.2f} m: not the lowest solid seen"
    # (3) road class: asphalt in the road band is road, grass at the same height is not
    s = surf(road_x=(-3.5, 3.5))
    on, off = np.abs(s.xy[:, 0]) < 3.0, np.abs(s.xy[:, 0]) > 4.0
    assert on.sum() > 50 and off.sum() > 50
    assert s.road[on].mean() > 0.95 and not s.road[off].any(), (s.road[on].mean(), int(s.road[off].sum()))
    # (4) all sky (a drop-off: no surface anywhere): free rays pass below the map road -> contradicted
    sky = np.full((cam.height, cam.width), int(cam.far_m * 100), np.uint16)
    s = camera_surface({"main": (sky, None)}, cams, ground_z=0.2)
    assert s.cols.size == 0 and s.free_cols.size > 50, (s.cols.size, s.free_cols.size)
    assert float(s.free_z.min()) < 0.0, s.free_z.min()
    road = MapRoad(np.array([[0.0, 2.0], [0.0, 40.0]]), 7.0, np.array([0.2, 0.2]))
    n_ag, n_sup, n_ev = _agree(s, _footprint(s, road), road, 0.0)
    assert n_ag == 0 and n_ev >= 4 and not _supported(n_ag, n_sup, n_ev), (n_ag, n_ev)
    print("r3 camera surface: car roof is not ground, wall column = lowest solid, grass is not road, "
          f"sky rays free ({n_ev} free columns contradict the road over a drop-off) OK")


def check_r3_hit_cells_seen(tmp: Path) -> None:
    """A cell a depth ray ENDS in is seen (hid 0) even when its centre would probe as behind something: a wall at
    15 m, one pixel (the cell centre's pixel) covered by a 5 m occluder. The centre probe says hidden; the cell
    still has hits from other pixels, so it is seen."""
    from python.perception.occ_geometry import DEFAULT_GRID as G, backproject, project
    from python.train.occ_labels import HID_HIDDEN, PIXEL_STRIDE, build_occ_labels, cell_hidden

    cam = [c for c in rig_cams(_small_cfg()) if c.cam_id == "main"][0]
    cams = {"main": cam}
    wall = np.full((cam.height, cam.width), 1500, np.uint16)
    s = PIXEL_STRIDE
    vs, us = np.mgrid[s // 2: cam.height: s, s // 2: cam.width: s]
    us, vs = us.reshape(-1), vs.reshape(-1)
    pk = G.keys_of(backproject(cam, np.full(us.size, 15.0), us, vs))
    base = build_occ_labels({"main": (wall, None)}, cams)
    assert (base.hid == 0).all()
    for k in base.keys[::7]:
        uv, _, ok = project(cam, G.centers_of_keys(np.array([k])))
        if not ok[0]:
            continue
        u, v = int(np.floor(uv[0, 0])), int(np.floor(uv[0, 1]))
        if not (2 <= u < cam.width - 2 and 2 <= v < cam.height - 2):
            continue
        mine = (pk == k) & ~((us == u) & (vs == v))
        if mine.sum() >= 2:
            break
    else:
        raise AssertionError("no cell with >= 2 other hit pixels")
    occ = wall.copy()
    occ[v, u] = 500
    assert cell_hidden(np.array([k]), {"main": (occ, None)}, cams)[0] == HID_HIDDEN, "probe not sensitive"
    lab = build_occ_labels({"main": (occ, None)}, cams)
    i = np.searchsorted(lab.keys, k)
    assert i < lab.keys.size and lab.keys[i] == k
    assert lab.hid[i] == 0, f"a cell with {int(mine.sum())} ray ends in it is tagged hid {int(lab.hid[i])}"
    print(f"r3 hit cells seen: a cell {int(mine.sum())} rays end in stays seen though its centre probes hidden OK")

R3_CHECKS = (check_r3_image_pose, check_r3_pose_fails_closed, check_r3_crest_depth_gate, check_r3_camera_beats_map_other,
             check_r3_walltop_contradicted, check_r3_no_fitted_bias, check_r3_dip_floor_contradicted, check_r3_hidden_cells, check_r3_traffic_at_capture,
             check_r3_shard_schema, check_r3_bracket_rules, check_r3_ray_state, check_r3_deck_band_clip, check_r3_agree_tolerance,
             check_r3_piece_recheck, check_r3_surface_rules, check_r3_hit_cells_seen)


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        check_roundtrip(tmp)
        check_no_loose_png(tmp)
        check_rollover(tmp)
        check_recording(tmp)
        check_stagger(tmp)
        check_hold_rule(tmp)
        check_rig_fails_closed(tmp)
        check_trainer_reads_age(tmp)
        check_cameras_json(tmp)
        check_map_labels(tmp)
        check_map_ground(tmp)
        for chk in R3_CHECKS:
            chk(tmp)
    print("test_occ_shards: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
