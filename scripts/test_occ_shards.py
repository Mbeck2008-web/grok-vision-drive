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
           "free": rng.normal(size=(40, 3)).astype(np.float32)}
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
               cameras_json: bool = False) -> None:
    """Loose-frame recording. ``every[cam]``: that cam (RGB + depth + sem) lands on ticks i % n == 0.
    ``start[cam]``: the cam has no frame before that tick. ``shift[(cam, i)]``: that frame is stamped that many
    seconds after its tick (look-ahead). ``row_extra(i)``: extra state.jsonl keys (session, recover, ...).
    The RGB of tick i is the rendered frame + i, so a held frame is identifiable."""
    base = {cid: render(cam) for cid, cam in cams.items()}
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
    assert s0["meta"]["map_drivable_beyond_cam"] > 0
    assert s1["meta"]["map_labels"] is False and s1["keys"].size > 0
    cam_only = G.centers_of_keys(s1["keys"])[:, 1]
    assert (cam_only < -2.0).sum() == 0, "no-pose row must stay camera-only"
    ds.close()
    print(f"map: ground layer merged ({int(behind.sum())} drivable cells behind the ego, map from clip_tags); no-pose row camera-only OK")


def _poly(xy, z, width=7.0):
    from python.debug.gt_geom import RoadPoly

    return RoadPoly("t", [tuple(map(float, p)) for p in xy], float(width), 0, None if z is None else list(z))


EGO0 = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}


def _map_shards(tmp: Path, name: str, roads, *, ticks: int = 1, cams=("main", "narrow", "wide")):
    """One-tick recording of the synthetic scene (flat ground at ego z 0.2) built with ``roads`` and without the map."""
    cfg = _small_cfg()
    rec = tmp / name
    _write_rec(rec, {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in cams}, ticks, ego=EGO0, cameras_json=True)
    on = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_map", cfg, rgb_cams=["main"], roads=roads))
    off = OccShardDataset(recording_to_shards(rec, tmp / f"{name}_cam", cfg, rgb_cams=["main"], map_labels=False))
    return on, off


def check_map_ground(tmp: Path) -> None:
    """O19: the flat map ground layer is written on the ego's deck only; off-deck / unknown-height cells are UNKNOWN."""
    from python.data.occ_shards import map_roads_near

    MAP_ROAD_Z_BIAS_M = getattr(occ_shards, "MAP_ROAD_Z_BIAS_M", 0.16)
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    drv = OCC_CLASSES.index("drivable")
    # (1) clip_000 i=44-50 downhill: the ego lane is 0.4 m (y 15) to 1.9 m (y 55) BELOW the layer. Flat before y 15.
    ys = np.arange(-20.0, 61.0, 5.0)
    zs = np.where(ys <= 15.0, 0.0, -(0.4 + 1.5 * (ys - 15.0) / 40.0))
    zs[ys == 15.0] = -0.4
    on, off = _map_shards(tmp, "downhill", [_poly([(0, y) for y in ys], zs)])
    s, c = on[0], off[0]
    new = ~np.isin(s["keys"], c["keys"])
    ctr = G.centers_of_keys(s["keys"])
    mapd = (s["cls"] == drv) & new
    assert mapd.sum() > 100, f"the flat part of the road must still be labelled: {int(mapd.sum())}"
    # the road surface (z + bias) leaves the layer voxel at y = 12 (z -0.16 at y 12, -0.4 at y 15): the piece ends there, plus its end cap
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
    # (2) a 5.7 deg climb (10 %): only the stretch whose surface is in the layer's voxel (y -1.6..2.4) is labelled, at the layer cell
    cy = np.arange(-20.0, 36.0, 1.0)
    on, off = _map_shards(tmp, "slope", [_poly([(0, y) for y in cy], 0.1 * cy)])
    s, c = on[0], off[0]
    cells = G.cell_of_key(s["keys"])
    ctr = G.centers_of_keys(s["keys"])
    new = ~np.isin(s["keys"], c["keys"])
    mapd = (s["cls"] == drv) & new
    assert mapd.sum() > 20, int(mapd.sum())
    assert (cells[new, 2] == 5).all()
    assert (new & (s["cls"] != drv)).sum() > 20, "other cells beside the on-deck road (within reach) are written"
    assert ctr[mapd, 1].max() <= 2.4 + 3.5 + G.voxel_m and ctr[mapd, 1].min() >= -1.6 - 3.5 - G.voxel_m, "map drivable off the road piece that is on the deck"
    on.close(); off.close()
    # (3) a flat road that matches the camera ground (z 0.2 in the ego frame) removes no camera cell; free samples inside a labelled cell go
    flat_r = [_poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], [0.2 - MAP_ROAD_Z_BIAS_M] * 16)]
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
    # (4) a road ABOVE / BELOW the layer is not this ground: no map cell at all
    for z in (1.0, -1.0):
        on, off = _map_shards(tmp, f"off{z:+.0f}", [_poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], [z] * 16)])
        assert on[0]["meta"]["map_labels"] is True and on[0]["meta"]["map_cells"] == 0, z
        assert np.array_equal(on[0]["keys"], off[0]["keys"]) and np.array_equal(on[0]["cls"], off[0]["cls"]), z
        on.close(); off.close()
    # (5) heights unknown: a road without z, or a point without z, writes no map cell (never a guessed flat one)
    on, off = _map_shards(tmp, "noz", [_poly([(0, y) for y in np.arange(-20.0, 60.0, 5.0)], None)])
    assert on[0]["meta"]["map_labels"] is True and on[0]["meta"]["map_cells"] == 0
    assert np.array_equal(on[0]["keys"], off[0]["keys"]) and np.array_equal(on[0]["cls"], off[0]["cls"]), "a road with no z must not label the flat layer"
    on.close(); off.close()
    part = map_roads_near([_poly([(0, 0), (0, 10), (0, 20)], [0.0, None, 0.0])], EGO0)
    assert len(part) == 1 and np.isnan(part[0].z[1]) and np.isfinite(part[0].z[[0, 2]]).all(), "a point with no height stays unknown"
    assert occ_shards.map_deck_roads(part) == [], "a road with a z-less vertex has no 2-point run on the deck"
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
    print("test_occ_shards: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
