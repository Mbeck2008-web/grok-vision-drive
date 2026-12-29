#!/usr/bin/env python3
"""Offline checks: split-manifest holdout guard (moved from #362 d80568f/afbccad to #361 by GVD ownership ruling).

load_split_manifest compares clip IDS only (never opens holdout content) and refuses a holdout id that is also in
train or val. train=None (the {"val_clips": [...]} form) means train = every clip not in val, so a holdout id that is
not in val is implicitly a train clip: any non-empty holdout list is refused for that form (Skeptic item 2 on afbccad).
The holdout cases are ported from Historian's L14 (scripts/test_rv_diffuse_lock.py at d80568f); the lock-module
checks in L14 stay on #362.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gvd.rv_diffuse.data import iter_split, load_split_manifest, save_pair, synth_pair  # noqa: E402


def _load(td: Path, obj: dict):
    p = td / "m.json"
    p.write_text(json.dumps({"version": 2, **obj}))
    return load_split_manifest(p, hashlib.sha256(p.read_bytes()).hexdigest())


def _refusal(td: Path, obj: dict) -> str:
    try:
        _load(td, obj)
    except ValueError as e:
        return str(e)
    return ""


def test_ported_l14_holdout_ids() -> None:
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        assert _load(td, dict(train=["t1"], val=["v1"], holdout=["h1"]))["val"] == {"v1"}      # disjoint accepted
        assert _load(td, dict(train=["t1"], val=["v1"], holdout=[]))["train"] == {"t1"}       # empty accepted
        assert _load(td, dict(train=["t1"], val=["v1"]))["val"] == {"v1"}                      # absent accepted
        for name, kw in (("val", dict(train=["t1"], val=["v1", "h1"], holdout=["h1"])),
                         ("train", dict(train=["t1", "h1"], val=["v1"], holdout=["h1"])),
                         ("val (train None)", dict(val=["v1", "h1"], holdout=["h1"]))):
            msg = _refusal(td, kw)
            assert "holdout" in msg and "h1" in msg, (name, msg)


def test_ported_l14_holdout_key_spellings_and_splits_form() -> None:
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        for kw in (dict(train=["t1", "h1"], val=["v1"], holdout_clips=["h1"]),
                   dict(splits={"train": ["t1"], "val": ["v1", "h1"]}, holdout=["h1"])):
            msg = _refusal(td, kw)
            assert "holdout" in msg and "h1" in msg, (kw, msg)


def test_train_none_holdout_not_in_val_is_refused_before_it_leaks_into_train() -> None:
    """Skeptic: val_clips form + holdout clip h1 not named in val. iter_split would read h1 as train."""
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        pairs = td / "pairs"
        pairs.mkdir()
        for i, clip in enumerate(["t1", "v1", "h1"]):
            p = synth_pair(i, 16, 16)
            save_pair(pairs / (clip + ".npz"), p["rv"], p["valid"], p["target"], {"clip": clip, "t": 0, "cam": "f"})
        for kw in (dict(val_clips=["v1"], holdout=["h1"]), dict(val=["v1"], holdout_clips=["h1"])):
            msg = _refusal(td, kw)
            assert "holdout" in msg and "h1" in msg, (kw, msg)
        # no holdout list: the val_clips form still works as before
        sets = _load(td, dict(val_clips=["v1"]))
        assert {q["meta"]["clip"] for q in iter_split(pairs, sets, "train")} == {"t1", "h1"}


TESTS = [test_ported_l14_holdout_ids,
         test_ported_l14_holdout_key_spellings_and_splits_form,
         test_train_none_holdout_not_in_val_is_refused_before_it_leaks_into_train]


def main() -> int:
    ran = failed = 0
    for fn in TESTS:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_holdout] {ran} passed, {failed} failed, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
