#!/usr/bin/env python3
"""Off-by-default Trackio hook (``python/train/trackio_log.py``, ``train_scene --trackio``).

Invariants pinned here:
* off by default: no flag and no ``GVD_TRACKIO=1`` -> ``trackio`` is never imported, even when importable;
* no project name -> stays off (a live project name needs Michael's OK; nothing is invented);
* import fails / ``init`` raises / ``log`` raises -> training is unchanged: no exception escapes, the hook
  turns itself off after the first failure, ``--dry-run`` exits 0 and still writes ``metrics.jsonl``;
* with a stub, ``log`` gets the same step / loss / lr fields as ``metrics.jsonl``, only finite numbers;
* hypothesis property: any metrics record (NaN, inf, None, strings, nested heads) -> no raise, payload is
  finite numbers only, ``step`` passed through. Hypothesis is a dev-only dep; skipped visibly when missing.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None


class _Stub(types.ModuleType):
    """A fake ``trackio`` module that records calls; ``fail`` names the call that raises."""

    def __init__(self, fail: str = ""):
        super().__init__("trackio")
        self.calls: list[tuple[str, tuple, dict]] = []
        self.fail = fail

    def _call(self, _which, *a, **k):
        self.calls.append((_which, a, k))
        if self.fail == _which:
            raise RuntimeError(f"stub {_which} down (network off)")

    def init(self, *a, **k):
        self._call("init", *a, **k)

    def log(self, *a, **k):
        self._call("log", *a, **k)

    def finish(self, *a, **k):
        self._call("finish", *a, **k)


@contextlib.contextmanager
def _trackio(module, env: dict | None = None):
    """Put ``module`` (a stub, or None = not installed) in sys.modules['trackio'] and set env vars."""
    saved_mod = sys.modules.get("trackio", "<absent>")
    keys = ("GVD_TRACKIO", "GVD_TRACKIO_PROJECT")
    saved_env = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ.pop(k, None)
    for k, v in (env or {}).items():
        os.environ[k] = v
    sys.modules["trackio"] = module
    try:
        yield module
    finally:
        if saved_mod == "<absent>":
            sys.modules.pop("trackio", None)
        else:
            sys.modules["trackio"] = saved_mod
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


REC = {"kind": "step", "t": 1.0, "step": 10, "epoch": 0, "loss": 0.5, "lr": 1e-3, "grad_norm": 2.0,
       "heads": {"lane_gt": 0.25}, "nan": 0}


def _names(stub):
    return [c[0] for c in stub.calls]


def check_off_by_default() -> None:
    from python.train.trackio_log import TrackioLog, wanted

    with _trackio(_Stub()) as stub:
        assert wanted(False) is False
        hook = TrackioLog.start(False, project="p")
        hook.log(REC)
        hook.finish()
        assert not hook.active and stub.calls == [], stub.calls
    with _trackio(_Stub(), {"GVD_TRACKIO": "0", "GVD_TRACKIO_PROJECT": "p"}) as stub:
        hook = TrackioLog.start(wanted(False), project=None)
        hook.log(REC)
        assert not hook.active and stub.calls == [], stub.calls
    with _trackio(_Stub(), {"GVD_TRACKIO": "1", "GVD_TRACKIO_PROJECT": "p"}) as stub:
        assert wanted(False) is True
        hook = TrackioLog.start(wanted(False), project=None)
        assert hook.active and _names(stub) == ["init"], stub.calls
        assert stub.calls[0][2].get("project") == "p", stub.calls
    print("off by default (flag, GVD_TRACKIO=0/1) OK")


def check_no_project_stays_off() -> None:
    from python.train.trackio_log import TrackioLog

    with _trackio(_Stub()) as stub:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hook = TrackioLog.start(True, project=None)
            hook.log(REC)
        assert not hook.active and stub.calls == [], stub.calls
        assert "project" in out.getvalue(), out.getvalue()
    print("no project name: off, says why OK")


def check_failures_turn_it_off() -> None:
    from python.train.trackio_log import TrackioLog

    with _trackio(None):  # not installed
        with contextlib.redirect_stdout(io.StringIO()):
            hook = TrackioLog.start(True, project="p")
            hook.log(REC)
            hook.finish()
        assert not hook.active
    for fail in ("init", "log", "finish"):
        with _trackio(_Stub(fail)) as stub:
            with contextlib.redirect_stdout(io.StringIO()):
                hook = TrackioLog.start(True, project="p")
                hook.log(REC)
                hook.log(REC)
                hook.finish()
            names = _names(stub)
            if fail == "init":
                assert names == ["init"] and not hook.active, names
            elif fail == "log":
                assert names == ["init", "log"] and not hook.active, names  # off after the first failure
            else:
                assert names == ["init", "log", "log", "finish"], names
    print("import / init / log / finish failures: no raise, hook off after first failure OK")


def check_payload_fields() -> None:
    from python.train.trackio_log import TrackioLog

    with _trackio(_Stub()) as stub:
        hook = TrackioLog.start(True, project="p")
        hook.log(REC)
        hook.log({"kind": "val", "step": 20, "epoch": 1, "loss": float("nan"), "rms": 0.4, "lr": None,
                  "ckpt": "x.npz", "ctl": {"steer_rms": 0.1}})
        logs = [c for c in stub.calls if c[0] == "log"]
        assert len(logs) == 2, stub.calls
        first = logs[0][1][0]
        assert first["step"] == 10 and first["loss"] == 0.5 and first["lr"] == 1e-3, first
        assert first["heads/lane_gt"] == 0.25 and first["grad_norm"] == 2.0, first
        assert "t" not in first and "kind" not in first, first
        second = logs[1][1][0]
        assert second["step"] == 20 and second["val/rms"] == 0.4 and second["val/ctl/steer_rms"] == 0.1, second
        assert "val/loss" not in second and "val/lr" not in second and "val/ckpt" not in second, second
        assert logs[0][2].get("step") == 10 and logs[1][2].get("step") == 20, logs
    print("payload: step/loss/lr/heads, val/ prefix, NaN/None/str dropped OK")


def _dry_run(tmp: Path, extra: list[str]) -> tuple[int, str, list[dict]]:
    from test_pause_dir import _fixture

    from python.train import train_scene

    strips = tmp / "data" / "scene_x"
    strips.mkdir(parents=True)
    _fixture(strips)
    saved = {k: os.environ.get(k) for k in ("GVD_HEADLESS", "GVD_DATA_DIR")}
    os.environ["GVD_DATA_DIR"] = str(tmp / "data")
    os.environ["GVD_HEADLESS"] = "1"
    out = io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(out):
            try:
                train_scene.main(["--strips", str(strips), "--dry-run", "--cams", "main", "--heads", "lane_gt",
                                  "--workers", "0", "--no-resume", "--holdout-blocks", "1", "--min-valid", "0",
                                  "--metrics-every", "1", *extra])
            except SystemExit as exc:
                code = exc.code or 0
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    found = sorted(tmp.rglob("metrics.jsonl"))
    rows = [json.loads(line) for p in found for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return int(code), out.getvalue(), rows


def check_dry_run_unchanged() -> None:
    cases = [("not installed", None, ["--trackio", "--trackio-project", "gvd-test"], {}),
             ("init raises", _Stub("init"), ["--trackio", "--trackio-project", "gvd-test"], {}),
             ("log raises", _Stub("log"), ["--trackio", "--trackio-project", "gvd-test"], {}),
             ("off by default", _Stub(), [], {}),
             ("project name alone", _Stub(), ["--trackio-project", "gvd-test"], {"GVD_TRACKIO_PROJECT": "gvd-test"}),
             ("recording stub", _Stub(), ["--trackio", "--trackio-project", "gvd-test"], {}),
             ("env GVD_TRACKIO=1", _Stub(), [], {"GVD_TRACKIO": "1", "GVD_TRACKIO_PROJECT": "gvd-test"})]
    for label, mod, extra, env in cases:
        with tempfile.TemporaryDirectory() as td, _trackio(mod, env):
            code, text, rows = _dry_run(Path(td), extra)
            assert code == 0, (label, code, text[-2000:])
            steps = [r for r in rows if r.get("kind") in ("step", "dry")]  # a dry run writes kind "dry"
            assert steps, (label, "no metrics.jsonl step rows", text[-2000:])
            if label in ("off by default", "project name alone"):  # a name without --trackio / GVD_TRACKIO=1 is still off
                assert mod.calls == [], (label, mod.calls)
            if label in ("recording stub", "env GVD_TRACKIO=1"):
                logged = [c[1][0] for c in mod.calls if c[0] == "log"]
                assert _names(mod)[0] == "init" and _names(mod)[-1] == "finish", (label, _names(mod))
                assert logged and all("step" in p for p in logged), (label, logged)
                assert any("loss" in p for p in logged), (label, logged)
                want = {int(r["step"]) for r in steps}
                got = {int(p["step"]) for p in logged if not any(k.startswith("val/") for k in p)}
                assert want == got, (label, sorted(want), sorted(got))
            print(f"dry run, trackio {label}: exit 0, metrics.jsonl {len(steps)} step rows OK")


def check_payload_property() -> None:
    if given is None:
        skip_check("trackio_payload_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    from python.train.trackio_log import payload

    SET = settings(max_examples=300, deadline=None, derandomize=True, database=None,
                   suppress_health_check=[HealthCheck.too_slow])
    leaf = st.one_of(st.none(), st.booleans(), st.integers(-10**12, 10**12), st.floats(allow_nan=True, allow_infinity=True),
                     st.text(max_size=5))
    value = st.recursive(leaf, lambda c: st.dictionaries(st.text(min_size=1, max_size=6), c, max_size=4), max_leaves=12)

    @SET
    @given(st.dictionaries(st.text(min_size=1, max_size=8), value, max_size=10), st.integers(0, 10**9),
           st.sampled_from(["step", "val", "other", None]))
    def prop(rec, step, kind):
        rec = dict(rec)
        rec["step"] = step
        if kind is None:
            rec.pop("kind", None)
        else:
            rec["kind"] = kind
        out = payload(rec)
        assert out["step"] == step
        for k, v in out.items():
            assert isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool), (k, v)
            assert math.isfinite(v), (k, v)

    prop()
    print("payload property: finite numbers only, step passed through OK")


CHECKS = [check_off_by_default, check_no_project_stays_off, check_failures_turn_it_off, check_payload_fields,
          check_payload_property, check_dry_run_unchanged]


def main() -> None:
    for fn in CHECKS:
        fn()
        print(f"ok {fn.__name__}", flush=True)
    print("test_trackio_log: OK")


if __name__ == "__main__":
    main()
