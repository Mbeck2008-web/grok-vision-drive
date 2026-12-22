#!/usr/bin/env python3
"""The offline runner refuses to run quietly when the test scripts cannot import cv2 or torch.

Each test script runs with its own temp HOME (gvd_test_env), so a per-user
copy of cv2 or torch is invisible to it. The runner checks both in a child
with that isolated environment. If one is missing it stops before running
anything (exit 2) and says how to use venv312. ``GVD_SUITE_ALLOW_MISSING_DEPS=1``
runs anyway, and the summary says the opt-out was used.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_offline_suite as suite  # noqa: E402


@contextlib.contextmanager
def _env(**values: str | None):
    old = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_main(found: dict[str, bool], allow: bool) -> tuple[int, str, list[str]]:
    """suite.main() over a fake scripts folder with one passing test.

    The dep probe is monkeypatched to report ``found``, as if the test scripts
    could or could not import cv2 / torch. Returns exit, output, scripts run.
    """
    ran: list[str] = []
    real_run, real_scripts = suite._run, suite.SCRIPTS
    real_probe = getattr(suite, "_suite_dep_found", None)  # absent on the base runner

    def fake_run(cmd, label, data_root=None):
        ran.append(label)
        return "pass", 0, []

    with tempfile.TemporaryDirectory() as tmp:
        scripts = Path(tmp) / "scripts"
        scripts.mkdir()
        (scripts / "test_fake_env.py").write_text("print('ok')\n", encoding="utf-8")
        suite._run, suite.SCRIPTS = fake_run, scripts
        if real_probe is not None:
            suite._suite_dep_found = lambda: dict(found)
        out = io.StringIO()
        code = 0
        try:
            with _env(GVD_SUITE_ALLOW_MISSING_DEPS="1" if allow else None):
                with contextlib.redirect_stdout(out):
                    suite.main()
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
        finally:
            suite._run, suite.SCRIPTS = real_run, real_scripts
            if real_probe is not None:
                suite._suite_dep_found = real_probe
    return code, out.getvalue(), ran


def check_missing_cv2_stops_loudly() -> None:
    code, out, ran = _run_main({"cv2": False, "torch": True}, allow=False)
    assert code == 2, (code, out)
    assert not ran, ran
    assert "FAIL suite env: cv2 not importable" in out, out
    assert "venv312" in out, out
    assert "GVD_SUITE_ALLOW_MISSING_DEPS=1" in out, out
    print("E1 missing cv2: exit 2 before any script, venv312 hint OK")


def check_missing_torch_stops_loudly() -> None:
    code, out, ran = _run_main({"cv2": True, "torch": False}, allow=False)
    assert code == 2, (code, out)
    assert not ran, ran
    assert "FAIL suite env: torch not importable" in out, out
    print("E2 missing torch: exit 2 before any script OK")


def check_opt_out_runs_and_is_printed() -> None:
    code, out, ran = _run_main({"cv2": False, "torch": False}, allow=True)
    assert code == 0, (code, out)
    assert ran == ["test_fake_env.py"], ran
    summary = [line for line in out.splitlines() if line.startswith("run_offline_suite:")]
    assert summary, out
    assert "opt-out GVD_SUITE_ALLOW_MISSING_DEPS=1" in summary[-1], summary
    assert "cv2, torch" in summary[-1], summary
    print("E3 opt-out: runs, summary names the opt-out and the missing deps OK")


def check_all_present_unchanged() -> None:
    code, out, ran = _run_main({"cv2": True, "torch": True}, allow=False)
    assert code == 0, (code, out)
    assert ran == ["test_fake_env.py"], ran
    assert "suite env" not in out and "opt-out" not in out, out
    print("E4 cv2 and torch present: runs as before, no env lines OK")


def check_probe_sees_isolated_env() -> None:
    """The real probe imports in a child with the isolated env (temp HOME), like the test scripts."""
    assert hasattr(suite, "_suite_dep_found"), "runner has no suite dep probe"
    seen: list[dict[str, str]] = []
    real = suite.subprocess.run

    def spy(cmd, **kwargs):
        seen.append(dict(kwargs.get("env") or {}))
        return real(cmd, **kwargs)

    suite.subprocess.run = spy
    try:
        with _env(HOME="/nonexistent-real-home"):
            found = suite._suite_dep_found()
    finally:
        suite.subprocess.run = real
    assert set(found) == {"cv2", "torch"} and all(isinstance(v, bool) for v in found.values()), found
    assert len(seen) == 1, seen
    home = seen[0].get("HOME", "")
    assert home and home != "/nonexistent-real-home" and "gvd-suite-" in home, home
    print(f"E5 probe: child HOME is the isolated temp home ({Path(home).parent.name}) OK")


def main() -> None:
    check_missing_cv2_stops_loudly()
    check_missing_torch_stops_loudly()
    check_opt_out_runs_and_is_printed()
    check_all_present_unchanged()
    check_probe_sees_isolated_env()
    print("test_offline_suite_env: OK")


if __name__ == "__main__":
    main()
