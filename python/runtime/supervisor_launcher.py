#!/usr/bin/env python3
"""Host watcher for the in-game GVD app's "Open Supervisor" button.

GELua cannot start processes, so beamng_mod/.../gvd/main.lua writes
`gvd_launch_supervisor.json` into the GVD bus folder when the button is clicked:

    {"action":"open_supervisor","seq":<int>,"ts":<epoch_s>,"product":"drive"|"tech"}

This watcher polls that file and, for a valid fresh request, starts the repo's own
fixed `play_gvd.bat` (Drive) or `play_gvd_tech.bat` (Tech). It never spawns a
second supervisor while `gvd_state.json` shows a fresh heartbeat; it tries to
focus the existing supervisor window instead (Windows only, best effort).

Security: stdlib only, `shell=False` only, and no field from the request file is
ever put on a command line. `product` only picks between the two fixed scripts,
each checked to resolve inside `--repo-root`. Unknown actions, non-object JSON,
NaN/Infinity, files over 8192 bytes, bad `seq`/`ts`, and stale or future-dated
requests are rejected and consumed. Handled requests are removed so a restart
never replays an old click.

    python python/runtime/supervisor_launcher.py [--bus-dir DIR] [--repo-root DIR]
        [--poll-s 0.5] [--max-age-s 30] [--cooldown-s 5] [--once] [--dry-run]

Live BeamNG behaviour is UNPROVEN until run on the Windows dev PC.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

REQUEST_NAME = "gvd_launch_supervisor.json"
STATE_NAME = "gvd_state.json"
ACTION = "open_supervisor"
MAX_REQUEST_BYTES = 8192
LIVE_HEARTBEAT_S = 5.0
PRODUCTS = ("drive", "tech")
SCRIPTS = {"drive": "play_gvd.bat", "tech": "play_gvd_tech.bat"}
WINDOW_TITLES = ("gvd supervisor", "gvd vision")
# The watcher console (start_gvd_launcher.bat) and the transient spawn wrapper
# (spawn_script `start "GVD supervisor launch"`) also contain "gvd supervisor".
WINDOW_TITLE_EXCLUDE = ("gvd supervisor launcher", "gvd supervisor launch")


def is_supervisor_window_title(title: str) -> bool:
    """True for the real supervisor console / GVD VISION window, never the launcher."""
    if not isinstance(title, str):
        return False
    low = title.casefold()
    if any(x in low for x in WINDOW_TITLE_EXCLUDE):
        return False
    return any(t in low for t in WINDOW_TITLES)


def _say(msg: str) -> None:
    try:
        print("[GVD launcher] " + msg, flush=True)
    except (OSError, UnicodeError):
        pass


def _finite_number(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _reject_constant(name: str) -> object:
    raise ValueError("non-finite JSON constant " + name)


def default_bus_dirs() -> list[Path]:
    """Bus folders to watch: explicit GVD_DOCS_DIR, else both product sandboxes that exist."""
    from python.runtime import paths

    override = paths.env_override_gvd_docs_dir()
    if override is not None:
        return [override]
    found: list[Path] = []
    for cand in (paths.drive_gvd_docs_path(), paths.tech_gvd_docs_path()):
        if cand is not None and cand.is_dir() and cand not in found:
            found.append(cand)
    if not found:
        found.append(paths.predicted_gvd_docs_path())
    return found


def read_request(path: Path) -> tuple[dict | None, str]:
    """Parse and validate the request file. Returns (request, reason)."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_REQUEST_BYTES + 1)
    except FileNotFoundError:
        return None, "none"
    except OSError:
        return None, "unreadable"
    if len(raw) > MAX_REQUEST_BYTES:
        return None, "oversized"
    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None, "bad_json"
    if not isinstance(obj, dict):
        return None, "not_object"
    if obj.get("action") != ACTION:
        return None, "unknown_action"
    seq = obj.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        return None, "bad_seq"
    ts = _finite_number(obj.get("ts"))
    if ts is None:
        return None, "bad_ts"
    product = obj.get("product", "drive")
    if product not in PRODUCTS:
        return None, "bad_product"
    return {"seq": seq, "ts": ts, "product": product}, "ok"


def supervisor_live(bus: Path, now: float, live_s: float = LIVE_HEARTBEAT_S) -> bool:
    """True when gvd_state.json carries a heartbeat no older than live_s seconds."""
    path = bus / STATE_NAME
    try:
        with open(path, "rb") as fh:
            raw = fh.read(1 << 20)
        st = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return False
    if not isinstance(st, dict):
        return False
    hb = _finite_number(st.get("heartbeat_mtime"))
    if hb is None:
        hb = _finite_number(st.get("heartbeat_unix"))
    if hb is None:
        return False
    age = now - hb
    return -live_s <= age <= live_s


def launch_script(repo_root: Path, product: str) -> Path | None:
    """Fixed repo script for the product, only if it resolves inside repo_root."""
    root = repo_root.resolve()
    names = [SCRIPTS["tech"], SCRIPTS["drive"]] if product == "tech" else [SCRIPTS["drive"]]
    for name in names:
        cand = (root / name).resolve()
        try:
            cand.relative_to(root)
        except ValueError:
            continue
        if cand.is_file():
            return cand
    return None


def spawn_script(script: Path, repo_root: Path) -> bool:
    """Start a fixed .bat in its own console. shell=False only."""
    comspec = os.environ.get("COMSPEC") or "cmd.exe"
    argv = [comspec, "/d", "/c", "start", "GVD supervisor launch", "/D", str(repo_root), str(script)]
    kwargs: dict = {"shell": False, "cwd": str(repo_root), "close_fds": True}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(argv, **kwargs)
    except OSError as exc:
        _say("spawn failed: " + str(exc))
        return False
    return True


def focus_supervisor_window() -> bool:
    """Best-effort Windows focus of an existing supervisor window. Never raises."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hits: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd, _lparam):
            n = user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if is_supervisor_window_title(buf.value):
                    hits.append(hwnd)
                    return False
            return True

        user32.EnumWindows(_cb, 0)
        if not hits:
            return False
        user32.ShowWindow(hits[0], 9)  # SW_RESTORE
        user32.SetForegroundWindow(hits[0])
        return True
    except Exception:
        return False


def _consume(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


class Launcher:
    def __init__(
        self,
        bus_dirs: list[Path],
        repo_root: Path,
        *,
        max_age_s: float = 30.0,
        cooldown_s: float = 5.0,
        dry_run: bool = False,
        spawn=None,
        focus=None,
    ) -> None:
        self.bus_dirs = [Path(b) for b in bus_dirs]
        self.repo_root = Path(repo_root)
        self.max_age_s = float(max_age_s)
        self.cooldown_s = float(cooldown_s)
        self.dry_run = bool(dry_run)
        self.spawn = spawn or spawn_script
        self.focus = focus or focus_supervisor_window
        self.handled: dict[Path, set[tuple[int, float]]] = {}
        self.last_spawn: dict[Path, float] = {}

    def _drop(self, path: Path) -> None:
        """Consume a handled request. --dry-run never removes anything."""
        if not self.dry_run:
            _consume(path)

    def poll_bus(self, bus: Path, now: float) -> str:
        req_path = bus / REQUEST_NAME
        if not req_path.exists():
            return "none"
        req, why = read_request(req_path)
        if req is None:
            if why != "none":
                self._drop(req_path)
                _say("rejected request: " + why)
                return "rejected:" + why
            return "none"
        age = now - req["ts"]
        if age > self.max_age_s or -age > self.max_age_s:
            self._drop(req_path)
            _say("rejected request: stale")
            return "rejected:stale"
        key = (req["seq"], req["ts"])
        seen = self.handled.setdefault(bus, set())
        if key in seen:
            self._drop(req_path)
            return "duplicate"
        if supervisor_live(bus, now):
            seen.add(key)
            self._drop(req_path)
            if not self.dry_run:
                self.focus()
            _say("supervisor already live; not starting another")
            return "already_live"
        last = self.last_spawn.get(bus)
        if last is not None and 0 <= now - last < self.cooldown_s:
            return "cooldown"
        script = launch_script(self.repo_root, req["product"])
        if script is None:
            seen.add(key)
            self._drop(req_path)
            _say("no launcher script found in repo root")
            return "no_script"
        if self.dry_run:
            _say("dry-run: would start " + script.name)
            return "dry_run"
        if not self.spawn(script, self.repo_root):
            return "spawn_failed"
        seen.add(key)
        self.last_spawn[bus] = now
        self._drop(req_path)
        _say("started " + script.name)
        return "launched"

    def poll(self, now: float | None = None) -> list[str]:
        t = time.time() if now is None else float(now)
        return [self.poll_bus(b, t) for b in self.bus_dirs]


def _positive(v: str) -> float:
    f = float(v)
    if not math.isfinite(f) or f <= 0:
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return f


def _nonneg(v: str) -> float:
    f = float(v)
    if not math.isfinite(f) or f < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return f


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Watch for GVD app 'Open Supervisor' requests.")
    ap.add_argument("--bus-dir", action="append", default=None, help="GVD bus folder (repeatable)")
    ap.add_argument("--repo-root", default=str(_REPO_ROOT), help="folder holding play_gvd.bat")
    ap.add_argument("--poll-s", type=_positive, default=0.5, help="poll interval seconds")
    ap.add_argument("--max-age-s", type=_nonneg, default=30.0, help="reject requests older than this")
    ap.add_argument("--cooldown-s", type=_nonneg, default=5.0, help="min seconds between launches")
    ap.add_argument("--once", action="store_true", help="poll once and exit")
    ap.add_argument("--dry-run", action="store_true", help="report, never start or remove")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    buses = [Path(b) for b in args.bus_dir] if args.bus_dir else default_bus_dirs()
    launcher = Launcher(
        buses,
        Path(args.repo_root),
        max_age_s=args.max_age_s,
        cooldown_s=args.cooldown_s,
        dry_run=args.dry_run,
    )
    _say("watching " + ", ".join(str(b) for b in buses))
    try:
        while True:
            results = launcher.poll()
            if args.once:
                _say("once: " + " ".join(results))
                return 0
            time.sleep(args.poll_s)
    except KeyboardInterrupt:
        _say("stopped")
        return 0


if __name__ == "__main__":
    sys.exit(main())
