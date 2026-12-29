#!/usr/bin/env python3
"""CLI for the standalone GVD Trainer UI (loopback-only local HTTP server).

Run: python scripts/gvd_trainer_ui.py --host 127.0.0.1 --port 8770
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.ui import trainer_app as ta  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GVD Trainer UI: loopback-only local training UI server")
    ap.add_argument("--host", default="127.0.0.1", help="loopback bind host (127.0.0.1, localhost, ::1)")
    ap.add_argument("--port", type=int, default=8770, help="TCP port (0 = ephemeral)")
    ap.add_argument("--workspace-root", default=str(ROOT), help="root for LoRA dataset paths")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"), help="root folder of unattended run directories")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        host = ta.validate_bind_host(args.host)
        app = ta.TrainerApp(args.workspace_root, args.runs_root)
        server = ta.TrainerServer(app, host=host, port=args.port)
    except ta.TrainerAppError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    server.start()
    print(f"GVD Trainer UI: {server.base_url} (loopback only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
