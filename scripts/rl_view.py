"""Standalone CLI for GVD RL View (interactive HTTP viewer or offline PNG renderer).

Examples:
  python scripts/rl_view.py --run-dir /path/to/rl_run --port 8765
  python scripts/rl_view.py --clip-dir /path/to/clip --render-out /tmp/rl_out
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402

from python.viz.rl_view_ui import (  # noqa: E402
    RLTimelineIndex,
    RLViewServer,
    build_demo_artifacts_from_clip,
    load_rl_run_artifacts,
    render_rl_view_frame,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GVD RL View standalone viewer and offline renderer.")
    ap.add_argument("--run-dir", type=str, default=None, help="RL run directory with run_summary.json / mistakes.jsonl")
    ap.add_argument("--clip-dir", type=str, default=None, help="BeamNG clip directory (for cameras.json / demo frames)")
    ap.add_argument("--cam", type=str, default="main", help="Camera id in cameras.json (default: main)")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="HTTP bind port (default: 8765)")
    ap.add_argument("--ribbon-width-m", type=float, default=1.6, help="3D road ribbon width in meters")
    ap.add_argument("--render-out", type=str, default=None, help="Offline PNG output directory (no HTTP server)")
    ap.add_argument("--max-frames", type=int, default=24, help="Max frames when building demo from --clip-dir")
    ap.add_argument(
        "--live-tags",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Show live tags from supervisor --rl-live-tags (default: gvd_rl_live_tag.json in the GVD docs dir).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    live_path = None
    if args.live_tags is not None:
        if args.live_tags:
            live_path = Path(args.live_tags)
        else:
            from python.runtime.paths import gvd_docs_path
            from python.viz.rl_live_tags import SIDECAR_NAME

            live_path = gvd_docs_path() / SIDECAR_NAME
    if args.run_dir:
        artifacts = load_rl_run_artifacts(args.run_dir, clip_dir=args.clip_dir, cam_id=args.cam)
    elif args.clip_dir:
        artifacts = build_demo_artifacts_from_clip(args.clip_dir, cam_id=args.cam, max_frames=args.max_frames)
    elif live_path is not None and not args.render_out:
        from python.viz.rl_view_ui import RLRunArtifacts, camera_model_from_pose

        artifacts = RLRunArtifacts("live-rl", {}, [], camera_model_from_pose(), "")
    else:
        print("ERROR: specify --run-dir or --clip-dir", file=sys.stderr)
        return 2

    if args.render_out:
        out_dir = Path(args.render_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = RLTimelineIndex(artifacts.frames)
        from python.viz.rl_live_tags import StickyTagDisplay, TagFileReader

        tag_display = StickyTagDisplay(position="bottom")
        live_reader = TagFileReader(live_path) if live_path is not None else None
        written = 0
        for fr in artifacts.frames:
            if not fr.image_path or not Path(fr.image_path).is_file():
                continue
            raw = cv2.imread(fr.image_path, cv2.IMREAD_COLOR)
            if raw is None:
                continue
            tag = live_reader.read() if live_reader is not None else idx.tag_at(fr.index)
            tag_display.update(tag)
            img = render_rl_view_frame(
                raw, fr, artifacts.camera, timeline=idx, ribbon_width_m=args.ribbon_width_m,
                tag_display=tag_display,
            )
            out_path = out_dir / f"rl_view_{fr.index:03d}_{fr.frame_id}.png"
            cv2.imwrite(str(out_path), img)
            written += 1
        print(f"Rendered {written} RL View frames to {out_dir}")
        return 0

    with RLViewServer(
        artifacts, host=args.host, port=args.port, ribbon_width_m=args.ribbon_width_m, live_tags_path=live_path
    ) as srv:
        print(f"GVD RL View listening on {srv.base_url} (run_id={artifacts.run_id}, frames={len(artifacts.frames)})")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("Shutting down RL View server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
