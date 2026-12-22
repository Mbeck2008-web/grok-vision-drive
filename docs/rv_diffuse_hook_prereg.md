# RV smoother hook (--rv-smooth) — pre-registered AC (Historian, gvd/rv-diff-hook)

Pre-registered 2026-12-15 ~7:50 AM CST, committed and pushed BEFORE the hook code, its tests, or any measurement. Fixed; results are reported
pass/fail, including fails. Base: gvd/rv-diff-weights @ aaa1a13 (spec /workspace/shared-cache/handoffs/rv_diff_next_historian2.md).

Where: one call site in scripts/rv_far_preview.py render_tick(), after the scene is final (splats, retex, memory, sky, shadow fills) and BEFORE
the ribbon / ego / HUD overlays, with the tri-state valid mask built from the layers (observed -> VALID, memory -> MEMORY, everything else UNKNOWN).
Flag: --rv-smooth {off,sdxs,lcm}, default off; --rv-smooth-steps 1..4 (default 1); --rv-smooth-budget-s (default 0 = no budget); --rv-smooth-weights DIR.
Hook code: gvd/rv_diffuse/hook.py (torch/diffusers imported lazily, only when a mode other than off is used). No safety-path or supervisor file is touched.

| id | criterion | threshold |
|---|---|---|
| H1 | flag off: render_tick image + metrics (minus timing/RSS/load fields) vs the same function from base aaa1a13, every tick, enhanced and plain | byte-identical (0 differing bytes), plus a frozen golden md5 on Linux |
| H2 | flag off: make_hook("off") is None; importing and constructing it does not import torch, diffusers or transformers | pass |
| H3 | smoother raises (loader or smooth): returned frame is the raw input object, exactly 1 log line over 5 frames, later frames do not retry | pass |
| H4 | time budget: with a smoother that takes 0.2 s and budget 0.05 s, every frame after the first measurement is skipped (raw returned) except one retry every 30 skipped frames; a skipped frame costs <= 10 ms in the hook | pass |
| H5 | guard: a smoother returning garbage still yields VALID-pixel 8x8 masked block-mean deviation <= 1.0 (LOWBAND_BOUND) vs rv | pass |
| H6 | bad smoother output (wrong shape/dtype) or bad input mask -> raw frame, logged once | pass |
| H7 | no file under python/ (safety path, supervisor, run_vision) imports gvd.rv_diffuse; rv_far_view.py and gvd/rv_diffuse/model.py + checkpoints.json are not modified by this branch | pass (git diff vs aaa1a13) |
| H8 | real SDXS through the hook on one 960x540 synthetic RV frame (weights already in /workspace/gvd-data/rv_diffuse/weights; no download): hook-on adds p50 <= 10 s per frame and peak RSS <= 6 GB (CPU, nice 10, <= 6 threads, load recorded); hook overhead EXCLUDING smoother.smooth <= 100 ms per frame | measured, pass/fail |
| H9 | default CLI values: --rv-smooth off, steps 1, budget 0; steps outside 1..4 rejected | pass |

Measurement protocol for H8: 1 warm-up + 5 frames, one process, ru_maxrss, box load average at start/end. Not a quality claim; latency of the wiring only.
