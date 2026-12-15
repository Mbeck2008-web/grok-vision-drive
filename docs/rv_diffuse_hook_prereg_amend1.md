# Hook prereg amendment 1 (Historian, gvd/rv-diff-hook) — written after Skeptic's static findings on 5a7b796

The original prereg (docs/rv_diffuse_hook_prereg.md, 0bd1f8c) is not edited. This amends it in writing.

| id | bar | note |
|---|---|---|
| H5' | drawn px (lock.drawn_mask) are bit-exact to the raw frame after the hook, on every applied frame | replaces H5, which tested the VALID-only 8x8 projection and is vacuous once drawn px are restored |
| H5'' | fill / memory / sky / shadow px come out byte-equal through render_tick (test C3) | mask definition unified |
| H8' | H8 re-run on the lock path (same synthetic 960x540 frame, nice 10, <= 6 threads, 1 warm-up + 5): p50 <= 10 s, peak RSS <= 6 GB, overhead excl. smooth <= 100 ms | old H8 numbers came from the old guard path |
