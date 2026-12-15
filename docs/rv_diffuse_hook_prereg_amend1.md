# Hook prereg amendment 1 (Historian, gvd/rv-diff-hook) — written after Skeptic's static findings on 5a7b796

The original prereg (docs/rv_diffuse_hook_prereg.md, 0bd1f8c) is not edited. This amends it in writing.

| id | bar | note |
|---|---|---|
| H5' | drawn px (lock.drawn_mask) are bit-exact to the raw frame after the hook, on every applied frame | replaces H5, which tested the VALID-only 8x8 projection and is vacuous once drawn px are restored |
| H5'' | byte-equal through render_tick ONLY on the locked layers {1 observed, 3 memory, 4 sky}; layer 2 (hole fill) and layer 5 (shadow) are FREE (the model may change them) — tests C3 (locked byte-equal), C4 (2 and 5 not locked) | corrected 2026-12-15 after GVD ruling 9:24 AM CT / 10:26 AM CT; the first wording (fill/shadow byte-equal) was wrong |
| N1 | a model failure that #361's smooth() swallows (returns rv) is a hook failure: one log line, disabled, raw frames, never counted applied | detection: return_status, else last_status, else the fallback counter; tests H10a-f |
| H8' | H8 re-run on the lock path (same synthetic 960x540 frame, nice 10, <= 6 threads, 1 warm-up + 5): p50 <= 10 s, peak RSS <= 6 GB, overhead excl. smooth <= 100 ms | old H8 numbers came from the old guard path |
