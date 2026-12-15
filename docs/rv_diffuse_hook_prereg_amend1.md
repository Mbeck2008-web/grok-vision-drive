# Hook prereg amendment 1 (Historian, gvd/rv-diff-hook) — written after Skeptic's static findings on 5a7b796

The original prereg (docs/rv_diffuse_hook_prereg.md, 0bd1f8c) is not edited. This amends it in writing.

| id | bar | note |
|---|---|---|
| H5' | drawn px (lock.drawn_mask) are bit-exact to the raw frame after the hook, on every applied frame | replaces H5, which tested the VALID-only 8x8 projection and is vacuous once drawn px are restored |
| H5'' | byte-equal through render_tick ONLY on the locked layers {1 observed, 3 memory, 4 sky}; layer 2 (hole fill) and layer 5 (shadow) are FREE (the model may change them) — tests C3 (locked byte-equal), C4 (2 and 5 not locked) | corrected 2026-12-15 after GVD ruling 9:24 AM CT / 10:26 AM CT; the first wording (fill/shadow byte-equal) was wrong |
| N1 | a model failure that #361's smooth() swallows (returns rv) is a hook failure: one log line, disabled, raw frames, never counted applied | detection: return_status, else the smoother's status attribute (last_smooth_status / last_status; stale = not refreshed by this call), else the fallback counter ONLY when no status exists (round 4: explicit status wins, N7/N8); tests H10a-f, H11 |
| H8' | H8 re-run on the lock path (same synthetic 960x540 frame, nice 10, <= 6 threads, 1 warm-up + 5): p50 <= 10 s, peak RSS <= 6 GB, overhead excl. smooth <= 100 ms | old H8 numbers came from the old guard path |

## Round 4 note (after Skeptic round 3; written after the fact, not a pre-registration of any measurement)
- N6: the frozen golden md5 depends on the numpy/cv2 build (CI's cv2 5.1.0.95 renders differ from the box's cv2 5.0.0 on the same base code), so goldens are per build, and the env-independent flag-off proof is the in-process render vs base aaa1a13 source (needs full git history: CI checkout fetch-depth: 0). Under GVD_REQUIRE_LIVE=1 a check that cannot run FAILS instead of skipping (H12).
- N7: the fallback counter is consulted only when no status exists at all. N8: a status object this call did not refresh is stale.

## Addendum 2 (H8' verdict rules) — written before the H8' measurement on the round-5 head, no H8' number exists yet
- Bars unchanged from the H8' row: apply p50 <= 10 s, peak RSS <= 6 GB (6144 MB), hook overhead excluding smoother.smooth <= 100 ms. Overhead is judged on the MAX of the 5 measured frames (strictest reading); p50 of overhead is also reported.
- Verdict words: PASS, or UNMET AC when a bar is missed. NOT JUDGED when the model load fails, the hook disables itself, or any measured frame is not applied (fallback / skip): a fallback returns the raw frame fast and would fake a latency pass.
- Frame: the same synthetic 960x540 frame as measure_h8.py (seed 7). Lock = drawn_mask(layers): observed = VALID px, memory = the MEMORY band, sky = top 90 rows; the scattered holes are layer 2 (free). Also recorded, not a bar: locked px bit-exact to the raw frame.
- Protocol: CPU only, nice 10, <= 6 threads, 1 warm-up + 5 frames, one process, ru_maxrss, load average at start/end, under flock offline_suite.lock with xvfb-run. Every run is recorded.

## Addendum 3 (H8' fallback handling, N13) — written before any H8' measurement on the lock path (no h8p json exists yet)
- Problem fixed: the smoother's own defaults fall back at timeout 10 s (= the p50 bar) and RSS 3072 MB (half the 6 GB bar), and addendum 2 mapped every fallback to NOT JUDGED, so p50 and RSS could never read UNMET AC.
- The H8' run disables both limits: smooth(..., timeout_s=None, rss_limit_mb=None). The real numbers are compared with the bars.
- Belt and braces, verdict mapping (tested by H15): a fallback with reason "timeout" or "rss" on any frame (warm-up included) -> UNMET AC on all three bars. Reason "exception", a failed model load, or a hook disabled for another reason -> NOT JUDGED. Otherwise PASS / UNMET AC by the numbers, bars unchanged (p50 <= 10 s, peak RSS <= 6144 MB, overhead max <= 100 ms).
- The timing wrapper keeps smooth()'s signature, so the hook uses the production return_status path.
- Scope: CPU only (the prereg H8 row says CPU). This says nothing about GPU latency or the VRAM <= 4 GB gate.
