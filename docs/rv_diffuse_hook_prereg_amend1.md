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

## Addendum 4 (H8' run bounds, F3 of Skeptic round 6) — written before any H8' measurement; no h8p json exists yet
- Bars and verdict words are unchanged (p50 <= 10 s, peak RSS <= 6144 MB, overhead max <= 100 ms; PASS / UNMET AC / NOT JUDGED). Only the run is bounded, because the lock is shared by every agent's queue.
- Outer bound: `flock /workspace/shared-cache/offline_suite.lock timeout -k 30 1200 xvfb-run -a python measure_h8p3.py ...`. The 1200 s clock starts once the lock is held (queueing does not count), so one hold is <= 20 min (+30 s kill grace). The run is one process (1 warm-up + 5 frames, one model load), so it is not chunked: a chunk would reload the model and change what is measured.
- Inner bounds in the same process (measure_h8p3.py): a self-deadline at 1140 s and an RSS watchdog at 11264 MB (VmRSS polled every 2 s; the box is 15 GB and shared). Either one writes the json itself and exits. If the outer timeout kills the process first (rc 124/137/143), run_h8p_bounded.sh records the json through h8p_abort_json.py.
- Mapping (tested by H15k): a timeout kill or an RSS-watchdog kill = UNMET AC on all three bars, reason recorded in the json ("aborted": "timeout" | "rss_watchdog", "abort_detail", elapsed, RSS, load average). Never PASS, never silently dropped. The box load average is recorded beside every result and is NOT an excuse in the verdict: a run that cannot finish in 20 min under the load it was given is reported as UNMET AC with the load next to it.
- A harness failure that writes no json at all is recorded as such (NOT JUDGED, harness failure), not a pass.
- The queued f48a993 (H8') and ca8d6e5 (suite) jobs were still waiting on the lock with no child running; they were killed (killed_jobs.log) because they measured stale heads without bounds. Every run, including aborted ones, is recorded; a re-run is a new recorded run.
- Environment: PYTHONPATH adds the diffusers/transformers extra (read-only, swarm-3 scratch pydeps) exactly as for the earlier H8 runs, because venv312 has no diffusers (without it the model load fails -> NOT JUDGED).
- Scope as in addendum 3: CPU only; says nothing about GPU latency or the VRAM gate.

## Addendum 5 (H8' watchdog scope and cap, F4 of Skeptic round 7) — written before any H8' measurement; no h8p json exists yet
- Bars and verdict words unchanged (p50 <= 10 s, peak RSS <= 6144 MB, overhead max <= 100 ms; PASS / UNMET AC / NOT JUDGED). Only the watchdog changes.
- Scope: the watchdog sums VmRSS over the measured process and ALL its descendants (children, grandchildren), not only its own VmRSS. Polled every 2 s.
- Cap: effective cap = min(11264 MB, MemAvailable - 2048 MB). MemAvailable is sampled ONCE, at the watchdog's start. The json records mem_available_start_mb, rss_cap_fixed_mb and rss_cap_effective_mb (also on a normal finish), plus the tree RSS. Reason: 11264 MB is above MemAvailable on this box (about 8-9 GB, no swap), so the old cap could let the kernel OOM-killer act first.
- Mapping: a watchdog kill or a timeout kill (self-deadline or outer timeout) = UNMET AC on all three bars, reason recorded. An uncaught exception = NOT JUDGED, recorded in the json as "aborted": "exception". A harness failure that writes no json is logged as NOT JUDGED, never a pass.
- Note: the effective cap can fall below the 6144 MB RSS bar when MemAvailable is under 8192 MB. A run killed there is UNMET AC with the cap in the json; that is the conservative direction.
- The outer bound stays `flock LOCK timeout -k 30 1200` (clock starts when the lock is held). Smoke tests of the kill paths run outside the lock with a dummy child and no model load.

## Addendum 6 (H8' cap below the bar, F6 of Skeptic round 8; RSS measure nit) — written before any H8' measurement; no h8p json exists yet
- Bars and verdict words unchanged (p50 <= 10 s, peak RSS <= 6144 MB, overhead max <= 100 ms; PASS / UNMET AC / NOT JUDGED).
- Refuse to start: if the effective cap (min(11264, MemAvailable - 2048), sampled once at the watchdog's start) is below 6144 + 512 = 6656 MB, H8' does not load the model. It writes the json with "aborted": "refused", verdict NOT JUDGED on all three bars, the reason "cap below the bar", and the sampled MemAvailable and cap, then exits. No lock time is burned on a run that cannot be judged.
- Watchdog kill with the cap below 6656 MB (only reachable if the refusal is bypassed): NOT JUDGED on all three bars, reason recorded. A kill by a cap under the bar does not show that a bar was missed.
- Watchdog kill with the cap at or above 6656 MB: UNMET AC on all three bars, as in addendum 4 (the tree passed a cap above the bar).
- Self-deadline (1140 s) and outer timeout (1200 s): UNMET AC, as before; the load average is recorded beside it.
- Uncaught exception: NOT JUDGED, as in addendum 5.
- RSS measure (nit): the RSS bar and the watchdog use the same measure. peak_rss_mb = max(self ru_maxrss, tree peak), where tree peak is the highest tree RSS (self + all descendants) seen by the watchdog sampler (every 2 s, plus one sample at the end). The json records peak_rss_self_mb and peak_rss_tree_sampled_mb separately. The sampled tree peak can miss a spike between samples; the self peak is exact for the main process.
- Current box state: MemAvailable is about 7.3-7.6 GB, so the cap is about 5.3-5.6 GB, below 6656 MB. H8' is expected to refuse and record NOT JUDGED until the box has more free memory. That is a box-memory blocker, not a result about the hook.

## Addendum 7 (H8' verdict mapping for refused runs and RSS kills, Skeptic round 9 nits 2 and 3) — written before the round-10 code; no new H8' measurement is planned or made for this change
- Bars unchanged (p50 <= 10 s, peak RSS <= 6144 MB, overhead max <= 100 ms). Only verdict words for aborted runs change, and only toward NOT JUDGED.
- The whole mapping moves into h8p_verdict (tested by H15), and the harness calls it for every abort, including refused and cap-limited ones.
- Refused to start (cap below 6656 MB): NOT JUDGED on all three bars.
- RSS watchdog kill with the effective cap below 6656 MB, or with no cap recorded: NOT JUDGED on all three bars (cap-limited; the kill does not show a bar was missed).
- RSS watchdog kill with the effective cap at or above 6656 MB: rss = UNMET AC (the tree passed a cap above the bar); p50 = NOT JUDGED and overhead = NOT JUDGED (not measured). This replaces "UNMET AC on all three bars".
- Self-deadline and outer timeout: UNMET AC on all three bars, as before. Exception: NOT JUDGED, as before.
- The H8' result on eab695b (p50 UNMET AC, rss PASS, overhead PASS) is a completed run with numbers; none of these rules applies to it, and it is not re-measured.

## Amendment 8 (2026-12-16, H8' latency: hole crops instead of the full frame) — written before the H8' re-measure on the fix head
- GVD ruling 2026-12-16 9:45 AM CST: the 10 s bar is NOT amended. The eab695b H8' result (p50 12.534 s) stays on record as UNMET AC.
- Approach: the hook runs the smoother only on crops that contain true holes (tri == UNKNOWN and not locked), instead of the full 960x540 frame. Each crop is the bounding box of a group of holes plus a context margin; the smoothed hole pixels are pasted back into a copy of the raw frame. Locked px are composited back from the raw frame exactly as before (apply_lock), so they stay bit-exact.
- Unchanged: weights, checkpoint, steps, seed, strict mode, the fallback detection (return_status / status / counter), the guard, the failure rule (any crop that falls back fails the frame: raw frame, one log line, disabled), the time budget, flag off byte-identity.
- Bars unchanged: p50 <= 10 s, peak RSS <= 6 GB, overhead excl. smooth <= 100 ms; same synthetic frame, CPU, nice 10, <= 6 threads, 1 warm-up + 5, load recorded; bounded script and MemAvailable refusal rule unchanged.
- Known limit: the crop output is not required to equal the full-frame output inside holes (diffusion depends on context). It must equal it on locked px, cover every hole, and handle crop edges.
- If the hole-crop path cannot get p50 to <= 10 s, the numbers are reported and #366 parks, per the ruling.
