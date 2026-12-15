# c017 prereg — pillarL freeze trace + sim-time stamps (Tracer, gvd/c017-sim-stamp)

Written and committed BEFORE any measurement on clip015 data or any stub number on this branch.
Base: origin/main 4661094. Method: instrument and trace values at runtime / from saved data.

## (a) pillarL freeze after ~row 131 on clip015 — trace plan and decision rules

Saved data only (/workspace/rv-preview/v2src/clip015): state.jsonl rows, raw/pillarL/000/*.png,
gt_eval_only depth, zip mtimes/entries.

Per pillarL row, trace: row index, file key, cams.pillarL.t / mono_before / mono_after / call_s / dt_s,
ego.sim_t, ego pos, speed, frame sha1, mean abs diff to previous pillarL frame (and to the frame two
back), the same diff for pillarR and main on the same rows, depth-frame diff, zip entry mtime.

Decision rules (fixed now):
- R1 "frozen frame": a pillarL frame whose mean abs diff to the previous pillarL frame is < 1/4 of the
  median diff over rows where the ego moved > 2 m between the two pillarL rows AND pillarR's diff on the
  same rows is not also < 1/4 of its median. First row meeting R1 for 3 consecutive pillarL frames = onset.
- R2 "byte stale": sha1 equal to an earlier pillarL frame. Any hit => recorder/shm reuse is proven.
- R3 "colour vs depth": if depth (separate GT read) advances while colour stays frozen => colour read path
  (recorder/shm) is the birth point; if both freeze => the camera/sensor in BeamNG stopped (sim side).
- R4 "stamp lies": if cams.pillarL.t / mono keep advancing while pixels freeze => stamps are born
  in the recorder's clock, not the render; the recorder cannot detect staleness without a frame signature.
- Root cause is claimed only if one rule isolates one birth point; otherwise report "not provable offline"
  with the exact missing field and the IQU45 probe that would settle it.
- Fail-first repro: a test on a minimal fixture (rows + small frames extracted/downscaled from clip015
  or a synthetic copy of the observed pattern) that fails on base and passes after the fix (or, if the
  cause is outside recorder code, a detector test that flags the pattern and passes on clean data).

## (b) --sim-stamp (default OFF)

Flag: collect_scene_lanes.py --sim-stamp on|off (default off). On: each camera frame gets a sim-time
stamp at capture (sim_lo/sim_est/sim_hi, clock "state.time") mapped from its own perf_counter read window
through the bracketing ego polls (perf mid <-> ego.sim_t, previous and current tick); wall clock kept as its
own field. Each pose gets its perf anchor (ego.sim_pc) next to ego.sim_t. Loader helper interpolates the
ego pose (python.data.capture_stamp.ego_pose_at, clock sim_state) to each camera's sim_est.

Acceptance criteria:
- AC1 flag off byte-identical: state.jsonl (+ every other output file that is deterministic between two
  base runs) from a stub run with a fake clock is byte-identical to origin/main 4661094 on the same stub.
  Proof: golden sha256 produced by running the same harness on a base worktree, checked by a test.
- AC2 old clips readable: an old-format row set (no sim_* / cap_* fields, clip015-style) loads through the
  new helper and the existing loaders without error; new helper returns None (row pose fallback).
- AC3 accuracy: stub camera + fake clock with 0.12-0.34 s wall tick jitter and a variable sim rate:
  flag on => max |pose error| <= 0.02 s-equivalent (pos error / speed) over all camera frames after the
  first tick. Flag off (row pose) AND a wall-clock-based mapping both fail the same bound (> 0.02 s).
- AC4 fail-first: AC3/AC1 tests are committed and shown failing on the pre-fix head before the fix commit.
- AC5 mutants: hand mutants on the new logic; report killed/total; target all killed.
- AC6 peak RSS of the stub test run reported (no target; supervisor RSS > 12 GB is a bug).
- AC7 no file on the safety path (heartbeat / AEB / engage / supervisor / actuation) is touched.

Not claimed: live IQU45 behaviour. The perf->sim map assumes the sim rate is ~constant within one tick.

---

## Amendment 1 — 2026-12-15 09:50 AM CST (committed before any measurement for items below; answers Skeptic findings 1-5 on 7741473)

What was already measured before this amendment (disclosed, not new): the stub numbers in the 7741473 handoff (flag on max 0.004 s with the work gap
OUTSIDE the ego window), the first flag-on failure after_r2.log (max 0.116 s, work gap INSIDE the ego window), and the clip015 trace. Nothing
listed below as a new check has been run.

### A1. Disclosure: stub gap placement (Skeptic #2)
The prereg AC3 never fixed where the 0.10-0.30 s work gap sits. cdccd44 put it inside the ego read window (inside _Vehicle.poll_sensors, pose
sampled after it). That failed the 0.02 s bar (0.116 s, logs/c017/after_r2.log). In eb63c91 I moved the gap between _poll_cameras and the ego read and
reported only that placement (0.004 s). That move came after a failing number and was not amended in writing. This amendment fixes that:
both placements are tested from now on, and the in-window result is reported whichever way it falls. The bar (0.02 s-equivalent) is unchanged.
Live relevance of the in-window case: ego, control probe and traffic share one round trip (collect_scene_lanes.py _read_vehicle_ctl, ~3310 and 4709-4741),
and the existing live bench (/workspace/gvd-bench/loopprof_2026-12-02/x/*cam/ticks.jsonl) has veh_s p50 0.012-0.026 s, p90 0.077-0.167 s, max 0.096-0.228 s.

### A2. Placement matrix and rules (new AC3b)
Stub placements: P1 gap between camera poll and ego read (outside both windows); P2s gap inside the ego window, State sampled at the START of it;
P2e same, State sampled at the END. Window widths: narrow U(0.004, 0.03) s, wide U(0.10, 0.30) s. Cases: P1, P2s-narrow, P2e-narrow, P2s-wide, P2e-wide.
Design decision, made now: each stamp declares its own uncertainty sim_unc_s = k * (max(ego half-window of the two anchors) + camera half-window),
k = sim s per perf s between the anchors. sim_how is "wide" when sim_unc_s > 0.02 (the bar); the loader (cam_sim_t / pose_at_cam) does not use "wide"
stamps (row-pose fallback, fail closed, as capture_stamp does for unstamped frames). A repeat of a wide stamp stays "wide".
Claims, per case: (i) every frame the loader resolves has error <= 0.02 s; (ii) every frame's error <= its declared sim_unc_s + 0.001 s; (iii) coverage
(resolved / frames after the first tick) is reported. Required coverage >= 90% for P1 and both narrow cases. Wide cases: coverage is reported and NOT
required; the bar is NOT claimed for them (a sample anywhere inside a 0.1-0.3 s window cannot be placed within 0.02 s from outside the game). (iv) to
show that, the wide in-window case also reports the error of using sim_est unconditionally, which must exceed 0.02 s for at least one case; if it does not,
the wide-case statement is withdrawn. If the narrow in-window cases fail (i)-(iii), I trace first (per-tick: window width, sample position, anchor error)
and fix where the stamp is born, or report that they cannot meet the bar. Live consequence stated up front: with veh_s p90 near 0.08-0.17 s a share of live
stamps will be "wide" and fall back to the row pose; the live prove must report that share.

### A3. Flag-off byte identity (Skeptic #3)
Compare EVERY file in the output folder, and the file SET (no missing, no extra), to a golden made on base 4661094. The golden stores sha256 of each
file after one explicit normalisation: for .json/.jsonl files only, delete the keys named in TIME_KEYS (a list in the test, nothing else is stripped, no
file is dropped), then re-serialise with sorted keys. TIME_KEYS is derived from a base-vs-base diff of 3 base runs and every key must be a wall/cpu time or
duration; it is printed by the test. A unit check pins that the normaliser strips only the named keys. Raw files (PNG, STOP, ...) are compared raw.

### A4. Behavioural fail-first (Skeptic #4)
New check check_recorded_stamps_within_bar: runs the recorder (with --sim-stamp on when the flag exists, plain when it does not), takes for every frame the
best pose the recording itself offers (sim stamp when present, else the existing perf cap_est bracket pose, else the row pose) and asserts max error <= 0.02 s.
On base 4661094 it must fail with an AssertionError that carries the error numbers, not an ImportError or a missing flag. Log saved. For A2's narrow/wide
checks the same applies against 7741473 (head before this amendment's fix): they must fail behaviourally there before the fix commit.

### A5. Old clips (Skeptic #3, second half)
A trimmed fixture of REAL clip015 rows (first 40 rows, only t/segment/ego/capture/cams meta) is committed under tests/fixtures and judged in
test_sim_stamp.py always. The full-clip015 read is scripts/c017_clip015_check.py: exit 3 "NOT JUDGED" when /workspace/rv-preview/v2src/clip015 is absent,
0 on pass, 1 on fail. It is not a test_*.py so CI (no clip015 there) does not turn red; it is run by hand and its log is in the handoff.

### A6. Warp AC W1 (Skeptic #1; GVD ruling 08:53 AM CST moved it from #365)
W1: clip015-style warp ratio (median over same-camera pairs of warped/unwarped flicker residual, gvd/rv-diff-temporal summary
warp_validation.median_ratio_warped_over_unwarped) <= 0.50 on a FRESH IQU45 recording made with --sim-stamp on, poses taken at each camera's sim_est
(loader pose_at_cam; frames whose stamp is "wide"/none use the row pose, and that share is reported). Baseline on clip015 with row poses: 0.6629 (#365).
Checker: scripts/c017_warp_check.py <clip_dir>. Exit 0 = PASS, 1 = FAIL (ratio > 0.50), 3 = NOT JUDGED. NOT JUDGED (always printed with the reason) when:
the clip dir or state.jsonl is missing; collect.json is missing or has no code_sha, or code_dirty is true, or code_sha's tree lacks python/data/sim_stamp.py;
fewer than 50% of the side-camera frames carry a usable sim stamp (read/repeat); or the temporal warp tooling (gvd.rv_diffuse, on gvd/rv-diff-temporal,
not on main) is not importable. On clip015 itself it must print NOT JUDGED (no stamps). IQU45 provenance cannot be verified by the script; it prints that.
This AC is UNMET until such a recording exists. Offline tests cover the gates and the exit-code mapping with an injected ratio function; the
measurement adapter has not run on real stamped data.

### A7. Mutants and order
New mutants are added for the new logic (unc formula, wide threshold, loader gate, repeat-of-wide, normaliser, fixture gate) and all must be killed or listed.
Order: this amendment -> behavioural/placement tests committed and run FAILING on 7741473 / base -> fix -> tests pass.

---

## Amendment 2 — 2026-12-15 09:46 AM CST (disclosure of deviations from Amendment 1; written after the Amendment-1 tests were run and failed behaviourally, before the checker/test below were run)

- Timestamp correction: Amendment 1's heading says 09:50 AM; its commit (1ebd95b) is dated 09:39:40 AM CST. The commit date is the authoritative order.
- A3: the keys ignored in the flag-off compare are not all time keys. Base-vs-base (6 runs) + head flag-off differ only in ticks.jsonl enc_s, q (encoder-thread seconds,
  writer queue depth: time / thread timing) and collect.json argv, stop_detail, code_sha, code_dirty (random temp folder names and git state: run location / provenance).
  The test calls the list IGNORED_KEYS, per file, and prints it. Everything else (54 files, the file set, every PNG) is compared. Files holding a named key are compared as
  parsed JSON without those keys, not byte-for-byte (key order and whitespace are not compared for those two files only).
- A6/W1: the repo does not contain the temporal warp tooling (gvd/rv-diff-temporal), so scripts/c017_warp_check.py takes the temporal eval's summary.json as input (--summary)
  and gates everything else (stamps, code pin, coverage, pair count). No measurement adapter was written: it could not be tested on stamped data. W1 stays UNMET / NOT JUDGED
  until an IQU45 recording with --sim-stamp on and a summary from the eval run with stamped poses exist. Minimum pairs 20 and usable-stamp coverage 0.5 are my choices, made now.
- A5: scripts/test_c017_warp_check.py (suite) tests the gates and exit codes on synthetic clip dirs.
- Order: the A2 narrow placement already met the bar on 7741473 (0.0094 / 0.0131 s); only the wide placements failed there (0.1015 / 0.1183 s). The fix (sim_unc_s, "wide", loader gate)
  is 0ef1670, after the failing run logs/c017/failfirst_7741473_tests_v3.log. The unit-check updates for the new signature were made in the fix commit, not fail-first.
- Narrow in-window coverage is 29/32 = 0.906 against the preregistered floor 0.90: it passes with almost no margin and is one seed. Reported as is.

---

## Amendment 3 — written after commit 6a4a185 (commit date is authoritative; the times in the headings of Amendments 1 and 2 were my estimates and are wrong: 1ebd95b is 09:39:40 AM CST, 6a4a185 is 09:44:55 AM CST)

- A3 ignored keys, extended after a flake under box load (load average 47): ticks.jsonl commit_s and q_mb join enc_s and q (writer-thread seconds and queue depth/MB, thread timing).
  Evidence: 2/60 flag-off runs differed only in ticks.jsonl commit_s before (logs/c017/loaddiff2.log); 0/60 after (logs/c017/loaddiff3.log). The golden was re-normalised from the same 7
  stored runs (6 base + 1 head flag-off); all 7 are equal under the extended list. No other path was ever seen to differ.
- test_collect_perf.py (not changed by this branch) fails intermittently under that load on BASE 4661094 too (2 of 4 runs, logs/c017/base_perf_rerun*.log): "camera windows do not overlap".
