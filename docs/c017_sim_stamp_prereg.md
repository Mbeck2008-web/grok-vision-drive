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
