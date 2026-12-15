# rv-3d-densify — prereg addendum 1 (EXPLORATORY) — pillarL held-out + memory fill

Written 2026-12-15 ~09:40 CST by Breaker (GVD swarm-4), BEFORE any pillarL measurement and before the memory-fill code or the
code that measures it. Source rulings: GVD on PR #369 (9:25 AM CT) and Skeptic's two additions (held-out isolation incl. memory;
age cap + dynamic rule written here first). Original prereg: scratch/rv3d/prereg_invariants.md (8c1f505, unchanged).
Commit order (also in the handoff): this file (+ byte-identical copy at scratch/rv3d/rv_3d_densify_prereg_amend1.md) is committed
ALONE as the first commit after 28eefc5; memory-fill code, tests and the eval changes come in later commits.

## 1. Label status (written, not to be re-argued after measuring)
No labelled clip is on the box until IQU45 is back. The clip015 shim has all-zero sem frames (every pixel class 0). Therefore:
- hole fraction (P1), seam % (P2) and cross-camera agreement on ground cells (P3) are NOT JUDGED for every row of this addendum.
  The harness may print raw numbers, tagged "raw, unlabelled, no verdict"; no pass/fail is attached to them and no sentence in any
  report may call them a result of the targets below.
- No labels are ever synthesised or guessed to get a verdict. Without dynamic labels the dynamic rule cannot be exercised on
  real data, so even raw memory-fill numbers on clip015 say nothing about ghosting.
- Only P4 (RSS) and P5 (latency) are judged on clip015: they do not depend on labels.

## 2. Held-out camera (EXPLORATORY)
- PRIMARY exploratory held-out camera: pillarL (rig index 3). SECONDARY row: main (index 1), the row already measured in the
  28eefc5 handoff. Both are labelled EXPLORATORY: clip015 is the tuning clip, indicative only (rv_diff_pairs_f6f1cf3.md ruling 2).
- The held-out camera is never fused AND never remembered: none of its frames, current or past, may reach the BEV memory
  (BevMemory.ingest takes held_out_source; densify takes held_out_source). Tested by a property that mutates the held-out camera's
  data in ALL past frames and requires byte-identical output, for pillarL and for main.
- The other 7 cameras of the tick (plus memory built from those 7 only) are rendered from the held-out camera's own pose.

## 3. Memory fill (Michael's rule: occlusions are filled from earlier views first)
- A cell seen in earlier frames, with no camera point now, is drawn from memory (remembered rgb, z, label), then invented fill
  runs; invented fill stays ground-only and only goes into cells that memory does not draw.
- AGE CAP (decision, spec is silent): MEMORY_FILL_MAX_AGE_S = 10.0 s, the same value as the existing world-memory contract
  rv_far_view.MEMORY_MAX_AGE_S. A remembered voxel older than the cap at the query time is never drawn and never occupies its cell.
  The cap is >= and not >: age == 10.0 s is drawn, 10.0 s + epsilon is not (age = t_now - t_seen).
- STATIC / DYNAMIC RULE (decision): dynamic classes = CAR, TRUCK, TRUCK_TRAILERS (the preview's VEHICLE_CLASSES; resolved to ids
  through the clip's sem_classes.json). Everything else counts as static, including POLE, OBSTACLES, ROADBLOCK, SIGNS, NATURE
  (they can be wrong when a movable object moves: a known risk, not hidden). A remembered cell is drawn only if
  1. no dynamic-labelled point of it was ever stored (ingest drops dynamic-labelled points; they never enter memory),
  2. no dynamic cell is in the 3x3 around it NOW (current cameras), and
  3. at ingest, remembered voxels in the 3x3 around any currently dynamic cell are erased (a car that moved on leaves no ghost).
- Newest observation of a (cell, 0.2 m height bin) wins; capacity MEM_MAX_VOXELS = 4,000,000, oldest dropped first.

## 4. Targets (fixed now; a miss is reported as a miss)
Same numbers as the original prereg, restated per row; rows: pillarL (primary), main (secondary):
- P1 hole fraction median ON <= 0.90 x OFF; ground-class pixels ON <= 0.75 x OFF. -> NOT JUDGED here (section 1)
- P2 seam %: ON <= OFF + 0.5 pp. -> NOT JUDGED here
- P3 agreement on ground cells seen by >= 2 cams: colour p95 <= 40, height p95 <= 0.15 m. -> NOT JUDGED here
- P4 peak RSS <= 3 GB. JUDGED.
- P5 densify latency median <= 1.5 s per tick, measured under the offline_suite flock (no other suite running), box load average
  recorded at the start and end of the run. JUDGED. The earlier 2.0 s (28eefc5, load ~30, not under the flock) is reported next to it.
- M1 memory-fill share (raw, no verdict while unlabelled): memory-drawn voxels per tick, memory-drawn cells, invented fills.
