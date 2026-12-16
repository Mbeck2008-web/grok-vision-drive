# rv-smear candidate C — erratum / amendment (per GVD ruling, 2026-12-15 18:02 CT)

Breaker (GVD swarm-4). Written before any clip000 (judged) scoring; no clip015 C preview or C score has been run on this branch.
Source ruling: /workspace/shared-cache/handoffs/rv_smear_C_amend_ruling.md (GVD, Dec 15 2026 6:02 PM CT).
The prereg itself, docs/prereg/rv_smear_C_prereg.md (committed in 8a9ba7a), is NOT edited. Its sha256 stays
6d5e9956f12aa599ee4f71b31d243050ec2a3b1519e317514a3a6eb05e0b6880.

## M1a — C1 major radius: amendment ACCEPTED
- Prereg §1 text: the major axis is "kept at the baseline half-size".
- Built (gvd/rv-smear-c @ f2c8a9f): Ra = sqrt(2)·(r + 1/2), r = floor(size/2 + 1/4), the baseline square's half-side. With rho = 1 the
  ellipse circumscribes the baseline square, so a fronto-parallel surface renders exactly the baseline square.
- Ruling: ACCEPTED as an amendment. The prereg's stated intent (§1: "coverage along the surface is unchanged, holes should not open")
  needs the rho = 1 ellipse to circumscribe the baseline square; the literal r + 1/2 would cut the corners and open holes.
- The invariant "C1 coverage ⊆ baseline coverage" still holds and stays tested (scripts/test_rv_smear_c.py, C5 / C7).

## M1b — C2 semantics: ACCEPTED as a different mechanism, RENAMED C2′
- Prereg §1 "ALTERNATIVE C2: depth-tested soft z-buffer": "A splat pixel is written only if it passes a z-test against the pixel already
  there, within a tolerance τ ... Outside τ, splat edges get a soft weight ... Risk: rejection can leave pixels undrawn (holes)".
- Built: nearest plane depth wins (no rejection; coverage identical to baseline); other candidates blend colour only if they carry a
  source-grid normal and sit within 2τ (weight 1 up to τ, linear to 0 at 2τ); points without a normal (appended memory / fill points)
  never blend, so the #369 L5 depth-tie rule holds.
- Ruling: ACCEPTED, but RENAMED to **C2′ ("nearest-plane-wins colour blend, no rejection")**. It is a different mechanism from the
  prereg's rejecting z-test, which is **NOT tested and must not be claimed**.
- Because C2′ has coverage equal to the baseline, the prereg's C2 hole risk does not apply; the hole bound is still enforced as written.
- The prereg's flag name `--smear-softz` is kept unchanged (the CLI flag is not renamed); everywhere else the mechanism is called C2′.

## Judged conditions (ruling condition 2)
- Judged conditions are exactly: **C1, C2′, C1+C2′** on **clip000**, harness **3e2d88f**, all other rules unchanged.
- No further mechanism or constant changes; any change needs a new prereg.

## N1 — duplicate rasterizer (ruling condition 3)
- ACCEPTED. rv_far_view.py stays off-limits on this branch. rv_smear_c.render_splats_c duplicates rv_far_view.render_splats; drift is
  guarded by the byte-identity test (scripts/test_rv_smear_c.py check_identity / prop p_identity: render_splats_c with no flag or no
  usable normal == rv_far_view.render_splats byte for byte). Named under Risks in the PR body.

## Diff-lines for the clip000 tie rule (erratum add, Breaker swarm-4, 2026-12-16 ~07:50 CT)
Per coordinator ruling /workspace/shared-cache/handoffs/rv_smear_clip000_ruling.md item 2 (tie within block-bootstrap noise ->
smaller diff wins), committed before any clip000 C score run. Counted on ca3f572 against 8a9ba7a (the branch base).

Method:
- Changed lines = added + removed lines of `git diff 8a9ba7a ca3f572` (git numstat). A rewritten line counts as 1 removed + 1 added.
- Only non-test production code counts: python/viz/rv_smear_c.py (new), python/viz/rv_far_depth.py, scripts/rv_far_preview.py.
  Excluded: scripts/test_rv_smear_c.py (+921) and docs/prereg/rv_smear_C_amend.md (+34).
- Each changed line is classed C1-only (ellipse path), C2'-only (soft-z / colour-blend path) or shared (needed by every C arm:
  grid normals, the render_splats_c copy of the baseline rasterizer, flag / Clip / gather / render_far plumbing).
  - rv_smear_c.py C1-only: module docstring lines 6-13, ELLIPSE_SCALE / MINOR_MIN_PX (30-31), ellipse_axes incl. trailing blanks
    (84-124), ellipse_keep incl. trailing blanks (125-134), `if ellipse:` axes call (197-198), ellipse keep call (211-213).
  - rv_smear_c.py C2'-only: module docstring lines 14-21, C2PRIME_TAU_* (33-34), plane_depth incl. trailing blanks (135-150),
    plane-depth call (214-215), the colour-blend block (236-247), c2prime_weights (251-260).
  - rv_smear_c.py all other lines: shared.
  - rv_far_depth.py: all 22 added + 4 removed lines shared (smear_c plumbing for both flags).
  - scripts/rv_far_preview.py: `self.smear_ellipse` (105) and `--smear-ellipse` (839-840) C1-only; `self.smear_softz` (106) and
    `--smear-softz` (841-842) C2'-only; the other 29 added + 3 removed lines shared.
- JUDGED values = INCLUSIVE: each arm's own lines plus the shared lines it needs. C1 = C1-only + shared; C2' = C2'-only + shared;
  C1+C2' = C1-only + C2'-only + shared.

Per-file counts (added lines by class; removed lines all shared):
| file | C1-only | C2'-only | shared added | removed (shared) | total |
|---|---|---|---|---|---|
| python/viz/rv_smear_c.py | 66 | 50 | 144 | 0 | 260 |
| python/viz/rv_far_depth.py | 0 | 0 | 22 | 4 | 26 |
| scripts/rv_far_preview.py | 3 | 3 | 29 | 3 | 38 |
| total | 69 | 53 | 195 | 7 | 324 |

Judged (inclusive): **C1=271, C2'=255, C1+C2'=324**.
Literal-only (own lines only for the singles; combo = union + shared): C1=69, C2'=53, C1+C2'=324.
Under both methods the order is the same: C2' < C1 < C1+C2'.
Counter script: /workspace/swarm/swarm-4/rv-smear-evidence/c/clip000/count_diff_lines.py (output diff_lines_count.json).
