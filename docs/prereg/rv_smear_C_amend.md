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
