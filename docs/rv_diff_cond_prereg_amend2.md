# rv-diff-cond prereg amendment 2: camera-first memory priority + quality / tooling fixes (Tracer)

Written BEFORE any code change for it and BEFORE any re-measurement. Base: gvd/rv-diff-cond @ 20d7b68. Trigger: Skeptic findings
(/workspace/shared-cache/handoffs/skeptic_findings_20d7b68_cond.md). The 40 % coverage bar of amend1 M1 is NOT changed or loosened.
Amend1 stays as written; this amendment supersedes only M-D3's "nearest wins" for memory pixels.

## A2-D1 camera-first (supersedes amend1 M-D3 priority)
- Depth priority per pixel: (1) live camera points and ground-hole fills (nearest of the two, as in the flag-off path), (2) memory ONLY where (1) has no depth.
  A pixel with live camera or fill depth never takes memory depth, even if a remembered point is nearer. Depth stays planar z; dynamic rule, age cap, target
  held-out are unchanged. Flag off stays byte-identical to d82cd04 (172/172 real + golden hashes).
- Consequence (by construction, re-measured anyway): the set of pixels with depth > 0 equals the 20d7b68 set (valid = any layer valid), so grid coverage is expected
  to be identical to 20d7b68 (clip015 median 0.7140); only WHICH depth a pixel holds changes. If it differs, report the difference as measured.
- BEV lookup follows the depth pixel as before.
- Trace adds px_mem_shadowed = pixels that have camera / fill depth AND a memory point nearer than it (what 20d7b68 would have overwritten).

## A2-M1 (bar, unchanged): clip015 median per-pair (depth > 0) / 65536 >= 0.40 over the 80 val pairs. Result label is INDICATIVE (clip015 is tuned-on, holdout empty).
## A2-M8 new test: a stale memory wall nearer than a live camera wall must not override it (fail on 20d7b68, pass after); memory still fills the pixels the live wall does not cover.

## Reporting (all indicative, fixed pixel sets frozen here; GT = the held-out camera's own recorded depth, cropped / nearest-resized like verify; G = GT finite and 0.5 < gt <= 200)
Three caches compared: OFF = /workspace/rv_cond_cache_off2 (flag off), OLD = /workspace/rv_cond_cache_mem (20d7b68 nearest-wins, manifest sha 88ed7757...), NEW = the re-export on the new head.
- S_cam = G and OFF depth > 0 (camera + fill pixels). S_all = G and NEW depth > 0 and OLD depth > 0 (the supports are expected equal). S_mem = S_all minus S_cam.
- relerr = |d - gt| / gt. For each cache X and set S where X has depth on every S pixel: median over pairs of the per-pair median relerr, and the pooled median.
  OFF is only evaluated on S_cam (it has no depth elsewhere); OLD and NEW on S_cam, S_mem and S_all. So "before vs after" use the SAME pixels.
- Quality coverage: per pair, count(G and X valid and relerr <= 0.10) / count(G); median over pairs; also GT-valid coverage count(G and X valid) / count(G).
- Also reported: px where X has depth but G is false (sky / > 200 m / no GT).
- Per clip (clip015 80 pairs, clip000 92 pairs) and per cam. Pairs whose GT cannot be read are NAMED with the reason (never silently dropped).

## Tooling fixes (Skeptic minors, tests added for each)
- coverage script: result words PASS / FAIL, labelled INDICATIVE; exit 0 only if M1 PASS and M2 PASS and M3-M6 clean, exit 1 on M1 miss / M2 fail / M3-M6 failure,
  exit 2 refused (holdout files without --allow-holdout), exit 3 not judged (clip015 n != 80). Holdout = a manifest file under holdout/ or meta split holdout.
- verify + accuracy scripts: refuse holdout files unless --allow-holdout (exit 2) BEFORE reading a target frame or GT depth; the exporter refuses a non-empty holdout split without it.
- verify: the GT step counts and names skipped pairs with the exception type / reason (gt_skipped in the JSON).
- PR body refreshed in the handoff (GVD edits the PR body, not me).

Anything decided after a number is seen gets a "post-measurement" label in the handoff.
