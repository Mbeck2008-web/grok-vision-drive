# RV smoother zero-shot on the box — pre-registered AC (Historian, gvd/rv-diff-weights)

Pre-registered 2026-12-15 ~6:30 AM CST, committed and pushed BEFORE any weight verification run, zero-shot run or latency/RSS
measurement. Thresholds are fixed; results are reported pass/fail, including fails. Not edited after measuring.

Scope: pretrained SDXS (IDKiro/sdxs-512-dreamshaper @ pinned commit, checkpoints.json default) through Redesigner's
RVSmoother.from_pretrained(...).smooth(rv, valid, steps=1), zero-shot (no LoRA), CPU fp32, on Tracer's val pairs
(/workspace/gvd-data/rv_diffuse/pairs/val, split sha 651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8 read from
data/rv_diffuse_split.json on gvd/rv-diff-pairs, read-only). Same pairs also through the OpenCV baseline (scripts/rv_diffuse_baselines.py).

| id | metric | threshold (pass = at or under) |
|---|---|---|
| W1 | CPU latency, 1 step, 256 px crop, per frame, SDXS zero-shot | p50 <= 10 s AND p95 <= 10 s (every frame set, 1 warm-up excluded and reported) |
| W2 | peak RSS (resource.ru_maxrss of the run process), 256 px | <= 6 GB |
| W3 | CPU latency, 1 step, 512 px crop, per frame | p95 <= 40 s (4x pixels of 256; extra to the 256 AC) |
| W4 | peak RSS, 512 px | <= 6 GB |
| W5 | outputs: each NPZ has rv, valid, target, meta, out (+ layer, mem_valid when the pair had them); out is HxWx3 uint8 with the shape of rv | 100 % of val pairs |
| W6 | fetch script: hash/size mismatch is refused (no final file), disk guard aborts when post-download free space < 3 GB, no-network run SKIPs without error | tests pass, fail-first |
| W7 | split sha pinned: a manifest with another sha256 is refused | test passes |
| W8 | no weights committed; cache outside the repo | test passes |

Measurement protocol: nice -n 10, torch and OpenCV threads <= 6, one process per crop size (clean RSS), box load average recorded at
start and end (the box is shared, latency is load-dependent), median/p95 over all val frames after 1 warm-up frame. The 512 crop is
the 256 px val pair resized x2 (bicubic rv/target, nearest valid/layer) because Tracer's val pairs are 256 px; labelled as such.
VRAM: fp16 estimate only (param count x 2 bytes + activations), labelled EST; no GPU on the box.
Baseline latency (OpenCV, same pairs) is reported side by side with no threshold.

---
Amendment index (appended 2026-12-15, no bar above was changed; the original text stays as written):
- split: v1 (651ef2b7...) was superseded by split v2 (b6771fd8..., Tracer 1a95f3f, empty holdout); amendment A1 in docs/rv_diffuse_hole_prereg.md.
- locked / hole pixel definitions: docs/rv_diffuse_lock_prereg.md (valid-based, superseded) -> docs/rv_diffuse_lock134_prereg.md (layers {1,3,4} locked, holes {0,2}; GVD ruling 9:24 AM CT).
- HQ4 is report-only (GVD 10:26 AM CT); a missing pre-fix dir is NOT JUDGED.
- Latency: W3 (512 p95 <= 40 s) and the V6 1.25x p50 ratio are unchanged; the loaded 512 run missed both (UNMET AC / MISS) until a quiet rerun under the lock says otherwise.
