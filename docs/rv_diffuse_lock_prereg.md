# rv_diffuse lock fix — pre-registered bars (Historian, gvd/rv-diff-weights)

Written and pushed BEFORE any fixed-output measurement. Bars are my choices from the spec constants (LOWBAND_SIGMA=4, LOWBAND_BOUND=1.0,
docs/rv_diffuse_ac.md "valid = drawn mask"); they are not tuned afterwards. If a bar fails the result is reported as a fail.

## Bug under test (diagnosed from saved outputs BEFORE this prereg — post-hoc evidence, not a bar)
GVD: sdxs outputs (zeroshot/sdxs/{256,512}) repaint ~90% of the frame (beige mush) although pair `valid` = 0.99.
Diagnosis on the saved NPZs: the pair's `valid` is the binary DRAWN mask (observed + memory + hole/sky/shadow fills); the runner passes the
tri-state built from `layer` (1 observed -> VALID, 3 memory -> MEMORY, else UNKNOWN): VALID is only 5.7–8.7 % of px, MEMORY 71–88 %. The smoother only
locks VALID px (block means exact, 0.17–0.33 measured), MEMORY/UNKNOWN are "free", so the zero-shot model repaints everything the guard does not hold.
The guard itself works on the px it is given.

## Definitions
Lock mask L = pair `valid` == 1 (the drawn mask; render path: every px the scene filled). Evaluated px = L (structure metrics: L eroded 5 px).
- lowpass(x) = masked normalized Gaussian, sigma = LOWBAND_SIGMA = 4 px, over L (px with den >= 0.5 only).
- lowpass_mad = mean over evaluated px and channels of |lowpass(out) - lowpass(rv)| (levels 0..255); lowpass_max = max of the same.
- ssim = mean over eroded L of the SSIM map of gray(out) vs gray(rv) (Gaussian window 11, sigma 1.5, K1 .01, K2 .03, L=255).
- grad_ratio = mean Sobel gradient magnitude of gray(out) / of gray(rv) (3x3 after sigma-1 blur), over eroded L.
- exact = out[L] == rv[L] bit-exact.

## Bars (default lock mode "hard": out = where(L, rv, smoothed))
| id | bar | where |
|---|---|---|
| V1 | lowpass_mad <= 1.0 and lowpass_max <= 2.0 | the 3 GVD frames (r00076 pillarL, r00092 pillarR, r00168 pillarL) at 256 and 512, then all 80 val NPZs in the report |
| V2 | ssim >= 0.90 and grad_ratio in [0.80, 1.25] | same frames, same px |
| V3 | valid = 1.0 everywhere: max abs(out - rv) <= 1 level, lowpass_mad <= 0.5 | synthetic frame through the real RVSmoother (pure-torch TinyBackbone, random weights = worst case) and through the lock helper with a garbage output |
| V4 | exact == True on L | REAL saved SDXS output replayed through the fixed code path + (measure) real SDXS rerun |
| V5 | the fix does not disable the model: >= 50 % of hole px (L == 0) differ from rv | real frames + synthetic |
| V6 | cost: lock adds <= 20 ms/frame at 512; peak RSS of the rerun <= 6 GB; rerun latency p50 not reported as a regression unless > 1.25 x the old p50 (256: 0.574 s, 512: 1.976 s) | zero-shot rerun |
| V7 | fail-first: V1 fails on the CURRENT code path with a real counterexample (saved real out through run_zeroshot) | test |

Lock mode "low" (opt-in, project_lowband over L; high band stays the model's): V1 and V3 must hold; V2 is REPORT-ONLY for it (zero-shot, no LoRA).
Counterexample bars (BEFORE numbers) are measured on the saved old outputs with the same functions and reported next to the after numbers.
