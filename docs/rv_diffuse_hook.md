# RV smoother hook (`--rv-smooth`)

`scripts/rv_far_preview.py --rv-smooth {off,sdxs,lcm}` runs `gvd.rv_diffuse.RVSmoother` on the final RV scene, **before** the ribbon / ego / HUD overlays. Default **off**: no hook object, no torch/diffusers import, output byte-identical to the base (tested in-process against the base source from `aaa1a13`, plus a frozen golden md5 per numpy/cv2 build; CI checks out full history so the base comparison always runs, and under GVD_REQUIRE_LIVE=1 a check that cannot run is a FAIL, not a skip).

| flag | default | meaning |
|---|---|---|
| `--rv-smooth` | `off` | `sdxs` = sdxs-512-dreamshaper, `lcm` = sd15-inpaint-lcm (fallback) |
| `--rv-smooth-steps` | 1 | denoise steps, 1..4 |
| `--rv-smooth-budget-s` | 0 (none) | skip when elapsed + predicted smooth cost > budget; retry after 30 skips |
| `--rv-smooth-weights` | model default | weights root; never downloads (`scripts/rv_diffuse_fetch_weights.py` does that) |

Tri-state passed to the model (one definition, gvd.rv_diffuse.data.tri_from_masks): observed -> VALID, world-memory AND sky -> MEMORY, everything else UNKNOWN.

Locked pixels: after smoothing, every LOCKED pixel is restored bit-exact from the raw frame (`out = where(lock, rv, smoothed)`).
Per the GVD ruling (9:24 AM CT), locked = layers {1 observed, 3 memory, 4 sky}; free = {0 unfilled, 2 renderer hole fill, 5 shadow}.
"Locked" has ONE definition, `gvd.rv_diffuse.lock.drawn_mask`, shared by the hook's render path (`drawn_mask(layers=...)` = observed | memory | sky)
and the pair path (`drawn_mask(layer=...)` = layer codes in {1,3,4}; `valid > 0` only as a fallback when a pair has no layer codes). It is NOT `tri != UNKNOWN`.
The hook requires the lock mask; a missing mask returns the raw frame.
The model's output is kept only on the FREE pixels: layers 0 (never drawn), 2 (renderer hole fill, drawn but free) and 5 (shadow, drawn but free). The old `--rv-smooth-lock off` mode (VALID-only 8x8 low-band guard, which let the mush through) was removed.

Failure policy: weights missing / exception / OOM / wrong output dtype or shape / bad mask / missing drawn mask -> the raw frame, one log line
(`[GVD] rv-smooth: disabled (...)`), hook stays off for the rest of the run and is reported as `failed` (never as a budget skip).
A model failure that #361's `RVSmoother.smooth()` swallows into its own runtime fallback (it returns rv unchanged on exception / timeout / RSS cap) counts as a hook failure too:
the hook uses `smooth(..., return_status=True)` when the smoother has it, else the smoother's own status attribute (#361: `last_smooth_status`; also `last_status`) if this call refreshed it, and only when NO status exists at all the delta of the process-wide `gvd.rv_diffuse.fallback` counter. An explicit status always wins (a healthy status is not overridden by another instance's counter bump, N7; a status object this call did not refresh is stale, N8). It does NOT infer a failure from `out == rv`
(a frame with no true holes legitimately comes back unchanged). The smoother is handed a copy of rv, so an in-place smoother cannot corrupt the bit-exact locked px.

Scope: viz layer only. Nothing under `python/` (supervisor, run_vision, heartbeat/AEB/engage) imports `gvd.rv_diffuse`; `rv_far_view.py`, `checkpoints.json` untouched (`model.py` only via the plain merge of #361). Live RV (stub child, SHM) is not wired here.

Acceptance criteria were pre-registered in `docs/rv_diffuse_hook_prereg.md`; the amendment `docs/rv_diffuse_hook_prereg_amend1.md` adds the drawn-pixel exactness row.
