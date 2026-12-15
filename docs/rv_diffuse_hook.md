# RV smoother hook (`--rv-smooth`)

`scripts/rv_far_preview.py --rv-smooth {off,sdxs,lcm}` runs `gvd.rv_diffuse.RVSmoother` on the final RV scene, **before** the ribbon / ego / HUD overlays. Default **off**: no hook object, no torch/diffusers import, output byte-identical to the base (tested against `aaa1a13` and a frozen golden md5).

| flag | default | meaning |
|---|---|---|
| `--rv-smooth` | `off` | `sdxs` = sdxs-512-dreamshaper, `lcm` = sd15-inpaint-lcm (fallback) |
| `--rv-smooth-steps` | 1 | denoise steps, 1..4 |
| `--rv-smooth-budget-s` | 0 (none) | skip when elapsed + predicted smooth cost > budget; retry after 30 skips |
| `--rv-smooth-weights` | model default | weights root; never downloads (`scripts/rv_diffuse_fetch_weights.py` does that) |

Tri-state passed to the model: observed -> VALID, world-memory -> MEMORY, everything else UNKNOWN.

Drawn pixels: after smoothing, every DRAWN pixel is restored bit-exact from the raw frame (`out = where(drawn, rv, smoothed)`).
"Drawn" has ONE definition, `gvd.rv_diffuse.lock.drawn_mask`: in the render path every px the scene filled (observed | hole | memory | sky | shadow),
in the pair path `valid > 0`. It is NOT `tri != UNKNOWN` (that misses the fills). The hook requires the drawn mask; a missing mask returns the raw frame.
So the model only fills pixels that were never drawn. The old `--rv-smooth-lock off` mode (VALID-only 8x8 low-band guard, which let the mush through) was removed.

Failure policy: weights missing / exception / OOM / wrong output dtype or shape / bad mask / missing drawn mask -> the raw frame, one log line
(`[GVD] rv-smooth: disabled (...)`), hook stays off for the rest of the run and is reported as `failed` (never as a budget skip).

Scope: viz layer only. Nothing under `python/` (supervisor, run_vision, heartbeat/AEB/engage) imports `gvd.rv_diffuse`; `rv_far_view.py`, `checkpoints.json` untouched (`model.py` only via the plain merge of #361). Live RV (stub child, SHM) is not wired here.

Acceptance criteria were pre-registered in `docs/rv_diffuse_hook_prereg.md`; the amendment `docs/rv_diffuse_hook_prereg_amend1.md` adds the drawn-pixel exactness row.
