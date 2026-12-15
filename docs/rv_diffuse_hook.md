# RV smoother hook (`--rv-smooth`)

`scripts/rv_far_preview.py --rv-smooth {off,sdxs,lcm}` runs `gvd.rv_diffuse.RVSmoother` on the final RV scene, **before** the ribbon / ego / HUD overlays. Default **off**: no hook object, no torch/diffusers import, output byte-identical to the base (tested against `aaa1a13` and a frozen golden md5).

| flag | default | meaning |
|---|---|---|
| `--rv-smooth` | `off` | `sdxs` = sdxs-512-dreamshaper, `lcm` = sd15-inpaint-lcm (fallback) |
| `--rv-smooth-steps` | 1 | denoise steps, 1..4 |
| `--rv-smooth-budget-s` | 0 (none) | skip when elapsed + predicted smooth cost > budget; retry after 30 skips |
| `--rv-smooth-weights` | model default | weights root; never downloads (`scripts/rv_diffuse_fetch_weights.py` does that) |

Mask: observed -> VALID, world-memory -> MEMORY, everything else UNKNOWN.

Failure policy: weights missing / exception / OOM / wrong output dtype or shape / bad mask -> the raw frame, one log line
(`[GVD] rv-smooth: disabled (...)`), hook stays off for the rest of the run. The valid-pixel low-band bound
(8x8 block means <= LOWBAND_BOUND) is re-checked on every result and projected back if violated.

Scope: viz layer only. Nothing under `python/` (supervisor, run_vision, heartbeat/AEB/engage) imports `gvd.rv_diffuse`; `rv_far_view.py`, `model.py`, `checkpoints.json` untouched. Live RV (stub child, SHM) is not wired here.

Acceptance criteria were pre-registered in `docs/rv_diffuse_hook_prereg.md` before any hook code or measurement.
