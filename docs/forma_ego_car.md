# Original GVD Ego Car Asset (`gvd_ego_car.glb`)

`cpp/viz/assets/gvd_ego_car.glb` is an original, non-branded 3D ego-car mesh under the repository license for Reality View, generated offline from `cpp/viz/tools/gvd_ego_car.forma`.

## License Boundary (No GPL Vendoring)
- `forma-3d` (renamed `sculta-3d`, GPL-3.0-or-later) is invoked **only** as an external offline CLI build tool (`npx -y forma-3d`).
- No GPL source code, npm packages, or WASM binaries are vendored into this repository.
- Both the parametric CAD source (`cpp/viz/tools/gvd_ego_car.forma`) and the exported mesh (`cpp/viz/assets/gvd_ego_car.glb`) are original GVD works under the repository license (PolyForm Noncommercial 1.0.0 for code; files in `cpp/viz/assets/` are CC BY 4.0).

## Regenerating and Validating Offline
Regenerate the `.glb` asset (requires Node.js / `npx`):
```bash
python cpp/viz/tools/build_forma_ego_glb.py
```

Render a 4-view studio preview PNG alongside the build:
```bash
python cpp/viz/tools/build_forma_ego_glb.py --render-preview /tmp/gvd_ego_car_quad.png
```

Validate the committed `.glb` offline without `npx`:
```bash
python cpp/viz/tools/build_forma_ego_glb.py --check
```

## Mesh & Coordinate Contract
- Uncompressed glTF 2.0 binary (`.glb`), no Draco compression, single mesh, `uint32` triangle-list indices.
- Attributes: `POSITION` (`VEC3` float32), `NORMAL` (`VEC3` float32), `COLOR_0` (`VEC4` float32).
- Coordinate frame: GVD ego frame (`+X` right, `+Y` forward, `+Z` up, centred in X/Y, wheels resting on `z = 0`).
- Vertex colors (`COLOR_0`): sRGB in `[0, 1]`; `alpha = 1.0` marks unshaded emissive lamps (red rear tail lightbar/clusters at `-Y`, white front headlights/DRL at `+Y`), `alpha = 0.0` marks flat-shaded body, glass, trim, and wheel surfaces.

## Reality View Wiring & Safe Fallback
- `python/viz/rv_ego_model.py` exposes `FORMA_EGO_GLB`, `resolve_ego_glb(asset)`, and `load_ego_mesh(..., asset="forma", fallback=...)`.
- `scripts/rv_far_preview.py` accepts `--ego-mesh {forma,gvd,default,box,<path.glb>}` (default `forma` with safe fallback to `default`, then to the 12-edge wire box via `draw_ego` if any asset is missing or unreadable).
- Existing `DEFAULT_GLB` (`load_ego_mesh()` with no arguments) remains unchanged for backward compatibility with existing golden render tests.
