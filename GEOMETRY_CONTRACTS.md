# Geometry Contracts (`v0.1.7`)

Geo2CFD is strictly **solver-independent**. Rather than making vague claims of universal "CFD readiness" or "watertight domain" compatibility, every output directory declares an explicit, machine-readable geometry contract in `manifest.json`.

---

## 1. The `embedded_solids` Contract (Alpha in `v0.1.x`)

```text
             Building solid (closed, outward-oriented, manifold, 0 self-intersections)
              ┌──────────┐
              │  ROOF    │
              │  FACADE  │
Terrain ──────┼──────────┼────────  Open upward-oriented terrain sheet (1 boundary loop)
              │ Embedded │
              └──────────┘  FOUNDATION_BOTTOM (strictly below terrain)
```

In `v0.1.x`, Geo2CFD ships **only** the `embedded_solids` contract:

- **Buildings (`buildings.stl`)**: Individually closed, outward-oriented, 2-manifold stepped shells with zero boundary edges, zero non-manifold edges, zero circular vertex-link pinches, positive signed volume per connected shell, zero 3D triangle-triangle self-intersections, and zero strictly nested closed shells.
- **Terrain (`terrain.stl`)**: An open, single-valued, upward-oriented piecewise-linear surface with exactly 1 outer boundary loop. Both `flat` and raster (`dtm`/`dsm`) terrain modes apply the identical local datum transform `z_local = z_world - vertical_offset_m`. When a non-constant-land water mask is active, `terrain.water_state.uint8` is emitted alongside `terrain.stl` so independent verification can reconstruct `terrain.content_sha256` verbatim.
- **Assembly**: Grounded buildings intentionally penetrate beneath `terrain.stl` by a configurable embedding depth, while elevated components (`min_height`) sit strictly above `terrain.stl` as `ROLE_SOFFIT` undersides. **The combined union of `buildings.stl` + `terrain.stl` is intentionally non-conformal and is NOT a closed fluid volume.**

**Vertical geometry in v0.1.7**. Both Z clustering passes veto snaps that would close an open interval on a shared face. The existing 0.001 m interval union tolerance still applies. Components whose top and bottom collapse at float32 precision are rejected. Only parts intersecting the requested AOI and retaining a component of at least 4 m² after applicable clipping can replace an outline.

The default `roof_pierce_tol_m = 0.05 m` also applies to `shenzhen-v31`. Physical roof penetration above 0.0001 m is counted separately. Only penetration exceeding the engineering tolerance fails the roof check, except under an explicit DSM override.

Leave the optional FABDEM water heuristic off on flat plains, airports and engineered platforms. Low relief can mimic inland water. Use vetted water polygons where available. Only the low-level CRS API supports crossing 180 degrees longitude. YAML projects require a single ordered longitude interval.

Machine-readable block emitted in `manifest.json`:

```json
{
  "geometry_contract": "embedded_solids",
  "length_unit": "m",
  "buildings": { "closed": true, "oriented": true },
  "terrain": { "closed": false, "boundary_loops": 1, "normal_direction": "up" },
  "assembly": {
    "intentional_intersections": true,
    "conformal": false,
    "closed_fluid_domain": false
  },
  "embedding": {
    "requested_depth_m": 4.0,
    "min_acceptable_depth_m": 2.5
  }
}
```

### Deferred Contracts (`v0.2+`)
- `terrain_enclosure` — closed outer bounding box conformed to the exact delivered terrain boundary vertices.
- `conformal_fluid_boundary` — single intersection-free fluid boundary with buried wall portions clipped and covered terrain removed.

---

## 2. Embedding Depth & Role Sidecar Semantics

- **Embedding depth (`requested_depth_m` vs `measured_min_embed_m` vs `min_acceptable_depth_m`)**: Default requested embedding is `4.0 m` below exact footprint terrain minimum `T_min`, with default verification acceptance `2.5 m`. Both are configurable; sealing effectiveness still depends on downstream background cell size, mesher tolerances, and terrain uncertainty.
- **Mandatory Triangle-Role Sidecar (`buildings.roles.uint8`)**: 1 unsigned byte per triangle matching `buildings.stl` index-for-index:
  - `0` = `foundation_bottom` (buried below terrain)
  - `1` = `facade` (vertical wall — **NOTE: includes buried wall portions beneath terrain; do NOT use raw `facade` area as exposed above-ground heat-transfer area!**)
  - `2` = `roof` (upward horizontal cap)
  - `3` = `soffit` (elevated downward cap strictly above terrain, e.g. skybridges/cantilevers; unified vertical-interval policy in `policies/repair.py` preserves exact elevated slab thickness down to `0.5 m` consistently across OSM, Overture, isolated-prism, and stepped-shell paths, while quarantining ultra-thin `< 0.5 m` elevated soffits in `urban_explicit` rather than grounding them into solid walls)
- **Named ASCII STL (`geo2cfd export --format ascii-stl`)**: Exports 9-significant-digit (`%.9g`) float32-exact solids split by role. Semantic-role export requires a valid `buildings.roles.uint8` sidecar, rejects unknown role bytes, and verifies exported triangle count conservation (`exported == input`). Individual semantic patches are open surfaces; their union remains closed.

---

## 3. Downstream Mesher Workflow Compatibility Matrix

Compatibility depends on the **specific meshing workflow**, not the solver brand as a whole:

| Meshing Workflow | `embedded_solids` Suitability | Guidance & Caveats |
|---|---|---|
| **OpenFOAM `snappyHexMesh`** | Suitable candidate | Supports intersecting surfaces and cell-based region selection. Configure background mesh, terrain extension, and leak checks appropriately. |
| **STAR-CCM+ Surface Wrapper** | Suitable candidate | Wrapping handles intersecting inputs; validate narrow passage preservation and gap closure. |
| **Ansys Fluent Fault-Tolerant Meshing** | Suitable candidate | Designed for intersecting geometries with additional preparation steps. |
| **Ansys Fluent Watertight Geometry Workflow** | No direct guarantee | Requires conformally prepared fluid boundaries (planned for `v0.2+`). |
| **cfMesh** | Conditional | Validate domain closure and patch handling for your specific cfMesh distribution. |
| **SimScale Pedestrian Wind Comfort** | Conditional | STL supported, but wind-tunnel bounds and terrain extension are critical. |
| **SU2** | Indirect | Requires a downstream volume mesher and boundary marker assignment. |
| **LBM / IBM Voxelizers** | Implementation-dependent | Closed-STL voxelizers need closed terrain or height-field + solid occupancy support. |
| **Classical Conformal Tet Meshing** | Preprocessing required | Resolve building-terrain intersections into a conformal fluid boundary first. |
