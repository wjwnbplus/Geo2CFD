# Independent Verification & Validation (`VALIDATION.md`)

Geo2CFD's credibility rests on **strictly independent verification** and **explicit separation of geometric correctness from scientific terrain/modeling suitability**.

---

## 1. Zero-Shared-Implementation Independence Guarantee

The `src/geo2cfd/verify/` package is audited by an automated AST test (`tests/test_verify_independence.py`) proving **zero runtime imports** from any production module (`geometry/`, `terrain/`, `fusion/`, `regional/`, `ingest/`, `fetch/`, `pipeline/`, `artifacts/`, `export/`, `policies/`).

It consumes only the serialized canonical artifacts on disk (`buildings.stl`, `buildings.roles.uint8`, `buildings_catalog.parquet`, `terrain.stl`, `buildings_above.obj`, `manifest.json`) and pure wire-format constants.

### Independent Verification Algorithms

| Verification Check | Independent Method |
|---|---|
| **Binary STL framing & quality** | Little-endian reader verifying exact `84 + 50N` bytes, finiteness, degeneracy, stored-normal agreement, `AR = L_max²/(2A)`, and minimum interior angle. |
| **Closed-shell topology** | Reconstructs unique vertices and edges strictly from serialized `float32` bytes; checks duplicate faces, self-edges, boundary edges, non-manifold edges, winding consistency, **full circular vertex-link pinch walk on every vertex**, and **per-connected-shell signed volume** (catches small inverted shells hidden inside large positive-volume meshes). |
| **3D self-intersection** | Independent GEOS `STRtree` XY broad phase + vectorized Z filter + exact adjacency-aware 3D triangle-triangle intersection checks (Möller line-interval, 2D SAT coplanar overlap, and folded coplanar edge-winding). |
| **Delivered terrain triangulation** | `DeliveredTerrainMesh` evaluates elevations directly on the **actual delivered STL triangles** (never assumes a regular grid or diagonal convention — alternate diagonals yield their true STL elevations). Verifies single outer boundary loop and single-valued XY projection. |
| **Exact interior grounding** | Clips EVERY downward building triangle analytically against all overlapping terrain triangles via Sutherland-Hodgman 2D polygon clipping to obtain exact `[T_min, T_max]` over the full interior (catches interior pits/ridges missed by vertex+centroid sampling). Cross-checks `foundation_bottom` vs `soffit` roles. |
| **Exact piecewise-linear features** | Splits EVERY OBJ feature segment at every terrain triangle edge via Cyrus-Beck 2D clipping and solves exact linear roots for minimum clearance and underground length (zero sampling error — eliminates narrow-ridge false negatives). |
| **Per-group byte-span & volume** | Verifies raw 50-byte STL slice SHA256 against `triangle_sha256`, integrates signed volume directly from STL bytes at `[triangle_start : start+count)`, and cross-checks against independent planar-evidence `sum(area × merged_interval_height)`. |
| **Regional disjoint inventory** | Independently verifies `B_full == B_explicit ⊔ B_removed`, byte-exact retained STL slices, perimeter clearance, and zero-removed-tile building roughness = 0. |

---

## 2. Five-State Status Machine & Five Orthogonal Assessments

Every check reports `PASS`, `FAIL`, `SKIPPED`, `INCONCLUSIVE`, or `NOT_APPLICABLE`, together with explicit `coverage: {tested, total, sampling}`.

In `--full` mode, any missing mandatory artifact or any `SKIPPED` / `INCONCLUSIVE` / `FAIL` required check **prevents `geometry_validity == PASS`**.

Reports maintain **five independent top-level assessments** so geometrically clean meshes on unvalidated terrain are never misrepresented as scientifically validated CFD setups:

1. `geometry_validity` — Topological watertightness, self-intersection freedom, grounding, features, byte-span catalog consistency.
2. `terrain_suitability` — `PASS` only for declared `flat` (`flat_idealized`) or verified bare-earth `dtm` (`validated_bare_earth`); `INCONCLUSIVE` for `dsm` / `unvalidated` overrides (even when `geometry_validity == PASS`!).
3. `input_completeness` — Presence of all required canonical artifacts.
4. `modeling_fidelity` — Valid `embedded_solids` manifest declaration and auditable repair ledger.
5. `solver_acceptance` — Defaults to `NOT_APPLICABLE` unless downstream solver acceptance evidence is attached.

---

## 3. Adversarial Test Coverage

The CI test suite covers all 11 adversarial families:

1. **Shell**: isolated prism, hollow courtyard, stepped single-shell tower, overlapping podium.
2. **Vertical intervals**: elevated `min_height` soffit, skybridge, stacked disjoint intervals.
3. **Topology**: corner pinch vertex, non-manifold edge pinch, T-junction crack, inverted small shell, intersecting watertight boxes, folded coplanar adjacent faces.
4. **Terrain**: flat, sloped, narrow ridge, internal pit, negative sub-sea-level elevations, alternate diagonal, missing interior hole, downward face.
5. **Grounding**: grounded + soffit in same scene, interior pit piercing bottom triangle, interior peak piercing soffit.
6. **Ingestion**: imperial `"120 ft"`, `"40'6\""`, ambiguous `"10;20"`, fragmented reversed-way multipolygon, `type=building` relation with protruding cantilever part, version precedence, mixed `building` + `building:part` tags.
7. **Fusion**: 1:N and N:1 aggregate dedup, underground tombstone anti-resurrection (by ID and IoU), taller low-trust never overrides high-trust.
8. **Sparse data**: zero donors, single donor, 10 donors inside 1 km block, all-part dataset, strict quarantine mode.
9. **CRS**: northern/southern UTM, zone crossing, antimeridian fallback, polar rejection, bad raw-UTM origin ULP failure, non-divisible domain extent, cardinal wind vector round-trip.
10. **Regional (experimental)**: landlocked empty ocean mask (0 coastal cells), partial boundary tiles, rotated 45° slab directional projection widths, perimeter-vs-anchor conflict, area/volume conservation, disjoint inventory verification.
11. **Corruption**: reversed face, truncated STL, NaN vertex, duplicate face, bad stored normal, reordered catalog hashes, invalid role sidecar, ridge-penetrating feature segment.
