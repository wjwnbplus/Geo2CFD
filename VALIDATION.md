# Independent Verification & Validation (`VALIDATION.md`)

Geo2CFD separates **independent topological/geometric verification**, **surface triangle-quality metrics**, **terrain provenance suitability**, and **downstream CFD solver acceptance**.

> **Important Scope Note (`v0.1.1`, Alpha)**: Passing `geo2cfd verify --full` verifies that the serialized artifacts satisfy Geo2CFD's `embedded_solids` topological, byte-integrity, grounding, and feature contracts. It does **not** by itself constitute empirical urban-height accuracy validation, surface-mesh aspect-ratio certification, or downstream CFD solver acceptance (`solver_acceptance` remains `NOT_APPLICABLE` unless external solver evidence is attached).

---

## 1. Zero-Production-Import Independence Boundary

The `src/geo2cfd/verify/` package is audited by an automated AST test (`tests/test_verify_independence.py`) enforcing **zero runtime imports** from production geometry, terrain, fusion, regional, ingestion, fetch, pipeline, artifacts, export, or policy modules.

It consumes only serialized artifacts on disk (`buildings.stl`, `buildings.roles.uint8`, `buildings_catalog.parquet`, `building_members.parquet`, `geometry_changes.parquet`, `terrain.stl`, `buildings_above.obj`, `manifest.json`) and pure wire-format constants.

### Independent Verification Algorithms

| Verification Check | Independent Method |
|---|---|
| **Canonical completeness & manifest SHA256 integrity** | Verifies presence of all required canonical bundle files (`terrain.stl`, `buildings.stl`, `buildings.roles.uint8`, `buildings_catalog.parquet`, `building_members.parquet`, `geometry_changes.parquet`, `manifest.json`, plus declared `buildings_above.obj`) and recomputes every SHA256 declared in `manifest.artifacts_sha256`. |
| **Binary STL framing & triangle quality** | Little-endian reader verifying exact `84 + 50N` bytes, finiteness, degeneracy, stored-normal agreement, `AR = L_max²/(2A)`, minimum interior angle, and shortest edge length. Quality thresholds (`AR <= 200`, `min_angle >= 1°`) are reported on every run and hard-gated under `--profile strict-quality`. |
| **Closed-shell topology** | Reconstructs unique vertices and edges strictly from serialized `float32` bytes; checks duplicate faces, self-edges, boundary edges, non-manifold edges, winding consistency, **full circular vertex-link pinch walk on every vertex**, and **per-connected-shell signed volume** (catches small inverted shells hidden inside large positive-volume meshes). |
| **3D self-intersection** | Independent GEOS `STRtree` XY broad phase + vectorized Z filter + exact adjacency-aware 3D triangle-triangle intersection checks (Möller line-interval, 2D SAT coplanar overlap, and folded coplanar edge-winding). Exhaustive up to `max_self_intersection_tris` (default `1,000,000`); meshes exceeding the limit report `SKIPPED` / `INCONCLUSIVE`, never false `PASS`. |
| **Delivered terrain triangulation & XY single-valuedness** | `DeliveredTerrainMesh` evaluates elevations directly on the **actual delivered STL triangles** (never assumes a regular grid or diagonal convention). Verifies single simple outer boundary loop (including 2D boundary self-intersection) and **exact positive-area XY overlap** via `STRtree` + vectorized 2D SAT + Sutherland-Hodgman clipping (catches partial overlaps whose centroids fall outside the overlap zone). |
| **Exact interior grounding & roof clearance** | Clips every downward building triangle (`foundation_bottom` / `soffit`) AND every upward roof triangle analytically against all overlapping terrain triangles via Sutherland-Hodgman 2D polygon clipping to obtain exact `[T_min, T_max]`. Detects interior terrain pits/ridges piercing bottoms or soffits, AND detects terrain peaks piercing building roofs (`terrain_piercing_roof_triangles`, `roof_pierced_area_m2`, `worst_roof_pierce_m`, hard-failed on `flat`/`dtm` and transparently reported on DSM overrides). |
| **Exact piecewise-linear features & building attachment** | Splits every OBJ feature segment at every terrain triangle edge via Cyrus-Beck 2D clipping to solve exact linear roots for minimum clearance and underground length, checks segment count against `manifest.features.segments`, and verifies every feature vertex lies within `20 mm` of delivered `buildings.stl` surfaces. |
| **Per-group byte-span & volume** | Verifies raw 50-byte STL slice SHA256 against `triangle_sha256`, integrates signed volume directly from STL bytes at `[triangle_start : start+count)`, rejects non-finite (`NaN`/`Inf`) or non-positive expected volumes, safely handles malformed `planar_evidence_json`, and cross-checks independent planar-evidence volume `sum(area × merged_interval_height)`. |
| **Regional disjoint inventory** | Independently verifies `B_full == B_explicit ⊔ B_removed`, full 100% span coverage of `buildings_retained.stl` (detecting trailing/unreferenced triangles), byte-exact retained STL slices, perimeter clearance, and zero-removed-tile building roughness = 0. |

---

## 2. Global Acceptance (`overall_acceptance`), Five-State Machine & Five Orthogonal Assessments

Every check reports `PASS`, `FAIL`, `SKIPPED`, `INCONCLUSIVE`, or `NOT_APPLICABLE`, together with explicit `coverage: {tested, total, sampling}`.

- **`overall_acceptance`** aggregates **all required checks across all categories** (`geometry_validity`, `input_completeness`, `modeling_fidelity`, and active profile gates). If **any** check fails, or if any `required_for_full=True` check is `SKIPPED`, `INCONCLUSIVE`, or sampled in `--full`/`--profile` mode, `overall_acceptance` is `FAIL` or `INCONCLUSIVE` and `geo2cfd verify` exits with a **non-zero exit code (`1`)**.
- **Five orthogonal assessments** are preserved alongside `overall_acceptance`:
  1. `geometry_validity` — Topological watertightness, self-intersection freedom, exact grounding & roof clearance, above-ground feature attachment, byte-span catalog consistency.
  2. `terrain_suitability` — `PASS` for `flat_idealized`, `metadata_supported_dtm`, or `validated_bare_earth`; `INCONCLUSIVE` for `user_declared_dtm` (unclassified GeoTIFF metadata) and `unvalidated` DSM overrides.
  3. `input_completeness` — Required canonical artifacts present and every hash in `manifest.artifacts_sha256` verified.
  4. `modeling_fidelity` — Valid `embedded_solids` manifest contract (rejecting false `closed_fluid_domain: true` or `conformal: true`) and profile gates.
  5. `solver_acceptance` — Remains `NOT_APPLICABLE` unless external solver mesh-generation acceptance evidence is attached.

Supported `--profile` flags: `strict-quality` (enforces `AR <= 200` and `min_angle >= 1°` as hard gates) and `shenzhen-v31` (enforces bare-earth/flat suitability and `>= 4.0 m` embedding target). Unknown profile names are rejected with exit code `2`.

---

## 3. Adversarial Test Coverage (`69` Automated Tests)

The CI test suite (`tests/`) covers all 11 core adversarial families plus 15 dedicated `v0.1.1` audit regression families (`tests/test_v011_astra_audit_regressions.py`):

1. **Shell & Vertical Intervals**: isolated prism, hollow courtyard, stepped single-shell tower, overlapping podium, elevated `min_height` soffit, skybridge, sealed internal cavity BFS, folded 180° hairpin guard.
2. **Topology**: corner pinch vertex, non-manifold edge pinch, T-junction crack, inverted small shell, intersecting watertight boxes, folded coplanar adjacent faces.
3. **Terrain & Grounding**: flat, sloped, narrow ridge, internal pit, sub-sea-level elevations, alternate diagonal, missing interior hole, downward face, **380° partial-overlap fan**, exact analytical `AREA_WEIGHTED_MEAN` invariance to collinear vertices, interior pit/peak grounding, **terrain peak piercing roof**, unclassified vs metadata-tagged DTM suitability.
4. **Ingestion & Fusion**: imperial `"120 ft"` / `"40'6\""`, ambiguous `"10;20"`, fragmented reversed-way multipolygon, `type=building` relation with protruding part, **incomplete relation fallback to outline**, mixed `building`+`building:part` tags, 1:N & N:1 dedup, tombstone anti-resurrection, **low-trust anomaly enrichment rejection & separate height-origin provenance**, zero/single/sparse donor adaptive CV.
5. **CRS & Config**: northern/southern UTM, zone crossing, antimeridian fallback, polar rejection, **non-metric US-survey-foot `EPSG:2263` conversion to meters & `EPSG:4326` rejection**, bad raw-UTM origin ULP failure, strict YAML boolean validation (`"false"` rejected), wired `pit_repair` & `regional_experimental` YAML execution.
6. **Lockfile, Fetch & Regional**: SHA256/existence/AOI/completeness/conflict/zero-input lockfile checks, strict HTTP `206` & `Content-Range` Range-reader validation, empty-ocean coastal belt, partial boundary tiles, rotated 45° slab directional widths, **full `MultiPolygon` conservation**, **trailing unreferenced retained-STL triangle detection**.
7. **Corruption & Audit Integrity**: reversed face, truncated STL, NaN vertex, duplicate face, bad stored normal, reordered catalog hashes, **`NaN` expected volume & malformed planar JSON**, invalid role sidecar, deleted canonical files, **detached floating OBJ feature lines**, falsified `closed_fluid_domain: true` non-zero CLI exit.
