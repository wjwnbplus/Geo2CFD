# Geo2CFD (`v0.1.7`, Alpha)

Geo2CFD grew out of an urban CFD research project. It is a free, open-source tool that turns OSM or Overture buildings and flat or bare-earth terrain into closed building STL shells and a separate terrain surface. The priority is to catch silent errors in common urban studies. Extreme terrain and nonstandard data formats may require preprocessing or may be unsupported.

**Changes in v0.1.7** include individual part quarantine, footprint replacement after domain checks, air-gap protection during Z clustering, parent-independent height cross-validation, safer fetch paths and stricter verification of serialized geometry. Review the quarantine and height audits before using a scene in a study.

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Geometry Contract: embedded_solids](https://img.shields.io/badge/Geometry%20Contract-embedded__solids-0ea5e9.svg)](GEOMETRY_CONTRACTS.md)

---

## What Geo2CFD Does (and Its Practical Boundaries)

Geo2CFD takes open building footprints and terrain rasters and builds quantized, topologically verified **2.5D single-shell stepped building solids** (`embedded_solids`) paired with an open piecewise-linear terrain surface, above-ground feature edges, and machine-verifiable audit files. It is designed to work reliably across **typical mid-latitude urban neighborhoods and cities** rather than claiming universal global certification on every extreme terrain or geodetic datum.

Core capabilities:

1. **Quantized 2.5D Single-Shell Stepped Manifolds** — Reconstructs courtyards, overlapping podiums, stepped towers, and elevated `min_height` soffits/skybridges via a **single unified vertical-interval classifier** (`classify_declared_interval`, `normalize_declared_min_height`, and `resolve_member_vertical_interval` in `policies/repair.py`, sharing `VERTICAL_TOL_M = 1e-9` so exact `0.5 m` elevated slabs such as `[1.8, 2.3]`, `[3.6, 4.1]`, and `[7.7, 8.2] m` survive IEEE 754 float subtraction rounding) across OSM, Overture, height fusion, and extrusion. Explicitly decouples ground minimum height (`3.0 m`), valid low elevated intervals (e.g. `[2.4, 2.9] m`, never discarded or donor-inflated), thin elevated soffits (`< 0.5 m`, quarantined in `urban_explicit` rather than grounded), and invalid/inverted intervals (`top <= bottom`, non-positive `height`, or negative `min_height`, quarantined directly via `INVALID_INTERVAL` / `INVALID_NUMERIC`) on a `1/64 m` local Cartesian grid using GEOS Constrained Delaunay Triangulation (CDT, `shapely>=2.1.0`), role-segregated Z-clustering, 3D exterior-air cavity sealing (with regional `allow_enclosed_void_fill` unified with an above-ground 3D exterior-air BFS so exterior-reachable elevated courtyards and open-doorway collars are never filled), and folded-hairpin edge guards. Self-intersecting footprints (e.g. bowtie ways) preserve all valid polygon lobes instead of silently discarding halves; footprint drift auditing accounts quantitatively for authorized repair areas; `tall_height_supported` tracks strictly the members winning the actual highest exposed roof (ignoring lower buried roofs); and ghost-skirt suppression applies only to low-trust members that actually competed on a shared face with a higher-trust member.
2. **Non-Destructive OSM & Overture Ingestion, Source-Directional Tombstones & 3D Fusion** — Overpass tile merging preserves tags and heights across reordered skeleton and full `out body` records; `out geom` ways carrying both `nodes` and complete inline `geometry` fall back cleanly to inline coordinates when separate node elements are absent (while failing closed on `None` or truncated geometries); zero coordinates (`0.0` lat/lon) are handled cleanly; and single-outer multipolygons inherit unambiguous height tags into `source_lineage`. Underground tombstones follow a **source-directional, symmetric identity-first policy** (`SourceTrustPolicy.tombstone_decision` intersecting full `osm_candidate_keys` sets order-independently) that blocks duplicate-ID Overture / unattributed ML resurrection while preserving distinct-ID above-ground OSM buildings and elevated structures sitting over underground garages. Cross-source deduplication and face arbitration share `classify_vertical_relation` (3D vertical competition across all multi-component records), apply the configured `FloorHeightModel`, preserve terminal primary vertical evidence (`TOO_LOW_GROUNDED`, `TOO_THIN_ELEVATED`, `INVALID_INTERVAL`, `INVALID_NUMERIC`) as immutable against secondary height/level enrichment, track `levels_origin_source` and trust rank symmetrically for enriched `levels`, and perform **deferred, trust-rank-gated parent-outline replacement** (`suppress_outlines_covered_by_parts`) after height fusion so invalid/quarantined or lower-trust parts never delete valid parent outlines (restoring deferred OSM `type=building` outlines automatically when zero deliverable parts survive). Overture GeoParquet ingestion recursively sanitizes Arrow timestamps/dates/non-finite floats in `sources`, and STAC discovery enforces **exact** `building` vs `building_part` collection matching, handles both 4-element and 6-element (3D) STAC bboxes, validates Parquet assets, and emits typed 0-row lockfile entries on empty AOIs.
3. **Terrain-Consistent Grounding, Unified Datum Offsets & DSM Guardrails** — Supports `flat` (idealized default), `dtm` (user-supplied bare-earth GeoTIFF with `metadata_supported_dtm` vs `user_declared_dtm` provenance grades), and guarded `dsm` (Copernicus GLO-30 / surface models blocked for explicit buildings unless `experimental_dsm_override: true` is declared; contradictory `experimental_dsm_override: true` on `dtm`/`flat` is rejected upfront). Both `flat` and raster terrain modes apply the identical `z_local = z_world - vertical_offset_m` transform in `float64` before `float32` export, while FABDEM sea-level classification evaluates on `float64` world elevations prior to offset subtraction (avoiding `float32` round-trip drift) and opt-in pit repair evaluates thresholds in world coordinates (with empty-rim protection). Raster ingestion honors GeoTIFF internal validity masks (`dataset_mask` / masked reads), GDAL band `scale`/`offset`, explicit nodata, and elevation unit conversions in strict GDAL order. Water-mask rasterization preserves out-of-coverage pixels as `UNKNOWN` after polygon overlay, and coastal belts use exact Euclidean distance (`distance_transform_edt * res_m`). Non-constant-land terrain writes a `terrain.water_state.uint8` sidecar so `verify` can independently recompute `terrain.content_sha256`.
4. **Independent Byte-Level, Geometric & Audit Verification (`geo2cfd verify`)** — `src/geo2cfd/verify/` has zero runtime imports from production geometry, terrain, fusion, or regional modules (enforced by AST tests). Every verification stage (including `manifest_semantic_counts`, `regional_manifest.json` root-object/hash validation, and regional bounds/clearance parsing) executes under a structured exception boundary (converting corrupted STL/Parquet/JSON/OBJ files into deterministic `FAIL` reports serialized with strict RFC 8259 `allow_nan=False`). Verifies path-traversal/symlink-safe `manifest.artifacts_sha256`, `bundle_kind` consistency, terrain `stl_sha256` & independently reconstructed `content_sha256`, domain-vs-terrain XY bounds, cross-file `source_integrity` / `quarantine_audit.json` / `fusion_and_height_audit.json` (including `ingest_stats.osm.incomplete_relations_total` and `incomplete_relations_in_domain`) consistency, `buildings_catalog.parquet` metadata (`signed_volume_m3`, `z_bot_m`, `z_top_m`, `has_elevated_soffit`, bounded-set `tall_height_supported` consistency, triangle quality stats, strict non-overlapping `planar_evidence_json` volume/area sums, and fast quantized directed-edge + Shapely fallback `footprint_wkb` projection checks), `building_members.parquet` & `geometry_changes.parquet` WKB area consistency, $O(N_{\mathrm{tri}})$ vectorized per-shell signed volume, 3D self-intersection + generalized winding-number nested shells, exact interior grounding & roof clearance, sharp-edge feature attachment, and 23-column (19 core + 4 extended) `z0_residual_tiles.parquet` verification with independent Macdonald (1998) roughness recomputation, byte-exact retained roles, and hard triangle budget enforcement. Note: `verify` proves internal consistency of the delivered geometry and checked metadata rather than independently re-deriving upstream multi-source suppression/enrichment decisions from raw inputs. Exits non-zero whenever `overall_acceptance != PASS`.
5. **Strict Config, Hybrid Lockfile Enforcement & Safe Staged Outputs** — Project YAML configs reject unknown keys, invalid enums, out-of-range/non-finite numeric values (including regional protection anchors), contradictory `experimental_dsm_override: true` on non-DSM modes, and non-native boolean strings. `geo2cfd fetch` automatically pins both remote sources and explicit local inputs into `inputs.lock.json`. When `inputs.lock.json` is present or declared, `geo2cfd build --offline` verifies the required top-level `aoi_lonlat`, per-entry `aoi_lonlat` (when present), `completeness.status == "complete"`, and 64-hex SHA256 digests (explicit local inputs remain permitted without a lockfile; offline builds validate pinned file bytes and AOI rather than re-checking current YAML remote-fetch release/endpoint parameters against historical fetch queries). Builds producing 0 valid building groups / 0 triangles abort with `EmptyBuildError` before touching existing outputs (`--allow-empty-build` for diagnostics). Outputs commit via **staged rename-with-backup rollback**, and ASCII STL export refuses in-place overwrite and truncated binary inputs.

### Practical Scope & Limitations (`v0.1.7`)
- **2.5D Representation**: Models flat-roofed stepped buildings, courtyards, and horizontal soffits/skybridges; does not represent pitched roofs or arbitrary free-form curved architecture.
- **Terrain and coordinates**. Leave the optional FABDEM water heuristic off on flat plains, airports and engineered platforms. Low relief can mimic inland water. Use vetted water polygons where available. Only the low-level CRS API supports crossing 180 degrees longitude. YAML projects require a single ordered longitude interval.
- **Roof clearance**. The default `roof_pierce_tol_m = 0.05 m` also applies to `shenzhen-v31`. Physical roof penetration above 0.0001 m is counted separately. Only penetration exceeding the engineering tolerance fails the roof check, except under an explicit DSM override.
- **Topology vs. Surface Triangle Quality**: Passing `verify --full` verifies topological closure, zero self-intersections, grounding, source relation completeness, and byte integrity. Real-world OSM/Overture footprints can still yield thin sliver triangles (`AR > 200` or `min_angle < 1°`), which are transparently reported below and can be hard-gated with `geo2cfd verify --profile strict-quality`.
- **No Built-in Solver Certification**: `solver_acceptance` defaults to `NOT_APPLICABLE`; downstream volume meshing (`snappyHexMesh`, Surface Wrapper, Fluent FTM) and CFD validation remain external steps.
- **Scale & OSM Input Formats**: Exhaustive self-intersection checking defaults to `1,000,000` triangles (larger domains report `SKIPPED` / `INCONCLUSIVE` rather than a false `PASS`). Local OSM JSON (Overpass format) and Overture GeoParquet are supported; direct `.osm.pbf` ingestion is not implemented yet.

---

## Workflow & Canonical Output Bundle

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> local cache + inputs.lock.json
        ↓
geo2cfd build project.yaml --offline  # Deterministic local build (zero network; strict lockfile + staged rollback commit)
        ↓
geo2cfd verify output/ --full         # Independent verification (overall_acceptance + 5 orthogonal assessments)
        ↓
geo2cfd export output/ --format ascii-stl   # Optional compatibility export (9-digit named solids)
```

Every `geo2cfd build` writes (all hashed inside `manifest.json`):

```text
output/
├── buildings.stl                 # Closed, outward-oriented, 0-self-intersection binary STL
├── buildings.roles.uint8         # Mandatory triangle semantic role sidecar (0=bottom, 1=facade, 2=roof, 3=soffit)
├── buildings_catalog.parquet     # Per-group STL byte spans, SHA256, volumes, planar evidence, footprint drift metrics
├── building_members.parquet      # Per-member provenance (parent_id, height_origin_source, tier, lineage)
├── geometry_changes.parquet      # Repair ledger (clamps, clips, hole drops, cavity fills, cleanup deltas)
├── terrain.stl                   # Open upward-oriented piecewise-linear terrain surface (1 simple boundary loop)
├── buildings_above.obj           # Above-ground sharp feature lines attached to delivered buildings.stl edges
├── underground_audit.json        # Three-state underground filter & tombstone suppression evidence
├── fusion_and_height_audit.json  # CRS preflight, dedup, rejected anomalies, contests, height tiers & CV report
├── quarantine_audit.json         # Quarantined groups/records & incomplete-relation audit
├── attribution_report.json       # Upstream data licenses, required attribution & verified input SHA256s
├── regional_experimental/        # Optional (when enabled in YAML); includes regional_manifest.json & retained STL
└── manifest.json                 # embedded_solids contract, CRS, source_integrity, artifacts_sha256
```

See [GEOMETRY_CONTRACTS.md](GEOMETRY_CONTRACTS.md) for the `embedded_solids` contract and downstream mesher workflow guidance.

---

## Installation

Requires **Python 3.10–3.12** and **`shapely>=2.1.0`** (tested in CI on Ubuntu and Windows).

```bash
# Core installation
pip install -e .

# Recommended full installation (adds rasterio/pyogrio/pandas, remote fetchers, trimesh cross-check, matplotlib)
pip install -e ".[io,fetch,validation,viz]"

# Development and tests
pip install -e ".[dev]"
pytest -v
```

---

## Quickstart

### A. Zero-Network MIT Offline Quickstart (Included in Repo & CI)

Run immediately after cloning — no internet access or external data required:

```bash
geo2cfd build examples/synthetic_quickstart/project.yaml --offline
geo2cfd verify examples/synthetic_quickstart/output --full --check-trimesh
geo2cfd verify examples/synthetic_quickstart/output --profile strict-quality
```

### B. Live Open-Geodata Showcase Workflow

```bash
# 1. Fetch live OSM buildings for Shenzhen Futian CBD into local cache + inputs.lock.json
geo2cfd fetch examples/futian_cbd_public/project.yaml

# 2. Build offline with strict lockfile SHA256/AOI verification
geo2cfd build examples/futian_cbd_public/project.yaml --offline

# 3. Independently verify every required artifact, hash, shell, grounding overlap, and feature edge
geo2cfd verify examples/futian_cbd_public/output --full --check-trimesh

# 4. (Optional) Export 9-significant-digit named ASCII STL split by semantic role
geo2cfd export examples/futian_cbd_public/output --format ascii-stl
```

---

## Real-World Showcases (`v0.1.7`)

All four showcases below were built and verified end-to-end offline via [`scripts/run_showcases.py --offline`](scripts/run_showcases.py) using their cached snapshots. Full independent JSON verification reports and summaries are archived in [`docs/showcases/`](docs/showcases/). Raw ODbL/Copernicus caches and derived STLs are excluded from Git per [DATA_LICENSES.md](DATA_LICENSES.md).

### Summary & Verification Status

| Showcase | Recipe | Profile / Terrain | Groups Built | Triangles | `overall_acceptance` | `geometry_validity` | `terrain_suitability` |
|---|---|---|---:|---:|:---:|:---:|:---:|
| **1. Shenzhen Futian CBD** *(public OSM)* | [`examples/futian_cbd_public/project.yaml`](examples/futian_cbd_public/project.yaml) | `urban_explicit` / `flat` | 47 | 6,616 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **2. New York Manhattan Midtown** | [`examples/manhattan_midtown/project.yaml`](examples/manhattan_midtown/project.yaml) | `regional` / `flat` | 77 | 35,772 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **3. Hong Kong Central–Admiralty** | [`examples/hongkong_central_admiralty/project.yaml`](examples/hongkong_central_admiralty/project.yaml) | `regional` / `dsm` *(GLO-30 override)* | 203 | 43,480 | **PASS** | **PASS** | **INCONCLUSIVE** (`unvalidated`) |
| **4. 15 km Regional Experimental** *(Overture S3)* | [`examples/regional_15km_experimental/project.yaml`](examples/regional_15km_experimental/project.yaml) | `regional` / `flat` + YAML thinning | 26,375 *(7,464 retained)* | 511,070 *(164,018 retained)* | **PASS** | **PASS** *(0 SI, 0 nested)* | **PASS** (`flat_idealized`) |

### Transparent Quality, Quarantine & Roof-Clearance Disclosure

Passing `verify --full` verifies topological closure, zero self-intersections, grounding, footprint projection fidelity, first-vertical-moment consistency, and cross-file metadata/audit consistency — **not** elimination of sliver triangles, quarantined complex/invalid upstream footprints, or independent re-derivation of upstream fusion choices. Below are the exact unedited quality, quarantine, and roof-clearance diagnostics recorded in `docs/showcases/*_summary.json` (compared with `v0.1.6`, `v0.1.7`'s AOI/clip-aware part-replacement check rescues 1 boundary outline in Futian, 8 in Manhattan, and 1 in Hong Kong with 0 unintended member removals; and its `TOO_LOW_GROUNDED`-before-`levels` precedence quarantines 2 additional Overture low-height buildings with conflicting `levels=1.0` in Showcase 4 — `2.5 m` and `2.0 m`, `250.2 m²` total — alongside the previously quarantined 1 inverted OSM part in Manhattan and 4 `< 3 m` grounded kiosks + 1 zero-thickness `building:levels=2, building:min_level=2` bridge roof `osm:way/1452637593` in Hong Kong's halo; none of the four real-world showcases currently pass `--profile strict-quality` without further upstream geometry smoothing):

| Showcase | Quarantined Groups | Quarantined Area / Max H | Quality Violations (`AR>200` or `∠<1°`) | Max AR | Min Angle | Min Edge | Terrain-Piercing Roof Tris (`>0.05 m`) / Affected Tri Area / Worst Pierce |
|---|---:|---|---:|---:|---:|---:|---|
| `futian_cbd_public` | 1 | 6,773.6 m² / 38.0 m | 75 (1.13%) | 1,256.8 | 0.0463° | 88.4 mm | 0 / 0.0 m² / 0.00 m |
| `manhattan_midtown` | 3 | 19,247.4 m² / 156.0 m | 1,101 (3.08%) | 12,275.4 | 0.0048° | 9.38 mm | 0 / 0.0 m² / 0.00 m |
| `hongkong_central_admiralty` | 5 | 1,295.5 m² / 1.25 m | 2,251 (5.18%) | 55,366.6 | 0.0010° | 0.54 mm | **93 / 4,370.1 m² / 17.21 m** *(94 physical `>0.0001 m`)* |
| `regional_15km_experimental` | 45 | 26,888.8 m² / 46.4 m | 4,221 (0.83%) | 9,190.3 | 0.0062° | 4.55 mm | 0 / 0.0 m² / 0.00 m |

> **Note on Showcase 3 Roof-Clearance Metric**: On steep Hong Kong Central–Admiralty terrain with Copernicus GLO-30 DSM, **93 roof triangles** exceed the `0.05 m` engineering tolerance (total area of those affected roof triangles: **`4,370.1 m²`**, which is an upper bound on the actual clipped intersection area; worst terrain-above-roof pierce: **`17.21 m`**), while **94 roof triangles** show physical penetration `> 0.0001 m` (1 additional triangle lies within the `(0.0001, 0.05] m` tolerance band). Multiple factors—including DSM elevation of nearby structures/canopy, steep local slope, ground-reference choice, and OSM height uncertainty—can contribute to these overlaps without a bare-earth DTM control. For this reason, Geo2CFD blocks DSM + explicit buildings by default and marks explicit DSM overrides `terrain_suitability: INCONCLUSIVE`.

> **Historical Shenzhen Reference Recipes**: Separate reference configurations for the historical Shenzhen Futian v3.1 epoch ([`examples/shenzhen_v31_historical/futian_historical_v31.yaml`](examples/shenzhen_v31_historical/futian_historical_v31.yaml)) and the 90 km × 52 km metropolitan domain ([`examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml`](examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml), including all 7 protection anchors) are provided with explicit input and licensing disclosures. Historical baseline hashes are archived in [`baselines/shenzhen_v3_1_reference.json`](baselines/shenzhen_v3_1_reference.json).

### Showcase Visuals

![Showcase 1 — Shenzhen Futian CBD](docs/showcases/futian_cbd_public_render.png)

![Showcase 2 — New York Manhattan Midtown](docs/showcases/manhattan_midtown_render.png)

![Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)](docs/showcases/hongkong_central_admiralty_render.png)

![Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0](docs/showcases/regional_15km_experimental_render.png)

> **Experimental Regional Module Notice**: The regional thinning and residual Macdonald ($z_0$) module provides **residual-only morphological roughness with explicit/removed building inventory separation** (`B_full == B_explicit ⊔ B_removed`, full `MultiPolygon` preservation across all 4,032 tiles with Voronoi-cell area-weighted water integration, conserved removed footprint area `3,945,417.247 m²`, approximate effective above-ground volume `37,425,434.492 m³`, meridian convergence `-1.0406°`). Showcase 4's regional parameters are declared directly in `examples/regional_15km_experimental/project.yaml`, and `geo2cfd verify --full` verifies `regional_experimental/` directly (`regional_disjoint_inventory: PASS`, including 23-column (19 core + 4 extended) `z0_residual_tiles.parquet` schema, Macdonald recomputation, and area-conservation checks). Aerodynamic drag equivalence to full explicit urban CFD simulations is **not** claimed.

---

## Observed Offline Timings (`v0.1.7`)

Recorded directly from `docs/showcases/*_summary.json` on Windows 11 / Python 3.12.7 / Shapely 2.1.2 (including integrated regional thinning on Showcase 4, vectorized $O(N_{\mathrm{tri}})$ per-shell signed volume, nested-shell containment, full 26,375-group `footprint_wkb` directed-edge checks, 4,032-tile independent Macdonald roughness recomputation, full-segment sharp-edge feature verification, Parquet provenance & WKB area checks, and trimesh cross-checks on Showcases 1–3; prior isolated-subprocess RSS measurements are archived in [`docs/showcases/benchmarks_v0_1_1.json`](docs/showcases/benchmarks_v0_1_1.json)):

| Showcase | Triangles | Build Time | `verify --full` Time |
|---|---:|---:|---:|
| `futian_cbd_public` | 6,616 | 0.76 s | 1.27 s *(+trimesh)* |
| `manhattan_midtown` | 35,772 | 5.54 s | 2.87 s *(+trimesh)* |
| `hongkong_central_admiralty` | 43,480 | 4.07 s | 3.93 s *(+trimesh)* |
| `regional_15km_experimental` | 511,070 *(164,018 retained)* | 68.85 s *(incl. thinning)* | 58.72 s *(incl. 511k SI + 26k footprints + regional Macdonald verify)* |

---

## Scope & Roadmap (`v0.1.7` vs. `v0.2+`)

| Capability | `v0.1.7` Status |
|---|---|
| `embedded_solids` watertight stepped building shells + open terrain + fidelity drift guards | **Alpha** |
| Flat terrain & user-supplied GeoTIFF DTM (`metadata_supported_dtm` vs `user_declared_dtm`) + water-mask GeoJSON wiring | **Alpha** |
| Copernicus GLO-30 COG DSM download + strict `AND` boolean override guardrail | **Guarded** (`suitability=unvalidated`) |
| Full OSM object graph (non-destructive skeleton merge, partial-relation audit) + imperial/ambiguous heights | **Alpha** |
| Overture Maps STAC/HTTP-206 Range `building` & `building_part` fetcher + strict release pinning | **Alpha** |
| Independent `verify --quick / --full / --profile` (0 production imports, complete hash/Parquet/regional/sharp-edge checks) | **Alpha** |
| Regional thinning (YAML-driven, fail-closed hard budget) + residual-only Macdonald $z_0$ + named ASCII STL + opt-in pit repair | **Experimental / Opt-in** |
| Direct `.osm.pbf` ingestion, automated DSM building stripping, closed `terrain_enclosure`, `conformal_fluid_boundary`, VTP & `.eMesh` exporters, tiled `>1M`-triangle SI verification, downstream OpenFOAM acceptance suite | **Deferred to `v0.2+`** |

---

## Documentation, Licensing & Citation

- **Geometry Contracts & Mesher Compatibility**: [GEOMETRY_CONTRACTS.md](GEOMETRY_CONTRACTS.md)
- **Independent Verification & Adversarial Suite**: [VALIDATION.md](VALIDATION.md)
- **Offline Reproducibility & MIT Quickstart**: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- **Data Licenses & Attribution Boundaries**: [DATA_LICENSES.md](DATA_LICENSES.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- **Code License**: MIT License ([LICENSE](LICENSE)) — *applies to Geo2CFD code and original synthetic fixtures only; derived geospatial catalogs retain upstream dataset obligations.*
- **Citation**: See [CITATION.cff](CITATION.cff).
