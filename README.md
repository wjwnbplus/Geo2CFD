# Geo2CFD (`v0.1.4`, Alpha)

> **Geo2CFD — Open geodata to verified watertight building shells and terrain-aware STL geometry.**
>
> A practical, solver-independent Python tool and CLI that converts OpenStreetMap, Overture Maps, and flat/DTM terrain data into topologically verified `STL` meshes for urban CFD workflows *(Alpha)*.

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Geometry Contract: embedded_solids](https://img.shields.io/badge/Geometry%20Contract-embedded__solids-0ea5e9.svg)](GEOMETRY_CONTRACTS.md)

---

## What Geo2CFD Does (and Its Practical Boundaries)

Geo2CFD takes open building footprints and terrain rasters and builds quantized, topologically verified **2.5D single-shell stepped building solids** (`embedded_solids`) paired with an open piecewise-linear terrain surface, above-ground feature edges, and machine-verifiable audit files. It is designed to work reliably across **typical mid-latitude urban neighborhoods and cities** rather than claiming universal global certification on every extreme terrain or geodetic datum.

Core capabilities:

1. **Quantized 2.5D Single-Shell Stepped Manifolds** — Reconstructs courtyards, overlapping podiums, stepped towers, and elevated `min_height` soffits/skybridges via a **single unified vertical-interval policy** (`policies/repair.py`) shared across OSM, Overture, height fusion, and extrusion (preserving exact slab thickness down to `0.5 m` across both isolated-prism and stepped-shell paths, while quarantining `< 0.5 m` elevated soffits in `urban_explicit` rather than grounding them into solid walls) on a `1/64 m` local Cartesian grid using GEOS Constrained Delaunay Triangulation (CDT, `shapely>=2.1.0`), role-segregated Z-clustering, 3D exterior-air cavity sealing, and folded-hairpin edge guards. Ring cleanup preserves narrow legitimate concave notches and checks end-to-end area and symmetric-difference drift against raw input footprints (failing closed to quarantine instead of silently filling geometry).
2. **Non-Destructive OSM & Overture Ingestion & 3D Vertical-Aware Fusion** — Overpass tile merging preserves tags and heights when same-version or newer skeleton records (`out skel qt`) follow full `out body` records. Redundant same-role building tags on `outer` ways of validly reconstructed `type=multipolygon` relations are superseded so courtyard holes are preserved. Cross-source deduplication and post-planar-partition face arbitration jointly check horizontal overlap and **3D vertical interval overlap**, preserving vertically separated structures (e.g., an elevated skybridge above a ground podium) while retaining full height-donor lineage in `source_lineage_json` and `attribution_report.json`. Partial missing-part OSM `type=building` relations fall back to the intact parent outline (dropping partial stacks), missing-outline relations (with or without parts) and incomplete `type=multipolygon` relations are flagged in `source_relation_integrity`, and malformed ways / degenerate inner rings / tiny clip slivers are counted in audit reports. Explicit Overture release pinning matches the STAC catalog by exact title or URL path segment and fails closed if absent.
3. **Terrain-Consistent Grounding, GDAL Raster Validity & DSM Guardrails** — Supports `flat` (idealized default), `dtm` (user-supplied bare-earth GeoTIFF with `metadata_supported_dtm` vs `user_declared_dtm` provenance grades), and guarded `dsm` (Copernicus GLO-30 / surface models blocked for explicit buildings unless `experimental_dsm_override: true` is declared). Raster ingestion honors GeoTIFF internal validity masks (`dataset_mask` / masked reads), GDAL band `scale`/`offset`, explicit nodata, and elevation unit conversions in strict GDAL order while logging valid-pixel coverage. Uses analytical piecewise-linear integration for `area_weighted_mean` ground reference elevations, optional GeoJSON/FABDEM water-mask wiring, and converts non-metric projected CRSs (e.g., `EPSG:2263` US survey feet) cleanly to meters while rejecting geographic CRSs (`EPSG:4326`).
4. **Independent Byte-Level Verification (`geo2cfd verify`)** — `src/geo2cfd/verify/` has zero runtime imports from production geometry, terrain, fusion, or regional modules (enforced by AST tests). Verifies non-empty presence, JSON root-type validity (`pipeline_audit_json_validity`), and **complete** `manifest.artifacts_sha256` coverage of every required canonical artifact (including pipeline audit JSONs and `regional_experimental/` outputs, driven by a declarative 13-column `z0_residual_tiles.parquet` specification checking types/ranges/uniqueness and both removed-area and effective removed-volume conservation, plus 0-retained support), declarative manifest schema & terrain mode/suitability consistency (rejecting contradictory flags, empty `domain`, non-object sections, booleans, or `"NaN"` strings), `building_members.parquet` and `geometry_changes.parquet` schemas/foreign keys (against `catalog ∪ quarantine_audit.json`), `source_relation_integrity`, binary STL framing, **$O(N_{\mathrm{tri}})$ vectorized per-connected-shell signed volume**, circular vertex-link pinches, 3D triangle self-intersection plus generalized winding-number nested-shell containment (`nested_shell_pairs`, exhaustive up to `max_self_intersection_tris=1,000,000`), 2D SAT terrain XY single-valuedness, interior bottom/soffit grounding and roof-vs-terrain clearance (requiring **both** `mode == "dsm"` **and** explicit boolean `experimental_dsm_override: true` to tolerate roof piercing), and piecewise-linear above-ground feature clearance with **full-segment sharp-edge attachment** and duplicate/degenerate rejection. Exits non-zero whenever `overall_acceptance != PASS`.
5. **Strict Config, Hybrid Lockfile Enforcement & Safe Staged Outputs** — Project YAML configs reject unknown keys, invalid enums, out-of-range/non-finite numeric values (including regional protection anchors), and non-native boolean strings. `geo2cfd fetch` automatically pins both remote sources and explicit local inputs (such as a local DTM or water GeoJSON) into `inputs.lock.json`, and `geo2cfd build --offline` strictly verifies lockfile `aoi_lonlat` (within `1e-6` deg), `completeness.status == "complete"`, and 64-hex SHA256 digests. Builds producing 0 valid building groups / 0 triangles abort with `EmptyBuildError` before touching existing outputs (pass `--allow-empty-build` for diagnostic inspection). Outputs are assembled in a staging directory and committed via **staged rename-with-backup rollback** (preventing mixed stale files and preserving previous outputs on rename failure), refusing symlinks, filesystem roots, project/cwd/input/VCS directories or their ancestors, and any existing non-empty directory lacking `.geo2cfd_output_dir` or an `embedded_solids` `manifest.json`.

### Practical Scope & Limitations (`v0.1.4`)
- **2.5D Representation**: Models flat-roofed stepped buildings, courtyards, and horizontal soffits/skybridges; does not represent pitched roofs or arbitrary free-form curved architecture.
- **Typical Terrain Coverage**: Intended for typical urban areas on flat ground or local projected bare-earth DTMs (polar regions and full global vertical-datum transformations are outside current scope; steep alpine terrain or unvalidated DSMs require user review).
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

# Development & test suite (109 automated tests)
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

## Real-World Showcases (`v0.1.4`)

All four showcases below were built and verified end-to-end offline via [`scripts/run_showcases.py --offline`](scripts/run_showcases.py) using their cached snapshots (re-merged from cached Overpass tiles after fixing the `v0.1.1` skeleton-overwrite bug, restoring `+163` explicit heights / `+178` building-or-part records in Manhattan Midtown and `+86` explicit heights / `+153` building-or-part records in Hong Kong Central–Admiralty). Full independent JSON verification reports and summaries are archived in [`docs/showcases/`](docs/showcases/). Raw ODbL/Copernicus caches and derived STLs are excluded from Git per [DATA_LICENSES.md](DATA_LICENSES.md).

### Summary & Verification Status

| Showcase | Recipe | Profile / Terrain | Groups Built | Triangles | `overall_acceptance` | `geometry_validity` | `terrain_suitability` |
|---|---|---|---:|---:|:---:|:---:|:---:|
| **1. Shenzhen Futian CBD** *(public OSM)* | [`examples/futian_cbd_public/project.yaml`](examples/futian_cbd_public/project.yaml) | `urban_explicit` / `flat` | 47 | 6,524 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **2. New York Manhattan Midtown** | [`examples/manhattan_midtown/project.yaml`](examples/manhattan_midtown/project.yaml) | `regional` / `flat` | 78 | 35,380 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **3. Hong Kong Central–Admiralty** | [`examples/hongkong_central_admiralty/project.yaml`](examples/hongkong_central_admiralty/project.yaml) | `regional` / `dsm` *(GLO-30 override)* | 204 | 43,478 | **PASS** | **PASS** | **INCONCLUSIVE** (`unvalidated`) |
| **4. 15 km Regional Experimental** *(Overture S3)* | [`examples/regional_15km_experimental/project.yaml`](examples/regional_15km_experimental/project.yaml) | `regional` / `flat` + YAML thinning | 26,377 *(7,470 retained)* | 509,672 *(164,052 retained)* | **PASS** | **PASS** *(0 SI, 0 nested)* | **PASS** (`flat_idealized`) |

### Transparent Quality, Quarantine & Roof-Clearance Disclosure

Passing `verify --full` verifies topological closure, zero self-intersections, and grounding — **not** elimination of sliver triangles or quarantined complex footprints. Below are the exact unedited quality, quarantine, and roof-clearance diagnostics recorded in `docs/showcases/*_summary.json` (none of the four real-world showcases currently pass `--profile strict-quality` without further upstream geometry smoothing):

| Showcase | Quarantined Groups | Quarantined Area / Max H | Quality Violations (`AR>200` or `∠<1°`) | Max AR | Min Angle | Min Edge | Terrain-Piercing Roof Tris / Affected Tri Area / Worst Pierce |
|---|---:|---|---:|---:|---:|---:|---|
| `futian_cbd_public` | 1 | 6,773.6 m² / 38.0 m | 71 (1.09%) | 1,256.8 | 0.0463° | 88.4 mm | 0 / 0.0 m² / 0.00 m |
| `manhattan_midtown` | 2 | 18,348.0 m² / 156.0 m | 968 (2.74%) | 12,275.4 | 0.0048° | 15.6 mm | 0 / 0.0 m² / 0.00 m |
| `hongkong_central_admiralty` | 0 | 0.0 m² / 0.0 m | 2,241 (5.15%) | 55,366.6 | 0.0010° | 0.54 mm | **93 / 4,370.1 m² / 17.21 m** *(total area of affected triangles)* |
| `regional_15km_experimental` | 43 | 26,638.6 m² / 46.4 m | 4,154 (0.82%) | 9,190.3 | 0.0062° | 4.17 mm | 0 / 0.0 m² / 0.00 m |

> **Note on Showcase 3 Roof-Clearance Metric**: On steep Hong Kong Central–Admiralty terrain with Copernicus GLO-30 DSM, **93 roof triangles** intersect the terrain surface (total area of those affected roof triangles: **`4,370.1 m²`**, which is an upper bound on the actual clipped intersection area; worst terrain-above-roof pierce: **`17.21 m`**). Multiple factors—including DSM elevation of nearby structures/canopy, steep local slope, ground-reference choice, and OSM height uncertainty—can contribute to these overlaps without a bare-earth DTM control. For this reason, Geo2CFD blocks DSM + explicit buildings by default and marks explicit DSM overrides `terrain_suitability: INCONCLUSIVE`.

> **Historical Shenzhen Reference Recipes**: Separate reference configurations for the historical Shenzhen Futian v3.1 epoch ([`examples/shenzhen_v31_historical/futian_historical_v31.yaml`](examples/shenzhen_v31_historical/futian_historical_v31.yaml)) and the 90 km × 52 km metropolitan domain ([`examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml`](examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml), including all 7 protection anchors) are provided with explicit input and licensing disclosures. Historical baseline hashes are archived in [`baselines/shenzhen_v3_1_reference.json`](baselines/shenzhen_v3_1_reference.json).

### Showcase Visuals

![Showcase 1 — Shenzhen Futian CBD](docs/showcases/futian_cbd_public_render.png)

![Showcase 2 — New York Manhattan Midtown](docs/showcases/manhattan_midtown_render.png)

![Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)](docs/showcases/hongkong_central_admiralty_render.png)

![Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0](docs/showcases/regional_15km_experimental_render.png)

> **Experimental Regional Module Notice**: The regional thinning and residual Macdonald ($z_0$) module provides **residual-only morphological roughness with explicit/removed building inventory separation** (`B_full == B_explicit ⊔ B_removed`, full `MultiPolygon` preservation across all 4,032 tiles with Voronoi-cell area-weighted water integration, conserved removed footprint area `3,942,337.867 m²`, approximate effective above-ground volume `37,054,093.857 m³`, meridian convergence `-1.0406°`). Showcase 4's regional parameters are declared directly in `examples/regional_15km_experimental/project.yaml`, and `geo2cfd verify --full` verifies `regional_experimental/` directly (`regional_disjoint_inventory: PASS`, including 13-column `z0_residual_tiles.parquet` schema and area-conservation checks). Aerodynamic drag equivalence to full explicit urban CFD simulations is **not** claimed.

---

## Observed Offline Timings (`v0.1.4`)

Recorded directly from `docs/showcases/*_summary.json` on Windows 11 / Python 3.12.7 / Shapely 2.1.2 (including integrated regional thinning on Showcase 4, vectorized $O(N_{\mathrm{tri}})$ per-shell signed volume, nested-shell containment, full-segment sharp-edge feature verification, Parquet provenance checks, and trimesh cross-checks on Showcases 1–3; prior isolated-subprocess RSS measurements are archived in [`docs/showcases/benchmarks_v0_1_1.json`](docs/showcases/benchmarks_v0_1_1.json)):

| Showcase | Triangles | Build Time | `verify --full` Time |
|---|---:|---:|---:|
| `futian_cbd_public` | 6,524 | 0.67 s | 1.13 s *(+trimesh)* |
| `manhattan_midtown` | 35,380 | 5.15 s | 2.92 s *(+trimesh)* |
| `hongkong_central_admiralty` | 43,478 | 3.52 s | 4.00 s *(+trimesh)* |
| `regional_15km_experimental` | 509,672 *(164,052 retained)* | 71.51 s *(incl. thinning)* | 48.88 s *(incl. 509k SI + regional verify)* |

---

## Scope & Roadmap (`v0.1.4` vs. `v0.2+`)

| Capability | `v0.1.4` Status |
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
- **Independent Verification & 109-Test Adversarial Suite**: [VALIDATION.md](VALIDATION.md)
- **Offline Reproducibility & MIT Quickstart**: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- **Data Licenses & Attribution Boundaries**: [DATA_LICENSES.md](DATA_LICENSES.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- **Code License**: MIT License ([LICENSE](LICENSE)) — *applies to Geo2CFD code and original synthetic fixtures only; derived geospatial catalogs retain upstream dataset obligations.*
- **Citation**: See [CITATION.cff](CITATION.cff).
