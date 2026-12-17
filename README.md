# Geo2CFD (`v0.1.1`, Alpha)

> **Geo2CFD — Open geodata to verified watertight building shells and terrain-aware CFD geometry.**
>
> Reproducible, solver-independent urban geometry preprocessing from neighborhood to regional scales *(Alpha research software)*.

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Geometry Contract: embedded_solids](https://img.shields.io/badge/Geometry%20Contract-embedded__solids-0ea5e9.svg)](GEOMETRY_CONTRACTS.md)

---

## What Geo2CFD Does (and Its Current Boundaries)

Geo2CFD transforms open geospatial building footprints and terrain data into quantized, topologically verified **2.5D single-shell stepped building solids** (`embedded_solids`) paired with an open piecewise-linear terrain surface, above-ground feature edges, and machine-verifiable audit artifacts.

Core technical capabilities:

1. **Quantized 2.5D Single-Shell Stepped Manifolds** — Reconstructs courtyards, overlapping podiums, stepped towers, and elevated `min_height` soffits/skybridges on a `1/64 m` local Cartesian grid using GEOS Constrained Delaunay Triangulation (CDT, `shapely>=2.1.0`), role-segregated Z-clustering, 3D exterior-air cavity sealing, and folded-hairpin edge guards.
2. **Terrain-Consistent Grounding & DSM Guardrails** — Distinguishes `flat` (idealized default), `dtm` (local bare-earth GeoTIFF with `metadata_supported_dtm` vs `user_declared_dtm` provenance grades), and guarded `dsm` (Copernicus GLO-30 / surface models blocked for explicit buildings unless `experimental_dsm_override: true` is declared). Uses analytical piecewise-linear integration for `area_weighted_mean` ground reference elevations and converts non-metric projected CRSs (e.g., `EPSG:2263` US survey feet) cleanly to meters while rejecting geographic CRSs (`EPSG:4326`).
3. **Independent Byte-Level Verification (`geo2cfd verify`)** — `src/geo2cfd/verify/` has zero runtime imports from production geometry/terrain/fusion/regional modules (enforced by AST tests). Verifies canonical completeness, every hash in `manifest.artifacts_sha256`, binary STL framing, per-connected-shell signed volume, circular vertex-link pinches, exact 3D triangle self-intersection (up to `max_self_intersection_tris=1,000,000`), exact 2D SAT terrain XY single-valuedness, exact Sutherland-Hodgman interior bottom/soffit grounding **and roof-vs-terrain clearance**, and exact Cyrus-Beck piecewise-linear above-ground feature clearance + building attachment. Exits non-zero whenever `overall_acceptance != PASS`.
4. **Offline Lockfile Enforcement, Repair Ledger & License Separation** — Decouples remote acquisition (`geo2cfd fetch` → `inputs.lock.json`) from deterministic local builds (`geo2cfd build --offline`, which verifies lockfile SHA256, AOI, completeness, and file existence before building), logs geometry alterations (`min_height` clamping, domain boundary clipping, hole removal, cavity filling) in `geometry_changes.parquet`, and strictly separates MIT code licensing from ODbL / Copernicus / CC BY-NC-SA upstream data obligations.

### Honest Scope & Limitations (`v0.1.1`)
- **2.5D Representation**: Models flat-roofed stepped buildings, courtyards, and horizontal soffits/skybridges; does not represent pitched roofs or arbitrary free-form curved architecture.
- **Topology vs. Surface Triangle Quality**: Passing `verify --full` verifies topological watertightness, zero self-intersections, grounding, and byte integrity. Real-world OSM/Overture footprints can still yield thin sliver triangles (`AR > 200` or `min_angle < 1°`), which are transparently reported below and can be hard-gated with `geo2cfd verify --profile strict-quality`.
- **No Built-in Solver Certification**: `solver_acceptance` defaults to `NOT_APPLICABLE`; downstream mesher acceptance (`snappyHexMesh`, Surface Wrapper, Fluent FTM) and urban CFD validation remain external verification steps.

---

## Workflow & Canonical Output Bundle

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> local cache + inputs.lock.json
        ↓
geo2cfd build project.yaml --offline  # Deterministic local build (ZERO network; verifies lockfile SHA256/AOI)
        ↓
geo2cfd verify output/ --full         # Independent verification (overall_acceptance + 5 orthogonal assessments)
        ↓
geo2cfd export output/ --format ascii-stl   # Optional compatibility export (9-digit named solids)
```

Every `geo2cfd build` writes:

```text
output/
├── buildings.stl                 # Closed, outward-oriented, 0-self-intersection binary STL
├── buildings.roles.uint8         # Mandatory triangle semantic role sidecar (0=bottom, 1=facade, 2=roof, 3=soffit)
├── buildings_catalog.parquet     # Per-group STL byte spans, SHA256, byte-integrated & planar reference volumes
├── building_members.parquet      # Per-member provenance (parent_id, height_origin_source, tier, lineage)
├── geometry_changes.parquet      # Repair ledger (clamps, clips, hole drops, cavity fills, connectivity flag)
├── terrain.stl                   # Open upward-oriented piecewise-linear terrain surface (1 simple boundary loop)
├── buildings_above.obj           # Above-ground sharp feature lines attached to delivered buildings.stl
├── manifest.json                 # embedded_solids contract, CRS, terrain suitability, artifacts_sha256
├── underground_audit.json        # Three-state underground filter & tombstone suppression evidence
├── fusion_and_height_audit.json  # CRS preflight, dedup, rejected anomalies, contests, height tiers & CV report
├── quarantine_audit.json         # Quarantined groups/records with area, estimated volume, max height & distance
└── attribution_report.json       # Upstream data licenses, required attribution & verified input SHA256s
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

# Development & test suite (69 adversarial tests)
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

## Real-World Showcases (`v0.1.1`)

All four showcases below were built and verified end-to-end via [`scripts/run_showcases.py`](scripts/run_showcases.py). Full independent JSON verification reports and summaries are archived in [`docs/showcases/`](docs/showcases/). Note that raw ODbL/Copernicus caches and derived STLs are excluded from Git per [DATA_LICENSES.md](DATA_LICENSES.md).

### Summary & Verification Status

| Showcase | Recipe | Profile / Terrain | Groups Built | Triangles | `overall_acceptance` | `geometry_validity` | `terrain_suitability` |
|---|---|---|---:|---:|:---:|:---:|:---:|
| **1. Shenzhen Futian CBD** *(public OSM)* | [`examples/futian_cbd_public/project.yaml`](examples/futian_cbd_public/project.yaml) | `urban_explicit` / `flat` | 47 | 6,524 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **2. New York Manhattan Midtown** | [`examples/manhattan_midtown/project.yaml`](examples/manhattan_midtown/project.yaml) | `regional` / `flat` | 79 | 34,448 | **PASS** | **PASS** | **PASS** (`flat_idealized`) |
| **3. Hong Kong Central–Admiralty** | [`examples/hongkong_central_admiralty/project.yaml`](examples/hongkong_central_admiralty/project.yaml) | `regional` / `dsm` *(GLO-30 override)* | 203 | 38,544 | **PASS** | **PASS** | **INCONCLUSIVE** (`unvalidated`) |
| **4. 15 km Regional Experimental** *(Overture S3)* | [`examples/regional_15km_experimental/project.yaml`](examples/regional_15km_experimental/project.yaml) | `regional` / `flat` + experimental thinning | 26,385 *(7,625 retained)* | 495,694 *(164,250 retained)* | **PASS** | **PASS** *(0 SI)* | **PASS** (`flat_idealized`) |

### Transparent Quality, Quarantine & Roof-Clearance Disclosure

Passing `verify --full` guarantees topological closure, zero self-intersections, and grounding — **not** elimination of sliver triangles or quarantined complex footprints. Below are the exact unedited quality, quarantine, and roof-piercing diagnostics recorded in `docs/showcases/*_summary.json`:

| Showcase | Quarantined Groups | Quarantined Area / Max H | Quality Violations (`AR>200` or `∠<1°`) | Max AR | Min Angle | Min Edge | Terrain-Piercing Roof Tris / Worst Pierce |
|---|---:|---|---:|---:|---:|---:|---|
| `futian_cbd_public` | 1 | 6,773.6 m² / 38.0 m | 71 (1.09%) | 1,256.8 | 0.0463° | 88.4 mm | 0 / 0.00 m |
| `manhattan_midtown` | 2 | 18,348.0 m² / 156.0 m | 979 (2.84%) | 12,275.4 | 0.0048° | 15.6 mm | 0 / 0.00 m |
| `hongkong_central_admiralty` | 0 | 0.0 m² / 0.0 m | 1,617 (4.20%) | 55,366.6 | 0.0010° | 0.54 mm | **89 (4,228.1 m²) / 17.21 m** *(DSM double-counting artifact!)* |
| `regional_15km_experimental` | 35 | 22,831.1 m² / 46.4 m | 3,328 (0.67%) | 9,190.3 | 0.0062° | 4.17 mm | 0 / 0.00 m |

> **Empirical Proof of the DSM Trap (Showcase 3)**: On steep Hong Kong Central–Admiralty slopes, Copernicus GLO-30 DSM elevations pierce **89 roof triangles (`4,228.1 m²`, up to `17.21 m` above roof elevation)** because GLO-30 includes surrounding structures and canopy. This is why Geo2CFD blocks DSM + explicit buildings by default and marks DSM overrides `terrain_suitability: INCONCLUSIVE`.

> **Historical Shenzhen Reference Recipes**: Separate reference configurations for the historical Shenzhen Futian v3.1 epoch ([`examples/shenzhen_v31_historical/futian_historical_v31.yaml`](examples/shenzhen_v31_historical/futian_historical_v31.yaml)) and the 90 km × 52 km metropolitan domain ([`examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml`](examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml)) are provided with explicit input and licensing disclosures. Historical baseline hashes are archived in [`baselines/shenzhen_v3_1_reference.json`](baselines/shenzhen_v3_1_reference.json).

### Showcase Visuals

![Showcase 1 — Shenzhen Futian CBD](docs/showcases/futian_cbd_public_render.png)

![Showcase 2 — New York Manhattan Midtown](docs/showcases/manhattan_midtown_render.png)

![Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)](docs/showcases/hongkong_central_admiralty_render.png)

![Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0](docs/showcases/regional_15km_experimental_render.png)

> **Experimental Regional Module Notice**: The regional thinning and residual Macdonald ($z_0$) module provides **residual-only morphological roughness with explicit/removed building inventory separation** (`B_full == B_explicit ⊔ B_removed`, full `MultiPolygon` preservation across all 4,032 tiles with exact numerical conservation of removed footprint area `3,876,480.8 m²` and approximate effective above-ground volume `36,226,306.2 m³`, meridian convergence `-1.0406°`). Aerodynamic drag equivalence to full explicit urban CFD simulations is an empirical validation question and is **not** claimed.

---

## Performance & Memory Benchmarks (`v0.1.1`)

Measured in isolated subprocesses ([`scripts/benchmark.py`](scripts/benchmark.py)) separately for offline `build` and `verify --full` on Windows 11 / Python 3.12.7 / Shapely 2.1.2 / GEOS 3.13.1 / PROJ 9.5.1 (see [`docs/showcases/benchmarks_v0_1_1.json`](docs/showcases/benchmarks_v0_1_1.json)):

| Showcase | Triangles | Build Time | Build Throughput | Build Peak RSS | `verify --full` Time | Verify Throughput | Verify Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `futian_cbd_public` | 6,524 | 0.56 s | 11,664 tris/s | 130.8 MiB | 1.27 s *(+trimesh)* | 5,122 tris/s | 156.1 MiB |
| `manhattan_midtown` | 34,448 | 4.96 s | 6,946 tris/s | 163.3 MiB | 3.09 s *(+trimesh)* | 11,149 tris/s | 279.0 MiB |
| `hongkong_central_admiralty` | 38,544 | 2.81 s | 13,713 tris/s | 350.2 MiB | 3.94 s *(+trimesh)* | 9,773 tris/s | 370.6 MiB |
| `regional_15km_experimental` | 495,694 | 52.88 s | 9,374 tris/s | 735.5 MiB | 65.34 s *(exhaustive 495k SI)* | 7,587 tris/s | 1,456.1 MiB |

---

## Scope & Roadmap (`v0.1.1` vs. `v0.2+`)

| Capability | `v0.1.1` Status |
|---|---|
| `embedded_solids` watertight stepped building shells + open terrain | **Alpha (verified topology)** |
| Flat terrain & user-supplied GeoTIFF DTM (`metadata_supported_dtm` vs `user_declared_dtm`) | **Alpha** |
| Copernicus GLO-30 COG DSM download + explicit override guardrail | **Guarded** (`suitability=unvalidated`) |
| Full OSM object graph + imperial/ambiguous height parsing + incomplete-relation outline fallback | **Alpha** |
| Overture Maps STAC/HTTP-206 Range `building` & `building_part` fetcher + loader | **Alpha** |
| Independent `verify --quick / --full / --profile` (0 production imports, `overall_acceptance` + 5 axes) | **Alpha** |
| Regional thinning + residual-only Macdonald $z_0$ + named ASCII STL + opt-in pit repair | **Experimental / Opt-in** |
| Automated DSM building stripping (`dsm_reconstructed`), closed `terrain_enclosure`, `conformal_fluid_boundary`, VTP & `.eMesh` exporters, downstream OpenFOAM/CFD acceptance suite | **Deferred to `v0.2+`** |

---

## Documentation, Licensing & Citation

- **Geometry Contracts & Mesher Compatibility**: [GEOMETRY_CONTRACTS.md](GEOMETRY_CONTRACTS.md)
- **Independent Verification & 69-Test Adversarial Suite**: [VALIDATION.md](VALIDATION.md)
- **Offline Reproducibility & MIT Quickstart**: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- **Data Licenses & Attribution Boundaries**: [DATA_LICENSES.md](DATA_LICENSES.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- **Code License**: MIT License ([LICENSE](LICENSE)) — *applies to Geo2CFD code and original synthetic fixtures only; derived geospatial catalogs retain upstream dataset obligations.*
- **Citation**: See [CITATION.cff](CITATION.cff).
