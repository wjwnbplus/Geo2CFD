# Geo2CFD (`v0.1.0`)

> **Geo2CFD — Open geodata to verified watertight building shells and terrain-aware CFD geometry.**
>
> Reproducible, solver-independent urban geometry generation from neighborhood to regional scales.

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Geometry Contract: embedded_solids](https://img.shields.io/badge/Geometry%20Contract-embedded__solids-0ea5e9.svg)](GEOMETRY_CONTRACTS.md)

---

## Why Geo2CFD?

Most GIS-to-CFD conversion scripts produce dirty triangle soups that fail downstream meshers—or worse, silently pass geometric sanity checks while misrepresenting terrain, double-counting urban elevation on a DSM, erasing courtyards/passages, or resurrecting underground metro stations.

**Geo2CFD** protects four substantive engineering guarantees:

1. **Quantized, Topology-Verified 2.5D Single-Shell Stepped Manifolds** — Reconstructs courtyards, overlapping podiums, stepped towers, and elevated `min_height` soffits/skybridges on a bit-exact `1/64 m` local grid with GEOS Constrained Delaunay Triangulation (CDT), role-segregated Z-clustering, 3D exterior-air cavity sealing, and zero self-intersections.
2. **Terrain-Consistent Grounding & P0 DSM Guardrails** — Distinguishes `flat` (stable default), `dtm` (verified local bare-earth GeoTIFF), and `dsm` (explicitly guarded Copernicus GLO-30 / surface models). Inspects actual GeoTIFF metadata (not filenames), blocks automatic building extrusion on known DSMs unless `experimental_dsm_override: true` is declared, and separates `geometry_validity` from `terrain_suitability`.
3. **100% Independent Byte-Level Verification (`geo2cfd verify`)** — Zero runtime imports from production geometry/terrain/fusion/regional code (enforced by AST tests). Verifies binary STL framing, per-connected-shell signed volume, full circular vertex-link pinches, exact vectorized 3D triangle self-intersection, exact Sutherland-Hodgman interior terrain grounding on the **actual delivered STL triangulation**, and exact Cyrus-Beck piecewise-linear above-ground feature clearance.
4. **Auditable Provenance, Repair Ledger & Offline Reproducibility** — Decouples remote acquisition (`geo2cfd fetch` + `inputs.lock.json`) from deterministic local builds (`geo2cfd build --offline`), records every geometry alteration in `geometry_changes.parquet`, and keeps MIT code licensing strictly separate from ODbL / Copernicus / CC BY-NC-SA upstream data terms.

---

## Architecture & Workflow

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> immutable cache + inputs.lock.json
        ↓
geo2cfd build project.yaml --offline  # Deterministic local geometry build (ZERO network calls)
        ↓
geo2cfd verify output/ --full         # 100% independent byte-level verification (5 orthogonal axes)
        ↓
geo2cfd export output/ --format ascii-stl   # Optional compatibility export (9-digit named solids)
```

### Canonical Output Bundle

Every `geo2cfd build` emits an authoritative, machine-verifiable directory:

```text
output/
├── buildings.stl                 # Closed, outward-oriented, 0-self-intersection binary STL
├── buildings.roles.uint8         # Mandatory triangle semantic role sidecar (0=bottom, 1=facade, 2=roof, 3=soffit)
├── buildings_catalog.parquet     # Per-group STL byte spans, SHA256, byte-integrated & planar reference volumes
├── building_members.parquet      # Source member provenance & parent-part lineage
├── geometry_changes.parquet      # Auditable repair ledger (area/volume/hole/connectivity deltas)
├── terrain.stl                   # Open upward-oriented piecewise-linear terrain surface (1 boundary loop)
├── buildings_above.obj           # Pure above-ground sharp feature lines (0.0 m underground)
├── manifest.json                 # Machine-readable `embedded_solids` contract, CRS, terrain suitability, SHA256s
├── underground_audit.json        # Three-state underground filter & tombstone suppression evidence
├── fusion_and_height_audit.json  # CRS preflight, dedup, height tiers, and adaptive spatial CV report
├── quarantine_audit.json         # Any groups quarantined under strict fidelity policies
└── attribution_report.json       # Upstream data licenses & required attribution strings
```

See [GEOMETRY_CONTRACTS.md](GEOMETRY_CONTRACTS.md) for the exact `embedded_solids` definition and downstream mesher workflow guidance (OpenFOAM `snappyHexMesh`, STAR-CCM+ Surface Wrapper, Ansys Fluent Fault-Tolerant vs. Watertight workflows, SimScale, SU2, LBM/IBM).

---

## Installation

Requires **Python 3.10–3.12** (tested on Windows and Linux).

```bash
# Core installation (includes NumPy, SciPy, Shapely, pyproj, mapbox-earcut, PyArrow, PyYAML, Click)
pip install -e .

# Recommended full installation (adds rasterio/pyogrio/pandas, remote fetchers, trimesh cross-check, matplotlib)
pip install -e ".[io,fetch,validation,viz]"

# Development & test suite
pip install -e ".[dev]"
pytest -v
```

---

## Quickstart

```bash
# 1. Fetch live OSM buildings for Shenzhen Futian CBD into an immutable local cache + inputs.lock.json
geo2cfd fetch examples/futian_cbd_public/project.yaml

# 2. Deterministically build verified watertight shells strictly offline
geo2cfd build examples/futian_cbd_public/project.yaml --offline

# 3. Independently verify every byte, shell, intersection, grounding overlap, and feature edge
geo2cfd verify examples/futian_cbd_public/output --full --check-trimesh

# 4. (Optional) Export 9-significant-digit named ASCII STL split by semantic role
geo2cfd export examples/futian_cbd_public/output --format ascii-stl
```

---

## Real-World Showcases (`v0.1.0`)

All four showcases below were executed end-to-end (`fetch` → `build --offline` → `verify --full` → render) via [`scripts/run_showcases.py`](scripts/run_showcases.py). Full independent JSON verification reports are stored in [`docs/showcases/`](docs/showcases/).

| Showcase | Recipe | Profile / Terrain | Groups Built | Triangles | `geometry_validity` | `terrain_suitability` |
|---|---|---|---:|---:|:---:|:---:|
| **1. Shenzhen Futian CBD** *(public OSM)* | [`examples/futian_cbd_public/project.yaml`](examples/futian_cbd_public/project.yaml) | `urban_explicit` / `flat` | 46 | 6,464 | **PASS** | **PASS** (`flat_idealized`) |
| **2. New York Manhattan Midtown** | [`examples/manhattan_midtown/project.yaml`](examples/manhattan_midtown/project.yaml) | `regional` / `flat` | 79 | 34,448 | **PASS** | **PASS** (`flat_idealized`) |
| **3. Hong Kong Central–Admiralty** | [`examples/hongkong_central_admiralty/project.yaml`](examples/hongkong_central_admiralty/project.yaml) | `regional` / `dsm` *(Copernicus GLO-30 override)* | 203 | 38,544 | **PASS** | **INCONCLUSIVE** (`unvalidated`) |
| **4. 15 km Regional Experimental** *(Overture S3)* | [`examples/regional_15km_experimental/project.yaml`](examples/regional_15km_experimental/project.yaml) | `regional` / `flat` + experimental thinning | 26,385 *(7,620 retained)* | 495,768 *(164,252 retained)* | **PASS** *(0 self-intersections)* | **PASS** (`flat_idealized`) |

> **Historical Shenzhen Reference Recipes**: Separate reference configurations for the historical Shenzhen Futian v3.1 epoch ([`examples/shenzhen_v31_historical/futian_historical_v31.yaml`](examples/shenzhen_v31_historical/futian_historical_v31.yaml)) and the 90 km × 52 km metropolitan domain ([`examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml`](examples/shenzhen_90km_reference/shenzhen_90km_regional.yaml)) are provided with explicit input and licensing disclosures. Frozen reference hashes are recorded in [`baselines/shenzhen_v3_1_reference.json`](baselines/shenzhen_v3_1_reference.json).

### Showcase Visuals

![Showcase 1 — Shenzhen Futian CBD](docs/showcases/futian_cbd_public_render.png)

![Showcase 2 — New York Manhattan Midtown](docs/showcases/manhattan_midtown_render.png)

![Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)](docs/showcases/hongkong_central_admiralty_render.png)

![Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0](docs/showcases/regional_15km_experimental_render.png)

> **Experimental Regional Module Notice**: The regional thinning and residual Macdonald ($z_0$) module provides **residual-only morphological roughness with explicit/removed building inventory separation** (`B_full == B_explicit ⊔ B_removed`, 100.000% removed area/volume conservation verified across all 4,032 tiles on Showcase 4). Aerodynamic drag equivalence to full explicit urban CFD simulations is an empirical validation question and is **not** claimed universally.

---

## Performance & Memory Benchmarks (`v0.1.0`)

Measured in isolated subprocesses (`scripts/benchmark.py`) separately for offline `build` and exhaustive `verify --full` on Windows 11 / Python 3.12.7 / GEOS 3.13.1 / PROJ 9.5.1 (see [`docs/showcases/benchmarks_v0_1_0.json`](docs/showcases/benchmarks_v0_1_0.json)):

| Showcase | Triangles | Build Time | Build Throughput | Build Peak RSS | `verify --full` Time | Verify Throughput | Verify Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `futian_cbd_public` | 6,464 | 0.50 s | 13,065 tris/s | 129.8 MiB | 1.05 s *(+trimesh)* | 6,176 tris/s | 156.0 MiB |
| `manhattan_midtown` | 34,448 | 4.47 s | 7,714 tris/s | 161.5 MiB | 2.82 s *(+trimesh)* | 12,212 tris/s | 278.1 MiB |
| `hongkong_central_admiralty` | 38,544 | 2.67 s | 14,464 tris/s | 349.8 MiB | 3.36 s *(+trimesh)* | 11,459 tris/s | 369.2 MiB |
| `regional_15km_experimental` | 495,768 | 47.09 s | 10,528 tris/s | 727.0 MiB | 58.67 s *(exhaustive 495k SI)* | 8,451 tris/s | 1,455.8 MiB |

---

## Scope & Roadmap (`v0.1.0` vs. `v0.2+`)

| Capability | `v0.1.0` Status |
|---|---|
| `embedded_solids` watertight stepped building shells + open terrain | **Stable** |
| Flat terrain & user-supplied bare-earth GeoTIFF DTM | **Stable** |
| Copernicus GLO-30 COG DSM download + explicit override guardrail | **Guarded** (`suitability=unvalidated`) |
| Full OSM object graph (`Node -> Way -> Multipolygon -> type=building`) + imperial/ambiguous height parsing | **Stable** |
| Overture Maps STAC/HTTP-Range `building` & `building_part` fetcher + loader | **Stable** |
| Independent `verify --quick / --full` (0 production imports, 5 orthogonal assessments) | **Stable** |
| Regional thinning + residual-only Macdonald $z_0$ + named ASCII STL | **Experimental / Optional** |
| Automated DSM building stripping (`dsm_reconstructed`), closed `terrain_enclosure`, `conformal_fluid_boundary`, VTP & `.eMesh` exporters | **Deferred to `v0.2+`** |

---

## Documentation, Licensing & Citation

- **Geometry Contracts & Mesher Compatibility**: [GEOMETRY_CONTRACTS.md](GEOMETRY_CONTRACTS.md)
- **Independent Verification & 11-Family Adversarial Suite**: [VALIDATION.md](VALIDATION.md)
- **Offline Reproducibility Protocol**: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- **Data Licenses & Attribution Boundaries**: [DATA_LICENSES.md](DATA_LICENSES.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- **Code License**: MIT License ([LICENSE](LICENSE)) — *applies to Geo2CFD code and original synthetic test fixtures only; derived geospatial catalogs retain upstream dataset obligations.*
- **Citation**: See [CITATION.cff](CITATION.cff).
