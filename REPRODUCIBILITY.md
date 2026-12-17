# Reproducibility Protocol (`REPRODUCIBILITY.md`)

## 1. Strict Acquisition / Computation Decoupling & Lockfile Enforcement

Geo2CFD enforces a four-stage workflow:

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> cached inputs + inputs.lock.json
        ↓
geo2cfd build project.yaml --offline  # Deterministic local build (ZERO network calls; verifies lockfile SHA256/AOI)
        ↓
geo2cfd verify output/ --full         # Independent verification (verifies manifest.artifacts_sha256 + geometry)
        ↓
geo2cfd export output/ --format ...   # Optional compatibility export (e.g., named ASCII STL)
```

Before running any offline build when a lockfile is present or declared, `geo2cfd build --offline` strictly verifies:
1. Lockfile `aoi_lonlat` matches `project.yaml` AOI bounds;
2. Every locked entry has `completeness.status == "complete"` and zero failures;
3. Every locked input file exists on disk and its recomputed SHA256 matches the lockfile verbatim;
4. Explicit YAML input paths do not silently conflict with locked paths;
5. Missing declared inputs or zero configured building inputs raise an explicit error instead of emitting an empty bundle.

---

## 2. Self-Contained MIT Offline Quickstart Benchmark

Because upstream ODbL / Copernicus caches and derived STL/Parquet products are intentionally excluded from Git via `.gitignore`, this repository ships a **100% original, MIT-licensed offline quickstart** at [`examples/synthetic_quickstart/`](examples/synthetic_quickstart/) (`project.yaml`, `synthetic_osm.json`, and `synthetic_lock.json`) that requires **zero network access** and runs in GitHub Actions CI on every push:

```bash
geo2cfd build examples/synthetic_quickstart/project.yaml --offline
geo2cfd verify examples/synthetic_quickstart/output --full --check-trimesh
geo2cfd verify examples/synthetic_quickstart/output --profile strict-quality
```

---

## 3. Two Reproducibility Tiers

1. **Pinned Reference Environment**: Within identical Python, NumPy, SciPy, Shapely/GEOS, PROJ, and GDAL versions on identical locked local inputs, Geo2CFD sorts groups deterministically by `group_id` and produces bit-identical `buildings.stl`, `buildings.roles.uint8`, and `terrain.stl` hashes.
2. **Supported Environment Matrix (Python 3.10–3.12, Windows & Linux, `shapely>=2.1.0`)**: Minor GEOS/CDT library updates across OS/versions may legitimately change valid interior triangulation diagonals. Across the supported matrix, Geo2CFD verifies identical topology (0 boundary/non-manifold/pinch/self-intersection defects), modeled occupancy, signed volume within tolerance, provenance decisions, and grounding clearance.

---

## 4. Historical Baseline vs. Contemporary Public Showcases

- `baselines/shenzhen_v3_1_reference.json` records a read-only historical metadata snapshot (environment versions and 59 artifact SHA256 checksums) of the frozen external Shenzhen v3.1 baseline. Because the restricted historical inputs and derived meshes are not redistributed in this repository, this file serves as a **historical provenance record** rather than an automated live regression check inside public CI.
- Contemporary public showcase recipes (`examples/futian_cbd_public`, `examples/manhattan_midtown`, `examples/hongkong_central_admiralty`, `examples/regional_15km_experimental`) fetch live upstream open data; because OpenStreetMap and Overture Maps evolve over time, fresh `geo2cfd fetch` runs may differ from the snapshot reports archived under `docs/showcases/`.
