# Reproducibility Protocol (`REPRODUCIBILITY.md`)

## 1. Strict Acquisition / Computation Decoupling

Geo2CFD enforces a four-stage reproducible workflow:

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> immutable cache + inputs.lock.json
geo2cfd build project.yaml --offline  # Deterministic local geometry build (ZERO network calls)
geo2cfd verify output/ --full         # 100% independent byte-level verification
geo2cfd export output/ --format ...   # Optional compatibility export (e.g., named ASCII STL)
```

`geo2cfd build` rejects `--no-offline` and never performs implicit network requests.

`inputs.lock.json` records provider, dataset, release/epoch, request parameters, query hash, AOI, padding, tile metadata, resolved URLs, ETags, bytes transferred, materialized file SHA256, schema fingerprint, license, and attribution.

---

## 2. Two Reproducibility Tiers

1. **Pinned Reference Environment**: Within identical Python, NumPy, SciPy, Shapely/GEOS, PROJ, and GDAL versions on pinned local inputs, Geo2CFD sorts groups deterministically by `group_id` and produces bit-identical `buildings.stl`, `buildings.roles.uint8`, and `terrain.stl` hashes.
2. **Supported Environment Matrix (Python 3.10–3.12, Windows & Linux)**: Minor GEOS/CDT library updates across OS/versions may legitimately change valid interior triangulation diagonals. Across the supported matrix, Geo2CFD guarantees identical topology (0 boundary/non-manifold/pinch/self-intersection defects), modeled occupancy, signed volume within numerical tolerance, provenance decisions, and grounding clearance.

---

## 3. Historical Baseline vs. Contemporary Public Showcases

- `baselines/shenzhen_v3_1_reference.json` records the read-only environment versions and 59 artifact SHA256 checksums of the frozen Shenzhen v3.1 reference baseline.
- Contemporary public showcase recipes (e.g., `examples/futian_cbd_public/project.yaml`) fetch live OpenStreetMap data and use flat terrain for universal public reproducibility. They are intentionally separated from `examples/shenzhen_v31_historical/futian_historical_v31.yaml` because contemporary OSM coverage differs from pinned historical multi-source epochs.
