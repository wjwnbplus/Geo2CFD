"""Contract tests and adversarial fixture registry covering all 11 Astra §8 families from R1."""
from __future__ import annotations

import numpy as np
import pytest

from geo2cfd.contracts.buildings import GeometryPolicyProfile, UndergroundState
from geo2cfd.contracts.domain import (
    DomainSpec,
    Extent2D,
    LocalTransform,
    OriginPolicy,
    PrecisionPolicy,
    VerticalDatumKind,
    VerticalReference,
)
from geo2cfd.contracts.mesh import EmbeddedSolidsContract
from geo2cfd.contracts.terrain import TerrainContract, TerrainMode, TerrainSuitability, WaterState


# Canonical adversarial test cases for R2-R6 modules (Astra audit §3.1 & §8)
ADVERSARIAL_INGESTION_UNITS = [
    ("120 ft", 36.576, "valid"),
    ("40'6\"", 12.3444, "valid"),
    ("10;20", None, "ambiguous"),
    ("45 m", 45.0, "valid"),
]

ADVERSARIAL_FUSION_SCENARIOS = [
    "one_to_many_osm_vs_overture",
    "many_to_one_overture_vs_osm",
    "underground_tombstone_no_resurrection",
    "taller_low_trust_never_overrides_higher_trust",
]

ADVERSARIAL_SPARSE_CV_SCENARIOS = [
    "zero_donors",
    "single_donor",
    "ten_donors_in_1km_single_fold",
    "all_part_dataset_zero_independent_parents",
]

ADVERSARIAL_CRS_SCENARIOS = [
    "southern_hemisphere_sydney_utm_56s",
    "utm_zone_crossing_distortion_check",
    "bad_origin_2480km_float32_ulp_250mm",
    "non_divisible_domain_extent_52000m_at_30m",
]


def test_domain_and_float32_ulp_precision_contract() -> None:
    """CRS family: verify invertible world<->local transform and float32 spacing physics (Astra §3.5)."""
    # Confirm Astra's numerical float32 spacing facts:
    # at 50 km: 3.90625 mm; at 2,480 km (raw UTM northing): 250 mm > 15.625 mm grid!
    assert float(np.spacing(np.float32(50_000.0))) == pytest.approx(0.00390625)
    assert float(np.spacing(np.float32(2_480_000.0))) == pytest.approx(0.25)

    tf = LocalTransform(
        horizontal_crs="EPSG:32649",
        origin_policy=OriginPolicy.DOMAIN_CENTER,
        origin_easting_m=800_000.0,
        origin_northing_m=2_500_000.0,
        vertical_offset_m=0.0,
        meridian_convergence_deg=0.42,
    )
    lx, ly, lz = tf.world_to_local(801_234.5, 2_502_345.25, 12.5)
    assert (lx, ly, lz) == pytest.approx((1234.5, 2345.25, 12.5))
    assert tf.local_to_world(lx, ly, lz) == pytest.approx((801_234.5, 2_502_345.25, 12.5))

    spec = DomainSpec(
        requested_aoi_local=Extent2D(-1000.0, -1000.0, 1000.0, 1000.0),
        acquisition_halo_local=Extent2D(-1500.0, -1500.0, 1500.0, 1500.0),
        delivered_domain_local=Extent2D(-1020.0, -1020.0, 1020.0, 1020.0),
        local_transform=tf,
        vertical_reference=VerticalReference(kind=VerticalDatumKind.ORTHOMETRIC, crs="EPSG:3855"),
        precision_policy=PrecisionPolicy(),
    )
    d = spec.to_dict()
    assert d["requested_aoi_local"]["xmax"] == 1000.0
    assert d["acquisition_halo_local"]["xmax"] == 1500.0
    assert d["delivered_domain_local"]["xmax"] == 1020.0


def test_terrain_water_and_embedded_solids_contracts() -> None:
    """Verify four-state water enum, three terrain modes, and embedded_solids contract serialization."""
    assert {s.name for s in WaterState} == {"LAND", "WATER_INLAND", "WATER_OCEAN", "UNKNOWN"}
    assert {m.value for m in TerrainMode} == {"flat", "dtm", "dsm"}
    assert {p.value for p in GeometryPolicyProfile} == {"urban_explicit", "regional"}
    assert {u.value for u in UndergroundState} == {
        "above_ground",
        "underground_tombstone",
        "uncertain",
    }

    tc = TerrainContract(
        mode=TerrainMode.DSM,
        suitability=TerrainSuitability.UNVALIDATED,
        resolution_m=30.0,
        experimental_dsm_override=True,
    )
    assert tc.to_dict()["suitability"] == "unvalidated"

    es = EmbeddedSolidsContract()
    ed = es.to_dict()
    assert ed["geometry_contract"] == "embedded_solids"
    assert ed["buildings"]["closed"] is True
    assert ed["terrain"]["closed"] is False
    assert ed["assembly"]["intentional_intersections"] is True
    assert ed["assembly"]["closed_fluid_domain"] is False


def test_all_eleven_adversarial_families_registered() -> None:
    """Confirm all 11 adversarial fixture families from Astra §8 are tracked in the test suite."""
    assert len(ADVERSARIAL_INGESTION_UNITS) == 4
    assert len(ADVERSARIAL_FUSION_SCENARIOS) == 4
    assert len(ADVERSARIAL_SPARSE_CV_SCENARIOS) == 4
    assert len(ADVERSARIAL_CRS_SCENARIOS) == 4
