"""Adversarial unit tests for Terrain triangulation, alternate diagonals, and exact Grounding overlay."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from geo2cfd.constants import ROLE_FOUNDATION_BOTTOM, ROLE_SOFFIT
from geo2cfd.contracts.audit import VerificationStatus
from geo2cfd.verify.grounding import verify_building_grounding
from geo2cfd.verify.stl import read_binary_stl
from geo2cfd.verify.terrain import DeliveredTerrainMesh, verify_terrain_stl
from tests.fixtures.synthetic import make_prism_mesh, make_terrain_grid_stl, write_binary_stl


def test_terrain_flat_slope_ridge_pit_and_negative_elevations(tmp_path: pathlib.Path) -> None:
    """Terrain family: flat, sloped, narrow ridge, internal pit, and sub-sea-level negative elevations."""
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    XX, YY = np.meshgrid(x, y)

    grids = {
        "flat": np.zeros_like(XX),
        "slope": 0.15 * XX + 0.05 * YY,
        "narrow_ridge": np.where(np.abs(XX - 50.0) < 1e-6, 5.0, 0.0),
        "internal_pit": np.where((XX == 50.0) & (YY == 50.0), -8.0, 2.0),
        "negative_polder": np.full_like(XX, -3.5),
    }

    for name, z in grids.items():
        p = tmp_path / f"terrain_{name}.stl"
        make_terrain_grid_stl(x, y, z, p)
        res, mesh = verify_terrain_stl(p)
        assert res.status == VerificationStatus.PASS, (name, res.findings)
        assert mesh is not None
        assert res.metrics["boundary_loops"] == 1
        assert res.metrics["downward_triangles"] == 0
        assert res.metrics["xy_overlap_triangles"] == 0


def test_terrain_alternate_diagonal_evaluates_actual_triangulation(tmp_path: pathlib.Path) -> None:
    """Astra audit §6.2: same 4 grid nodes with alternate diagonal MUST yield different interpolated z."""
    x = np.array([0.0, 10.0])
    y = np.array([0.0, 10.0])
    # Saddle-like cell: (0,0)=0, (10,0)=0, (0,10)=0, (10,10)=10
    z = np.array([[0.0, 0.0], [0.0, 10.0]])

    p_main = tmp_path / "diag_main.stl"
    p_alt = tmp_path / "diag_alt.stl"
    make_terrain_grid_stl(x, y, z, p_main, diagonal="main")
    make_terrain_grid_stl(x, y, z, p_alt, diagonal="alt")

    res_m, mesh_m = verify_terrain_stl(p_main)
    res_a, mesh_a = verify_terrain_stl(p_alt)
    assert res_m.status == VerificationStatus.PASS and mesh_m is not None
    assert res_a.status == VerificationStatus.PASS and mesh_a is not None

    # On main diagonal (00-11), center (5, 5) lies on the diagonal connecting z=0 to z=10 => z = 5.0
    zm, _ = mesh_m.eval_point(5.0, 5.0)
    # On alt diagonal (10-01), center (5, 5) lies on the diagonal connecting z=0 to z=0 => z = 0.0!
    za, _ = mesh_a.eval_point(5.0, 5.0)
    assert zm == pytest.approx(5.0, abs=1e-6)
    assert za == pytest.approx(0.0, abs=1e-6)


def test_corrupted_terrain_hole_and_downward_triangle(tmp_path: pathlib.Path) -> None:
    """Terrain corruption: missing interior triangle (2 boundary loops) & inverted terrain triangle."""
    x = np.linspace(0.0, 40.0, 5)
    y = np.linspace(0.0, 40.0, 5)
    z = np.zeros((5, 5))
    p = tmp_path / "good.stl"
    make_terrain_grid_stl(x, y, z, p)
    stl = read_binary_stl(p)
    verts = np.asarray(stl.records["vertices"], dtype=np.float64)

    # Remove an interior triangle -> creates a hole -> 2 boundary loops
    p_hole = tmp_path / "hole.stl"
    write_binary_stl(np.delete(verts, 5, axis=0), p_hole)
    res_hole, _ = verify_terrain_stl(p_hole)
    assert res_hole.status == VerificationStatus.FAIL
    assert res_hole.metrics["boundary_loops"] == 2

    # Invert one terrain triangle -> downward normal
    v_inv = verts.copy()
    v_inv[0] = v_inv[0, [0, 2, 1], :]
    p_inv = tmp_path / "downward.stl"
    write_binary_stl(v_inv, p_inv)
    res_inv, _ = verify_terrain_stl(p_inv)
    assert res_inv.status == VerificationStatus.FAIL
    assert res_inv.metrics["downward_triangles"] == 1


def test_grounding_grounded_and_elevated_soffit_in_same_scene(tmp_path: pathlib.Path) -> None:
    """Grounding family: grounded prism + elevated soffit together PASS with matching roles."""
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    z = np.zeros((11, 11))
    tp = tmp_path / "terrain.stl"
    make_terrain_grid_stl(x, y, z, tp)
    _, tmesh = verify_terrain_stl(tp)
    assert tmesh is not None

    b_ground, r_ground = make_prism_mesh(10, 10, 30, 30, -4.0, 30.0, bottom_role=int(ROLE_FOUNDATION_BOTTOM))
    b_soffit, r_soffit = make_prism_mesh(40, 10, 60, 30, 12.0, 30.0, bottom_role=int(ROLE_SOFFIT))
    bp = tmp_path / "buildings.stl"
    write_binary_stl(np.concatenate([b_ground, b_soffit], axis=0), bp)
    roles = np.concatenate([r_ground, r_soffit], axis=0)

    res = verify_building_grounding(read_binary_stl(bp), tmesh, roles=roles, min_acceptable_embed_m=2.5)
    assert res.status == VerificationStatus.PASS, res.findings
    assert res.metrics["grounded_bottom_triangles"] == 2
    assert res.metrics["soffit_bottom_triangles"] == 2
    assert res.metrics["measured_min_embed_m"] == pytest.approx(4.0, abs=1e-4)
    assert res.metrics["measured_min_soffit_clearance_m"] == pytest.approx(12.0, abs=1e-4)


def test_grounding_catches_interior_pit_and_interior_peak_missed_by_vertex_centroid(tmp_path: pathlib.Path) -> None:
    """Astra audit §6.1–6.2: exact triangle overlay MUST catch interior pits/peaks missed by vertex+centroid!"""
    # Terrain 0..100 x 0..100 at 10 m spacing, mostly z = 0.0
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    z_pit = np.zeros((11, 11))
    # Place an off-centroid localized pit at (x=30, y=20) dropping to z = -5.0 m!
    # A building box [10, 90] x [10, 90] has corners at (10,10), (90,10), (90,90), (10,90)
    # and bottom triangle centroids at (36.67, 63.33) and (63.33, 36.67) — ALL at z_terrain = 0.0!
    z_pit[2, 3] = -5.0  # y=20, x=30

    tp_pit = tmp_path / "terrain_pit.stl"
    make_terrain_grid_stl(x, y, z_pit, tp_pit)
    _, mesh_pit = verify_terrain_stl(tp_pit)
    assert mesh_pit is not None

    # Grounded box with z_bot = -4.0 (4 m below corners & centroids, but 1 m ABOVE the interior pit at -5.0!)
    b_box, _ = make_prism_mesh(10, 10, 90, 90, -4.0, 30.0)
    bp = tmp_path / "box.stl"
    write_binary_stl(b_box, bp)

    res_pit = verify_building_grounding(read_binary_stl(bp), mesh_pit, min_acceptable_embed_m=2.5)
    assert res_pit.status == VerificationStatus.FAIL
    assert res_pit.metrics["terrain_piercing_bottom_triangles"] >= 1

    # Now test an elevated soffit at z_bot = +5.0 with an off-centroid interior terrain peak at +6.5 m!
    z_peak = np.zeros((11, 11))
    z_peak[2, 3] = 6.5
    tp_peak = tmp_path / "terrain_peak.stl"
    make_terrain_grid_stl(x, y, z_peak, tp_peak)
    _, mesh_peak = verify_terrain_stl(tp_peak)
    assert mesh_peak is not None

    b_soffit, _ = make_prism_mesh(10, 10, 90, 90, 5.0, 30.0, bottom_role=int(ROLE_SOFFIT))
    bp_s = tmp_path / "soffit.stl"
    write_binary_stl(b_soffit, bp_s)

    res_peak = verify_building_grounding(read_binary_stl(bp_s), mesh_peak, min_acceptable_embed_m=2.5)
    assert res_peak.status == VerificationStatus.FAIL
    assert res_peak.metrics["terrain_piercing_bottom_triangles"] >= 1
