"""Adversarial unit tests for Shell, Vertical Intervals, Topology, and Self-Intersection verification."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from geo2cfd.constants import ROLE_SOFFIT
from geo2cfd.contracts.audit import VerificationStatus
from geo2cfd.verify.intersection import verify_self_intersections
from geo2cfd.verify.stl import read_binary_stl, verify_stl_structure_and_quality
from geo2cfd.verify.topology import (
    reconstruct_mesh_topology,
    verify_closed_shell_topology,
    verify_with_trimesh_optional,
)
from tests.fixtures.synthetic import (
    make_courtyard_prism_mesh,
    make_prism_mesh,
    make_stepped_tower_mesh,
    write_binary_stl,
)


def test_valid_isolated_prism_courtyard_and_stepped_tower(tmp_path: pathlib.Path) -> None:
    """Shell family: isolated prism, courtyard with hole, and stepped single-shell tower."""
    cases = [
        ("prism", make_prism_mesh(0, 0, 20, 15, -4, 30), 20 * 15 * 34),
        ("courtyard", make_courtyard_prism_mesh(0, 0, 40, 40, 10, 10, 30, 30, -4, 20), (1600 - 400) * 24),
        ("stepped", make_stepped_tower_mesh(0, 0, 40, 40, 10, 10, 30, 30, -4, 16, 60), 1600 * 20 + 400 * 44),
    ]
    for name, (tris, _), expected_vol in cases:
        stl_path = tmp_path / f"{name}.stl"
        write_binary_stl(tris, stl_path)

        st_res, stl_data = verify_stl_structure_and_quality(stl_path, enforce_quality_gate=True)
        assert st_res.status == VerificationStatus.PASS, (name, st_res.findings)
        assert stl_data is not None

        topo_res, topo = verify_closed_shell_topology(stl_data)
        assert topo_res.status == VerificationStatus.PASS, (name, topo_res.findings)
        assert topo_res.metrics["connected_shells"] == 1
        assert topo_res.metrics["vertex_link_pinch_vertices"] == 0
        assert topo_res.metrics["total_signed_volume_m3"] == pytest.approx(expected_vol, rel=1e-5)

        si_res = verify_self_intersections(topo)
        assert si_res.status == VerificationStatus.PASS, (name, si_res.findings)
        assert si_res.metrics["intersecting_pairs"] == 0

        tm_res = verify_with_trimesh_optional(stl_path)
        assert tm_res.status in (VerificationStatus.PASS, VerificationStatus.SKIPPED)


def test_vertical_intervals_elevated_soffit_and_disjoint_stacks(tmp_path: pathlib.Path) -> None:
    """Vertical intervals family: two grounded towers + elevated skybridge + stacked disjoint intervals."""
    t1, _ = make_prism_mesh(0, 0, 10, 10, -4, 40)
    t2, _ = make_prism_mesh(20, 0, 30, 10, -4, 40)
    # Disjoint elevated skybridge between towers (strictly separated in X by 1 m for separate shell test)
    bridge, _ = make_prism_mesh(11, 2, 19, 8, 18, 24, bottom_role=int(ROLE_SOFFIT))
    # Second disjoint interval stacked directly above the skybridge (z in [30, 36])
    upper_bridge, _ = make_prism_mesh(11, 2, 19, 8, 30, 36, bottom_role=int(ROLE_SOFFIT))

    all_tris = np.concatenate([t1, t2, bridge, upper_bridge], axis=0)
    stl_path = tmp_path / "skybridge.stl"
    write_binary_stl(all_tris, stl_path)

    _, stl_data = verify_stl_structure_and_quality(stl_path)
    assert stl_data is not None
    topo_res, topo = verify_closed_shell_topology(stl_data)
    assert topo_res.status == VerificationStatus.PASS
    assert topo_res.metrics["connected_shells"] == 4
    expected = 10 * 10 * 44 * 2 + 8 * 6 * 6 * 2
    assert topo_res.metrics["total_signed_volume_m3"] == pytest.approx(expected, rel=1e-5)

    si_res = verify_self_intersections(topo)
    assert si_res.status == VerificationStatus.PASS


def test_topology_corner_touch_pinch_and_edge_pinch(tmp_path: pathlib.Path) -> None:
    """Topology family: two boxes sharing a corner vertical edge create non-manifold edge & pinch vertices."""
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 20)
    b2, _ = make_prism_mesh(10, 10, 20, 20, -4, 20)  # Touches b1 along vertical edge (10,10,-4)->(10,10,20)
    stl_path = tmp_path / "edge_pinch.stl"
    write_binary_stl(np.concatenate([b1, b2], axis=0), stl_path)

    stl = read_binary_stl(stl_path)
    topo_res, _ = verify_closed_shell_topology(stl)
    assert topo_res.status == VerificationStatus.FAIL
    assert topo_res.metrics["nonmanifold_edges"] >= 1
    assert topo_res.metrics["vertex_link_pinch_vertices"] >= 2


def test_topology_single_vertex_pinch(tmp_path: pathlib.Path) -> None:
    """Topology family: two prisms touching at exactly ONE vertex (0 non-manifold edges, >=1 pinch vertex)."""
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 10)
    b2, _ = make_prism_mesh(10, 10, 20, 20, 10, 25)  # Shares ONLY vertex (10, 10, 10)
    stl_path = tmp_path / "vertex_pinch.stl"
    write_binary_stl(np.concatenate([b1, b2], axis=0), stl_path)

    stl = read_binary_stl(stl_path)
    topo_res, _ = verify_closed_shell_topology(stl)
    assert topo_res.status == VerificationStatus.FAIL
    assert topo_res.metrics["nonmanifold_edges"] == 0
    assert topo_res.metrics["boundary_edges"] == 0
    assert topo_res.metrics["vertex_link_pinch_vertices"] == 1


def test_topology_t_junction_crack(tmp_path: pathlib.Path) -> None:
    """Topology family: T-junction where one prism sits cleanly next to a taller prism without shared split."""
    # Replace one side face of prism with a split triangle creating an unshared vertex on the seam
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 20)
    # Split triangle 0 along its hypotenuse by inserting midpoint on one edge (creating a T-junction!)
    t0 = b1[0]
    mid = 0.5 * (t0[0] + t0[1])
    sub1 = np.array([[t0[0], mid, t0[2]]])
    sub2 = np.array([[mid, t0[1], t0[2]]])
    broken = np.concatenate([sub1, sub2, b1[1:]], axis=0)
    stl_path = tmp_path / "tjunction.stl"
    write_binary_stl(broken, stl_path)

    stl = read_binary_stl(stl_path)
    topo_res, _ = verify_closed_shell_topology(stl)
    assert topo_res.status == VerificationStatus.FAIL
    assert topo_res.metrics["boundary_edges"] >= 3


def test_topology_reversed_face_and_inverted_small_shell(tmp_path: pathlib.Path) -> None:
    """Corruption family: single reversed face AND small inverted shell inside positive-volume multi-shell STL."""
    # Case A: single reversed face
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 20)
    b_rev = b1.copy()
    b_rev[0] = b_rev[0, [0, 2, 1], :]
    p_rev = tmp_path / "reversed_face.stl"
    write_binary_stl(b_rev, p_rev)
    topo_rev, _ = verify_closed_shell_topology(read_binary_stl(p_rev))
    assert topo_rev.status == VerificationStatus.FAIL
    assert topo_rev.metrics["winding_mismatch_edges"] == 3

    # Case B: large positive box (+100,000 m^3) + small completely inverted box (-100 m^3)
    # Global signed volume is still +99,900 > 0, so ONLY per-shell volume catches this!
    big, _ = make_prism_mesh(0, 0, 50, 50, -4, 36)
    small, _ = make_prism_mesh(100, 0, 105, 5, -4, 0)
    small_inv = small[:, [0, 2, 1], :]  # Invert all faces of small shell
    p_inv = tmp_path / "inverted_small_shell.stl"
    write_binary_stl(np.concatenate([big, small_inv], axis=0), p_inv)
    topo_inv, _ = verify_closed_shell_topology(read_binary_stl(p_inv))
    assert topo_inv.status == VerificationStatus.FAIL
    assert topo_inv.metrics["total_signed_volume_m3"] > 0.0
    assert topo_inv.metrics["connected_shells"] == 2
    assert topo_inv.metrics["negative_volume_shells"] == 1


def test_intersecting_closed_shells_caught_by_self_intersection(tmp_path: pathlib.Path) -> None:
    """Topology family (Astra §6.2): two overlapping watertight boxes PASS topology but MUST FAIL self-intersection."""
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 20)
    b2, _ = make_prism_mesh(5, 5, 15, 15, -4, 20)  # Overlaps b1 in [5,10]x[5,10]
    stl_path = tmp_path / "intersecting_boxes.stl"
    write_binary_stl(np.concatenate([b1, b2], axis=0), stl_path)

    stl = read_binary_stl(stl_path)
    topo_res, topo = verify_closed_shell_topology(stl)
    # Both shells are individually closed, oriented, manifold, positive volume
    assert topo_res.status == VerificationStatus.PASS
    assert topo_res.metrics["connected_shells"] == 2

    # Independent self-intersection verifier MUST catch the intersection!
    si_res = verify_self_intersections(topo)
    assert si_res.status == VerificationStatus.FAIL
    assert si_res.metrics["intersecting_pairs"] > 0


def test_corruption_truncated_stl_nan_duplicate_and_bad_normal(tmp_path: pathlib.Path) -> None:
    """Corruption family: truncated STL, NaN vertex, duplicate face, wrong stored normal."""
    b1, _ = make_prism_mesh(0, 0, 10, 10, -4, 20)

    # 1. Truncated STL
    p_trunc = tmp_path / "truncated.stl"
    write_binary_stl(b1, p_trunc)
    raw = p_trunc.read_bytes()
    p_trunc.write_bytes(raw[:-17])
    res_trunc, data_trunc = verify_stl_structure_and_quality(p_trunc)
    assert res_trunc.status == VerificationStatus.FAIL
    assert data_trunc is None

    # 2. NaN coordinate
    b_nan = b1.copy()
    b_nan[0, 0, 2] = np.nan
    p_nan = tmp_path / "nan.stl"
    write_binary_stl(b_nan, p_nan)
    res_nan, _ = verify_stl_structure_and_quality(p_nan)
    assert res_nan.status == VerificationStatus.FAIL
    assert res_nan.metrics["nan_or_inf_triangles"] == 1

    # 3. Duplicate face
    p_dup = tmp_path / "dup.stl"
    write_binary_stl(np.concatenate([b1, b1[:1]], axis=0), p_dup)
    topo_dup, _ = verify_closed_shell_topology(read_binary_stl(p_dup))
    assert topo_dup.status == VerificationStatus.FAIL
    assert topo_dup.metrics["duplicate_faces"] == 1

    # 4. Bad stored normal (flipped stored normal while vertices remain CCW)
    p_nrm = tmp_path / "bad_normal.stl"
    bad_nrms = np.zeros((len(b1), 3), dtype=np.float32)
    bad_nrms[:, 2] = 1.0  # Wrong for bottom & walls
    write_binary_stl(b1, p_nrm, custom_normals=bad_nrms)
    res_nrm, _ = verify_stl_structure_and_quality(p_nrm)
    assert res_nrm.status == VerificationStatus.FAIL
    assert res_nrm.metrics["bad_stored_normals"] > 0
