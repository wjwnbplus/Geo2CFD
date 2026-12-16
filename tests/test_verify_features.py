"""Adversarial unit tests for exact piecewise-linear above-ground feature verification."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from geo2cfd.contracts.audit import VerificationStatus
from geo2cfd.verify.features import eval_segment_clearance_exact, verify_above_ground_features
from geo2cfd.verify.terrain import verify_terrain_stl
from tests.fixtures.synthetic import make_terrain_grid_stl, write_obj_segments


def test_astra_ridge_penetration_false_negative_is_caught_analytically(tmp_path: pathlib.Path) -> None:
    """Astra audit §6.1 demonstrated defect: 2 m ridge + 60 m horizontal segment at z = 1 m MUST FAIL!

    The legacy 7-sample verifier returned underground_length_m=0.0 and all_gates_passed=True.
    Our exact piecewise-linear verifier splits at every terrain triangle edge crossing and
    finds the exact -1.0 m penetration and exact underground chord length.
    """
    # Build a 60 m x 20 m terrain with a sharp 2 m ridge along x = 30 m (width 4 m: x=28..32)
    x = np.array([0.0, 28.0, 30.0, 32.0, 60.0])
    y = np.array([0.0, 20.0])
    z = np.array(
        [
            [0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0],
        ]
    )
    tp = tmp_path / "ridge_terrain.stl"
    make_terrain_grid_stl(x, y, z, tp)
    t_res, tmesh = verify_terrain_stl(tp)
    assert t_res.status == VerificationStatus.PASS and tmesh is not None

    # 60 m horizontal feature segment at y = 10 m, z = 1.0 m
    # Ridge rises linearly from z=0 at x=28 to z=2 at x=30, and falls to z=0 at x=32.
    # Therefore z_terrain > 1.0 on x in (29, 31) => exact underground length = 2.0 m, min clearance = -1.0 m!
    obj_path = tmp_path / "ridge_feature.obj"
    write_obj_segments([((0.0, 10.0, 1.0), (60.0, 10.0, 1.0))], obj_path)

    res = verify_above_ground_features(obj_path, tmesh, clearance_tol_m=2e-3)
    assert res.status == VerificationStatus.FAIL
    assert res.metrics["min_clearance_above_terrain_m"] == pytest.approx(-1.0, abs=1e-5)
    # Exact underground length where clearance < -0.002 m: 2.0 - 2*0.002 = 1.996 m
    assert res.metrics["underground_length_m"] == pytest.approx(1.996, abs=1e-3)
    assert res.metrics["underground_segments"] == 1


def test_sub_sample_narrow_ridge_penetration_caught(tmp_path: pathlib.Path) -> None:
    """Even a 0.2 m wide ridge completely between regular sample points is caught analytically."""
    x = np.array([0.0, 17.2, 17.3, 17.4, 100.0])
    y = np.array([0.0, 20.0])
    z = np.array(
        [
            [0.0, 0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0, 0.0],
        ]
    )
    tp = tmp_path / "needle_ridge.stl"
    make_terrain_grid_stl(x, y, z, tp)
    _, tmesh = verify_terrain_stl(tp)
    assert tmesh is not None

    seg_len, min_clr, ug_len, oob_len = eval_segment_clearance_exact(
        np.array([0.0, 10.0, 1.5]),
        np.array([100.0, 10.0, 1.5]),
        tmesh,
        clearance_tol_m=0.0,
    )
    assert seg_len == pytest.approx(100.0)
    assert oob_len == pytest.approx(0.0, abs=1e-9)
    assert min_clr == pytest.approx(-1.5, abs=1e-5)
    # Linear slope 3.0 / 0.1 = 30 m/m => z > 1.5 across half of 0.2 m = 0.1 m exact!
    assert ug_len == pytest.approx(0.1, abs=1e-4)


def test_valid_above_ground_and_shifted_features(tmp_path: pathlib.Path) -> None:
    """Valid horizontal/sloped/vertical above-ground features PASS; shifted/OOB features FAIL."""
    x = np.linspace(0.0, 100.0, 6)
    y = np.linspace(0.0, 100.0, 6)
    XX, YY = np.meshgrid(x, y)
    z = 0.1 * XX  # z rises from 0 at x=0 to 10 at x=100
    tp = tmp_path / "slope.stl"
    make_terrain_grid_stl(x, y, z, tp)
    _, tmesh = verify_terrain_stl(tp)
    assert tmesh is not None

    # Valid: roof eave at z=25, vertical corner rising from exact terrain z=2.0 up to 25.0
    p_ok = tmp_path / "ok.obj"
    write_obj_segments(
        [
            ((20.0, 20.0, 25.0), (60.0, 20.0, 25.0)),
            ((20.0, 20.0, 2.0), (20.0, 20.0, 25.0)),
            ((20.0, 20.0, 2.0), (60.0, 20.0, 6.0)),  # hugs exact terrain slope (clearance = 0)
        ],
        p_ok,
    )
    res_ok = verify_above_ground_features(p_ok, tmesh)
    assert res_ok.status == VerificationStatus.PASS, res_ok.findings
    assert res_ok.metrics["underground_length_m"] == 0.0

    # Shifted feature: drops 0.05 m below terrain slope
    p_shift = tmp_path / "shifted.obj"
    write_obj_segments([((20.0, 20.0, 1.95), (60.0, 20.0, 5.95))], p_shift)
    res_shift = verify_above_ground_features(p_shift, tmesh)
    assert res_shift.status == VerificationStatus.FAIL
    assert res_shift.metrics["min_clearance_above_terrain_m"] == pytest.approx(-0.05, abs=1e-4)

    # Out-of-bounds feature extending beyond x = 100
    p_oob = tmp_path / "oob.obj"
    write_obj_segments([((80.0, 20.0, 25.0), (120.0, 20.0, 25.0))], p_oob)
    res_oob = verify_above_ground_features(p_oob, tmesh)
    assert res_oob.status == VerificationStatus.FAIL
    assert res_oob.metrics["out_of_terrain_segments"] == 1
