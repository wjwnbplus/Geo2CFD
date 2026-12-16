"""Tests enforcing zero runtime imports from production modules inside geo2cfd.verify."""
from __future__ import annotations

import ast
import json
import pathlib

FORBIDDEN_PREFIXES = (
    "geo2cfd.geometry",
    "geo2cfd.terrain",
    "geo2cfd.fusion",
    "geo2cfd.regional",
    "geo2cfd.ingest",
    "geo2cfd.fetch",
    "geo2cfd.pipeline",
    "geo2cfd.export",
    "geo2cfd.artifacts",
    "geo2cfd.policies",
)


def test_verify_has_zero_production_runtime_imports() -> None:
    """Astra audit §6.2: verify/ must never import production geometry/terrain/fusion/regional code."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    verify_dir = repo_root / "src" / "geo2cfd" / "verify"
    py_files = sorted(verify_dir.rglob("*.py"))
    assert len(py_files) >= 7, "Expected all independent verify modules to exist"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(FORBIDDEN_PREFIXES):
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(FORBIDDEN_PREFIXES):
                    violations.append(f"{path.name}: from {mod} import ...")

    assert not violations, f"verify/ imported forbidden production modules: {violations}"


def test_r0_frozen_baseline_snapshot_present() -> None:
    """R0 gate: verify the read-only v3.1 baseline snapshot records 59 artifacts and 5 scripts."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    baseline_path = repo_root / "baselines" / "shenzhen_v3_1_reference.json"
    assert baseline_path.exists()
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["phase"] == "R0_frozen_reference_baseline"
    assert data["artifact_sha256_count"] == 59
    assert len(data["artifact_sha256"]) == 59
    assert len(data["frozen_script_sha256"]) == 5
    assert data["verification_summary"]["all_geometry_gates_passed"] is True
