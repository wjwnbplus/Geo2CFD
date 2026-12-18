"""Verification status machine, coverage accounting, and multi-axis audit contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

from geo2cfd.constants import REPORT_SCHEMA_VERSION


def _json_safe(value: Any, depth: int = 0) -> Any:
    """Keep error diagnostics serializable even for malformed nested inputs."""
    if depth > 64:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value if value.bit_length() <= 1023 else None
    if value is None or isinstance(value, str):
        return value
    return str(value)


class VerificationStatus(str, Enum):
    """Five distinct check and assessment states."""

    PASS = "PASS"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class AssessmentCategory(str, Enum):
    """Five orthogonal overall assessments (never conflate geometry with science)."""

    GEOMETRY_VALIDITY = "geometry_validity"
    TERRAIN_SUITABILITY = "terrain_suitability"
    INPUT_COMPLETENESS = "input_completeness"
    MODELING_FIDELITY = "modeling_fidelity"
    SOLVER_ACCEPTANCE = "solver_acceptance"


class VerificationLevel(str, Enum):
    QUICK = "quick"
    FULL = "full"
    PROFILE = "profile"


@dataclass(frozen=True)
class CoverageInfo:
    """Explicit sampling / exhaustiveness accounting for every verification check."""

    tested: int
    total: int
    sampling: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tested": int(self.tested),
            "total": int(self.total),
            "sampling": bool(self.sampling),
        }


@dataclass(frozen=True)
class CheckResult:
    """Single verification check result with coverage, tolerances, and findings."""

    check: str
    category: AssessmentCategory
    status: VerificationStatus
    coverage: CoverageInfo
    required_for_full: bool = True
    metrics: dict[str, Any] = field(default_factory=dict)
    tolerances: dict[str, Any] = field(default_factory=dict)
    findings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "category": self.category.value,
            "status": self.status.value,
            "required_for_full": bool(self.required_for_full),
            "coverage": self.coverage.to_dict(),
            "metrics": dict(self.metrics),
            "tolerances": dict(self.tolerances),
            "findings": list(self.findings),
        }


@dataclass(frozen=True)
class VerificationReport:
    """Complete independent verification report with global acceptance and five orthogonal assessments."""

    target_dir: str
    level: VerificationLevel
    profile: str | None
    checks: tuple[CheckResult, ...]
    assessments: dict[AssessmentCategory, VerificationStatus]
    overall_acceptance: VerificationStatus = VerificationStatus.PASS
    evidence_hashes: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0
    schema_version: str = REPORT_SCHEMA_VERSION

    @property
    def geometry_valid(self) -> bool:
        return self.assessments.get(AssessmentCategory.GEOMETRY_VALIDITY) == VerificationStatus.PASS

    @property
    def accepted(self) -> bool:
        return self.overall_acceptance == VerificationStatus.PASS

    def get_check(self, name: str) -> CheckResult | None:
        for c in self.checks:
            if c.check == name:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe({
            "schema_version": self.schema_version,
            "target_dir": self.target_dir,
            "level": self.level.value,
            "profile": self.profile,
            "overall_acceptance": self.overall_acceptance.value,
            "assessments": {k.value: v.value for k, v in self.assessments.items()},
            "evidence_hashes": dict(self.evidence_hashes),
            "elapsed_s": round(float(self.elapsed_s), 4),
            "checks": [c.to_dict() for c in self.checks],
        })
