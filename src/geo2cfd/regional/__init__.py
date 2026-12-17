"""Experimental opt-in regional thinning and residual-only Macdonald morphological roughness."""
from __future__ import annotations

from geo2cfd.regional.thinning import (
    MODEL_VARIANT_ID,
    SECTOR_DEGS,
    ProtectionAnchor,
    RegionalBudgetInfeasibleError,
    RegionalThinningConfig,
    RegionalThinningResult,
    compute_directional_projected_widths,
    macdonald_residual_roughness,
    run_experimental_regional_thinning,
)

__all__ = [
    "MODEL_VARIANT_ID",
    "ProtectionAnchor",
    "RegionalBudgetInfeasibleError",
    "RegionalThinningConfig",
    "RegionalThinningResult",
    "SECTOR_DEGS",
    "compute_directional_projected_widths",
    "macdonald_residual_roughness",
    "run_experimental_regional_thinning",
]
