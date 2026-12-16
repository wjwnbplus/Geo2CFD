"""Shared pytest fixtures for Geo2CFD test suite."""
from __future__ import annotations

import pathlib
import sys

# Ensure src/ is importable even before editable install
SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
