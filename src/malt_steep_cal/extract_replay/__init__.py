"""Residual conservation auditing, five-mode reorder equivalence verification, and O(N) benchmarking."""

from .contracts import (
    BenchmarkReport,
    EquivalenceModeResult,
    FiveModeEquivalenceReport,
    ResidualAuditReport,
)
from .service import ExtractReplayService

__all__ = [
    "BenchmarkReport",
    "EquivalenceModeResult",
    "FiveModeEquivalenceReport",
    "ResidualAuditReport",
    "ExtractReplayService",
]
