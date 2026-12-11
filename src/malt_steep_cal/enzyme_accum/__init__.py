"""Version-locked weighted smooth ridge micro-batch gradient accumulation and norm clipping."""

from .contracts import (
    GradientStepResult,
    ModelParameters,
    RuleVersionMismatchError,
)
from .service import EnzymeAccumService

__all__ = [
    "GradientStepResult",
    "ModelParameters",
    "RuleVersionMismatchError",
    "EnzymeAccumService",
]
