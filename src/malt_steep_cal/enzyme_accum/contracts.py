"""Contracts for version-locked ridge parameters and micro-batch gradient step outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


class RuleVersionMismatchError(ValueError):
    """Raised when a micro-batch rule version does not match the locked accumulator version."""


@dataclass(frozen=True)
class ModelParameters:
    """Immutable ridge regression parameter snapshot bound to a malting rule version."""

    rule_version: str
    weights: tuple[float, ...]
    bias: float
    ridge_alpha: float = 0.08
    learning_rate: float = 0.18
    max_grad_norm: float = 12.5

    def predict(self, scaled_features: Sequence[float]) -> float:
        if len(scaled_features) != len(self.weights):
            raise ValueError(
                f"Feature dim mismatch: expected {len(self.weights)}, got {len(scaled_features)}"
            )
        return self.bias + sum(w * float(x) for w, x in zip(self.weights, scaled_features))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "ridge_alpha": self.ridge_alpha,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
        }


@dataclass(frozen=True)
class GradientStepResult:
    """Audit record of a finalized weighted ridge gradient accumulation step."""

    rule_version: str
    micro_batch_count: int
    active_sample_count: int
    total_weight: float
    pre_loss: float
    post_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weights_grad: tuple[float, ...]
    bias_grad: float
    before_params: ModelParameters
    after_params: ModelParameters
    summary_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "micro_batch_count": self.micro_batch_count,
            "active_sample_count": self.active_sample_count,
            "total_weight": self.total_weight,
            "pre_loss": self.pre_loss,
            "post_loss": self.post_loss,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "weights_grad": list(self.weights_grad),
            "bias_grad": self.bias_grad,
            "before_params": self.before_params.to_dict(),
            "after_params": self.after_params.to_dict(),
            "summary_digest": self.summary_digest,
        }
