"""Contracts for extract-yield residual reconciliation, five-mode equivalence, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualAuditReport:
    """Pre-step and post-step weighted extract-yield residual and weight conservation report."""

    rule_version: str
    active_count: int
    pre_weighted_rmse: float
    post_weighted_rmse: float
    pre_weighted_mae: float
    post_weighted_mae: float
    pre_objective: float
    post_objective: float
    objective_delta: float
    objective_monotone: bool
    weight_conserved: bool
    weight_conservation_error: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EquivalenceModeResult:
    """Captured output of one execution schedule mode."""

    mode: str
    micro_batch_count: int
    summary_digest: str
    weights: tuple[float, ...]
    bias: float
    pre_loss: float
    post_loss: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and uneven-shard modes."""

    rule_version: str
    modes: tuple[EquivalenceModeResult, ...]
    all_digests_equal: bool
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "all_digests_equal": self.all_digests_equal,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_loss_diff": self.max_loss_diff,
            "passed": self.passed,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Linear-complexity throughput, latency, and peak memory metrics."""

    rule_version: str
    box_count: int
    chunk_size: int
    chunk_count: int
    active_count: int
    elapsed_ms: float
    boxes_per_sec: float
    p95_ms: float
    peak_kb: float
    summary_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["elapsed_ms"] = round(self.elapsed_ms, 3)
        data["boxes_per_sec"] = round(self.boxes_per_sec, 2)
        data["p95_ms"] = round(self.p95_ms, 4)
        data["peak_kb"] = round(self.peak_kb, 2)
        return data
