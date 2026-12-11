"""Contracts for deterministic sufficient statistics and anchor-shifted second moments."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from typing import Any


def _quantize_dec(value: Decimal, places: str = "1e-18") -> str:
    quant = value.quantize(Decimal(places))
    if quant == 0:
        quant = Decimal("0").quantize(Decimal(places))
    return format(quant, "f")


@dataclass(frozen=True)
class MomentVectorSummary:
    """High-precision weighted mean and centered second moment for a 1D series."""

    count: int
    total_weight: Decimal
    anchor: Decimal
    weighted_mean: Decimal
    centered_m2: Decimal

    @property
    def weighted_variance(self) -> float:
        if self.total_weight <= 0:
            return 0.0
        return float(self.centered_m2 / self.total_weight)

    @property
    def mean_float(self) -> float:
        return float(self.weighted_mean)


@dataclass(frozen=True)
class ShardFoldSummary:
    """Order-invariant sufficient statistics for weighted ridge regression over germination boxes."""

    rule_version: str
    feature_dim: int
    active_count: int
    skipped_count: int
    total_weight: Decimal
    sum_wx: tuple[Decimal, ...]
    sum_wy: Decimal
    sum_wy2: Decimal
    gram_xtwx: tuple[tuple[Decimal, ...], ...]
    rhs_xtwy: tuple[Decimal, ...]
    feature_means: tuple[Decimal, ...]
    feature_m2: tuple[Decimal, ...]

    @classmethod
    def empty(cls, rule_version: str, feature_dim: int) -> "ShardFoldSummary":
        zero = Decimal(0)
        zeros = tuple(zero for _ in range(feature_dim))
        zero_mat = tuple(tuple(zero for _ in range(feature_dim)) for _ in range(feature_dim))
        return cls(
            rule_version=rule_version,
            feature_dim=feature_dim,
            active_count=0,
            skipped_count=0,
            total_weight=zero,
            sum_wx=zeros,
            sum_wy=zero,
            sum_wy2=zero,
            gram_xtwx=zero_mat,
            rhs_xtwy=zeros,
            feature_means=zeros,
            feature_m2=zeros,
        )

    def feature_variances(self) -> tuple[float, ...]:
        if self.total_weight <= 0:
            return tuple(0.0 for _ in range(self.feature_dim))
        return tuple(float(m2 / self.total_weight) for m2 in self.feature_m2)

    def canonical_digest(self) -> str:
        payload = {
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "total_weight": _quantize_dec(self.total_weight),
            "sum_wx": [_quantize_dec(v) for v in self.sum_wx],
            "sum_wy": _quantize_dec(self.sum_wy),
            "sum_wy2": _quantize_dec(self.sum_wy2),
            "gram_xtwx": [[_quantize_dec(v) for v in row] for row in self.gram_xtwx],
            "rhs_xtwy": [_quantize_dec(v) for v in self.rhs_xtwy],
            "feature_m2": [_quantize_dec(v) for v in self.feature_m2],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_float_summary(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "skipped_count": self.skipped_count,
            "total_weight": float(self.total_weight),
            "feature_means": [float(v) for v in self.feature_means],
            "feature_variances": list(self.feature_variances()),
            "digest": self.canonical_digest(),
        }
