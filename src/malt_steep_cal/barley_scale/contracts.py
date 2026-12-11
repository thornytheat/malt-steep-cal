"""Contracts for version-locked feature scaling and extreme-magnitude robustness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from malt_steep_cal.steep_intake.contracts import CanonicalKey, FEATURE_NAMES, SteepBoxSample


@dataclass(frozen=True)
class ScalerProfile:
    """Frozen per-rule-version scaling parameters and training hyperparameters."""

    rule_version: str
    means: tuple[float, ...]
    stds: tuple[float, ...]
    missing_sentinels: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    zero_variance_eps: float = 1e-12
    ridge_alpha: float = 0.08
    learning_rate: float = 0.18
    max_grad_norm: float = 12.5
    target_extract_pct: float = 81.2
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        dim = len(self.feature_names)
        if len(self.means) != dim or len(self.stds) != dim:
            raise ValueError(f"Profile {self.rule_version} must provide {dim} means and stds")
        if self.ridge_alpha < 0.0 or self.learning_rate <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError(f"Invalid optimization parameters in profile {self.rule_version}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "means": list(self.means),
            "stds": list(self.stds),
            "missing_sentinels": list(self.missing_sentinels),
            "zero_variance_eps": self.zero_variance_eps,
            "ridge_alpha": self.ridge_alpha,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
            "target_extract_pct": self.target_extract_pct,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScalerProfile":
        return cls(
            rule_version=str(payload["rule_version"]).strip(),
            means=tuple(float(v) for v in payload["means"]),
            stds=tuple(float(v) for v in payload["stds"]),
            missing_sentinels=tuple(
                float(v) for v in payload.get("missing_sentinels", (-999.0, -9999.0, 99999.0))
            ),
            zero_variance_eps=float(payload.get("zero_variance_eps", 1e-12)),
            ridge_alpha=float(payload.get("ridge_alpha", 0.08)),
            learning_rate=float(payload.get("learning_rate", 0.18)),
            max_grad_norm=float(payload.get("max_grad_norm", 12.5)),
            target_extract_pct=float(payload.get("target_extract_pct", 81.2)),
        )


@dataclass(frozen=True)
class ScaledBoxVector:
    """Standardized germination feature vector paired with missingness flags."""

    canonical_key: CanonicalKey
    rule_version: str
    active_mask: bool
    base_weight: float
    scaled_features: tuple[float, ...]
    missing_mask: tuple[bool, ...]
    target_extract: float
    barley_cultivar: str
    raw_sample: SteepBoxSample


@dataclass(frozen=True)
class ScaleStatsReport:
    """Summary of robust column statistics and sentinel isolation counts."""

    rule_version: str
    active_sample_count: int
    fitted_means: tuple[float, ...]
    fitted_stds: tuple[float, ...]
    zero_variance_columns: tuple[int, ...]
    sentinel_hits: tuple[int, ...]
    scale_factors: tuple[float, ...]
