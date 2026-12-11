"""Contracts for germination box anomaly gating and long-tail cultivar policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from malt_steep_cal.barley_scale.contracts import ScaledBoxVector


@dataclass(frozen=True)
class CultivarEnvelope:
    """Allowed elevated operating envelope for specialty barley cultivars."""

    cultivar_name: str
    steep_moisture_max_pct: float
    co2_vol_max_pct: float
    oxygen_uptake_max: float
    germination_hour_max: float


@dataclass(frozen=True)
class GrainLimitsConfig:
    """Physical bounds, stall thresholds, and cultivar envelopes for gating."""

    physical_bounds: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "steep_moisture_pct": (18.0, 58.0),
            "bed_air_temp_c": (6.0, 34.0),
            "turn_cycle_per_day": (0.5, 12.0),
            "co2_vol_pct": (0.02, 7.5),
            "oxygen_uptake_ml_kg_h": (15.0, 360.0),
            "extract_yield_pct": (55.0, 92.0),
        }
    )
    min_turn_cycle_active: float = 0.5
    co2_stall_spike_pct: float = 5.8
    temp_hotspot_c: float = 29.5
    elevated_co2_warn_pct: float = 4.2
    quarantine_weight_factor: float = 0.0
    degraded_weight_factor: float = 0.2
    long_tail_cultivars: Mapping[str, CultivarEnvelope] = field(
        default_factory=lambda: {
            "winter_high_protein": CultivarEnvelope(
                cultivar_name="winter_high_protein",
                steep_moisture_max_pct=52.5,
                co2_vol_max_pct=3.4,
                oxygen_uptake_max=260.0,
                germination_hour_max=138.0,
            ),
            "munich_amber": CultivarEnvelope(
                cultivar_name="munich_amber",
                steep_moisture_max_pct=50.0,
                co2_vol_max_pct=3.1,
                oxygen_uptake_max=240.0,
                germination_hour_max=136.0,
            ),
        }
    )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GrainLimitsConfig":
        raw_bounds = payload.get("physical_bounds", {})
        bounds = {k: (float(v[0]), float(v[1])) for k, v in raw_bounds.items()}
        stall = payload.get("stall_rules", {})
        cultivars: dict[str, CultivarEnvelope] = {}
        for name, cfg in payload.get("long_tail_cultivars", {}).items():
            cultivars[str(name)] = CultivarEnvelope(
                cultivar_name=str(name),
                steep_moisture_max_pct=float(cfg["steep_moisture_max_pct"]),
                co2_vol_max_pct=float(cfg["co2_vol_max_pct"]),
                oxygen_uptake_max=float(cfg["oxygen_uptake_max"]),
                germination_hour_max=float(cfg["germination_hour_max"]),
            )
        return cls(
            physical_bounds=bounds or cls().physical_bounds,
            min_turn_cycle_active=float(stall.get("min_turn_cycle_active", 0.5)),
            co2_stall_spike_pct=float(stall.get("co2_stall_spike_pct", 5.8)),
            temp_hotspot_c=float(stall.get("temp_hotspot_c", 29.5)),
            quarantine_weight_factor=float(stall.get("quarantine_weight_factor", 0.0)),
            degraded_weight_factor=float(stall.get("degraded_weight_factor", 0.2)),
            long_tail_cultivars=cultivars or cls().long_tail_cultivars,
        )


@dataclass(frozen=True)
class GateDecision:
    """Per-box gating outcome and adjusted sample weight."""

    vector: ScaledBoxVector
    status: str
    weight_factor: float
    effective_weight: float
    reason: str


@dataclass(frozen=True)
class GateSummary:
    """Batch-level gating totals with exact weight conservation breakdown."""

    eligible_input_weight: float
    effective_active_weight: float
    quarantined_weight: float
    degraded_lost_weight: float
    accepted_count: int
    long_tail_retained_count: int
    degraded_count: int
    quarantined_count: int
    inactive_count: int
