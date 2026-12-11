"""Data contracts for germination box intake and slot masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

FEATURE_NAMES: tuple[str, ...] = (
    "steep_moisture_pct",
    "bed_air_temp_c",
    "turn_cycle_per_day",
    "co2_vol_pct",
    "oxygen_uptake_ml_kg_h",
)

CanonicalKey = tuple[str, str, int, int]


@dataclass(frozen=True)
class SteepWindow:
    """Half-open germination cycle window [start_h, end_h)."""

    start_h: float = 0.0
    end_h: float = 144.0

    def __post_init__(self) -> None:
        if self.end_h <= self.start_h:
            raise ValueError(f"Invalid steep window: end_h ({self.end_h}) <= start_h ({self.start_h})")

    def contains(self, germination_hour: float) -> bool:
        return self.start_h <= germination_hour < self.end_h


@dataclass(frozen=True)
class SteepBoxSample:
    """Raw sensor sample from a single germination box slot."""

    box_id: str
    batch_lot: str
    sample_seq: int
    germination_hour: float
    steep_moisture_pct: float | None
    bed_air_temp_c: float | None
    turn_cycle_per_day: float | None
    co2_vol_pct: float | None
    oxygen_uptake_ml_kg_h: float | None
    extract_yield_pct: float
    grain_mass_kg: float = 1200.0
    barley_cultivar: str = "pilsner_spring"
    chamber_state: str = "active"
    is_padding: bool = False

    def canonical_key(self) -> CanonicalKey:
        hour_ms = int(round(self.germination_hour * 1000.0))
        return (self.box_id.strip(), self.batch_lot.strip(), hour_ms, int(self.sample_seq))

    def feature_values(self) -> tuple[float | None, ...]:
        return (
            self.steep_moisture_pct,
            self.bed_air_temp_c,
            self.turn_cycle_per_day,
            self.co2_vol_pct,
            self.oxygen_uptake_ml_kg_h,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "box_id": self.box_id,
            "batch_lot": self.batch_lot,
            "sample_seq": self.sample_seq,
            "germination_hour": self.germination_hour,
            "steep_moisture_pct": self.steep_moisture_pct,
            "bed_air_temp_c": self.bed_air_temp_c,
            "turn_cycle_per_day": self.turn_cycle_per_day,
            "co2_vol_pct": self.co2_vol_pct,
            "oxygen_uptake_ml_kg_h": self.oxygen_uptake_ml_kg_h,
            "extract_yield_pct": self.extract_yield_pct,
            "grain_mass_kg": self.grain_mass_kg,
            "barley_cultivar": self.barley_cultivar,
            "chamber_state": self.chamber_state,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SteepBoxSample":
        def _opt_float(key: str) -> float | None:
            val = payload.get(key)
            if val is None or val == "":
                return None
            return float(val)

        return cls(
            box_id=str(payload.get("box_id", "")).strip(),
            batch_lot=str(payload.get("batch_lot", "LOT-DEFAULT")).strip(),
            sample_seq=int(payload.get("sample_seq", 0)),
            germination_hour=float(payload.get("germination_hour", 0.0)),
            steep_moisture_pct=_opt_float("steep_moisture_pct"),
            bed_air_temp_c=_opt_float("bed_air_temp_c"),
            turn_cycle_per_day=_opt_float("turn_cycle_per_day"),
            co2_vol_pct=_opt_float("co2_vol_pct"),
            oxygen_uptake_ml_kg_h=_opt_float("oxygen_uptake_ml_kg_h"),
            extract_yield_pct=float(payload.get("extract_yield_pct", 0.0)),
            grain_mass_kg=float(payload.get("grain_mass_kg", 1200.0)),
            barley_cultivar=str(payload.get("barley_cultivar", "pilsner_spring")).strip(),
            chamber_state=str(payload.get("chamber_state", "active")).strip().lower(),
            is_padding=bool(payload.get("is_padding", False)),
        )


@dataclass(frozen=True)
class MaskedSample:
    """Intake-evaluated sample with explicit active mask and mass weight."""

    sample: SteepBoxSample
    canonical_key: CanonicalKey
    active_mask: bool
    base_weight: float
    drop_reason: str = ""


@dataclass(frozen=True)
class IntakeBatch:
    """Normalized intake batch after window clipping, slot masking, and canonical sort."""

    rule_version: str
    shard_id: str
    window: SteepWindow
    records: tuple[MaskedSample, ...]
    active_count: int
    padded_count: int
    window_clipped_count: int
    duplicate_collapsed_count: int
    total_raw_weight: float
    active_weight: float
