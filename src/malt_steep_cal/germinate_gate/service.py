"""Service for isolating stalled/corrupted germination boxes while preserving long-tail cultivars."""

from __future__ import annotations

from typing import Sequence

from malt_steep_cal.barley_scale.contracts import ScaledBoxVector
from malt_steep_cal.steep_intake.contracts import FEATURE_NAMES

from .contracts import CultivarEnvelope, GateDecision, GateSummary, GrainLimitsConfig


class GerminateGateService:
    """Applies physical bounds, turner-stall quarantine, and cultivar long-tail policies."""

    def __init__(self, config: GrainLimitsConfig | None = None) -> None:
        self._config = config or GrainLimitsConfig()

    @property
    def config(self) -> GrainLimitsConfig:
        return self._config

    def _check_physical_bounds(self, vector: ScaledBoxVector) -> str | None:
        raw = vector.raw_sample
        for idx, (name, val) in enumerate(zip(FEATURE_NAMES, raw.feature_values())):
            if vector.missing_mask[idx] or val is None:
                continue
            bounds = self._config.physical_bounds.get(name)
            if bounds is not None and (val < bounds[0] or val > bounds[1]):
                return f"physical_bound_violation:{name}={val:.4g}"
        t_bounds = self._config.physical_bounds.get("extract_yield_pct")
        if t_bounds is not None and (raw.extract_yield_pct < t_bounds[0] or raw.extract_yield_pct > t_bounds[1]):
            return f"physical_bound_violation:extract_yield_pct={raw.extract_yield_pct:.4g}"
        return None

    def _is_turner_stalled(self, vector: ScaledBoxVector) -> bool:
        if vector.missing_mask[2] or vector.missing_mask[3]:
            return False
        turn_rate, co2_pct = vector.raw_sample.turn_cycle_per_day, vector.raw_sample.co2_vol_pct
        if turn_rate is None or co2_pct is None:
            return False
        return turn_rate < self._config.min_turn_cycle_active and co2_pct >= self._config.co2_stall_spike_pct

    def _matches_long_tail_cultivar(self, vector: ScaledBoxVector) -> CultivarEnvelope | None:
        envelope = self._config.long_tail_cultivars.get(vector.barley_cultivar)
        if envelope is None:
            return None
        raw = vector.raw_sample
        moisture = None if vector.missing_mask[0] else raw.steep_moisture_pct
        temp = None if vector.missing_mask[1] else raw.bed_air_temp_c
        turn = None if vector.missing_mask[2] else raw.turn_cycle_per_day
        co2 = None if vector.missing_mask[3] else raw.co2_vol_pct
        oxygen = None if vector.missing_mask[4] else raw.oxygen_uptake_ml_kg_h
        if (temp is not None and temp >= self._config.temp_hotspot_c) or (
            turn is not None and turn < self._config.min_turn_cycle_active
        ):
            return None
        if (
            (moisture is not None and moisture > envelope.steep_moisture_max_pct)
            or (co2 is not None and co2 > envelope.co2_vol_max_pct)
            or (oxygen is not None and oxygen > envelope.oxygen_uptake_max)
            or raw.germination_hour > envelope.germination_hour_max
        ):
            return None
        elevated = (
            (moisture is not None and moisture >= 47.0)
            or (oxygen is not None and oxygen >= 165.0)
            or raw.germination_hour >= 108.0
            or (co2 is not None and co2 >= 2.2)
        )
        return envelope if elevated else None

    def _is_degraded_hotspot(self, vector: ScaledBoxVector) -> str | None:
        raw = vector.raw_sample
        if not vector.missing_mask[1] and raw.bed_air_temp_c is not None and raw.bed_air_temp_c >= self._config.temp_hotspot_c:
            return f"bed_air_hotspot:{raw.bed_air_temp_c:.2f}C"
        if not vector.missing_mask[3] and raw.co2_vol_pct is not None and raw.co2_vol_pct >= self._config.elevated_co2_warn_pct:
            return f"elevated_co2_bed:{raw.co2_vol_pct:.2f}%"
        return None

    def evaluate_vector(self, vector: ScaledBoxVector) -> GateDecision:
        if not vector.active_mask or vector.base_weight <= 0.0:
            return GateDecision(vector, "masked_inactive", 0.0, 0.0, "inactive_or_empty_slot")
        if self._is_turner_stalled(vector):
            f = self._config.quarantine_weight_factor
            return GateDecision(vector, "quarantined", f, vector.base_weight * f, "turner_stall_co2_spike")
        bound_err = self._check_physical_bounds(vector)
        if bound_err is not None:
            f = self._config.quarantine_weight_factor
            return GateDecision(vector, "quarantined", f, vector.base_weight * f, bound_err)
        envelope = self._matches_long_tail_cultivar(vector)
        if envelope is not None:
            return GateDecision(vector, "long_tail_retained", 1.0, vector.base_weight, f"cultivar_long_tail_preserved:{envelope.cultivar_name}")
        degraded_reason = self._is_degraded_hotspot(vector)
        if degraded_reason is not None:
            f = self._config.degraded_weight_factor
            return GateDecision(vector, "degraded", f, vector.base_weight * f, degraded_reason)
        return GateDecision(vector, "accepted", 1.0, vector.base_weight, "nominal_germination")

    def evaluate_batch(self, vectors: Sequence[ScaledBoxVector]) -> tuple[tuple[GateDecision, ...], GateSummary]:
        decisions: list[GateDecision] = []
        eligible_w = effective_w = quarantined_w = degraded_lost_w = 0.0
        counts = {"accepted": 0, "long_tail_retained": 0, "degraded": 0, "quarantined": 0, "masked_inactive": 0}
        for vec in vectors:
            dec = self.evaluate_vector(vec)
            decisions.append(dec)
            counts[dec.status] += 1
            if dec.status == "masked_inactive":
                continue
            eligible_w += vec.base_weight
            effective_w += dec.effective_weight
            if dec.status == "quarantined":
                quarantined_w += vec.base_weight - dec.effective_weight
            elif dec.status == "degraded":
                degraded_lost_w += vec.base_weight - dec.effective_weight
        summary = GateSummary(
            eligible_w, effective_w, quarantined_w, degraded_lost_w,
            counts["accepted"], counts["long_tail_retained"],
            counts["degraded"], counts["quarantined"], counts["masked_inactive"],
        )
        return tuple(decisions), summary
