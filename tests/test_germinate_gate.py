"""Unit tests for germinate_gate: stall quarantine, physical bounds, and winter barley retention."""

from __future__ import annotations

import unittest

from malt_steep_cal.barley_scale import BarleyScaleService, ScalerProfile
from malt_steep_cal.germinate_gate import GerminateGateService
from malt_steep_cal.steep_intake import SteepBoxSample, SteepIntakeService


def _box(
    seq: int,
    moisture: float = 44.5,
    temp: float = 16.5,
    turns: float = 3.0,
    co2: float = 1.4,
    oxygen: float = 122.0,
    hour: float = 48.0,
    extract: float = 80.8,
    cultivar: str = "pilsner_spring",
    mass: float = 1200.0,
    padding: bool = False,
) -> SteepBoxSample:
    return SteepBoxSample(
        box_id=f"BOX-{seq:02d}",
        batch_lot="LOT-GATE",
        sample_seq=seq,
        germination_hour=hour,
        steep_moisture_pct=moisture,
        bed_air_temp_c=temp,
        turn_cycle_per_day=turns,
        co2_vol_pct=co2,
        oxygen_uptake_ml_kg_h=oxygen,
        extract_yield_pct=extract,
        grain_mass_kg=0.0 if padding else mass,
        barley_cultivar=cultivar,
        is_padding=padding,
    )


class TestGerminateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SteepIntakeService()
        self.scaler = BarleyScaleService(
            profiles=[
                ScalerProfile(
                    rule_version="v2026.04-pilsner",
                    means=(44.2, 16.5, 3.0, 1.35, 118.0),
                    stds=(2.4, 1.8, 0.85, 0.45, 22.0),
                )
            ]
        )
        self.gate = GerminateGateService()

    def _run_gate(self, samples: list[SteepBoxSample]):
        batch = self.intake.ingest_batch(samples, "v2026.04-pilsner", "S-G")
        vecs = self.scaler.transform_batch(batch.records, "v2026.04-pilsner")
        return self.gate.evaluate_batch(vecs)

    def test_turner_stall_with_co2_spike_is_quarantined_to_zero_weight(self) -> None:
        decisions, summary = self._run_gate([_box(1, turns=0.1, co2=6.4)])
        self.assertEqual(decisions[0].status, "quarantined")
        self.assertEqual(decisions[0].effective_weight, 0.0)
        self.assertEqual(decisions[0].reason, "turner_stall_co2_spike")
        self.assertEqual(summary.quarantined_count, 1)

    def test_winter_high_protein_long_tail_cultivar_is_retained_at_full_weight(self) -> None:
        winter = _box(
            2,
            moisture=50.2,
            temp=15.6,
            turns=3.4,
            co2=2.8,
            oxygen=215.0,
            hour=126.0,
            cultivar="winter_high_protein",
            mass=1400.0,
        )
        decisions, summary = self._run_gate([winter])
        self.assertEqual(decisions[0].status, "long_tail_retained")
        self.assertEqual(decisions[0].weight_factor, 1.0)
        self.assertAlmostEqual(decisions[0].effective_weight, 1.4, places=12)
        self.assertEqual(summary.long_tail_retained_count, 1)

    def test_physical_bound_violations_quarantine_impossible_sensor_values(self) -> None:
        decisions, summary = self._run_gate([
            _box(3, moisture=72.0),
            _box(4, extract=40.0),
        ])
        self.assertTrue(all(d.status == "quarantined" for d in decisions))
        self.assertEqual(summary.quarantined_count, 2)
        self.assertEqual(summary.effective_active_weight, 0.0)

    def test_thermal_hotspot_is_degraded_without_full_quarantine(self) -> None:
        decisions, summary = self._run_gate([_box(5, temp=30.4, mass=1000.0)])
        self.assertEqual(decisions[0].status, "degraded")
        self.assertAlmostEqual(decisions[0].weight_factor, 0.2, places=12)
        self.assertAlmostEqual(decisions[0].effective_weight, 0.2, places=12)
        self.assertAlmostEqual(summary.degraded_lost_weight, 0.8, places=12)

    def test_weight_conservation_across_mixed_statuses_and_padded_slots(self) -> None:
        samples = [
            _box(1, mass=1000.0),
            _box(2, moisture=49.5, hour=122.0, oxygen=205.0, cultivar="winter_high_protein", mass=1500.0),
            _box(3, temp=30.2, mass=1000.0),
            _box(4, turns=0.0, co2=6.8, mass=1200.0),
            _box(5, padding=True),
        ]
        _, summary = self._run_gate(samples)
        reconstructed = (
            summary.effective_active_weight
            + summary.quarantined_weight
            + summary.degraded_lost_weight
        )
        self.assertAlmostEqual(summary.eligible_input_weight, reconstructed, places=12)
        self.assertEqual(summary.inactive_count, 1)

    def test_winter_cultivar_still_quarantined_if_turner_stalls(self) -> None:
        stalled_winter = _box(
            6,
            moisture=49.5,
            turns=0.0,
            co2=6.5,
            cultivar="winter_high_protein",
        )
        decisions, _ = self._run_gate([stalled_winter])
        self.assertEqual(decisions[0].status, "quarantined")
        self.assertEqual(decisions[0].effective_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
