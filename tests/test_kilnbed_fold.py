"""Unit tests for kilnbed_fold: 50-digit pairwise reduction, shifted 1e9+delta moments, and parity."""

from __future__ import annotations

import random
import unittest

from malt_steep_cal.barley_scale import BarleyScaleService, ScalerProfile
from malt_steep_cal.germinate_gate import GerminateGateService
from malt_steep_cal.kilnbed_fold import KilnbedFoldService
from malt_steep_cal.steep_intake import SteepBoxSample, SteepIntakeService


def _samples(n: int = 18) -> list[SteepBoxSample]:
    rng = random.Random(77)
    out = []
    for i in range(n):
        out.append(
            SteepBoxSample(
                box_id=f"BOX-{(i % 6) + 1:02d}",
                batch_lot="LOT-FOLD",
                sample_seq=i,
                germination_hour=10.0 + i * 4.5,
                steep_moisture_pct=43.0 + rng.uniform(-1.8, 2.2),
                bed_air_temp_c=16.0 + rng.uniform(-1.2, 1.5),
                turn_cycle_per_day=3.0 + rng.uniform(-0.5, 0.8),
                co2_vol_pct=1.3 + rng.uniform(-0.2, 0.3),
                oxygen_uptake_ml_kg_h=115.0 + rng.uniform(-15.0, 25.0),
                extract_yield_pct=80.0 + rng.uniform(-1.5, 1.8),
                grain_mass_kg=1000.0 + (i % 5) * 125.0,
            )
        )
    return out


class TestKilnbedFold(unittest.TestCase):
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
        self.folder = KilnbedFoldService(decimal_precision=50)

    def _to_decisions(self, samples: list[SteepBoxSample]):
        batch = self.intake.ingest_batch(samples, "v2026.04-pilsner", "S-FOLD")
        vecs = self.scaler.transform_batch(batch.records, "v2026.04-pilsner")
        decisions, _ = self.gate.evaluate_batch(vecs)
        return decisions

    def test_anchor_shifted_reduction_resists_1e9_plus_delta_cancellation(self) -> None:
        base = 1_000_000_000.0
        deltas = [0.001, 0.002, 0.003, 0.004, 0.005]
        series = [(base + d, 1.0) for d in deltas]
        full = self.folder.fold_shifted_series(series)
        expected_var = 2.0e-6
        self.assertAlmostEqual(full.weighted_variance, expected_var, places=15)

        left = self.folder.fold_shifted_series(series[:2])
        right = self.folder.fold_shifted_series(series[2:])
        merged = self.folder.merge_moment_summaries(left, right)
        self.assertAlmostEqual(merged.weighted_variance, expected_var, places=15)
        self.assertAlmostEqual(merged.mean_float, base + 0.003, places=12)

    def test_single_micro_full_and_tree_fold_produce_identical_digest(self) -> None:
        decisions = self._to_decisions(_samples(17))
        full = self.folder.fold_decisions(decisions, "v2026.04-pilsner")
        singles = [self.folder.fold_decisions([d], "v2026.04-pilsner") for d in decisions]
        merged_single = self.folder.fold_shard_tree(singles, "v2026.04-pilsner")
        micros = [
            self.folder.fold_decisions(decisions[i : i + 4], "v2026.04-pilsner")
            for i in range(0, len(decisions), 4)
        ]
        merged_micro = self.folder.fold_shard_tree(micros, "v2026.04-pilsner")

        self.assertEqual(full.canonical_digest(), merged_single.canonical_digest())
        self.assertEqual(full.canonical_digest(), merged_micro.canonical_digest())
        for a, b in zip(full.feature_variances(), merged_single.feature_variances()):
            self.assertAlmostEqual(a, b, places=14)

    def test_shuffled_order_folding_matches_sorted_full_batch(self) -> None:
        raw = _samples(16)
        dec_a = self._to_decisions(raw)
        raw_shuf = list(raw)
        random.Random(999).shuffle(raw_shuf)
        dec_b = self._to_decisions(raw_shuf)

        sum_a = self.folder.fold_decisions(dec_a, "v2026.04-pilsner")
        sum_b = self.folder.fold_decisions(dec_b, "v2026.04-pilsner")
        self.assertEqual(sum_a.canonical_digest(), sum_b.canonical_digest())

    def test_empty_and_quarantined_slots_never_dilute_fold_statistics(self) -> None:
        clean = _samples(10)
        padded = list(clean) + [
            SteepBoxSample("PAD-1", "LOT-FOLD", 90, 20.0, 44.0, 16.0, 3.0, 1.3, 120.0, 80.0, grain_mass_kg=0.0, is_padding=True),
            SteepBoxSample("STALL-1", "LOT-FOLD", 91, 22.0, 44.0, 16.0, 0.0, 6.9, 120.0, 65.0, grain_mass_kg=1500.0),
        ]
        sum_clean = self.folder.fold_decisions(self._to_decisions(clean), "v2026.04-pilsner")
        sum_padded = self.folder.fold_decisions(self._to_decisions(padded), "v2026.04-pilsner")
        self.assertEqual(sum_clean.canonical_digest(), sum_padded.canonical_digest())
        self.assertEqual(sum_padded.skipped_count, 2)

    def test_merge_empty_summary_is_identity(self) -> None:
        decisions = self._to_decisions(_samples(6))
        valid = self.folder.fold_decisions(decisions, "v2026.04-pilsner")
        empty = self.folder.fold_decisions([], "v2026.04-pilsner")
        self.assertEqual(self.folder.merge_summaries(empty, valid).canonical_digest(), valid.canonical_digest())
        self.assertEqual(self.folder.merge_summaries(valid, empty).canonical_digest(), valid.canonical_digest())

    def test_cross_version_merge_raises_value_error(self) -> None:
        s1 = self.folder.fold_decisions([], "v2026.04-pilsner")
        s2 = self.folder.fold_decisions([], "v2026.05-winter")
        with self.assertRaises(ValueError):
            self.folder.merge_summaries(s1, s2)


if __name__ == "__main__":
    unittest.main()
