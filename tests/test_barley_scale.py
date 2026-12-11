"""Unit tests for barley_scale: extreme magnitudes, sentinel isolation, and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from malt_steep_cal.barley_scale import BarleyScaleService, ScalerProfile
from malt_steep_cal.steep_intake import SteepBoxSample, SteepIntakeService


def _make_sample(
    seq: int,
    moisture: float | None = 44.0,
    temp: float | None = 16.5,
    turns: float | None = 3.0,
    co2: float | None = 1.35,
    oxygen: float | None = 120.0,
    padding: bool = False,
) -> SteepBoxSample:
    return SteepBoxSample(
        box_id=f"BOX-{seq:02d}",
        batch_lot="LOT-SCALE",
        sample_seq=seq,
        germination_hour=24.0 + seq,
        steep_moisture_pct=moisture,
        bed_air_temp_c=temp,
        turn_cycle_per_day=turns,
        co2_vol_pct=co2,
        oxygen_uptake_ml_kg_h=oxygen,
        extract_yield_pct=80.5,
        grain_mass_kg=0.0 if padding else 1000.0,
        is_padding=padding,
    )


class TestBarleyScale(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SteepIntakeService()
        self.profile = ScalerProfile(
            rule_version="v2026.04-pilsner",
            means=(44.0, 16.5, 3.0, 1.35, 120.0),
            stds=(2.0, 1.5, 0.5, 0.4, 20.0),
        )
        self.svc = BarleyScaleService(profiles=[self.profile])

    def test_missing_sentinels_are_isolated_and_imputed_to_zero_offset(self) -> None:
        batch = self.intake.ingest_batch(
            [
                _make_sample(1, moisture=-999.0, temp=None, turns=-9999.0, co2=float("nan"), oxygen=99999.0),
                _make_sample(2, moisture=46.0, temp=18.0, turns=3.5, co2=1.75, oxygen=140.0),
            ],
            rule_version="v2026.04-pilsner",
            shard_id="S-SENT",
        )
        vectors = self.svc.transform_batch(batch.records, rule_version="v2026.04-pilsner")
        self.assertEqual(vectors[0].missing_mask, (True, True, True, True, True))
        self.assertEqual(vectors[0].scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(vectors[1].missing_mask, (False, False, False, False, False))
        self.assertTrue(all(abs(v - 1.0) < 1e-12 for v in vectors[1].scaled_features))

    def test_extreme_high_magnitude_1e120_avoids_overflow(self) -> None:
        norm_hi = self.svc.safe_l2_norm([3.0e120, 4.0e120])
        self.assertTrue(math.isfinite(norm_hi))
        self.assertAlmostEqual(norm_hi / 1e120, 5.0, places=10)

        samples = [
            _make_sample(1, moisture=1.0e120, temp=2.0e120),
            _make_sample(2, moisture=3.0e120, temp=4.0e120),
        ]
        batch = self.intake.ingest_batch(samples, "v-hi", "S-HI")
        profile, report = self.svc.fit_robust_profile(batch.records, rule_version="v-hi")
        self.assertTrue(all(math.isfinite(s) for s in profile.stds))
        self.assertAlmostEqual(profile.means[0] / 1e120, 2.0, places=10)
        self.assertAlmostEqual(profile.stds[0] / 1e120, 1.0, places=10)
        self.assertEqual(report.active_sample_count, 2)

        scaled = self.svc.transform_batch(batch.records, rule_version="v-hi", profile_override=profile)
        self.assertAlmostEqual(scaled[0].scaled_features[0], -1.0, places=10)
        self.assertAlmostEqual(scaled[1].scaled_features[0], 1.0, places=10)

    def test_extreme_low_magnitude_1e_neg120_avoids_underflow(self) -> None:
        norm_lo = self.svc.safe_l2_norm([3.0e-120, 4.0e-120])
        self.assertTrue(math.isfinite(norm_lo) and norm_lo > 0.0)
        self.assertAlmostEqual(norm_lo / 1e-120, 5.0, places=10)

        samples = [
            _make_sample(1, co2=1.0e-120),
            _make_sample(2, co2=3.0e-120),
        ]
        batch = self.intake.ingest_batch(samples, "v-lo", "S-LO")
        profile, _ = self.svc.fit_robust_profile(batch.records, rule_version="v-lo", zero_variance_eps=1e-150)
        self.assertAlmostEqual(profile.stds[3] / 1e-120, 1.0, places=10)
        scaled = self.svc.transform_batch(batch.records, rule_version="v-lo", profile_override=profile)
        self.assertAlmostEqual(scaled[0].scaled_features[3], -1.0, places=10)
        self.assertAlmostEqual(scaled[1].scaled_features[3], 1.0, places=10)

    def test_zero_variance_column_uses_unit_scale_guard(self) -> None:
        samples = [
            _make_sample(1, moisture=44.5, turns=3.0),
            _make_sample(2, moisture=45.5, turns=3.0),
            _make_sample(3, moisture=46.5, turns=3.0),
        ]
        batch = self.intake.ingest_batch(samples, "v-zv", "S-ZV")
        profile, report = self.svc.fit_robust_profile(batch.records, rule_version="v-zv")
        self.assertIn(2, report.zero_variance_columns)
        self.assertEqual(profile.stds[2], 1.0)
        vectors = self.svc.transform_batch(batch.records, rule_version="v-zv", profile_override=profile)
        self.assertTrue(all(v.scaled_features[2] == 0.0 for v in vectors))

    def test_fit_robust_profile_ignores_padded_slots_and_sentinels(self) -> None:
        samples = [
            _make_sample(1, moisture=42.0),
            _make_sample(2, moisture=46.0),
            _make_sample(3, moisture=-999.0),
            _make_sample(4, moisture=99.0, padding=True),
        ]
        batch = self.intake.ingest_batch(samples, "v-pad", "S-PAD")
        profile, report = self.svc.fit_robust_profile(batch.records, rule_version="v-pad")
        self.assertAlmostEqual(profile.means[0], 44.0, places=12)
        self.assertAlmostEqual(profile.stds[0], 2.0, places=12)
        self.assertEqual(report.sentinel_hits[0], 1)

    def test_version_mismatch_and_unknown_version_raise(self) -> None:
        batch = self.intake.ingest_batch([_make_sample(1)], "v2026.04-pilsner", "S-V")
        with self.assertRaises(KeyError):
            self.svc.transform_batch(batch.records, rule_version="v-missing")
        with self.assertRaises(ValueError):
            self.svc.transform_record(batch.records[0], rule_version="v-other", profile_override=self.profile)


if __name__ == "__main__":
    unittest.main()
