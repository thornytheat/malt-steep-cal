"""Unit tests for enzyme_accum: micro-batch gradient parity, version reset, and norm clipping."""

from __future__ import annotations

import math
import unittest

from malt_steep_cal.barley_scale import BarleyScaleService, ScalerProfile
from malt_steep_cal.enzyme_accum import (
    EnzymeAccumService,
    ModelParameters,
    RuleVersionMismatchError,
)
from malt_steep_cal.germinate_gate import GerminateGateService
from malt_steep_cal.kilnbed_fold import KilnbedFoldService
from malt_steep_cal.steep_intake import SteepBoxSample, SteepIntakeService


def _dataset(count: int = 12, target_offset: float = 0.0) -> list[SteepBoxSample]:
    return [
        SteepBoxSample(
            box_id=f"BOX-{(i % 4) + 1:02d}",
            batch_lot="LOT-ACC",
            sample_seq=i,
            germination_hour=18.0 + i * 5.0,
            steep_moisture_pct=42.5 + (i % 5) * 1.1,
            bed_air_temp_c=15.0 + (i % 4) * 0.9,
            turn_cycle_per_day=2.6 + (i % 3) * 0.6,
            co2_vol_pct=1.1 + (i % 4) * 0.25,
            oxygen_uptake_ml_kg_h=105.0 + (i % 5) * 12.0,
            extract_yield_pct=80.0 + 0.3 * (i % 5) + target_offset,
            grain_mass_kg=1000.0 + (i % 3) * 200.0,
        )
        for i in range(count)
    ]


class TestEnzymeAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = SteepIntakeService()
        self.profile_v1 = ScalerProfile(
            rule_version="v2026.04-pilsner",
            means=(44.2, 16.5, 3.0, 1.35, 118.0),
            stds=(2.4, 1.8, 0.85, 0.45, 22.0),
        )
        self.profile_v2 = ScalerProfile(
            rule_version="v2026.05-winter",
            means=(46.8, 15.2, 3.6, 1.55, 134.0),
            stds=(2.9, 1.6, 0.9, 0.52, 26.0),
        )
        self.scaler = BarleyScaleService(profiles=[self.profile_v1, self.profile_v2])
        self.gate = GerminateGateService()
        self.folder = KilnbedFoldService(decimal_precision=50)
        self.init_params = ModelParameters(
            rule_version="v2026.04-pilsner",
            weights=(0.4, -0.2, 0.25, -0.3, 0.15),
            bias=78.0,
            ridge_alpha=0.08,
            learning_rate=0.18,
            max_grad_norm=12.5,
        )

    def _decisions(self, samples: list[SteepBoxSample], rule_version: str = "v2026.04-pilsner"):
        batch = self.intake.ingest_batch(samples, rule_version, "S-ACC")
        vecs = self.scaler.transform_batch(batch.records, rule_version)
        decisions, _ = self.gate.evaluate_batch(vecs)
        return decisions

    def test_micro_batch_accumulation_matches_full_batch_gradient_and_weights(self) -> None:
        decisions = self._decisions(_dataset(12))
        acc_full = EnzymeAccumService(self.init_params, self.folder)
        acc_full.accumulate_summary(self.folder.fold_decisions(decisions, "v2026.04-pilsner"))
        res_full = acc_full.finalize_step()

        acc_micro = EnzymeAccumService(self.init_params, self.folder)
        for i in range(0, len(decisions), 3):
            acc_micro.accumulate_summary(self.folder.fold_decisions(decisions[i : i + 3], "v2026.04-pilsner"))
        res_micro = acc_micro.finalize_step()

        self.assertEqual(res_full.summary_digest, res_micro.summary_digest)
        for w_a, w_b in zip(res_full.after_params.weights, res_micro.after_params.weights):
            self.assertAlmostEqual(w_a, w_b, places=14)
        self.assertAlmostEqual(res_full.after_params.bias, res_micro.after_params.bias, places=14)

    def test_rule_version_mismatch_raises_without_explicit_switch(self) -> None:
        acc = EnzymeAccumService(self.init_params, self.folder)
        v2_summary = self.folder.fold_decisions(self._decisions(_dataset(4), "v2026.05-winter"), "v2026.05-winter")
        with self.assertRaises(RuleVersionMismatchError):
            acc.accumulate_summary(v2_summary)

    def test_switch_rule_version_flushes_old_buffered_gradients(self) -> None:
        acc = EnzymeAccumService(self.init_params, self.folder)
        dec_v1 = self._decisions(_dataset(6), "v2026.04-pilsner")
        acc.accumulate_summary(self.folder.fold_decisions(dec_v1[:3], "v2026.04-pilsner"))
        acc.accumulate_summary(self.folder.fold_decisions(dec_v1[3:], "v2026.04-pilsner"))
        self.assertEqual(acc.micro_batch_count, 2)

        v2_params = ModelParameters(
            rule_version="v2026.05-winter",
            weights=(0.1, 0.1, 0.1, 0.1, 0.1),
            bias=79.5,
            ridge_alpha=0.12,
            learning_rate=0.15,
            max_grad_norm=10.0,
        )
        flushed = acc.switch_rule_version(v2_params)
        self.assertEqual(flushed, 2)
        self.assertEqual(acc.micro_batch_count, 0)
        self.assertEqual(acc.buffered_summary.active_count, 0)
        self.assertEqual(acc.active_rule_version, "v2026.05-winter")

    def test_gradient_norm_clipping_bounds_step_identically_across_batch_splits(self) -> None:
        tight_params = ModelParameters(
            rule_version="v2026.04-pilsner",
            weights=(0.4, -0.2, 0.25, -0.3, 0.15),
            bias=62.0,
            ridge_alpha=0.08,
            learning_rate=0.15,
            max_grad_norm=1.5,
        )
        decisions = self._decisions(_dataset(8, target_offset=5.0))
        acc_one = EnzymeAccumService(tight_params, self.folder)
        acc_one.accumulate_summary(self.folder.fold_decisions(decisions, "v2026.04-pilsner"))
        res_one = acc_one.finalize_step()

        acc_split = EnzymeAccumService(tight_params, self.folder)
        for d in decisions:
            acc_split.accumulate_summary(self.folder.fold_decisions([d], "v2026.04-pilsner"))
        res_split = acc_split.finalize_step()

        self.assertTrue(res_one.was_clipped)
        self.assertTrue(res_split.was_clipped)
        self.assertAlmostEqual(res_one.clipped_grad_norm, 1.5, places=12)
        self.assertAlmostEqual(res_split.clipped_grad_norm, 1.5, places=12)
        grad_l2 = math.sqrt(sum(g * g for g in res_one.weights_grad) + res_one.bias_grad ** 2)
        self.assertAlmostEqual(grad_l2, 1.5, places=12)
        for w1, w2 in zip(res_one.after_params.weights, res_split.after_params.weights):
            self.assertAlmostEqual(w1, w2, places=14)

    def test_ridge_objective_strictly_decreases_after_valid_step(self) -> None:
        decisions = self._decisions(_dataset(12))
        acc = EnzymeAccumService(self.init_params, self.folder)
        acc.accumulate_summary(self.folder.fold_decisions(decisions, "v2026.04-pilsner"))
        res = acc.finalize_step()
        self.assertLess(res.post_loss, res.pre_loss)

    def test_empty_accumulator_step_leaves_weights_unchanged(self) -> None:
        acc = EnzymeAccumService(self.init_params, self.folder)
        res = acc.finalize_step()
        self.assertEqual(res.active_sample_count, 0)
        self.assertEqual(res.after_params.weights, self.init_params.weights)
        self.assertEqual(res.after_params.bias, self.init_params.bias)


if __name__ == "__main__":
    unittest.main()
