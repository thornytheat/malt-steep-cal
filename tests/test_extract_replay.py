"""Unit tests for extract_replay: five-mode equivalence, residual conservation, and O(N) bench."""

from __future__ import annotations

import unittest

from malt_steep_cal.pipeline import MaltingCalibrationPipeline
from malt_steep_cal.steep_intake import SteepBoxSample


class TestExtractReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = MaltingCalibrationPipeline(db_path=":memory:")
        self.rule_ver = self.pipe.accum.active_rule_version
        self.init_params = self.pipe.accum.current_params

    def tearDown(self) -> None:
        self.pipe.close()

    def test_five_mode_equivalence_passes_with_zero_drift(self) -> None:
        samples = self.pipe.replay.generate_synthetic_boxes(box_count=28, seed=1406)
        report = self.pipe.replay.verify_five_mode_equivalence(
            raw_samples=samples,
            initial_params=self.init_params,
            rule_version=self.rule_ver,
            chunk_size=4,
            seed=2026,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_equal)
        self.assertEqual(len(report.modes), 5)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)

    def test_five_mode_equivalence_holds_with_padding_and_quarantined_boxes(self) -> None:
        samples = self.pipe.replay.generate_synthetic_boxes(box_count=20, seed=707)
        samples.append(
            SteepBoxSample(
                box_id="BOX-STALL-99",
                batch_lot="LOT-MIX",
                sample_seq=999,
                germination_hour=52.0,
                steep_moisture_pct=45.0,
                bed_air_temp_c=18.0,
                turn_cycle_per_day=0.0,
                co2_vol_pct=6.8,
                oxygen_uptake_ml_kg_h=110.0,
                extract_yield_pct=71.0,
                grain_mass_kg=1400.0,
            )
        )
        report = self.pipe.replay.verify_five_mode_equivalence(
            raw_samples=samples,
            initial_params=self.init_params,
            rule_version=self.rule_ver,
            chunk_size=3,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_equal)

    def test_residual_audit_confirms_monotone_loss_and_weight_conservation(self) -> None:
        samples = self.pipe.replay.generate_synthetic_boxes(box_count=24, seed=101)
        receipt = self.pipe.align_batch("SHARD-AUDIT", "k-audit", samples, chunk_size=4)
        audit = receipt.response_payload["residual_audit"]
        self.assertTrue(audit["objective_monotone"])
        self.assertTrue(audit["weight_conserved"])
        self.assertLessEqual(audit["weight_conservation_error"], 1e-12)
        self.assertLess(audit["post_objective"], audit["pre_objective"])
        self.assertLess(audit["post_weighted_rmse"], audit["pre_weighted_rmse"])

    def test_streaming_benchmark_reports_valid_throughput_p95_and_peak_memory(self) -> None:
        bench = self.pipe.replay.run_streaming_benchmark(
            box_count=120,
            initial_params=self.init_params,
            rule_version=self.rule_ver,
            chunk_size=6,
            seed=1406,
        )
        self.assertEqual(bench.box_count, 120)
        self.assertEqual(bench.chunk_count, 20)
        self.assertGreater(bench.boxes_per_sec, 0.0)
        self.assertGreater(bench.p95_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertEqual(len(bench.summary_digest), 64)

    def test_synthetic_generator_is_deterministic_for_same_seed(self) -> None:
        a = self.pipe.replay.generate_synthetic_boxes(box_count=15, seed=321)
        b = self.pipe.replay.generate_synthetic_boxes(box_count=15, seed=321)
        self.assertEqual([x.to_dict() for x in a], [x.to_dict() for x in b])

    def test_fault_replay_passes_all_domain_invariants(self) -> None:
        result = self.pipe.run_fault_replay()
        self.assertTrue(result["all_passed"])
        self.assertTrue(result["rollback_exact_match"])
        self.assertTrue(result["extreme_norm_1e120_finite"])
        self.assertTrue(result["extreme_norm_1e_neg120_finite"])
        self.assertTrue(result["shifted_1e9_variance_accurate"])


if __name__ == "__main__":
    unittest.main()
