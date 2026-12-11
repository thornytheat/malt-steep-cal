"""Unit tests for steep_intake: window clipping, empty slot masking, and canonical slicing."""

from __future__ import annotations

import unittest

from malt_steep_cal.steep_intake import SteepBoxSample, SteepIntakeService, SteepWindow


def _sample(
    box_id: str = "BOX-01",
    seq: int = 1,
    hour: float = 24.0,
    mass: float = 1200.0,
    state: str = "active",
    padding: bool = False,
) -> SteepBoxSample:
    return SteepBoxSample(
        box_id=box_id,
        batch_lot="LOT-202604-01",
        sample_seq=seq,
        germination_hour=hour,
        steep_moisture_pct=44.5,
        bed_air_temp_c=16.2,
        turn_cycle_per_day=3.0,
        co2_vol_pct=1.35,
        oxygen_uptake_ml_kg_h=120.0,
        extract_yield_pct=81.0,
        grain_mass_kg=mass,
        chamber_state=state,
        is_padding=padding,
    )


class TestSteepIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SteepIntakeService(default_window=SteepWindow(0.0, 144.0))

    def test_half_open_window_clips_upper_boundary_and_keeps_lower(self) -> None:
        raw = [
            _sample("BOX-01", seq=1, hour=0.0),
            _sample("BOX-02", seq=2, hour=143.99),
            _sample("BOX-03", seq=3, hour=144.0),
            _sample("BOX-04", seq=4, hour=-0.1),
        ]
        batch = self.svc.ingest_batch(raw, rule_version="v2026.04-pilsner", shard_id="S-WIN")
        self.assertEqual(batch.active_count, 2)
        self.assertEqual(batch.window_clipped_count, 2)
        active_ids = [r.sample.box_id for r in self.svc.active_records(batch)]
        self.assertEqual(active_ids, ["BOX-01", "BOX-02"])

    def test_empty_chambers_and_padding_slots_receive_zero_weight_mask(self) -> None:
        raw = [
            _sample("BOX-01", seq=1, mass=1000.0),
            _sample("BOX-PAD", seq=2, mass=1000.0, padding=True),
            _sample("BOX-EMP", seq=3, mass=1000.0, state="empty"),
            _sample("BOX-ZERO", seq=4, mass=0.0),
        ]
        batch = self.svc.ingest_batch(raw, rule_version="v2026.04-pilsner", shard_id="S-PAD")
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.padded_count, 3)
        self.assertAlmostEqual(batch.active_weight, 1.0, places=12)
        inactive = [r for r in batch.records if not r.active_mask]
        self.assertTrue(all(r.base_weight == 0.0 for r in inactive))

    def test_canonical_sort_order_is_invariant_to_input_permutation(self) -> None:
        ordered = [_sample("BOX-01", seq=1, hour=12.0), _sample("BOX-02", seq=1, hour=12.0), _sample("BOX-02", seq=2, hour=36.0)]
        reversed_in = list(reversed(ordered))
        b1 = self.svc.ingest_batch(ordered, "v2026.04-pilsner", "S1")
        b2 = self.svc.ingest_batch(reversed_in, "v2026.04-pilsner", "S2")
        self.assertEqual(
            [r.canonical_key for r in self.svc.active_records(b1)],
            [r.canonical_key for r in self.svc.active_records(b2)],
        )

    def test_duplicate_canonical_keys_collapse_deterministically(self) -> None:
        raw = [_sample("BOX-01", seq=5, hour=48.0), _sample("BOX-01", seq=5, hour=48.0)]
        batch = self.svc.ingest_batch(raw, "v2026.04-pilsner", "S-DUP")
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.duplicate_collapsed_count, 1)

    def test_slice_micro_batches_and_uneven_shard_partition_preserve_all_active(self) -> None:
        raw = [_sample(f"BOX-{i:02d}", seq=i, hour=float(i * 6)) for i in range(1, 12)]
        batch = self.svc.ingest_batch(raw, "v2026.04-pilsner", "S-SLICE")
        chunks = self.svc.slice_micro_batches(batch, chunk_size=3)
        self.assertEqual([len(c) for c in chunks], [3, 3, 3, 2])
        shards = self.svc.partition_uneven_shards(self.svc.active_records(batch), ratios=(1, 2, 3))
        flattened = [item.canonical_key for shard in shards for item in shard]
        self.assertEqual(sorted(flattened), [r.canonical_key for r in self.svc.active_records(batch)])

    def test_invalid_window_and_invalid_chunk_size_raise(self) -> None:
        with self.assertRaises(ValueError):
            SteepWindow(48.0, 48.0)
        batch = self.svc.ingest_batch([_sample()], "v2026.04-pilsner", "S-ERR")
        with self.assertRaises(ValueError):
            self.svc.slice_micro_batches(batch, chunk_size=0)


if __name__ == "__main__":
    unittest.main()
