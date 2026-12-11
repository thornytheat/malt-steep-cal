"""Unit tests for malthouse_db: WAL mode, idempotency receipts, optimistic lock, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from malt_steep_cal.malthouse_db import (
    MalthouseLedgerService,
    RevisionConflictError,
    ShardNotFoundError,
)
from malt_steep_cal.pipeline import MaltingCalibrationPipeline


class TestMalthouseDB(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "malthouse.sqlite3"
            ledger = MalthouseLedgerService(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
            finally:
                ledger.close()

    def test_idempotent_commit_returns_original_receipt_without_double_updating(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            samples = pipe.replay.generate_synthetic_boxes(box_count=10, seed=11)
            r1 = pipe.align_batch("SHARD-IDEM", "idem-key-001", samples)
            r2 = pipe.align_batch("SHARD-IDEM", "idem-key-001", samples)
            self.assertFalse(r1.idempotent_replay)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r1.revision, r2.revision)
            self.assertEqual(r1.response_payload["weights"], r2.response_payload["weights"])
            self.assertEqual(pipe.ledger.get_current_revision(r1.rule_version), 1)
        finally:
            pipe.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            s1 = pipe.replay.generate_synthetic_boxes(box_count=8, seed=21)
            s2 = pipe.replay.generate_synthetic_boxes(box_count=8, seed=22)
            pipe.align_batch("SHARD-A", "k-a", s1, expected_revision=0)
            with self.assertRaises(RevisionConflictError):
                pipe.align_batch("SHARD-B", "k-b", s2, expected_revision=0)
            r2 = pipe.align_batch("SHARD-B", "k-b", s2, expected_revision=1)
            self.assertEqual(r2.revision, 2)
        finally:
            pipe.close()

    def test_retract_late_faulty_shard_restores_exact_prior_weights(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            good_a = pipe.replay.generate_synthetic_boxes(box_count=10, seed=31)
            bad_b = pipe.replay.generate_synthetic_boxes(box_count=10, seed=32)
            r1 = pipe.align_batch("SHARD-KEEP", "k-keep", good_a)
            pipe.align_batch("SHARD-BAD", "k-bad", bad_b)

            retracted = pipe.retract_shard("SHARD-BAD", reason="late_turner_fault")
            self.assertEqual(retracted["remaining_active_shards"], 1)
            for w_keep, w_roll in zip(r1.response_payload["weights"], retracted["checkpoint"]["weights"]):
                self.assertAlmostEqual(w_keep, w_roll, places=14)
            self.assertAlmostEqual(r1.response_payload["bias"], retracted["checkpoint"]["bias"], places=14)
        finally:
            pipe.close()

    def test_retracting_missing_or_already_retracted_shard_raises(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            samples = pipe.replay.generate_synthetic_boxes(box_count=6, seed=41)
            pipe.align_batch("SHARD-ONCE", "k-once", samples)
            pipe.retract_shard("SHARD-ONCE", reason="first_retract")
            with self.assertRaises(ShardNotFoundError):
                pipe.retract_shard("SHARD-ONCE", reason="second_retract")
            with self.assertRaises(ShardNotFoundError):
                pipe.retract_shard("SHARD-NOPE", reason="missing")
        finally:
            pipe.close()

    def test_persisted_checkpoints_survive_reopen_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "persist.sqlite3"
            pipe1 = MaltingCalibrationPipeline(db_path=db_path)
            samples = pipe1.replay.generate_synthetic_boxes(box_count=10, seed=51)
            r1 = pipe1.align_batch("SHARD-DISK", "k-disk", samples)
            pipe1.close()

            pipe2 = MaltingCalibrationPipeline(db_path=db_path)
            try:
                cps = pipe2.list_checkpoints(rule_version=r1.rule_version, limit=5)
                self.assertEqual(cps[0]["shard_id"], "SHARD-DISK")
                self.assertEqual(cps[0]["weights"], r1.response_payload["weights"])
            finally:
                pipe2.close()


if __name__ == "__main__":
    unittest.main()
