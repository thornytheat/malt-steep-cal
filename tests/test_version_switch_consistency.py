"""Regression tests for process-version switching, receipt/weight version pinning,
payload-bound idempotency, concurrent reporting during a switch, and the 600-box
switch performance budget.

These tests encode the operational invariants from the defect report:

* a modified rule published under the SAME name appends an immutable snapshot;
  retracting an old batch reconciles exactly as if the original process never
  received that batch;
* identical retries after a switch replay the original receipt without new
  records, while changed sampling with the same idempotency key is rejected;
* concurrent box reports keep succeeding while rules are republished;
* the 600-box streaming/switch path stays linear and small.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

from malt_steep_cal.enzyme_accum.contracts import ModelParameters
from malt_steep_cal.enzyme_accum.service import EnzymeAccumService
from malt_steep_cal.http_api import create_server
from malt_steep_cal.malthouse_db.contracts import IdempotencyPayloadConflictError
from malt_steep_cal.pipeline import MaltingCalibrationPipeline

OLD_MEANS = [44.2, 16.5, 3.0, 1.35, 118.0]
OLD_STDS = [2.4, 1.8, 0.85, 0.45, 22.0]
NEW_MEANS = [47.0, 15.0, 3.8, 1.6, 135.0]
NEW_STDS = [3.0, 1.6, 0.9, 0.5, 27.0]
NEW_WEIGHTS = (0.5, -0.2, 0.3, -0.4, 0.25)
NEW_BIAS = 79.0


class TestSameNameRuleVersioning(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = MaltingCalibrationPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipe.close()

    def _samples(self, count: int = 10, seed: int = 1):
        return self.pipe.replay.generate_synthetic_boxes(box_count=count, seed=seed)

    def test_same_name_republish_freezes_old_profile_for_retract(self) -> None:
        samples_a = self._samples(10, 31)
        samples_b = self._samples(10, 32)
        self.pipe.publish_rule_version("brew", OLD_MEANS, OLD_STDS)
        receipt_a = self.pipe.align_batch("SH-A", "idem-a", samples_a, rule_version="brew")
        self.pipe.align_batch("SH-B", "idem-b", samples_b, rule_version="brew")

        published = self.pipe.publish_rule_version(
            "brew", NEW_MEANS, NEW_STDS,
            initial_weights=NEW_WEIGHTS, initial_bias=NEW_BIAS,
        )
        self.assertEqual(published["rule_version"], "brew")  # stable name echoed
        self.assertEqual(published["rule_revision"], 2)
        self.assertNotEqual(published["version_id"], "brew")  # immutable minted key

        # New reports addressed by the same name immediately use the new snapshot.
        receipt_c = self.pipe.align_batch("SH-C", "idem-c", self._samples(10, 33), rule_version="brew")
        self.assertEqual(receipt_c.response_payload["rule_version"], published["version_id"])
        self.assertNotEqual(receipt_c.response_payload["weights"], receipt_a.response_payload["weights"])

        # Receipt and booked checkpoint share the exact snapshot version.
        checkpoint_c = self.pipe.ledger.get_latest_checkpoint(published["version_id"])
        self.assertIsNotNone(checkpoint_c)
        self.assertEqual(checkpoint_c.rule_version, receipt_c.response_payload["rule_version"])

        # Retract the OLD batch B: result must equal the old process account that
        # only ever received A (the original receipt A weights).
        retracted = self.pipe.retract_shard("SH-B", reason="old_batch_reconcile")
        self.assertEqual(retracted["remaining_active_shards"], 1)
        self.assertEqual(retracted["checkpoint"]["rule_version"], "brew")
        weight_diff = max(
            abs(a - b)
            for a, b in zip(receipt_a.response_payload["weights"], retracted["checkpoint"]["weights"])
        )
        bias_diff = abs(receipt_a.response_payload["bias"] - retracted["checkpoint"]["bias"])
        self.assertLessEqual(weight_diff, 1e-12, f"weight reconciliation diff={weight_diff}")
        self.assertLessEqual(bias_diff, 1e-12, f"bias reconciliation diff={bias_diff}")

    def test_identical_retry_after_switch_replays_without_new_records(self) -> None:
        samples = self._samples(10, 41)
        self.pipe.publish_rule_version("retry-rule", OLD_MEANS, OLD_STDS)
        first = self.pipe.align_batch("SH-R", "idem-retry", samples, rule_version="retry-rule")
        self.pipe.publish_rule_version("retry-rule", NEW_MEANS, NEW_STDS)

        again = self.pipe.align_batch("SH-R", "idem-retry", samples, rule_version="retry-rule")
        self.assertTrue(again.idempotent_replay)
        self.assertEqual(again.revision, first.revision)
        self.assertEqual(again.response_payload["weights"], first.response_payload["weights"])
        self.assertEqual(again.response_payload["rule_version"], first.response_payload["rule_version"])
        # Chain for the original snapshot still has exactly INIT + one align.
        self.assertEqual(self.pipe.ledger.get_current_revision(first.rule_version), 1)
        row_count = self.pipe.ledger._conn.execute(
            "SELECT COUNT(*) AS c FROM committed_shards"
        ).fetchone()["c"]
        self.assertEqual(row_count, 1)

    def test_changed_samples_with_same_key_is_not_replayed(self) -> None:
        first_samples = self._samples(8, 51)
        changed_samples = self._samples(8, 52)
        first = self.pipe.align_batch("SH-X", "idem-x", first_samples)
        with self.assertRaises(IdempotencyPayloadConflictError):
            self.pipe.align_batch("SH-X", "idem-x", changed_samples)

        original = self.pipe.ledger.lookup_idempotency("idem-x")
        self.assertIsNotNone(original)
        self.assertEqual(original.revision, first.revision)
        self.assertEqual(original.response_payload["weights"], first.response_payload["weights"])
        self.assertEqual(
            self.pipe.ledger.get_current_revision(first.rule_version), 1,
        )

    def test_identical_republish_reuses_snapshot(self) -> None:
        first = self.pipe.publish_rule_version("same-rule", OLD_MEANS, OLD_STDS)
        second = self.pipe.publish_rule_version("same-rule", OLD_MEANS, OLD_STDS)
        self.assertEqual(second["version_id"], first["version_id"])
        self.assertEqual(second["rule_revision"], 1)
        rows = self.pipe.ledger._conn.execute(
            "SELECT COUNT(*) AS c FROM rule_versions WHERE rule_name=?", ("same-rule",)
        ).fetchone()["c"]
        self.assertEqual(rows, 1)

    def test_versioned_ledger_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "versioned.sqlite3"
            pipe1 = MaltingCalibrationPipeline(db_path=db_path)
            try:
                samples_a = pipe1.replay.generate_synthetic_boxes(box_count=10, seed=61)
                samples_b = pipe1.replay.generate_synthetic_boxes(box_count=10, seed=62)
                pipe1.publish_rule_version("persist-rule", OLD_MEANS, OLD_STDS)
                receipt_a = pipe1.align_batch("SH-PA", "idem-pa", samples_a, rule_version="persist-rule")
                pipe1.align_batch("SH-PB", "idem-pb", samples_b, rule_version="persist-rule")
                pipe1.publish_rule_version("persist-rule", NEW_MEANS, NEW_STDS)
            finally:
                pipe1.close()

            pipe2 = MaltingCalibrationPipeline(db_path=db_path)
            try:
                health = pipe2.health_snapshot()
                self.assertEqual(health["active_rule_version"], "persist-rule")
                self.assertEqual(health["active_rule_revision"], 2)
                retracted = pipe2.retract_shard("SH-PB")
                weight_diff = max(
                    abs(a - b)
                    for a, b in zip(receipt_a.response_payload["weights"], retracted["checkpoint"]["weights"])
                )
                self.assertLessEqual(weight_diff, 1e-12)
                replay = pipe2.align_batch("SH-PA", "idem-pa", samples_a, rule_version="persist-rule")
                self.assertTrue(replay.idempotent_replay)
            finally:
                pipe2.close()


class TestConcurrentReportingDuringSwitch(unittest.TestCase):
    def test_pipeline_reports_all_succeed_while_same_name_rule_switches(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        errors: list[tuple] = []
        error_lock = threading.Lock()
        stop = threading.Event()

        def reporter(worker_id: int) -> None:
            try:
                for j in range(12):
                    samples = pipe.replay.generate_synthetic_boxes(
                        box_count=16, seed=9000 + worker_id * 100 + j,
                    )
                    receipt = pipe.align_batch(
                        f"CC-{worker_id}-{j}", f"CCK-{worker_id}-{j}", samples,
                    )
                    self.assertGreaterEqual(receipt.revision, 1)
            except Exception as exc:  # pragma: no cover - recorded for assertion below
                with error_lock:
                    errors.append((worker_id, j, type(exc).__name__, str(exc)[:200]))

        def publisher() -> None:
            k = 0
            try:
                while not stop.is_set():
                    k += 1
                    pipe.publish_rule_version(
                        "switch-name",
                        [44.0 + (k % 5) * 0.3, 16.5, 3.0 + (k % 3) * 0.2, 1.35, 118.0 + (k % 7)],
                        OLD_STDS,
                    )
            except Exception as exc:  # pragma: no cover
                with error_lock:
                    errors.append(("publisher", k, type(exc).__name__, str(exc)[:200]))

        workers = [threading.Thread(target=reporter, args=(i,)) for i in range(8)]
        publisher_thread = threading.Thread(target=publisher)
        for thread in workers:
            thread.start()
        publisher_thread.start()
        for thread in workers:
            thread.join(timeout=120)
        stop.set()
        publisher_thread.join(timeout=30)

        self.assertEqual(errors, [], f"concurrent switch errors: {errors[:5]}")
        shard_count = pipe.ledger._conn.execute(
            "SELECT COUNT(*) AS c FROM committed_shards"
        ).fetchone()["c"]
        receipt_count = pipe.ledger._conn.execute(
            "SELECT COUNT(*) AS c FROM idempotency_receipts"
        ).fetchone()["c"]
        self.assertEqual(shard_count, 8 * 12)
        self.assertEqual(receipt_count, 8 * 12)
        pipe.close()

    def test_http_duplicate_storm_and_switch_all_get_receipts(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()

        def post(body: dict, path: str = "/malting/batches/align"):
            data = json.dumps(body).encode("utf-8")
            request = urlrequest.Request(
                f"{base}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                with urlrequest.urlopen(request, timeout=10) as response:
                    return response.status, json.loads(response.read().decode("utf-8"))
            except urlerror.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8") or "{}")
            except (urlerror.URLError, ConnectionError, OSError) as exc:  # transport loss
                return "CONN", {"error": f"{type(exc).__name__}: {exc}"}

        failures: list[tuple] = []
        fail_lock = threading.Lock()
        stop = threading.Event()

        def record(tag: str, status, payload) -> None:
            if status != 200:
                with fail_lock:
                    failures.append((tag, status, str(payload)[:160]))

        def reporter(worker_id: int) -> None:
            for j in range(8):
                samples = [
                    s.to_dict()
                    for s in server.pipeline.replay.generate_synthetic_boxes(
                        box_count=12, seed=12000 + worker_id * 50 + j,
                    )
                ]
                body = {
                    "shard_id": f"HC-{worker_id}-{j}",
                    "idempotency_key": f"HCK-{worker_id}-{j}",
                    "samples": samples,
                }
                status, payload = post(body)
                record("align", status, payload)
                status2, payload2 = post(body)  # immediate lost-receipt retry
                record("retry", status2, payload2)
                if status2 == 200 and not payload2.get("idempotent_replay"):
                    with fail_lock:
                        failures.append(("retry-not-replay", 200, body["idempotency_key"]))

        def duplicate_storm(storm_id: int) -> None:
            samples = [
                s.to_dict()
                for s in server.pipeline.replay.generate_synthetic_boxes(box_count=8, seed=13000 + storm_id)
            ]
            body = {
                "shard_id": f"HD-{storm_id}", "idempotency_key": f"HDK-{storm_id}", "samples": samples,
            }
            outcomes = []
            outcome_lock = threading.Lock()

            def one() -> None:
                status, payload = post(body)
                with outcome_lock:
                    outcomes.append((status, payload))

            threads = [threading.Thread(target=one) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            for status, payload in outcomes:
                record("dup-storm", status, payload)
            replays = sum(1 for status, payload in outcomes if status == 200 and payload.get("idempotent_replay"))
            firsts = sum(1 for status, payload in outcomes if status == 200 and not payload.get("idempotent_replay"))
            with fail_lock:
                if firsts != 1 or replays != 5 or len(outcomes) != 6:
                    failures.append(("dup-storm-count", 200, f"firsts={firsts} replays={replays} n={len(outcomes)}"))

        def publisher() -> None:
            k = 0
            while not stop.is_set():
                k += 1
                status, payload = post(
                    {"rule_version": "http-switch-name", "means": [45.0 + (k % 4) * 0.2] * 5, "stds": [2.5] * 5},
                    path="/malting/rules/publish",
                )
                record("publish", status, payload)

        workers = [threading.Thread(target=reporter, args=(i,)) for i in range(6)]
        storms = [threading.Thread(target=duplicate_storm, args=(i,)) for i in range(4)]
        publisher_thread = threading.Thread(target=publisher)
        for t in workers + storms:
            t.start()
        publisher_thread.start()
        for t in workers + storms:
            t.join(timeout=180)
        stop.set()
        publisher_thread.join(timeout=30)

        try:
            self.assertEqual(failures, [], f"HTTP concurrent failures: {failures[:8]}")
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=5)

    def test_http_changed_samples_conflict_does_not_touch_original(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()

        def post(body: dict):
            data = json.dumps(body).encode("utf-8")
            request = urlrequest.Request(
                f"{base}/malting/batches/align", data=data,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                with urlrequest.urlopen(request, timeout=10) as response:
                    return response.status, json.loads(response.read().decode("utf-8"))
            except urlerror.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8") or "{}")

        try:
            samples_a = [s.to_dict() for s in server.pipeline.replay.generate_synthetic_boxes(box_count=6, seed=71)]
            status, first = post({"shard_id": "HCF", "idempotency_key": "HCFK", "samples": samples_a})
            self.assertEqual(status, 200)
            samples_b = [s.to_dict() for s in server.pipeline.replay.generate_synthetic_boxes(box_count=6, seed=72)]
            status, conflict = post({"shard_id": "HCF", "idempotency_key": "HCFK", "samples": samples_b})
            self.assertEqual(status, 409)
            self.assertEqual(conflict.get("code"), "idempotency_conflict")
            self.assertEqual(conflict.get("detail_code"), "idempotency_payload_mismatch")
            status, replay = post({"shard_id": "HCF", "idempotency_key": "HCFK", "samples": samples_a})
            self.assertEqual(status, 200)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["weights"], first["weights"])
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=5)


class TestSixHundredBoxSwitchBudget(unittest.TestCase):
    def test_bench_600_boxes_reports_linear_metrics(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            report = pipe.replay.run_streaming_benchmark(
                box_count=600,
                initial_params=pipe.accum.current_params,
                rule_version=pipe.accum.active_rule_version,
                chunk_size=6,
                seed=1406,
            )
            self.assertEqual(report.box_count, 600)
            self.assertEqual(report.chunk_count, 100)
            self.assertGreater(report.boxes_per_sec, 0.0)
            self.assertGreater(report.p95_ms, 0.0)
            # Generous catastrophe guards; the reference machine baseline is
            # ~105 ms / ~163 KB for this exact invocation.
            self.assertLess(report.elapsed_ms, 30_000.0)
            self.assertLess(report.peak_kb, 50_000.0)
            self.assertEqual(len(report.summary_digest), 64)
        finally:
            pipe.close()

    def test_600_box_stream_with_mid_run_version_switch_stays_linear(self) -> None:
        pipe = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            samples = pipe.replay.generate_synthetic_boxes(box_count=600, seed=1406)
            pipe.publish_rule_version("budget-rule", OLD_MEANS, OLD_STDS)
            snapshot_v1 = pipe.ledger.resolve_rule("budget-rule")
            pipe.publish_rule_version(
                "budget-rule",
                [46.8, 15.2, 3.6, 1.55, 134.0], [2.9, 1.6, 0.9, 0.52, 26.0],
                ridge_alpha=0.12, learning_rate=0.15, max_grad_norm=10.0,
            )
            snapshot_v2 = pipe.ledger.resolve_rule("budget-rule")

            def run_half(records, snapshot, shard_prefix):
                accum = EnzymeAccumService(
                    ModelParameters(
                        snapshot.rule_version, snapshot.initial_weights, snapshot.initial_bias,
                        snapshot.profile_dict["ridge_alpha"],
                        snapshot.profile_dict["learning_rate"],
                        snapshot.profile_dict["max_grad_norm"],
                    ),
                    fold_service=pipe.folder,
                )
                for offset in range(0, len(records), 6):
                    chunk = records[offset:offset + 6]
                    batch = pipe.intake.ingest_batch(chunk, snapshot.rule_version, f"{shard_prefix}-{offset}")
                    decisions, _ = pipe.gate.evaluate_batch(
                        pipe.scaler.transform_batch(batch.records, snapshot.rule_version)
                    )
                    accum.accumulate_summary(
                        pipe.folder.fold_decisions(decisions, snapshot.rule_version, len(OLD_MEANS))
                    )
                accum.finalize_step(reset_buffer=True)

            tracemalloc.start()
            started = time.perf_counter()
            try:
                run_half(samples[:300], snapshot_v1, "P1")
                run_half(samples[300:], snapshot_v2, "P2")
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(elapsed_ms, 30_000.0)
            self.assertLess(peak_bytes / 1024.0, 50_000.0)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
