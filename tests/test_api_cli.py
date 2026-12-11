"""Integration tests for HTTP API routes and CLI commands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from urllib import error as urlerror
from urllib import request as urlrequest
from contextlib import redirect_stdout

from malt_steep_cal.cli import main as cli_main
from malt_steep_cal.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2.0)

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urlrequest.Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urlrequest.urlopen(req, timeout=3) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status, health = self._req("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertIn("active_rule_version", health)

        r_status, routes = self._req("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertTrue(
            {"/healthz", "/routes", "/malting/batches/align", "/malting/checkpoints", "/malting/shards/retract", "/malting/rules/publish"}.issubset(paths)
        )

    def test_align_idempotency_checkpoints_and_retract_http_flow(self) -> None:
        samples = [
            s.to_dict()
            for s in self.server.pipeline.replay.generate_synthetic_boxes(box_count=8, seed=14)
        ]
        s1, res1 = self._req(
            "POST",
            "/malting/batches/align",
            {
                "shard_id": "HTTP-S1",
                "idempotency_key": "http-idem-1",
                "expected_revision": 0,
                "samples": samples,
            },
        )
        self.assertEqual(s1, 200)
        self.assertEqual(res1["revision"], 1)
        self.assertFalse(res1["idempotent_replay"])

        s1_dup, res1_dup = self._req(
            "POST",
            "/malting/batches/align",
            {
                "shard_id": "HTTP-S1",
                "idempotency_key": "http-idem-1",
                "samples": samples,
            },
        )
        self.assertEqual(s1_dup, 200)
        self.assertTrue(res1_dup["idempotent_replay"])

        cp_status, cps = self._req("GET", "/malting/checkpoints?limit=5")
        self.assertEqual(cp_status, 200)
        self.assertGreaterEqual(cps["count"], 2)

        ret_status, ret_body = self._req(
            "POST",
            "/malting/shards/retract",
            {"shard_id": "HTTP-S1", "reason": "http_test_rollback", "expected_revision": 1},
        )
        self.assertEqual(ret_status, 200)
        self.assertEqual(ret_body["remaining_active_shards"], 0)
        self.assertEqual(ret_body["checkpoint"]["event_type"], "retract")

    def test_optimistic_lock_conflict_returns_409_and_unknown_retract_returns_404(self) -> None:
        samples = [
            s.to_dict()
            for s in self.server.pipeline.replay.generate_synthetic_boxes(box_count=4, seed=15)
        ]
        status_conflict, payload = self._req(
            "POST",
            "/malting/batches/align",
            {
                "shard_id": "HTTP-CONFLICT",
                "idempotency_key": "http-conflict-1",
                "expected_revision": 99,
                "samples": samples,
            },
        )
        self.assertEqual(status_conflict, 409)
        self.assertEqual(payload["code"], "revision_conflict")

        status_404, payload_404 = self._req(
            "POST",
            "/malting/shards/retract",
            {"shard_id": "DOES-NOT-EXIST"},
        )
        self.assertEqual(status_404, 404)
        self.assertEqual(payload_404["code"], "shard_not_found")

    def test_publish_new_rule_version_endpoint(self) -> None:
        status, body = self._req(
            "POST",
            "/malting/rules/publish",
            {
                "rule_version": "v2026.06-munich",
                "means": [45.0, 16.0, 3.2, 1.5, 125.0],
                "stds": [2.5, 1.7, 0.8, 0.5, 24.0],
                "ridge_alpha": 0.1,
                "learning_rate": 0.16,
                "max_grad_norm": 11.0,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["rule_version"], "v2026.06-munich")
        self.assertTrue(body["activated"])

        _, health = self._req("GET", "/healthz")
        self.assertEqual(health["active_rule_version"], "v2026.06-munich")

    def test_cli_demo_and_fault_replay_return_zero_and_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        parsed_demo = json.loads(buf_demo.getvalue())
        self.assertTrue(parsed_demo["five_mode_equivalence"]["passed"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        parsed_fault = json.loads(buf_fault.getvalue())
        self.assertTrue(parsed_fault["all_passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--boxes", "90", "--chunk-size", "5"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["box_count"], 90)
        self.assertGreater(parsed["boxes_per_sec"], 0.0)
        self.assertGreater(parsed["p95_ms"], 0.0)
        self.assertGreater(parsed["peak_kb"], 0.0)


if __name__ == "__main__":
    unittest.main()
