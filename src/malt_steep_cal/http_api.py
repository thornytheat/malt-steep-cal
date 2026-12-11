"""Standard-library ThreadingHTTPServer exposing malting batch alignment and ledger routes."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .enzyme_accum.contracts import RuleVersionMismatchError
from .malthouse_db.contracts import IdempotencyPayloadConflictError, RevisionConflictError, ShardNotFoundError
from .pipeline import MaltingCalibrationPipeline

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active rule status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/malting/batches/align", "summary": "Align germination micro-batch and commit checkpoint"},
    {"method": "GET", "path": "/malting/checkpoints", "summary": "List persisted calibration checkpoints"},
    {"method": "POST", "path": "/malting/shards/retract", "summary": "Retract faulty shard and replay weights"},
    {"method": "POST", "path": "/malting/rules/publish", "summary": "Publish and activate a malting rule version"},
]


class MaltingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared MaltingCalibrationPipeline instance."""

    daemon_threads = True
    allow_reuse_address = True
    # Large synchronized report bursts (e.g. 600 germination boxes retrying
    # together during a process switch) must not overflow the accept queue.
    request_queue_size = 256

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: MaltingCalibrationPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, MaltingRequestHandler)


class MaltingRequestHandler(BaseHTTPRequestHandler):
    """JSON request dispatcher for malting calibration routes."""

    server: MaltingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.server.pipeline.health_snapshot())
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
                return
            if path == "/malting/checkpoints":
                rule_ver = query.get("rule_version", [None])[0]
                limit_raw = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_raw)))
                checkpoints = self.server.pipeline.list_checkpoints(rule_version=rule_ver, limit=limit)
                self._send_json(
                    HTTPStatus.OK,
                    {"count": len(checkpoints), "checkpoints": checkpoints},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
            if path == "/malting/batches/align":
                self._handle_align(body)
                return
            if path == "/malting/shards/retract":
                self._handle_retract(body)
                return
            if path == "/malting/rules/publish":
                self._handle_publish_rule(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except IdempotencyPayloadConflictError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": str(exc), "code": "idempotency_conflict",
                 "detail_code": "idempotency_payload_mismatch"},
            )
        except RevisionConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "revision_conflict"})
        except ShardNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "shard_not_found"})
        except (ValueError, KeyError, TypeError, RuleVersionMismatchError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "invalid_request"})
        except Exception as exc:  # noqa: BLE001 - always answer JSON so boxes never lose the receipt silently
            import traceback

            traceback.print_exc()
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"internal calibration ledger error: {type(exc).__name__}", "code": "internal_error"},
            )

    def _handle_align(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id", "")).strip()
        idem_key = str(body.get("idempotency_key", "")).strip()
        samples = body.get("samples")
        if not shard_id or not idem_key:
            raise ValueError("shard_id and idempotency_key are required")
        if not isinstance(samples, list):
            raise ValueError("samples must be a JSON list")
        expected_rev = body.get("expected_revision")
        if expected_rev is not None:
            expected_rev = int(expected_rev)
        receipt = self.server.pipeline.align_batch(
            shard_id=shard_id,
            idempotency_key=idem_key,
            samples=samples,
            rule_version=body.get("rule_version"),
            chunk_size=body.get("chunk_size"),
            expected_revision=expected_rev,
        )
        self._send_json(HTTPStatus.OK, receipt.response_payload)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id", "")).strip()
        if not shard_id:
            raise ValueError("shard_id is required")
        reason = str(body.get("reason", "operator_retraction")).strip()
        expected_rev = body.get("expected_revision")
        if expected_rev is not None:
            expected_rev = int(expected_rev)
        result = self.server.pipeline.retract_shard(
            shard_id=shard_id,
            reason=reason,
            expected_revision=expected_rev,
        )
        self._send_json(HTTPStatus.OK, result)

    def _handle_publish_rule(self, body: dict[str, Any]) -> None:
        rule_version = str(body.get("rule_version", "")).strip()
        means = body.get("means")
        stds = body.get("stds")
        if not rule_version or not isinstance(means, list) or not isinstance(stds, list):
            raise ValueError("rule_version, means, and stds are required")
        result = self.server.pipeline.publish_rule_version(
            rule_version=rule_version,
            means=means,
            stds=stds,
            ridge_alpha=float(body.get("ridge_alpha", 0.08)),
            learning_rate=float(body.get("learning_rate", 0.18)),
            max_grad_norm=float(body.get("max_grad_norm", 12.5)),
            initial_weights=body.get("initial_weights"),
            initial_bias=body.get("initial_bias"),
            activate=bool(body.get("activate", True)),
        )
        self._send_json(HTTPStatus.OK, result)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> MaltingHTTPServer:
    pipeline = MaltingCalibrationPipeline(db_path=db_path)
    return MaltingHTTPServer((host, int(port)), pipeline)
