"""SQLite WAL persistence ledger with idempotency, optimistic locks, and shard rollback."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Sequence

from malt_steep_cal.enzyme_accum.contracts import GradientStepResult

from .contracts import (
    CheckpointRecord,
    CommitReceipt,
    RevisionConflictError,
    RuleRecord,
    ShardNotFoundError,
    ShardRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "rule_version TEXT PRIMARY KEY, profile_json TEXT NOT NULL, "
    "initial_weights_json TEXT NOT NULL, initial_bias REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS committed_shards ("
    "shard_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, "
    "status TEXT NOT NULL, payload_json TEXT NOT NULL, summary_digest TEXT NOT NULL, "
    "active_count INTEGER NOT NULL, total_weight REAL NOT NULL, "
    "retract_reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, "
    "FOREIGN KEY(rule_version) REFERENCES rule_versions(rule_version));"
    "CREATE TABLE IF NOT EXISTS batch_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, "
    "revision INTEGER NOT NULL, shard_id TEXT NOT NULL, event_type TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, summary_digest TEXT NOT NULL, "
    "pre_loss REAL NOT NULL, post_loss REAL NOT NULL, active_count INTEGER NOT NULL, "
    "total_weight REAL NOT NULL, created_at TEXT NOT NULL, UNIQUE(rule_version, revision), "
    "FOREIGN KEY(rule_version) REFERENCES rule_versions(rule_version));"
    "CREATE TABLE IF NOT EXISTS idempotency_receipts ("
    "idempotency_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, shard_id TEXT NOT NULL, "
    "revision INTEGER NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL);"
)

_INS_CP_SQL = (
    "INSERT INTO batch_checkpoints (rule_version, revision, shard_id, event_type, "
    "weights_json, bias, summary_digest, pre_loss, post_loss, active_count, total_weight, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MalthouseLedgerService:
    """Thread-safe SQLite WAL ledger for germination calibration state and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.executescript(_SCHEMA_SQL)

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _current_rev_unlocked(self, rule_version: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(revision), 0) AS rev FROM batch_checkpoints WHERE rule_version=?", (rule_version,)
        ).fetchone()
        return int(row["rev"]) if row else 0

    def _check_expected_rev(self, rule_version: str, expected_revision: int | None, context: str) -> int:
        cur = self._current_rev_unlocked(rule_version)
        if expected_revision is not None and int(expected_revision) != cur:
            raise RevisionConflictError(f"Optimistic lock conflict ({context}) for {rule_version}: expected {expected_revision}, actual {cur}")
        return cur

    def _insert_cp(
        self, rule_ver: str, rev: int, shard_id: str, event_type: str, weights: Sequence[float],
        bias: float, digest: str, pre_loss: float, post_loss: float, active_cnt: int, total_w: float, now: str,
    ) -> int:
        cur = self._conn.execute(
            _INS_CP_SQL,
            (rule_ver, rev, shard_id, event_type, json.dumps([float(v) for v in weights]), float(bias), digest, pre_loss, post_loss, active_cnt, total_w, now),
        )
        return int(cur.lastrowid)

    def publish_rule(
        self, rule_version: str, profile_dict: dict[str, Any],
        initial_weights: Sequence[float], initial_bias: float, activate: bool = True,
    ) -> RuleRecord:
        now, w_json = _utc_now_iso(), json.dumps([float(v) for v in initial_weights])
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if activate:
                    self._conn.execute("UPDATE rule_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO rule_versions VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(rule_version) DO UPDATE SET "
                    "profile_json=excluded.profile_json, initial_weights_json=excluded.initial_weights_json, "
                    "initial_bias=excluded.initial_bias, is_active=excluded.is_active",
                    (rule_version, json.dumps(profile_dict, sort_keys=True), w_json, float(initial_bias), int(activate), now),
                )
                if self._conn.execute("SELECT 1 FROM batch_checkpoints WHERE rule_version=? AND revision=0", (rule_version,)).fetchone() is None:
                    self._insert_cp(rule_version, 0, "INIT", "rule_init", initial_weights, initial_bias, "init", 0.0, 0.0, 0, 0.0, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.get_rule(rule_version)

    def get_rule(self, rule_version: str) -> RuleRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version=?", (rule_version,)).fetchone()
        if row is None:
            raise KeyError(f"Rule version not registered in ledger: {rule_version}")
        return self._row_to_rule(row)

    def get_active_rule(self) -> RuleRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE is_active=1 LIMIT 1").fetchone()
        return self._row_to_rule(row) if row is not None else None

    def get_current_revision(self, rule_version: str) -> int:
        with self._lock:
            return self._current_rev_unlocked(rule_version)

    def get_latest_checkpoint(self, rule_version: str) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_checkpoints WHERE rule_version=? ORDER BY revision DESC LIMIT 1", (rule_version,)
            ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def lookup_idempotency(self, idempotency_key: str) -> CommitReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM idempotency_receipts WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        if row is None:
            return None
        payload = json.loads(row["response_json"])
        payload["idempotent_replay"] = True
        return CommitReceipt(str(row["idempotency_key"]), str(row["rule_version"]), str(row["shard_id"]), int(row["revision"]), True, payload)

    def commit_shard_checkpoint(
        self, shard_id: str, idempotency_key: str, step_result: GradientStepResult,
        samples_payload: Sequence[dict[str, Any]], response_extra: dict[str, Any] | None = None,
        expected_revision: int | None = None,
    ) -> CommitReceipt:
        now, rule_ver = _utc_now_iso(), step_result.rule_version
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM idempotency_receipts WHERE idempotency_key=?", (idempotency_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    payload = json.loads(existing["response_json"])
                    payload["idempotent_replay"] = True
                    return CommitReceipt(str(existing["idempotency_key"]), str(existing["rule_version"]), str(existing["shard_id"]), int(existing["revision"]), True, payload)

                next_rev = self._check_expected_rev(rule_ver, expected_revision, "align") + 1
                self._conn.execute(
                    "INSERT INTO committed_shards VALUES (?, ?, ?, 'active', ?, ?, ?, ?, '', ?)",
                    (shard_id, rule_ver, next_rev, json.dumps(list(samples_payload), sort_keys=True),
                     step_result.summary_digest, step_result.active_sample_count, step_result.total_weight, now),
                )
                self._insert_cp(
                    rule_ver, next_rev, shard_id, "align", step_result.after_params.weights, step_result.after_params.bias,
                    step_result.summary_digest, step_result.pre_loss, step_result.post_loss,
                    step_result.active_sample_count, step_result.total_weight, now,
                )
                response_payload: dict[str, Any] = {
                    "shard_id": shard_id, "idempotency_key": idempotency_key, "rule_version": rule_ver,
                    "revision": next_rev, "idempotent_replay": False,
                    "weights": list(step_result.after_params.weights), "bias": step_result.after_params.bias,
                    "pre_loss": step_result.pre_loss, "post_loss": step_result.post_loss,
                    "active_sample_count": step_result.active_sample_count, "total_weight": step_result.total_weight,
                    "summary_digest": step_result.summary_digest, **(response_extra or {}),
                }
                self._conn.execute(
                    "INSERT INTO idempotency_receipts VALUES (?, ?, ?, ?, ?, ?)",
                    (idempotency_key, rule_ver, shard_id, next_rev, json.dumps(response_payload, sort_keys=True), now),
                )
                self._conn.execute("COMMIT")
                return CommitReceipt(idempotency_key, rule_ver, shard_id, next_rev, False, response_payload)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_shard(
        self, shard_id: str, reason: str,
        recompute_fn: Callable[[RuleRecord, list[ShardRecord]], GradientStepResult],
        expected_revision: int | None = None,
    ) -> tuple[CheckpointRecord, int]:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                shard_row = self._conn.execute("SELECT * FROM committed_shards WHERE shard_id=? AND status='active'", (shard_id,)).fetchone()
                if shard_row is None:
                    raise ShardNotFoundError(f"Active shard not found: {shard_id}")
                rule_ver = str(shard_row["rule_version"])
                next_rev = self._check_expected_rev(rule_ver, expected_revision, "retract") + 1
                self._conn.execute("UPDATE committed_shards SET status='retracted', retract_reason=? WHERE shard_id=?", (reason, shard_id))
                rule_rec = self._row_to_rule(self._conn.execute("SELECT * FROM rule_versions WHERE rule_version=?", (rule_ver,)).fetchone())
                rem_rows = self._conn.execute(
                    "SELECT * FROM committed_shards WHERE rule_version=? AND status='active' ORDER BY revision ASC, shard_id ASC", (rule_ver,)
                ).fetchall()
                remaining = [self._row_to_shard(r) for r in rem_rows]
                replayed = recompute_fn(rule_rec, remaining)
                cp_id = self._insert_cp(
                    rule_ver, next_rev, shard_id, "retract", replayed.after_params.weights, replayed.after_params.bias,
                    replayed.summary_digest, replayed.pre_loss, replayed.post_loss,
                    replayed.active_sample_count, replayed.total_weight, now,
                )
                self._conn.execute("COMMIT")
                return CheckpointRecord(
                    cp_id, rule_ver, next_rev, shard_id, "retract", replayed.after_params.weights,
                    replayed.after_params.bias, replayed.summary_digest, replayed.pre_loss,
                    replayed.post_loss, replayed.active_sample_count, replayed.total_weight, now,
                ), len(remaining)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_checkpoints(self, rule_version: str | None = None, limit: int = 20) -> list[CheckpointRecord]:
        cap = max(1, int(limit))
        with self._lock:
            if rule_version:
                rows = self._conn.execute("SELECT * FROM batch_checkpoints WHERE rule_version=? ORDER BY revision DESC LIMIT ?", (rule_version, cap)).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM batch_checkpoints ORDER BY checkpoint_id DESC LIMIT ?", (cap,)).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def list_active_shards(self, rule_version: str) -> list[ShardRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM committed_shards WHERE rule_version=? AND status='active' ORDER BY revision ASC, shard_id ASC", (rule_version,)
            ).fetchall()
        return [self._row_to_shard(r) for r in rows]

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleRecord:
        return RuleRecord(
            str(row["rule_version"]), json.loads(row["profile_json"]),
            tuple(float(v) for v in json.loads(row["initial_weights_json"])),
            float(row["initial_bias"]), bool(row["is_active"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            int(row["checkpoint_id"]), str(row["rule_version"]), int(row["revision"]), str(row["shard_id"]),
            str(row["event_type"]), tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]),
            str(row["summary_digest"]), float(row["pre_loss"]), float(row["post_loss"]),
            int(row["active_count"]), float(row["total_weight"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_shard(row: sqlite3.Row) -> ShardRecord:
        return ShardRecord(
            str(row["shard_id"]), str(row["rule_version"]), int(row["revision"]), str(row["status"]),
            json.loads(row["payload_json"]), str(row["summary_digest"]), int(row["active_count"]),
            float(row["total_weight"]), str(row["retract_reason"]), str(row["created_at"]),
        )
