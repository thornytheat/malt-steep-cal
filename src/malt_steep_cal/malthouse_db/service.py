"""SQLite WAL persistence ledger with idempotency, optimistic locks, and shard rollback.

Versioning model
----------------
A *rule name* (the client-facing ``rule_version`` token in the HTTP/CLI contract)
may be republished with a changed process profile.  Every publish appends an
immutable *rule snapshot* row:

* the first snapshot of a name uses the name itself as its immutable snapshot
  key (``rule_versions.rule_version`` primary key), keeping all historical
  callers and receipts stable;
* later, content-distinct republishes mint a unique snapshot key
  (``<name>@rev<N>-<content-hash>``) with a monotonic ``rule_revision``.

Committed shards, checkpoints and receipts pin the exact snapshot key that was
active when they were produced, so retracting an old batch always replays with
the frozen profile and baseline of the original process — even after the same
named rule has been modified and reactivated.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Sequence

from malt_steep_cal.enzyme_accum.contracts import GradientStepResult

from .contracts import (
    CheckpointRecord,
    CommitReceipt,
    IdempotencyPayloadConflictError,
    RevisionConflictError,
    RuleRecord,
    ShardNotFoundError,
    ShardRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "rule_version TEXT PRIMARY KEY, "
    "rule_name TEXT NOT NULL DEFAULT '', "
    "rule_revision INTEGER NOT NULL DEFAULT 1, "
    "profile_json TEXT NOT NULL, "
    "initial_weights_json TEXT NOT NULL, initial_bias REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, content_digest TEXT NOT NULL DEFAULT '', "
    "created_at TEXT NOT NULL, UNIQUE(rule_name, rule_revision));"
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
    "revision INTEGER NOT NULL, request_digest TEXT NOT NULL DEFAULT '', "
    "response_json TEXT NOT NULL, created_at TEXT NOT NULL);"
)

_INS_CP_SQL = (
    "INSERT INTO batch_checkpoints (rule_version, revision, shard_id, event_type, "
    "weights_json, bias, summary_digest, pre_loss, post_loss, active_count, total_weight, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_INS_RECEIPT_SQL = (
    "INSERT INTO idempotency_receipts "
    "(idempotency_key, rule_version, shard_id, revision, request_digest, response_json, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rule_content_digest(profile_dict: dict[str, Any],
                        initial_weights: Sequence[float], initial_bias: float) -> str:
    """Stable fingerprint of a frozen process definition (profile + baseline)."""
    material = {
        "profile": dict(profile_dict),
        "initial_weights": [float(v) for v in initial_weights],
        "initial_bias": float(initial_bias),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
            self._migrate_legacy_schema_unlocked()

    def _migrate_legacy_schema_unlocked(self) -> None:
        """Add snapshot-versioning columns to databases created by the baseline schema."""
        rule_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(rule_versions)")}
        legacy_rules = "rule_name" not in rule_cols
        if legacy_rules:
            self._conn.execute("ALTER TABLE rule_versions ADD COLUMN rule_name TEXT NOT NULL DEFAULT ''")
        if "rule_revision" not in rule_cols:
            self._conn.execute("ALTER TABLE rule_versions ADD COLUMN rule_revision INTEGER NOT NULL DEFAULT 1")
        if "content_digest" not in rule_cols:
            self._conn.execute("ALTER TABLE rule_versions ADD COLUMN content_digest TEXT NOT NULL DEFAULT ''")
        self._conn.execute("UPDATE rule_versions SET rule_name = rule_version WHERE rule_name = ''")
        if legacy_rules:
            # Baseline rows used the rule token itself as the primary key and were
            # upserted in place; treat each surviving row as the revision-1 snapshot.
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_rule_versions_name_rev "
                "ON rule_versions(rule_name, rule_revision)"
            )

        receipt_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(idempotency_receipts)")}
        if "request_digest" not in receipt_cols:
            self._conn.execute(
                "ALTER TABLE idempotency_receipts ADD COLUMN request_digest TEXT NOT NULL DEFAULT ''"
            )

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
        """Register (or idempotently re-activate) an immutable process snapshot.

        ``rule_version`` is the stable client-facing rule name.  Republishing the
        same name with an identical definition returns the existing snapshot;
        republishing with changed parameters appends a new immutable snapshot
        and, when ``activate`` is true, points the active process at it.
        """
        name = str(rule_version).strip()
        if not name:
            raise ValueError("rule_version must be a non-empty rule name")
        now = _utc_now_iso()
        w_list = tuple(float(v) for v in initial_weights)
        w_json = json.dumps(list(w_list))
        digest = rule_content_digest(profile_dict, w_list, initial_bias)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                same_row = self._conn.execute(
                    "SELECT * FROM rule_versions WHERE rule_name=? AND content_digest=? "
                    "ORDER BY rule_revision DESC LIMIT 1",
                    (name, digest),
                ).fetchone()
                if same_row is not None:
                    key = str(same_row["rule_version"])
                    if activate:
                        self._conn.execute("UPDATE rule_versions SET is_active = 0")
                        self._conn.execute("UPDATE rule_versions SET is_active = 1 WHERE rule_version=?", (key,))
                    self._conn.execute("COMMIT")
                    row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version=?", (key,)).fetchone()
                    return self._row_to_rule(row)

                latest = self._conn.execute(
                    "SELECT rule_revision FROM rule_versions WHERE rule_name=? "
                    "ORDER BY rule_revision DESC LIMIT 1",
                    (name,),
                ).fetchone()
                next_rev = int(latest["rule_revision"]) + 1 if latest is not None else 1

                if next_rev == 1:
                    key = name
                else:
                    base = f"{name}@rev{next_rev:03d}-{digest[:10]}"
                    key = base
                    suffix = 1
                    while self._conn.execute(
                        "SELECT 1 FROM rule_versions WHERE rule_version=?", (key,)
                    ).fetchone() is not None:
                        key = f"{base}-{suffix}"
                        suffix += 1

                stored_profile = dict(profile_dict)
                stored_profile["rule_version"] = key
                profile_json = json.dumps(stored_profile, sort_keys=True)

                if activate:
                    self._conn.execute("UPDATE rule_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO rule_versions (rule_version, rule_name, rule_revision, profile_json, "
                    "initial_weights_json, initial_bias, is_active, content_digest, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (key, name, next_rev, profile_json, w_json, float(initial_bias), int(bool(activate)), digest, now),
                )
                if self._conn.execute(
                    "SELECT 1 FROM batch_checkpoints WHERE rule_version=? AND revision=0", (key,)
                ).fetchone() is None:
                    self._insert_cp(key, 0, "INIT", "rule_init", w_list, float(initial_bias), "init", 0.0, 0.0, 0, 0.0, now)
                self._conn.execute("COMMIT")
                row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version=?", (key,)).fetchone()
                return self._row_to_rule(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_rule(self, rule_version: str) -> RuleRecord:
        """Return the immutable snapshot whose exact snapshot key is ``rule_version``."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version=?", (rule_version,)).fetchone()
        if row is None:
            raise KeyError(f"Rule version not registered in ledger: {rule_version}")
        return self._row_to_rule(row)

    def resolve_rule(self, rule_version_or_name: str | None) -> RuleRecord:
        """Resolve a client-supplied rule token to the snapshot a report must use.

        A stable rule *name* always resolves to its newest published snapshot
        (the new process takes effect immediately).  A minted immutable snapshot
        key resolves exactly to that historical snapshot.  ``None`` resolves to
        the currently active snapshot.
        """
        with self._lock:
            if rule_version_or_name is None or str(rule_version_or_name).strip() == "":
                row = self._conn.execute(
                    "SELECT * FROM rule_versions WHERE is_active = 1 "
                    "ORDER BY rule_revision DESC, created_at DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    raise KeyError("No active rule version registered in ledger")
                return self._row_to_rule(row)

            token = str(rule_version_or_name).strip()
            row = self._conn.execute(
                "SELECT * FROM rule_versions WHERE rule_name=? ORDER BY rule_revision DESC LIMIT 1",
                (token,),
            ).fetchone()
            if row is not None:
                return self._row_to_rule(row)
            row = self._conn.execute(
                "SELECT * FROM rule_versions WHERE rule_version=?", (token,)
            ).fetchone()
            if row is not None:
                return self._row_to_rule(row)
        raise KeyError(f"Rule version not registered in ledger: {rule_version_or_name}")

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

    def get_committed_shard(self, shard_id: str) -> ShardRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM committed_shards WHERE shard_id=?", (shard_id,)).fetchone()
        return self._row_to_shard(row) if row is not None else None

    def lookup_idempotency(self, idempotency_key: str) -> CommitReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM idempotency_receipts WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        if row is None:
            return None
        payload = json.loads(row["response_json"])
        payload["idempotent_replay"] = True
        digest = str(row["request_digest"] or "") if "request_digest" in row.keys() else ""
        return CommitReceipt(
            str(row["idempotency_key"]), str(row["rule_version"]), str(row["shard_id"]),
            int(row["revision"]), True, payload, request_digest=digest,
        )

    @staticmethod
    def _receipt_from_row(row: sqlite3.Row, replay: bool) -> CommitReceipt:
        payload = json.loads(row["response_json"])
        payload["idempotent_replay"] = replay
        digest = str(row["request_digest"] or "") if "request_digest" in row.keys() else ""
        return CommitReceipt(
            str(row["idempotency_key"]), str(row["rule_version"]), str(row["shard_id"]),
            int(row["revision"]), replay, payload, request_digest=digest,
        )

    def commit_shard_checkpoint(
        self, shard_id: str, idempotency_key: str, step_result: GradientStepResult,
        samples_payload: Sequence[dict[str, Any]], response_extra: dict[str, Any] | None = None,
        expected_revision: int | None = None, request_digest: str = "",
    ) -> CommitReceipt:
        now, rule_ver = _utc_now_iso(), step_result.rule_version
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM idempotency_receipts WHERE idempotency_key=?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    existing_digest = str(existing["request_digest"] or "") if "request_digest" in existing.keys() else ""
                    if request_digest and existing_digest and request_digest != existing_digest:
                        raise IdempotencyPayloadConflictError(
                            f"Idempotency key {idempotency_key!r} was already committed with a different "
                            f"sample payload (digest {existing_digest[:12]} != {request_digest[:12]}); "
                            "the original receipt must not be reused for changed sampling."
                        )
                    self._conn.execute("COMMIT")
                    return self._receipt_from_row(existing, True)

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
                    "request_digest": request_digest,
                    "weights": list(step_result.after_params.weights), "bias": step_result.after_params.bias,
                    "pre_loss": step_result.pre_loss, "post_loss": step_result.post_loss,
                    "active_sample_count": step_result.active_sample_count, "total_weight": step_result.total_weight,
                    "summary_digest": step_result.summary_digest, **(response_extra or {}),
                }
                self._conn.execute(
                    _INS_RECEIPT_SQL,
                    (idempotency_key, rule_ver, shard_id, next_rev, request_digest,
                     json.dumps(response_payload, sort_keys=True), now),
                )
                self._conn.execute("COMMIT")
                return CommitReceipt(
                    idempotency_key, rule_ver, shard_id, next_rev, False, response_payload,
                    request_digest=request_digest,
                )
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
                shard_row = self._conn.execute(
                    "SELECT * FROM committed_shards WHERE shard_id=? AND status='active'", (shard_id,)
                ).fetchone()
                if shard_row is None:
                    raise ShardNotFoundError(f"Active shard not found: {shard_id}")
                # The shard pins the exact immutable snapshot key of the process that
                # accepted it; the rule row loaded below is never the current name's
                # newest (possibly modified) profile.
                rule_ver = str(shard_row["rule_version"])
                next_rev = self._check_expected_rev(rule_ver, expected_revision, "retract") + 1
                self._conn.execute(
                    "UPDATE committed_shards SET status='retracted', retract_reason=? WHERE shard_id=?",
                    (reason, shard_id),
                )
                rule_row = self._conn.execute(
                    "SELECT * FROM rule_versions WHERE rule_version=?", (rule_ver,)
                ).fetchone()
                if rule_row is None:
                    raise KeyError(f"Pinned rule snapshot missing from ledger: {rule_ver}")
                rule_rec = self._row_to_rule(rule_row)
                rem_rows = self._conn.execute(
                    "SELECT * FROM committed_shards WHERE rule_version=? AND status='active' "
                    "ORDER BY revision ASC, shard_id ASC",
                    (rule_ver,),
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
                rows = self._conn.execute(
                    "SELECT * FROM batch_checkpoints WHERE rule_version=? ORDER BY revision DESC LIMIT ?",
                    (rule_version, cap),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM batch_checkpoints ORDER BY checkpoint_id DESC LIMIT ?", (cap,)
                ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def list_active_shards(self, rule_version: str) -> list[ShardRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM committed_shards WHERE rule_version=? AND status='active' "
                "ORDER BY revision ASC, shard_id ASC",
                (rule_version,),
            ).fetchall()
        return [self._row_to_shard(r) for r in rows]

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleRecord:
        keys = set(row.keys())
        return RuleRecord(
            str(row["rule_version"]), json.loads(row["profile_json"]),
            tuple(float(v) for v in json.loads(row["initial_weights_json"])),
            float(row["initial_bias"]), bool(row["is_active"]), str(row["created_at"]),
            rule_name=str(row["rule_name"]) if "rule_name" in keys and row["rule_name"] else str(row["rule_version"]),
            rule_revision=int(row["rule_revision"]) if "rule_revision" in keys and row["rule_revision"] is not None else 1,
            content_digest=str(row["content_digest"] or "") if "content_digest" in keys else "",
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
