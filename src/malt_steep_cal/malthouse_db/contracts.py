"""Contracts and exceptions for the SQLite WAL malting checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RevisionConflictError(RuntimeError):
    """Raised when optimistic lock expected_revision does not match current ledger revision."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with a different request payload.

    The original receipt is bound to the exact canonical submission (including the
    sampled payload); a changed sampling set must never reuse that receipt.
    """


# Descriptive alias used by the version-switch reconciliation path.
IdempotencyPayloadConflictError = IdempotencyConflictError


class ShardNotFoundError(KeyError):
    """Raised when attempting to retract an unknown or already-retracted shard."""


@dataclass(frozen=True)
class RuleRecord:
    """Persisted immutable malting rule snapshot and its frozen model baseline.

    ``rule_version`` is the immutable snapshot key threaded through the whole
    numerical stack.  For the first snapshot published under a client-facing
    rule name it equals ``rule_name``; later revisions of the same named rule
    receive a unique minted key so historical batches keep their original frozen
    profile and baseline forever.
    """

    rule_version: str
    profile_dict: dict[str, Any]
    initial_weights: tuple[float, ...]
    initial_bias: float
    is_active: bool
    created_at: str
    rule_name: str = ""
    rule_revision: int = 1
    content_digest: str = ""

    @property
    def version_id(self) -> str:
        """Explicit alias for the immutable snapshot key."""
        return self.rule_version


@dataclass(frozen=True)
class ShardRecord:
    """Persisted germination shard payload and lifecycle state."""

    shard_id: str
    rule_version: str
    revision: int
    status: str
    samples_payload: list[dict[str, Any]]
    summary_digest: str
    active_count: int
    total_weight: float
    retract_reason: str
    created_at: str


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted model weight checkpoint at a specific rule revision."""

    checkpoint_id: int
    rule_version: str
    revision: int
    shard_id: str
    event_type: str
    weights: tuple[float, ...]
    bias: float
    summary_digest: str
    pre_loss: float
    post_loss: float
    active_count: int
    total_weight: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "rule_version": self.rule_version,
            "revision": self.revision,
            "shard_id": self.shard_id,
            "event_type": self.event_type,
            "weights": list(self.weights),
            "bias": self.bias,
            "summary_digest": self.summary_digest,
            "pre_loss": self.pre_loss,
            "post_loss": self.post_loss,
            "active_count": self.active_count,
            "total_weight": self.total_weight,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent commit result returned for shard alignment submissions."""

    idempotency_key: str
    rule_version: str
    shard_id: str
    revision: int
    idempotent_replay: bool
    response_payload: dict[str, Any]
    request_digest: str = ""
