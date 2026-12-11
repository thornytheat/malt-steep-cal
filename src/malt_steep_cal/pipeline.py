"""End-to-end orchestration pipeline binding intake, scaling, gating, folding, accumulation, and WAL ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from .barley_scale.contracts import ScalerProfile
from .barley_scale.service import BarleyScaleService
from .enzyme_accum.contracts import GradientStepResult, ModelParameters
from .enzyme_accum.service import EnzymeAccumService
from .extract_replay.service import ExtractReplayService
from .germinate_gate.contracts import GrainLimitsConfig
from .germinate_gate.service import GerminateGateService
from .kilnbed_fold.contracts import ShardFoldSummary
from .kilnbed_fold.service import KilnbedFoldService
from .malthouse_db.contracts import (
    CommitReceipt,
    IdempotencyPayloadConflictError,
    RuleRecord,
    ShardNotFoundError,
    ShardRecord,
)
from .malthouse_db.service import MalthouseLedgerService
from .steep_intake.contracts import SteepBoxSample, SteepWindow
from .steep_intake.service import SteepIntakeService

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_json_config(filename: str) -> dict[str, Any]:
    candidate = _PROJECT_ROOT / "config" / filename
    return json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else {}


def canonical_submission_digest(
    shard_id: str,
    samples: Sequence[SteepBoxSample | Mapping[str, Any]],
    chunk_size: int | None,
    rule_version: str | None,
) -> str:
    """Fingerprint the semantic content of an align submission.

    The digest covers the shard identity, the resolved chunking hint and the
    normalized sampled payload (but not the idempotency key or the optimistic
    revision guard).  Identical retries — including retries that land after a
    rule-version switch — produce the same digest; any changed sampling set
    produces a different one and must not reuse the original receipt.
    """
    normalized_samples: list[dict[str, Any]] = []
    for item in samples:
        if isinstance(item, SteepBoxSample):
            normalized_samples.append(item.to_dict())
        elif isinstance(item, Mapping):
            normalized_samples.append(SteepBoxSample.from_dict(item).to_dict())
        else:
            raise TypeError(f"Unsupported sample payload type: {type(item).__name__}")
    material = {
        "shard_id": str(shard_id),
        "rule_version": None if rule_version is None else str(rule_version),
        "chunk_size": None if chunk_size is None else int(chunk_size),
        "samples": normalized_samples,
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class MaltingCalibrationPipeline:
    """Coordinates germination box batch calibration, replay verification, and WAL ledger persistence."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        spec_override: Mapping[str, Any] | None = None,
        limits_override: Mapping[str, Any] | None = None,
    ) -> None:
        spec = dict(spec_override) if spec_override is not None else _load_json_config("malting_spec.json")
        limits_raw = dict(limits_override) if limits_override is not None else _load_json_config("grain_limits.json")
        win_cfg = spec.get("window_bounds_h", {"start_h": 0.0, "end_h": 144.0})
        self.intake = SteepIntakeService(SteepWindow(float(win_cfg["start_h"]), float(win_cfg["end_h"])))
        self.scaler = BarleyScaleService()
        self.gate = GerminateGateService(GrainLimitsConfig.from_dict(limits_raw) if limits_raw else GrainLimitsConfig())
        self.folder = KilnbedFoldService(decimal_precision=int(spec.get("decimal_precision", 50)))
        self.ledger = MalthouseLedgerService(db_path=db_path)
        self.replay = ExtractReplayService(self.intake, self.scaler, self.gate, self.folder)

        # Per immutable snapshot key: serializes the load-latest-params -> gradient
        # step -> checkpoint commit chain so concurrent reports form one coherent
        # revision chain.  Different versions use independent locks, so a version
        # switch never blocks reports landing on another snapshot.
        self._chain_locks: dict[str, threading.Lock] = {}
        self._chain_locks_guard = threading.Lock()

        self._default_weights = tuple(float(v) for v in spec.get("initial_weights", (0.42, -0.15, 0.28, -0.35, 0.22)))
        self._default_bias = float(spec.get("initial_bias", 78.4))
        self._default_chunk_size = int(spec.get("default_chunk_size", 4))
        sentinels = tuple(float(v) for v in limits_raw.get("missing_sentinels", (-999.0, -9999.0, 99999.0)))
        zero_eps = float(limits_raw.get("zero_variance_eps", 1e-12))

        default_ver = str(spec.get("default_rule_version", "v2026.04-pilsner"))
        rules_cfg = spec.get("rules") or {
            default_ver: {
                "means": [44.2, 16.5, 3.0, 1.35, 118.0], "stds": [2.4, 1.8, 0.85, 0.45, 22.0],
                "ridge_alpha": 0.08, "learning_rate": 0.18, "max_grad_norm": 12.5, "target_extract_pct": 81.2,
            }
        }
        for ver, cfg in rules_cfg.items():
            # Provisional profile only validates the submitted definition; the
            # ledger returns the immutable snapshot whose stored profile is the
            # one the numerical stack must use.
            provisional = ScalerProfile(
                rule_version=ver, means=tuple(float(v) for v in cfg["means"]),
                stds=tuple(float(v) for v in cfg["stds"]), missing_sentinels=sentinels,
                zero_variance_eps=zero_eps, ridge_alpha=float(cfg.get("ridge_alpha", 0.08)),
                learning_rate=float(cfg.get("learning_rate", 0.18)),
                max_grad_norm=float(cfg.get("max_grad_norm", 12.5)),
                target_extract_pct=float(cfg.get("target_extract_pct", 81.2)),
            )
            if self.ledger.get_active_rule() is None:
                rule_rec = self.ledger.publish_rule(
                    ver, provisional.to_dict(), self._default_weights, self._default_bias,
                    activate=(ver == default_ver),
                )
            else:
                try:
                    rule_rec = self.ledger.get_rule(ver)
                except KeyError:
                    rule_rec = self.ledger.publish_rule(
                        ver, provisional.to_dict(), self._default_weights, self._default_bias, activate=False
                    )
            frozen_profile = ScalerProfile.from_dict(rule_rec.profile_dict)
            self.scaler.register_profile(frozen_profile)

        active_rule = self.ledger.get_active_rule() or self.ledger.get_rule(default_ver)
        self._sync_accumulator_from_ledger(active_rule.rule_version)

    def _chain_lock(self, version_key: str) -> threading.Lock:
        with self._chain_locks_guard:
            lock = self._chain_locks.get(version_key)
            if lock is None:
                lock = threading.Lock()
                self._chain_locks[version_key] = lock
            return lock

    def close(self) -> None:
        self.ledger.close()

    def _params_from_ledger(self, rule_version: str) -> ModelParameters:
        rule = self.ledger.get_rule(rule_version)
        profile = ScalerProfile.from_dict(rule.profile_dict)
        if rule_version not in self.scaler.list_versions():
            self.scaler.register_profile(profile)
        latest = self.ledger.get_latest_checkpoint(rule_version)
        return ModelParameters(
            rule_version=rule_version,
            weights=latest.weights if latest else rule.initial_weights,
            bias=latest.bias if latest else rule.initial_bias,
            ridge_alpha=profile.ridge_alpha, learning_rate=profile.learning_rate, max_grad_norm=profile.max_grad_norm,
        )

    def _sync_accumulator_from_ledger(self, rule_version: str) -> EnzymeAccumService:
        self.accum = EnzymeAccumService(self._params_from_ledger(rule_version), fold_service=self.folder)
        return self.accum

    def health_snapshot(self) -> dict[str, Any]:
        active = self.ledger.get_active_rule()
        if active is not None:
            return {
                "status": "ok",
                # Stable client-facing rule name (the token used in publish/align).
                "active_rule_version": active.rule_name or active.rule_version,
                # Immutable snapshot key actually pinned by receipts/checkpoints.
                "active_version_id": active.rule_version,
                "active_rule_revision": active.rule_revision,
                "current_revision": self.ledger.get_current_revision(active.rule_version),
                "registered_rules": list(self.scaler.list_versions()),
                "journal_mode": self.ledger.journal_mode(),
            }
        ver = self.accum.active_rule_version
        return {
            "status": "ok", "active_rule_version": ver, "active_version_id": ver,
            "active_rule_revision": 1,
            "current_revision": self.ledger.get_current_revision(ver),
            "registered_rules": list(self.scaler.list_versions()),
            "journal_mode": self.ledger.journal_mode(),
        }

    def publish_rule_version(
        self, rule_version: str, means: Sequence[float], stds: Sequence[float],
        ridge_alpha: float = 0.08, learning_rate: float = 0.18, max_grad_norm: float = 12.5,
        initial_weights: Sequence[float] | None = None, initial_bias: float | None = None, activate: bool = True,
    ) -> dict[str, Any]:
        label = str(rule_version).strip()
        if not label:
            raise ValueError("rule_version must be a non-empty rule name")
        # Validate the submitted definition up front; the ledger freezes the
        # returned snapshot (with its immutable key) and never mutates old rows.
        provisional = ScalerProfile(
            label, tuple(float(v) for v in means), tuple(float(v) for v in stds),
            ridge_alpha=float(ridge_alpha), learning_rate=float(learning_rate),
            max_grad_norm=float(max_grad_norm),
        )
        w0 = tuple(float(v) for v in initial_weights) if initial_weights is not None else self._default_weights
        b0 = float(initial_bias) if initial_bias is not None else self._default_bias
        rule_rec = self.ledger.publish_rule(
            label, provisional.to_dict(), w0, b0, activate=activate,
        )
        frozen_profile = ScalerProfile.from_dict(rule_rec.profile_dict)
        self.scaler.register_profile(frozen_profile)
        flushed = int(getattr(self.accum, "micro_batch_count", 0)) if activate else 0
        if activate:
            # Swap the lightweight CLI/health accumulator to the new snapshot.
            # In-flight align calls own private accumulators pinned to their
            # resolved snapshot, so this O(1) swap neither blocks nor corrupts
            # concurrent reporting.
            self.accum = EnzymeAccumService(
                ModelParameters(
                    rule_rec.rule_version, w0, b0,
                    frozen_profile.ridge_alpha, frozen_profile.learning_rate, frozen_profile.max_grad_norm,
                ),
                fold_service=self.folder,
            )
        return {
            # Echo the stable rule name for API compatibility; version_id is the
            # immutable snapshot identity shared by receipt and booked weights.
            "rule_version": label,
            "version_id": rule_rec.rule_version,
            "rule_name": rule_rec.rule_name,
            "rule_revision": rule_rec.rule_revision,
            "activated": rule_rec.is_active,
            "flushed_micro_batches": flushed,
            "current_revision": self.ledger.get_current_revision(rule_rec.rule_version),
            "profile": frozen_profile.to_dict(),
        }

    def align_batch(
        self, shard_id: str, idempotency_key: str, samples: Sequence[SteepBoxSample | Mapping[str, Any]],
        rule_version: str | None = None, chunk_size: int | None = None, expected_revision: int | None = None,
    ) -> CommitReceipt:
        raw_samples = list(samples)
        request_digest = canonical_submission_digest(shard_id, raw_samples, chunk_size, rule_version)

        # Idempotency first: an identical retry (even after a rule switch) returns
        # the original receipt and creates no records.  A reused key with changed
        # sampling is rejected instead of handing back the stale receipt.
        existing = self.ledger.lookup_idempotency(idempotency_key)
        if existing is not None:
            if (
                existing.request_digest
                and request_digest
                and existing.request_digest != request_digest
            ):
                raise IdempotencyPayloadConflictError(
                    f"Idempotency key {idempotency_key!r} was reused with changed samples; "
                    "the original success receipt belongs to the original sampling and cannot be reused."
                )
            return existing

        # Pin the exact immutable process snapshot for this submission.  A stable
        # rule name resolves to its newest published revision (new process takes
        # effect immediately); the returned key is what every downstream stage
        # (scaling/folding/accumulation/ledger/receipt) shares.
        rule_rec = self.ledger.resolve_rule(rule_version)
        version_key = rule_rec.rule_version
        profile = ScalerProfile.from_dict(rule_rec.profile_dict)
        self.scaler.register_profile(profile)

        step_chunk = max(1, int(chunk_size or self._default_chunk_size))

        # The expensive deterministic numeric work runs on request-local objects
        # and outside any chain lock, so concurrent box reports keep full
        # parallelism and a version switch cannot invalidate an in-flight batch.
        intake_batch = self.intake.ingest_batch(raw_samples, rule_version=version_key, shard_id=shard_id)
        decisions, gate_summary = self.gate.evaluate_batch(
            self.scaler.transform_batch(intake_batch.records, version_key)
        )
        dim = len(profile.means)
        # Fold and merge chunks streaming so a 600-box shard never retains all
        # per-chunk Decimal summaries at once (peak memory stays at the baseline).
        merged_summary = ShardFoldSummary.empty(version_key, dim)
        for offset in range(0, len(decisions), step_chunk):
            chunk_summary = self.folder.fold_decisions(
                decisions[offset : offset + step_chunk], version_key, dim
            )
            merged_summary = self.folder.merge_summaries(merged_summary, chunk_summary)
        raw_dicts = [
            s.to_dict() if isinstance(s, SteepBoxSample) else SteepBoxSample.from_dict(s).to_dict()
            for s in raw_samples
        ]
        extra: dict[str, Any] = {
            "padded_count": intake_batch.padded_count, "window_clipped_count": intake_batch.window_clipped_count,
            "long_tail_retained_count": gate_summary.long_tail_retained_count,
            "quarantined_count": gate_summary.quarantined_count, "degraded_count": gate_summary.degraded_count,
            "rule_name": rule_rec.rule_name, "rule_revision": rule_rec.rule_revision,
            "version_id": version_key,
        }

        # Serialize only the cheap chain advance per snapshot: seed from the
        # latest committed checkpoint of THIS version, take the one clipped ridge
        # step over the shard's merged statistics, audit, and commit.  This makes
        # the receipt weights and the booked checkpoint the same version and a
        # coherent revision chain under concurrency.
        with self._chain_lock(version_key):
            latest = self.ledger.get_latest_checkpoint(version_key)
            params = ModelParameters(
                version_key,
                latest.weights if latest is not None else rule_rec.initial_weights,
                latest.bias if latest is not None else rule_rec.initial_bias,
                profile.ridge_alpha, profile.learning_rate, profile.max_grad_norm,
            )
            accum = EnzymeAccumService(params, fold_service=self.folder)
            accum.accumulate_summary(merged_summary)
            step_res = accum.finalize_step(reset_buffer=True)
            audit = self.replay.audit_residuals(decisions, gate_summary, step_res)
            extra["residual_audit"] = audit.to_dict()
            return self.ledger.commit_shard_checkpoint(
                shard_id, idempotency_key, step_res, raw_dicts, response_extra=extra,
                expected_revision=expected_revision, request_digest=request_digest,
            )

    def _replay_remaining_shards(self, rule_record: RuleRecord, remaining_shards: list[ShardRecord]) -> GradientStepResult:
        profile = ScalerProfile.from_dict(rule_record.profile_dict)
        if rule_record.rule_version not in self.scaler.list_versions():
            self.scaler.register_profile(profile)
        params = ModelParameters(
            rule_record.rule_version, rule_record.initial_weights, rule_record.initial_bias,
            profile.ridge_alpha, profile.learning_rate, profile.max_grad_norm,
        )
        replay_accum = EnzymeAccumService(params, fold_service=self.folder)
        if not remaining_shards:
            return replay_accum.finalize_step(reset_buffer=True)
        dim, last_step = len(params.weights), None
        for shard in remaining_shards:
            intake_batch = self.intake.ingest_batch(shard.samples_payload, rule_record.rule_version, shard.shard_id)
            decisions, _ = self.gate.evaluate_batch(self.scaler.transform_batch(intake_batch.records, rule_record.rule_version))
            replay_accum.accumulate_summary(self.folder.fold_decisions(decisions, rule_record.rule_version, dim))
            last_step = replay_accum.finalize_step(reset_buffer=True)
        assert last_step is not None
        return last_step

    def retract_shard(
        self, shard_id: str, reason: str = "sensor_fault_retraction", expected_revision: int | None = None
    ) -> dict[str, Any]:
        shard_meta = self.ledger.get_committed_shard(shard_id)
        if shard_meta is None:
            raise ShardNotFoundError(f"Active shard not found: {shard_id}")
        # Serialize against concurrent align commits on the SAME pinned snapshot;
        # aligns on other rule versions keep running on their own chain lock.
        with self._chain_lock(shard_meta.rule_version):
            checkpoint, remaining_count = self.ledger.retract_shard(
                shard_id, reason, self._replay_remaining_shards, expected_revision=expected_revision,
            )
        self._sync_accumulator_from_ledger(checkpoint.rule_version)
        return {"retracted_shard_id": shard_id, "remaining_active_shards": remaining_count, "checkpoint": checkpoint.to_dict()}

    def list_checkpoints(self, rule_version: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return [rec.to_dict() for rec in self.ledger.list_checkpoints(rule_version=rule_version, limit=limit)]

    def run_demo(self) -> dict[str, Any]:
        samples = self.replay.generate_synthetic_boxes(box_count=32, seed=1406)
        rule_ver = self.accum.active_rule_version
        eq = self.replay.verify_five_mode_equivalence(samples, self._params_from_ledger(rule_ver), rule_ver, chunk_size=4)
        receipt = self.align_batch("DEMO-SHARD-01", "demo-idem-01", samples, rule_version=rule_ver, chunk_size=4)
        return {
            "rule_version": rule_ver,
            "five_mode_equivalence": {
                "passed": eq.passed, "all_digests_equal": eq.all_digests_equal,
                "max_weight_diff": eq.max_weight_diff, "max_bias_diff": eq.max_bias_diff,
                "modes": [m.mode for m in eq.modes],
            },
            "commit_receipt": receipt.response_payload,
        }

    def run_fault_replay(self) -> dict[str, Any]:
        rule_ver = self.accum.active_rule_version
        base_samples = self.replay.generate_synthetic_boxes(box_count=16, seed=99)
        fault_batch = list(base_samples) + [
            SteepBoxSample("BOX-CLIP", "LOT-EDGE", 901, 144.0, 44.5, 16.5, 3.0, 1.4, 120.0, 80.5),
            SteepBoxSample("BOX-STALL", "LOT-FAULT", 902, 62.0, 45.0, 22.0, 0.0, 6.9, 105.0, 73.0),
            SteepBoxSample("BOX-WINTER", "LOT-WINTER", 903, 126.0, 49.8, 15.4, 3.5, 2.7, 210.0, 79.4, barley_cultivar="winter_high_protein"),
        ]
        r1 = self.align_batch("SHARD-GOOD", "replay-good", base_samples, rule_version=rule_ver)
        r2 = self.align_batch("SHARD-MIX", "replay-mix", fault_batch, rule_version=rule_ver)
        retracted = self.retract_shard("SHARD-MIX", reason="fault_replay_rollback")
        rollback_diff = max(abs(a - b) for a, b in zip(r1.response_payload["weights"], retracted["checkpoint"]["weights"]))
        norm_hi = self.scaler.safe_l2_norm([3.0e120, 4.0e120])
        norm_lo = self.scaler.safe_l2_norm([3.0e-120, 4.0e-120])
        shifted = self.folder.fold_shifted_series([(1e9 + 0.001, 1.0), (1e9 + 0.003, 1.0), (1e9 + 0.005, 1.0)])
        return {
            "window_clipped_count": r2.response_payload["window_clipped_count"],
            "quarantined_count": r2.response_payload["quarantined_count"],
            "long_tail_retained_count": r2.response_payload["long_tail_retained_count"],
            "rollback_weight_diff": rollback_diff,
            "rollback_exact_match": rollback_diff <= 1e-12,
            "extreme_norm_1e120_finite": abs(norm_hi - 5.0e120) / 5.0e120 < 1e-12,
            "extreme_norm_1e_neg120_finite": abs(norm_lo - 5.0e-120) / 5.0e-120 < 1e-12,
            "shifted_1e9_variance_accurate": abs(shifted.weighted_variance - (8.0e-6 / 3.0)) < 1e-14,
            "all_passed": (
                rollback_diff <= 1e-12 and r2.response_payload["window_clipped_count"] >= 1
                and r2.response_payload["quarantined_count"] >= 1 and r2.response_payload["long_tail_retained_count"] >= 1
            ),
        }
