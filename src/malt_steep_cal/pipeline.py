"""End-to-end orchestration pipeline binding intake, scaling, gating, folding, accumulation, and WAL ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .barley_scale.contracts import ScalerProfile
from .barley_scale.service import BarleyScaleService
from .enzyme_accum.contracts import GradientStepResult, ModelParameters
from .enzyme_accum.service import EnzymeAccumService
from .extract_replay.service import ExtractReplayService
from .germinate_gate.contracts import GrainLimitsConfig
from .germinate_gate.service import GerminateGateService
from .kilnbed_fold.service import KilnbedFoldService
from .malthouse_db.contracts import CommitReceipt, RuleRecord, ShardRecord
from .malthouse_db.service import MalthouseLedgerService
from .steep_intake.contracts import SteepBoxSample, SteepWindow
from .steep_intake.service import SteepIntakeService

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_json_config(filename: str) -> dict[str, Any]:
    candidate = _PROJECT_ROOT / "config" / filename
    return json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else {}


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
            profile = ScalerProfile(
                rule_version=ver, means=tuple(float(v) for v in cfg["means"]),
                stds=tuple(float(v) for v in cfg["stds"]), missing_sentinels=sentinels,
                zero_variance_eps=zero_eps, ridge_alpha=float(cfg.get("ridge_alpha", 0.08)),
                learning_rate=float(cfg.get("learning_rate", 0.18)),
                max_grad_norm=float(cfg.get("max_grad_norm", 12.5)),
                target_extract_pct=float(cfg.get("target_extract_pct", 81.2)),
            )
            self.scaler.register_profile(profile)
            if self.ledger.get_active_rule() is None:
                self.ledger.publish_rule(ver, profile.to_dict(), self._default_weights, self._default_bias, activate=(ver == default_ver))
            else:
                try:
                    self.ledger.get_rule(ver)
                except KeyError:
                    self.ledger.publish_rule(ver, profile.to_dict(), self._default_weights, self._default_bias, activate=False)

        active_rule = self.ledger.get_active_rule() or self.ledger.get_rule(default_ver)
        self._sync_accumulator_from_ledger(active_rule.rule_version)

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
        ver = active.rule_version if active else self.accum.active_rule_version
        return {
            "status": "ok", "active_rule_version": ver,
            "current_revision": self.ledger.get_current_revision(ver),
            "registered_rules": list(self.scaler.list_versions()),
            "journal_mode": self.ledger.journal_mode(),
        }

    def publish_rule_version(
        self, rule_version: str, means: Sequence[float], stds: Sequence[float],
        ridge_alpha: float = 0.08, learning_rate: float = 0.18, max_grad_norm: float = 12.5,
        initial_weights: Sequence[float] | None = None, initial_bias: float | None = None, activate: bool = True,
    ) -> dict[str, Any]:
        profile = ScalerProfile(
            rule_version, tuple(float(v) for v in means), tuple(float(v) for v in stds),
            ridge_alpha=float(ridge_alpha), learning_rate=float(learning_rate), max_grad_norm=float(max_grad_norm),
        )
        self.scaler.register_profile(profile)
        w0 = tuple(float(v) for v in initial_weights) if initial_weights is not None else self._default_weights
        b0 = float(initial_bias) if initial_bias is not None else self._default_bias
        rule_rec = self.ledger.publish_rule(rule_version, profile.to_dict(), w0, b0, activate=activate)
        flushed = 0
        if activate:
            flushed = self.accum.switch_rule_version(
                ModelParameters(rule_version, w0, b0, profile.ridge_alpha, profile.learning_rate, profile.max_grad_norm)
            )
        return {
            "rule_version": rule_rec.rule_version, "activated": rule_rec.is_active,
            "flushed_micro_batches": flushed, "current_revision": self.ledger.get_current_revision(rule_version),
            "profile": profile.to_dict(),
        }

    def align_batch(
        self, shard_id: str, idempotency_key: str, samples: Sequence[SteepBoxSample | Mapping[str, Any]],
        rule_version: str | None = None, chunk_size: int | None = None, expected_revision: int | None = None,
    ) -> CommitReceipt:
        existing = self.ledger.lookup_idempotency(idempotency_key)
        if existing is not None:
            return existing
        active = self.ledger.get_active_rule()
        target_ver = rule_version or (active.rule_version if active else self.accum.active_rule_version)
        self._sync_accumulator_from_ledger(target_ver)
        step_chunk = max(1, int(chunk_size or self._default_chunk_size))

        intake_batch = self.intake.ingest_batch(samples, rule_version=target_ver, shard_id=shard_id)
        decisions, gate_summary = self.gate.evaluate_batch(self.scaler.transform_batch(intake_batch.records, target_ver))
        dim = len(self.accum.current_params.weights)
        for offset in range(0, len(decisions), step_chunk):
            self.accum.accumulate_summary(self.folder.fold_decisions(decisions[offset : offset + step_chunk], target_ver, dim))

        step_res = self.accum.finalize_step(reset_buffer=True)
        audit = self.replay.audit_residuals(decisions, gate_summary, step_res)
        raw_dicts = [s.to_dict() if isinstance(s, SteepBoxSample) else SteepBoxSample.from_dict(s).to_dict() for s in samples]
        extra = {
            "padded_count": intake_batch.padded_count, "window_clipped_count": intake_batch.window_clipped_count,
            "long_tail_retained_count": gate_summary.long_tail_retained_count,
            "quarantined_count": gate_summary.quarantined_count, "degraded_count": gate_summary.degraded_count,
            "residual_audit": audit.to_dict(),
        }
        return self.ledger.commit_shard_checkpoint(
            shard_id, idempotency_key, step_res, raw_dicts, response_extra=extra, expected_revision=expected_revision,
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
