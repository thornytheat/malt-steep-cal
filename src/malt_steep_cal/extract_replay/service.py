"""Service for residual reconciliation, five-mode reorder verification, and O(N) benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from malt_steep_cal.barley_scale.service import BarleyScaleService
from malt_steep_cal.enzyme_accum.contracts import GradientStepResult, ModelParameters
from malt_steep_cal.enzyme_accum.service import EnzymeAccumService
from malt_steep_cal.germinate_gate.contracts import GateDecision, GateSummary
from malt_steep_cal.germinate_gate.service import GerminateGateService
from malt_steep_cal.kilnbed_fold.service import KilnbedFoldService
from malt_steep_cal.steep_intake.contracts import SteepBoxSample
from malt_steep_cal.steep_intake.service import SteepIntakeService

from .contracts import (
    BenchmarkReport,
    EquivalenceModeResult,
    FiveModeEquivalenceReport,
    ResidualAuditReport,
)


class ExtractReplayService:
    """Verifies extract-yield residual conservation, five-mode equivalence, and streaming performance."""

    def __init__(
        self, intake: SteepIntakeService, scaler: BarleyScaleService,
        gate: GerminateGateService, folder: KilnbedFoldService,
    ) -> None:
        self._intake = intake
        self._scaler = scaler
        self._gate = gate
        self._folder = folder

    @staticmethod
    def _weighted_error_metrics(decisions: Sequence[GateDecision], params: ModelParameters) -> tuple[float, float, int]:
        w_sum = sq_sum = abs_sum = 0.0
        count = 0
        for dec in decisions:
            if not dec.vector.active_mask or dec.effective_weight <= 0.0:
                continue
            err = params.predict(dec.vector.scaled_features) - dec.vector.target_extract
            w = dec.effective_weight
            w_sum += w
            sq_sum += w * err * err
            abs_sum += w * abs(err)
            count += 1
        if w_sum <= 0.0 or count == 0:
            return 0.0, 0.0, 0
        return math.sqrt(sq_sum / w_sum), abs_sum / w_sum, count

    def audit_residuals(
        self, decisions: Sequence[GateDecision], gate_summary: GateSummary,
        step_result: GradientStepResult, tolerance: float = 1e-9,
    ) -> ResidualAuditReport:
        pre_rmse, pre_mae, active_cnt = self._weighted_error_metrics(decisions, step_result.before_params)
        post_rmse, post_mae, _ = self._weighted_error_metrics(decisions, step_result.after_params)
        reconstructed_w = (
            gate_summary.effective_active_weight + gate_summary.quarantined_weight + gate_summary.degraded_lost_weight
        )
        weight_err = abs(gate_summary.eligible_input_weight - reconstructed_w)
        obj_delta = step_result.post_loss - step_result.pre_loss
        return ResidualAuditReport(
            step_result.rule_version, active_cnt, pre_rmse, post_rmse, pre_mae, post_mae,
            step_result.pre_loss, step_result.post_loss, obj_delta,
            obj_delta <= tolerance, weight_err <= tolerance, weight_err,
        )

    def _run_mode(
        self, mode: str, chunks: Sequence[Sequence[GateDecision]],
        initial_params: ModelParameters, rule_version: str, tree_fold: bool = False,
    ) -> EquivalenceModeResult:
        accum = EnzymeAccumService(initial_params=initial_params, fold_service=self._folder)
        dim = len(initial_params.weights)
        summaries = [self._folder.fold_decisions(chunk, rule_version=rule_version, feature_dim=dim) for chunk in chunks]
        if tree_fold:
            accum.accumulate_summary(self._folder.fold_shard_tree(summaries, rule_version=rule_version, feature_dim=dim))
        else:
            accum.accumulate_sequence(summaries)
        step = accum.finalize_step(reset_buffer=True)
        return EquivalenceModeResult(
            mode, len(chunks), step.summary_digest, step.after_params.weights,
            step.after_params.bias, step.pre_loss, step.post_loss,
        )

    def verify_five_mode_equivalence(
        self, raw_samples: Sequence[SteepBoxSample | dict], initial_params: ModelParameters,
        rule_version: str, chunk_size: int = 4, seed: int = 202611, tol: float = 1e-12,
    ) -> FiveModeEquivalenceReport:
        batch = self._intake.ingest_batch(raw_samples, rule_version=rule_version, shard_id="EQ-VERIFY")
        decisions, _ = self._gate.evaluate_batch(self._scaler.transform_batch(batch.records, rule_version=rule_version))
        step_k = max(1, chunk_size)

        shuffled_raw = list(raw_samples)
        random.Random(seed).shuffle(shuffled_raw)
        shuf_batch = self._intake.ingest_batch(shuffled_raw, rule_version=rule_version, shard_id="EQ-SHUF")
        shuf_dec, _ = self._gate.evaluate_batch(self._scaler.transform_batch(shuf_batch.records, rule_version=rule_version))

        uneven_chunks = [
            self._gate.evaluate_batch(self._scaler.transform_batch(shard, rule_version=rule_version))[0]
            for shard in self._intake.partition_uneven_shards(batch.records, ratios=(1, 2, 3, 5))
        ]
        results = (
            self._run_mode("single_stream", [(d,) for d in decisions], initial_params, rule_version),
            self._run_mode("micro_batch", [decisions[i : i + step_k] for i in range(0, len(decisions), step_k)], initial_params, rule_version),
            self._run_mode("full_batch", [decisions], initial_params, rule_version),
            self._run_mode("shuffled_order", [shuf_dec[i : i + step_k] for i in range(0, len(shuf_dec), step_k)], initial_params, rule_version),
            self._run_mode("uneven_shards", uneven_chunks, initial_params, rule_version, tree_fold=True),
        )
        ref = results[0]
        digests_equal = all(item.summary_digest == ref.summary_digest for item in results)
        max_w_diff = max(abs(a - b) for item in results[1:] for a, b in zip(ref.weights, item.weights))
        max_b_diff = max(abs(ref.bias - item.bias) for item in results[1:])
        max_l_diff = max(max(abs(ref.pre_loss - item.pre_loss), abs(ref.post_loss - item.post_loss)) for item in results[1:])
        passed = digests_equal and max_w_diff <= tol and max_b_diff <= tol and max_l_diff <= tol
        return FiveModeEquivalenceReport(rule_version, results, digests_equal, max_w_diff, max_b_diff, max_l_diff, passed)

    @staticmethod
    def generate_synthetic_boxes(box_count: int, seed: int = 1406) -> list[SteepBoxSample]:
        rng = random.Random(seed)
        samples: list[SteepBoxSample] = []
        for idx in range(box_count):
            is_winter, is_pad = (idx % 9 == 0), (idx % 23 == 19)
            moisture = (48.4 if is_winter else 44.0) + rng.uniform(-1.6, 1.6)
            temp = 16.2 + rng.uniform(-1.5, 1.8)
            turns = 3.2 + rng.uniform(-0.6, 0.9)
            co2 = (2.35 if is_winter else 1.32) + rng.uniform(-0.25, 0.35)
            oxygen = (182.0 if is_winter else 118.0) + rng.uniform(-18.0, 22.0)
            hour = 114.0 if is_winter else rng.uniform(12.0, 104.0)
            extract = (
                79.8 + 0.25 * (moisture - 44.0) - 0.18 * (temp - 16.5)
                + 0.32 * (turns - 3.0) - 0.40 * (co2 - 1.35) + 0.012 * (oxygen - 118.0) + rng.uniform(-0.4, 0.4)
            )
            samples.append(SteepBoxSample(
                f"BOX-{(idx % 24) + 1:02d}", f"LOT-202604-{(idx // 48) + 1:03d}", idx, round(hour, 2),
                round(moisture, 3), round(temp, 3), round(turns, 3), round(co2, 3), round(oxygen, 2),
                round(extract, 3), 0.0 if is_pad else round(rng.uniform(950.0, 1450.0), 1),
                "winter_high_protein" if is_winter else "pilsner_spring", "empty" if is_pad else "active", is_pad,
            ))
        return samples

    def run_streaming_benchmark(
        self, box_count: int, initial_params: ModelParameters, rule_version: str,
        chunk_size: int = 6, seed: int = 1406,
    ) -> BenchmarkReport:
        samples = self.generate_synthetic_boxes(box_count=max(1, box_count), seed=seed)
        step_size, dim = max(1, int(chunk_size)), len(initial_params.weights)
        accum = EnzymeAccumService(initial_params=initial_params, fold_service=self._folder)
        chunk_latencies: list[float] = []

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for offset in range(0, len(samples), step_size):
                c0 = time.perf_counter()
                intake = self._intake.ingest_batch(samples[offset : offset + step_size], rule_version, f"BENCH-{offset // step_size:05d}")
                decisions, _ = self._gate.evaluate_batch(self._scaler.transform_batch(intake.records, rule_version))
                accum.accumulate_summary(self._folder.fold_decisions(decisions, rule_version, feature_dim=dim))
                chunk_latencies.append((time.perf_counter() - c0) * 1000.0)
            step_res = accum.finalize_step(reset_buffer=True)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(chunk_latencies)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        p95_ms = sorted_lat[p95_idx] if sorted_lat else 0.0
        boxes_per_sec = (len(samples) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchmarkReport(
            rule_version, len(samples), step_size, len(chunk_latencies),
            step_res.active_sample_count, elapsed_ms, boxes_per_sec, p95_ms, peak_bytes / 1024.0, step_res.summary_digest,
        )
