"""Service implementing version-locked smooth ridge gradient accumulation and norm clipping."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from malt_steep_cal.kilnbed_fold.contracts import ShardFoldSummary
from malt_steep_cal.kilnbed_fold.service import KilnbedFoldService

from .contracts import GradientStepResult, ModelParameters, RuleVersionMismatchError


class EnzymeAccumService:
    """Accumulates order-invariant shard statistics and performs clipped ridge weight steps."""

    def __init__(
        self,
        initial_params: ModelParameters,
        fold_service: KilnbedFoldService | None = None,
    ) -> None:
        self._fold = fold_service or KilnbedFoldService(decimal_precision=50)
        self._prec = self._fold.decimal_precision
        self._params = initial_params
        self._dim = len(initial_params.weights)
        self._buffer = ShardFoldSummary.empty(initial_params.rule_version, self._dim)
        self._micro_batch_count = 0

    @property
    def current_params(self) -> ModelParameters:
        return self._params

    @property
    def active_rule_version(self) -> str:
        return self._params.rule_version

    @property
    def micro_batch_count(self) -> int:
        return self._micro_batch_count

    @property
    def buffered_summary(self) -> ShardFoldSummary:
        return self._buffer

    def reset_accumulator(self) -> int:
        """Clears buffered micro-batch statistics while keeping current model parameters."""
        flushed = self._micro_batch_count
        self._buffer = ShardFoldSummary.empty(self._params.rule_version, self._dim)
        self._micro_batch_count = 0
        return flushed

    def switch_rule_version(
        self,
        new_params: ModelParameters,
    ) -> int:
        """Transitions to a new malting rule version and flushes all stale gradient state."""
        if len(new_params.weights) != self._dim:
            raise ValueError(
                f"Weight dimension mismatch during rule transition: {len(new_params.weights)} != {self._dim}"
            )
        flushed = self._micro_batch_count
        self._params = new_params
        self._buffer = ShardFoldSummary.empty(new_params.rule_version, self._dim)
        self._micro_batch_count = 0
        return flushed

    def accumulate_summary(self, summary: ShardFoldSummary) -> None:
        """Merges a single micro-batch fold summary into the version-locked accumulator."""
        if summary.rule_version != self._params.rule_version:
            raise RuleVersionMismatchError(
                f"Accumulator locked to {self._params.rule_version}, "
                f"received micro-batch for {summary.rule_version}; switch_rule_version required."
            )
        if summary.feature_dim != self._dim:
            raise ValueError(f"Expected feature_dim={self._dim}, got {summary.feature_dim}")
        self._buffer = self._fold.merge_summaries(self._buffer, summary)
        self._micro_batch_count += 1

    def accumulate_sequence(self, summaries: Sequence[ShardFoldSummary]) -> None:
        for summary in summaries:
            self.accumulate_summary(summary)

    def compute_objective(
        self,
        params: ModelParameters,
        summary: ShardFoldSummary,
    ) -> float:
        """Evaluates exact weighted smooth ridge objective from sufficient statistics."""
        if summary.total_weight <= 0 or summary.active_count == 0:
            with localcontext() as ctx:
                ctx.prec = self._prec
                alpha = Decimal(repr(params.ridge_alpha))
                w_dec = [Decimal(repr(v)) for v in params.weights]
                reg = Decimal("0.5") * alpha * sum((v * v for v in w_dec), Decimal(0))
                return float(reg)

        with localcontext() as ctx:
            ctx.prec = self._prec
            w_dec = [Decimal(repr(v)) for v in params.weights]
            b_dec = Decimal(repr(params.bias))
            alpha = Decimal(repr(params.ridge_alpha))
            total_w = summary.total_weight
            dim = summary.feature_dim

            quad_w = Decimal(0)
            for r in range(dim):
                row_dot = sum((summary.gram_xtwx[r][c] * w_dec[c] for c in range(dim)), Decimal(0))
                quad_w += w_dec[r] * row_dot

            wx_dot = sum((summary.sum_wx[i] * w_dec[i] for i in range(dim)), Decimal(0))
            wy_dot = sum((summary.rhs_xtwy[i] * w_dec[i] for i in range(dim)), Decimal(0))

            sse = (
                quad_w
                + Decimal(2) * b_dec * wx_dot
                - Decimal(2) * wy_dot
                + total_w * b_dec * b_dec
                - Decimal(2) * b_dec * summary.sum_wy
                + summary.sum_wy2
            )
            if sse < 0 and abs(sse) < Decimal("1e-30"):
                sse = Decimal(0)
            data_loss = sse / (Decimal(2) * total_w)
            reg_loss = Decimal("0.5") * alpha * sum((v * v for v in w_dec), Decimal(0))
            return float(data_loss + reg_loss)

    def _compute_gradients(
        self,
        params: ModelParameters,
        summary: ShardFoldSummary,
    ) -> tuple[list[Decimal], Decimal]:
        dim = summary.feature_dim
        with localcontext() as ctx:
            ctx.prec = self._prec
            w_dec = [Decimal(repr(v)) for v in params.weights]
            b_dec = Decimal(repr(params.bias))
            alpha = Decimal(repr(params.ridge_alpha))
            if summary.total_weight <= 0 or summary.active_count == 0:
                return [Decimal(0) for _ in range(dim)], Decimal(0)

            total_w = summary.total_weight
            grad_w: list[Decimal] = []
            for r in range(dim):
                gw_dot = sum((summary.gram_xtwx[r][c] * w_dec[c] for c in range(dim)), Decimal(0))
                g_val = (gw_dot + b_dec * summary.sum_wx[r] - summary.rhs_xtwy[r]) / total_w + alpha * w_dec[r]
                grad_w.append(g_val)

            wx_dot = sum((summary.sum_wx[i] * w_dec[i] for i in range(dim)), Decimal(0))
            grad_b = (wx_dot + total_w * b_dec - summary.sum_wy) / total_w
            return grad_w, grad_b

    def finalize_step(self, reset_buffer: bool = True) -> GradientStepResult:
        """Applies one clipped gradient step over all accumulated micro-batch statistics."""
        before = self._params
        summary = self._buffer
        batch_count = self._micro_batch_count
        pre_loss = self.compute_objective(before, summary)

        with localcontext() as ctx:
            ctx.prec = self._prec
            grad_w, grad_b = self._compute_gradients(before, summary)
            sq_norm = sum((g * g for g in grad_w), Decimal(0)) + grad_b * grad_b
            raw_norm = sq_norm.sqrt() if sq_norm > 0 else Decimal(0)
            max_norm = Decimal(repr(before.max_grad_norm))

            was_clipped = raw_norm > max_norm and raw_norm > 0
            if was_clipped:
                scale = max_norm / raw_norm
                clipped_w = [g * scale for g in grad_w]
                clipped_b = grad_b * scale
                clipped_norm = max_norm
            else:
                clipped_w = grad_w
                clipped_b = grad_b
                clipped_norm = raw_norm

            lr = Decimal(repr(before.learning_rate))
            if summary.active_count > 0 and summary.total_weight > 0:
                new_weights = tuple(
                    float(Decimal(repr(w)) - lr * g)
                    for w, g in zip(before.weights, clipped_w)
                )
                new_bias = float(Decimal(repr(before.bias)) - lr * clipped_b)
            else:
                new_weights = before.weights
                new_bias = before.bias

        after = ModelParameters(
            rule_version=before.rule_version,
            weights=new_weights,
            bias=new_bias,
            ridge_alpha=before.ridge_alpha,
            learning_rate=before.learning_rate,
            max_grad_norm=before.max_grad_norm,
        )
        post_loss = self.compute_objective(after, summary)
        self._params = after

        result = GradientStepResult(
            rule_version=before.rule_version,
            micro_batch_count=batch_count,
            active_sample_count=summary.active_count,
            total_weight=float(summary.total_weight),
            pre_loss=pre_loss,
            post_loss=post_loss,
            raw_grad_norm=float(raw_norm),
            clipped_grad_norm=float(clipped_norm),
            was_clipped=was_clipped,
            weights_grad=tuple(float(g) for g in clipped_w),
            bias_grad=float(clipped_b),
            before_params=before,
            after_params=after,
            summary_digest=summary.canonical_digest(),
        )
        if reset_buffer:
            self.reset_accumulator()
        return result
