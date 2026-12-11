"""Service implementing canonical sort, pairwise 50-digit decimal reduction, and shifted moments."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Sequence

from malt_steep_cal.germinate_gate.contracts import GateDecision

from .contracts import MomentVectorSummary, ShardFoldSummary


class KilnbedFoldService:
    """Deterministically reduces gated germination box shards into order-invariant statistics."""

    def __init__(self, decimal_precision: int = 50) -> None:
        if decimal_precision < 28:
            raise ValueError("decimal_precision must be >= 28 for cancellation safety")
        self._prec = int(decimal_precision)

    @property
    def decimal_precision(self) -> int:
        return self._prec

    @staticmethod
    def _to_dec(value: float) -> Decimal:
        return Decimal(repr(float(value)))

    def pairwise_sum(self, terms: Sequence[Decimal]) -> Decimal:
        """Balanced binary-tree pairwise summation inside active high-precision Decimal context."""
        if not terms:
            return Decimal(0)
        level = list(terms)
        with localcontext() as ctx:
            ctx.prec = self._prec
            while len(level) > 1:
                nxt = [level[i] + level[i + 1] for i in range(0, len(level) - 1, 2)]
                if len(level) % 2 == 1:
                    nxt.append(level[-1])
                level = nxt
        return level[0]

    def fold_shifted_series(self, samples: Sequence[tuple[float, float]]) -> MomentVectorSummary:
        """Computes weighted mean and centered second moment using anchor-shifted reduction."""
        positive = [(self._to_dec(v), self._to_dec(w)) for v, w in samples if w > 0.0]
        if not positive:
            z = Decimal(0)
            return MomentVectorSummary(0, z, z, z, z)
        with localcontext() as ctx:
            ctx.prec = self._prec
            anchor = positive[0][0]
            total_w = self.pairwise_sum([w for _, w in positive])
            mean_shift = self.pairwise_sum([w * (val - anchor) for val, w in positive]) / total_w
            m2 = self.pairwise_sum([w * ((val - anchor) - mean_shift) ** 2 for val, w in positive])
            return MomentVectorSummary(len(positive), total_w, anchor, anchor + mean_shift, m2)

    def merge_moment_summaries(self, left: MomentVectorSummary, right: MomentVectorSummary) -> MomentVectorSummary:
        if left.count == 0 or left.total_weight <= 0:
            return right
        if right.count == 0 or right.total_weight <= 0:
            return left
        with localcontext() as ctx:
            ctx.prec = self._prec
            total_w = left.total_weight + right.total_weight
            delta = right.weighted_mean - left.weighted_mean
            merged_mean = left.weighted_mean + delta * (right.total_weight / total_w)
            merged_m2 = left.centered_m2 + right.centered_m2 + (delta * delta) * (left.total_weight * right.total_weight / total_w)
            return MomentVectorSummary(left.count + right.count, total_w, left.anchor, merged_mean, merged_m2)

    def fold_decisions(
        self, decisions: Sequence[GateDecision], rule_version: str, feature_dim: int = 5
    ) -> ShardFoldSummary:
        """Canonically sorts active decisions and reduces exact weighted ridge statistics."""
        active = [d for d in decisions if d.vector.active_mask and d.effective_weight > 0.0]
        skipped = len(decisions) - len(active)
        if not active:
            return replace(ShardFoldSummary.empty(rule_version, feature_dim), skipped_count=skipped)

        for item in active:
            if item.vector.rule_version != rule_version:
                raise ValueError(f"Rule version mismatch inside shard fold: expected {rule_version}, got {item.vector.rule_version}")

        ordered = sorted(active, key=lambda d: d.vector.canonical_key)
        dim = len(ordered[0].vector.scaled_features)
        if dim != feature_dim:
            raise ValueError(f"Expected feature_dim={feature_dim}, got {dim}")

        with localcontext() as ctx:
            ctx.prec = self._prec
            dec_w = [self._to_dec(d.effective_weight) for d in ordered]
            dec_x = [[self._to_dec(v) for v in d.vector.scaled_features] for d in ordered]
            dec_y = [self._to_dec(d.vector.target_extract) for d in ordered]

            total_w = self.pairwise_sum(dec_w)
            sum_wx = tuple(self.pairwise_sum([w * row[c] for w, row in zip(dec_w, dec_x)]) for c in range(dim))
            sum_wy = self.pairwise_sum([w * y for w, y in zip(dec_w, dec_y)])
            sum_wy2 = self.pairwise_sum([w * y * y for w, y in zip(dec_w, dec_y)])
            rhs_xtwy = tuple(self.pairwise_sum([w * row[c] * y for w, row, y in zip(dec_w, dec_x, dec_y)]) for c in range(dim))
            gram_xtwx = tuple(
                tuple(self.pairwise_sum([w * row[r] * row[c] for w, row in zip(dec_w, dec_x)]) for c in range(dim))
                for r in range(dim)
            )
            anchors = dec_x[0]
            feat_means, feat_m2 = [], []
            for col in range(dim):
                anchor = anchors[col]
                mean_shift = self.pairwise_sum([w * (row[col] - anchor) for w, row in zip(dec_w, dec_x)]) / total_w
                feat_means.append(anchor + mean_shift)
                feat_m2.append(self.pairwise_sum([w * ((row[col] - anchor) - mean_shift) ** 2 for w, row in zip(dec_w, dec_x)]))

            return ShardFoldSummary(
                rule_version, dim, len(ordered), skipped, total_w, sum_wx, sum_wy,
                sum_wy2, gram_xtwx, rhs_xtwy, tuple(feat_means), tuple(feat_m2),
            )

    def merge_summaries(self, left: ShardFoldSummary, right: ShardFoldSummary) -> ShardFoldSummary:
        if left.rule_version != right.rule_version:
            raise ValueError(f"Cannot merge summaries across rule versions: {left.rule_version} vs {right.rule_version}")
        if left.feature_dim != right.feature_dim:
            raise ValueError(f"Feature dimension mismatch: {left.feature_dim} vs {right.feature_dim}")
        if left.active_count == 0 or left.total_weight <= 0:
            return replace(right, skipped_count=left.skipped_count + right.skipped_count)
        if right.active_count == 0 or right.total_weight <= 0:
            return replace(left, skipped_count=left.skipped_count + right.skipped_count)

        dim = left.feature_dim
        with localcontext() as ctx:
            ctx.prec = self._prec
            total_w = left.total_weight + right.total_weight
            sum_wx = tuple(left.sum_wx[i] + right.sum_wx[i] for i in range(dim))
            rhs_xtwy = tuple(left.rhs_xtwy[i] + right.rhs_xtwy[i] for i in range(dim))
            gram_xtwx = tuple(tuple(left.gram_xtwx[r][c] + right.gram_xtwx[r][c] for c in range(dim)) for r in range(dim))
            merged_means, merged_m2 = [], []
            for col in range(dim):
                delta = right.feature_means[col] - left.feature_means[col]
                merged_means.append(left.feature_means[col] + delta * (right.total_weight / total_w))
                merged_m2.append(left.feature_m2[col] + right.feature_m2[col] + (delta * delta) * (left.total_weight * right.total_weight / total_w))

            return ShardFoldSummary(
                left.rule_version, dim, left.active_count + right.active_count,
                left.skipped_count + right.skipped_count, total_w, sum_wx,
                left.sum_wy + right.sum_wy, left.sum_wy2 + right.sum_wy2,
                gram_xtwx, rhs_xtwy, tuple(merged_means), tuple(merged_m2),
            )

    def fold_shard_tree(
        self, summaries: Sequence[ShardFoldSummary], rule_version: str, feature_dim: int = 5
    ) -> ShardFoldSummary:
        """Reduces a sequence of shard summaries via a balanced binary merge tree."""
        if not summaries:
            return ShardFoldSummary.empty(rule_version, feature_dim)
        level = list(summaries)
        while len(level) > 1:
            nxt = [self.merge_summaries(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2 == 1:
                nxt.append(level[-1])
            level = nxt
        return level[0]
