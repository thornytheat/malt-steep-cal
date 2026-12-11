"""Service for versioned feature scaling, sentinel isolation, and extreme-scale stability."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
import threading
from typing import Sequence

from malt_steep_cal.steep_intake.contracts import FEATURE_NAMES, MaskedSample

from .contracts import ScaleStatsReport, ScaledBoxVector, ScalerProfile

_DECIMAL_PREC = 50


class BarleyScaleService:
    """Maintains version-locked feature scalers safe across extreme magnitudes and sentinels."""

    def __init__(self, profiles: Sequence[ScalerProfile] = ()) -> None:
        self._profiles: dict[str, ScalerProfile] = {}
        self._profiles_lock = threading.RLock()
        for profile in profiles:
            self.register_profile(profile)

    def register_profile(self, profile: ScalerProfile) -> None:
        with self._profiles_lock:
            self._profiles[profile.rule_version] = profile

    def get_profile(self, rule_version: str) -> ScalerProfile:
        with self._profiles_lock:
            profile = self._profiles.get(rule_version)
        if profile is None:
            raise KeyError(f"Unknown malting rule version: {rule_version}")
        return profile

    def list_versions(self) -> tuple[str, ...]:
        with self._profiles_lock:
            return tuple(sorted(self._profiles.keys()))

    @staticmethod
    def is_missing_value(value: float | None, sentinels: Sequence[float]) -> bool:
        if value is None or not math.isfinite(value):
            return True
        return any(abs(value - marker) <= 1e-9 for marker in sentinels)

    @staticmethod
    def safe_l2_norm(values: Sequence[float]) -> float:
        """Computes L2 norm without float overflow (1e120) or underflow (1e-120)."""
        finite_vals = [float(v) for v in values if math.isfinite(v)]
        peak = max((abs(v) for v in finite_vals), default=0.0)
        if peak == 0.0:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            peak_d = Decimal(str(peak))
            sq_sum = sum(((Decimal(str(v)) / peak_d) ** 2 for v in finite_vals), Decimal(0))
            return float(peak_d * sq_sum.sqrt())

    @staticmethod
    def _robust_column_stats(values: Sequence[float], zero_variance_eps: float) -> tuple[float, float, float, bool]:
        if not values:
            return 0.0, 1.0, 0.0, True
        peak = max(abs(v) for v in values)
        if peak == 0.0:
            return 0.0, 1.0, 0.0, True
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            peak_d, n_d = Decimal(str(peak)), Decimal(len(values))
            scaled = [Decimal(str(v)) / peak_d for v in values]
            mean_s = sum(scaled, Decimal(0)) / n_d
            var_s = sum(((x - mean_s) ** 2 for x in scaled), Decimal(0)) / n_d
            mean_v = float(mean_s * peak_d)
            std_v = float((var_s.sqrt() if var_s > 0 else Decimal(0)) * peak_d)
        rel_eps = max(zero_variance_eps, zero_variance_eps * peak)
        if not math.isfinite(std_v) or std_v <= rel_eps:
            return mean_v, 1.0, peak, True
        return mean_v, std_v, peak, False

    def fit_robust_profile(
        self,
        records: Sequence[MaskedSample],
        rule_version: str,
        sentinels: tuple[float, ...] = (-999.0, -9999.0, 99999.0),
        zero_variance_eps: float = 1e-12,
        ridge_alpha: float = 0.08,
        learning_rate: float = 0.18,
        max_grad_norm: float = 12.5,
    ) -> tuple[ScalerProfile, ScaleStatsReport]:
        dim = len(FEATURE_NAMES)
        active = [r for r in records if r.active_mask and r.base_weight > 0.0]
        columns: list[list[float]] = [[] for _ in range(dim)]
        sentinel_hits = [0] * dim

        for rec in active:
            for col_idx, raw in enumerate(rec.sample.feature_values()):
                if self.is_missing_value(raw, sentinels):
                    sentinel_hits[col_idx] += 1
                else:
                    columns[col_idx].append(float(raw))

        means, stds, zero_cols, peaks = [], [], [], []
        for col_idx, col_values in enumerate(columns):
            mean_v, std_v, peak_v, is_zero = self._robust_column_stats(col_values, zero_variance_eps)
            means.append(mean_v)
            stds.append(std_v)
            peaks.append(peak_v)
            if is_zero:
                zero_cols.append(col_idx)

        target_mean = sum(r.sample.extract_yield_pct for r in active) / len(active) if active else 80.0
        profile = ScalerProfile(
            rule_version=rule_version,
            means=tuple(means),
            stds=tuple(stds),
            missing_sentinels=sentinels,
            zero_variance_eps=zero_variance_eps,
            ridge_alpha=ridge_alpha,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            target_extract_pct=target_mean,
        )
        report = ScaleStatsReport(
            rule_version, len(active), tuple(means), tuple(stds),
            tuple(zero_cols), tuple(sentinel_hits), tuple(peaks),
        )
        return profile, report

    def transform_record(
        self,
        record: MaskedSample,
        rule_version: str,
        profile_override: ScalerProfile | None = None,
    ) -> ScaledBoxVector:
        profile = profile_override or self.get_profile(rule_version)
        if profile.rule_version != rule_version:
            raise ValueError(f"Scaler profile version mismatch: expected {rule_version}, got {profile.rule_version}")
        scaled_vals: list[float] = []
        missing_flags: list[bool] = []
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            for idx, raw in enumerate(record.sample.feature_values()):
                if self.is_missing_value(raw, profile.missing_sentinels):
                    missing_flags.append(True)
                    scaled_vals.append(0.0)
                    continue
                missing_flags.append(False)
                mean_v, std_v = profile.means[idx], profile.stds[idx]
                eff_std = std_v if (math.isfinite(std_v) and abs(std_v) > profile.zero_variance_eps) else 1.0
                val_f = float(raw)
                if abs(val_f) >= 1e60 or abs(eff_std) <= 1e-60 or abs(val_f) <= 1e-60:
                    z_val = float((Decimal(str(val_f)) - Decimal(str(mean_v))) / Decimal(str(eff_std)))
                else:
                    z_val = (val_f - mean_v) / eff_std
                scaled_vals.append(z_val if math.isfinite(z_val) else 0.0)

        return ScaledBoxVector(
            canonical_key=record.canonical_key,
            rule_version=rule_version,
            active_mask=record.active_mask,
            base_weight=record.base_weight,
            scaled_features=tuple(scaled_vals),
            missing_mask=tuple(missing_flags),
            target_extract=record.sample.extract_yield_pct,
            barley_cultivar=record.sample.barley_cultivar,
            raw_sample=record.sample,
        )

    def transform_batch(
        self,
        records: Sequence[MaskedSample],
        rule_version: str,
        profile_override: ScalerProfile | None = None,
    ) -> tuple[ScaledBoxVector, ...]:
        profile = profile_override or self.get_profile(rule_version)
        return tuple(self.transform_record(rec, rule_version, profile_override=profile) for rec in records)
