"""Service implementation for germination box intake, masking, and micro-batch slicing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .contracts import CanonicalKey, IntakeBatch, MaskedSample, SteepBoxSample, SteepWindow

_INACTIVE_STATES = frozenset({"empty", "maintenance", "offline", "padding"})


class SteepIntakeService:
    """Ingests germination box records with strict window bounds and slot masking."""

    def __init__(self, default_window: SteepWindow | None = None, reference_mass_kg: float = 1000.0) -> None:
        if reference_mass_kg <= 0.0:
            raise ValueError("reference_mass_kg must be positive")
        self._default_window = default_window or SteepWindow(0.0, 144.0)
        self._reference_mass_kg = float(reference_mass_kg)

    @property
    def default_window(self) -> SteepWindow:
        return self._default_window

    def _coerce_sample(self, item: SteepBoxSample | Mapping[str, Any]) -> SteepBoxSample:
        if isinstance(item, SteepBoxSample):
            return item
        if isinstance(item, Mapping):
            return SteepBoxSample.from_dict(item)
        raise TypeError(f"Unsupported sample payload type: {type(item).__name__}")

    def _classify_slot(self, sample: SteepBoxSample, window: SteepWindow) -> tuple[bool, float, str]:
        if sample.is_padding or sample.chamber_state in _INACTIVE_STATES:
            return False, 0.0, "empty_or_padding_slot"
        if not sample.box_id:
            return False, 0.0, "missing_box_id"
        if not math.isfinite(sample.grain_mass_kg) or sample.grain_mass_kg <= 0.0:
            return False, 0.0, "non_positive_grain_mass"
        if not math.isfinite(sample.germination_hour) or not window.contains(sample.germination_hour):
            return False, 0.0, "outside_steep_window"
        if not math.isfinite(sample.extract_yield_pct):
            return False, 0.0, "invalid_extract_target"
        return True, sample.grain_mass_kg / self._reference_mass_kg, ""

    def ingest_batch(
        self,
        raw_samples: Iterable[SteepBoxSample | Mapping[str, Any]],
        rule_version: str,
        shard_id: str,
        window: SteepWindow | None = None,
    ) -> IntakeBatch:
        active_window = window or self._default_window
        dedup_map: dict[CanonicalKey, MaskedSample] = {}
        inactive_slots: list[MaskedSample] = []
        padded_count = clipped_count = dup_count = 0
        total_raw_weight = 0.0

        for idx, raw in enumerate(raw_samples):
            sample = self._coerce_sample(raw)
            is_active, base_weight, reason = self._classify_slot(sample, active_window)
            if sample.grain_mass_kg > 0.0 and math.isfinite(sample.grain_mass_kg):
                total_raw_weight += sample.grain_mass_kg / self._reference_mass_kg

            if reason in ("empty_or_padding_slot", "non_positive_grain_mass"):
                padded_count += 1
                hr_ms = int(round(sample.germination_hour * 1000.0)) if math.isfinite(sample.germination_hour) else -1
                pad_key = (sample.box_id or f"__PAD_{idx:06d}", sample.batch_lot or "__PAD", hr_ms, int(sample.sample_seq))
                inactive_slots.append(MaskedSample(sample, pad_key, False, 0.0, reason))
                continue

            if reason == "outside_steep_window":
                clipped_count += 1
                inactive_slots.append(MaskedSample(sample, sample.canonical_key(), False, 0.0, reason))
                continue

            key = sample.canonical_key()
            masked = MaskedSample(sample, key, is_active, base_weight if is_active else 0.0, reason)
            if key in dedup_map:
                dup_count += 1
                if masked.active_mask or not dedup_map[key].active_mask:
                    dedup_map[key] = masked
            else:
                dedup_map[key] = masked

        ordered_active = sorted(dedup_map.values(), key=lambda item: item.canonical_key)
        ordered_inactive = sorted(inactive_slots, key=lambda item: item.canonical_key)
        combined = tuple(ordered_active + ordered_inactive)
        active_records = [r for r in combined if r.active_mask]
        return IntakeBatch(
            rule_version=rule_version,
            shard_id=shard_id,
            window=active_window,
            records=combined,
            active_count=len(active_records),
            padded_count=padded_count,
            window_clipped_count=clipped_count,
            duplicate_collapsed_count=dup_count,
            total_raw_weight=total_raw_weight,
            active_weight=sum(r.base_weight for r in active_records),
        )

    def active_records(self, batch: IntakeBatch) -> tuple[MaskedSample, ...]:
        return tuple(
            sorted((r for r in batch.records if r.active_mask and r.base_weight > 0.0), key=lambda item: item.canonical_key)
        )

    def slice_micro_batches(
        self, batch: IntakeBatch, chunk_size: int, include_masked: bool = False
    ) -> list[tuple[MaskedSample, ...]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be >= 1")
        source = batch.records if include_masked else self.active_records(batch)
        return [tuple(source[offset : offset + chunk_size]) for offset in range(0, len(source), chunk_size)]

    def partition_uneven_shards(
        self, records: Sequence[MaskedSample], ratios: Sequence[int] = (1, 2, 3, 5)
    ) -> list[tuple[MaskedSample, ...]]:
        if not records:
            return []
        clean_ratios = [max(1, int(r)) for r in ratios]
        shards: list[list[MaskedSample]] = [[] for _ in clean_ratios]
        total_ratio = sum(clean_ratios)
        for cursor, item in enumerate(records):
            slot = cursor % total_ratio
            acc = 0
            for shard_idx, weight in enumerate(clean_ratios):
                acc += weight
                if slot < acc:
                    shards[shard_idx].append(item)
                    break
        return [tuple(bucket) for bucket in shards if bucket]
