"""Contracts for deterministic fixed-point shard reduction across Czochralski furnaces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from niobate_pull_bal.boule_feed.contracts import FEATURE_CHANNELS

FIXED_SCALE: int = 10**15
FIXED_SCALE_SQ: int = FIXED_SCALE * FIXED_SCALE
REDUCTION_CHANNELS: tuple[str, ...] = (*FEATURE_CHANNELS, "melt_temp_c", "target_pull_delta", "target_convexity_mm")


@dataclass(frozen=True)
class ChannelReductionAccum:
    """Exact arbitrary-precision integer accumulator for one thermal or target channel."""

    channel: str
    count: int
    missing_count: int
    anchor_q: int
    sum_shifted_q: int
    sum_sq_shifted_q2: int
    min_q: int
    max_q: int

    @property
    def total_q(self) -> int:
        return 0 if self.count == 0 else (self.count * self.anchor_q + self.sum_shifted_q)

    def mean_float(self) -> float:
        return 0.0 if self.count == 0 else (self.total_q / (self.count * FIXED_SCALE))

    def variance_float(self) -> float:
        if self.count <= 1:
            return 0.0
        numerator = self.count * self.sum_sq_shifted_q2 - (self.sum_shifted_q * self.sum_shifted_q)
        return 0.0 if numerator <= 0 else (numerator / (self.count * self.count * FIXED_SCALE_SQ))

    def to_summary(self) -> ChannelSummary:
        return ChannelSummary(
            channel=self.channel,
            count=self.count,
            missing_count=self.missing_count,
            sum_value=self.total_q / FIXED_SCALE,
            mean=self.mean_float(),
            variance=self.variance_float(),
            min_value=(self.min_q / FIXED_SCALE) if self.count > 0 else 0.0,
            max_value=(self.max_q / FIXED_SCALE) if self.count > 0 else 0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChannelSummary:
    """Human-readable floating-point view derived from exact integer accumulators."""

    channel: str
    count: int
    missing_count: int
    sum_value: float
    mean: float
    variance: float
    min_value: float
    max_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrucibleReductionState:
    """Associative, commutative reduction snapshot for one or more furnace shards."""

    schema_version: str
    recipe_version: str
    frame_count: int
    padded_ignored: int
    furnace_ids: tuple[str, ...]
    channels: dict[str, ChannelReductionAccum]
    canonical_digest: str

    def summaries(self) -> dict[str, ChannelSummary]:
        return {name: acc.to_summary() for name, acc in self.channels.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "recipe_version": self.recipe_version,
            "frame_count": self.frame_count,
            "padded_ignored": self.padded_ignored,
            "furnace_ids": list(self.furnace_ids),
            "canonical_digest": self.canonical_digest,
            "summaries": {name: acc.to_summary().to_dict() for name, acc in self.channels.items()},
        }
