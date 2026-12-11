"""Contracts for system-adjudicated thermal field baselines (热场基准)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from niobate_pull_bal.boule_feed.contracts import FEATURE_CHANNELS
from niobate_pull_bal.crucible_sum.contracts import ChannelReductionAccum
from niobate_pull_bal.melt_zscore.contracts import ThermalScalerProfile

BASELINE_SCHEMA_VERSION = "thermal-baseline-v1"

# Baseline adjudication decisions.
DECISION_SEED = "seed"        # no baseline existed for the recipe; seeded from this batch
DECISION_REUSED = "reused"    # no quorum-confirmed drift; active baseline kept
DECISION_HELD = "held"        # quorum drift observed but persistence window not reached
DECISION_ADOPTED = "adopted"  # persistent multi-furnace drift; new baseline generation adopted


@dataclass(frozen=True)
class BaselineAdjudicationConfig:
    """Tuning knobs for robust thermal baseline adjudication.

    A new baseline generation is adopted only when drift is confirmed by a
    furnace quorum (``furnace_quorum`` and ``furnace_quorum_ratio``) in a
    consistent direction for ``persistence_commits`` consecutive batches, so
    single-furnace anomalies never shift the baseline (no missed alarms) while
    sustained insulation-aging drift eventually does (no false alarms).
    """

    drift_z_threshold: float = 2.0
    furnace_quorum: int = 2
    furnace_quorum_ratio: float = 0.5
    persistence_commits: int = 2
    min_furnace_samples: int = 1

    def __post_init__(self) -> None:
        if self.drift_z_threshold <= 0.0:
            raise ValueError("drift_z_threshold must be positive")
        if self.furnace_quorum < 1:
            raise ValueError("furnace_quorum must be >= 1")
        if not (0.0 < self.furnace_quorum_ratio <= 1.0):
            raise ValueError("furnace_quorum_ratio must be in (0, 1]")
        if self.persistence_commits < 1:
            raise ValueError("persistence_commits must be >= 1")
        if self.min_furnace_samples < 1:
            raise ValueError("min_furnace_samples must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_z_threshold": self.drift_z_threshold,
            "furnace_quorum": self.furnace_quorum,
            "furnace_quorum_ratio": self.furnace_quorum_ratio,
            "persistence_commits": self.persistence_commits,
            "min_furnace_samples": self.min_furnace_samples,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BaselineAdjudicationConfig:
        return cls(
            drift_z_threshold=float(payload.get("drift_z_threshold", 2.0)),
            furnace_quorum=int(payload.get("furnace_quorum", 2)),
            furnace_quorum_ratio=float(payload.get("furnace_quorum_ratio", 0.5)),
            persistence_commits=int(payload.get("persistence_commits", 2)),
            min_furnace_samples=int(payload.get("min_furnace_samples", 1)),
        )


@dataclass(frozen=True)
class BaselineDriftState:
    """Persistent per-recipe drift streak and accumulated drift-window evidence."""

    recipe_version: str
    streak: int = 0
    pending_evidence: dict[str, ChannelReductionAccum] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "streak": self.streak,
            "pending_evidence": {ch: acc.to_dict() for ch, acc in sorted(self.pending_evidence.items())},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BaselineDriftState:
        return cls(
            recipe_version=str(payload["recipe_version"]),
            streak=int(payload.get("streak", 0)),
            pending_evidence={
                str(ch): ChannelReductionAccum(
                    str(acc["channel"]), int(acc["count"]), int(acc["missing_count"]),
                    int(acc["anchor_q"]), int(acc["sum_shifted_q"]), int(acc["sum_sq_shifted_q2"]),
                    int(acc["min_q"]), int(acc["max_q"]),
                )
                for ch, acc in dict(payload.get("pending_evidence", {})).items()
            },
        )


@dataclass(frozen=True)
class StoredBaseline:
    """One adjudicated thermal baseline generation bound to a recipe version."""

    baseline_id: str
    recipe_version: str
    generation: int
    profile: ThermalScalerProfile
    evidence: dict[str, ChannelReductionAccum]
    source: str  # seed | adopted | restored
    adopted_occ: int
    created_at_ms: int

    def channel_summary(self) -> dict[str, dict[str, float]]:
        return {
            ch: {
                "mean": self.profile.stats[ch].mean,
                "std": self.profile.stats[ch].std,
                "valid_count": self.profile.stats[ch].valid_count,
                "constant_channel": self.profile.stats[ch].constant_channel,
            }
            for ch in FEATURE_CHANNELS
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "baseline_id": self.baseline_id,
            "recipe_version": self.recipe_version,
            "generation": self.generation,
            "source": self.source,
            "adopted_occ": self.adopted_occ,
            "created_at_ms": self.created_at_ms,
            "profile": self.profile.to_dict(),
            "evidence": {ch: acc.to_dict() for ch, acc in sorted(self.evidence.items())},
            "channels": self.channel_summary(),
        }


@dataclass(frozen=True)
class BaselineDecision:
    """Outcome of adjudicating one batch against the active baseline."""

    decision: str
    baseline: StoredBaseline
    drift_report: dict[str, Any]
    drift_state_after: BaselineDriftState

    def to_statement(self) -> dict[str, Any]:
        """Render the reconciliation-statement (对账单) baseline section."""
        return {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "decision": self.decision,
            "baseline_id": self.baseline.baseline_id,
            "recipe_version": self.baseline.recipe_version,
            "generation": self.baseline.generation,
            "source": self.baseline.source,
            "adopted_occ": self.baseline.adopted_occ,
            "drift": self.drift_report,
            "channels": self.baseline.channel_summary(),
        }
