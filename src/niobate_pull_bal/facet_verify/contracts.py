"""Contracts for five-state permutation reconciliation and O(N) performance telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from niobate_pull_bal.pull_update.contracts import PullModelState


@dataclass(frozen=True)
class ExecutionModeSnapshot:
    mode: str
    reduction_digest: str
    frame_count: int
    effective_weight_sum: float
    updated_state: PullModelState
    pre_convexity_rmse: float
    post_convexity_rmse: float
    pre_pull_rmse: float
    post_pull_rmse: float
    radial_mean: float
    radial_variance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "reduction_digest": self.reduction_digest, "frame_count": self.frame_count,
            "effective_weight_sum": round(self.effective_weight_sum, 8),
            "pre_convexity_rmse": round(self.pre_convexity_rmse, 8), "post_convexity_rmse": round(self.post_convexity_rmse, 8),
            "pre_pull_rmse": round(self.pre_pull_rmse, 8), "post_pull_rmse": round(self.post_pull_rmse, 8),
            "radial_mean": round(self.radial_mean, 8), "radial_variance": round(self.radial_variance, 8),
            "updated_state": self.updated_state.to_dict(),
        }


@dataclass(frozen=True)
class ResidualReconciliation:
    sample_count: int
    pre_convexity_rmse: float
    post_convexity_rmse: float
    convexity_rmse_delta: float
    pre_convexity_mae: float
    post_convexity_mae: float
    pre_pull_rmse: float
    post_pull_rmse: float
    stage_post_convexity_rmse: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "pre_convexity_rmse": round(self.pre_convexity_rmse, 8), "post_convexity_rmse": round(self.post_convexity_rmse, 8),
            "convexity_rmse_delta": round(self.convexity_rmse_delta, 8),
            "pre_convexity_mae": round(self.pre_convexity_mae, 8), "post_convexity_mae": round(self.post_convexity_mae, 8),
            "pre_pull_rmse": round(self.pre_pull_rmse, 8), "post_pull_rmse": round(self.post_pull_rmse, 8),
            "stage_post_convexity_rmse": {k: round(v, 8) for k, v in self.stage_post_convexity_rmse.items()},
        }


@dataclass(frozen=True)
class ReconciliationLedger:
    modes: dict[str, ExecutionModeSnapshot]
    all_digests_identical: bool
    max_weight_diff: float
    max_summary_diff: float
    max_residual_diff: float
    all_equivalent: bool
    residual_reconciliation: ResidualReconciliation

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_digests_identical": self.all_digests_identical,
            "max_weight_diff": self.max_weight_diff,
            "max_summary_diff": self.max_summary_diff,
            "max_residual_diff": self.max_residual_diff,
            "all_equivalent": self.all_equivalent,
            "residual_reconciliation": self.residual_reconciliation.to_dict(),
            "mode_digests": {name: snap.reduction_digest for name, snap in self.modes.items()},
        }


@dataclass(frozen=True)
class BenchmarkReport:
    boules: int
    chunk_size: int
    slice_count: int
    elapsed_ms: float
    throughput_frames_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    five_state_verified: bool
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "boules": self.boules, "chunk_size": self.chunk_size, "slice_count": self.slice_count,
            "elapsed_ms": round(self.elapsed_ms, 4), "throughput_frames_per_sec": round(self.throughput_frames_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4), "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2), "five_state_verified": self.five_state_verified,
            "reduction_digest": self.reduction_digest,
        }
