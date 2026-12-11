"""Contracts for process-generation-locked ridge regression on pull rate and convexity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_DIM: int = 5
GRAD_FIXED_SCALE: int = 10**15


class RecipeVersionLockError(ValueError):
    """Raised when micro-batch samples violate the active process recipe generation lock."""


@dataclass(frozen=True)
class RidgeHyperparams:
    """Hyperparameters for weighted L2-regularized pull-rate and convexity updates."""

    l2_lambda: float = 0.08
    learning_rate: float = 0.12
    max_grad_norm: float = 4.5

    def __post_init__(self) -> None:
        if self.l2_lambda < 0.0 or self.learning_rate <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("Invalid ridge hyperparameters: require l2_lambda>=0, learning_rate>0, max_grad_norm>0")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RidgeHyperparams:
        return cls(
            float(payload.get("l2_lambda", 0.08)),
            float(payload.get("learning_rate", 0.12)),
            float(payload.get("max_grad_norm", 4.5)),
        )


@dataclass(frozen=True)
class PullModelState:
    """Immutable parameter vector for seed pull delta and interface convexity heads."""

    recipe_version: str
    pull_weights: tuple[float, ...]
    pull_bias: float
    convexity_weights: tuple[float, ...]
    convexity_bias: float
    step_count: int = 0
    rollover_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version, "pull_weights": list(self.pull_weights), "pull_bias": self.pull_bias,
            "convexity_weights": list(self.convexity_weights), "convexity_bias": self.convexity_bias,
            "step_count": self.step_count, "rollover_count": self.rollover_count,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PullModelState:
        return cls(
            str(payload["recipe_version"]), tuple(float(v) for v in payload["pull_weights"]), float(payload["pull_bias"]),
            tuple(float(v) for v in payload["convexity_weights"]), float(payload["convexity_bias"]),
            int(payload.get("step_count", 0)), int(payload.get("rollover_count", 0)),
        )


@dataclass(frozen=True)
class PullModelDelta:
    """Reversible parameter increment applied by a committed shard step."""

    pull_weights_delta: tuple[float, ...]
    pull_bias_delta: float
    convexity_weights_delta: tuple[float, ...]
    convexity_bias_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pull_weights_delta": list(self.pull_weights_delta), "pull_bias_delta": self.pull_bias_delta,
            "convexity_weights_delta": list(self.convexity_weights_delta), "convexity_bias_delta": self.convexity_bias_delta,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PullModelDelta:
        return cls(
            tuple(float(v) for v in payload["pull_weights_delta"]), float(payload["pull_bias_delta"]),
            tuple(float(v) for v in payload["convexity_weights_delta"]), float(payload["convexity_bias_delta"]),
        )


@dataclass(frozen=True)
class PullStepReport:
    """Audit report returned after applying an accumulated ridge update step."""

    updated_state: PullModelState
    delta: PullModelDelta
    sample_count: int
    effective_weight_sum: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    pre_convexity_rmse: float
    post_convexity_rmse: float
    pre_pull_rmse: float
    post_pull_rmse: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "updated_state": self.updated_state.to_dict(),
            "delta": self.delta.to_dict(),
            "sample_count": self.sample_count,
            "effective_weight_sum": round(self.effective_weight_sum, 8),
            "raw_grad_norm": round(self.raw_grad_norm, 8),
            "clipped_grad_norm": round(self.clipped_grad_norm, 8),
            "was_clipped": self.was_clipped,
            "pre_convexity_rmse": round(self.pre_convexity_rmse, 8),
            "post_convexity_rmse": round(self.post_convexity_rmse, 8),
            "pre_pull_rmse": round(self.pre_pull_rmse, 8),
            "post_pull_rmse": round(self.post_pull_rmse, 8),
        }
