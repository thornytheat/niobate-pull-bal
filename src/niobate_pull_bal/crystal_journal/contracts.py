"""Contracts and error types for SQLite WAL checkpointing and shard retraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from niobate_pull_bal.pull_update.contracts import PullModelDelta, PullModelState, RidgeHyperparams


class OptimisticLockConflictError(RuntimeError):
    """Raised when a concurrent commit carries a stale optimistic lock version."""

    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(f"Optimistic lock conflict: expected occ_version={expected}, actual={actual}")
        self.expected = expected
        self.actual = actual


class ShardNotFoundError(KeyError):
    """Raised when attempting to retract an unknown furnace shard identifier."""


class DuplicateShardError(ValueError):
    """Raised when a distinct commit_key attempts to overwrite an existing shard_id."""


@dataclass(frozen=True)
class RecipeRuleRecord:
    recipe_version: str
    hyperparams: RidgeHyperparams
    is_active: bool
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {"recipe_version": self.recipe_version, "hyperparams": self.hyperparams.to_dict(), "is_active": self.is_active, "created_at_ms": self.created_at_ms}


@dataclass(frozen=True)
class CheckpointRecord:
    occ_version: int
    recipe_version: str
    state: PullModelState
    last_digest: str
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {"occ_version": self.occ_version, "recipe_version": self.recipe_version, "state": self.state.to_dict(), "last_digest": self.last_digest, "updated_at_ms": self.updated_at_ms}


@dataclass(frozen=True)
class ShardContributionRecord:
    shard_id: str
    commit_key: str
    recipe_version: str
    delta: PullModelDelta
    frame_count: int
    status: str
    retracted_reason: str | None
    created_at_ms: int
    retracted_at_ms: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "commit_key": self.commit_key, "recipe_version": self.recipe_version,
            "delta": self.delta.to_dict(), "frame_count": self.frame_count, "status": self.status,
            "retracted_reason": self.retracted_reason, "created_at_ms": self.created_at_ms, "retracted_at_ms": self.retracted_at_ms,
        }


@dataclass(frozen=True)
class CommitOutcome:
    commit_key: str
    shard_id: str
    replayed: bool
    occ_version: int
    reduction_digest: str
    response_payload: dict[str, Any]


@dataclass(frozen=True)
class RetractOutcome:
    shard_id: str
    retracted: bool
    already_retracted: bool
    occ_version: int
    rolled_back_state: PullModelState
    reason: str
