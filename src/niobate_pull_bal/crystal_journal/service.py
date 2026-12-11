"""SQLite WAL journal supporting idempotent commits, optimistic concurrency, and shard retraction."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from niobate_pull_bal.crystal_journal.contracts import (
    CheckpointRecord, CommitOutcome, DuplicateShardError, OptimisticLockConflictError,
    RecipeRuleRecord, RetractOutcome, ShardContributionRecord, ShardNotFoundError,
)
from niobate_pull_bal.pull_update.contracts import FEATURE_DIM, PullModelDelta, PullModelState, RidgeHyperparams

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS recipe_rules (recipe_version TEXT PRIMARY KEY, l2_lambda REAL NOT NULL, learning_rate REAL NOT NULL, max_grad_norm REAL NOT NULL, is_active INTEGER NOT NULL, created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS checkpoint_state (id INTEGER PRIMARY KEY CHECK (id = 1), occ_version INTEGER NOT NULL, recipe_version TEXT NOT NULL, state_json TEXT NOT NULL, last_digest TEXT NOT NULL, updated_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS batch_commits (commit_key TEXT PRIMARY KEY, shard_id TEXT NOT NULL, recipe_version TEXT NOT NULL, occ_version_after INTEGER NOT NULL, reduction_digest TEXT NOT NULL, frame_count INTEGER NOT NULL, response_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS shard_contributions (shard_id TEXT PRIMARY KEY, commit_key TEXT NOT NULL, recipe_version TEXT NOT NULL, delta_json TEXT NOT NULL, frame_count INTEGER NOT NULL, status TEXT NOT NULL, retracted_reason TEXT, created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER);",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _blank_state(recipe_version: str, rollover: int = 0) -> PullModelState:
    return PullModelState(recipe_version, (0.0,) * FEATURE_DIM, 0.0, (0.0,) * FEATURE_DIM, 1.35, 0, rollover)


class CrystalJournalStore:
    """Transactional SQLite WAL store for Czochralski model checkpoints and shard lineage."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        default_recipe: str = "cz-ln-2026.04",
        default_hyperparams: RidgeHyperparams | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema(default_recipe, default_hyperparams or RidgeHyperparams())

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self, default_recipe: str, hp: RidgeHyperparams) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _SCHEMA_SQL:
                    self._conn.execute(stmt)
                now = _now_ms()
                if self._conn.execute("SELECT 1 FROM recipe_rules WHERE is_active = 1 LIMIT 1;").fetchone() is None:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO recipe_rules VALUES (?, ?, ?, ?, 1, ?);",
                        (default_recipe, hp.l2_lambda, hp.learning_rate, hp.max_grad_norm, now),
                    )
                if self._conn.execute("SELECT 1 FROM checkpoint_state WHERE id = 1;").fetchone() is None:
                    init_json = json.dumps(_blank_state(default_recipe).to_dict(), sort_keys=True)
                    self._conn.execute(
                        "INSERT INTO checkpoint_state VALUES (1, 0, ?, ?, '', ?);",
                        (default_recipe, init_json, now),
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_checkpoint(self) -> CheckpointRecord:
        with self._lock:
            r = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
            assert r is not None
            return CheckpointRecord(int(r["occ_version"]), str(r["recipe_version"]), PullModelState.from_dict(json.loads(r["state_json"])), str(r["last_digest"]), int(r["updated_at_ms"]))

    def get_active_rule(self) -> RecipeRuleRecord:
        with self._lock:
            r = self._conn.execute("SELECT * FROM recipe_rules WHERE is_active = 1 ORDER BY created_at_ms DESC LIMIT 1;").fetchone()
            assert r is not None
            return RecipeRuleRecord(str(r["recipe_version"]), RidgeHyperparams(float(r["l2_lambda"]), float(r["learning_rate"]), float(r["max_grad_norm"])), bool(r["is_active"]), int(r["created_at_ms"]))

    def publish_rule(self, recipe_version: str, hyperparams: RidgeHyperparams, reset_weights: bool = False) -> tuple[RecipeRuleRecord, CheckpointRecord]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                now = _now_ms()
                self._conn.execute("UPDATE recipe_rules SET is_active = 0;")
                self._conn.execute(
                    "INSERT OR REPLACE INTO recipe_rules VALUES (?, ?, ?, ?, 1, ?);",
                    (recipe_version, hyperparams.l2_lambda, hyperparams.learning_rate, hyperparams.max_grad_norm, now),
                )
                row = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
                assert row is not None
                cur = PullModelState.from_dict(json.loads(row["state_json"]))
                nxt = _blank_state(recipe_version, cur.rollover_count + 1) if reset_weights else PullModelState(
                    recipe_version, cur.pull_weights, cur.pull_bias, cur.convexity_weights, cur.convexity_bias, cur.step_count, cur.rollover_count + 1,
                )
                self._conn.execute(
                    "UPDATE checkpoint_state SET occ_version = ?, recipe_version = ?, state_json = ?, updated_at_ms = ? WHERE id = 1;",
                    (int(row["occ_version"]) + 1, recipe_version, json.dumps(nxt.to_dict(), sort_keys=True), now),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            return self.get_active_rule(), self.get_checkpoint()

    def commit_shard_update(
        self, commit_key: str, shard_id: str, expected_occ_version: int, updated_state: PullModelState,
        delta: PullModelDelta, reduction_digest: str, frame_count: int, response_payload: dict[str, Any],
    ) -> CommitOutcome:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM batch_commits WHERE commit_key = ?;", (commit_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return CommitOutcome(str(existing["commit_key"]), str(existing["shard_id"]), True, int(existing["occ_version_after"]), str(existing["reduction_digest"]), json.loads(existing["response_json"]))
                ckpt_row = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
                assert ckpt_row is not None
                actual_occ = int(ckpt_row["occ_version"])
                if actual_occ != expected_occ_version:
                    self._conn.execute("ROLLBACK;")
                    raise OptimisticLockConflictError(expected=expected_occ_version, actual=actual_occ)
                if self._conn.execute("SELECT 1 FROM shard_contributions WHERE shard_id = ?;", (shard_id,)).fetchone() is not None:
                    self._conn.execute("ROLLBACK;")
                    raise DuplicateShardError(f"Shard {shard_id} has already been committed")
                next_occ, now = actual_occ + 1, _now_ms()
                stored = {**response_payload, "occ_version": next_occ, "commit_key": commit_key, "shard_id": shard_id}
                self._conn.execute("UPDATE checkpoint_state SET occ_version = ?, recipe_version = ?, state_json = ?, last_digest = ?, updated_at_ms = ? WHERE id = 1;", (next_occ, updated_state.recipe_version, json.dumps(updated_state.to_dict(), sort_keys=True), reduction_digest, now))
                self._conn.execute("INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?);", (commit_key, shard_id, updated_state.recipe_version, next_occ, reduction_digest, frame_count, json.dumps(stored, sort_keys=True), now))
                self._conn.execute("INSERT INTO shard_contributions VALUES (?, ?, ?, ?, ?, 'committed', NULL, ?, NULL);", (shard_id, commit_key, updated_state.recipe_version, json.dumps(delta.to_dict(), sort_keys=True), frame_count, now))
                self._conn.execute("COMMIT;")
                return CommitOutcome(commit_key, shard_id, False, next_occ, reduction_digest, stored)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def retract_shard(self, shard_id: str, reason: str = "late_furnace_retraction") -> RetractOutcome:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                srow = self._conn.execute("SELECT * FROM shard_contributions WHERE shard_id = ?;", (shard_id,)).fetchone()
                if srow is None:
                    self._conn.execute("ROLLBACK;")
                    raise ShardNotFoundError(f"Unknown shard_id: {shard_id}")
                crow = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
                assert crow is not None
                cur_state, cur_occ = PullModelState.from_dict(json.loads(crow["state_json"])), int(crow["occ_version"])
                if str(srow["status"]) == "retracted":
                    self._conn.execute("COMMIT;")
                    return RetractOutcome(shard_id, True, True, cur_occ, cur_state, str(srow["retracted_reason"] or reason))

                delta = PullModelDelta.from_dict(json.loads(srow["delta_json"]))
                rolled = PullModelState(
                    cur_state.recipe_version,
                    tuple(w - d for w, d in zip(cur_state.pull_weights, delta.pull_weights_delta)),
                    cur_state.pull_bias - delta.pull_bias_delta,
                    tuple(w - d for w, d in zip(cur_state.convexity_weights, delta.convexity_weights_delta)),
                    cur_state.convexity_bias - delta.convexity_bias_delta,
                    max(0, cur_state.step_count - 1), cur_state.rollover_count,
                )
                next_occ, now = cur_occ + 1, _now_ms()
                self._conn.execute("UPDATE checkpoint_state SET occ_version = ?, state_json = ?, updated_at_ms = ? WHERE id = 1;", (next_occ, json.dumps(rolled.to_dict(), sort_keys=True), now))
                self._conn.execute("UPDATE shard_contributions SET status = 'retracted', retracted_reason = ?, retracted_at_ms = ? WHERE shard_id = ?;", (reason, now, shard_id))
                self._conn.execute("COMMIT;")
                return RetractOutcome(shard_id, True, False, next_occ, rolled, reason)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def list_shards(self, limit: int = 50) -> list[ShardContributionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM shard_contributions ORDER BY created_at_ms DESC LIMIT ?;", (limit,)).fetchall()
            return [
                ShardContributionRecord(
                    str(r["shard_id"]), str(r["commit_key"]), str(r["recipe_version"]),
                    PullModelDelta.from_dict(json.loads(r["delta_json"])), int(r["frame_count"]), str(r["status"]),
                    r["retracted_reason"], int(r["created_at_ms"]), int(r["retracted_at_ms"]) if r["retracted_at_ms"] is not None else None,
                )
                for r in rows
            ]

    def inspect_journal(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            commits = [
                {
                    "commit_key": str(r["commit_key"]), "shard_id": str(r["shard_id"]), "recipe_version": str(r["recipe_version"]),
                    "occ_version_after": int(r["occ_version_after"]), "reduction_digest": str(r["reduction_digest"]),
                    "frame_count": int(r["frame_count"]), "created_at_ms": int(r["created_at_ms"]),
                }
                for r in self._conn.execute("SELECT * FROM batch_commits ORDER BY created_at_ms DESC LIMIT ?;", (limit,)).fetchall()
            ]
            return {"journal_mode": self.journal_mode(), "checkpoint": self.get_checkpoint().to_dict(), "active_rule": self.get_active_rule().to_dict(), "commits": commits, "shards": [s.to_dict() for s in self.list_shards(limit)]}
