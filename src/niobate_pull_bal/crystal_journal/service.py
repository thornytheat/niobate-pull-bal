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
    "CREATE TABLE IF NOT EXISTS thermal_baselines (recipe_version TEXT NOT NULL, generation INTEGER NOT NULL, baseline_id TEXT NOT NULL, profile_json TEXT NOT NULL, evidence_json TEXT NOT NULL, source TEXT NOT NULL, is_active INTEGER NOT NULL, adopted_occ INTEGER NOT NULL, created_at_ms INTEGER NOT NULL, PRIMARY KEY (recipe_version, generation));",
    "CREATE TABLE IF NOT EXISTS baseline_events (id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, recipe_version TEXT NOT NULL, generation INTEGER NOT NULL, baseline_id TEXT NOT NULL, occ_version INTEGER NOT NULL, detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS baseline_drift_state (recipe_version TEXT PRIMARY KEY, state_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS batch_registry (batch_id TEXT NOT NULL, recipe_version TEXT NOT NULL, status TEXT NOT NULL, base_state_json TEXT, hyperparams_json TEXT, profile_json TEXT, delta_json TEXT, response_json TEXT, shard_count INTEGER NOT NULL DEFAULT 0, frame_count INTEGER NOT NULL DEFAULT 0, reduction_digest TEXT NOT NULL DEFAULT '', occ_version_after INTEGER, created_at_ms INTEGER NOT NULL, finalized_at_ms INTEGER, PRIMARY KEY (batch_id, recipe_version));",
    "CREATE TABLE IF NOT EXISTS batch_shards (commit_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, shard_id TEXT NOT NULL, recipe_version TEXT NOT NULL, frames_json TEXT NOT NULL, frame_count INTEGER NOT NULL, status TEXT NOT NULL, response_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, finalized_at_ms INTEGER, retracted_reason TEXT, UNIQUE (batch_id, shard_id));",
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
        baseline_ops: list[dict[str, Any]] | None = None,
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
                self._apply_baseline_ops(baseline_ops or [], next_occ, now)
                self._conn.execute("COMMIT;")
                return CommitOutcome(commit_key, shard_id, False, next_occ, reduction_digest, stored)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def _apply_baseline_ops(self, ops: list[dict[str, Any]], occ_version: int, now_ms: int) -> None:
        """Apply thermal-baseline mutations inside the caller's open transaction."""
        for op in ops:
            kind = op["type"]
            if kind == "upsert_baseline":
                self._conn.execute("UPDATE thermal_baselines SET is_active = 0 WHERE recipe_version = ?;", (op["recipe_version"],))
                self._conn.execute(
                    "INSERT OR REPLACE INTO thermal_baselines (recipe_version, generation, baseline_id, profile_json, evidence_json, source, is_active, adopted_occ, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?);",
                    (
                        op["recipe_version"], int(op["generation"]), op["baseline_id"],
                        json.dumps(op["profile"], sort_keys=True), json.dumps(op["evidence"], sort_keys=True),
                        str(op["source"]), occ_version, int(op.get("created_at_ms", now_ms)),
                    ),
                )
            elif kind == "set_drift_state":
                self._conn.execute(
                    "INSERT OR REPLACE INTO baseline_drift_state (recipe_version, state_json, updated_at_ms) VALUES (?, ?, ?);",
                    (op["recipe_version"], json.dumps(op["state"], sort_keys=True), now_ms),
                )
            elif kind == "record_event":
                self._conn.execute(
                    "INSERT INTO baseline_events (event_type, recipe_version, generation, baseline_id, occ_version, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?);",
                    (
                        str(op["event_type"]), op["recipe_version"], int(op["generation"]), op["baseline_id"],
                        occ_version, json.dumps(op.get("detail", {}), sort_keys=True), now_ms,
                    ),
                )
            else:
                raise ValueError(f"Unknown baseline op type: {kind!r}")

    def find_commit(self, commit_key: str) -> dict[str, Any] | None:
        """Read-only lookup of a committed batch response for idempotent replay."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_commits WHERE commit_key = ?;", (commit_key,)).fetchone()
            if row is None:
                return None
            return {
                "commit_key": str(row["commit_key"]), "shard_id": str(row["shard_id"]),
                "occ_version": int(row["occ_version_after"]), "reduction_digest": str(row["reduction_digest"]),
                "response_payload": json.loads(row["response_json"]),
            }

    def get_active_baseline_row(self, recipe_version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM thermal_baselines WHERE recipe_version = ? AND is_active = 1 ORDER BY generation DESC LIMIT 1;",
                (recipe_version,),
            ).fetchone()
            return self._baseline_row_to_dict(row) if row is not None else None

    def list_baseline_rows(self, recipe_version: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if recipe_version is None:
                rows = self._conn.execute("SELECT * FROM thermal_baselines ORDER BY recipe_version, generation;").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM thermal_baselines WHERE recipe_version = ? ORDER BY generation;", (recipe_version,)).fetchall()
            return [self._baseline_row_to_dict(r) for r in rows]

    @staticmethod
    def _baseline_row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "recipe_version": str(row["recipe_version"]), "generation": int(row["generation"]),
            "baseline_id": str(row["baseline_id"]), "profile": json.loads(row["profile_json"]),
            "evidence": json.loads(row["evidence_json"]), "source": str(row["source"]),
            "is_active": bool(row["is_active"]), "adopted_occ": int(row["adopted_occ"]),
            "created_at_ms": int(row["created_at_ms"]),
        }

    def get_drift_state_row(self, recipe_version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM baseline_drift_state WHERE recipe_version = ?;", (recipe_version,)).fetchone()
            return json.loads(row["state_json"]) if row is not None else None

    def list_baseline_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM baseline_events ORDER BY id DESC LIMIT ?;", (limit,)).fetchall()
            return [
                {
                    "event_type": str(r["event_type"]), "recipe_version": str(r["recipe_version"]),
                    "generation": int(r["generation"]), "baseline_id": str(r["baseline_id"]),
                    "occ_version": int(r["occ_version"]), "detail": json.loads(r["detail_json"]),
                    "created_at_ms": int(r["created_at_ms"]),
                }
                for r in rows
            ]

    def restore_baseline_for_recipe(self, recipe_version: str, occ_version: int) -> dict[str, Any] | None:
        """Reactivate the latest adjudicated baseline generation of a rolled-back recipe."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM thermal_baselines WHERE recipe_version = ? ORDER BY generation DESC LIMIT 1;",
                    (recipe_version,),
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return None
                now = _now_ms()
                self._conn.execute("UPDATE thermal_baselines SET is_active = 0 WHERE recipe_version = ?;", (recipe_version,))
                self._conn.execute(
                    "UPDATE thermal_baselines SET is_active = 1 WHERE recipe_version = ? AND generation = ?;",
                    (recipe_version, int(row["generation"])),
                )
                self._apply_baseline_ops(
                    [
                        {
                            "type": "record_event", "event_type": "restored", "recipe_version": recipe_version,
                            "generation": int(row["generation"]), "baseline_id": str(row["baseline_id"]),
                            "detail": {"reason": "recipe_rollback"},
                        },
                        {
                            "type": "set_drift_state", "recipe_version": recipe_version,
                            "state": {"recipe_version": recipe_version, "streak": 0, "pending_evidence": {}},
                        },
                    ],
                    occ_version, now,
                )
                self._conn.execute("COMMIT;")
                return self._baseline_row_to_dict(self._conn.execute(
                    "SELECT * FROM thermal_baselines WHERE recipe_version = ? AND generation = ?;",
                    (recipe_version, int(row["generation"])),
                ).fetchone())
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

    # ------------------------------------------------------------------
    # Batch assembly: deferred, split-invariant shard commits.
    # ------------------------------------------------------------------

    def add_batch_shard(
        self,
        batch_id: str,
        shard_id: str,
        commit_key: str,
        recipe_version: str,
        frames_json: str,
        frame_count: int,
        response_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist one pending shard of a logical batch; idempotent by commit_key."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM batch_shards WHERE commit_key = ?;", (commit_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT;")
                    return {"replayed": True, "status": str(existing["status"]), "response": json.loads(existing["response_json"])}
                if self._conn.execute("SELECT 1 FROM batch_shards WHERE batch_id = ? AND shard_id = ?;", (batch_id, shard_id)).fetchone() is not None:
                    self._conn.execute("ROLLBACK;")
                    raise DuplicateShardError(f"Shard {shard_id} already registered in batch {batch_id}")
                registry = self._conn.execute(
                    "SELECT status FROM batch_registry WHERE batch_id = ? AND recipe_version = ?;",
                    (batch_id, recipe_version),
                ).fetchone()
                if registry is not None and str(registry["status"]) == "finalized":
                    self._conn.execute("ROLLBACK;")
                    raise ValueError(f"Batch {batch_id} is already finalized; cannot add shard {shard_id}")
                now = _now_ms()
                self._conn.execute(
                    "INSERT OR IGNORE INTO batch_registry (batch_id, recipe_version, status, created_at_ms) VALUES (?, ?, 'open', ?);",
                    (batch_id, recipe_version, now),
                )
                self._conn.execute(
                    "INSERT INTO batch_shards (commit_key, batch_id, shard_id, recipe_version, frames_json, frame_count, status, response_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?);",
                    (commit_key, batch_id, shard_id, recipe_version, frames_json, frame_count, json.dumps(response_payload, sort_keys=True), now),
                )
                self._conn.execute(
                    "UPDATE batch_registry SET shard_count = (SELECT COUNT(*) FROM batch_shards WHERE batch_id = ? AND recipe_version = ? AND status != 'retracted') WHERE batch_id = ? AND recipe_version = ?;",
                    (batch_id, recipe_version, batch_id, recipe_version),
                )
                self._conn.execute("COMMIT;")
                return {"replayed": False, "status": "pending", "response": response_payload}
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def get_batch_shard(self, commit_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_shards WHERE commit_key = ?;", (commit_key,)).fetchone()
            return self._batch_shard_row_to_dict(row) if row is not None else None

    def get_batch_shard_by_shard_id(self, shard_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_shards WHERE shard_id = ? ORDER BY created_at_ms DESC LIMIT 1;",
                (shard_id,),
            ).fetchone()
            return self._batch_shard_row_to_dict(row) if row is not None else None

    def list_batch_shards(self, batch_id: str, recipe_version: str, include_retracted: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if include_retracted:
                rows = self._conn.execute(
                    "SELECT * FROM batch_shards WHERE batch_id = ? AND recipe_version = ? ORDER BY created_at_ms, commit_key;",
                    (batch_id, recipe_version),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM batch_shards WHERE batch_id = ? AND recipe_version = ? AND status != 'retracted' ORDER BY created_at_ms, commit_key;",
                    (batch_id, recipe_version),
                ).fetchall()
            return [self._batch_shard_row_to_dict(r) for r in rows]

    @staticmethod
    def _batch_shard_row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "commit_key": str(row["commit_key"]), "batch_id": str(row["batch_id"]),
            "shard_id": str(row["shard_id"]), "recipe_version": str(row["recipe_version"]),
            "frames": json.loads(row["frames_json"]), "frame_count": int(row["frame_count"]),
            "status": str(row["status"]), "response": json.loads(row["response_json"]),
            "created_at_ms": int(row["created_at_ms"]),
            "finalized_at_ms": int(row["finalized_at_ms"]) if row["finalized_at_ms"] is not None else None,
            "retracted_reason": str(row["retracted_reason"]) if row["retracted_reason"] is not None else None,
        }

    def get_batch(self, batch_id: str, recipe_version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_registry WHERE batch_id = ? AND recipe_version = ?;",
                (batch_id, recipe_version),
            ).fetchone()
            if row is None:
                return None
            return {
                "batch_id": str(row["batch_id"]), "recipe_version": str(row["recipe_version"]),
                "status": str(row["status"]),
                "base_state": json.loads(row["base_state_json"]) if row["base_state_json"] else None,
                "hyperparams": json.loads(row["hyperparams_json"]) if row["hyperparams_json"] else None,
                "profile": json.loads(row["profile_json"]) if row["profile_json"] else None,
                "delta": json.loads(row["delta_json"]) if row["delta_json"] else None,
                "response": json.loads(row["response_json"]) if row["response_json"] else None,
                "shard_count": int(row["shard_count"]), "frame_count": int(row["frame_count"]),
                "reduction_digest": str(row["reduction_digest"]),
                "occ_version_after": int(row["occ_version_after"]) if row["occ_version_after"] is not None else None,
                "created_at_ms": int(row["created_at_ms"]),
                "finalized_at_ms": int(row["finalized_at_ms"]) if row["finalized_at_ms"] is not None else None,
            }

    def commit_batch_finalize(
        self,
        batch_id: str,
        recipe_version: str,
        expected_occ_version: int,
        base_state: PullModelState,
        updated_state: PullModelState,
        delta: PullModelDelta,
        hyperparams: RidgeHyperparams,
        profile_payload: dict[str, Any],
        reduction_digest: str,
        frame_count: int,
        shard_count: int,
        response_payload: dict[str, Any],
        baseline_ops: list[dict[str, Any]] | None = None,
    ) -> CommitOutcome:
        """Atomically finalize a logical batch: one occ advance, one weight step, one baseline decision."""
        commit_key = f"batch:{batch_id}"
        pseudo_shard = f"batch:{batch_id}"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                reg = self._conn.execute(
                    "SELECT * FROM batch_registry WHERE batch_id = ? AND recipe_version = ?;",
                    (batch_id, recipe_version),
                ).fetchone()
                if reg is not None and str(reg["status"]) == "finalized":
                    self._conn.execute("COMMIT;")
                    return CommitOutcome(commit_key, pseudo_shard, True, int(reg["occ_version_after"]), str(reg["reduction_digest"]), json.loads(reg["response_json"]))
                ckpt_row = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
                assert ckpt_row is not None
                actual_occ = int(ckpt_row["occ_version"])
                if actual_occ != expected_occ_version:
                    self._conn.execute("ROLLBACK;")
                    raise OptimisticLockConflictError(expected=expected_occ_version, actual=actual_occ)
                next_occ, now = actual_occ + 1, _now_ms()
                stored = {**response_payload, "occ_version": next_occ, "commit_key": commit_key, "shard_id": pseudo_shard}
                self._conn.execute(
                    "UPDATE checkpoint_state SET occ_version = ?, recipe_version = ?, state_json = ?, last_digest = ?, updated_at_ms = ? WHERE id = 1;",
                    (next_occ, updated_state.recipe_version, json.dumps(updated_state.to_dict(), sort_keys=True), reduction_digest, now),
                )
                self._conn.execute(
                    "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                    (commit_key, pseudo_shard, recipe_version, next_occ, reduction_digest, frame_count, json.dumps(stored, sort_keys=True), now),
                )
                self._conn.execute(
                    "INSERT INTO shard_contributions VALUES (?, ?, ?, ?, ?, 'committed', NULL, ?, NULL);",
                    (pseudo_shard, commit_key, recipe_version, json.dumps(delta.to_dict(), sort_keys=True), frame_count, now),
                )
                self._conn.execute(
                    "UPDATE batch_registry SET status = 'finalized', base_state_json = ?, hyperparams_json = ?, profile_json = ?, delta_json = ?, response_json = ?, shard_count = ?, frame_count = ?, reduction_digest = ?, occ_version_after = ?, finalized_at_ms = ? WHERE batch_id = ? AND recipe_version = ?;",
                    (
                        json.dumps(base_state.to_dict(), sort_keys=True),
                        json.dumps(hyperparams.to_dict(), sort_keys=True),
                        json.dumps(profile_payload, sort_keys=True),
                        json.dumps(delta.to_dict(), sort_keys=True),
                        json.dumps(stored, sort_keys=True),
                        shard_count, frame_count, reduction_digest, next_occ, now, batch_id, recipe_version,
                    ),
                )
                shard_pointer = json.dumps(
                    {"status": "batch_finalized", "batch_id": batch_id, "occ_version": next_occ, "commit_key": commit_key},
                    sort_keys=True,
                )
                self._conn.execute(
                    "UPDATE batch_shards SET status = 'finalized', finalized_at_ms = ?, response_json = ? WHERE batch_id = ? AND recipe_version = ? AND status = 'pending';",
                    (now, shard_pointer, batch_id, recipe_version),
                )
                self._apply_baseline_ops(baseline_ops or [], next_occ, now)
                self._conn.execute("COMMIT;")
                return CommitOutcome(commit_key, pseudo_shard, False, next_occ, reduction_digest, stored)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def mark_batch_shard_retracted(self, shard_id: str, reason: str) -> dict[str, Any]:
        """Retract a still-pending batch shard; no checkpoint mutation is required."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM batch_shards WHERE shard_id = ? ORDER BY created_at_ms DESC LIMIT 1;", (shard_id,)).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK;")
                    raise ShardNotFoundError(f"Unknown shard_id: {shard_id}")
                if str(row["status"]) == "retracted":
                    self._conn.execute("COMMIT;")
                    return {"shard_id": shard_id, "status": "retracted", "already_retracted": True}
                if str(row["status"]) != "pending":
                    self._conn.execute("ROLLBACK;")
                    raise ValueError(f"Shard {shard_id} is not pending; use finalized-batch retraction")
                now = _now_ms()
                self._conn.execute(
                    "UPDATE batch_shards SET status = 'retracted', retracted_reason = ? WHERE commit_key = ?;",
                    (reason, str(row["commit_key"])),
                )
                batch_id, recipe = str(row["batch_id"]), str(row["recipe_version"])
                self._conn.execute(
                    "UPDATE batch_registry SET shard_count = (SELECT COUNT(*) FROM batch_shards WHERE batch_id = ? AND recipe_version = ? AND status != 'retracted') WHERE batch_id = ? AND recipe_version = ?;",
                    (batch_id, recipe, batch_id, recipe),
                )
                self._conn.execute("COMMIT;")
                return {"shard_id": shard_id, "status": "retracted", "already_retracted": False}
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def apply_batch_shard_retraction(
        self,
        shard_id: str,
        batch_id: str,
        recipe_version: str,
        correction: PullModelDelta,
        new_batch_delta: PullModelDelta,
        remaining_shards: int,
        reason: str,
    ) -> RetractOutcome:
        """Apply the weight correction caused by removing one shard from a finalized batch."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute("SELECT * FROM batch_shards WHERE shard_id = ? ORDER BY created_at_ms DESC LIMIT 1;", (shard_id,)).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK;")
                    raise ShardNotFoundError(f"Unknown shard_id: {shard_id}")
                crow = self._conn.execute("SELECT * FROM checkpoint_state WHERE id = 1;").fetchone()
                assert crow is not None
                cur_state, cur_occ = PullModelState.from_dict(json.loads(crow["state_json"])), int(crow["occ_version"])
                if str(row["status"]) == "retracted":
                    self._conn.execute("COMMIT;")
                    return RetractOutcome(shard_id, True, True, cur_occ, cur_state, str(row["retracted_reason"] or reason))
                rolled = PullModelState(
                    cur_state.recipe_version,
                    tuple(w + c for w, c in zip(cur_state.pull_weights, correction.pull_weights_delta)),
                    cur_state.pull_bias + correction.pull_bias_delta,
                    tuple(w + c for w, c in zip(cur_state.convexity_weights, correction.convexity_weights_delta)),
                    cur_state.convexity_bias + correction.convexity_bias_delta,
                    cur_state.step_count if remaining_shards > 0 else max(0, cur_state.step_count - 1),
                    cur_state.rollover_count,
                )
                next_occ, now = cur_occ + 1, _now_ms()
                self._conn.execute(
                    "UPDATE checkpoint_state SET occ_version = ?, state_json = ?, updated_at_ms = ? WHERE id = 1;",
                    (next_occ, json.dumps(rolled.to_dict(), sort_keys=True), now),
                )
                self._conn.execute(
                    "UPDATE batch_shards SET status = 'retracted', retracted_reason = ? WHERE commit_key = ?;",
                    (reason, str(row["commit_key"])),
                )
                self._conn.execute(
                    "UPDATE batch_registry SET delta_json = ? WHERE batch_id = ? AND recipe_version = ?;",
                    (json.dumps(new_batch_delta.to_dict(), sort_keys=True), batch_id, recipe_version),
                )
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
            return {
                "journal_mode": self.journal_mode(),
                "checkpoint": self.get_checkpoint().to_dict(),
                "active_rule": self.get_active_rule().to_dict(),
                "commits": commits,
                "shards": [s.to_dict() for s in self.list_shards(limit)],
                "active_baselines": [
                    {k: row[k] for k in ("recipe_version", "generation", "baseline_id", "source", "adopted_occ")}
                    for row in self.list_baseline_rows() if row["is_active"]
                ],
                "recent_baseline_events": self.list_baseline_events(limit=10),
            }
