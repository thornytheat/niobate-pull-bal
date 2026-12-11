"""Unit tests for crystal_journal SQLite WAL persistence, idempotency, OCC, and retraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from niobate_pull_bal.crystal_journal.contracts import (
    DuplicateShardError,
    OptimisticLockConflictError,
    ShardNotFoundError,
)
from niobate_pull_bal.crystal_journal.service import CrystalJournalStore
from niobate_pull_bal.pull_update.contracts import PullModelDelta, RidgeHyperparams
from niobate_pull_bal.pull_update.service import apply_weight_delta


class TestCrystalJournal(unittest.TestCase):
    def _sample_delta(self, scale: float = 0.05) -> PullModelDelta:
        return PullModelDelta(
            pull_weights_delta=(scale, -scale * 0.5, scale * 0.25, 0.0, scale * 0.1),
            pull_bias_delta=scale * 0.2,
            convexity_weights_delta=(scale * 0.4, scale * 0.3, -scale * 0.2, scale * 0.1, 0.0),
            convexity_bias_delta=scale * 0.15,
        )

    def test_wal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "niobate.sqlite3"
            store = CrystalJournalStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                ckpt = store.get_checkpoint()
                self.assertEqual(ckpt.occ_version, 0)
            finally:
                store.close()

    def test_idempotent_commit_replay_does_not_double_apply(self) -> None:
        store = CrystalJournalStore(db_path=":memory:")
        try:
            base = store.get_checkpoint().state
            delta = self._sample_delta(0.08)
            updated = apply_weight_delta(base, delta, sign=1.0)

            first = store.commit_shard_update(
                commit_key="ck-001",
                shard_id="shard-001",
                expected_occ_version=0,
                updated_state=updated,
                delta=delta,
                reduction_digest="digest-aaa",
                frame_count=12,
                response_payload={"status": "committed"},
            )
            replay = store.commit_shard_update(
                commit_key="ck-001",
                shard_id="shard-001",
                expected_occ_version=0,
                updated_state=updated,
                delta=delta,
                reduction_digest="digest-aaa",
                frame_count=12,
                response_payload={"status": "committed"},
            )
            self.assertFalse(first.replayed)
            self.assertTrue(replay.replayed)
            self.assertEqual(first.occ_version, 1)
            self.assertEqual(replay.occ_version, 1)
            self.assertEqual(store.get_checkpoint().occ_version, 1)
        finally:
            store.close()

    def test_optimistic_lock_conflict_rejects_stale_writer(self) -> None:
        store = CrystalJournalStore(db_path=":memory:")
        try:
            base = store.get_checkpoint().state
            d1 = self._sample_delta(0.04)
            s1 = apply_weight_delta(base, d1, sign=1.0)
            store.commit_shard_update("ck-1", "sh-1", 0, s1, d1, "dig-1", 10, {})

            d2 = self._sample_delta(0.03)
            s2 = apply_weight_delta(base, d2, sign=1.0)
            with self.assertRaises(OptimisticLockConflictError) as ctx:
                store.commit_shard_update("ck-2", "sh-2", 0, s2, d2, "dig-2", 10, {})
            self.assertEqual(ctx.exception.expected, 0)
            self.assertEqual(ctx.exception.actual, 1)
        finally:
            store.close()

    def test_late_shard_retraction_rolls_back_weights_atomically(self) -> None:
        store = CrystalJournalStore(db_path=":memory:")
        try:
            s0 = store.get_checkpoint().state
            d1 = self._sample_delta(0.06)
            s1 = apply_weight_delta(s0, d1, sign=1.0)
            store.commit_shard_update("ck-1", "sh-1", 0, s1, d1, "dig-1", 10, {})

            d2 = self._sample_delta(0.09)
            s2 = apply_weight_delta(s1, d2, sign=1.0)
            store.commit_shard_update("ck-2", "sh-2", 1, s2, d2, "dig-2", 10, {})

            outcome = store.retract_shard("sh-2", reason="late_furnace_sensor_fault")
            self.assertTrue(outcome.retracted)
            self.assertFalse(outcome.already_retracted)
            self.assertEqual(outcome.occ_version, 3)
            for got, want in zip(outcome.rolled_back_state.pull_weights, s1.pull_weights):
                self.assertAlmostEqual(got, want, places=12)
            for got, want in zip(outcome.rolled_back_state.convexity_weights, s1.convexity_weights):
                self.assertAlmostEqual(got, want, places=12)

            # Second retraction is idempotent.
            again = store.retract_shard("sh-2", reason="repeat")
            self.assertTrue(again.already_retracted)
            self.assertEqual(again.occ_version, 3)
        finally:
            store.close()

    def test_retract_unknown_shard_and_duplicate_shard_errors(self) -> None:
        store = CrystalJournalStore(db_path=":memory:")
        try:
            with self.assertRaises(ShardNotFoundError):
                store.retract_shard("nonexistent-shard")

            s0 = store.get_checkpoint().state
            d1 = self._sample_delta(0.05)
            s1 = apply_weight_delta(s0, d1, sign=1.0)
            store.commit_shard_update("ck-a", "sh-dup", 0, s1, d1, "dig-a", 8, {})
            with self.assertRaises(DuplicateShardError):
                store.commit_shard_update("ck-b", "sh-dup", 1, s1, d1, "dig-b", 8, {})
        finally:
            store.close()

    def test_publish_rule_updates_generation_and_inspect_snapshot(self) -> None:
        store = CrystalJournalStore(db_path=":memory:")
        try:
            rule, ckpt = store.publish_rule(
                "cz-ln-2026.09",
                RidgeHyperparams(l2_lambda=0.12, learning_rate=0.07, max_grad_norm=3.5),
                reset_weights=True,
            )
            self.assertEqual(rule.recipe_version, "cz-ln-2026.09")
            self.assertEqual(ckpt.occ_version, 1)
            self.assertEqual(ckpt.state.rollover_count, 1)

            snap = store.inspect_journal()
            self.assertEqual(snap["active_rule"]["recipe_version"], "cz-ln-2026.09")
            self.assertEqual(snap["checkpoint"]["occ_version"], 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
