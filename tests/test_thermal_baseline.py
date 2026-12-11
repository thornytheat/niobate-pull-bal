"""Unit tests for system-adjudicated thermal baselines and deferred batch finalization."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from niobate_pull_bal.boule_feed.service import synthesize_furnace_stream
from niobate_pull_bal.crucible_sum.service import reduce_frames
from niobate_pull_bal.crystal_journal.contracts import OptimisticLockConflictError
from niobate_pull_bal.pipeline import NiobatePullPipeline
from niobate_pull_bal.thermal_baseline.contracts import BaselineAdjudicationConfig, BaselineDriftState
from niobate_pull_bal.thermal_baseline.service import adjudicate_baseline, derive_profile

RECIPE = "cz-ln-2026.04"


def _weights_diff(a: dict, b: dict) -> float:
    return max(
        max(abs(x - y) for x, y in zip(a["pull_weights"], b["pull_weights"])),
        max(abs(x - y) for x, y in zip(a["convexity_weights"], b["convexity_weights"])),
        abs(a["pull_bias"] - b["pull_bias"]),
        abs(a["convexity_bias"] - b["convexity_bias"]),
    )


class TestBaselineDerivation(unittest.TestCase):
    def test_derived_profile_matches_reduction_statistics(self) -> None:
        frames = synthesize_furnace_stream(boules=40, seed=1403, include_shoulder_tail=True)
        reduction = reduce_frames(frames, RECIPE)
        evidence = {ch: reduction.channels[ch] for ch in reduction.channels}
        profile = derive_profile(RECIPE, evidence, (-9999.0, -999.0, -99.99), len(frames))
        for channel in profile.channels:
            accum = reduction.channels[channel]
            stat = profile.stats[channel]
            self.assertAlmostEqual(stat.mean, accum.total_q / (accum.count * 10**15), places=12)
            self.assertAlmostEqual(stat.std ** 2, accum.variance_float(), places=12)

    def test_derive_profile_is_order_invariant(self) -> None:
        frames = synthesize_furnace_stream(boules=30, seed=99)
        first = reduce_frames(frames, RECIPE)
        second = reduce_frames(list(reversed(frames)), RECIPE)
        p1 = derive_profile(RECIPE, dict(first.channels), (-9999.0,), 30)
        p2 = derive_profile(RECIPE, dict(second.channels), (-9999.0,), 30)
        for channel in p1.stats:
            self.assertEqual(p1.stats[channel], p2.stats[channel])

    def test_single_furnace_anomaly_does_not_shift_baseline(self) -> None:
        frames = synthesize_furnace_stream(boules=36, seed=1403, include_shoulder_tail=True)
        reduction = reduce_frames(frames, RECIPE)
        cfg = BaselineAdjudicationConfig()
        decision = adjudicate_baseline(RECIPE, None, reduction, {}, None, cfg)
        self.assertEqual(decision.decision, "seed")
        active = decision.baseline

        shifted = [
            dataclasses.replace(f, crucible_rpm=float(f.crucible_rpm) + 6.0)
            if f.furnace_id == "CZ-01" and f.crucible_rpm is not None else f
            for f in frames
        ]
        from niobate_pull_bal.boule_feed.service import partition_by_furnace_shard

        anomaly_red = reduce_frames(shifted, RECIPE)
        furnace_reds = {fid: reduce_frames(list(g), RECIPE) for fid, g in partition_by_furnace_shard(shifted).items()}
        follow = adjudicate_baseline(RECIPE, active, anomaly_red, furnace_reds, BaselineDriftState(RECIPE), cfg)
        self.assertEqual(follow.decision, "reused")
        self.assertEqual(follow.baseline.baseline_id, active.baseline_id)
        rpm_report = follow.drift_report["channels"]["crucible_rpm"]
        self.assertEqual(len(rpm_report["drifted_furnaces"]), 1)
        self.assertFalse(rpm_report["confirmed"])

    def test_persistent_multi_furnace_drift_adopts_new_generation(self) -> None:
        frames = synthesize_furnace_stream(boules=36, seed=1403, include_shoulder_tail=True)
        cfg = BaselineAdjudicationConfig()
        seed_decision = adjudicate_baseline(RECIPE, None, reduce_frames(frames, RECIPE), {}, None, cfg)
        active = seed_decision.baseline
        rpm_std = active.profile.stats["crucible_rpm"].std

        from niobate_pull_bal.boule_feed.service import partition_by_furnace_shard

        state = BaselineDriftState(RECIPE)
        decisions = []
        for seed in (11, 22):
            drifted = [
                dataclasses.replace(f, crucible_rpm=round(float(f.crucible_rpm) + 2.5 * rpm_std, 4))
                if f.crucible_rpm is not None else f
                for f in synthesize_furnace_stream(boules=36, seed=seed, include_shoulder_tail=True)
            ]
            red = reduce_frames(drifted, RECIPE)
            furnace_reds = {fid: reduce_frames(list(g), RECIPE) for fid, g in partition_by_furnace_shard(drifted).items()}
            decision = adjudicate_baseline(RECIPE, active, red, furnace_reds, state, cfg)
            decisions.append(decision.decision)
            active, state = decision.baseline, decision.drift_state_after
        self.assertEqual(decisions, ["held", "adopted"])
        self.assertEqual(active.generation, 2)
        self.assertGreater(active.profile.stats["crucible_rpm"].mean, seed_decision.baseline.profile.stats["crucible_rpm"].mean)


class TestBatchModePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = synthesize_furnace_stream(boules=48, seed=1403, include_shoulder_tail=True, pad_every=12)
        self.shoulder = [f for f in self.frames if f.growth_stage == "shoulder"]
        self.rest = [f for f in self.frames if f.growth_stage != "shoulder"]

    def test_split_reporting_matches_whole_batch_exactly(self) -> None:
        whole = NiobatePullPipeline(db_path=":memory:")
        try:
            whole_res = whole.ingest_and_align(
                self.frames, "ck-whole", "sh-whole", 0, chunk_size=12,
                batch_id="lot-a", finalize_batch=True,
            )
        finally:
            whole.close()

        split = NiobatePullPipeline(db_path=":memory:")
        try:
            pending = split.ingest_and_align(self.rest, "ck-rest", "sh-rest", 0, chunk_size=12, batch_id="lot-a")
            self.assertEqual(pending["status"], "batch_pending")
            self.assertEqual(pending["occ_version"], 0)
            split_res = split.ingest_and_align(
                self.shoulder, "ck-shoulder", "sh-shoulder", 0, chunk_size=12,
                batch_id="lot-a", finalize_batch=True,
            )
        finally:
            split.close()

        self.assertEqual(split_res["status"], "batch_finalized")
        self.assertEqual(split_res["shard_count"], 2)
        self.assertEqual(_weights_diff(whole_res["weights"], split_res["weights"]), 0.0)
        self.assertEqual(whole_res["reduction_digest"], split_res["reduction_digest"])
        self.assertTrue(split_res["reconciliation"]["all_equivalent"])
        self.assertEqual(split_res["reconciliation"]["max_weight_diff"], 0.0)

    def test_out_of_order_shards_match_in_order_finalization(self) -> None:
        ordered = NiobatePullPipeline(db_path=":memory:")
        try:
            ordered.ingest_and_align(self.rest, "ck-1", "sh-1", 0, batch_id="lot-b")
            res_ordered = ordered.ingest_and_align(self.shoulder, "ck-2", "sh-2", 0, batch_id="lot-b", finalize_batch=True)
        finally:
            ordered.close()

        shuffled = NiobatePullPipeline(db_path=":memory:")
        try:
            shuffled.ingest_and_align(self.shoulder, "ck-2", "sh-2", 0, batch_id="lot-b")
            res_shuffled = shuffled.ingest_and_align(self.rest, "ck-1", "sh-1", 0, batch_id="lot-b", finalize_batch=True)
        finally:
            shuffled.close()
        self.assertEqual(_weights_diff(res_ordered["weights"], res_shuffled["weights"]), 0.0)

    def test_shard_retry_applies_only_once(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            pipe.ingest_and_align(self.rest, "ck-r", "sh-r", 0, batch_id="lot-c")
            retry = pipe.ingest_and_align(self.rest, "ck-r", "sh-r", 0, batch_id="lot-c")
            self.assertTrue(retry["replayed"])
            res = pipe.ingest_and_align(self.shoulder, "ck-s", "sh-s", 0, batch_id="lot-c", finalize_batch=True)
            self.assertEqual(res["accepted_frames"], 48)
            self.assertEqual(res["shard_count"], 2)

            again = pipe.ingest_and_align(self.shoulder, "ck-s", "sh-s", 0, batch_id="lot-c", finalize_batch=True)
            self.assertTrue(again["replayed"])
            self.assertEqual(again["occ_version"], res["occ_version"])
            self.assertEqual(pipe.journal.get_checkpoint().occ_version, 1)
        finally:
            pipe.close()

    def test_interrupted_batch_resumes_from_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "resume.sqlite3"
            first = NiobatePullPipeline(db_path=db_file)
            first.ingest_and_align(self.rest, "ck-1", "sh-1", 0, batch_id="lot-resume")
            first.close()

            resumed = NiobatePullPipeline(db_path=db_file)
            try:
                res = resumed.ingest_and_align(
                    self.shoulder, "ck-2", "sh-2", 0, batch_id="lot-resume", finalize_batch=True,
                )
            finally:
                resumed.close()

            whole = NiobatePullPipeline(db_path=":memory:")
            try:
                whole_res = whole.ingest_and_align(
                    self.frames, "ck-w", "sh-w", 0, batch_id="lot-resume", finalize_batch=True,
                )
            finally:
                whole.close()
            self.assertEqual(_weights_diff(res["weights"], whole_res["weights"]), 0.0)
            self.assertEqual(res["baseline_statement"]["baseline_id"], whole_res["baseline_statement"]["baseline_id"])

    def test_finalize_occ_conflict_keeps_batch_open_for_retry(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            pipe.ingest_and_align(self.rest, "ck-1", "sh-1", 0, batch_id="lot-occ")
            # Advance occ via an unrelated streaming commit.
            pipe.ingest_and_align(self.frames[:6], "ck-stream", "sh-stream", 0)
            with self.assertRaises(OptimisticLockConflictError):
                pipe.ingest_and_align(self.shoulder, "ck-2", "sh-2", 0, batch_id="lot-occ", finalize_batch=True)
            # Batch is still open; retry with the fresh occ version succeeds.
            fresh_occ = pipe.journal.get_checkpoint().occ_version
            res = pipe.ingest_and_align(self.shoulder, "ck-2", "sh-2", fresh_occ, batch_id="lot-occ", finalize_batch=True)
            self.assertEqual(res["status"], "batch_finalized")
            self.assertEqual(res["shard_count"], 2)
        finally:
            pipe.close()

    def test_retract_pending_shard_excludes_it_from_finalize(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            pipe.ingest_and_align(self.rest, "ck-1", "sh-1", 0, batch_id="lot-ret")
            pipe.ingest_and_align(self.shoulder, "ck-2", "sh-2", 0, batch_id="lot-ret")
            ret = pipe.retract_shard("sh-2", reason="late_shoulder_retraction")
            self.assertEqual(ret["scope"], "batch_pending")
            self.assertEqual(ret["occ_version"], 0)
            res = pipe.ingest_and_align([], "ck-3", "sh-3", 0, batch_id="lot-ret", finalize_batch=True)
            active_rest = [f for f in self.rest if f.is_active_slot()]
            self.assertEqual(res["accepted_frames"], len(active_rest))

            whole = NiobatePullPipeline(db_path=":memory:")
            try:
                whole_res = whole.ingest_and_align(self.rest, "ck-w", "sh-w", 0, batch_id="lot-ret", finalize_batch=True)
            finally:
                whole.close()
            self.assertEqual(_weights_diff(res["weights"], whole_res["weights"]), 0.0)
        finally:
            pipe.close()

    def test_retract_finalized_shard_recomputes_batch_step(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            pre_occ = pipe.journal.get_checkpoint().occ_version
            pre_weights = pipe.journal.get_checkpoint().state.to_dict()
            pipe.ingest_and_align(self.rest, "ck-1", "sh-1", pre_occ, batch_id="lot-fin")
            res = pipe.ingest_and_align(self.shoulder, "ck-2", "sh-2", pre_occ, batch_id="lot-fin", finalize_batch=True)
            self.assertEqual(res["status"], "batch_finalized")

            ret = pipe.retract_shard("sh-2", reason="shoulder_sensor_fault")
            self.assertEqual(ret["scope"], "batch_finalized")
            self.assertEqual(ret["remaining_shards"], 1)

            # Expected: one step from the pre-batch state over the remaining shard frames,
            # scaled by the baseline that was adjudicated and stored at finalization.
            from niobate_pull_bal.boule_feed.service import ingest_and_clip, parse_furnace_frames
            from niobate_pull_bal.melt_zscore.contracts import ThermalScalerProfile
            from niobate_pull_bal.melt_zscore.service import transform_frames
            from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto
            from niobate_pull_bal.pull_update.contracts import RidgeHyperparams
            from niobate_pull_bal.pull_update.service import initial_model_state, run_synchronized_step

            remaining = pipe.journal.list_batch_shards("lot-fin", RECIPE)
            raw = [fr for shard in remaining for fr in shard["frames"]]
            clean = list(ingest_and_clip(parse_furnace_frames(raw, default_recipe=RECIPE)).accepted)
            profile = ThermalScalerProfile.from_dict(pipe.journal.get_batch("lot-fin", RECIPE)["profile"])
            verdicts = evaluate_batch_veto(transform_frames(clean, profile), pipe.envelope).verdicts
            expected = run_synchronized_step(initial_model_state(RECIPE), verdicts, RidgeHyperparams()).updated_state
            # Correction arithmetic (cur + (new - old)) may leave ~1e-18 float residue.
            self.assertLessEqual(_weights_diff(ret["weights"], expected.to_dict()), 1e-12)

            # Retracting the last member restores the pre-batch weights exactly.
            ret2 = pipe.retract_shard("sh-1", reason="body_sensor_fault")
            self.assertEqual(ret2["remaining_shards"], 0)
            self.assertLessEqual(_weights_diff(ret2["weights"], pre_weights), 1e-12)
        finally:
            pipe.close()

    def test_recipe_rollback_restores_original_baseline(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            seed_res = pipe.ingest_and_align(self.frames, "ck-seed", "sh-seed", 0, chunk_size=12)
            baseline_id = seed_res["baseline_statement"]["baseline_id"]
            pipe.publish_rule("cz-ln-2026.05")
            rollback = pipe.publish_rule(RECIPE)
            self.assertTrue(rollback["baseline_restored"])
            self.assertEqual(rollback["active_baseline"]["baseline_id"], baseline_id)

            # Ingestion after rollback reuses the restored baseline rather than reseeding.
            follow = pipe.ingest_and_align(
                self.frames[:12], "ck-follow", "sh-follow", rollback["occ_version"], chunk_size=12,
            )
            self.assertEqual(follow["baseline_statement"]["baseline_id"], baseline_id)
            self.assertEqual(follow["baseline_statement"]["decision"], "reused")
        finally:
            pipe.close()

    def test_baseline_snapshot_statement(self) -> None:
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            pipe.ingest_and_align(self.frames, "ck-seed", "sh-seed", 0, chunk_size=12)
            snap = pipe.baseline_snapshot()
            self.assertEqual(len(snap["active_baselines"]), 1)
            active = snap["active_baselines"][0]
            self.assertEqual(active["generation"], 1)
            self.assertEqual(active["source"], "seed")
            self.assertIn("crucible_rpm", active["channels"])
            self.assertEqual(snap["recent_events"][0]["event_type"], "seed")
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
