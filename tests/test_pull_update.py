"""Unit tests for pull_update recipe-locked ridge gradient accumulation and synchronized clipping."""

from __future__ import annotations

import random
import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.boule_feed.service import synthesize_furnace_stream
from niobate_pull_bal.melt_zscore.service import fit_thermal_scaler, transform_frames
from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto, load_thermal_envelope
from niobate_pull_bal.pull_update.contracts import RecipeVersionLockError, RidgeHyperparams
from niobate_pull_bal.pull_update.service import (
    MicroBatchGradientAccumulator,
    apply_weight_delta,
    initial_model_state,
    merge_accumulators,
    run_synchronized_step,
)


class TestPullUpdate(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = synthesize_furnace_stream(boules=28, seed=1403)
        self.envelope = load_thermal_envelope()
        self.profile = fit_thermal_scaler(self.frames, recipe_version="cz-ln-2026.04")
        self.verdicts = list(evaluate_batch_veto(transform_frames(self.frames, self.profile), self.envelope).verdicts)

    def test_microbatch_accumulation_and_clipping_invariant_across_chunk_sizes(self) -> None:
        base = initial_model_state("cz-ln-2026.04")
        # Use tight max_grad_norm to force active L2 clipping at the synchronized step boundary.
        hp = RidgeHyperparams(l2_lambda=0.05, learning_rate=0.15, max_grad_norm=0.25)

        full_report = run_synchronized_step(base, self.verdicts, hyperparams=hp)
        self.assertTrue(full_report.was_clipped)
        self.assertAlmostEqual(full_report.clipped_grad_norm, 0.25, places=9)

        # Accumulate 1-by-1 in shuffled order via separate accumulators and merge.
        shuffled = list(self.verdicts)
        random.Random(42).shuffle(shuffled)
        single_accs = []
        for v in shuffled:
            acc = MicroBatchGradientAccumulator(base, hyperparams=hp)
            acc.accumulate_verdicts([v])
            single_accs.append(acc)
        single_report = merge_accumulators(single_accs).apply_step()

        # Accumulate in chunks of 5 into one accumulator.
        chunk_acc = MicroBatchGradientAccumulator(base, hyperparams=hp)
        for idx in range(0, len(shuffled), 5):
            chunk_acc.accumulate_verdicts(shuffled[idx : idx + 5])
        chunk_report = chunk_acc.apply_step()

        self.assertEqual(full_report.updated_state, single_report.updated_state)
        self.assertEqual(full_report.updated_state, chunk_report.updated_state)

    def test_recipe_version_lock_rejects_cross_version_leakage(self) -> None:
        base = initial_model_state("cz-ln-2026.04")
        acc = MicroBatchGradientAccumulator(base)
        acc.accumulate_verdicts(self.verdicts[:5])
        prev_count = acc.sample_count
        prev_weight_q = acc.total_weight_q

        v2_frames = synthesize_furnace_stream(boules=6, seed=77, recipe_version="cz-ln-2026.05")
        v2_prof = fit_thermal_scaler(v2_frames, recipe_version="cz-ln-2026.05")
        v2_verdicts = evaluate_batch_veto(transform_frames(v2_frames, v2_prof), self.envelope).verdicts

        with self.assertRaises(RecipeVersionLockError):
            acc.accumulate_verdicts(v2_verdicts)

        # Rejected call must not mutate pending gradients.
        self.assertEqual(acc.sample_count, prev_count)
        self.assertEqual(acc.total_weight_q, prev_weight_q)

    def test_recipe_rollover_clears_stale_gradients_cleanly(self) -> None:
        base = initial_model_state("cz-ln-2026.04")
        acc = MicroBatchGradientAccumulator(base)
        acc.accumulate_verdicts(self.verdicts[:8])
        self.assertGreater(acc.sample_count, 0)

        rolled = acc.rollover_recipe("cz-ln-2026.05", RidgeHyperparams(l2_lambda=0.1, learning_rate=0.08, max_grad_norm=3.0))
        self.assertEqual(rolled.recipe_version, "cz-ln-2026.05")
        self.assertEqual(rolled.rollover_count, 1)
        self.assertEqual(acc.sample_count, 0)
        self.assertEqual(acc.total_weight_q, 0)
        self.assertEqual(acc.pull_w_grad_q, [0, 0, 0, 0, 0])

    def test_ridge_step_reduces_convexity_and_pull_residuals(self) -> None:
        base = initial_model_state("cz-ln-2026.04")
        report = run_synchronized_step(base, self.verdicts, hyperparams=RidgeHyperparams(l2_lambda=0.05, learning_rate=0.2, max_grad_norm=5.0))
        self.assertGreater(report.sample_count, 0)
        self.assertLess(report.post_convexity_rmse, report.pre_convexity_rmse)
        self.assertLess(report.post_pull_rmse, report.pre_pull_rmse)

    def test_masked_missing_channel_produces_zero_channel_gradient(self) -> None:
        frames = [
            FurnaceFrame("CZ-01", "L1", "body", 1, 16_000_000, 1255.0, 32.0, -9999.0, 12.0, 2.4, 3.8, target_pull_delta=0.25, target_convexity_mm=1.6),
            FurnaceFrame("CZ-01", "L1", "body", 2, 16_001_000, 1255.0, 38.0, -9999.0, 13.0, 2.6, 4.0, target_pull_delta=-0.15, target_convexity_mm=1.2),
        ]
        prof = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        verdicts = evaluate_batch_veto(transform_frames(frames, prof), self.envelope).verdicts
        base = initial_model_state("cz-ln-2026.04")
        acc = MicroBatchGradientAccumulator(base)
        acc.accumulate_verdicts(verdicts)
        # Channel 1 (axial_grad_k_cm) was sentinel-missing on every sample -> exact zero gradient.
        self.assertEqual(acc.pull_w_grad_q[1], 0)
        self.assertEqual(acc.conv_w_grad_q[1], 0)

    def test_weight_delta_is_strictly_reversible(self) -> None:
        base = initial_model_state("cz-ln-2026.04")
        report = run_synchronized_step(base, self.verdicts)
        reverted = apply_weight_delta(report.updated_state, report.delta, sign=-1.0)
        for a, b in zip(base.pull_weights, reverted.pull_weights):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(base.convexity_weights, reverted.convexity_weights):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(base.convexity_bias, reverted.convexity_bias, places=12)


if __name__ == "__main__":
    unittest.main()
