"""Unit tests for facet_verify five-state equivalence, residual reconciliation, and benchmarks."""

from __future__ import annotations

import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.boule_feed.service import synthesize_furnace_stream
from niobate_pull_bal.facet_verify.service import (
    reconcile_convexity_residuals,
    run_scaling_benchmark,
    verify_five_state_equivalence,
)
from niobate_pull_bal.melt_zscore.service import fit_thermal_scaler, transform_frames
from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto, load_thermal_envelope
from niobate_pull_bal.pull_update.contracts import RidgeHyperparams
from niobate_pull_bal.pull_update.service import initial_model_state, run_synchronized_step


class TestFacetVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.envelope = load_thermal_envelope()
        self.base_state = initial_model_state("cz-ln-2026.04")
        self.hyperparams = RidgeHyperparams(l2_lambda=0.08, learning_rate=0.14, max_grad_norm=3.0)

    def test_five_state_equivalence_passes_with_zero_discrepancy(self) -> None:
        frames = synthesize_furnace_stream(boules=36, seed=1403, include_shoulder_tail=True, pad_every=9)
        ledger = verify_five_state_equivalence(
            frames,
            base_state=self.base_state,
            hyperparams=self.hyperparams,
            envelope=self.envelope,
            chunk_size=7,
            shuffle_seed=901,
        )
        self.assertTrue(ledger.all_digests_identical)
        self.assertTrue(ledger.all_equivalent)
        self.assertEqual(ledger.max_weight_diff, 0.0)
        self.assertEqual(ledger.max_summary_diff, 0.0)
        self.assertEqual(ledger.max_residual_diff, 0.0)
        self.assertEqual(
            set(ledger.modes.keys()),
            {"single_stream", "micro_batch", "full_batch", "shuffled", "furnace_sharded"},
        )

    def test_five_state_equivalence_with_sentinels_and_runaway_veto(self) -> None:
        frames = synthesize_furnace_stream(boules=24, seed=55)
        frames.append(
            FurnaceFrame(
                furnace_id="CZ-03",
                boule_lot="LN-M",
                growth_stage="body",
                sample_seq=501,
                ts_ms=22_000_000,
                melt_temp_c=1255.0,
                radial_grad_k_cm=-9999.0,
                axial_grad_k_cm=29.0,
                crucible_rpm=12.0,
                pull_mm_hr=2.4,
                meniscus_mm=3.8,
                meniscus_osc_mm=0.15,
            )
        )
        frames.append(
            FurnaceFrame(
                furnace_id="CZ-01",
                boule_lot="LN-O",
                growth_stage="body",
                sample_seq=502,
                ts_ms=22_100_000,
                melt_temp_c=1255.0,
                radial_grad_k_cm=35.0,
                axial_grad_k_cm=29.0,
                crucible_rpm=12.0,
                pull_mm_hr=2.4,
                meniscus_mm=3.8,
                meniscus_osc_mm=1.8,
            )
        )
        ledger = verify_five_state_equivalence(
            frames,
            base_state=self.base_state,
            hyperparams=self.hyperparams,
            envelope=self.envelope,
            chunk_size=5,
            shuffle_seed=19,
        )
        self.assertTrue(ledger.all_equivalent)
        self.assertEqual(ledger.max_weight_diff, 0.0)

    def test_pre_post_convexity_residual_reconciliation_tracks_stage_breakdown(self) -> None:
        frames = synthesize_furnace_stream(boules=30, seed=123, include_shoulder_tail=True)
        prof = fit_thermal_scaler(frames, recipe_version="cz-ln-2026.04")
        verdicts = evaluate_batch_veto(transform_frames(frames, prof), self.envelope).verdicts
        step = run_synchronized_step(self.base_state, verdicts, hyperparams=self.hyperparams)

        rec = reconcile_convexity_residuals(self.base_state, step.updated_state, verdicts)
        self.assertEqual(rec.sample_count, 30)
        self.assertLess(rec.post_convexity_rmse, rec.pre_convexity_rmse)
        self.assertLess(rec.convexity_rmse_delta, 0.0)
        self.assertIn("shoulder", rec.stage_post_convexity_rmse)
        self.assertIn("body", rec.stage_post_convexity_rmse)

    def test_empty_verdict_residual_reconciliation_returns_zeros(self) -> None:
        rec = reconcile_convexity_residuals(self.base_state, self.base_state, [])
        self.assertEqual(rec.sample_count, 0)
        self.assertEqual(rec.pre_convexity_rmse, 0.0)
        self.assertEqual(rec.stage_post_convexity_rmse, {})

    def test_scaling_benchmark_reports_throughput_p95_and_tracemalloc_memory(self) -> None:
        report = run_scaling_benchmark(boules=120, chunk_size=24, seed=1403)
        self.assertEqual(report.boules, 120)
        self.assertEqual(report.slice_count, 5)
        self.assertGreater(report.throughput_frames_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_ms, report.p50_ms)
        self.assertGreater(report.peak_kb, 0.0)
        self.assertTrue(report.five_state_verified)

    def test_ledger_serialization_structure(self) -> None:
        frames = synthesize_furnace_stream(boules=15, seed=7)
        ledger = verify_five_state_equivalence(
            frames,
            base_state=self.base_state,
            hyperparams=self.hyperparams,
            envelope=self.envelope,
            chunk_size=4,
        )
        as_dict = ledger.to_dict()
        self.assertTrue(as_dict["all_equivalent"])
        self.assertEqual(len(as_dict["mode_digests"]), 5)
        self.assertIn("residual_reconciliation", as_dict)


if __name__ == "__main__":
    unittest.main()
