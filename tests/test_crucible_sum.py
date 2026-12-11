"""Unit tests for crucible_sum fixed-point reduction and cancellation-free anchor variance."""

from __future__ import annotations

import random
import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.boule_feed.service import (
    partition_by_furnace_shard,
    split_into_microbatches,
    synthesize_furnace_stream,
)
from niobate_pull_bal.crucible_sum.service import (
    fixed_to_float,
    float_to_fixed,
    merge_reduction_states,
    reduce_frames,
    reduce_series_anchor_variance,
    reduce_sharded_frames,
)


class TestCrucibleSum(unittest.TestCase):
    def test_large_offset_1e9_delta_no_catastrophic_cancellation(self) -> None:
        base = 1_000_000_000.0
        deltas = [0.125, 0.25, 0.375, 0.5, 0.625]
        series = [base + d for d in deltas]
        total, mean_val, var_val = reduce_series_anchor_variance(series)
        # Exact population variance of [0.125..0.625] is 0.03125 while naive float64 sum(x^2)/n - mean^2 cancels.
        self.assertAlmostEqual(total, sum(series), places=6)
        self.assertAlmostEqual(mean_val, base + 0.375, places=9)
        self.assertAlmostEqual(var_val, 0.03125, places=12)

    def test_five_topology_reduction_bit_exact_equivalence(self) -> None:
        stream = synthesize_furnace_stream(boules=40, seed=314, pad_every=8)
        # 1. Single-frame reduction merge
        single_state = merge_reduction_states([reduce_frames([f]) for f in stream])
        # 2. Micro-batch chunking
        mb_slices = split_into_microbatches(stream, chunk_size=7)
        micro_state = reduce_sharded_frames([s.frames for s in mb_slices])
        # 3. Full batch
        full_state = reduce_frames(stream)
        # 4. Random permutation
        shuffled = list(stream)
        random.Random(2026).shuffle(shuffled)
        shuf_state = reduce_sharded_frames([shuffled[i : i + 6] for i in range(0, len(shuffled), 6)])
        # 5. Furnace sharded
        shard_state = reduce_sharded_frames(partition_by_furnace_shard(shuffled).values())

        for candidate in (single_state, micro_state, shuf_state, shard_state):
            self.assertEqual(candidate.canonical_digest, full_state.canonical_digest)
            self.assertEqual(candidate.frame_count, full_state.frame_count)
            for ch_name, ref_acc in full_state.channels.items():
                got_acc = candidate.channels[ch_name]
                self.assertEqual(got_acc.total_q, ref_acc.total_q)
                self.assertEqual(got_acc.anchor_q, ref_acc.anchor_q)
                self.assertEqual(got_acc.sum_shifted_q, ref_acc.sum_shifted_q)
                self.assertEqual(got_acc.sum_sq_shifted_q2, ref_acc.sum_sq_shifted_q2)

    def test_sharded_merge_commutativity_and_associativity(self) -> None:
        stream = synthesize_furnace_stream(boules=36, seed=11)
        s_a = reduce_frames(stream[:10])
        s_b = reduce_frames(stream[10:23])
        s_c = reduce_frames(stream[23:])

        ab_c = merge_reduction_states([merge_reduction_states([s_a, s_b]), s_c])
        a_bc = merge_reduction_states([s_a, merge_reduction_states([s_b, s_c])])
        cba = merge_reduction_states([s_c, s_b, s_a])

        self.assertEqual(ab_c.canonical_digest, a_bc.canonical_digest)
        self.assertEqual(ab_c.canonical_digest, cba.canonical_digest)

    def test_padding_and_missing_sentinels_excluded_from_reduction(self) -> None:
        f1 = FurnaceFrame(
            furnace_id="CZ-01",
            boule_lot="L1",
            growth_stage="body",
            sample_seq=1,
            ts_ms=20_000_000,
            melt_temp_c=1255.0,
            radial_grad_k_cm=30.0,
            axial_grad_k_cm=-9999.0,
            crucible_rpm=12.0,
            pull_mm_hr=2.4,
            meniscus_mm=3.8,
        )
        f2 = FurnaceFrame(
            furnace_id="CZ-01",
            boule_lot="L1",
            growth_stage="body",
            sample_seq=2,
            ts_ms=20_001_000,
            melt_temp_c=1256.0,
            radial_grad_k_cm=50.0,
            axial_grad_k_cm=28.0,
            crucible_rpm=12.0,
            pull_mm_hr=2.6,
            meniscus_mm=4.0,
        )
        pad = FurnaceFrame(
            furnace_id="CZ-01",
            boule_lot="L1",
            growth_stage="body",
            sample_seq=3,
            ts_ms=20_002_000,
            melt_temp_c=0.0,
            radial_grad_k_cm=0.0,
            axial_grad_k_cm=0.0,
            crucible_rpm=0.0,
            pull_mm_hr=0.0,
            meniscus_mm=0.0,
            slot_mask=0,
            is_pad=True,
        )
        state = reduce_frames([f1, f2, pad])
        self.assertEqual(state.frame_count, 2)
        self.assertEqual(state.padded_ignored, 1)
        self.assertAlmostEqual(state.channels["radial_grad_k_cm"].mean_float(), 40.0, places=12)
        self.assertEqual(state.channels["axial_grad_k_cm"].count, 1)
        self.assertEqual(state.channels["axial_grad_k_cm"].missing_count, 1)

    def test_mixed_recipe_merge_rejected(self) -> None:
        s1 = reduce_frames(synthesize_furnace_stream(boules=4, recipe_version="cz-ln-2026.04"))
        s2 = reduce_frames(synthesize_furnace_stream(boules=4, recipe_version="cz-ln-2026.05"))
        with self.assertRaises(ValueError):
            merge_reduction_states([s1, s2])

    def test_fixed_point_quantization_and_empty_merge(self) -> None:
        q = float_to_fixed(1254.125)
        self.assertAlmostEqual(fixed_to_float(q), 1254.125, places=12)
        with self.assertRaises(ValueError):
            float_to_fixed(float("nan"))
        empty = merge_reduction_states([])
        self.assertEqual(empty.frame_count, 0)
        self.assertEqual(empty.channels["radial_grad_k_cm"].variance_float(), 0.0)


if __name__ == "__main__":
    unittest.main()
