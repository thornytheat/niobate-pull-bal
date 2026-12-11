"""Unit tests for boule_feed telemetry ingestion, half-open window clipping, and slot masking."""

from __future__ import annotations

import random
import unittest

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame, StageWindow
from niobate_pull_bal.boule_feed.service import (
    build_stage_windows,
    ingest_and_clip,
    load_recipe_config,
    parse_furnace_frames,
    partition_by_furnace_shard,
    split_into_microbatches,
    synthesize_furnace_stream,
)


def _make_frame(
    furnace_id: str = "CZ-01",
    boule_lot: str = "LN-01",
    stage: str = "body",
    seq: int = 1,
    ts_ms: int = 15_000_000,
    slot_mask: int = 1,
    is_pad: bool = False,
) -> FurnaceFrame:
    return FurnaceFrame(
        furnace_id=furnace_id,
        boule_lot=boule_lot,
        growth_stage=stage,
        sample_seq=seq,
        ts_ms=ts_ms,
        melt_temp_c=1255.0,
        radial_grad_k_cm=34.0,
        axial_grad_k_cm=28.0,
        crucible_rpm=12.0,
        pull_mm_hr=2.45,
        meniscus_mm=3.9,
        meniscus_osc_mm=0.12,
        target_pull_delta=0.05,
        target_convexity_mm=1.35,
        slot_mask=slot_mask,
        is_pad=is_pad,
    )


class TestBouleFeed(unittest.TestCase):
    def test_half_open_stage_window_boundary_exactness(self) -> None:
        win_shoulder = StageWindow(stage="shoulder", start_ms=7_200_000, end_ms=14_400_000)
        win_body = StageWindow(stage="body", start_ms=14_400_000, end_ms=43_200_000)
        at_start = _make_frame(stage="shoulder", seq=1, ts_ms=7_200_000)
        at_boundary = _make_frame(stage="shoulder", seq=2, ts_ms=14_400_000)
        body_start = _make_frame(stage="body", seq=3, ts_ms=14_400_000)
        before_start = _make_frame(stage="shoulder", seq=4, ts_ms=7_199_999)

        rep_shoulder = ingest_and_clip([before_start, at_start, at_boundary], window=win_shoulder)
        self.assertEqual([f.sample_seq for f in rep_shoulder.accepted], [1])
        self.assertEqual(rep_shoulder.out_of_window_dropped, 2)

        rep_body = ingest_and_clip([at_boundary, body_start], window=win_body)
        self.assertEqual({f.sample_seq for f in rep_body.accepted}, {2, 3})
        self.assertEqual([f.sample_seq for f in rep_body.accepted], [3, 2])
        self.assertTrue(win_body.contains(14_400_000))
        self.assertFalse(win_shoulder.contains(14_400_000))

    def test_padding_and_inactive_slot_mask_stripped(self) -> None:
        active = _make_frame(seq=1, ts_ms=16_000_000, slot_mask=1, is_pad=False)
        zero_mask = _make_frame(seq=2, ts_ms=16_001_000, slot_mask=0, is_pad=False)
        explicit_pad = _make_frame(seq=3, ts_ms=16_002_000, slot_mask=1, is_pad=True)

        report = ingest_and_clip([active, zero_mask, explicit_pad])
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.accepted[0].sample_seq, 1)
        self.assertEqual(report.padded_dropped, 2)

    def test_deduplication_is_order_independent(self) -> None:
        early = _make_frame(seq=7, ts_ms=15_000_100)
        late = _make_frame(seq=7, ts_ms=15_000_900)
        other = _make_frame(seq=8, ts_ms=15_001_000)

        rep_a = ingest_and_clip([early, late, other])
        rep_b = ingest_and_clip([other, late, early])
        self.assertEqual(rep_a.accepted, rep_b.accepted)
        self.assertEqual(rep_a.duplicates_dropped, 1)
        self.assertEqual(rep_a.accepted[0].ts_ms, 15_000_900)

    def test_canonical_microbatch_split_and_furnace_partition(self) -> None:
        stream = synthesize_furnace_stream(boules=24, seed=99, pad_every=6)
        shuffled = list(stream)
        random.Random(7).shuffle(shuffled)

        slices_orig = split_into_microbatches(stream, chunk_size=5)
        slices_shuf = split_into_microbatches(shuffled, chunk_size=5)
        self.assertEqual([s.frames for s in slices_orig], [s.frames for s in slices_shuf])
        self.assertEqual(sum(len(s.frames) for s in slices_orig), 24)

        shards = partition_by_furnace_shard(shuffled)
        self.assertEqual(list(shards.keys()), ["CZ-01", "CZ-02", "CZ-03", "CZ-04"])
        self.assertEqual(sum(len(v) for v in shards.values()), 24)

    def test_stage_windows_loaded_from_recipe_config(self) -> None:
        cfg = load_recipe_config()
        windows = build_stage_windows(cfg["stage_windows_ms"])
        self.assertEqual(set(windows.keys()), {"seeding", "necking", "shoulder", "body", "tailing"})
        self.assertEqual(windows["shoulder"].end_ms, windows["body"].start_ms)

        bad_stage_ts = _make_frame(stage="seeding", seq=10, ts_ms=3_600_000)
        good_stage_ts = _make_frame(stage="necking", seq=11, ts_ms=3_600_000)
        rep = ingest_and_clip([bad_stage_ts, good_stage_ts], stage_windows=windows)
        self.assertEqual([f.sample_seq for f in rep.accepted], [11])
        self.assertEqual(rep.out_of_window_dropped, 1)

    def test_parse_raw_dict_and_reject_invalid_frames(self) -> None:
        good_dict = _make_frame(seq=1).to_dict()
        bad_stage = {**good_dict, "sample_seq": 2, "growth_stage": "unknown_phase"}
        bad_ts = {**good_dict, "sample_seq": 3, "ts_ms": -5}
        parsed = parse_furnace_frames([good_dict, bad_stage, bad_ts])
        report = ingest_and_clip(parsed)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.invalid_dropped, 2)


if __name__ == "__main__":
    unittest.main()
