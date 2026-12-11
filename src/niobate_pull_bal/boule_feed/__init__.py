"""Boule telemetry feed contracts and micro-batch ingestion service."""

from niobate_pull_bal.boule_feed.contracts import FEATURE_CHANNELS, VALID_STAGES, FurnaceFrame, IngestReport, MicroBatchSlice, StageWindow
from niobate_pull_bal.boule_feed.service import (
    build_stage_windows, ingest_and_clip, load_recipe_config, parse_furnace_frames,
    partition_by_furnace_shard, split_into_microbatches, synthesize_furnace_stream,
)

__all__ = [
    "FEATURE_CHANNELS", "VALID_STAGES", "FurnaceFrame", "IngestReport", "MicroBatchSlice", "StageWindow",
    "build_stage_windows", "ingest_and_clip", "load_recipe_config", "parse_furnace_frames",
    "partition_by_furnace_shard", "split_into_microbatches", "synthesize_furnace_stream",
]
