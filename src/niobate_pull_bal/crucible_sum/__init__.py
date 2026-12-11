"""Deterministic multi-furnace shard reduction using fixed-point integer accumulators."""

from niobate_pull_bal.crucible_sum.contracts import (
    FIXED_SCALE, REDUCTION_CHANNELS, ChannelReductionAccum, ChannelSummary, CrucibleReductionState,
)
from niobate_pull_bal.crucible_sum.service import (
    fixed_to_float, float_to_fixed, merge_channel_accum, merge_reduction_states,
    reduce_frames, reduce_scaled_samples, reduce_series_anchor_variance, reduce_sharded_frames,
)

__all__ = [
    "FIXED_SCALE", "REDUCTION_CHANNELS", "ChannelReductionAccum", "ChannelSummary", "CrucibleReductionState",
    "fixed_to_float", "float_to_fixed", "merge_channel_accum", "merge_reduction_states",
    "reduce_frames", "reduce_scaled_samples", "reduce_series_anchor_variance", "reduce_sharded_frames",
]
