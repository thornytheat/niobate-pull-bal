"""Exact fixed-point integer reduction and anchor-shifted parallel-axis variance merge."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Iterable, Sequence

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.crucible_sum.contracts import (
    FIXED_SCALE, REDUCTION_CHANNELS, ChannelReductionAccum, CrucibleReductionState,
)
from niobate_pull_bal.melt_zscore.contracts import DEFAULT_MISSING_SENTINELS, ScaledThermalSample

SCHEMA_VERSION = "crucible-sum-v1"


def float_to_fixed(value: float) -> int:
    """Quantize a finite float deterministically to a 10^15 scaled exact integer."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot be quantized: {value!r}")
    return int(round(Fraction(value) * FIXED_SCALE))


def fixed_to_float(fixed_val: int) -> float:
    return fixed_val / FIXED_SCALE


def _is_sentinel_or_invalid(value: float | None, sentinels: Sequence[float]) -> bool:
    if value is None:
        return True
    fval = float(value)
    if not math.isfinite(fval):
        return True
    return any(abs(fval - s) <= max(1e-9, abs(s) * 1e-12) for s in sentinels)


def _empty_channel_accum(channel: str, missing_count: int = 0) -> ChannelReductionAccum:
    return ChannelReductionAccum(channel, 0, missing_count, 0, 0, 0, 0, 0)


def _accumulate_channel_values(
    channel: str,
    values: Sequence[float | None],
    sentinels: Sequence[float],
) -> ChannelReductionAccum:
    fixed_vals: list[int] = []
    missing_count = 0
    for val in values:
        if _is_sentinel_or_invalid(val, sentinels):
            missing_count += 1
        else:
            fixed_vals.append(float_to_fixed(float(val)))  # type: ignore[arg-type]
    if not fixed_vals:
        return _empty_channel_accum(channel, missing_count=missing_count)

    min_q, max_q = min(fixed_vals), max(fixed_vals)
    anchor_q = min_q
    sum_shifted_q = 0
    sum_sq_shifted_q2 = 0
    for q in fixed_vals:
        diff = q - anchor_q
        sum_shifted_q += diff
        sum_sq_shifted_q2 += diff * diff
    return ChannelReductionAccum(channel, len(fixed_vals), missing_count, anchor_q, sum_shifted_q, sum_sq_shifted_q2, min_q, max_q)


def merge_channel_accum(left: ChannelReductionAccum, right: ChannelReductionAccum) -> ChannelReductionAccum:
    """Merge two channel accumulators via exact integer parallel-axis anchor translation."""
    if left.channel != right.channel:
        raise ValueError(f"Channel mismatch during merge: {left.channel} vs {right.channel}")
    if left.count == 0:
        return ChannelReductionAccum(
            right.channel, right.count, left.missing_count + right.missing_count,
            right.anchor_q, right.sum_shifted_q, right.sum_sq_shifted_q2, right.min_q, right.max_q,
        )
    if right.count == 0:
        return ChannelReductionAccum(
            left.channel, left.count, left.missing_count + right.missing_count,
            left.anchor_q, left.sum_shifted_q, left.sum_sq_shifted_q2, left.min_q, left.max_q,
        )

    new_anchor = left.anchor_q if left.anchor_q <= right.anchor_q else right.anchor_q
    dl, dr = left.anchor_q - new_anchor, right.anchor_q - new_anchor
    l_s1 = left.sum_shifted_q + left.count * dl
    l_s2 = left.sum_sq_shifted_q2 + 2 * dl * left.sum_shifted_q + left.count * dl * dl
    r_s1 = right.sum_shifted_q + right.count * dr
    r_s2 = right.sum_sq_shifted_q2 + 2 * dr * right.sum_shifted_q + right.count * dr * dr
    return ChannelReductionAccum(
        left.channel,
        left.count + right.count,
        left.missing_count + right.missing_count,
        new_anchor,
        l_s1 + r_s1,
        l_s2 + r_s2,
        min(left.min_q, right.min_q),
        max(left.max_q, right.max_q),
    )


def _compute_state_digest(
    recipe_version: str,
    frame_count: int,
    furnace_ids: tuple[str, ...],
    channels: dict[str, ChannelReductionAccum],
) -> str:
    payload = {
        "schema": SCHEMA_VERSION,
        "recipe": recipe_version,
        "frames": frame_count,
        "furnaces": list(furnace_ids),
        "channels": {name: channels[name].to_dict() for name in sorted(channels)},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def reduce_frames(
    frames: Iterable[FurnaceFrame],
    recipe_version: str | None = None,
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
) -> CrucibleReductionState:
    """Deterministically reduce active furnace frames into an associative integer summary state."""
    active: list[FurnaceFrame] = []
    padded_ignored = 0
    for frame in frames:
        if frame.is_active_slot():
            active.append(frame)
        else:
            padded_ignored += 1

    active.sort(key=lambda item: item.canonical_key())
    resolved_recipe = recipe_version or (active[0].recipe_version if active else "cz-ln-2026.04")
    furnace_ids = tuple(sorted({f.furnace_id for f in active}))
    channels = {ch: _accumulate_channel_values(ch, [getattr(f, ch) for f in active], sentinels) for ch in REDUCTION_CHANNELS}
    digest = _compute_state_digest(resolved_recipe, len(active), furnace_ids, channels)
    return CrucibleReductionState(SCHEMA_VERSION, resolved_recipe, len(active), padded_ignored, furnace_ids, channels, digest)


def reduce_scaled_samples(
    samples: Sequence[ScaledThermalSample],
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
) -> CrucibleReductionState:
    recipe = samples[0].recipe_version if samples else "cz-ln-2026.04"
    return reduce_frames([item.frame for item in samples], recipe_version=recipe, sentinels=sentinels)


def merge_reduction_states(states: Sequence[CrucibleReductionState]) -> CrucibleReductionState:
    """Associatively merge multiple furnace shard reduction states into one global state."""
    if not states:
        empty_ch = {ch: _empty_channel_accum(ch) for ch in REDUCTION_CHANNELS}
        return CrucibleReductionState(SCHEMA_VERSION, "cz-ln-2026.04", 0, 0, (), empty_ch, _compute_state_digest("cz-ln-2026.04", 0, (), empty_ch))

    recipe_versions = {s.recipe_version for s in states if s.frame_count > 0}
    if len(recipe_versions) > 1:
        raise ValueError(f"Cannot merge reduction states across mixed recipes: {sorted(recipe_versions)}")
    resolved_recipe = next(iter(recipe_versions)) if recipe_versions else states[0].recipe_version
    merged_ch = {ch: _empty_channel_accum(ch) for ch in REDUCTION_CHANNELS}
    total_frames = total_padded = 0
    furnace_set: set[str] = set()
    for state in states:
        total_frames += state.frame_count
        total_padded += state.padded_ignored
        furnace_set.update(state.furnace_ids)
        for ch in REDUCTION_CHANNELS:
            merged_ch[ch] = merge_channel_accum(merged_ch[ch], state.channels[ch])

    furnace_ids = tuple(sorted(furnace_set))
    digest = _compute_state_digest(resolved_recipe, total_frames, furnace_ids, merged_ch)
    return CrucibleReductionState(SCHEMA_VERSION, resolved_recipe, total_frames, total_padded, furnace_ids, merged_ch, digest)


def reduce_sharded_frames(
    shards: Iterable[Sequence[FurnaceFrame]],
    recipe_version: str | None = None,
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
) -> CrucibleReductionState:
    return merge_reduction_states([reduce_frames(sh, recipe_version=recipe_version, sentinels=sentinels) for sh in shards if len(sh) > 0])


def reduce_series_anchor_variance(values: Sequence[float]) -> tuple[float, float, float]:
    """Compute exact (sum, mean, population_variance) immune to large-offset cancellation."""
    summary = _accumulate_channel_values("series", values, ()).to_summary()
    return summary.sum_value, summary.mean, summary.variance
