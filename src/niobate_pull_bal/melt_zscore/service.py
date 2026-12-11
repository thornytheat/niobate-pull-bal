"""Versioned thermal scaling with sentinel isolation, extreme-scale safety, and zero-variance guard."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from niobate_pull_bal.boule_feed.contracts import FEATURE_CHANNELS, FurnaceFrame
from niobate_pull_bal.melt_zscore.contracts import (
    DEFAULT_MISSING_SENTINELS, ChannelStats, ScaledThermalSample, ScalerVersionMismatchError, ThermalScalerProfile,
)


def is_missing_reading(value: float | None, sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS) -> bool:
    """Return True if a sensor reading is None, non-finite, or matches a configured missing sentinel."""
    if value is None:
        return True
    fval = float(value)
    if not math.isfinite(fval):
        return True
    return any(abs(fval - s) <= max(1e-9, abs(s) * 1e-12) for s in sentinels)


def _scale_safe_channel_stats(
    channel: str,
    raw_values: Sequence[float | None],
    sentinels: Sequence[float],
) -> ChannelStats:
    """Compute overflow/underflow-safe mean and std in dimensionless range coordinates."""
    valid_vals = [float(item) for item in raw_values if not is_missing_reading(item, sentinels)]  # type: ignore[arg-type]
    missing_count = len(raw_values) - len(valid_vals)
    valid_count = len(valid_vals)
    if valid_count == 0:
        return ChannelStats(channel, 0, missing_count, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)

    valid_vals.sort()
    low, high = valid_vals[0], valid_vals[-1]
    span = high - low

    if not math.isfinite(span):
        scale = max(abs(low * 0.5), abs(high * 0.5))
        unit_vals = [v / scale for v in valid_vals]
        u_mean = math.fsum(unit_vals) / valid_count
        u_std = math.sqrt(max(0.0, math.fsum((u - u_mean) ** 2 for u in unit_vals) / valid_count))
        const_flag = u_std <= 1e-15
        return ChannelStats(channel, valid_count, missing_count, 0.0, scale, u_mean, 0.0 if const_flag else u_std, u_mean * scale, 0.0 if const_flag else u_std * scale, const_flag)

    if span <= 0.0:
        return ChannelStats(channel, valid_count, missing_count, low, 0.0, 0.0, 0.0, low, 0.0, True)

    # Map valid readings into [0.0, 1.0] so squaring never overflows (1e120) or underflows (1e-120).
    norm_vals = [(v - low) / span for v in valid_vals]
    norm_mean = math.fsum(norm_vals) / valid_count
    norm_std = math.sqrt(max(0.0, math.fsum((u - norm_mean) ** 2 for u in norm_vals) / valid_count))
    if norm_std <= 1e-15 or not math.isfinite(norm_std):
        return ChannelStats(channel, valid_count, missing_count, low, span, norm_mean, 0.0, low + norm_mean * span, 0.0, True)
    return ChannelStats(channel, valid_count, missing_count, low, span, norm_mean, norm_std, low + norm_mean * span, norm_std * span, False)


def fit_thermal_scaler(
    frames: Iterable[FurnaceFrame],
    recipe_version: str,
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
) -> ThermalScalerProfile:
    """Fit a recipe-locked five-channel scaler on active frames while ignoring padding and sentinels."""
    active_frames: list[FurnaceFrame] = []
    for frame in frames:
        if not frame.is_active_slot():
            continue
        if frame.recipe_version != recipe_version:
            raise ScalerVersionMismatchError(f"Cannot fit scaler for {recipe_version} with {frame.recipe_version}")
        active_frames.append(frame)

    active_frames.sort(key=lambda item: item.canonical_key())
    columns: list[list[float | None]] = [[] for _ in FEATURE_CHANNELS]
    for frame in active_frames:
        for idx, value in enumerate(frame.raw_feature_vector()):
            columns[idx].append(value)

    stats = {ch: _scale_safe_channel_stats(ch, columns[idx], sentinels) for idx, ch in enumerate(FEATURE_CHANNELS)}
    return ThermalScalerProfile(recipe_version, FEATURE_CHANNELS, stats, tuple(float(s) for s in sentinels), len(active_frames))


def _scale_single_value(value: float | None, stat: ChannelStats, sentinels: Sequence[float]) -> tuple[float, int]:
    if is_missing_reading(value, sentinels):
        return 0.0, 0
    if stat.constant_channel or stat.normalized_std <= 0.0 or stat.span <= 0.0:
        return 0.0, 1
    fval = float(value)  # type: ignore[arg-type]
    delta = fval - stat.anchor
    u_val = (delta / stat.span) if math.isfinite(delta) else ((fval / stat.span) - (stat.anchor / stat.span))
    z_score = (u_val - stat.normalized_mean) / stat.normalized_std
    return (z_score, 1) if math.isfinite(z_score) else (0.0, 0)


def transform_frame(frame: FurnaceFrame, profile: ThermalScalerProfile, clip_z: float | None = None) -> ScaledThermalSample:
    """Transform a single active frame with strict recipe version enforcement and sentinel masking."""
    if frame.recipe_version != profile.recipe_version:
        raise ScalerVersionMismatchError(f"Frame recipe {frame.recipe_version} != scaler {profile.recipe_version}")
    z_list: list[float] = []
    mask_list: list[int] = []
    for channel, value in zip(profile.channels, frame.raw_feature_vector()):
        z_val, valid_bit = _scale_single_value(value, profile.stats[channel], profile.sentinels)
        if clip_z is not None and valid_bit == 1:
            z_val = max(-clip_z, min(clip_z, z_val))
        z_list.append(z_val)
        mask_list.append(valid_bit)
    ratio = sum(mask_list) / len(mask_list) if mask_list else 0.0
    return ScaledThermalSample(frame, tuple(z_list), tuple(mask_list), ratio, profile.recipe_version)


def transform_frames(
    frames: Iterable[FurnaceFrame],
    profile: ThermalScalerProfile,
    clip_z: float | None = None,
) -> list[ScaledThermalSample]:
    """Transform a sequence of frames, automatically skipping padded slots."""
    return [transform_frame(frame, profile, clip_z=clip_z) for frame in frames if frame.is_active_slot()]


def audit_scaler_profile(profile: ThermalScalerProfile) -> dict[str, object]:
    """Summarize per-channel missing rates, dynamic scale magnitudes, and constant channels."""
    constant_channels: list[str] = []
    missing_rates: dict[str, float] = {}
    scale_orders: dict[str, float] = {}
    for name in profile.channels:
        st = profile.stats[name]
        total = st.valid_count + st.missing_count
        missing_rates[name] = round(st.missing_count / total, 6) if total > 0 else 0.0
        if st.constant_channel:
            constant_channels.append(name)
        scale_orders[name] = round(math.log10(st.span), 3) if st.span > 0.0 and math.isfinite(st.span) else 0.0
    return {
        "recipe_version": profile.recipe_version,
        "fitted_frames": profile.fitted_frames,
        "constant_channels": constant_channels,
        "missing_rates": missing_rates,
        "span_log10": scale_orders,
    }

