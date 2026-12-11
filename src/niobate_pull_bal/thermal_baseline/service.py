"""Deterministic thermal baseline derivation and robust drift adjudication."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

from niobate_pull_bal.boule_feed.contracts import FEATURE_CHANNELS
from niobate_pull_bal.crucible_sum.contracts import FIXED_SCALE, ChannelReductionAccum, CrucibleReductionState
from niobate_pull_bal.crucible_sum.service import merge_channel_accum
from niobate_pull_bal.melt_zscore.contracts import DEFAULT_MISSING_SENTINELS, ChannelStats, ThermalScalerProfile
from niobate_pull_bal.thermal_baseline.contracts import (
    BASELINE_SCHEMA_VERSION,
    DECISION_ADOPTED,
    DECISION_HELD,
    DECISION_REUSED,
    DECISION_SEED,
    BaselineAdjudicationConfig,
    BaselineDecision,
    BaselineDriftState,
    StoredBaseline,
)

_CONSTANT_STD_FLOOR = 1e-300


def accum_from_dict(payload: dict[str, object]) -> ChannelReductionAccum:
    """Rebuild a ChannelReductionAccum from its serialized dictionary form."""
    return ChannelReductionAccum(
        str(payload["channel"]), int(payload["count"]), int(payload["missing_count"]),  # type: ignore[arg-type]
        int(payload["anchor_q"]), int(payload["sum_shifted_q"]), int(payload["sum_sq_shifted_q2"]),  # type: ignore[arg-type]
        int(payload["min_q"]), int(payload["max_q"]),  # type: ignore[arg-type]
    )


def merge_evidence(
    left: dict[str, ChannelReductionAccum],
    right: dict[str, ChannelReductionAccum],
) -> dict[str, ChannelReductionAccum]:
    """Associatively merge per-channel drift evidence accumulators."""
    merged = dict(left)
    for channel, accum in right.items():
        merged[channel] = merge_channel_accum(merged[channel], accum) if channel in merged else accum
    return merged


def derive_profile(
    recipe_version: str,
    evidence: dict[str, ChannelReductionAccum],
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
    fitted_frames: int = 0,
    fallback: ThermalScalerProfile | None = None,
) -> ThermalScalerProfile:
    """Derive a deterministic scaler profile from exact integer evidence accumulators.

    Channel mean/std are computed from the fixed-point anchor-shifted sums, so the
    resulting baseline is identical regardless of how readings were split or ordered.
    Channels without evidence fall back to the previous baseline stats when given.
    """
    stats: dict[str, ChannelStats] = {}
    for channel in FEATURE_CHANNELS:
        accum = evidence.get(channel)
        if accum is None or accum.count == 0:
            if fallback is not None:
                stats[channel] = fallback.stats[channel]
            else:
                missing = accum.missing_count if accum is not None else 0
                stats[channel] = ChannelStats(channel, 0, missing, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
            continue
        mean = accum.total_q / (accum.count * FIXED_SCALE)
        variance = accum.variance_float()
        std = math.sqrt(variance) if variance > 0.0 else 0.0
        constant = std <= _CONSTANT_STD_FLOOR
        stats[channel] = ChannelStats(
            channel, accum.count, accum.missing_count, mean, std,
            0.0, 0.0 if constant else 1.0, mean, std, constant,
        )
    return ThermalScalerProfile(recipe_version, FEATURE_CHANNELS, stats, tuple(float(s) for s in sentinels), fitted_frames)


def baseline_id_for(recipe_version: str, generation: int, profile: ThermalScalerProfile) -> str:
    """Compute a deterministic, content-addressed baseline identifier."""
    payload = {
        "schema": BASELINE_SCHEMA_VERSION,
        "recipe": recipe_version,
        "generation": generation,
        "stats": {
            ch: [profile.stats[ch].mean, profile.stats[ch].std, profile.stats[ch].valid_count]
            for ch in sorted(profile.stats)
        },
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return f"tb-{recipe_version}-g{generation:03d}-{digest[:12]}"


def _evidence_frames(evidence: dict[str, ChannelReductionAccum]) -> int:
    return max((acc.count for acc in evidence.values()), default=0)


def adjudicate_baseline(
    recipe_version: str,
    active: StoredBaseline | None,
    batch_reduction: CrucibleReductionState,
    furnace_reductions: dict[str, CrucibleReductionState],
    drift_state: BaselineDriftState | None,
    config: BaselineAdjudicationConfig,
    created_at_ms: int = 0,
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
) -> BaselineDecision:
    """Adjudicate the thermal baseline for one batch of readings.

    Pure deterministic function: the same batch reduction, active baseline, and drift
    state always yield the same decision, so replays and split submissions agree.
    """
    state = drift_state or BaselineDriftState(recipe_version)
    batch_evidence = {ch: batch_reduction.channels[ch] for ch in FEATURE_CHANNELS}

    if active is None:
        profile = derive_profile(recipe_version, batch_evidence, sentinels, batch_reduction.frame_count)
        baseline = StoredBaseline(
            baseline_id_for(recipe_version, 1, profile), recipe_version, 1,
            profile, batch_evidence, DECISION_SEED, 0, created_at_ms,
        )
        report = {"channels": {}, "streak": 0, "note": "no active baseline for recipe; seeded from batch reduction"}
        return BaselineDecision(DECISION_SEED, baseline, report, BaselineDriftState(recipe_version))

    base_stats = active.profile.stats
    channels_report: dict[str, object] = {}
    any_confirmed = False
    for channel in FEATURE_CHANNELS:
        stat = base_stats[channel]
        if stat.constant_channel or stat.std <= _CONSTANT_STD_FLOOR:
            channels_report[channel] = {"status": "skipped_constant_baseline"}
            continue
        drifted: list[dict[str, object]] = []
        checked = 0
        for furnace_id, furnace_red in sorted(furnace_reductions.items()):
            accum = furnace_red.channels[channel]
            if accum.count < config.min_furnace_samples:
                continue
            checked += 1
            furnace_mean = accum.total_q / (accum.count * FIXED_SCALE)
            z_shift = (furnace_mean - stat.mean) / stat.std
            if abs(z_shift) >= config.drift_z_threshold:
                drifted.append({
                    "furnace_id": furnace_id,
                    "z_shift": round(z_shift, 6),
                    "direction": "up" if z_shift > 0.0 else "down",
                })
        quorum_required = max(config.furnace_quorum, math.ceil(config.furnace_quorum_ratio * checked)) if checked else config.furnace_quorum
        directions = {str(item["direction"]) for item in drifted}
        confirmed = len(drifted) >= quorum_required and len(directions) == 1
        any_confirmed = any_confirmed or confirmed
        channels_report[channel] = {
            "checked_furnaces": checked,
            "quorum_required": quorum_required,
            "drifted_furnaces": drifted,
            "confirmed": confirmed,
        }

    if not any_confirmed:
        report = {"channels": channels_report, "streak": 0}
        return BaselineDecision(DECISION_REUSED, active, report, BaselineDriftState(recipe_version))

    streak = state.streak + 1
    pending = merge_evidence(state.pending_evidence, batch_evidence)
    if streak < config.persistence_commits:
        report = {"channels": channels_report, "streak": streak, "persistence_required": config.persistence_commits}
        return BaselineDecision(DECISION_HELD, active, report, BaselineDriftState(recipe_version, streak, pending))

    generation = active.generation + 1
    profile = derive_profile(recipe_version, pending, sentinels, _evidence_frames(pending), fallback=active.profile)
    baseline = StoredBaseline(
        baseline_id_for(recipe_version, generation, profile), recipe_version, generation,
        profile, pending, DECISION_ADOPTED, 0, created_at_ms,
    )
    report = {"channels": channels_report, "streak": streak, "persistence_required": config.persistence_commits}
    return BaselineDecision(DECISION_ADOPTED, baseline, report, BaselineDriftState(recipe_version))


def stored_baseline_from_row(row: dict[str, object]) -> StoredBaseline:
    """Rebuild a StoredBaseline from a journal baseline row."""
    return StoredBaseline(
        baseline_id=str(row["baseline_id"]),
        recipe_version=str(row["recipe_version"]),
        generation=int(row["generation"]),  # type: ignore[arg-type]
        profile=ThermalScalerProfile.from_dict(row["profile"]),  # type: ignore[arg-type]
        evidence={str(ch): accum_from_dict(acc) for ch, acc in dict(row["evidence"]).items()},  # type: ignore[arg-type]
        source=str(row["source"]),
        adopted_occ=int(row["adopted_occ"]),  # type: ignore[arg-type]
        created_at_ms=int(row["created_at_ms"]),  # type: ignore[arg-type]
    )
