"""Telemetry ingestion, half-open window clipping, slot masking, and micro-batch splitting."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

from niobate_pull_bal.boule_feed.contracts import VALID_STAGES, FurnaceFrame, IngestReport, MicroBatchSlice, StageWindow


def load_recipe_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the Czochralski crystal pulling recipe configuration from JSON."""
    target = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "cz_recipe.json"
    return json.loads(target.read_text(encoding="utf-8"))


def build_stage_windows(stage_windows_cfg: dict[str, Sequence[int]]) -> dict[str, StageWindow]:
    """Construct validated half-open StageWindow objects keyed by growth stage."""
    windows: dict[str, StageWindow] = {}
    for stage_name, bounds in stage_windows_cfg.items():
        if len(bounds) != 2:
            raise ValueError(f"Stage window {stage_name} requires [start_ms, end_ms]")
        windows[stage_name] = StageWindow(stage=stage_name, start_ms=int(bounds[0]), end_ms=int(bounds[1]))
    return windows


def parse_furnace_frames(
    raw_items: Iterable[dict[str, Any] | FurnaceFrame],
    default_recipe: str = "cz-ln-2026.04",
) -> list[FurnaceFrame]:
    """Convert raw dictionary records or existing frames into typed FurnaceFrame instances."""
    return [item if isinstance(item, FurnaceFrame) else FurnaceFrame.from_dict(item, default_recipe) for item in raw_items]


def _is_structurally_valid(frame: FurnaceFrame) -> bool:
    return (
        bool(frame.furnace_id)
        and bool(frame.boule_lot)
        and frame.growth_stage in VALID_STAGES
        and frame.sample_seq >= 0
        and frame.ts_ms >= 0
        and frame.meniscus_osc_mm >= 0.0
        and math.isfinite(frame.meniscus_osc_mm)
        and math.isfinite(frame.target_pull_delta)
        and math.isfinite(frame.target_convexity_mm)
    )


def ingest_and_clip(
    frames: Iterable[FurnaceFrame],
    window: StageWindow | None = None,
    stage_windows: dict[str, StageWindow] | None = None,
) -> IngestReport:
    """Validate, strip padding slots, clip half-open stage windows, and deduplicate canonically."""
    padded_dropped = out_of_window_dropped = invalid_dropped = 0
    candidates: list[FurnaceFrame] = []

    for frame in frames:
        if not frame.is_active_slot():
            padded_dropped += 1
            continue
        if not _is_structurally_valid(frame):
            invalid_dropped += 1
            continue
        if window is not None and not window.contains(frame.ts_ms):
            out_of_window_dropped += 1
            continue
        if stage_windows is not None and frame.growth_stage in stage_windows and not stage_windows[frame.growth_stage].contains(frame.ts_ms):
            out_of_window_dropped += 1
            continue
        candidates.append(frame)

    candidates.sort(key=lambda item: item.canonical_key())
    dedup_map: dict[tuple[str, str, int], FurnaceFrame] = {}
    duplicates_dropped = 0
    for frame in candidates:
        key = frame.dedup_key()
        if key in dedup_map:
            duplicates_dropped += 1
            if frame.canonical_key() > dedup_map[key].canonical_key():
                dedup_map[key] = frame
        else:
            dedup_map[key] = frame

    accepted = tuple(sorted(dedup_map.values(), key=lambda item: item.canonical_key()))
    stage_counts: dict[str, int] = {}
    for frame in accepted:
        stage_counts[frame.growth_stage] = stage_counts.get(frame.growth_stage, 0) + 1
    return IngestReport(accepted, padded_dropped, out_of_window_dropped, duplicates_dropped, invalid_dropped, stage_counts)


def split_into_microbatches(
    frames: Sequence[FurnaceFrame],
    chunk_size: int,
    preserve_order: bool = False,
) -> list[MicroBatchSlice]:
    """Split active frames into deterministic micro-batch slices of size chunk_size."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    active = [f for f in frames if f.is_active_slot()]
    padded_count = len(frames) - len(active)
    ordered = list(active) if preserve_order else sorted(active, key=lambda item: item.canonical_key())
    slices: list[MicroBatchSlice] = []
    for idx in range(0, len(ordered), chunk_size):
        chunk = tuple(ordered[idx : idx + chunk_size])
        furnaces = sorted({f.furnace_id for f in chunk})
        scope = furnaces[0] if len(furnaces) == 1 else f"multi-{len(furnaces)}"
        slices.append(MicroBatchSlice(f"mb-{idx // chunk_size:04d}", scope, chunk, padded_count if idx == 0 else 0))
    return slices


def partition_by_furnace_shard(frames: Sequence[FurnaceFrame]) -> dict[str, tuple[FurnaceFrame, ...]]:
    """Partition active frames by furnace_id with canonical ordering inside each shard."""
    buckets: dict[str, list[FurnaceFrame]] = {}
    for frame in frames:
        if frame.is_active_slot():
            buckets.setdefault(frame.furnace_id, []).append(frame)
    return {fid: tuple(sorted(items, key=lambda item: item.canonical_key())) for fid, items in sorted(buckets.items())}


def synthesize_furnace_stream(
    boules: int = 60,
    seed: int = 1403,
    recipe_version: str = "cz-ln-2026.04",
    include_shoulder_tail: bool = True,
    pad_every: int = 0,
    furnace_count: int = 4,
) -> list[FurnaceFrame]:
    """Generate deterministic Czochralski LiNbO3 pulling frames across multiple furnaces."""
    rng = random.Random(seed)
    schedule = (
        ("seeding", 200_000, 3_400_000, 26.0, 22.0, 14.0, 1.8, 3.2),
        ("necking", 3_800_000, 7_000_000, 31.0, 26.5, 16.5, 2.9, 3.5),
        ("shoulder", 7_500_000, 14_100_000, 52.0, 46.0, 13.0, 1.9, 4.1),
        ("body", 14_800_000, 42_600_000, 34.0, 28.0, 12.2, 2.45, 3.9),
        ("tailing", 43_500_000, 49_900_000, 29.5, 25.0, 11.4, 2.1, 3.3),
    )
    frames: list[FurnaceFrame] = []
    for idx in range(boules):
        fid = f"CZ-{(idx % furnace_count) + 1:02d}"
        lot = f"LN2604-B{(idx // furnace_count) % 6 + 1:02d}"
        stage, t_lo, t_hi, b_rg, b_ag, b_rpm, b_pull, b_men = schedule[idx % len(schedule)]
        ts_ms = t_lo + ((idx * 17_321) % (t_hi - t_lo))
        rg = (59.5 + rng.uniform(0.0, 5.5)) if (include_shoulder_tail and stage == "shoulder" and idx % 3 == 0) else (b_rg + rng.uniform(-3.5, 4.2))
        ag = (52.0 + rng.uniform(0.0, 6.0)) if (include_shoulder_tail and stage == "shoulder" and idx % 3 == 0) else (b_ag + rng.uniform(-2.8, 3.6))
        rpm, pull, men = b_rpm + rng.uniform(-1.1, 1.1), b_pull + rng.uniform(-0.25, 0.25), b_men + rng.uniform(-0.35, 0.35)
        t_pull = round(0.018 * (rg - 34.0) - 0.014 * (ag - 28.0) + 0.04 * (men - 3.8), 6)
        t_conv = round(1.35 + 0.021 * (rg - 34.0) - 0.016 * (rpm - 12.2) + 0.09 * (pull - 2.45), 6)
        frames.append(FurnaceFrame(
            fid, lot, stage, idx + 1, ts_ms, round(1255.0 + rng.uniform(-4.5, 4.5), 4),
            round(rg, 4), round(ag, 4), round(rpm, 4), round(pull, 4), round(men, 4),
            round(abs(rng.gauss(0.14, 0.06)), 4), t_pull, t_conv, 1, False, recipe_version,
        ))
        if pad_every > 0 and (idx + 1) % pad_every == 0:
            frames.append(FurnaceFrame(fid, lot, stage, 100_000 + idx, ts_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, True, recipe_version))
    return frames
