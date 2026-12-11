"""Five-state permutation verification, residual reconciliation, and O(N) scaling benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame
from niobate_pull_bal.boule_feed.service import ingest_and_clip, partition_by_furnace_shard, split_into_microbatches, synthesize_furnace_stream
from niobate_pull_bal.crucible_sum.service import merge_reduction_states, reduce_frames, reduce_sharded_frames
from niobate_pull_bal.facet_verify.contracts import BenchmarkReport, ExecutionModeSnapshot, ReconciliationLedger, ResidualReconciliation
from niobate_pull_bal.melt_zscore.contracts import ThermalScalerProfile
from niobate_pull_bal.melt_zscore.service import fit_thermal_scaler, transform_frames
from niobate_pull_bal.meniscus_veto.contracts import ThermalEnvelope, VetoVerdict
from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto, load_thermal_envelope
from niobate_pull_bal.pull_update.contracts import PullModelState, RidgeHyperparams
from niobate_pull_bal.pull_update.service import MicroBatchGradientAccumulator, initial_model_state, merge_accumulators, predict_sample


def _max_state_diff(a: PullModelState, b: PullModelState) -> float:
    diffs = [
        abs(a.pull_bias - b.pull_bias), abs(a.convexity_bias - b.convexity_bias),
        *(abs(x - y) for x, y in zip(a.pull_weights, b.pull_weights)),
        *(abs(x - y) for x, y in zip(a.convexity_weights, b.convexity_weights)),
    ]
    return max(diffs) if diffs else 0.0


def reconcile_convexity_residuals(
    pre_state: PullModelState,
    post_state: PullModelState,
    verdicts: Sequence[VetoVerdict],
) -> ResidualReconciliation:
    """Compute pre- and post-update interface convexity and pull-rate residual reconciliation."""
    active = [v for v in verdicts if v.effective_weight > 0.0 and v.sample.frame.is_active_slot()]
    if not active:
        return ResidualReconciliation(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    w_sum = pre_c_sq = post_c_sq = pre_c_abs = post_c_abs = pre_p_sq = post_p_sq = 0.0
    stage_sq: dict[str, float] = {}
    stage_w: dict[str, float] = {}
    for verdict in sorted(active, key=lambda v: v.sample.frame.canonical_key()):
        w, frame = verdict.effective_weight, verdict.sample.frame
        pre_p, pre_c = predict_sample(pre_state, verdict.sample)
        post_p, post_c = predict_sample(post_state, verdict.sample)
        e_pre_c, e_post_c = pre_c - frame.target_convexity_mm, post_c - frame.target_convexity_mm
        e_pre_p, e_post_p = pre_p - frame.target_pull_delta, post_p - frame.target_pull_delta
        w_sum += w
        pre_c_sq += w * e_pre_c * e_pre_c
        post_c_sq += w * e_post_c * e_post_c
        pre_c_abs += w * abs(e_pre_c)
        post_c_abs += w * abs(e_post_c)
        pre_p_sq += w * e_pre_p * e_pre_p
        post_p_sq += w * e_post_p * e_post_p
        st = frame.growth_stage
        stage_sq[st] = stage_sq.get(st, 0.0) + w * e_post_c * e_post_c
        stage_w[st] = stage_w.get(st, 0.0) + w

    pre_c_rmse, post_c_rmse = math.sqrt(pre_c_sq / w_sum), math.sqrt(post_c_sq / w_sum)
    stage_rmse = {st: math.sqrt(stage_sq[st] / stage_w[st]) for st in sorted(stage_sq) if stage_w[st] > 0.0}
    return ResidualReconciliation(
        len(active), pre_c_rmse, post_c_rmse, post_c_rmse - pre_c_rmse,
        pre_c_abs / w_sum, post_c_abs / w_sum, math.sqrt(pre_p_sq / w_sum), math.sqrt(post_p_sq / w_sum), stage_rmse,
    )


def _execute_mode(
    mode: str,
    groups: Sequence[Sequence[FurnaceFrame]],
    base_state: PullModelState,
    hyperparams: RidgeHyperparams,
    envelope: ThermalEnvelope,
    profile_frames: Sequence[FurnaceFrame],
    profile: "ThermalScalerProfile | None" = None,
) -> tuple[ExecutionModeSnapshot, list[VetoVerdict]]:
    scaler = profile if profile is not None else fit_thermal_scaler(profile_frames, recipe_version=base_state.recipe_version)
    red_states, accumulators, collected = [], [], []
    for group in groups:
        if not group:
            continue
        red_states.append(reduce_frames(group, recipe_version=base_state.recipe_version))
        veto_summary = evaluate_batch_veto(transform_frames(group, scaler), envelope)
        acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
        acc.accumulate_verdicts(veto_summary.verdicts)
        accumulators.append(acc)
        collected.extend(veto_summary.verdicts)

    merged_red = merge_reduction_states(red_states)
    step = merge_accumulators(accumulators).apply_step() if accumulators else MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams).apply_step()
    rad = merged_red.channels["radial_grad_k_cm"].to_summary()
    snap = ExecutionModeSnapshot(
        mode, merged_red.canonical_digest, merged_red.frame_count, step.effective_weight_sum,
        step.updated_state, step.pre_convexity_rmse, step.post_convexity_rmse,
        step.pre_pull_rmse, step.post_pull_rmse, rad.mean, rad.variance,
    )
    return snap, collected


def verify_five_state_equivalence(
    frames: Sequence[FurnaceFrame],
    base_state: PullModelState,
    hyperparams: RidgeHyperparams,
    envelope: ThermalEnvelope,
    chunk_size: int = 12,
    shuffle_seed: int = 1403,
    profile: "ThermalScalerProfile | None" = None,
) -> ReconciliationLedger:
    """Verify bit-exact equivalence across single, micro-batch, full, shuffled, and sharded runs.

    When ``profile`` is given (e.g. the system-adjudicated thermal baseline), all five
    execution modes scale with that profile instead of refitting a per-call scaler.
    """
    clean = list(ingest_and_clip(frames).accepted)
    shuffled = list(clean)
    random.Random(shuffle_seed).shuffle(shuffled)
    mode_inputs = (
        ("single_stream", [[f] for f in clean]),
        ("micro_batch", [s.frames for s in split_into_microbatches(clean, max(1, chunk_size))]),
        ("full_batch", [clean] if clean else []),
        ("shuffled", [s.frames for s in split_into_microbatches(shuffled, max(1, chunk_size), preserve_order=True)]),
        ("furnace_sharded", list(partition_by_furnace_shard(clean).values())),
    )

    snapshots: dict[str, ExecutionModeSnapshot] = {}
    full_verdicts: list[VetoVerdict] = []
    for name, groups in mode_inputs:
        snap, verdicts = _execute_mode(name, groups, base_state, hyperparams, envelope, clean, profile=profile)
        snapshots[name] = snap
        if name == "full_batch":
            full_verdicts = verdicts

    ref = snapshots["full_batch"]
    all_digests = all(s.reduction_digest == ref.reduction_digest for s in snapshots.values())
    max_w = max(_max_state_diff(ref.updated_state, s.updated_state) for s in snapshots.values())
    max_sum = max(max(abs(ref.radial_mean - s.radial_mean), abs(ref.radial_variance - s.radial_variance)) for s in snapshots.values())
    max_res = max(max(abs(ref.post_convexity_rmse - s.post_convexity_rmse), abs(ref.post_pull_rmse - s.post_pull_rmse)) for s in snapshots.values())
    all_eq = all_digests and max_w <= 1e-12 and max_sum <= 1e-12 and max_res <= 1e-12
    return ReconciliationLedger(snapshots, all_digests, max_w, max_sum, max_res, all_eq, reconcile_convexity_residuals(base_state, ref.updated_state, full_verdicts))


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals)) - 1)))]


def run_scaling_benchmark(boules: int = 600, chunk_size: int = 48, seed: int = 1403) -> BenchmarkReport:
    """Measure O(N) throughput, P50/P95 micro-batch latency, and tracemalloc peak memory."""
    frames = synthesize_furnace_stream(boules=boules, seed=seed, include_shoulder_tail=True, pad_every=20)
    envelope, base_state, hyperparams = load_thermal_envelope(), initial_model_state(), RidgeHyperparams()

    tracemalloc.start()
    t0 = time.perf_counter()
    clean = list(ingest_and_clip(frames).accepted)
    scaler = fit_thermal_scaler(clean, recipe_version=base_state.recipe_version)
    slices = split_into_microbatches(clean, chunk_size=max(1, chunk_size))
    slice_latencies_ms, partial_reds, accumulators = [], [], []
    for sl in slices:
        s0 = time.perf_counter()
        partial_reds.append(reduce_frames(sl.frames, recipe_version=base_state.recipe_version))
        vetoed = evaluate_batch_veto(transform_frames(sl.frames, scaler), envelope)
        acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
        acc.accumulate_verdicts(vetoed.verdicts)
        accumulators.append(acc)
        slice_latencies_ms.append((time.perf_counter() - s0) * 1000.0)
    merged_red = merge_reduction_states(partial_reds)
    if accumulators:
        merge_accumulators(accumulators).apply_step()
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ledger = verify_five_state_equivalence(clean[: min(len(clean), 64)], base_state, hyperparams, envelope, max(1, min(chunk_size, 16)), seed)
    shard_direct = reduce_sharded_frames(partition_by_furnace_shard(clean).values())
    slice_latencies_ms.sort()
    return BenchmarkReport(
        len(clean), chunk_size, len(slices), elapsed_s * 1000.0, len(clean) / elapsed_s,
        _percentile(slice_latencies_ms, 0.50), _percentile(slice_latencies_ms, 0.95),
        peak_bytes / 1024.0, ledger.all_equivalent and shard_direct.canonical_digest == merged_red.canonical_digest,
        merged_red.canonical_digest,
    )
