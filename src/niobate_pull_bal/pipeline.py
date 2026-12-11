"""End-to-end orchestration pipeline for lithium niobate thermal reduction and model updates."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Sequence

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame, StageWindow
from niobate_pull_bal.boule_feed.service import (
    build_stage_windows, ingest_and_clip, load_recipe_config, parse_furnace_frames,
    partition_by_furnace_shard, split_into_microbatches, synthesize_furnace_stream,
)
from niobate_pull_bal.crucible_sum.service import merge_reduction_states, reduce_frames
from niobate_pull_bal.crystal_journal.service import CrystalJournalStore
from niobate_pull_bal.facet_verify.service import reconcile_convexity_residuals, verify_five_state_equivalence
from niobate_pull_bal.melt_zscore.contracts import ThermalScalerProfile
from niobate_pull_bal.melt_zscore.service import transform_frames
from niobate_pull_bal.meniscus_veto.service import evaluate_batch_veto, load_thermal_envelope
from niobate_pull_bal.pull_update.contracts import (
    PullModelDelta, PullModelState, RecipeVersionLockError, RidgeHyperparams,
)
from niobate_pull_bal.pull_update.service import MicroBatchGradientAccumulator, apply_weight_delta, merge_accumulators
from niobate_pull_bal.thermal_baseline.contracts import (
    DECISION_ADOPTED, DECISION_SEED, BaselineAdjudicationConfig, BaselineDecision, BaselineDriftState,
)
from niobate_pull_bal.thermal_baseline.service import adjudicate_baseline, stored_baseline_from_row


class NiobatePullPipeline:
    """Stateful coordinator linking telemetry ingestion, deterministic reduction, ridge stepping, and WAL journal."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        recipe_config_path: str | Path | None = None,
        envelope_config_path: str | Path | None = None,
    ) -> None:
        self.recipe_cfg = load_recipe_config(recipe_config_path)
        self.envelope = load_thermal_envelope(envelope_config_path)
        self.stage_windows = build_stage_windows(self.recipe_cfg["stage_windows_ms"])
        default_recipe = str(self.recipe_cfg["recipe_version"])
        default_hp = RidgeHyperparams.from_dict(self.recipe_cfg["ridge_hyperparams"])
        self.sentinels = tuple(float(s) for s in self.recipe_cfg.get("missing_sentinels", (-9999.0, -999.0)))
        self.baseline_cfg = BaselineAdjudicationConfig.from_dict(self.recipe_cfg.get("baseline_adjudication", {}))
        self.journal = CrystalJournalStore(db_path=db_path, default_recipe=default_recipe, default_hyperparams=default_hp)

    def close(self) -> None:
        self.journal.close()

    def health_status(self) -> dict[str, Any]:
        ckpt, rule = self.journal.get_checkpoint(), self.journal.get_active_rule()
        return {
            "status": "ok", "service": "niobate_pull_bal", "active_recipe": rule.recipe_version,
            "occ_version": ckpt.occ_version, "journal_mode": self.journal.journal_mode(),
        }

    def publish_rule(
        self,
        recipe_version: str,
        l2_lambda: float = 0.08,
        learning_rate: float = 0.12,
        max_grad_norm: float = 4.5,
        reset_weights: bool = False,
    ) -> dict[str, Any]:
        rule, ckpt = self.journal.publish_rule(
            recipe_version, RidgeHyperparams(l2_lambda, learning_rate, max_grad_norm), reset_weights=reset_weights,
        )
        restored = self.journal.restore_baseline_for_recipe(recipe_version, ckpt.occ_version)
        return {
            "recipe_version": rule.recipe_version, "hyperparams": rule.hyperparams.to_dict(),
            "occ_version": ckpt.occ_version, "rollover_count": ckpt.state.rollover_count, "accumulator_reset": True,
            "baseline_restored": restored is not None,
            "active_baseline": (
                {"baseline_id": restored["baseline_id"], "generation": restored["generation"], "source": restored["source"]}
                if restored is not None else None
            ),
        }

    # ------------------------------------------------------------------
    # Thermal baseline adjudication (系统裁定热场基准)
    # ------------------------------------------------------------------

    def _adjudicate(
        self,
        recipe_version: str,
        clean_frames: Sequence[FurnaceFrame],
        reduction: Any,
    ) -> tuple[BaselineDecision, list[dict[str, Any]]]:
        """Adjudicate the thermal baseline for one batch and build transactional journal ops."""
        active_row = self.journal.get_active_baseline_row(recipe_version)
        active = stored_baseline_from_row(active_row) if active_row is not None else None
        drift_payload = self.journal.get_drift_state_row(recipe_version)
        drift_state = BaselineDriftState.from_dict(drift_payload) if drift_payload is not None else None
        furnace_reductions = {
            furnace_id: reduce_frames(list(group), recipe_version, sentinels=self.sentinels)
            for furnace_id, group in partition_by_furnace_shard(list(clean_frames)).items()
        }
        decision = adjudicate_baseline(
            recipe_version, active, reduction, furnace_reductions, drift_state,
            self.baseline_cfg, sentinels=self.sentinels,
        )
        ops: list[dict[str, Any]] = []
        if decision.decision in (DECISION_SEED, DECISION_ADOPTED):
            ops.append({
                "type": "upsert_baseline",
                "recipe_version": recipe_version,
                "generation": decision.baseline.generation,
                "baseline_id": decision.baseline.baseline_id,
                "profile": decision.baseline.profile.to_dict(),
                "evidence": {ch: acc.to_dict() for ch, acc in decision.baseline.evidence.items()},
                "source": decision.baseline.source,
            })
            ops.append({
                "type": "record_event",
                "event_type": decision.decision,
                "recipe_version": recipe_version,
                "generation": decision.baseline.generation,
                "baseline_id": decision.baseline.baseline_id,
                "detail": {"drift": decision.drift_report},
            })
        ops.append({"type": "set_drift_state", "recipe_version": recipe_version, "state": decision.drift_state_after.to_dict()})
        return decision, ops

    def _reduce_and_step(
        self,
        clean_frames: Sequence[FurnaceFrame],
        recipe_version: str,
        scaler: ThermalScalerProfile,
        base_state: PullModelState,
        hyperparams: RidgeHyperparams,
        chunk_size: int,
    ) -> tuple[Any, Any, list[Any]]:
        """Run micro-batch reduction, veto, and fixed-point gradient accumulation."""
        partial_reds, accumulators, all_verdicts = [], [], []
        for sl in split_into_microbatches(clean_frames, max(1, chunk_size)):
            partial_reds.append(reduce_frames(sl.frames, recipe_version, sentinels=self.sentinels))
            veto_summary = evaluate_batch_veto(transform_frames(sl.frames, scaler), self.envelope)
            acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
            acc.accumulate_verdicts(veto_summary.verdicts)
            accumulators.append(acc)
            all_verdicts.extend(veto_summary.verdicts)
        merged_red = merge_reduction_states(partial_reds) if partial_reds else reduce_frames([], recipe_version, sentinels=self.sentinels)
        step_report = (
            merge_accumulators(accumulators).apply_step()
            if accumulators
            else MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams).apply_step()
        )
        return merged_red, step_report, all_verdicts

    def _reconciliation_payload(
        self,
        clean_frames: Sequence[FurnaceFrame],
        base_state: PullModelState,
        hyperparams: RidgeHyperparams,
        scaler: ThermalScalerProfile,
        step_report: Any,
        all_verdicts: list[Any],
        chunk_size: int,
        verify_equivalence: bool,
    ) -> dict[str, Any]:
        if verify_equivalence and clean_frames:
            return verify_five_state_equivalence(
                clean_frames, base_state, hyperparams, self.envelope, max(1, chunk_size), profile=scaler,
            ).to_dict()
        return {
            "all_equivalent": True,
            "residual_reconciliation": reconcile_convexity_residuals(base_state, step_report.updated_state, all_verdicts).to_dict(),
        }

    # ------------------------------------------------------------------
    # Ingestion: streaming mode and deferred batch mode.
    # ------------------------------------------------------------------

    def ingest_and_align(
        self,
        raw_frames: Sequence[dict[str, Any] | FurnaceFrame],
        commit_key: str,
        shard_id: str,
        expected_occ_version: int,
        recipe_version: str | None = None,
        window_start_ms: int | None = None,
        window_end_ms: int | None = None,
        chunk_size: int = 16,
        verify_equivalence: bool = True,
        batch_id: str | None = None,
        finalize_batch: bool = False,
    ) -> dict[str, Any]:
        """Run full micro-batch reduction, veto, ridge step, reconciliation, and journal commit.

        With ``batch_id`` the shard is staged for deferred batch finalization: all shards
        of the same logical batch are merged, adjudicated, and stepped exactly once, so
        split reporting is bit-exactly equivalent to whole-batch reporting.
        """
        active_rule, ckpt = self.journal.get_active_rule(), self.journal.get_checkpoint()
        target_recipe = recipe_version or active_rule.recipe_version

        committed = self.journal.find_commit(commit_key)
        if committed is not None:
            return {**committed["response_payload"], "replayed": True}
        shard_row = self.journal.get_batch_shard(commit_key)
        if shard_row is not None and not finalize_batch:
            if shard_row["status"] == "finalized":
                registry = self.journal.get_batch(shard_row["batch_id"], shard_row["recipe_version"])
                if registry is not None and registry["response"] is not None:
                    return {**registry["response"], "replayed": True}
            return {**shard_row["response"], "replayed": True}

        if target_recipe != active_rule.recipe_version:
            raise RecipeVersionLockError(f"Active recipe is {active_rule.recipe_version}, cannot ingest {target_recipe}")

        parsed = parse_furnace_frames(raw_frames, default_recipe=target_recipe)
        explicit_win = StageWindow("custom", window_start_ms, window_end_ms) if (window_start_ms is not None and window_end_ms is not None) else None
        ingest_report = ingest_and_clip(parsed, window=explicit_win, stage_windows=None if explicit_win else self.stage_windows)
        clean_frames = ingest_report.accepted
        for frame in clean_frames:
            if frame.recipe_version != active_rule.recipe_version:
                raise RecipeVersionLockError(f"Frame recipe {frame.recipe_version} violates active {active_rule.recipe_version}")

        if batch_id is None:
            return self._ingest_streaming(
                clean_frames, ingest_report, commit_key, shard_id, expected_occ_version,
                active_rule, ckpt, chunk_size, verify_equivalence,
            )
        return self._ingest_batch_shard(
            batch_id, clean_frames, ingest_report, commit_key, shard_id, expected_occ_version,
            active_rule, chunk_size, verify_equivalence, finalize_batch,
        )

    def _ingest_streaming(
        self,
        clean_frames: Sequence[FurnaceFrame],
        ingest_report: Any,
        commit_key: str,
        shard_id: str,
        expected_occ_version: int,
        active_rule: Any,
        ckpt: Any,
        chunk_size: int,
        verify_equivalence: bool,
    ) -> dict[str, Any]:
        """Immediate-step ingestion scaled by the system-adjudicated thermal baseline."""
        recipe = active_rule.recipe_version
        reduction = reduce_frames(clean_frames, recipe, sentinels=self.sentinels)
        if not clean_frames and self.journal.get_active_baseline_row(recipe) is None:
            raise ValueError("Cannot seed a thermal baseline from an empty batch")
        decision, baseline_ops = self._adjudicate(recipe, clean_frames, reduction)
        scaler = decision.baseline.profile
        merged_red, step_report, all_verdicts = self._reduce_and_step(
            clean_frames, recipe, scaler, ckpt.state, active_rule.hyperparams, chunk_size,
        )
        rec_payload = self._reconciliation_payload(
            clean_frames, ckpt.state, active_rule.hyperparams, scaler, step_report, all_verdicts, chunk_size, verify_equivalence,
        )
        veto_totals = evaluate_batch_veto(transform_frames(clean_frames, scaler), self.envelope)
        response_payload: dict[str, Any] = {
            "recipe_version": recipe,
            "accepted_frames": len(clean_frames),
            "padded_dropped": ingest_report.padded_dropped,
            "out_of_window_dropped": ingest_report.out_of_window_dropped,
            "duplicates_dropped": ingest_report.duplicates_dropped,
            "reduction_digest": merged_red.canonical_digest,
            "reduction": merged_red.to_dict(),
            "veto_summary": veto_totals.to_dict(),
            "step_report": step_report.to_dict(),
            "weights": step_report.updated_state.to_dict(),
            "baseline_statement": decision.to_statement(),
            "reconciliation": rec_payload,
        }
        outcome = self.journal.commit_shard_update(
            commit_key, shard_id, expected_occ_version, step_report.updated_state,
            step_report.delta, merged_red.canonical_digest, len(clean_frames), response_payload,
            baseline_ops=baseline_ops,
        )
        return {**outcome.response_payload, "replayed": outcome.replayed}

    def _ingest_batch_shard(
        self,
        batch_id: str,
        clean_frames: Sequence[FurnaceFrame],
        ingest_report: Any,
        commit_key: str,
        shard_id: str,
        expected_occ_version: int,
        active_rule: Any,
        chunk_size: int,
        verify_equivalence: bool,
        finalize_batch: bool,
    ) -> dict[str, Any]:
        """Stage one shard of a logical batch; finalize on request."""
        recipe = active_rule.recipe_version
        pending_response = {
            "status": "batch_pending",
            "batch_id": batch_id,
            "shard_id": shard_id,
            "commit_key": commit_key,
            "recipe_version": recipe,
            "accepted_frames": len(clean_frames),
            "padded_dropped": ingest_report.padded_dropped,
            "out_of_window_dropped": ingest_report.out_of_window_dropped,
            "duplicates_dropped": ingest_report.duplicates_dropped,
            "occ_version": self.journal.get_checkpoint().occ_version,
        }
        outcome = self.journal.add_batch_shard(
            batch_id, shard_id, commit_key, recipe,
            json.dumps([f.to_dict() for f in clean_frames], sort_keys=True),
            len(clean_frames), pending_response,
        )
        if not finalize_batch:
            if outcome["replayed"]:
                return {**outcome["response"], "replayed": True}
            return {**pending_response, "replayed": False}
        # Finalization is itself idempotent; a replayed shard registration must not block it.
        return self.finalize_batch(batch_id, recipe, expected_occ_version, chunk_size, verify_equivalence)

    def finalize_batch(
        self,
        batch_id: str,
        recipe_version: str | None = None,
        expected_occ_version: int = 0,
        chunk_size: int = 16,
        verify_equivalence: bool = True,
    ) -> dict[str, Any]:
        """Merge all pending shards of a batch, adjudicate the baseline, and step exactly once."""
        active_rule = self.journal.get_active_rule()
        recipe = recipe_version or active_rule.recipe_version
        if recipe != active_rule.recipe_version:
            raise RecipeVersionLockError(f"Batch {batch_id} belongs to {recipe}, active is {active_rule.recipe_version}")
        registry = self.journal.get_batch(batch_id, recipe)
        if registry is not None and registry["status"] == "finalized":
            return {**registry["response"], "replayed": True}

        ckpt = self.journal.get_checkpoint()
        shards = self.journal.list_batch_shards(batch_id, recipe)
        if not shards:
            raise ValueError(f"Cannot finalize batch {batch_id}: no pending shards")
        raw: list[dict[str, Any]] = []
        for shard in shards:
            raw.extend(shard["frames"])
        merged_report = ingest_and_clip(parse_furnace_frames(raw, default_recipe=recipe))
        clean_frames = list(merged_report.accepted)
        if not clean_frames and self.journal.get_active_baseline_row(recipe) is None:
            raise ValueError(f"Cannot finalize empty batch {batch_id} without an active thermal baseline")

        reduction = reduce_frames(clean_frames, recipe, sentinels=self.sentinels)
        decision, baseline_ops = self._adjudicate(recipe, clean_frames, reduction)
        scaler = decision.baseline.profile
        merged_red, step_report, all_verdicts = self._reduce_and_step(
            clean_frames, recipe, scaler, ckpt.state, active_rule.hyperparams, chunk_size,
        )
        rec_payload = self._reconciliation_payload(
            clean_frames, ckpt.state, active_rule.hyperparams, scaler, step_report, all_verdicts, chunk_size, verify_equivalence,
        )
        veto_totals = evaluate_batch_veto(transform_frames(clean_frames, scaler), self.envelope)
        response_payload: dict[str, Any] = {
            "status": "batch_finalized",
            "batch_id": batch_id,
            "recipe_version": recipe,
            "shard_count": len(shards),
            "accepted_frames": len(clean_frames),
            "cross_shard_duplicates_dropped": merged_report.duplicates_dropped,
            "reduction_digest": merged_red.canonical_digest,
            "reduction": merged_red.to_dict(),
            "veto_summary": veto_totals.to_dict(),
            "step_report": step_report.to_dict(),
            "weights": step_report.updated_state.to_dict(),
            "baseline_statement": decision.to_statement(),
            "reconciliation": rec_payload,
        }
        outcome = self.journal.commit_batch_finalize(
            batch_id, recipe, expected_occ_version, ckpt.state, step_report.updated_state, step_report.delta,
            active_rule.hyperparams, scaler.to_dict(), merged_red.canonical_digest, len(clean_frames), len(shards),
            response_payload, baseline_ops=baseline_ops,
        )
        return {**outcome.response_payload, "replayed": outcome.replayed}

    # ------------------------------------------------------------------
    # Retraction and journal inspection.
    # ------------------------------------------------------------------

    def retract_shard(self, shard_id: str, reason: str = "late_furnace_retraction") -> dict[str, Any]:
        batch_shard = self.journal.get_batch_shard_by_shard_id(shard_id)
        if batch_shard is not None:
            return self._retract_batch_shard(batch_shard, reason)
        out = self.journal.retract_shard(shard_id=shard_id, reason=reason)
        return {
            "shard_id": out.shard_id, "retracted": out.retracted, "already_retracted": out.already_retracted,
            "occ_version": out.occ_version, "reason": out.reason, "scope": "streaming",
            "weights": out.rolled_back_state.to_dict(),
        }

    def _retract_batch_shard(self, batch_shard: dict[str, Any], reason: str) -> dict[str, Any]:
        shard_id = str(batch_shard["shard_id"])
        if batch_shard["status"] == "pending":
            out = self.journal.mark_batch_shard_retracted(shard_id, reason)
            ckpt = self.journal.get_checkpoint()
            return {
                "shard_id": shard_id, "retracted": True, "already_retracted": out["already_retracted"],
                "occ_version": ckpt.occ_version, "reason": reason, "scope": "batch_pending",
                "weights": ckpt.state.to_dict(),
            }
        if batch_shard["status"] == "retracted":
            ckpt = self.journal.get_checkpoint()
            return {
                "shard_id": shard_id, "retracted": True, "already_retracted": True,
                "occ_version": ckpt.occ_version, "reason": batch_shard["retracted_reason"] or reason,
                "scope": "batch", "weights": ckpt.state.to_dict(),
            }
        return self._retract_finalized_batch_shard(batch_shard, reason)

    def _retract_finalized_batch_shard(self, batch_shard: dict[str, Any], reason: str) -> dict[str, Any]:
        """Recompute the finalized batch step without the retracted shard and apply the correction."""
        shard_id = str(batch_shard["shard_id"])
        batch_id, recipe = str(batch_shard["batch_id"]), str(batch_shard["recipe_version"])
        registry = self.journal.get_batch(batch_id, recipe)
        assert registry is not None and registry["base_state"] is not None
        base_state = PullModelState.from_dict(registry["base_state"])
        hyperparams = RidgeHyperparams.from_dict(registry["hyperparams"])
        profile = ThermalScalerProfile.from_dict(registry["profile"])
        old_delta = PullModelDelta.from_dict(registry["delta"])

        remaining = [sh for sh in self.journal.list_batch_shards(batch_id, recipe) if sh["shard_id"] != shard_id]
        raw: list[dict[str, Any]] = []
        for shard in remaining:
            raw.extend(shard["frames"])
        clean_frames = list(ingest_and_clip(parse_furnace_frames(raw, default_recipe=recipe)).accepted)
        acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
        acc.accumulate_verdicts(evaluate_batch_veto(transform_frames(clean_frames, profile), self.envelope).verdicts)
        step = acc.apply_step()
        new_updated = step.updated_state
        old_updated = apply_weight_delta(base_state, old_delta, sign=1.0)
        correction = PullModelDelta(
            tuple(n - o for n, o in zip(new_updated.pull_weights, old_updated.pull_weights)),
            new_updated.pull_bias - old_updated.pull_bias,
            tuple(n - o for n, o in zip(new_updated.convexity_weights, old_updated.convexity_weights)),
            new_updated.convexity_bias - old_updated.convexity_bias,
        )
        out = self.journal.apply_batch_shard_retraction(
            shard_id, batch_id, recipe, correction, step.delta, len(remaining), reason,
        )
        return {
            "shard_id": shard_id, "retracted": True, "already_retracted": False,
            "occ_version": out.occ_version, "reason": reason, "scope": "batch_finalized",
            "remaining_shards": len(remaining), "weights": out.rolled_back_state.to_dict(),
        }

    def journal_snapshot(self, limit: int = 50) -> dict[str, Any]:
        return self.journal.inspect_journal(limit=limit)

    def baseline_snapshot(self, recipe_version: str | None = None) -> dict[str, Any]:
        """Render the thermal-baseline reconciliation statement (对账单)."""
        rows = self.journal.list_baseline_rows(recipe_version)

        def summarize(row: dict[str, Any]) -> dict[str, Any]:
            stats = row["profile"]["stats"]
            return {
                "baseline_id": row["baseline_id"], "recipe_version": row["recipe_version"],
                "generation": row["generation"], "source": row["source"], "is_active": row["is_active"],
                "adopted_occ": row["adopted_occ"], "created_at_ms": row["created_at_ms"],
                "channels": {
                    ch: {"mean": stats[ch]["mean"], "std": stats[ch]["std"], "valid_count": stats[ch]["valid_count"]}
                    for ch in sorted(stats)
                },
            }

        return {
            "active_baselines": [summarize(r) for r in rows if r["is_active"]],
            "baselines": [summarize(r) for r in rows],
            "recent_events": self.journal.list_baseline_events(limit=20),
            "adjudication_config": self.baseline_cfg.to_dict(),
        }

    # ------------------------------------------------------------------
    # Demo and fault-replay drivers.
    # ------------------------------------------------------------------

    def run_demo(self, boules: int = 48, chunk_size: int = 12) -> dict[str, Any]:
        frames = synthesize_furnace_stream(boules=boules, seed=1403, include_shoulder_tail=True, pad_every=12)
        return self.ingest_and_align(frames, "demo-commit-001", "shard-demo-001", self.journal.get_checkpoint().occ_version, chunk_size=chunk_size, verify_equivalence=True)

    def run_fault_replay(self) -> dict[str, Any]:
        base = synthesize_furnace_stream(boules=30, seed=2611, include_shoulder_tail=True, pad_every=10)
        faulty_osc = FurnaceFrame("CZ-04", "LN2604-FAULT", "body", 9001, 20_000_000, 1256.0, 36.0, 29.0, 12.1, 2.4, 3.8, 1.65, 0.2, 1.6)
        sentinel_f = FurnaceFrame("CZ-02", "LN2604-MASK", "shoulder", 9002, 10_000_000, 1255.0, 61.0, -9999.0, 13.0, 1.95, 4.0, 0.12, 0.35, 1.75)
        batch_a, batch_b = [*base[:20], faulty_osc, sentinel_f], base[20:]
        occ0 = self.journal.get_checkpoint().occ_version
        res_a = self.ingest_and_align(batch_a, "fault-replay-a", "shard-replay-a", occ0, chunk_size=8, verify_equivalence=True)
        rep_a = self.ingest_and_align(batch_a, "fault-replay-a", "shard-replay-a", occ0, chunk_size=8, verify_equivalence=False)
        res_b = self.ingest_and_align(batch_b, "fault-replay-b", "shard-replay-b", res_a["occ_version"], chunk_size=5, verify_equivalence=False)
        ret_b = self.retract_shard("shard-replay-b", reason="late_thermocouple_drift_retraction")
        roll = self.publish_rule("cz-ln-2026.05", l2_lambda=0.1, learning_rate=0.1, max_grad_norm=4.0)
        return {
            "batch_a_occ": res_a["occ_version"], "batch_a_vetoed": res_a["veto_summary"]["vetoed_count"],
            "batch_a_shoulder_preserved": res_a["veto_summary"]["shoulder_preserved_count"],
            "batch_a_five_state_ok": res_a["reconciliation"]["all_equivalent"],
            "idempotent_replay_flag": rep_a["replayed"], "batch_b_occ": res_b["occ_version"],
            "retract_b_occ": ret_b["occ_version"],
            "weights_restored_after_retract": all(abs(x - y) <= 1e-12 for x, y in zip(res_a["weights"]["convexity_weights"], ret_b["weights"]["convexity_weights"])),
            "rollover_recipe": roll["recipe_version"], "rollover_occ": roll["occ_version"],
        }

    def run_baseline_replay(self) -> dict[str, Any]:
        """Replay baseline adjudication: split/whole equivalence, anomaly hold, aging adoption, rollback."""
        recipe = self.journal.get_active_rule().recipe_version

        # 1) Seed the thermal baseline from the first whole batch.
        seed_frames = synthesize_furnace_stream(boules=36, seed=1403, include_shoulder_tail=True, pad_every=12)
        seed_res = self.ingest_and_align(seed_frames, "baseline-seed-001", "shard-seed-001", 0, chunk_size=12)
        seed_stmt = seed_res["baseline_statement"]
        rpm_std = seed_stmt["channels"]["crucible_rpm"]["std"]
        radial_std = seed_stmt["channels"]["radial_grad_k_cm"]["std"]

        # 2) Split (shoulder/body reported separately) vs whole on the same logical batch.
        lot_frames = synthesize_furnace_stream(boules=48, seed=2026, include_shoulder_tail=True, pad_every=12)
        shoulder = [f for f in lot_frames if f.growth_stage == "shoulder"]
        rest = [f for f in lot_frames if f.growth_stage != "shoulder"]
        occ = self.journal.get_checkpoint().occ_version
        self.ingest_and_align(rest, "split-body-shard", "split-body-shard", occ, batch_id="lot-split-demo", chunk_size=12)
        split_res = self.ingest_and_align(
            shoulder, "split-shoulder-shard", "split-shoulder-shard", occ,
            batch_id="lot-split-demo", finalize_batch=True, chunk_size=12,
        )

        peer = NiobatePullPipeline(db_path=":memory:")
        try:
            peer.ingest_and_align(seed_frames, "baseline-seed-001", "shard-seed-001", 0, chunk_size=12)
            whole_res = peer.ingest_and_align(
                lot_frames, "whole-shard", "whole-shard", peer.journal.get_checkpoint().occ_version,
                batch_id="lot-split-demo", finalize_batch=True, chunk_size=12,
            )
        finally:
            peer.close()
        split_w, whole_w = split_res["weights"], whole_res["weights"]
        max_split_diff = max(
            max(abs(a - b) for a, b in zip(split_w["pull_weights"], whole_w["pull_weights"])),
            max(abs(a - b) for a, b in zip(split_w["convexity_weights"], whole_w["convexity_weights"])),
            abs(split_w["pull_bias"] - whole_w["pull_bias"]),
            abs(split_w["convexity_bias"] - whole_w["convexity_bias"]),
        )

        # 3) Single-furnace anomaly: baseline must hold while alarms still fire.
        anomaly_frames = synthesize_furnace_stream(boules=24, seed=3101, include_shoulder_tail=True)
        anomaly_frames = [
            dataclasses.replace(f, radial_grad_k_cm=round(float(f.radial_grad_k_cm) + 3.2 * radial_std, 4))
            if f.furnace_id == "CZ-01" and f.radial_grad_k_cm is not None else f
            for f in anomaly_frames
        ]
        ano_res = self.ingest_and_align(
            anomaly_frames, "baseline-anomaly-001", "shard-anomaly-001",
            self.journal.get_checkpoint().occ_version, chunk_size=12, verify_equivalence=False,
        )

        # 4) Insulation aging: persistent multi-furnace drift adopts a new baseline generation.
        aging_results = []
        for idx, seed in enumerate((4101, 4202)):
            aging_frames = synthesize_furnace_stream(boules=24, seed=seed, include_shoulder_tail=True)
            aging_frames = [
                dataclasses.replace(f, crucible_rpm=round(float(f.crucible_rpm) + 2.5 * rpm_std, 4))
                if f.crucible_rpm is not None else f
                for f in aging_frames
            ]
            aging_results.append(self.ingest_and_align(
                aging_frames, f"baseline-aging-{idx:03d}", f"shard-aging-{idx:03d}",
                self.journal.get_checkpoint().occ_version, chunk_size=12, verify_equivalence=False,
            ))

        # 5) Recipe rollback restores the original recipe's adjudicated baseline.
        self.publish_rule("cz-ln-2026.05", l2_lambda=0.1, learning_rate=0.1, max_grad_norm=4.0)
        rollback = self.publish_rule(recipe, l2_lambda=0.08, learning_rate=0.12, max_grad_norm=4.5)

        # 6) Same-batch retry takes effect only once.
        occ_before_retry = self.journal.get_checkpoint().occ_version
        retry_res = self.ingest_and_align(seed_frames, "baseline-seed-001", "shard-seed-001", occ_before_retry, chunk_size=12)

        return {
            "seed": {"decision": seed_stmt["decision"], "baseline_id": seed_stmt["baseline_id"], "generation": seed_stmt["generation"]},
            "split_vs_whole": {
                "max_abs_weight_diff": max_split_diff,
                "within_tolerance": max_split_diff <= 1e-12,
                "split_baseline_id": split_res["baseline_statement"]["baseline_id"],
                "whole_baseline_id": whole_res["baseline_statement"]["baseline_id"],
                "split_five_state_ok": split_res["reconciliation"]["all_equivalent"],
            },
            "single_furnace_anomaly": {
                "decision": ano_res["baseline_statement"]["decision"],
                "generation_after": ano_res["baseline_statement"]["generation"],
                "vetoed_count": ano_res["veto_summary"]["vetoed_count"],
                "downweighted_count": ano_res["veto_summary"]["downweighted_count"],
                "alarm_preserved": (ano_res["veto_summary"]["vetoed_count"] + ano_res["veto_summary"]["downweighted_count"]) > 0,
            },
            "insulation_aging": {
                "first_batch": {"decision": aging_results[0]["baseline_statement"]["decision"]},
                "second_batch": {
                    "decision": aging_results[1]["baseline_statement"]["decision"],
                    "generation": aging_results[1]["baseline_statement"]["generation"],
                },
            },
            "recipe_rollback": {
                "baseline_restored": rollback["baseline_restored"],
                "active_baseline": rollback["active_baseline"],
            },
            "retry": {
                "replayed": retry_res["replayed"],
                "occ_unchanged": self.journal.get_checkpoint().occ_version == occ_before_retry,
            },
        }
