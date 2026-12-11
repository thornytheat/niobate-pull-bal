"""Deterministic fixed-point micro-batch gradient accumulation and synchronized ridge stepping."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from niobate_pull_bal.melt_zscore.contracts import ScaledThermalSample
from niobate_pull_bal.meniscus_veto.contracts import VetoVerdict
from niobate_pull_bal.pull_update.contracts import (
    FEATURE_DIM, GRAD_FIXED_SCALE, PullModelDelta, PullModelState, PullStepReport, RecipeVersionLockError, RidgeHyperparams,
)


def _quantize(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite gradient quantity: {value!r}")
    return int(round(Fraction(value) * GRAD_FIXED_SCALE))


def initial_model_state(recipe_version: str = "cz-ln-2026.04", nominal_convexity_mm: float = 1.35) -> PullModelState:
    return PullModelState(recipe_version, (0.0,) * FEATURE_DIM, 0.0, (0.0,) * FEATURE_DIM, float(nominal_convexity_mm), 0, 0)


def predict_sample(state: PullModelState, sample: ScaledThermalSample) -> tuple[float, float]:
    """Predict (pull_delta_mm_hr, interface_convexity_mm) using masked valid features only."""
    pull_pred, conv_pred = state.pull_bias, state.convexity_bias
    for idx in range(FEATURE_DIM):
        if sample.valid_mask[idx] == 1:
            z_val = sample.z_features[idx]
            pull_pred += state.pull_weights[idx] * z_val
            conv_pred += state.convexity_weights[idx] * z_val
    return pull_pred, conv_pred


def compute_batch_residuals(state: PullModelState, verdicts: Sequence[VetoVerdict]) -> tuple[float, float]:
    """Compute weighted (pull_rmse, convexity_rmse) across non-vetoed observations."""
    total_w = pull_sq = conv_sq = 0.0
    for verdict in sorted(verdicts, key=lambda v: v.sample.frame.canonical_key()):
        w = verdict.effective_weight
        if w <= 0.0 or not verdict.sample.frame.is_active_slot():
            continue
        p_hat, c_hat = predict_sample(state, verdict.sample)
        p_err = p_hat - verdict.sample.frame.target_pull_delta
        c_err = c_hat - verdict.sample.frame.target_convexity_mm
        total_w += w
        pull_sq += w * p_err * p_err
        conv_sq += w * c_err * c_err
    return (0.0, 0.0) if total_w <= 0.0 else (math.sqrt(pull_sq / total_w), math.sqrt(conv_sq / total_w))


def apply_weight_delta(state: PullModelState, delta: PullModelDelta, sign: float = 1.0) -> PullModelState:
    """Apply or reverse (sign=-1.0) a parameter delta while preserving recipe identity."""
    return PullModelState(
        state.recipe_version,
        tuple(w + sign * d for w, d in zip(state.pull_weights, delta.pull_weights_delta)),
        state.pull_bias + sign * delta.pull_bias_delta,
        tuple(w + sign * d for w, d in zip(state.convexity_weights, delta.convexity_weights_delta)),
        state.convexity_bias + sign * delta.convexity_bias_delta,
        state.step_count + (1 if sign > 0 else 0),
        state.rollover_count,
    )


class MicroBatchGradientAccumulator:
    """Order- and chunk-invariant fixed-point gradient accumulator locked to a recipe version."""

    def __init__(self, base_state: PullModelState, hyperparams: RidgeHyperparams | None = None) -> None:
        self.base_state = base_state
        self.hyperparams = hyperparams or RidgeHyperparams()
        self.recipe_version = base_state.recipe_version
        self.pull_w_grad_q = [0] * FEATURE_DIM
        self.pull_b_grad_q = 0
        self.conv_w_grad_q = [0] * FEATURE_DIM
        self.conv_b_grad_q = 0
        self.total_weight_q = 0
        self.sample_count = 0
        self._verdicts_seen: list[VetoVerdict] = []

    def reset(self, new_base_state: PullModelState | None = None) -> None:
        if new_base_state is not None:
            self.base_state = new_base_state
            self.recipe_version = new_base_state.recipe_version
        self.pull_w_grad_q = [0] * FEATURE_DIM
        self.pull_b_grad_q = 0
        self.conv_w_grad_q = [0] * FEATURE_DIM
        self.conv_b_grad_q = 0
        self.total_weight_q = 0
        self.sample_count = 0
        self._verdicts_seen = []

    def rollover_recipe(self, new_recipe_version: str, new_hyperparams: RidgeHyperparams | None = None) -> PullModelState:
        """Transition to a new process generation and zero all stale gradient state."""
        rolled = PullModelState(
            new_recipe_version, self.base_state.pull_weights, self.base_state.pull_bias,
            self.base_state.convexity_weights, self.base_state.convexity_bias,
            self.base_state.step_count, self.base_state.rollover_count + 1,
        )
        if new_hyperparams is not None:
            self.hyperparams = new_hyperparams
        self.reset(new_base_state=rolled)
        return rolled

    def accumulate_verdicts(self, verdicts: Iterable[VetoVerdict]) -> int:
        """Accumulate weighted sample gradients in exact 10^15 integer units."""
        verdict_list = list(verdicts)
        for verdict in verdict_list:
            if verdict.sample.frame.is_active_slot() and verdict.sample.recipe_version != self.recipe_version:
                raise RecipeVersionLockError(f"Accumulator locked to {self.recipe_version}, rejected {verdict.sample.recipe_version}")

        added = 0
        for verdict in verdict_list:
            if not verdict.sample.frame.is_active_slot() or verdict.effective_weight <= 0.0:
                continue
            sample, weight = verdict.sample, verdict.effective_weight
            p_hat, c_hat = predict_sample(self.base_state, sample)
            p_err, c_err = p_hat - sample.frame.target_pull_delta, c_hat - sample.frame.target_convexity_mm
            self.pull_b_grad_q += _quantize(2.0 * weight * p_err)
            self.conv_b_grad_q += _quantize(2.0 * weight * c_err)
            for idx in range(FEATURE_DIM):
                if sample.valid_mask[idx] == 1:
                    z_val = sample.z_features[idx]
                    self.pull_w_grad_q[idx] += _quantize(2.0 * weight * p_err * z_val)
                    self.conv_w_grad_q[idx] += _quantize(2.0 * weight * c_err * z_val)
            self.total_weight_q += _quantize(weight)
            self.sample_count += 1
            self._verdicts_seen.append(verdict)
            added += 1
        return added

    def apply_step(self) -> PullStepReport:
        """Finalize normalized ridge gradients, apply synchronized L2 clipping, and step weights."""
        if self.total_weight_q <= 0:
            zero_d = PullModelDelta((0.0,) * FEATURE_DIM, 0.0, (0.0,) * FEATURE_DIM, 0.0)
            return PullStepReport(self.base_state, zero_d, 0, 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0, 0.0)

        pre_p_rmse, pre_c_rmse = compute_batch_residuals(self.base_state, self._verdicts_seen)
        inv_w, lam = self.total_weight_q, self.hyperparams.l2_lambda
        pull_w_g = [(self.pull_w_grad_q[i] / inv_w) + 2.0 * lam * self.base_state.pull_weights[i] for i in range(FEATURE_DIM)]
        pull_b_g = self.pull_b_grad_q / inv_w
        conv_w_g = [(self.conv_w_grad_q[i] / inv_w) + 2.0 * lam * self.base_state.convexity_weights[i] for i in range(FEATURE_DIM)]
        conv_b_g = self.conv_b_grad_q / inv_w

        raw_norm = math.sqrt(math.fsum(g * g for g in (*pull_w_g, pull_b_g, *conv_w_g, conv_b_g)))
        was_clipped = raw_norm > self.hyperparams.max_grad_norm and raw_norm > 0.0
        scale = (self.hyperparams.max_grad_norm / raw_norm) if was_clipped else 1.0
        lr = self.hyperparams.learning_rate
        delta = PullModelDelta(
            tuple(-lr * g * scale for g in pull_w_g), -lr * pull_b_g * scale,
            tuple(-lr * g * scale for g in conv_w_g), -lr * conv_b_g * scale,
        )
        updated = apply_weight_delta(self.base_state, delta, sign=1.0)
        post_p_rmse, post_c_rmse = compute_batch_residuals(updated, self._verdicts_seen)
        eff_w, n_used = self.total_weight_q / GRAD_FIXED_SCALE, self.sample_count
        self.reset(new_base_state=updated)
        return PullStepReport(updated, delta, n_used, eff_w, raw_norm, raw_norm * scale, was_clipped, pre_c_rmse, post_c_rmse, pre_p_rmse, post_p_rmse)


def merge_accumulators(accumulators: Sequence[MicroBatchGradientAccumulator]) -> MicroBatchGradientAccumulator:
    """Associatively merge integer gradient accumulators sharing the same base state."""
    if not accumulators:
        raise ValueError("accumulators sequence cannot be empty")
    ref = accumulators[0]
    merged = MicroBatchGradientAccumulator(ref.base_state, ref.hyperparams)
    for acc in accumulators:
        if acc.recipe_version != ref.recipe_version:
            raise RecipeVersionLockError(f"Cannot merge accumulators across recipes: {ref.recipe_version} vs {acc.recipe_version}")
        for idx in range(FEATURE_DIM):
            merged.pull_w_grad_q[idx] += acc.pull_w_grad_q[idx]
            merged.conv_w_grad_q[idx] += acc.conv_w_grad_q[idx]
        merged.pull_b_grad_q += acc.pull_b_grad_q
        merged.conv_b_grad_q += acc.conv_b_grad_q
        merged.total_weight_q += acc.total_weight_q
        merged.sample_count += acc.sample_count
        merged._verdicts_seen.extend(acc._verdicts_seen)
    return merged


def run_synchronized_step(
    base_state: PullModelState,
    verdicts: Sequence[VetoVerdict],
    hyperparams: RidgeHyperparams | None = None,
) -> PullStepReport:
    acc = MicroBatchGradientAccumulator(base_state, hyperparams=hyperparams)
    acc.accumulate_verdicts(verdicts)
    return acc.apply_step()
