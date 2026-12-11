"""Recipe-locked weighted ridge regression gradient accumulator and clipped parameter updater."""

from niobate_pull_bal.pull_update.contracts import (
    FEATURE_DIM, GRAD_FIXED_SCALE, PullModelDelta, PullModelState, PullStepReport, RecipeVersionLockError, RidgeHyperparams,
)
from niobate_pull_bal.pull_update.service import (
    MicroBatchGradientAccumulator, apply_weight_delta, compute_batch_residuals,
    initial_model_state, merge_accumulators, predict_sample, run_synchronized_step,
)

__all__ = [
    "FEATURE_DIM", "GRAD_FIXED_SCALE", "MicroBatchGradientAccumulator", "PullModelDelta", "PullModelState",
    "PullStepReport", "RecipeVersionLockError", "RidgeHyperparams", "apply_weight_delta",
    "compute_batch_residuals", "initial_model_state", "merge_accumulators", "predict_sample", "run_synchronized_step",
]
