"""Pre/post convexity residual reconciliation, five-state permutation audit, and scaling benchmarks."""

from niobate_pull_bal.facet_verify.contracts import BenchmarkReport, ExecutionModeSnapshot, ReconciliationLedger, ResidualReconciliation
from niobate_pull_bal.facet_verify.service import reconcile_convexity_residuals, run_scaling_benchmark, verify_five_state_equivalence

__all__ = [
    "BenchmarkReport", "ExecutionModeSnapshot", "ReconciliationLedger", "ResidualReconciliation",
    "reconcile_convexity_residuals", "run_scaling_benchmark", "verify_five_state_equivalence",
]
