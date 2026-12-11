"""Physical safety boundary checks, meniscus oscillation down-weighting, and shoulder tail retention."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from niobate_pull_bal.melt_zscore.contracts import DEFAULT_MISSING_SENTINELS, ScaledThermalSample
from niobate_pull_bal.meniscus_veto.contracts import ThermalEnvelope, VetoBatchSummary, VetoVerdict


def load_thermal_envelope(config_path: str | Path | None = None) -> ThermalEnvelope:
    """Load physical safety bounds for LiNbO3 crystal pulling from JSON config."""
    target = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "thermal_envelope.json"
    return ThermalEnvelope.from_dict(json.loads(target.read_text(encoding="utf-8")))


def _is_valid_reading(value: float | None) -> bool:
    if value is None:
        return False
    fval = float(value)
    return math.isfinite(fval) and all(abs(fval - s) > 1e-9 for s in DEFAULT_MISSING_SENTINELS)


def _check_hard_physical_limits(sample: ScaledThermalSample, env: ThermalEnvelope) -> list[str]:
    f = sample.frame
    reasons: list[str] = []
    if sample.valid_ratio < 0.4:
        reasons.append("insufficient_valid_channels")
    if f.meniscus_osc_mm >= env.osc_veto_mm:
        reasons.append("meniscus_oscillation_runaway")
    if _is_valid_reading(f.melt_temp_c) and not (env.melt_temp_min <= float(f.melt_temp_c) <= env.melt_temp_max):  # type: ignore[arg-type]
        reasons.append("melt_temp_out_of_bounds")
    if _is_valid_reading(f.radial_grad_k_cm) and not (0.0 <= float(f.radial_grad_k_cm) <= env.radial_hard_ceiling):  # type: ignore[arg-type]
        reasons.append("radial_grad_hard_ceiling")
    if _is_valid_reading(f.axial_grad_k_cm) and not (0.0 <= float(f.axial_grad_k_cm) <= env.axial_hard_ceiling):  # type: ignore[arg-type]
        reasons.append("axial_grad_hard_ceiling")
    if _is_valid_reading(f.pull_mm_hr) and not (env.pull_min_rate <= float(f.pull_mm_hr) <= env.pull_max_rate):  # type: ignore[arg-type]
        reasons.append("pull_rate_out_of_bounds")
    if _is_valid_reading(f.meniscus_mm) and not (env.meniscus_min <= float(f.meniscus_mm) <= env.meniscus_max):  # type: ignore[arg-type]
        reasons.append("meniscus_height_out_of_bounds")
    return reasons


def evaluate_sample_veto(sample: ScaledThermalSample, envelope: ThermalEnvelope) -> VetoVerdict:
    """Adjudicate one scaled furnace observation against physical bounds and shoulder tail policy."""
    hard_reasons = _check_hard_physical_limits(sample, envelope)
    if hard_reasons:
        return VetoVerdict(sample, "vetoed", 0.0, tuple(hard_reasons), False)

    frame = sample.frame
    is_shoulder = frame.growth_stage == "shoulder"
    rad_val = float(frame.radial_grad_k_cm) if _is_valid_reading(frame.radial_grad_k_cm) else 0.0
    axi_val = float(frame.axial_grad_k_cm) if _is_valid_reading(frame.axial_grad_k_cm) else 0.0
    shoulder_high_grad = is_shoulder and (
        (envelope.radial_nominal_max < rad_val <= envelope.radial_shoulder_max)
        or (envelope.axial_nominal_max < axi_val <= envelope.axial_shoulder_max)
    )

    severity = 0.0
    soft_reasons: list[str] = []
    if frame.meniscus_osc_mm >= envelope.osc_warn_mm:
        severity += (frame.meniscus_osc_mm - envelope.osc_warn_mm) / max(1e-6, envelope.osc_veto_mm - envelope.osc_warn_mm)
        soft_reasons.append("meniscus_oscillation_elevated")

    if not is_shoulder:
        if rad_val > envelope.radial_nominal_max:
            severity += 1.25 * (rad_val - envelope.radial_nominal_max) / max(1e-6, envelope.radial_hard_ceiling - envelope.radial_nominal_max)
            soft_reasons.append("radial_grad_drift")
        if axi_val > envelope.axial_nominal_max:
            severity += 1.25 * (axi_val - envelope.axial_nominal_max) / max(1e-6, envelope.axial_hard_ceiling - envelope.axial_nominal_max)
            soft_reasons.append("axial_grad_drift")
        max_abs_z = max((abs(z) for z, bit in zip(sample.z_features, sample.valid_mask) if bit == 1), default=0.0)
        if max_abs_z > 3.6:
            severity += 0.35 * (max_abs_z - 3.6)
            soft_reasons.append("zscore_thermal_drift")
    else:
        if rad_val > envelope.radial_shoulder_max:
            severity += (rad_val - envelope.radial_shoulder_max) / max(1e-6, envelope.radial_hard_ceiling - envelope.radial_shoulder_max)
            soft_reasons.append("shoulder_radial_excess")
        if axi_val > envelope.axial_shoulder_max:
            severity += (axi_val - envelope.axial_shoulder_max) / max(1e-6, envelope.axial_hard_ceiling - envelope.axial_shoulder_max)
            soft_reasons.append("shoulder_axial_excess")

    if shoulder_high_grad and not soft_reasons:
        return VetoVerdict(sample, "shoulder_preserved", 1.0, ("shoulder_high_gradient_preserved",), True)
    if severity > 0.0:
        decayed = math.exp(-envelope.outlier_decay_alpha * severity)
        if shoulder_high_grad:
            weight = round(max(envelope.shoulder_floor_weight, min(1.0, decayed)), 6)
            soft_reasons.append("shoulder_high_gradient_preserved")
            return VetoVerdict(sample, "shoulder_preserved", weight, tuple(soft_reasons), True)
        return VetoVerdict(sample, "downweighted", round(max(0.05, min(0.95, decayed)), 6), tuple(soft_reasons), False)
    return VetoVerdict(sample, "accepted", 1.0, (), False)


def evaluate_batch_veto(samples: Iterable[ScaledThermalSample], envelope: ThermalEnvelope) -> VetoBatchSummary:
    """Evaluate all scaled samples in deterministic canonical order."""
    ordered = sorted(samples, key=lambda item: item.frame.canonical_key())
    verdicts: list[VetoVerdict] = []
    counts = {"accepted": 0, "shoulder_preserved": 0, "downweighted": 0, "vetoed": 0}
    reason_hist: dict[str, int] = {}
    for sample in ordered:
        verdict = evaluate_sample_veto(sample, envelope)
        verdicts.append(verdict)
        counts[verdict.status] += 1
        for reason in verdict.reasons:
            reason_hist[reason] = reason_hist.get(reason, 0) + 1
    return VetoBatchSummary(
        tuple(verdicts), counts["accepted"], counts["shoulder_preserved"],
        counts["downweighted"], counts["vetoed"], math.fsum(v.effective_weight for v in verdicts),
        dict(sorted(reason_hist.items())),
    )


def summarize_stage_veto_rates(summary: VetoBatchSummary) -> dict[str, dict[str, float]]:
    """Compute per-growth-stage retention, veto rate, and mean effective sample weight."""
    by_stage: dict[str, list[VetoVerdict]] = {}
    for verdict in summary.verdicts:
        by_stage.setdefault(verdict.sample.frame.growth_stage, []).append(verdict)
    report: dict[str, dict[str, float]] = {}
    for stage, items in sorted(by_stage.items()):
        total = len(items)
        vetoed = sum(1 for item in items if item.status == "vetoed")
        preserved = sum(1 for item in items if item.preserved_long_tail)
        mean_w = math.fsum(item.effective_weight for item in items) / total if total else 0.0
        report[stage] = {
            "count": float(total),
            "veto_rate": round(vetoed / total, 6) if total else 0.0,
            "shoulder_preserved_rate": round(preserved / total, 6) if total else 0.0,
            "mean_weight": round(mean_w, 6),
        }
    return report

