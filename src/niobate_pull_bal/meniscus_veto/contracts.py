"""Contracts for physical safety veto, meniscus oscillation gating, and shoulder tail retention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from niobate_pull_bal.melt_zscore.contracts import ScaledThermalSample


@dataclass(frozen=True)
class ThermalEnvelope:
    """Physical operating envelope for congruent LiNbO3 Czochralski crystal pulling."""

    envelope_id: str
    melt_temp_min: float
    melt_temp_max: float
    radial_nominal_max: float
    radial_shoulder_max: float
    radial_hard_ceiling: float
    axial_nominal_max: float
    axial_shoulder_max: float
    axial_hard_ceiling: float
    meniscus_min: float
    meniscus_max: float
    osc_warn_mm: float
    osc_veto_mm: float
    pull_min_rate: float
    pull_max_rate: float
    shoulder_floor_weight: float
    outlier_decay_alpha: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ThermalEnvelope:
        mb, rad, axi, men, pull = (
            payload["melt_temp_c_bounds"], payload["radial_grad_k_cm"],
            payload["axial_grad_k_cm"], payload["meniscus_mm"], payload["pull_mm_hr"],
        )
        return cls(
            str(payload["envelope_id"]), float(mb[0]), float(mb[1]),
            float(rad["nominal_max"]), float(rad["shoulder_max"]), float(rad["hard_ceiling"]),
            float(axi["nominal_max"]), float(axi["shoulder_max"]), float(axi["hard_ceiling"]),
            float(men["min_height"]), float(men["max_height"]),
            float(men["oscillation_warn_mm"]), float(men["oscillation_veto_mm"]),
            float(pull["min_rate"]), float(pull["max_rate"]),
            float(payload["shoulder_long_tail_floor_weight"]),
            float(payload["outlier_soft_decay_alpha"]),
        )


@dataclass(frozen=True)
class VetoVerdict:
    """Adjudication outcome and sample regression weight for one scaled furnace observation."""

    sample: ScaledThermalSample
    status: str
    effective_weight: float
    reasons: tuple[str, ...]
    preserved_long_tail: bool

    def to_dict(self) -> dict[str, Any]:
        f = self.sample.frame
        return {
            "furnace_id": f.furnace_id, "boule_lot": f.boule_lot, "growth_stage": f.growth_stage,
            "sample_seq": f.sample_seq, "status": self.status, "effective_weight": self.effective_weight,
            "reasons": list(self.reasons), "preserved_long_tail": self.preserved_long_tail,
        }


@dataclass(frozen=True)
class VetoBatchSummary:
    """Batch-level adjudication summary across all evaluated furnace frames."""

    verdicts: tuple[VetoVerdict, ...]
    accepted_count: int
    shoulder_preserved_count: int
    downweighted_count: int
    vetoed_count: int
    total_weight: float
    reason_histogram: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_count": self.accepted_count,
            "shoulder_preserved_count": self.shoulder_preserved_count,
            "downweighted_count": self.downweighted_count,
            "vetoed_count": self.vetoed_count,
            "total_weight": round(self.total_weight, 8),
            "reason_histogram": dict(self.reason_histogram),
        }
