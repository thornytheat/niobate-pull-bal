"""Domain contracts for lithium niobate Czochralski crystal pulling telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

VALID_STAGES: tuple[str, ...] = ("seeding", "necking", "shoulder", "body", "tailing")
FEATURE_CHANNELS: tuple[str, ...] = (
    "radial_grad_k_cm", "axial_grad_k_cm", "crucible_rpm", "pull_mm_hr", "meniscus_mm",
)


@dataclass(frozen=True)
class FurnaceFrame:
    """Single thermocouple and load-cell reading from a Czochralski crystal furnace."""

    furnace_id: str
    boule_lot: str
    growth_stage: str
    sample_seq: int
    ts_ms: int
    melt_temp_c: float | None
    radial_grad_k_cm: float | None
    axial_grad_k_cm: float | None
    crucible_rpm: float | None
    pull_mm_hr: float | None
    meniscus_mm: float | None
    meniscus_osc_mm: float = 0.0
    target_pull_delta: float = 0.0
    target_convexity_mm: float = 1.35
    slot_mask: int = 1
    is_pad: bool = False
    recipe_version: str = "cz-ln-2026.04"

    def canonical_key(self) -> tuple[str, str, str, int, int]:
        return (self.furnace_id, self.boule_lot, self.growth_stage, int(self.sample_seq), int(self.ts_ms))

    def dedup_key(self) -> tuple[str, str, int]:
        return (self.furnace_id, self.boule_lot, int(self.sample_seq))

    def is_active_slot(self) -> bool:
        return (not self.is_pad) and int(self.slot_mask) == 1

    def raw_feature_vector(self) -> tuple[float | None, ...]:
        return (self.radial_grad_k_cm, self.axial_grad_k_cm, self.crucible_rpm, self.pull_mm_hr, self.meniscus_mm)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], default_recipe: str = "cz-ln-2026.04") -> FurnaceFrame:
        opt = lambda k: None if payload.get(k) is None else float(payload[k])
        return cls(
            furnace_id=str(payload["furnace_id"]).strip(),
            boule_lot=str(payload["boule_lot"]).strip(),
            growth_stage=str(payload.get("growth_stage", "body")).strip().lower(),
            sample_seq=int(payload["sample_seq"]),
            ts_ms=int(payload["ts_ms"]),
            melt_temp_c=opt("melt_temp_c"),
            radial_grad_k_cm=opt("radial_grad_k_cm"),
            axial_grad_k_cm=opt("axial_grad_k_cm"),
            crucible_rpm=opt("crucible_rpm"),
            pull_mm_hr=opt("pull_mm_hr"),
            meniscus_mm=opt("meniscus_mm"),
            meniscus_osc_mm=float(payload.get("meniscus_osc_mm", 0.0)),
            target_pull_delta=float(payload.get("target_pull_delta", 0.0)),
            target_convexity_mm=float(payload.get("target_convexity_mm", 1.35)),
            slot_mask=int(payload.get("slot_mask", 1)),
            is_pad=bool(payload.get("is_pad", False)),
            recipe_version=str(payload.get("recipe_version", default_recipe)).strip(),
        )


@dataclass(frozen=True)
class StageWindow:
    """Half-open growth stage time window [start_ms, end_ms)."""

    stage: str
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"Invalid stage window for {self.stage}: [{self.start_ms}, {self.end_ms})")

    def contains(self, ts_ms: int) -> bool:
        return self.start_ms <= ts_ms < self.end_ms


@dataclass(frozen=True)
class MicroBatchSlice:
    """Canonical micro-batch slice prepared for downstream thermal scaling and reduction."""

    slice_id: str
    furnace_scope: str
    frames: tuple[FurnaceFrame, ...]
    padded_dropped: int = 0
    out_of_window_dropped: int = 0
    duplicates_dropped: int = 0


@dataclass(frozen=True)
class IngestReport:
    """Audit summary emitted by telemetry ingestion and boundary clipping."""

    accepted: tuple[FurnaceFrame, ...]
    padded_dropped: int
    out_of_window_dropped: int
    duplicates_dropped: int
    invalid_dropped: int
    stage_counts: dict[str, int]
