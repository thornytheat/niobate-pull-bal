"""Contracts for versioned thermal-field z-score scaling and sentinel isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from niobate_pull_bal.boule_feed.contracts import FurnaceFrame

DEFAULT_MISSING_SENTINELS: tuple[float, ...] = (-9999.0, -999.0, -99.99)


class ScalerVersionMismatchError(ValueError):
    """Raised when frames from a different recipe version are fed into a locked scaler profile."""


@dataclass(frozen=True)
class ChannelStats:
    """Scale-safe distribution summary for a single furnace telemetry channel."""

    channel: str
    valid_count: int
    missing_count: int
    anchor: float
    span: float
    normalized_mean: float
    normalized_std: float
    mean: float
    std: float
    constant_channel: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChannelStats:
        return cls(
            str(payload["channel"]), int(payload["valid_count"]), int(payload["missing_count"]),
            float(payload["anchor"]), float(payload["span"]), float(payload["normalized_mean"]),
            float(payload["normalized_std"]), float(payload["mean"]), float(payload["std"]),
            bool(payload["constant_channel"]),
        )


@dataclass(frozen=True)
class ThermalScalerProfile:
    """Recipe-version-locked channel scaling profile."""

    recipe_version: str
    channels: tuple[str, ...]
    stats: dict[str, ChannelStats]
    sentinels: tuple[float, ...]
    fitted_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_version": self.recipe_version,
            "channels": list(self.channels),
            "stats": {name: ch.to_dict() for name, ch in self.stats.items()},
            "sentinels": list(self.sentinels),
            "fitted_frames": self.fitted_frames,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ThermalScalerProfile:
        return cls(
            recipe_version=str(payload["recipe_version"]),
            channels=tuple(payload["channels"]),
            stats={name: ChannelStats.from_dict(val) for name, val in payload["stats"].items()},
            sentinels=tuple(float(s) for s in payload.get("sentinels", DEFAULT_MISSING_SENTINELS)),
            fitted_frames=int(payload.get("fitted_frames", 0)),
        )


@dataclass(frozen=True)
class ScaledThermalSample:
    """Normalized thermal feature vector paired with per-channel validity mask."""

    frame: FurnaceFrame
    z_features: tuple[float, ...]
    valid_mask: tuple[int, ...]
    valid_ratio: float
    recipe_version: str
