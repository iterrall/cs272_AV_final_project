"""Configuration for the optional Phase 12 world model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class WorldModelTrainingConfig:
    """Small MLP configuration suitable for the project's kinematic inputs."""

    latent_dim: int = 32
    hidden_dim: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    batch_size: int = 64
    epochs: int = 10
    gradient_clip_norm: float = 1.0
    dynamics_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    safety_loss_weight: float = 1.0
    termination_loss_weight: float = 1.0
    seed: int = 0
    device: str = "auto"
    checkpoint_dir: str = "checkpoints/phase12"

    def __post_init__(self) -> None:
        if self.latent_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("latent_dim and hidden_dim must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if self.gradient_clip_norm < 0:
            raise ValueError("gradient_clip_norm must be non-negative")
        for name, value in (
            ("dynamics_loss_weight", self.dynamics_loss_weight),
            ("reward_loss_weight", self.reward_loss_weight),
            ("safety_loss_weight", self.safety_loss_weight),
            ("termination_loss_weight", self.termination_loss_weight),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> WorldModelTrainingConfig:
        return cls(**dict(values))
