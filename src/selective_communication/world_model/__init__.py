"""Optional PyTorch world-model and training components for Phase 12.

PyTorch is intentionally optional for Phases 0–11. Install the project's
`ml` extra before importing this package.
"""

from .checkpoint import load_checkpoint, save_checkpoint
from .config import WorldModelTrainingConfig
from .model import (
    MESSAGE_DIM,
    OBSERVATION_DIM,
    SelectiveCommunicationWorldModel,
    WorldModelLoss,
    WorldModelPrediction,
)
from .training import WorldModelTrainer, WorldModelTrainingResult, train_world_model

__all__ = [
    "MESSAGE_DIM",
    "OBSERVATION_DIM",
    "SelectiveCommunicationWorldModel",
    "WorldModelLoss",
    "WorldModelPrediction",
    "WorldModelTrainer",
    "WorldModelTrainingConfig",
    "WorldModelTrainingResult",
    "load_checkpoint",
    "save_checkpoint",
    "train_world_model",
]
