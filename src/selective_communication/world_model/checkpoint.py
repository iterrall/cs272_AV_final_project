"""Safe checkpoint metadata helpers for the Phase 12 world model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from selective_communication.data.dataset import ObservationNormalizer

from .model import SelectiveCommunicationWorldModel


def save_checkpoint(
    path: str | Path,
    model: SelectiveCommunicationWorldModel,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int,
    config: dict[str, Any],
    normalizer: ObservationNormalizer | None = None,
    history: list[dict[str, Any]] | None = None,
) -> Path:
    """Save model, optimizer, architecture, and preprocessing metadata."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "selective_communication_world_model_v1",
        "epoch": int(epoch),
        "model_spec": model.spec,
        "model_state": model.state_dict(),
        "config": config,
        "normalizer": normalizer.to_mapping() if normalizer is not None else None,
        "history": history or [],
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, destination)
    return destination


def load_checkpoint(
    path: str | Path,
    *,
    model: SelectiveCommunicationWorldModel | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[SelectiveCommunicationWorldModel, dict[str, Any], ObservationNormalizer | None]:
    """Load a checkpoint and reconstruct the model when necessary.

    Only checkpoints explicitly produced by this project schema are accepted.
    ``torch.load`` is used with ``weights_only=False`` because the payload is a
    project-owned mapping; callers should load only trusted files.
    """

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema") != "selective_communication_world_model_v1":
        raise ValueError("Unsupported or untrusted world-model checkpoint schema")
    if model is None:
        model = SelectiveCommunicationWorldModel(**payload["model_spec"])
    elif model.spec != payload["model_spec"]:
        raise ValueError("Checkpoint model architecture does not match the supplied model")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    normalizer_mapping = payload.get("normalizer")
    normalizer = (
        ObservationNormalizer.from_mapping(normalizer_mapping)
        if normalizer_mapping is not None
        else None
    )
    return model, payload, normalizer
