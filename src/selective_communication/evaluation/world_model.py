"""Held-out evaluation for the Phase 12 latent world model.

This module follows the evaluation handoff in the supplied Lab 1/2 notebooks:
the model is reloaded from its checkpoint, normalization comes from the
training split, and the held-out episodes are used for both one-step and
imagined-versus-realized rollout measurements.  Only fields returned by
``TransitionDataset`` are used as model inputs; scenario metadata never enters
the tensor construction below.

PyTorch is an optional project dependency.  Importing this module therefore
requires the ``ml`` extra, while the rest of the evaluation package remains
usable without it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from selective_communication.data.dataset import (
    DatasetBundle,
    ObservationNormalizer,
    TransitionDataset,
)
from selective_communication.domain.experience import DecisionEpisodeTrajectory
from selective_communication.world_model.model import SelectiveCommunicationWorldModel


@dataclass(frozen=True, slots=True)
class WorldModelEvaluation:
    """Serializable metrics for one held-out world-model evaluation."""

    transition_count: int
    episode_count: int
    test_loss: float
    latent_prediction_mse: float
    reward_prediction_mse: float
    safety_bce: float
    safety_accuracy: float
    collision_accuracy: float
    ttc_violation_accuracy: float
    gap_violation_accuracy: float
    termination_bce: float
    termination_accuracy: float
    terminated_accuracy: float
    truncated_accuracy: float
    imagined_rollout_reward_mean: float
    actual_rollout_reward_mean: float
    rollout_reward_mae: float
    per_seed: tuple[dict[str, Any], ...]

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-compatible report mapping."""

        result = asdict(self)
        result["per_seed"] = [dict(item) for item in self.per_seed]
        return result


def _device(device: str | torch.device | None) -> torch.device:
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _batch_to_tensors(
    batch: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert only policy-safe transition fields to tensors."""

    tensor_batch: dict[str, torch.Tensor] = {}
    for key, values in batch.items():
        if key in {"obs", "next_obs", "message_bits"}:
            tensor_batch[key] = torch.as_tensor(values, device=device, dtype=torch.float32)
        elif key in {"action", "driving_action"}:
            tensor_batch[key] = torch.as_tensor(values, device=device, dtype=torch.long)
        elif key in {
            "reward",
            "driving_reward",
            "physical_reward",
            "communication_cost",
        }:
            tensor_batch[key] = torch.as_tensor(values, device=device, dtype=torch.float32)
        elif key in {
            "collision",
            "ttc_violation",
            "gap_violation",
            "terminated",
            "truncated",
        }:
            tensor_batch[key] = torch.as_tensor(values, device=device, dtype=torch.float32)
    return tensor_batch


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


@torch.no_grad()
def evaluate_world_model(
    model: SelectiveCommunicationWorldModel,
    bundle: DatasetBundle,
    *,
    device: str | torch.device | None = None,
    batch_size: int = 256,
    max_rollout_steps: int | None = None,
    normalizer: Any | None = None,
) -> WorldModelEvaluation:
    """Evaluate a frozen model using only the bundle's held-out test split.

    The normalizer in ``bundle`` must have been fitted from training episodes.
    ``build_dataset_bundle`` enforces that provenance and keeps the test split
    seed-disjoint from training and validation episodes.
    """

    if len(bundle.test) == 0:
        raise ValueError("The held-out test split is empty")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    target_device = _device(device)
    model = model.to(target_device).eval()
    rollout_normalizer: ObservationNormalizer = normalizer or bundle.normalizer
    test_dataset = (
        bundle.test
        if normalizer is None
        else TransitionDataset(bundle.splits.test, normalizer=rollout_normalizer)
    )
    totals = {
        "loss": 0.0,
        "latent": 0.0,
        "reward": 0.0,
        "safety_bce": 0.0,
        "termination_bce": 0.0,
    }
    safety_correct = np.zeros(3, dtype=np.int64)
    termination_correct = np.zeros(2, dtype=np.int64)
    transition_count = 0

    for batch in test_dataset.iter_batches(batch_size, shuffle=False):
        tensors = _batch_to_tensors(batch, target_device)
        prediction = model(tensors["obs"], tensors["action"], tensors["message_bits"])
        target_latent = model.encode(tensors["next_obs"])
        target_reward = tensors["driving_reward"]
        safety_target = torch.stack(
            [
                tensors["collision"],
                tensors["ttc_violation"],
                tensors["gap_violation"],
            ],
            dim=-1,
        )
        termination_target = torch.stack(
            [tensors["terminated"], tensors["truncated"]], dim=-1
        )
        loss = model.compute_loss(tensors)
        batch_count = len(batch["obs"])
        totals["loss"] += float(loss.total.item()) * batch_count
        totals["latent"] += float(
            torch.mean((prediction.next_latent - target_latent) ** 2).item()
        ) * batch_count
        totals["reward"] += float(
            torch.mean((prediction.reward - target_reward) ** 2).item()
        ) * batch_count
        totals["safety_bce"] += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                prediction.safety_logits, safety_target
            ).item()
        ) * batch_count
        totals["termination_bce"] += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                prediction.termination_logits, termination_target
            ).item()
        ) * batch_count
        safety_predictions = (torch.sigmoid(prediction.safety_logits) >= 0.5).float()
        termination_predictions = (
            torch.sigmoid(prediction.termination_logits) >= 0.5
        ).float()
        safety_correct += (safety_predictions == safety_target).sum(dim=0).cpu().numpy()
        termination_correct += (
            (termination_predictions == termination_target).sum(dim=0).cpu().numpy()
        )
        transition_count += batch_count

    per_seed: list[dict[str, Any]] = []
    imagined_returns: list[float] = []
    actual_returns: list[float] = []
    for episode in bundle.splits.test:
        imagined, actual = _episode_rollout_returns(
            model,
            episode,
            rollout_normalizer,
            target_device,
            max_rollout_steps=max_rollout_steps,
        )
        imagined_returns.append(imagined)
        actual_returns.append(actual)
        per_seed.append(
            {
                "seed": int(episode.seed),
                "steps": int(episode.num_steps),
                "imagined_reward": imagined,
                "actual_reward": actual,
                "reward_absolute_error": abs(imagined - actual),
            }
        )

    count = max(transition_count, 1)
    result = WorldModelEvaluation(
        transition_count=transition_count,
        episode_count=len(bundle.splits.test),
        test_loss=float(totals["loss"] / count),
        latent_prediction_mse=float(totals["latent"] / count),
        reward_prediction_mse=float(totals["reward"] / count),
        safety_bce=float(totals["safety_bce"] / count),
        safety_accuracy=float(safety_correct.sum() / (count * 3)),
        collision_accuracy=float(safety_correct[0] / count),
        ttc_violation_accuracy=float(safety_correct[1] / count),
        gap_violation_accuracy=float(safety_correct[2] / count),
        termination_bce=float(totals["termination_bce"] / count),
        termination_accuracy=float(termination_correct.sum() / (count * 2)),
        terminated_accuracy=float(termination_correct[0] / count),
        truncated_accuracy=float(termination_correct[1] / count),
        imagined_rollout_reward_mean=_mean(imagined_returns),
        actual_rollout_reward_mean=_mean(actual_returns),
        rollout_reward_mae=_mean(
            [
                abs(imagined - actual)
                for imagined, actual in zip(imagined_returns, actual_returns, strict=False)
            ]
        ),
        per_seed=tuple(per_seed),
    )
    numeric_values = result.to_mapping()
    numeric_values.pop("per_seed")
    if not all(np.isfinite(float(value)) for value in numeric_values.values()):
        raise FloatingPointError("World-model evaluation produced a non-finite metric")
    return result


def _episode_rollout_returns(
    model: SelectiveCommunicationWorldModel,
    episode: DecisionEpisodeTrajectory,
    normalizer: Any,
    device: torch.device,
    *,
    max_rollout_steps: int | None,
) -> tuple[float, float]:
    horizon = episode.num_steps
    if max_rollout_steps is not None:
        horizon = min(horizon, max_rollout_steps)
    if horizon <= 0:
        return 0.0, 0.0
    initial_observation = normalizer.transform(episode.observations[0])
    observation = torch.as_tensor(initial_observation[None, :], device=device)
    actions = torch.as_tensor(episode.driving_actions[:horizon][None, :], device=device)
    messages = torch.as_tensor(episode.message_bits[:horizon][None, :], device=device).float()
    imagined = model.imagine(observation, actions, messages)["rewards"]
    return float(imagined.sum().item()), float(episode.driving_rewards[:horizon].sum())


def save_world_model_evaluation(
    result: WorldModelEvaluation,
    path: str | Path,
    *,
    checkpoint: str | Path | None = None,
    dataset: str | Path | None = None,
) -> Path:
    """Persist evaluation metrics and provenance as JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"metrics": result.to_mapping()}
    if checkpoint is not None:
        payload["checkpoint"] = str(checkpoint)
    if dataset is not None:
        payload["dataset"] = str(dataset)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination

