"""Small deterministic training loop adapted from Lab 1."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from selective_communication.data.dataset import (
    DatasetBundle,
    ObservationNormalizer,
    TransitionDataset,
)

from .checkpoint import save_checkpoint
from .config import WorldModelTrainingConfig
from .model import SelectiveCommunicationWorldModel, WorldModelLoss


def resolve_device(device: str) -> torch.device:
    """Resolve ``auto`` without requiring CUDA or MPS."""

    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_torch_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable small experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True, slots=True)
class WorldModelTrainingResult:
    """Training artifact summary."""

    best_checkpoint: Path
    history: tuple[dict[str, Any], ...]
    device: str


class WorldModelTrainer:
    """Train and validate a world model from project-native NumPy batches."""

    def __init__(
        self,
        model: SelectiveCommunicationWorldModel,
        train_dataset: TransitionDataset,
        validation_dataset: TransitionDataset,
        *,
        config: WorldModelTrainingConfig | None = None,
        normalizer: ObservationNormalizer | None = None,
    ) -> None:
        self.config = config or WorldModelTrainingConfig()
        if len(train_dataset) == 0:
            raise ValueError("train_dataset must contain at least one transition")
        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.normalizer = normalizer or train_dataset.normalizer
        self.device = resolve_device(self.config.device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.history: list[dict[str, Any]] = []
        self.best_validation_loss = float("inf")

    def _batch_to_tensors(self, batch: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        tensor_batch: dict[str, torch.Tensor] = {}
        for key, values in batch.items():
            if key in {"obs", "next_obs", "message_bits"}:
                tensor_batch[key] = torch.as_tensor(values, device=self.device, dtype=torch.float32)
            elif key in {
                "action",
                "request_action",
                "driving_action",
                "transmitted_bits",
            }:
                tensor_batch[key] = torch.as_tensor(values, device=self.device, dtype=torch.long)
            elif key in {
                "reward",
                "physical_reward",
                "driving_reward",
                "communication_cost",
            }:
                tensor_batch[key] = torch.as_tensor(values, device=self.device, dtype=torch.float32)
            elif key in {
                "collision",
                "ttc_violation",
                "gap_violation",
                "terminated",
                "truncated",
            }:
                tensor_batch[key] = torch.as_tensor(values, device=self.device, dtype=torch.float32)
        return tensor_batch

    def _loss(self, batch: dict[str, np.ndarray]) -> WorldModelLoss:
        return self.model.compute_loss(
            self._batch_to_tensors(batch),
            dynamics_weight=self.config.dynamics_loss_weight,
            reward_weight=self.config.reward_loss_weight,
            safety_weight=self.config.safety_loss_weight,
            termination_weight=self.config.termination_loss_weight,
        )

    def _run_epoch(
        self,
        dataset: TransitionDataset,
        *,
        training: bool,
        seed: int,
    ) -> dict[str, float]:
        self.model.train(training)
        totals = {"total": 0.0, "dynamics": 0.0, "reward": 0.0, "safety": 0.0, "termination": 0.0}
        count = 0
        batches = dataset.iter_batches(
            self.config.batch_size,
            shuffle=training,
            seed=seed,
        )
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in batches:
                loss = self._loss(batch)
                batch_size = len(batch["obs"])
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.total.backward()
                    if self.config.gradient_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip_norm
                        )
                    self.optimizer.step()
                values = loss.to_mapping()
                count += batch_size
                for key in totals:
                    totals[key] += values[key] * batch_size
        return {key: value / max(count, 1) for key, value in totals.items()}

    def fit(self) -> WorldModelTrainingResult:
        """Train for the configured epochs and save the best checkpoint."""

        set_torch_seed(self.config.seed)
        checkpoint_dir = Path(self.config.checkpoint_dir)
        best_path = checkpoint_dir / "world_model_best.pt"
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_epoch(
                self.train_dataset,
                training=True,
                seed=self.config.seed + epoch,
            )
            validation_loss = self._run_epoch(
                self.validation_dataset,
                training=False,
                seed=self.config.seed,
            ) if len(self.validation_dataset) else train_loss
            record = {
                "epoch": epoch,
                "train": train_loss,
                "validation": validation_loss,
            }
            self.history.append(record)
            if validation_loss["total"] < self.best_validation_loss:
                self.best_validation_loss = validation_loss["total"]
                save_checkpoint(
                    best_path,
                    self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    config=self.config.to_mapping(),
                    normalizer=self.normalizer,
                    history=self.history,
                )
        return WorldModelTrainingResult(
            best_checkpoint=best_path,
            history=tuple(self.history),
            device=str(self.device),
        )


def train_world_model(
    bundle: DatasetBundle,
    *,
    config: WorldModelTrainingConfig | None = None,
) -> WorldModelTrainingResult:
    """Build and train a model from a Phase 11 dataset bundle."""

    config = config or WorldModelTrainingConfig()
    # Seed before constructing the model so parameter initialization is part of
    # the reproducible run, not only the mini-batch order.
    set_torch_seed(config.seed)
    model = SelectiveCommunicationWorldModel(
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
    )
    trainer = WorldModelTrainer(
        model,
        bundle.train,
        bundle.validation,
        config=config,
        normalizer=bundle.normalizer,
    )
    return trainer.fit()

