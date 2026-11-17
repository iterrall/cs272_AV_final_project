"""A deterministic latent world model for the kinematic environment.

The model follows the supplied Lab 1 structure while adapting it to this
project's policy-safe vector observations and communication protocol:

``local observation -> latent``
``(latent, driving action, six-bit message) -> next latent, reward``

The safety and termination heads are auxiliary predictions used by the Phase
13 planner. An unknown message is encoded explicitly with the reserved six-bit
message representation; it is never silently converted to known no-conflict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.messages import Message

OBSERVATION_DIM = 8
MESSAGE_DIM = Message.ENCODED_WIDTH
NUM_ACTIONS = len(DrivingAction)


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass(frozen=True, slots=True)
class WorldModelPrediction:
    """One-step latent dynamics and auxiliary predictions."""

    next_latent: Tensor
    reward: Tensor
    collision_logit: Tensor
    ttc_violation_logit: Tensor
    gap_violation_logit: Tensor
    terminated_logit: Tensor
    truncated_logit: Tensor

    @property
    def safety_logits(self) -> Tensor:
        return torch.stack(
            [
                self.collision_logit,
                self.ttc_violation_logit,
                self.gap_violation_logit,
            ],
            dim=-1,
        )

    @property
    def termination_logits(self) -> Tensor:
        return torch.stack([self.terminated_logit, self.truncated_logit], dim=-1)


@dataclass(frozen=True, slots=True)
class WorldModelLoss:
    """Named loss components for transparent training logs."""

    total: Tensor
    dynamics: Tensor
    reward: Tensor
    safety: Tensor
    termination: Tensor

    def to_mapping(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu().item()),
            "dynamics": float(self.dynamics.detach().cpu().item()),
            "reward": float(self.reward.detach().cpu().item()),
            "safety": float(self.safety.detach().cpu().item()),
            "termination": float(self.termination.detach().cpu().item()),
        }


class SelectiveCommunicationWorldModel(nn.Module):
    """Small deterministic MLP world model for project-owned observations."""

    def __init__(
        self,
        *,
        observation_dim: int = OBSERVATION_DIM,
        message_dim: int = MESSAGE_DIM,
        num_actions: int = NUM_ACTIONS,
        latent_dim: int = 32,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if observation_dim <= 0 or message_dim <= 0 or num_actions <= 0:
            raise ValueError("model dimensions must be positive")
        if latent_dim <= 0 or hidden_dim <= 0:
            raise ValueError("latent_dim and hidden_dim must be positive")
        self.observation_dim = observation_dim
        self.message_dim = message_dim
        self.num_actions = num_actions
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.encoder = _mlp(observation_dim, hidden_dim, latent_dim)
        transition_input = latent_dim + num_actions + message_dim
        self.dynamics = _mlp(transition_input, hidden_dim, latent_dim)
        self.reward_head = _mlp(transition_input, hidden_dim, 1)
        self.safety_head = _mlp(transition_input, hidden_dim, 3)
        self.termination_head = _mlp(transition_input, hidden_dim, 2)

    @property
    def spec(self) -> dict[str, int]:
        """Return architecture metadata stored in checkpoints."""

        return {
            "observation_dim": self.observation_dim,
            "message_dim": self.message_dim,
            "num_actions": self.num_actions,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
        }

    def encode(self, observation: Tensor) -> Tensor:
        """Encode ``(batch, observation_dim)`` into latent state."""

        observation = self._batch_tensor(observation, self.observation_dim, "observation")
        return self.encoder(observation.float())

    def _prepare_action(
        self,
        action: Tensor | np.ndarray | int,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        if isinstance(action, Tensor):
            values = action.to(device=device, dtype=torch.long)
        else:
            values = torch.as_tensor(action, device=device, dtype=torch.long)
        if values.ndim == 0:
            values = values.repeat(batch_size)
        if values.ndim != 1 or values.shape[0] != batch_size:
            raise ValueError(f"action must have shape ({batch_size},)")
        if torch.any(values < 0) or torch.any(values >= self.num_actions):
            raise ValueError("action contains an invalid driving action")
        return values

    def _prepare_message(
        self,
        message: Message | Tensor | np.ndarray | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        if message is None:
            values: Tensor | np.ndarray = torch.as_tensor(
                Message.unknown().encode(), device=device, dtype=torch.float32
            )
        elif isinstance(message, Message):
            values = torch.as_tensor(message.encode(), device=device, dtype=torch.float32)
        elif isinstance(message, Tensor):
            values = message.to(device=device, dtype=torch.float32)
        else:
            values = np.asarray(message, dtype=np.float32)
            values = torch.as_tensor(values, device=device, dtype=torch.float32)
        if values.ndim == 1:
            if values.shape[0] != self.message_dim:
                raise ValueError(f"message must have width {self.message_dim}")
            values = values.unsqueeze(0).repeat(batch_size, 1)
        if values.shape != (batch_size, self.message_dim):
            raise ValueError(f"message must have shape ({batch_size}, {self.message_dim})")
        if torch.any((values != 0) & (values != 1)):
            raise ValueError("message must contain binary encoded message bits")
        return values

    @staticmethod
    def _batch_tensor(values: Tensor, width: int, name: str) -> Tensor:
        if values.ndim == 1:
            values = values.unsqueeze(0)
        if values.ndim != 2 or values.shape[-1] != width:
            raise ValueError(f"{name} must have shape (batch, {width})")
        return values

    def _transition_inputs(
        self,
        latent: Tensor,
        action: Tensor | np.ndarray | int,
        message: Message | Tensor | np.ndarray | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent must have shape (batch, {self.latent_dim})")
        action_values = self._prepare_action(action, latent.shape[0], latent.device)
        message_values = self._prepare_message(message, latent.shape[0], latent.device)
        action_one_hot = F.one_hot(action_values, num_classes=self.num_actions).float()
        inputs = torch.cat([latent, action_one_hot, message_values], dim=-1)
        return inputs, action_values, message_values

    def predict_from_latent(
        self,
        latent: Tensor,
        action: Tensor | np.ndarray | int,
        message: Message | Tensor | np.ndarray | None = None,
    ) -> WorldModelPrediction:
        """Predict one step from an existing latent state."""

        inputs, _, _ = self._transition_inputs(latent, action, message)
        safety = self.safety_head(inputs)
        termination = self.termination_head(inputs)
        return WorldModelPrediction(
            next_latent=self.dynamics(inputs),
            reward=self.reward_head(inputs).squeeze(-1),
            collision_logit=safety[:, 0],
            ttc_violation_logit=safety[:, 1],
            gap_violation_logit=safety[:, 2],
            terminated_logit=termination[:, 0],
            truncated_logit=termination[:, 1],
        )

    def forward(
        self,
        observation: Tensor,
        action: Tensor | np.ndarray | int,
        message: Message | Tensor | np.ndarray | None = None,
    ) -> WorldModelPrediction:
        """Encode an observation and predict one transition."""

        latent = self.encode(observation)
        return self.predict_from_latent(latent, action, message)

    @torch.no_grad()
    def imagine(
        self,
        observation: Tensor,
        actions: Tensor | np.ndarray,
        messages: Message | Tensor | np.ndarray | None = None,
    ) -> dict[str, Tensor]:
        """Roll action/message sequences through the model without the simulator."""

        observation = self._batch_tensor(observation, self.observation_dim, "observation")
        action_values = torch.as_tensor(actions, device=observation.device, dtype=torch.long)
        if action_values.ndim == 1:
            action_values = action_values.unsqueeze(0)
        if action_values.ndim != 2 or action_values.shape[0] != observation.shape[0]:
            raise ValueError("actions must have shape (batch, horizon)")
        batch_size, horizon = action_values.shape
        latent = self.encode(observation)
        latents = [latent]
        predictions: list[WorldModelPrediction] = []
        for step in range(horizon):
            step_message = self._message_for_horizon(
                messages,
                batch_size,
                horizon,
                step,
                observation.device,
            )
            prediction = self.predict_from_latent(latent, action_values[:, step], step_message)
            predictions.append(prediction)
            latent = prediction.next_latent
            latents.append(latent)
        if not predictions:
            empty = observation.new_empty((batch_size, 0))
            return {
                "latents": torch.stack(latents, dim=1),
                "rewards": empty,
                "safety_logits": observation.new_empty((batch_size, 0, 3)),
                "termination_logits": observation.new_empty((batch_size, 0, 2)),
            }
        return {
            "latents": torch.stack(latents, dim=1),
            "rewards": torch.stack([item.reward for item in predictions], dim=1),
            "safety_logits": torch.stack([item.safety_logits for item in predictions], dim=1),
            "termination_logits": torch.stack(
                [item.termination_logits for item in predictions], dim=1
            ),
        }

    def _message_for_horizon(
        self,
        messages: Message | Tensor | np.ndarray | None,
        batch_size: int,
        horizon: int,
        step: int,
        device: torch.device,
    ) -> Tensor:
        if messages is None or isinstance(messages, Message):
            return self._prepare_message(messages, batch_size, device)
        values = torch.as_tensor(messages, device=device, dtype=torch.float32)
        if values.ndim == 1:
            return self._prepare_message(values, batch_size, device)
        if values.ndim == 2:
            return self._prepare_message(values, batch_size, device)
        if values.ndim == 3 and values.shape == (batch_size, horizon, self.message_dim):
            return self._prepare_message(values[:, step, :], batch_size, device)
        raise ValueError(
            "messages must be a Message, (message_width,), (batch, message_width), "
            "or (batch, horizon, message_width)"
        )

    def compute_loss(
        self,
        batch: dict[str, Tensor],
        *,
        dynamics_weight: float = 1.0,
        reward_weight: float = 1.0,
        safety_weight: float = 1.0,
        termination_weight: float = 1.0,
    ) -> WorldModelLoss:
        """Compute Lab 1-style latent, driving-reward, and auxiliary losses.

        ``driving_reward`` is preferred over net reward because communication
        cost belongs to the request-policy decision and must not be repeatedly
        charged at every imagined MPC horizon step.
        """

        observation = batch["obs"].float()
        next_observation = batch["next_obs"].float()
        action = batch["action"].long()
        message = batch["message_bits"].float()
        prediction = self(observation, action, message)
        target_latent = self.encode(next_observation).detach()
        dynamics_loss = F.mse_loss(prediction.next_latent, target_latent)
        # Communication cost is controlled by the request policy and must not
        # be charged repeatedly inside imagined driving rollouts.  Prefer the
        # separated driving reward; retain the net-reward fallback for older
        # hand-built fixtures.
        reward_target = (
            batch["driving_reward"] if "driving_reward" in batch else batch["reward"]
        )
        reward_loss = F.mse_loss(prediction.reward, reward_target.float())
        safety_target = torch.stack(
            [
                batch["collision"].float(),
                batch["ttc_violation"].float(),
                batch["gap_violation"].float(),
            ],
            dim=-1,
        )
        termination_target = torch.stack(
            [batch["terminated"].float(), batch["truncated"].float()], dim=-1
        )
        safety_loss = F.binary_cross_entropy_with_logits(
            prediction.safety_logits, safety_target
        )
        termination_loss = F.binary_cross_entropy_with_logits(
            prediction.termination_logits, termination_target
        )
        total = (
            dynamics_weight * dynamics_loss
            + reward_weight * reward_loss
            + safety_weight * safety_loss
            + termination_weight * termination_loss
        )
        return WorldModelLoss(total, dynamics_loss, reward_loss, safety_loss, termination_loss)

