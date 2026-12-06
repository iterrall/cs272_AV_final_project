"""Random-shooting MPC using the Phase 12 learned world model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from selective_communication.data.dataset import ObservationNormalizer
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.messages import Message
from selective_communication.environment.communication_channel import (
    CommunicationChannel,
    NeighborResponse,
)
from selective_communication.world_model.model import SelectiveCommunicationWorldModel


@dataclass(frozen=True, slots=True)
class MPCConfig:
    """Configuration for one-step-execution random-shooting MPC."""

    num_sequences: int = 64
    horizon: int = 6
    discount: float = 0.99
    collision_penalty: float = 5.0
    ttc_penalty: float = 1.0
    gap_penalty: float = 1.0
    termination_penalty: float = 2.0
    unknown_message_penalty: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_sequences <= 0 or self.horizon <= 0:
            raise ValueError("num_sequences and horizon must be positive")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        for name, value in (
            ("collision_penalty", self.collision_penalty),
            ("ttc_penalty", self.ttc_penalty),
            ("gap_penalty", self.gap_penalty),
            ("termination_penalty", self.termination_penalty),
            ("unknown_message_penalty", self.unknown_message_penalty),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


class RandomShootingMPC:
    """Plan in latent space, execute the first action, and replan next step."""

    def __init__(
        self,
        world_model: SelectiveCommunicationWorldModel,
        *,
        normalizer: ObservationNormalizer | None = None,
        config: MPCConfig | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config or MPCConfig()
        self.normalizer = normalizer
        self.device = (
            torch.device(device)
            if device is not None
            else next(world_model.parameters()).device
        )
        self.world_model = world_model.to(self.device).eval()
        if self.world_model.num_actions != len(DrivingAction):
            raise ValueError("The world model must expose the four project driving actions")
        self.rng = np.random.default_rng(self.config.seed)
        self.plan_calls = 0
        self.last_predicted_return: float | None = None
        self.last_planning_score: float | None = None
        self.last_action_sequence: np.ndarray | None = None
        self.last_message_was_unknown = False
        self.last_full_messages: tuple[Message, ...] = ()

    def _prepare_observation(self, observation: np.ndarray) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.world_model.observation_dim,):
            raise ValueError(
                "observation must have shape "
                f"({self.world_model.observation_dim},), got {values.shape}"
            )
        if self.normalizer is not None:
            values = self.normalizer.transform(values)
        return values

    @staticmethod
    def _message_or_unknown(message: Message | None) -> Message:
        return Message.unknown() if message is None else message

    @torch.no_grad()
    def plan(self, observation: np.ndarray, message: Message | None = None) -> DrivingAction:
        """Return only the first action from the best imagined sequence."""

        current_message = self._message_or_unknown(message)
        self.last_message_was_unknown = current_message.is_unknown
        current_observation = self._prepare_observation(observation)
        actions = self.rng.integers(
            0,
            self.world_model.num_actions,
            size=(self.config.num_sequences, self.config.horizon),
            dtype=np.int64,
        )
        message_bits = np.asarray(current_message.encode(), dtype=np.float32)
        messages = np.broadcast_to(
            message_bits,
            (self.config.num_sequences, self.config.horizon, len(message_bits)),
        ).copy()
        observation_batch = np.repeat(
            current_observation[None, :], self.config.num_sequences, axis=0
        )
        imagined = self.world_model.imagine(
            torch.as_tensor(observation_batch, device=self.device),
            torch.as_tensor(actions, device=self.device),
            torch.as_tensor(messages, device=self.device),
        )
        rewards = imagined["rewards"]
        safety_probabilities = torch.sigmoid(imagined["safety_logits"])
        termination_probabilities = torch.sigmoid(imagined["termination_logits"])
        discounts = torch.pow(
            torch.full(
                (self.config.horizon,),
                self.config.discount,
                device=self.device,
                dtype=rewards.dtype,
            ),
            torch.arange(self.config.horizon, device=self.device),
        )
        score_by_step = rewards.clone()
        score_by_step -= self.config.collision_penalty * safety_probabilities[:, :, 0]
        score_by_step -= self.config.ttc_penalty * safety_probabilities[:, :, 1]
        score_by_step -= self.config.gap_penalty * safety_probabilities[:, :, 2]
        score_by_step -= self.config.termination_penalty * termination_probabilities[:, :, 0]
        if current_message.is_unknown:
            score_by_step -= self.config.unknown_message_penalty
        scores = (score_by_step * discounts).sum(dim=1)
        predicted_returns = (rewards * discounts).sum(dim=1)
        best_index = int(torch.argmax(scores).item())
        self.last_action_sequence = actions[best_index].copy()
        self.last_predicted_return = float(predicted_returns[best_index].item())
        self.last_planning_score = float(scores[best_index].item())
        self.plan_calls += 1
        return DrivingAction(int(self.last_action_sequence[0]))

    def act(self, observation: np.ndarray, message: Message | None = None) -> DrivingAction:
        """Alias matching common planner terminology."""

        return self.plan(observation, message)

    def plan_full(
        self,
        observation: np.ndarray,
        responses: Sequence[NeighborResponse],
    ) -> DrivingAction:
        """Plan after receiving every full-communication response.

        The current checkpoint schema accepts one six-bit message, so the MPC
        still needs a compatibility summary.  Keeping this as an explicit
        method is important: the coordinator must not silently discard one of
        the full-communication replies.  The original responses are retained
        for diagnostics, while ``aggregate_messages`` performs the documented
        conservative reduction for the legacy model input.
        """

        full_messages = tuple(response.message for response in responses)
        if not full_messages:
            raise ValueError("Full communication must provide at least one response")
        self.last_full_messages = full_messages
        summary = CommunicationChannel.aggregate_messages(tuple(responses))
        return self.plan(observation, summary)


ModelBasedDrivingPlanner = RandomShootingMPC

