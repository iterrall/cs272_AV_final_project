"""Simple message-aware planners used before the learned world model."""

from __future__ import annotations

import numpy as np

from selective_communication.agents.interfaces import DrivingPlanner
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.enums import ConflictType
from selective_communication.domain.messages import Message
from selective_communication.environment.communication_channel import NeighborResponse
from selective_communication.environment.oracle import OracleInformationProvider

from .heuristic_policy import HeuristicDrivingPolicy


class HeuristicDrivingPlanner:
    """Adapter that lets the Phase 5 heuristic participate in the decision loop."""

    def __init__(self, policy: HeuristicDrivingPolicy | None = None) -> None:
        self.policy = policy or HeuristicDrivingPolicy()
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        self.messages_seen.append(message)
        return self.policy.select_action(observation)


class MessageAwareSafetyPlanner:
    """A deterministic pre-learning planner that reacts to conflict replies."""

    def __init__(self, policy: HeuristicDrivingPolicy | None = None) -> None:
        self.policy = policy or HeuristicDrivingPolicy()
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        self.messages_seen.append(message)
        if message.conflict_type in (ConflictType.CLOSING_GAP, ConflictType.INCOMING_MERGE):
            return DrivingAction.DECELERATE
        return self.policy.select_action(observation)

    def plan_full(
        self,
        observation: np.ndarray,
        responses: tuple[NeighborResponse, ...],
    ) -> DrivingAction:
        """Use every reply supplied by the full-communication benchmark."""

        messages = tuple(response.message for response in responses)
        self.messages_seen.extend(messages)
        if any(
            message.conflict_type in (ConflictType.CLOSING_GAP, ConflictType.INCOMING_MERGE)
            for message in messages
        ):
            return DrivingAction.DECELERATE
        return self.policy.select_action(observation)


class OracleSafetyPlanner:
    """Planner allowed to use true hidden information in the oracle experiment."""

    def __init__(self, provider: OracleInformationProvider) -> None:
        self.provider = provider
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del observation, message
        oracle_message = self.provider.conflict_message()
        self.messages_seen.append(oracle_message)
        if oracle_message.conflict_type in (
            ConflictType.CLOSING_GAP,
            ConflictType.INCOMING_MERGE,
        ):
            return DrivingAction.DECELERATE
        return DrivingAction.KEEP_SPEED


class CyclicDrivingPlanner:
    """Cycle through all driving actions for deterministic dataset coverage."""

    def __init__(self) -> None:
        self._index = 0

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del observation, message
        action = DrivingAction(self._index % len(DrivingAction))
        self._index += 1
        return action


def validate_planner(
    planner: DrivingPlanner, observation: np.ndarray, message: Message
) -> DrivingAction:
    """Call a planner and normalize its result at one boundary."""

    action = planner.plan(observation, message)
    try:
        return DrivingAction(int(action))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Planner produced an invalid driving action: {action}") from error
