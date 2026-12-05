"""Simple message-aware planners used before the learned world model."""

from __future__ import annotations

import numpy as np

from selective_communication.agents.interfaces import DrivingPlanner
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.enums import (
    ConflictType,
    DistanceBin,
    GapTrend,
    NeighborIntent,
)
from selective_communication.domain.messages import Message
from selective_communication.domain.observations import LocalObservation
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
        if message.is_unknown and self._visible_gap_is_ambiguous(observation):
            return DrivingAction.DECELERATE
        return self.policy.select_action(observation)

    def _visible_gap_is_ambiguous(self, observation: np.ndarray) -> bool:
        local = LocalObservation.from_array(observation)
        if local.ego_lane_index == local.target_lane_index:
            return False
        minimum_gap = min(local.target_front_distance, local.target_rear_distance)
        threshold = self.policy.safe_gap_threshold
        return threshold <= minimum_gap < 3.0 * threshold


class MessageAwareSafetyPlanner:
    """A deterministic pre-learning planner that reacts to conflict replies."""

    def __init__(self, policy: HeuristicDrivingPolicy | None = None) -> None:
        self.policy = policy or HeuristicDrivingPolicy()
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        self.messages_seen.append(message)
        if message.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            return self._time_critical_action(message)
        if message.is_unknown and self._visible_gap_is_ambiguous(observation):
            # Without a reply, leave a larger margin around a time-critical
            # merge. A truthful intent message can justify a timely decision,
            # while the no-information baseline remains safety-first.
            return DrivingAction.DECELERATE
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
        time_messages = tuple(
            message
            for message in messages
            if message.conflict_type is ConflictType.TIME_CRITICAL_MERGE
        )
        if any(
            message.intent in (NeighborIntent.ACCELERATE, NeighborIntent.LANE_CHANGE)
            for message in time_messages
        ):
            return DrivingAction.DECELERATE
        if any(message.intent is NeighborIntent.YIELD for message in time_messages):
            return DrivingAction.CHANGE_LANE
        if any(
            message.conflict_type in (ConflictType.CLOSING_GAP, ConflictType.INCOMING_MERGE)
            and self._message_indicates_risk(message)
            for message in messages
        ):
            return DrivingAction.DECELERATE
        return self.policy.select_action(observation)

    @staticmethod
    def _message_indicates_risk(message: Message) -> bool:
        """Treat only near or closing ordinary conflicts as immediate risk."""

        return message.distance_bin is DistanceBin.NEAR or message.gap_trend is GapTrend.CLOSING

    @staticmethod
    def _time_critical_action(message: Message) -> DrivingAction:
        if message.intent is NeighborIntent.YIELD:
            return DrivingAction.CHANGE_LANE
        if message.intent in (NeighborIntent.ACCELERATE, NeighborIntent.LANE_CHANGE):
            return DrivingAction.DECELERATE
        return DrivingAction.KEEP_SPEED

    def _visible_gap_is_ambiguous(self, observation: np.ndarray) -> bool:
        local = LocalObservation.from_array(observation)
        if local.ego_lane_index == local.target_lane_index:
            return False
        return min(local.target_front_distance, local.target_rear_distance) < (
            3.0 * self.policy.safe_gap_threshold
        )


class OracleSafetyPlanner:
    """Planner allowed to use true hidden information in the oracle experiment."""

    def __init__(self, provider: OracleInformationProvider) -> None:
        self.provider = provider
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del observation, message
        hidden = self.provider.hidden_state()
        if hidden.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            front_intent = hidden.front_intent
            rear_intent = hidden.rear_intent
            if rear_intent in (NeighborIntent.ACCELERATE, NeighborIntent.LANE_CHANGE):
                return DrivingAction.DECELERATE
            if front_intent is NeighborIntent.YIELD:
                return DrivingAction.CHANGE_LANE
            return DrivingAction.KEEP_SPEED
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
