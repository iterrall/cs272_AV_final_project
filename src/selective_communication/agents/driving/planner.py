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
            local = LocalObservation.from_array(observation)
            if local.ego_lane_index == local.target_lane_index:
                return DrivingAction.KEEP_SPEED
            if message.intent is NeighborIntent.YIELD:
                # a YIELD reply is permission to merge, not necessarily
                # a command to merge through an unsafe current gap.
                return self._action_with_yield_permission(local)
            return self._time_critical_action(message)
        if message.is_unknown and self._visible_gap_is_ambiguous(observation):
            # Without a reply, leave a larger margin around a time-critical
            # merge. A truthful intent message can justify a timely decision,
            # while the no-information baseline remains safety-first.
            return DrivingAction.DECELERATE
        if message.conflict_type in (ConflictType.CLOSING_GAP, ConflictType.INCOMING_MERGE):
            # A truthful conflict reply identifies the risk; it is not itself
            # a command to brake indefinitely. Reuse the visible-geometry
            # safety policy so a known conflict can authorize a safe merge,
            # while an actually unsafe gap still produces DECELERATE.
            if message.distance_bin is DistanceBin.NEAR:
                return DrivingAction.DECELERATE
            return self.policy.select_action(observation)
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
            # Full communication provides more information, but it does not
            # make a currently unsafe physical gap safe.  Preserve the same
            # geometry check used for a single YIELD reply.
            return self._action_with_yield_permission(
                LocalObservation.from_array(observation)
            )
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

    def _action_with_yield_permission(self, local: LocalObservation) -> DrivingAction:
        """Use a yield reply only when the currently visible gap is safe."""

        if local.ego_lane_index == local.target_lane_index:
            return DrivingAction.KEEP_SPEED
        if min(local.target_front_distance, local.target_rear_distance) < (
            self.policy.safe_gap_threshold
        ):
            return DrivingAction.DECELERATE
        return self.policy.select_action(local)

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


class PerfectInformationSafetyPlanner:
    """Explicit privileged-information baseline for debugging only."""

    def __init__(
        self,
        provider: OracleInformationProvider,
        policy: HeuristicDrivingPolicy | None = None,
    ) -> None:
        self.provider = provider
        self.policy = policy or HeuristicDrivingPolicy()
        self.local_planner = HeuristicDrivingPlanner(self.policy)
        self.messages_seen: list[Message] = []

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del message
        hidden = self.provider.hidden_state()
        if hidden.conflict_type is ConflictType.TIME_CRITICAL_MERGE:
            front_intent = hidden.front_intent
            rear_intent = hidden.rear_intent
            rear_is_aggressive = rear_intent in (
                NeighborIntent.ACCELERATE,
                NeighborIntent.LANE_CHANGE,
            )
            if (
                front_intent is NeighborIntent.ACCELERATE
                and rear_intent is NeighborIntent.YIELD
            ):
                local = LocalObservation.from_array(observation)
                if min(local.target_front_distance, local.target_rear_distance) >= (
                    2.0 * self.policy.safe_gap_threshold
                ):
                    return DrivingAction.CHANGE_LANE
                # hidden intent does not make an initially unsafe gap safe.
                # local geometry chooses the merge timing in this
                # favorable case, while retaining the intent as context.
                return self.local_planner.plan(observation, Message.unknown())
            if front_intent is NeighborIntent.YIELD and not rear_is_aggressive:
                local = LocalObservation.from_array(observation)
                if min(local.target_front_distance, local.target_rear_distance) >= (
                    2.0 * self.policy.safe_gap_threshold
                ):
                    return DrivingAction.CHANGE_LANE
                return self.local_planner.plan(observation, Message.unknown())
            local_action = self.local_planner.plan(observation, Message.unknown())
            if rear_is_aggressive and local_action is not DrivingAction.CHANGE_LANE:
                return DrivingAction.DECELERATE
            return local_action
        oracle_message = self.provider.conflict_message()
        self.messages_seen.append(oracle_message)
        if oracle_message.conflict_type in (
            ConflictType.CLOSING_GAP,
            ConflictType.INCOMING_MERGE,
        ) and oracle_message.distance_bin is DistanceBin.NEAR:
            # near conflicts remain conservative; medium/far conflicts use
            # the current local geometry to decide when to change lanes.
            return DrivingAction.DECELERATE
        return self.local_planner.plan(observation, Message.unknown())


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
