"""Small deterministic diagnostic for message-to-driving-action flow."""

from dataclasses import replace

import numpy as np
import pytest

from selective_communication.agents.driving import MessageAwareSafetyPlanner
from selective_communication.agents.request_policies import (
    CommunicationDecision,
    NoCommunicationRequestPolicy,
    RequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction, RequestAction
from selective_communication.domain.enums import (
    ConflictRole,
    ConflictType,
    DistanceBin,
    GapTrend,
    NeighborIntent,
)
from selective_communication.domain.messages import Message
from selective_communication.environment.communication_channel import (
    CommunicationChannel,
    CommunicationResult,
    NeighborResponse,
)
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest


class _FixedRequestPolicy:
    def __init__(self, action: RequestAction) -> None:
        self.action = action

    def select_request(self, observation: np.ndarray, rng: np.random.Generator):
        del observation, rng
        return CommunicationDecision.request(self.action)


class _RecordingFullPlanner:
    """Planner double that proves both full-communication replies arrive."""

    def __init__(self) -> None:
        self.responses = None

    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del observation, message
        return DrivingAction.KEEP_SPEED

    def plan_full(self, observation: np.ndarray, responses) -> DrivingAction:
        del observation
        self.responses = tuple(responses)
        return DrivingAction.KEEP_SPEED


class _PlanOnlyPlanner:
    def plan(self, observation: np.ndarray, message: Message) -> DrivingAction:
        del observation, message
        return DrivingAction.KEEP_SPEED


class _ContradictoryChannel:
    """Delegate the real channel, replacing only its received message."""

    def __init__(self, channel: CommunicationChannel, message: Message) -> None:
        self.channel = channel
        self.message = message

    def begin_decision_window(self) -> None:
        self.channel.begin_decision_window()

    def request(self, action: RequestAction) -> CommunicationResult:
        result = self.channel.request(action)
        return replace(result, message=self.message)


def _run_condition(
    scenario: ScenarioRequest,
    seed: int,
    policy: RequestPolicy,
    *,
    contradictory_message: Message | None = None,
) -> tuple[list[int], list[Message]]:
    env = LaneChangeEnv(
        EnvironmentConfig(communication_cost=0.0),
        scenario_request=scenario,
    )
    try:
        env.reset(seed=seed)
        real_channel = env.create_communication_channel()
        channel = (
            _ContradictoryChannel(real_channel, contradictory_message)
            if contradictory_message is not None
            else real_channel
        )
        planner = MessageAwareSafetyPlanner()
        coordinator = DecisionCoordinator(
            env=env,
            channel=channel,  # type: ignore[arg-type]
            planner=planner,
            reward_calculator=RewardCalculator(env.project_config),
        )
        rng = np.random.default_rng(seed)
        observation = env.observe()
        actions: list[int] = []
        messages: list[Message] = []
        for _ in range(3):
            decision = policy.select_request(observation, rng)
            result = coordinator.step(decision)
            actions.append(int(result.driving_action))
            messages.append(result.request.message)
            observation = result.next_observation
            if result.terminated or result.truncated:
                break
        return actions, messages
    finally:
        env.close()


@pytest.mark.parametrize("seed", [7, 19])
@pytest.mark.parametrize(
    "scenario",
    [
        ScenarioRequest(
            conflict_type=ConflictType.TIME_CRITICAL_MERGE,
            conflict_role=ConflictRole.FRONT,
            target_distance=20.0,
            relative_speed=0.0,
            background_vehicle_count=0,
            front_intent=NeighborIntent.ACCELERATE,
            rear_intent=NeighborIntent.YIELD,
        ),
        ScenarioRequest(
            conflict_type=ConflictType.TIME_CRITICAL_MERGE,
            conflict_role=ConflictRole.REAR,
            target_distance=20.0,
            relative_speed=0.0,
            background_vehicle_count=0,
            front_intent=NeighborIntent.YIELD,
            rear_intent=NeighborIntent.YIELD,
        ),
    ],
)
def test_messages_reach_planner_and_change_driving_actions(
    seed: int,
    scenario: ScenarioRequest,
) -> None:
    no_actions, no_messages = _run_condition(
        scenario, seed, NoCommunicationRequestPolicy()
    )
    front_actions, front_messages = _run_condition(
        scenario, seed, _FixedRequestPolicy(RequestAction.ASK_FRONT)
    )
    rear_actions, rear_messages = _run_condition(
        scenario, seed, _FixedRequestPolicy(RequestAction.ASK_REAR)
    )
    contradictory_actions, contradictory_messages = _run_condition(
        scenario,
        seed,
        _FixedRequestPolicy(RequestAction.ASK_FRONT),
        contradictory_message=Message.time_critical(
            NeighborIntent.YIELD
            if scenario.front_intent is not NeighborIntent.YIELD
            else NeighborIntent.ACCELERATE
        ),
    )

    assert no_messages[0].is_unknown
    assert front_messages[0].conflict_type is ConflictType.TIME_CRITICAL_MERGE
    assert rear_messages[0].conflict_type is ConflictType.TIME_CRITICAL_MERGE
    contradictory_intent = (
        NeighborIntent.YIELD
        if scenario.front_intent is not NeighborIntent.YIELD
        else NeighborIntent.ACCELERATE
    )
    assert contradictory_messages[0] == Message.time_critical(contradictory_intent)
    assert no_actions[0] != rear_actions[0]
    assert front_actions[0] != contradictory_actions[0]


def test_unknown_and_no_conflict_are_distinct_planner_inputs() -> None:
    planner = MessageAwareSafetyPlanner()
    observation = np.asarray([20.0, 0.0, 1.0, 20.0, 0.0, 20.0, 0.0, 0.0], dtype=np.float32)

    unknown_action = planner.plan(observation, Message.unknown())
    no_conflict_action = planner.plan(
        observation,
        Message.no_conflict(
            distance_bin=DistanceBin.FAR,
            gap_trend=GapTrend.STABLE,
        ),
    )

    assert unknown_action != no_conflict_action


def test_known_safe_ordinary_conflict_can_change_lane_but_unknown_stays_cautious() -> None:
    planner = MessageAwareSafetyPlanner()
    observation = np.asarray(
        [20.0, 0.0, 1.0, 500.0, 0.0, 20.0, 5.0, 0.0],
        dtype=np.float32,
    )
    unknown_action = planner.plan(observation, Message.unknown())
    known_action = planner.plan(
        observation,
        Message(
            conflict_type=ConflictType.CLOSING_GAP,
            distance_bin=DistanceBin.MEDIUM,
            gap_trend=GapTrend.CLOSING,
        ),
    )

    assert unknown_action is DrivingAction.DECELERATE
    assert known_action is DrivingAction.CHANGE_LANE


def test_selective_response_reaches_message_aware_planner() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=20.0,
        relative_speed=5.0,
        background_vehicle_count=0,
    )
    env = LaneChangeEnv(EnvironmentConfig(communication_cost=0.0), scenario_request=scenario)
    try:
        observation, _ = env.reset(seed=7)
        planner = MessageAwareSafetyPlanner()
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=planner,
            reward_calculator=RewardCalculator(env.project_config),
        )
        result = coordinator.step(RequestAction.ASK_REAR)

        assert result.request.message.conflict_type is ConflictType.CLOSING_GAP
        assert planner.messages_seen[-1] == result.request.message
        assert result.driving_action is DrivingAction.CHANGE_LANE
        assert result.metrics.collision is False
        del observation
    finally:
        env.close()


def test_near_closing_gap_reply_preserves_safe_braking_decision() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=5.0,
        relative_speed=0.0,
        background_vehicle_count=0,
    )
    env = LaneChangeEnv(EnvironmentConfig(communication_cost=0.0), scenario_request=scenario)
    try:
        observation, _ = env.reset(seed=7)
        planner = MessageAwareSafetyPlanner()
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=planner,
            reward_calculator=RewardCalculator(env.project_config),
        )
        result = coordinator.step(RequestAction.ASK_REAR)

        assert observation[5] == 5.0
        assert result.request.message.conflict_type is ConflictType.CLOSING_GAP
        assert result.request.message.distance_bin is DistanceBin.NEAR
        assert result.request.message.gap_trend is GapTrend.STABLE
        assert planner.messages_seen[-1] == result.request.message
        assert result.driving_action is DrivingAction.DECELERATE
        assert result.info["minimum_gap"] < env.project_config.safe_gap_threshold
        assert result.info["gap_violation"] is True
        assert result.info["ttc_violation"] is True
        assert result.metrics.lane_change_attempted is False
        assert result.metrics.lane_change_completed is False
        assert result.info["collision"] is False
    finally:
        env.close()


def test_full_planner_does_not_brake_for_a_far_opening_conflict() -> None:
    planner = MessageAwareSafetyPlanner()
    observation = np.asarray([20.0, 0.0, 1.0, 40.0, 0.0, 40.0, 0.0, 0.0], dtype=np.float32)

    action = planner.plan_full(
        observation,
        (
            NeighborResponse(
                role=ConflictRole.FRONT,
                vehicle_id="front",
                message=Message(
                    conflict_type=ConflictType.INCOMING_MERGE,
                    distance_bin=DistanceBin.FAR,
                    gap_trend=GapTrend.OPENING,
                ),
            ),
            NeighborResponse(
                role=ConflictRole.REAR,
                vehicle_id=None,
                message=Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE),
            ),
        ),
    )

    assert action is DrivingAction.CHANGE_LANE


def test_full_communication_passes_both_replies_to_the_driving_planner() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=20.0,
        relative_speed=0.0,
        background_vehicle_count=0,
    )
    env = LaneChangeEnv(EnvironmentConfig(communication_cost=0.0), scenario_request=scenario)
    planner = _RecordingFullPlanner()
    try:
        env.reset(seed=22)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=planner,
            reward_calculator=RewardCalculator(env.project_config),
        )
        result = coordinator.step(CommunicationDecision.full_information())

        assert result.request.full_communication
        assert planner.responses is not None
        assert len(planner.responses) == 2
        assert tuple(response.role for response in planner.responses) == (
            ConflictRole.FRONT,
            ConflictRole.REAR,
        )
    finally:
        env.close()


def test_full_communication_does_not_silently_fallback_to_one_message() -> None:
    env = LaneChangeEnv(EnvironmentConfig(communication_cost=0.0))
    try:
        env.reset(seed=22)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=_PlanOnlyPlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )

        with pytest.raises(TypeError, match=r"requires a planner\.plan_full"):
            coordinator.step(CommunicationDecision.full_information())
    finally:
        env.close()


def test_full_yield_reply_does_not_force_an_unsafe_lane_change() -> None:
    planner = MessageAwareSafetyPlanner()
    observation = np.asarray([20.0, 0.0, 1.0, 4.0, 0.0, 4.0, 0.0, 0.0], dtype=np.float32)
    action = planner.plan_full(
        observation,
        (
            NeighborResponse(
                role=ConflictRole.FRONT,
                vehicle_id="front",
                message=Message.time_critical(NeighborIntent.YIELD),
            ),
            NeighborResponse(
                role=ConflictRole.REAR,
                vehicle_id="rear",
                message=Message.time_critical(NeighborIntent.MAINTAIN),
            ),
        ),
    )

    assert action is DrivingAction.DECELERATE


def test_time_critical_summary_prefers_the_more_conservative_intent() -> None:
    responses = (
        NeighborResponse(
            role=ConflictRole.FRONT,
            vehicle_id="front",
            message=Message.time_critical(NeighborIntent.YIELD),
        ),
        NeighborResponse(
            role=ConflictRole.REAR,
            vehicle_id="rear",
            message=Message.time_critical(NeighborIntent.ACCELERATE),
        ),
    )

    summary = CommunicationChannel.aggregate_messages(responses)

    assert summary.intent is NeighborIntent.ACCELERATE
