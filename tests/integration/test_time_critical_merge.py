"""Integration tests for hidden-intent timing and deadline outcomes."""

import numpy as np

from selective_communication.agents.driving.planner import (
    HeuristicDrivingPlanner,
    MessageAwareSafetyPlanner,
    PerfectInformationSafetyPlanner,
)
from selective_communication.agents.request_policies import CommunicationDecision
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction, RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType, NeighborIntent
from selective_communication.domain.messages import Message
from selective_communication.domain.observations import LocalObservation
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.oracle import OracleInformationProvider
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest
from selective_communication.evaluation.oracle_experiment import run_oracle_experiment


class _AlwaysChangePlanner:
    def plan(self, observation, message):
        del observation, message
        return DrivingAction.CHANGE_LANE

    def plan_full(self, observation, responses):
        del observation, responses
        return DrivingAction.CHANGE_LANE


def _request(
    front: NeighborIntent,
    rear: NeighborIntent,
    *,
    distance: float = 20.0,
    deadline: int = 5,
) -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=distance,
        relative_speed=0.0,
        background_vehicle_count=0,
        front_intent=front,
        rear_intent=rear,
        merge_deadline_steps=deadline,
        merge_window_start_step=0,
        merge_window_end_step=deadline,
    )


def test_paired_hidden_worlds_have_equal_local_observations() -> None:
    config = EnvironmentConfig(time_critical_episode_duration_seconds=8.0)
    first = LaneChangeEnv(
        config,
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.MAINTAIN),
        debug=True,
    )
    second = LaneChangeEnv(
        config,
        scenario_request=_request(NeighborIntent.ACCELERATE, NeighborIntent.LANE_CHANGE),
        debug=True,
    )
    try:
        first_observation, first_info = first.reset(seed=22)
        second_observation, second_info = second.reset(seed=22)

        np.testing.assert_array_equal(first_observation, second_observation)
        assert first.debug_hidden_state().front_intent is NeighborIntent.YIELD
        assert second.debug_hidden_state().front_intent is NeighborIntent.ACCELERATE
        assert "front_intent" not in first_info
        assert "rear_intent" not in first_info
    finally:
        first.close()
        second.close()


def test_front_and_rear_queries_return_the_matching_hidden_intent() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.ACCELERATE),
    )
    try:
        env.reset(seed=23)
        channel = env.create_communication_channel()
        channel.begin_decision_window()
        front = channel.request(RequestAction.ASK_FRONT)

        channel.begin_decision_window()
        rear = channel.request(RequestAction.ASK_REAR)

        assert front.message.intent is NeighborIntent.YIELD
        assert rear.message.intent is NeighborIntent.ACCELERATE
        assert front.queried_vehicle_id == "conflict-front"
        assert rear.queried_vehicle_id == "conflict-rear"
    finally:
        env.close()


def test_full_communication_pays_for_and_records_both_intent_messages() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(communication_cost=0.1, time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.ACCELERATE),
    )
    try:
        env.reset(seed=231)
        channel = env.create_communication_channel()
        channel.begin_decision_window()
        result = channel.request_all()

        assert result.full_communication
        assert result.requested_slots == 2
        assert result.transmitted_bits == 12
        assert result.cost == 0.2
        assert [response.message.intent for response in result.responses] == [
            NeighborIntent.YIELD,
            NeighborIntent.ACCELERATE,
        ]
    finally:
        env.close()


def test_oracle_can_inspect_intents_only_through_the_explicit_boundary() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.MAINTAIN),
        debug=True,
    )
    try:
        _, info = env.reset(seed=232)
        provider = OracleInformationProvider(env, env.project_config)

        assert "front_intent" not in info
        front, rear = provider.intent_messages()
        assert front.intent is NeighborIntent.YIELD
        assert rear.intent is NeighborIntent.MAINTAIN
    finally:
        env.close()


def test_oracle_uses_hidden_intent_to_complete_the_merge_without_more_collisions() -> None:
    comparison = run_oracle_experiment(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        seed=242,
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.MAINTAIN),
        max_steps=1,
    )

    assert not comparison.no_information.task_success
    assert comparison.oracle.task_success
    assert comparison.oracle.collision_count <= comparison.no_information.collision_count
    assert comparison.oracle_improves_task_without_more_collisions


def test_oracle_completes_feasible_hidden_intent_merges_before_deadline() -> None:
    cases = (
        (NeighborIntent.ACCELERATE, NeighborIntent.YIELD, 8),
        (NeighborIntent.YIELD, NeighborIntent.MAINTAIN, 7),
    )
    for front_intent, rear_intent, seed in cases:
        env = LaneChangeEnv(
            EnvironmentConfig(
                communication_cost=0.0,
                time_critical_episode_duration_seconds=8.0,
            ),
            scenario_request=_request(front_intent, rear_intent),
            debug=True,
        )
        try:
            env.reset(seed=seed)
            provider = OracleInformationProvider(env, env.project_config)
            coordinator = DecisionCoordinator(
                env=env,
                channel=env.create_communication_channel(),
                planner=PerfectInformationSafetyPlanner(provider),
                reward_calculator=RewardCalculator(env.project_config),
            )

            for _ in range(5):
                result = coordinator.step(RequestAction.NO_REQUEST)
                if result.terminated or result.truncated:
                    break

            metrics = coordinator.episode_metrics
            assert metrics.task_success
            assert metrics.collision_count == 0
            assert metrics.safe_lane_change_count > 0
        finally:
            env.close()


def test_oracle_experiment_exact_accelerate_yield_preserves_unsafe_completion() -> None:
    """The sweep case must not reclassify an unsafe completion as a safe merge."""
    comparison = run_oracle_experiment(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        seed=8,
        scenario_request=ScenarioRequest(
            conflict_type=ConflictType.TIME_CRITICAL_MERGE,
            conflict_role=ConflictRole.FRONT,
            target_distance=10.0,
            relative_speed=5.0,
            background_vehicle_count=0,
            front_intent=NeighborIntent.ACCELERATE,
            rear_intent=NeighborIntent.YIELD,
            merge_deadline_steps=5,
            merge_window_start_step=0,
            merge_window_end_step=5,
        ),
        max_steps=5,
    )

    assert comparison.oracle.collision_count == 0
    assert not comparison.oracle.task_success
    assert comparison.oracle.safe_lane_change_count == 0
    assert comparison.oracle.unsafe_lane_change_count == 1

    hidden_intent_comparison = run_oracle_experiment(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        seed=242,
        scenario_request=_request(
            NeighborIntent.YIELD,
            NeighborIntent.MAINTAIN,
            distance=20.0,
        ),
        max_steps=1,
    )
    assert hidden_intent_comparison.oracle.task_success
    assert not hidden_intent_comparison.no_information.task_success


def test_oracle_hidden_intent_changes_action_when_it_is_decision_relevant() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(
            NeighborIntent.YIELD,
            NeighborIntent.MAINTAIN,
            distance=20.0,
        ),
        debug=True,
    )
    try:
        observation, _ = env.reset(seed=8)
        oracle = PerfectInformationSafetyPlanner(OracleInformationProvider(env, env.project_config))
        no_information = HeuristicDrivingPlanner()

        assert no_information.plan(observation, Message.unknown()) is DrivingAction.DECELERATE
        assert oracle.plan(observation, Message.unknown()) is DrivingAction.CHANGE_LANE
    finally:
        env.close()


def test_oracle_seed_eight_reports_safety_benefit_separately() -> None:
    comparison = run_oracle_experiment(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        seed=8,
        scenario_request=_request(
            NeighborIntent.YIELD,
            NeighborIntent.MAINTAIN,
            distance=20.0,
        ),
        max_steps=5,
    )

    assert comparison.oracle_improves_task_without_more_collisions
    assert comparison.oracle_improves_safety_without_harming_task
    assert comparison.oracle_improves_return
    assert comparison.oracle_has_pareto_benefit
    assert comparison.oracle_has_meaningful_benefit


def test_full_communication_baseline_records_requests_and_safe_merge() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(
            NeighborIntent.YIELD,
            NeighborIntent.MAINTAIN,
            distance=20.0,
        ),
    )
    try:
        env.reset(seed=8)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )
        result = coordinator.step(CommunicationDecision.full_information())
        metrics = coordinator.episode_metrics

        assert result.request.full_communication
        assert metrics.request_count == 2
        assert metrics.full_communication_count == 1
        assert metrics.transmitted_bits > 0
        assert metrics.communication_cost == 2 * env.project_config.communication_cost
        assert metrics.collision_count == 0
        assert metrics.safe_lane_change_count == 1
        assert metrics.merge_success_count == 1
        assert metrics.task_success
    finally:
        env.close()


def test_unsafe_lane_change_penalty_is_charged_once_per_completed_event() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=5.0,
        relative_speed=5.0,
        background_vehicle_count=0,
        front_intent=NeighborIntent.YIELD,
        rear_intent=NeighborIntent.MAINTAIN,
        merge_deadline_steps=5,
        merge_window_start_step=0,
        merge_window_end_step=0,
    )
    env = LaneChangeEnv(
        EnvironmentConfig(
            communication_cost=0.0,
            time_critical_episode_duration_seconds=8.0,
        ),
        scenario_request=scenario,
    )
    try:
        env.reset(seed=8)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=_AlwaysChangePlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )

        for _ in range(3):
            result = coordinator.step(CommunicationDecision.full_information())
            if result.terminated or result.truncated:
                break

        assert coordinator.episode_metrics.unsafe_lane_change_count == 1
    finally:
        env.close()


def test_communication_can_avoid_collision_without_claiming_task_success() -> None:
    comparison = run_oracle_experiment(
        EnvironmentConfig(episode_duration_seconds=3.0),
        seed=22,
        scenario_request=ScenarioRequest(
            conflict_type=ConflictType.CLOSING_GAP,
            conflict_role=ConflictRole.REAR,
            target_distance=5.0,
            relative_speed=0.0,
            background_vehicle_count=0,
        ),
        max_steps=3,
    )

    assert comparison.no_information.steps == 1
    assert comparison.no_information.collision_count == 1
    assert comparison.oracle.collision_count == 0
    assert comparison.oracle.request_count == 0
    assert comparison.oracle.lane_change_attempt_count == 0
    assert comparison.oracle.lane_change_completed_count == 0
    assert comparison.oracle.safe_lane_change_count == 0
    assert comparison.oracle.merge_success_count == 0
    assert not comparison.oracle.task_success


def test_oracle_counterfactual_intent_sensitivity_with_fixed_visible_state() -> None:
    assignments = (
        (NeighborIntent.YIELD, NeighborIntent.ACCELERATE),
        (NeighborIntent.ACCELERATE, NeighborIntent.YIELD),
        (NeighborIntent.MAINTAIN, NeighborIntent.MAINTAIN),
    )
    observations = []
    results = []
    for front_intent, rear_intent in assignments:
        env = LaneChangeEnv(
            EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
            scenario_request=_request(
                front_intent,
                rear_intent,
                distance=20.0,
            ),
            debug=True,
        )
        try:
            observation, _ = env.reset(seed=8)
            observations.append(observation.copy())
            provider = OracleInformationProvider(env, env.project_config)
            oracle = PerfectInformationSafetyPlanner(provider)
            heuristic = HeuristicDrivingPlanner()
            oracle_action = oracle.plan(observation, Message.unknown())
            heuristic_action = heuristic.plan(observation, Message.unknown())
            local = LocalObservation.from_array(observation)
            gap_safe = min(
                local.target_front_distance,
                local.target_rear_distance,
            ) >= env.project_config.safe_gap_threshold
            action_differs = oracle_action is not heuristic_action
            print(
                "counterfactual",
                {
                    "front_intent": front_intent.value,
                    "rear_intent": rear_intent.value,
                    "oracle_action": oracle_action.name,
                    "heuristic_action": heuristic_action.name,
                    "action_differs": action_differs,
                    "gap_safe": gap_safe,
                    "front_distance": local.target_front_distance,
                    "rear_distance": local.target_rear_distance,
                },
            )
            results.append((oracle_action, heuristic_action, gap_safe))
            hidden = provider.hidden_state()
            assert hidden.front_intent is front_intent
            assert hidden.rear_intent is rear_intent
        finally:
            env.close()

    np.testing.assert_array_equal(observations[0], observations[1])
    np.testing.assert_array_equal(observations[0], observations[2])
    assert [oracle_action for oracle_action, _, _ in results] == [
        DrivingAction.DECELERATE,
        DrivingAction.CHANGE_LANE,
        DrivingAction.DECELERATE,
    ]
    assert all(heuristic_action is DrivingAction.DECELERATE for _, heuristic_action, _ in results)
    assert any(
        oracle_action is not heuristic_action
        for oracle_action, heuristic_action, _ in results
    )


def test_correct_intent_query_can_complete_a_safe_merge() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.MAINTAIN),
    )
    try:
        env.reset(seed=24)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )

        result = coordinator.step(RequestAction.ASK_FRONT)

        assert result.driving_action is DrivingAction.CHANGE_LANE
        assert result.metrics.merge_success
        assert result.metrics.task_success
        assert not result.metrics.deadline_failure
    finally:
        env.close()


def test_querying_the_wrong_neighbor_does_not_trigger_the_merge_action() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.YIELD, NeighborIntent.ACCELERATE),
    )
    try:
        env.reset(seed=241)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )

        result = coordinator.step(RequestAction.ASK_REAR)

        assert result.request.message.intent is NeighborIntent.ACCELERATE
        assert result.driving_action is DrivingAction.DECELERATE
        assert not result.metrics.merge_success
        assert not result.metrics.task_success
    finally:
        env.close()


def test_waiting_until_the_deadline_is_a_public_task_failure() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(
            NeighborIntent.MAINTAIN,
            NeighborIntent.MAINTAIN,
            deadline=2,
        ),
    )
    try:
        env.reset(seed=25)
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(env.project_config),
        )

        first = coordinator.step(RequestAction.NO_REQUEST)
        second = coordinator.step(RequestAction.NO_REQUEST)

        assert not first.metrics.task_success
        assert second.metrics.deadline_failure
        assert second.terminated
        assert not second.info.get("front_intent", False)
    finally:
        env.close()


def test_time_critical_scenario_can_produce_an_unsafe_outcome() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(
            NeighborIntent.ACCELERATE,
            NeighborIntent.ACCELERATE,
            distance=5.0,
        ),
    )
    try:
        env.reset(seed=26)
        _, _, terminated, _, info = env.step(DrivingAction.CHANGE_LANE)

        assert terminated or info["unsafe_lane_change"] or info["collision"]
        assert info["collision"] or info["unsafe_lane_change"]
    finally:
        env.close()


def test_lane_change_intent_removes_the_front_neighbor_from_the_target_lane() -> None:
    env = LaneChangeEnv(
        EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
        scenario_request=_request(NeighborIntent.LANE_CHANGE, NeighborIntent.MAINTAIN),
        debug=True,
    )
    try:
        env.reset(seed=27)
        env.step(DrivingAction.KEEP_SPEED)
        hidden = env.debug_hidden_state()
        front = next(
            vehicle for vehicle in hidden.vehicles if vehicle.vehicle_id == "conflict-front"
        )

        assert front.lane_index == 0
        assert hidden.rear_intent is NeighborIntent.MAINTAIN
    finally:
        env.close()
