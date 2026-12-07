"""Integration tests for communication, reward metrics, and the oracle gate."""

import numpy as np

from selective_communication.agents.driving.planner import (
    HeuristicDrivingPlanner,
    PerfectInformationSafetyPlanner,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction, RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.domain.metrics import EpisodeMetrics
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.oracle import OracleInformationProvider
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest
from selective_communication.evaluation.oracle_experiment import (
    OracleComparison,
    run_oracle_experiment,
)


def _env(*, conflict_type:
ConflictType = ConflictType.CLOSING_GAP) -> LaneChangeEnv:
    return LaneChangeEnv(
        EnvironmentConfig(episode_duration_seconds=3.0),
        scenario_request=ScenarioRequest(
            conflict_type=conflict_type,
            conflict_role=(
                ConflictRole.REAR
                if conflict_type is ConflictType.CLOSING_GAP
                else ConflictRole.FRONT
            ),
            target_distance=20.0,
            relative_speed=3.0,
            background_vehicle_count=0,
        ),
        debug=True,
    )


def test_querying_does_not_change_neighbor_physical_state() -> None:
    env = _env()
    try:
        env.reset(seed=31)
        conflict = next(
            vehicle for vehicle in env.road.vehicles
            if vehicle.vehicle_id == "conflict"
        )
        before = (conflict.position.copy(), float(conflict.speed),
                  conflict.action.copy())

        channel = env.create_communication_channel()
        channel.begin_decision_window()
        result = channel.request(RequestAction.ASK_REAR)

        after = (conflict.position.copy(), float(conflict.speed),
                 conflict.action.copy())
        np.testing.assert_array_equal(before[0], after[0])
        assert before[1:] == after[1:]
        assert result.message.conflict_type is ConflictType.CLOSING_GAP
        assert result.queried_vehicle_id == "conflict"
    finally:
        env.close()


def test_incoming_merge_front_query_returns_truthful_conflict() -> None:
    env = _env(conflict_type=ConflictType.INCOMING_MERGE)
    try:
        env.reset(seed=32)
        result = env.create_communication_channel()
        result.begin_decision_window()
        response = result.request(RequestAction.ASK_FRONT)

        assert response.message.conflict_type is ConflictType.INCOMING_MERGE
        assert response.queried_vehicle_id == "conflict"
    finally:
        env.close()


def test_decision_coordinator_replans_after_the_message() -> None:
    env = _env()
    try:
        env.reset(seed=33)
        planner = HeuristicDrivingPlanner()
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=planner,
            reward_calculator=RewardCalculator(env.project_config),
        )

        result = coordinator.step(RequestAction.ASK_REAR)

        assert planner.messages_seen == [result.request.message]
        assert result.request.request_action is RequestAction.ASK_REAR
        assert result.info["transmitted_bits"] == 6
        assert (result.info["communication_cost"]
                == env.project_config.communication_cost)
        assert isinstance(result.driving_action, DrivingAction)
    finally:
        env.close()


def test_oracle_experiment_demonstrates_a_safety_gap_before_learning() -> None:
    config = EnvironmentConfig(episode_duration_seconds=3.0)
    comparison = run_oracle_experiment(
        config,
        seed=22,
        scenario_request=ScenarioRequest(
            conflict_type=ConflictType.CLOSING_GAP,
            conflict_role=ConflictRole.REAR,
            target_distance=5.0,
            relative_speed=0.0,
            background_vehicle_count=0,
        ),
        max_steps=1,
    )

    assert comparison.no_information.collision_count == 1
    assert comparison.oracle.collision_count == 0
    assert comparison.oracle_improves_safety


def test_oracle_provider_is_explicit_normal_info_has_no_hidden_state() -> None:
    env = _env()
    try:
        _, info = env.reset(seed=34)
        provider = OracleInformationProvider(env, env.project_config)

        assert "conflict_type" not in info
        assert provider.hidden_state().conflict_type is ConflictType.CLOSING_GAP
        assert provider.conflict_message().conflict_type is ConflictType.CLOSING_GAP
    finally:
        env.close()


def test_oracle_report_separates_violation_reduction_from_meaningful_benefit() -> None:
    no_information = EpisodeMetrics(
        steps=10,
        safe_lane_change_count=7,
        ttc_violation_count=1,
        gap_violation_count=3,
        task_success=True,
        net_reward=5.0,
    )
    oracle = EpisodeMetrics(
        steps=10,
        safe_lane_change_count=0,
        ttc_violation_count=1,
        gap_violation_count=2,
        task_success=False,
        net_reward=4.0,
    )

    comparison = OracleComparison(no_information, oracle)
    report = comparison.oracle_improvement_report

    assert report["collision_rate"]["improved"] is False
    assert report["ttc_violations"]["improved"] is False
    assert report["gap_violations"]["improved"] is True
    assert report["safe_lane_changes"]["improved"] is False
    assert report["collision_free_task_success"]["improved"] is False
    assert report["safety_without_harming_task"]["improved"] is False
    assert report["return"]["improved"] is False
    assert report["pareto_benefit"]["improved"] is False
    assert comparison.oracle_improves_safety
    assert not comparison.oracle_has_meaningful_benefit


def test_oracle_closing_gap_trace_uses_local_gap_after_initial_risk() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=10.0,
        relative_speed=5.0,
        background_vehicle_count=0,
    )
    actions: dict[str, list[DrivingAction]] = {}
    outcomes: dict[str, EpisodeMetrics] = {}
    for name in ("heuristic", "oracle"):
        env = LaneChangeEnv(
            EnvironmentConfig(communication_cost=0.0),
            scenario_request=scenario,
            debug=name == "oracle",
        )
        try:
            env.reset(seed=7)
            planner = HeuristicDrivingPlanner()
            if name == "oracle":
                planner = PerfectInformationSafetyPlanner(
                    OracleInformationProvider(env, env.project_config)
                )
            coordinator = DecisionCoordinator(
                env=env,
                channel=env.create_communication_channel(),
                planner=planner,
                reward_calculator=RewardCalculator(env.project_config),
            )
            actions[name] = []
            for _ in range(5):
                result = coordinator.step(RequestAction.NO_REQUEST)
                actions[name].append(result.driving_action)
            outcomes[name] = coordinator.episode_metrics
        finally:
            env.close()

    assert DrivingAction.CHANGE_LANE in actions["heuristic"]
    assert DrivingAction.CHANGE_LANE in actions["oracle"]
    assert outcomes["heuristic"].safe_lane_change_count == 0
    assert outcomes["oracle"].safe_lane_change_count == 0
