"""Matched selective-communication evaluation tests."""

import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType, NeighborIntent
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.scenario_generator import ScenarioRequest
from selective_communication.evaluation.selective_experiment import (
    run_selective_vs_no_communication_experiment,
)


def _scenario() -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=5.0,
        relative_speed=0.0,
        background_vehicle_count=0,
    )


def test_selective_comparison_uses_no_requests_and_selective_single_requests() -> None:
    comparison = run_selective_vs_no_communication_experiment(
        EnvironmentConfig(episode_duration_seconds=3.0),
        seed=22,
        scenario_request=_scenario(),
        max_steps=3,
    )

    assert comparison.no_communication.request_count == 0
    assert comparison.no_communication.transmitted_bits == 0
    assert comparison.no_communication.communication_cost == 0.0
    assert comparison.selective_communication.request_count > 0
    assert comparison.selective_communication.full_communication_count == 0
    assert comparison.selective_communication.request_count <= (
        comparison.selective_communication.steps
    )
    assert comparison.selective_communication.transmitted_bits > 0
    assert comparison.selective_communication.communication_cost > 0.0


def test_selective_comparison_does_not_access_hidden_state(monkeypatch) -> None:
    def fail_hidden_state(_environment):
        raise AssertionError("selective evaluation accessed hidden state")

    monkeypatch.setattr(LaneChangeEnv, "debug_hidden_state", fail_hidden_state)
    comparison = run_selective_vs_no_communication_experiment(
        EnvironmentConfig(episode_duration_seconds=3.0),
        seed=22,
        scenario_request=_scenario(),
        max_steps=3,
    )

    assert comparison.no_communication.steps == comparison.selective_communication.steps


def test_selective_closing_gap_uses_one_reply_for_a_safe_merge() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=20.0,
        relative_speed=5.0,
        background_vehicle_count=0,
    )
    for seed in (7, 8):
        comparison = run_selective_vs_no_communication_experiment(
            EnvironmentConfig(),
            seed=seed,
            scenario_request=scenario,
            max_steps=5,
        )

        assert comparison.no_communication.task_success is False
        assert comparison.no_communication.safe_lane_change_count == 0
        assert comparison.selective_communication.collision_count == 0
        assert comparison.selective_communication.task_success is True
        assert comparison.selective_communication.safe_lane_change_count == 1
        assert comparison.selective_communication.lane_change_completed_count == 1
        # Ordinary closing-gap episodes have no configured merge-window event;
        # safe_lane_change_count and task_success carry the completion result.
        assert comparison.selective_communication.merge_success_count == 0
        assert comparison.selective_communication.request_count == 1
        assert comparison.selective_communication.transmitted_bits == 6
        assert comparison.selective_communication.communication_cost == pytest.approx(0.05)


def test_selective_yield_message_changes_time_critical_driving_behavior() -> None:
    scenario = ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=20.0,
        relative_speed=-5.0,
        background_vehicle_count=0,
        front_intent=NeighborIntent.YIELD,
        rear_intent=NeighborIntent.MAINTAIN,
    )
    comparison = run_selective_vs_no_communication_experiment(
        EnvironmentConfig(),
        seed=7,
        scenario_request=scenario,
        max_steps=5,
    )

    assert comparison.no_communication.task_success is False
    assert comparison.no_communication.lane_change_attempt_count == 0
    assert comparison.no_communication.deadline_failure_count == 1
    assert comparison.selective_communication.collision_count == 0
    assert comparison.selective_communication.task_success is True
    assert comparison.selective_communication.safe_lane_change_count == 1
    assert comparison.selective_communication.merge_success_count == 1
    assert comparison.selective_communication.request_count == 1


def test_selective_comparison_reports_all_metrics_and_matched_scenario() -> None:
    comparison = run_selective_vs_no_communication_experiment(
        EnvironmentConfig(episode_duration_seconds=3.0),
        seed=22,
        scenario_request=_scenario(),
        max_steps=3,
    )
    result = comparison.to_mapping()
    expected = {
        "steps",
        "collision_count",
        "ttc_violation_count",
        "gap_violation_count",
        "lane_change_attempt_count",
        "lane_change_completed_count",
        "safe_lane_change_count",
        "unsafe_lane_change_count",
        "merge_success_count",
        "task_success",
        "driving_reward",
        "request_count",
        "transmitted_bits",
        "communication_cost",
        "net_reward",
    }
    assert expected <= result["no_communication"].keys()
    assert expected <= result["selective_communication"].keys()
    assert expected <= result["selective_minus_no_communication"].keys()
