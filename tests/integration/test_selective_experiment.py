"""Matched selective-communication evaluation tests."""

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType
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
