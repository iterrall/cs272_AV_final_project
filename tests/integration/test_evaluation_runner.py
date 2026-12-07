"""Acceptance tests for common-seed final-evaluation artifacts."""

import csv
import json

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import (
    ConflictRole,
    ConflictType,
    NeighborIntent,
    TrafficDensity,
)
from selective_communication.environment.scenario_generator import ScenarioRequest
from selective_communication.evaluation.runner import (
    build_evaluation_methods,
    make_report_plots,
    run_evaluation,
    save_evaluation_run,
    scenario_grid,
)


def _scenario() -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        traffic_density=TrafficDensity.LOW,
        target_distance=20.0,
        relative_speed=2.0,
    )


def _deadline_failure_scenario() -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=20.0,
        relative_speed=0.0,
        background_vehicle_count=0,
        front_intent=NeighborIntent.MAINTAIN,
        rear_intent=NeighborIntent.MAINTAIN,
        merge_deadline_steps=2,
        merge_window_start_step=0,
        merge_window_end_step=2,
    )


def test_evaluation_runner_uses_common_seeds_and_writes_report_artifacts(tmp_path) -> None:
    config = EnvironmentConfig(episode_duration_seconds=3.0)
    methods = build_evaluation_methods(config)
    run = run_evaluation(
        config,
        methods=methods,
        seeds=(7, 8),
        scenario_requests=(_scenario(),),
        communication_costs=(0.0, 0.1),
        max_steps=2,
    )

    assert {row["method"] for row in run.episodes} == {
        "no_communication",
        "full_communication",
        "random_request",
        "planning_value",
        "random_driving",
    }
    assert {row["seed"] for row in run.episodes} == {7, 8}
    full_rows = [row for row in run.episodes if row["method"] == "full_communication"]
    assert all(row["full_communication_slots"] == 4 for row in full_rows)
    assert not any(row["collision"] and row["task_success"] for row in run.episodes)
    paths = save_evaluation_run(run, tmp_path)
    plots = make_report_plots(run, tmp_path)

    assert paths["episodes_json"].is_file()
    assert paths["episodes_csv"].is_file()
    assert paths["aggregates_csv"].is_file()
    assert paths["condition_aggregates_csv"].is_file()
    assert paths["manifest"].is_file()
    assert len(plots) == 4
    assert json.loads(paths["manifest"].read_text())["seeds"] == [7, 8]


def test_scenario_grid_contains_both_conflicts_and_valid_roles() -> None:
    grid = scenario_grid(EnvironmentConfig())
    assert any(item.conflict_type is ConflictType.CLOSING_GAP for item in grid)
    assert any(item.conflict_type is ConflictType.INCOMING_MERGE for item in grid)
    assert any(item.conflict_type is ConflictType.TIME_CRITICAL_MERGE for item in grid)
    assert all(
        item.conflict_role is ConflictRole.REAR
        for item in grid
        if item.conflict_type is ConflictType.CLOSING_GAP
    )


def test_collision_free_deadline_failure_reaches_saved_csv(tmp_path) -> None:
    config = EnvironmentConfig(time_critical_episode_duration_seconds=8.0)
    no_communication = next(
        method
        for method in build_evaluation_methods(config)
        if method.name == "no_communication"
    )
    run = run_evaluation(
        config,
        methods=(no_communication,),
        seeds=(25,),
        scenario_requests=(_deadline_failure_scenario(),),
        communication_costs=(0.0,),
        max_steps=10,
    )

    assert len(run.episodes) == 1
    episode = run.episodes[0]
    assert episode["collision"] is False
    assert episode["task_success"] is False
    assert episode["deadline_failures"] == 1
    assert episode["merge_successes"] == 0

    paths = save_evaluation_run(run, tmp_path)
    with paths["episodes_csv"].open(newline="") as file:
        saved_episode = next(csv.DictReader(file))
    with paths["aggregates_csv"].open(newline="") as file:
        saved_aggregate = next(csv.DictReader(file))

    assert saved_episode["collision"] == "False"
    assert saved_episode["task_success"] == "False"
    assert saved_episode["deadline_failures"] == "1"
    assert saved_episode["merge_successes"] == "0"
    assert saved_aggregate["deadline_failure_rate"] == "1.0"

