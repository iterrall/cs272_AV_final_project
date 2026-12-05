"""Acceptance tests for common-seed final-evaluation artifacts."""

import json

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType, TrafficDensity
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

