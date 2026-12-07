"""Unit tests for Phase 3 scenario generation."""

import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType, TrafficDensity
from selective_communication.environment.scenario_generator import (
    ScenarioGenerator,
    ScenarioRequest,
)


def test_same_seed_produces_same_layout() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    first = generator.generate(seed=123)
    second = generator.generate(seed=123)

    assert first == second


def test_closing_gap_defaults_to_rear_conflict_vehicle() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())
    layout = generator.generate(
        ScenarioRequest(
            conflict_type=ConflictType.CLOSING_GAP,
            target_distance=10.0,
            relative_speed=4.0,
            background_vehicle_count=0,
        ),
        seed=1,
    )

    assert layout.conflict_role is ConflictRole.REAR
    assert layout.conflict_vehicle.longitudinal_position < layout.ego.longitudinal_position
    assert layout.conflict_vehicle.speed == pytest.approx(24.0)


def test_overrides_are_reflected_in_layout() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())
    layout = generator.generate(
        ScenarioRequest(
            conflict_type=ConflictType.INCOMING_MERGE,
            conflict_role=ConflictRole.FRONT,
            target_distance=25.0,
            relative_speed=-3.0,
            background_vehicle_count=2,
        ),
        seed=2,
    )

    assert layout.conflict_type is ConflictType.INCOMING_MERGE
    assert layout.conflict_role is ConflictRole.FRONT
    assert layout.target_distance == 25.0
    assert layout.relative_speed == -3.0
    assert layout.background_vehicle_count == 2
    assert len(layout.actors) == 4


def test_generator_rejects_distance_outside_configured_range() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    with pytest.raises(ValueError, match="target_distance"):
        generator.generate(ScenarioRequest(target_distance=100.0), seed=3)


def test_generator_rejects_unknown_background_density() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    with pytest.raises(ValueError, match="background_vehicle_count"):
        generator.generate(ScenarioRequest(background_vehicle_count=1), seed=3)


def test_config_rejects_deadline_without_lane_change_time() -> None:
    with pytest.raises(ValueError, match="enough policy steps"):
        EnvironmentConfig(
            merge_deadline_steps=1,
            merge_window_start=0,
            merge_window_end=1,
        )


def test_config_rejects_episode_horizon_before_merge_deadline() -> None:
    with pytest.raises(ValueError, match="reach the merge deadline"):
        EnvironmentConfig(time_critical_episode_duration_seconds=4.0)


def test_request_rejects_deadline_without_lane_change_time() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    with pytest.raises(ValueError, match="enough policy steps"):
        generator.generate(
            ScenarioRequest(
                conflict_type=ConflictType.TIME_CRITICAL_MERGE,
                conflict_role=ConflictRole.FRONT,
                merge_deadline_steps=1,
                merge_window_start_step=0,
                merge_window_end_step=1,
            ),
            seed=4,
        )


@pytest.mark.parametrize(
    ("density", "expected_count"),
    [
        (TrafficDensity.LOW, 0),
        (TrafficDensity.MEDIUM, 2),
        (TrafficDensity.HIGH, 4),
    ],
)
def test_named_traffic_density_maps_to_exact_configured_count(
    density: TrafficDensity,
    expected_count: int,
) -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    layout = generator.generate(
        ScenarioRequest(traffic_density=density),
        seed=5,
    )

    assert layout.traffic_density is density
    assert layout.background_vehicle_count == expected_count
    assert len(layout.actors) == expected_count + 2


def test_incoming_merge_starts_outside_target_lane_and_has_target_lane() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    layout = generator.generate(
        ScenarioRequest(
            conflict_type=ConflictType.INCOMING_MERGE,
            conflict_role=ConflictRole.FRONT,
            target_distance=18.0,
            relative_speed=-2.0,
            traffic_density=TrafficDensity.LOW,
        ),
        seed=6,
    )

    assert layout.conflict_vehicle.lane_index != layout.target_lane_index
    assert layout.conflict_vehicle.target_lane_index == layout.target_lane_index
    assert layout.conflict_vehicle.behavior_name == "incoming_merge"
    assert layout.conflict_vehicle.longitudinal_position == pytest.approx(118.0)
    assert layout.conflict_vehicle.speed == pytest.approx(18.0)


def test_closing_gap_is_rear_and_uses_closing_behavior() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    layout = generator.generate(
        ScenarioRequest(
            conflict_type=ConflictType.CLOSING_GAP,
            target_distance=12.0,
            relative_speed=3.0,
            traffic_density=TrafficDensity.LOW,
        ),
        seed=7,
    )

    assert layout.conflict_role is ConflictRole.REAR
    assert layout.conflict_vehicle.lane_index == layout.target_lane_index
    assert layout.conflict_vehicle.behavior_name == "closing_gap"
    assert layout.conflict_vehicle.longitudinal_position == pytest.approx(88.0)
    assert layout.conflict_vehicle.speed == pytest.approx(23.0)


def test_closing_gap_rejects_front_role() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())

    with pytest.raises(ValueError, match="rear conflict"):
        generator.generate(
            ScenarioRequest(
                conflict_type=ConflictType.CLOSING_GAP,
                conflict_role=ConflictRole.FRONT,
            ),
            seed=8,
        )
