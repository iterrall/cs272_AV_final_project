"""Unit tests for Phase 3 scenario generation."""

import pytest

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType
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
