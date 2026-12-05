"""Unit coverage for the time-critical merge domain extension."""

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import (
    ConflictRole,
    ConflictType,
    NeighborIntent,
)
from selective_communication.domain.messages import Message
from selective_communication.environment.scenario_generator import (
    ScenarioGenerator,
    ScenarioRequest,
)
from selective_communication.environment.vehicle_behaviors import (
    TimeCriticalMergeBehavior,
)


def _request(front: NeighborIntent, rear: NeighborIntent) -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=20.0,
        relative_speed=0.0,
        background_vehicle_count=0,
        front_intent=front,
        rear_intent=rear,
        merge_deadline_steps=5,
        merge_window_start_step=0,
        merge_window_end_step=5,
    )


def test_time_critical_layout_has_paired_front_and_rear_actors() -> None:
    layout = ScenarioGenerator(EnvironmentConfig()).generate(
        _request(NeighborIntent.YIELD, NeighborIntent.ACCELERATE),
        seed=41,
    )

    assert layout.conflict_type is ConflictType.TIME_CRITICAL_MERGE
    assert layout.front_conflict_vehicle.conflict_role is ConflictRole.FRONT
    assert layout.rear_conflict_vehicle.conflict_role is ConflictRole.REAR
    assert layout.front_conflict_vehicle.intent is NeighborIntent.YIELD
    assert layout.rear_conflict_vehicle.intent is NeighborIntent.ACCELERATE
    assert layout.merge_deadline_steps == 5
    assert layout.merge_window_end_step == 5


def test_different_hidden_intents_preserve_the_same_initial_geometry() -> None:
    generator = ScenarioGenerator(EnvironmentConfig())
    first = generator.generate(_request(NeighborIntent.YIELD, NeighborIntent.MAINTAIN), seed=7)
    second = generator.generate(
        _request(NeighborIntent.ACCELERATE, NeighborIntent.LANE_CHANGE),
        seed=7,
    )

    first_geometry = tuple(
        (actor.vehicle_id, actor.lane_index, actor.longitudinal_position, actor.speed)
        for actor in first.actors
    )
    second_geometry = tuple(
        (actor.vehicle_id, actor.lane_index, actor.longitudinal_position, actor.speed)
        for actor in second.actors
    )
    assert first_geometry == second_geometry
    assert first.front_intent is NeighborIntent.YIELD
    assert second.front_intent is NeighborIntent.ACCELERATE


def test_time_critical_intents_round_trip_in_six_bits() -> None:
    for intent in NeighborIntent:
        message = Message.time_critical(intent)
        assert message.bit_count == 6
        assert Message.decode(message.encode()) == message


def test_time_critical_behavior_returns_its_truthful_intent() -> None:
    config = EnvironmentConfig()
    vehicle = type("Vehicle", (), {"position": np.asarray([120.0, 0.0]), "speed": 20.0})()
    ego = type("Ego", (), {"position": np.asarray([100.0, 0.0]), "speed": 20.0})()
    behavior = TimeCriticalMergeBehavior(config, NeighborIntent.YIELD)

    response = behavior.reply(vehicle, ego)

    assert response.conflict_type is ConflictType.TIME_CRITICAL_MERGE
    assert response.intent is NeighborIntent.YIELD


def test_intent_strategies_produce_distinct_acceleration_commands() -> None:
    config = EnvironmentConfig()
    ego = type("Ego", (), {"speed": 20.0})()
    expected = {
        NeighborIntent.YIELD: -3.0,
        NeighborIntent.MAINTAIN: 0.0,
        NeighborIntent.ACCELERATE: 3.0,
    }

    for intent, acceleration in expected.items():
        vehicle = type("Vehicle", (), {"speed": 20.0, "action": None})()
        TimeCriticalMergeBehavior(config, intent).before_step(vehicle, ego, 1 / 15)
        assert vehicle.action["acceleration"] == acceleration
