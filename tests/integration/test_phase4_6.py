"""Integration tests for neighbor dynamics and the partial-observation boundary."""

from types import SimpleNamespace
from typing import cast

import numpy as np
from highway_env.vehicle.controller import ControlledVehicle

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.domain.observations import LocalObservation
from selective_communication.domain.states import HiddenState
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.observation_builder import ObservationBuilder
from selective_communication.environment.rollouts import collect_episode
from selective_communication.environment.scenario_generator import ScenarioRequest


def _environment(
    *,
    conflict_type: ConflictType = ConflictType.CLOSING_GAP,
    target_distance: float = 30.0,
    relative_speed: float = 0.0,
    debug: bool = False,
) -> LaneChangeEnv:
    return LaneChangeEnv(
        EnvironmentConfig(episode_duration_seconds=4.0),
        scenario_request=ScenarioRequest(
            conflict_type=conflict_type,
            conflict_role=(
                ConflictRole.REAR
                if conflict_type is ConflictType.CLOSING_GAP
                else ConflictRole.FRONT
            ),
            target_distance=target_distance,
            relative_speed=relative_speed,
            background_vehicle_count=0,
        ),
        debug=debug,
    )


def test_driving_actions_change_speed_and_request_a_lane_change() -> None:
    env = _environment()
    try:
        env.reset(seed=21)
        initial_speed = env.vehicle.speed

        env.step(DrivingAction.ACCELERATE)
        accelerated_speed = env.vehicle.speed

        env.step(DrivingAction.DECELERATE)
        decelerated_speed = env.vehicle.speed

        env.step(DrivingAction.CHANGE_LANE)

        vehicle = cast(ControlledVehicle, env.vehicle)

        assert accelerated_speed > initial_speed
        assert decelerated_speed < accelerated_speed
        assert (
            vehicle.target_lane_index[2]
            == env.project_config.target_lane_index
        )
    finally:
        env.close()

def test_safe_and_unsafe_lane_changes_are_distinguishable() -> None:
    safe_env = _environment(target_distance=30.0)
    unsafe_env = _environment(target_distance=6.0, relative_speed=4.0)
    try:
        safe_env.reset(seed=22)
        _, _, _, _, safe_info = safe_env.step(DrivingAction.CHANGE_LANE)

        unsafe_env.reset(seed=22)
        _, _, _, _, unsafe_info = unsafe_env.step(DrivingAction.CHANGE_LANE)

        assert safe_info["safe_lane_change"]
        assert not unsafe_info["safe_lane_change"]
        assert unsafe_info["gap_violation"]
    finally:
        safe_env.close()
        unsafe_env.close()


def test_close_gap_can_produce_an_actual_collision() -> None:
    env = _environment(target_distance=5.0, relative_speed=5.0)
    try:
        env.reset(seed=22)
        _, _, terminated, _, info = env.step(DrivingAction.CHANGE_LANE)

        assert terminated
        assert info["collision"]
        assert not info["safe_lane_change"]
    finally:
        env.close()


def test_incoming_merge_is_hidden_from_the_initial_local_observation() -> None:
    env = _environment(conflict_type=ConflictType.INCOMING_MERGE, debug=True)
    try:
        observation, info = env.reset(seed=23)
        hidden = env.debug_hidden_state()

        assert isinstance(hidden, HiddenState)
        assert hidden.conflict_type is ConflictType.INCOMING_MERGE
        assert observation[3] == env.project_config.road_length
        assert observation[5] == env.project_config.road_length
        assert "conflict_type" not in info
        assert "debug_hidden_state" not in info
        assert hidden.to_mapping()["conflict_type"] == "incoming_merge"
    finally:
        env.close()


def test_two_different_hidden_worlds_can_have_same_local_observation() -> None:
    closing_observation = LocalObservation(
        ego_speed=20.0,
        ego_lane_index=0,
        target_lane_index=1,
        target_front_distance=25.0,
        target_front_relative_speed=-1.0,
        target_rear_distance=18.0,
        target_rear_relative_speed=2.0,
        background_vehicle_count=0,
    )
    merge_observation = LocalObservation(
        ego_speed=20.0,
        ego_lane_index=0,
        target_lane_index=1,
        target_front_distance=25.0,
        target_front_relative_speed=-1.0,
        target_rear_distance=18.0,
        target_rear_relative_speed=2.0,
        background_vehicle_count=0,
    )
    common = dict(
        episode_seed=1,
        step=0,
        conflict_role=ConflictRole.FRONT,
        target_lane_index=1,
        target_distance=25.0,
        relative_speed=-1.0,
        background_vehicle_count=0,
        vehicles=(),
    )
    closing_world = HiddenState(conflict_type=ConflictType.CLOSING_GAP, **common)
    merge_world = HiddenState(conflict_type=ConflictType.INCOMING_MERGE, **common)

    np.testing.assert_array_equal(closing_observation.to_array(), merge_observation.to_array())
    assert closing_world != merge_world
    assert closing_observation.to_array().shape == (8,)


def test_hidden_state_is_not_available_to_a_normal_policy() -> None:
    env = _environment(debug=True)
    received_info: list[dict[str, object]] = []

    def policy(
            _observation: np.ndarray,
            info: dict[str, object],
            _rng: np.random.Generator,
    ) -> int:
        received_info.append(info)
        return int(DrivingAction.KEEP_SPEED)

    try:
        trajectory = collect_episode(env, seed=24, policy=policy, max_steps=1)

        assert trajectory.actions.tolist() == [int(DrivingAction.KEEP_SPEED)]
        assert received_info
        assert all("debug_hidden_state" not in info for info in received_info)
        assert all("conflict_type" not in info for info in received_info)
        assert env.debug_hidden_state().conflict_type is ConflictType.CLOSING_GAP
    finally:
        env.close()


def test_observation_builder_exposes_kinematics_but_not_intent_labels() -> None:
    config = EnvironmentConfig()
    ego = SimpleNamespace(
        lane_index=("start", "end", 0),
        position=np.asarray([100.0, 0.0]),
        speed=20.0,
    )
    target_vehicle = SimpleNamespace(
        lane_index=("start", "end", 1),
        position=np.asarray([125.0, 4.0]),
        speed=18.0,
    )

    observation = ObservationBuilder(config).build(
        ego,
        [ego, target_vehicle],
        background_vehicle_count=0,
    )

    assert observation.target_front_distance == 25.0
    assert observation.target_front_relative_speed == -2.0
    assert not hasattr(observation, "conflict_type")
    assert not hasattr(observation, "intent_label")
