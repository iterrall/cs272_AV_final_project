"""Integration tests for the minimal HighwayEnv-compatible environment."""

from typing import cast

import numpy as np
from gymnasium.utils.env_checker import check_env
from highway_env.vehicle.controller import ControlledVehicle

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.scenario_generator import ScenarioRequest


def _make_env() -> LaneChangeEnv:
    return LaneChangeEnv(
        EnvironmentConfig(episode_duration_seconds=3.0),
        scenario_request=ScenarioRequest(
            conflict_type=ConflictType.CLOSING_GAP,
            conflict_role=ConflictRole.REAR,
            target_distance=10.0,
            relative_speed=2.0,
            background_vehicle_count=0,
        ),
        debug=True,
    )


def test_environment_reset_and_step_follow_gymnasium_api() -> None:
    env = _make_env()
    try:
        observation, info = env.reset(seed=42)
        assert env.observation_space.contains(observation)
        assert "scenario" not in info
        assert "debug_hidden_state" not in info
        assert env.debug_hidden_state().conflict_type is ConflictType.CLOSING_GAP

        next_observation, reward, terminated, truncated, step_info = env.step(
            DrivingAction.KEEP_SPEED
        )

        assert env.observation_space.contains(next_observation)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert step_info["action"] is DrivingAction.KEEP_SPEED
    finally:
        env.close()


def test_environment_passes_gymnasium_checker() -> None:
    env = _make_env()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_environment_reset_is_reproducible() -> None:
    first_env = _make_env()
    second_env = _make_env()
    try:
        first_observation, first_info = first_env.reset(seed=10)
        second_observation, second_info = second_env.reset(seed=10)

        np.testing.assert_array_equal(first_observation, second_observation)
        first_public_info = {key: value for key, value in first_info.items() if key != "action"}
        second_public_info = {key: value for key, value in second_info.items() if key != "action"}
        assert first_public_info == second_public_info
        assert first_env.debug_hidden_state() == second_env.debug_hidden_state()
    finally:
        first_env.close()
        second_env.close()


def test_environment_truncates_at_configured_duration() -> None:
    env = _make_env()
    try:
        env.reset(seed=1)
        truncated = False
        for _ in range(10):
            _, _, terminated, truncated, _ = env.step(DrivingAction.KEEP_SPEED)
            if terminated or truncated:
                break
        assert truncated
    finally:
        env.close()


def test_scenario_contains_requested_actors() -> None:
    env = _make_env()
    try:
        env.reset(seed=2)
        layout = env.current_layout
        assert layout is not None
        assert layout.conflict_type is ConflictType.CLOSING_GAP
        assert layout.conflict_role is ConflictRole.REAR
        assert layout.background_vehicle_count == 0
        assert {actor.vehicle_id for actor in layout.actors} == {"ego", "conflict"}
    finally:
        env.close()

def test_change_lane_action_sets_controlled_vehicle_target_lane() -> None:
    env = _make_env()
    try:
        env.reset(seed=4)
        env.step(DrivingAction.CHANGE_LANE)

        vehicle = cast(ControlledVehicle, env.vehicle)

        assert (
            vehicle.target_lane_index[2]
            == env.project_config.target_lane_index
        )
    finally:
        env.close()

