"""Minimal HighwayEnv-compatible controlled lane-change environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.lane import StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import DrivingAction
from selective_communication.domain.observations import LocalObservation
from selective_communication.domain.states import ScenarioLayout
from selective_communication.environment.observation import ProjectObservation
from selective_communication.environment.scenario_generator import (
    ScenarioGenerator,
    ScenarioRequest,
)


class LaneChangeEnv(AbstractEnv):
    """A small two-lane environment for testing the project foundation.

    This class intentionally implements only physical state and driving actions.
    Request actions, partial-observation masking, communication cost, and learned
    policies are later layers and are not mixed into this foundation environment.
    """

    ACTIONS = tuple(DrivingAction)

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        """Return a HighwayEnv-style default configuration."""

        config = super().default_config()
        config.update(
            {
                "lanes_count": 2,
                "duration": 40.0,
                "simulation_frequency": 15,
                "policy_frequency": 1,
                "observation": {"type": "Kinematics"},
                "action": {"type": "DiscreteMetaAction"},
                "offroad_terminal": False,
                "show_trajectories": False,
                "render_agent": True,
                "scaling": 5.5,
                "centering_position": [0.3, 0.5],
                "offscreen_rendering": None,
                "neighbour_vehicles_connected_lanes": False,
            }
        )
        return config

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        *,
        scenario_request: ScenarioRequest | None = None,
        render_mode: str | None = None,
    ) -> None:
        self.project_config = config or EnvironmentConfig()
        self.scenario_request = scenario_request
        self.scenario_generator = ScenarioGenerator(self.project_config)
        self.current_layout: ScenarioLayout | None = None
        self._last_observation: LocalObservation | None = None
        self._elapsed_steps = 0

        highway_config = self.default_config()
        highway_config.update(
            {
                "duration": self.project_config.episode_duration_seconds,
                "simulation_frequency": self.project_config.simulation_frequency,
                "policy_frequency": self.project_config.policy_frequency,
                "lanes_count": self.project_config.lanes_count,
            }
        )
        super().__init__(highway_config, render_mode=render_mode)

    def define_spaces(self) -> None:
        """Define project-owned discrete actions and structured observations."""

        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))
        self.observation_type = ProjectObservation(self)
        self.observation_space = gym.spaces.Box(
            low=np.asarray(
                [
                    0.0,
                    0.0,
                    0.0,
                    -self.project_config.road_length,
                    -100.0,
                    -self.project_config.road_length,
                    -100.0,
                    0.0,
                ],
                dtype=np.float32,
            ),
            high=np.asarray(
                [
                    100.0,
                    1.0,
                    1.0,
                    self.project_config.road_length,
                    100.0,
                    self.project_config.road_length,
                    100.0,
                    20.0,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

    def project_observation_space(self) -> gym.spaces.Box:
        """Return the observation space without requiring a built road."""

        return gym.spaces.Box(
            low=np.asarray(
                [
                    0.0,
                    0.0,
                    0.0,
                    -self.project_config.road_length,
                    -100.0,
                    -self.project_config.road_length,
                    -100.0,
                    0.0,
                ],
                dtype=np.float32,
            ),
            high=np.asarray(
                [
                    100.0,
                    1.0,
                    1.0,
                    self.project_config.road_length,
                    100.0,
                    self.project_config.road_length,
                    100.0,
                    20.0,
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

    def _reset(self) -> None:
        """Create the road and deterministic actors for the current episode."""

        self._elapsed_steps = 0
        episode_seed = self.np_random.integers(0, 2**32 - 1, dtype=np.uint32).item()
        self.current_layout = self.scenario_generator.generate(
            self.scenario_request,
            seed=int(episode_seed),
        )
        self._create_road()
        self._create_vehicles(self.current_layout)

    def _create_road(self) -> None:
        network = RoadNetwork()
        for lane_index in range(self.project_config.lanes_count):
            network.add_lane(
                "start",
                "end",
                StraightLane(
                    [0.0, lane_index * self.project_config.lane_width],
                    [self.project_config.road_length, lane_index * self.project_config.lane_width],
                    width=self.project_config.lane_width,
                ),
            )
        self.road = Road(
            network=network,
            np_random=self.np_random,
            record_history=False,
        )

    def _create_vehicles(self, layout: ScenarioLayout) -> None:
        if self.road is None:
            raise RuntimeError("Road must be created before vehicles")
        self.controlled_vehicles = []
        for actor in layout.actors:
            lane = self.road.network.get_lane(("start", "end", actor.lane_index))
            vehicle_class = ControlledVehicle if actor.vehicle_id == "ego" else Vehicle
            vehicle = vehicle_class.make_on_lane(
                self.road,
                (
                    "start",
                    "end",
                    actor.lane_index,
                ),
                longitudinal=actor.longitudinal_position,
                speed=actor.speed,
            )
            vehicle.vehicle_id = actor.vehicle_id
            if actor.vehicle_id == "ego":
                self.controlled_vehicles.append(vehicle)
                self.vehicle = vehicle
            else:
                # Keep the explicitly generated lane object referenced during
                # development; it makes malformed network layouts fail loudly.
                if lane is None:
                    raise RuntimeError("Generated lane was not found")

    def step(self, action: int):
        """Advance vehicles using project action semantics.

        HighwayEnv's default ``step`` routes actions through its built-in action
        factory. This project owns a four-action interface, so the adapter sets
        the translated vehicle action directly and then reuses HighwayEnv's
        simulation loop.
        """

        if self.vehicle is None:
            raise RuntimeError("Environment has not been reset")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid driving action: {action}")
        self._elapsed_steps += 1
        project_action = DrivingAction(int(action))
        self.vehicle.act(self._translate_action(project_action))
        self.time += 1 / self.config["policy_frequency"]
        self._simulate(action=None)
        observation = self.observation_type.observe()
        reward = float(self._reward(project_action))
        terminated = bool(self._is_terminated())
        truncated = bool(self._is_truncated())
        info = self._info(observation, project_action)
        return observation, reward, terminated, truncated, info

    def _translate_action(self, action: DrivingAction) -> str:
        """Translate project actions into HighwayEnv vehicle controls."""

        if action is DrivingAction.KEEP_SPEED:
            return "IDLE"
        if action is DrivingAction.ACCELERATE:
            return "FASTER"
        if action is DrivingAction.DECELERATE:
            return "SLOWER"
        if action is DrivingAction.CHANGE_LANE:
            return "LANE_RIGHT"
        raise ValueError(f"Unsupported driving action: {action}")

    def _reward(self, action: int | DrivingAction) -> float:
        """Return a simple speed-preservation reward for the smoke environment."""

        if self.vehicle is None:
            return 0.0
        speed_error = abs(self.vehicle.speed - self.project_config.ego_speed)
        return float(max(-1.0, 1.0 - speed_error / max(self.project_config.ego_speed, 1.0)))

    def _is_terminated(self) -> bool:
        """Terminate on a collision."""

        return bool(self.vehicle and self.vehicle.crashed)

    def _is_truncated(self) -> bool:
        """Truncate after the configured episode duration."""

        max_steps = int(
            self.project_config.episode_duration_seconds * self.project_config.policy_frequency
        )
        return self._elapsed_steps >= max_steps

    def _info(self, obs: np.ndarray, action: int | None = None) -> dict[str, Any]:
        """Return inspectable development metadata."""

        return {
            "elapsed_steps": self._elapsed_steps,
            "scenario": self.current_layout,
            "action": None if action is None else DrivingAction(int(action)),
            "collision": bool(self.vehicle and self.vehicle.crashed),
        }

    def observe(self) -> np.ndarray:
        """Return the stable project-owned local observation vector."""

        observation = self._build_local_observation()
        self._last_observation = observation
        return observation.to_array()

    def _build_local_observation(self) -> LocalObservation:
        if self.vehicle is None or self.current_layout is None:
            raise RuntimeError("Environment has not been reset")

        front_distance = self.project_config.road_length
        rear_distance = self.project_config.road_length
        front_relative_speed = 0.0
        rear_relative_speed = 0.0
        for other in self.road.vehicles:
            if (
                other is self.vehicle
                or other.lane_index[2] != self.project_config.target_lane_index
            ):
                continue
            longitudinal_delta = float(other.position[0] - self.vehicle.position[0])
            relative_speed = float(other.speed - self.vehicle.speed)
            if longitudinal_delta >= 0 and longitudinal_delta < front_distance:
                front_distance = longitudinal_delta
                front_relative_speed = relative_speed
            elif longitudinal_delta < 0 and abs(longitudinal_delta) < rear_distance:
                rear_distance = abs(longitudinal_delta)
                rear_relative_speed = relative_speed

        return LocalObservation(
            ego_speed=float(self.vehicle.speed),
            ego_lane_index=int(self.vehicle.lane_index[2]),
            target_lane_index=self.project_config.target_lane_index,
            target_front_distance=front_distance,
            target_front_relative_speed=front_relative_speed,
            target_rear_distance=rear_distance,
            target_rear_relative_speed=rear_relative_speed,
            background_vehicle_count=self.current_layout.background_vehicle_count,
        )
