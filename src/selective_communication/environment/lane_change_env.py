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
from selective_communication.domain.actions import DrivingAction, RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType, DistanceBin, GapTrend
from selective_communication.domain.messages import Message
from selective_communication.domain.observations import LocalObservation
from selective_communication.domain.states import (
    HiddenState,
    ScenarioActor,
    ScenarioLayout,
    VehicleState,
)
from selective_communication.environment.communication_channel import (
    CommunicationChannel,
    NeighborResponse,
)
from selective_communication.environment.observation import ProjectObservation
from selective_communication.environment.observation_builder import ObservationBuilder
from selective_communication.environment.safety_checker import SafetyChecker, SafetyStatus
from selective_communication.environment.scenario_generator import (
    ScenarioGenerator,
    ScenarioRequest,
)
from selective_communication.environment.vehicle_behaviors import (
    NeighborBehavior,
    behavior_for_actor,
)


class LaneChangeEnv(AbstractEnv):
    """A small two-lane environment for controlled driving-only experiments.

    The environment simulates physical actors and neighbor strategies, while the
    policy-facing observation intentionally omits conflict intent. Communication,
    learned world models, and request policies are separate later layers.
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
        debug: bool = False,
    ) -> None:
        self.project_config = config or EnvironmentConfig()
        self.scenario_request = scenario_request
        self.debug = debug
        self.scenario_generator = ScenarioGenerator(self.project_config)
        self.observation_builder = ObservationBuilder(self.project_config)
        self.current_layout: ScenarioLayout | None = None
        self._last_observation: LocalObservation | None = None
        self._elapsed_steps = 0
        self._episode_seed: int | None = None
        self._lane_change_attempted = False
        self._behaviors: dict[str, NeighborBehavior] = {}
        self._safety_checker = SafetyChecker(self.project_config)
        self._last_safety_status: SafetyStatus | None = None
        self._merge_success = False
        self._deadline_failed = False
        self._unsafe_lane_change_active = False
        self._unsafe_lane_change_event = False
        self._lane_change_completion_recorded = False
        self._lane_change_completion_event = False
        self._safe_lane_change_event = False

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
                    float(max(self.project_config.background_vehicle_counts)),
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
                    float(max(self.project_config.background_vehicle_counts)),
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

    def _reset(self) -> None:
        """Create the road and deterministic actors for the current episode."""

        self._elapsed_steps = 0
        self._lane_change_attempted = False
        self._behaviors = {}
        self._last_safety_status = None
        self._merge_success = False
        self._deadline_failed = False
        self._unsafe_lane_change_active = False
        self._unsafe_lane_change_event = False
        self._lane_change_completion_recorded = False
        self._lane_change_completion_event = False
        self._safe_lane_change_event = False
        episode_seed = self.np_random.integers(0, 2**32 - 1, dtype=np.uint32).item()
        self._episode_seed = int(episode_seed)
        self.current_layout = self.scenario_generator.generate(
            self.scenario_request,
            seed=self._episode_seed,
        )
        self._create_road()
        self._create_vehicles(self.current_layout)
        self._last_safety_status = self._evaluate_safety()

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
            vehicle_class = (
                ControlledVehicle
                if actor.vehicle_id == "ego"
                or actor.behavior_name in {"incoming_merge", "time_critical_merge"}
                else Vehicle
            )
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
            self.road.vehicles.append(vehicle)
            if actor.vehicle_id == "ego":
                self.controlled_vehicles.append(vehicle)
                self.vehicle = vehicle
            else:
                # Keep the explicitly generated lane object referenced during
                # development; it makes malformed network layouts fail loudly.
                if lane is None:
                    raise RuntimeError("Generated lane was not found")
            behavior = behavior_for_actor(actor, self.project_config)
            behavior.configure_vehicle(vehicle, actor)
            self._behaviors[actor.vehicle_id] = behavior

    def _simulate(self, action: Any | None = None) -> None:
        """Advance the world while applying each neighbor strategy per frame."""

        del action
        frames = int(self.config["simulation_frequency"] // self.config["policy_frequency"])
        dt = 1 / self.config["simulation_frequency"]
        for frame in range(frames):
            for vehicle in self.road.vehicles:
                if vehicle is self.vehicle:
                    continue
                behavior = self._behaviors.get(getattr(vehicle, "vehicle_id", ""))
                if behavior is not None:
                    behavior.before_step(vehicle, self.vehicle, dt)

            self.road.act()
            self.road.step(dt)

            # strong braking/collision response can cause negative speeds, which
            # are not supported by the project; normalize before constructing
            # any project state or safety metric is constructed
            for vehicle in self.road.vehicles:
                vehicle.speed = max(0.0, float(vehicle.speed))

            self.steps += 1
            if frame < frames - 1:
                self._automatic_rendering()
        self.enable_auto_render = False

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
        if project_action is DrivingAction.CHANGE_LANE:
            self._lane_change_attempted = True
        self.vehicle.act(self._translate_action(project_action))
        self.time += 1 / self.config["policy_frequency"]
        self._simulate(action=None)
        observation = self.observation_type.observe()
        reward = float(self._reward(project_action))
        self._last_safety_status = self._evaluate_safety()
        self._lane_change_completion_event = bool(
            self._last_safety_status.lane_change_completed
            and not self._lane_change_completion_recorded
        )
        safe_completion_event = bool(
            self._lane_change_completion_event
            and self._last_safety_status.safe_lane_change
        )
        if self._lane_change_completion_event:
            self._lane_change_completion_recorded = True
        if self._is_time_critical_merge():
            window_start = self.current_layout.merge_window_start_step
            window_end = self.current_layout.merge_window_end_step
            in_merge_window = bool(
                window_start is not None
                and window_end is not None
                and window_start <= self._elapsed_steps <= window_end
            )
            self._merge_success = bool(
                safe_completion_event and in_merge_window
            )
            deadline = self.current_layout.merge_deadline_steps
            collision = bool(self.vehicle and self.vehicle.crashed)
            self._deadline_failed = bool(
                deadline is not None
                and self._elapsed_steps >= deadline
                and not self._merge_success
                and not collision
            )
        unsafe_lane_change = bool(
            self._lane_change_attempted
            and self._last_safety_status.lane_change_completed
            and not self._last_safety_status.safe_lane_change
            and not self._merge_success
        )
        self._safe_lane_change_event = safe_completion_event
        self._unsafe_lane_change_event = (
            unsafe_lane_change and not self._unsafe_lane_change_active
        )
        self._unsafe_lane_change_active = unsafe_lane_change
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
        """Terminate on collision or completion/failure of a timed merge."""

        return bool(
            self.vehicle
            and (
                self.vehicle.crashed
                or self._merge_success
                or self._deadline_failed
            )
        )

    def _termination_reason(self) -> str | None:
        """Return the mutually exclusive reason for a terminal episode."""

        if self.vehicle is not None and self.vehicle.crashed:
            return "collision"
        if self._merge_success:
            return "merge_success"
        if self._deadline_failed:
            return "deadline_failure"
        return None

    def _is_truncated(self) -> bool:
        """Truncate after the configured episode duration."""

        duration = self.project_config.episode_duration_seconds
        if self._is_time_critical_merge():
            duration = self.project_config.time_critical_episode_duration_seconds
        max_steps = int(duration * self.project_config.policy_frequency)
        return self._elapsed_steps >= max_steps

    def _info(self, obs: np.ndarray, action: int | None = None) -> dict[str, Any]:
        """Return policy-safe public metadata without hidden simulator state."""

        del obs
        safety = self._last_safety_status or self._evaluate_safety()
        info: dict[str, Any] = {
            "elapsed_steps": self._elapsed_steps,
            "action": None if action is None else DrivingAction(int(action)),
            "collision": bool(self.vehicle and self.vehicle.crashed),
            "target_lane_index": self.project_config.target_lane_index,
            "background_vehicle_count": (
                self.current_layout.background_vehicle_count if self.current_layout else 0
            ),
            "minimum_gap": safety.minimum_gap,
            "minimum_ttc": safety.minimum_ttc,
            "gap_violation": safety.gap_violation,
            "ttc_violation": safety.ttc_violation,
            "lane_change_completed": safety.lane_change_completed,
            "lane_change_completed_event": self._lane_change_completion_event,
            "safe_lane_change": safety.safe_lane_change,
            "safe_lane_change_event": self._safe_lane_change_event,
            "termination_reason": self._termination_reason(),
        }
        if self._is_time_critical_merge():
            info.update(
                {
                    "deadline_failure": self._deadline_failed,
                    "merge_success": self._merge_success,
                    "task_success": self._merge_success,
                    "unsafe_lane_change": self._unsafe_lane_change_active,
                    "unsafe_lane_change_event": self._unsafe_lane_change_event,
                }
            )
        return info

    def debug_hidden_state(self) -> HiddenState:
        """Return complete simulator state only for explicit debug/oracle use."""

        if not self.debug:
            raise RuntimeError(
                "Hidden state is disabled; construct LaneChangeEnv(debug=True) for debugging"
            )
        if self.current_layout is None or self.vehicle is None or self.road is None:
            raise RuntimeError("Environment has not been reset")

        actors = {actor.vehicle_id: actor for actor in self.current_layout.actors}
        vehicles = tuple(
            self._vehicle_state(vehicle, actors.get(getattr(vehicle, "vehicle_id", "")))
            for vehicle in self.road.vehicles
        )
        return HiddenState(
            episode_seed=self._episode_seed if self._episode_seed is not None else -1,
            step=self._elapsed_steps,
            conflict_type=self.current_layout.conflict_type,
            conflict_role=self.current_layout.conflict_role,
            target_lane_index=self.current_layout.target_lane_index,
            target_distance=self.current_layout.target_distance,
            relative_speed=self.current_layout.relative_speed,
            background_vehicle_count=self.current_layout.background_vehicle_count,
            vehicles=vehicles,
            front_intent=self.current_layout.front_intent,
            rear_intent=self.current_layout.rear_intent,
            merge_deadline_steps=self.current_layout.merge_deadline_steps,
            merge_window_start_step=self.current_layout.merge_window_start_step,
            merge_window_end_step=self.current_layout.merge_window_end_step,
        )

    def create_communication_channel(self) -> CommunicationChannel:
        """Create the budgeted channel for the current environment episode."""

        return CommunicationChannel(self, request_cost=self.project_config.communication_cost)

    def query_neighbor(self, request_action: RequestAction) -> NeighborResponse:
        """Resolve a front/rear neighbor and ask its behavior for a reply.

        The conflict actor is selected by its generated front/rear role even when
        an incoming-merge vehicle has not entered the target lane yet. If no
        relevant vehicle exists, the queried slot truthfully returns a known
        ``NO_CONFLICT`` message at a far distance.
        """

        if self.current_layout is None or self.vehicle is None or self.road is None:
            raise RuntimeError("Environment has not been reset")
        try:
            role = {
                RequestAction.ASK_FRONT: ConflictRole.FRONT,
                RequestAction.ASK_REAR: ConflictRole.REAR,
            }[RequestAction(int(request_action))]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Only ASK_FRONT or ASK_REAR can query a neighbor: {request_action}"
            ) from error

        vehicles_by_id = {
            str(getattr(vehicle, "vehicle_id", "")): vehicle for vehicle in self.road.vehicles
        }
        if self._is_time_critical_merge():
            conflict_actor = (
                self.current_layout.front_conflict_vehicle
                if role is ConflictRole.FRONT
                else self.current_layout.rear_conflict_vehicle
            )
            selected_vehicle = vehicles_by_id.get(conflict_actor.vehicle_id)
        else:
            conflict_actor = self.current_layout.conflict_vehicle
            if self.current_layout.conflict_role is role:
                selected_vehicle = vehicles_by_id.get(conflict_actor.vehicle_id)
            else:
                selected_vehicle = self._nearest_target_lane_vehicle(role)

        if selected_vehicle is None:
            return NeighborResponse(
                role=role,
                vehicle_id=None,
                message=Message.no_conflict(DistanceBin.FAR, GapTrend.STABLE),
            )
        behavior = self._behaviors.get(str(getattr(selected_vehicle, "vehicle_id", "")))
        if behavior is None:
            raise RuntimeError("A queried vehicle has no registered neighbor behavior")
        return NeighborResponse(
            role=role,
            vehicle_id=str(selected_vehicle.vehicle_id),
            message=behavior.reply(selected_vehicle, self.vehicle),
        )

    def _nearest_target_lane_vehicle(self, role: ConflictRole) -> Any | None:
        candidates = []
        for vehicle in self.road.vehicles:
            if (
                vehicle is self.vehicle
                or vehicle.lane_index[2] != self.project_config.target_lane_index
            ):
                continue
            delta = float(vehicle.position[0] - self.vehicle.position[0])
            if role is ConflictRole.FRONT and delta >= 0:
                candidates.append((delta, vehicle))
            elif role is ConflictRole.REAR and delta < 0:
                candidates.append((abs(delta), vehicle))
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1] if candidates else None

    def _evaluate_safety(self) -> SafetyStatus:
        if self.vehicle is None or self.road is None:
            return SafetyStatus(
                collision=False,
                minimum_gap=float("inf"),
                minimum_ttc=float("inf"),
                gap_violation=False,
                ttc_violation=False,
                lane_change_completed=False,
                safe_lane_change=False,
            )
        return self._safety_checker.evaluate_vehicles(
            self.vehicle,
            (vehicle for vehicle in self.road.vehicles if vehicle is not self.vehicle),
            target_lane_index=self.project_config.target_lane_index,
            lane_change_attempted=self._lane_change_attempted,
        )

    @staticmethod
    def _vehicle_state(vehicle: Any, actor: ScenarioActor | None) -> VehicleState:
        lane_index = int(vehicle.lane_index[2])
        return VehicleState(
            vehicle_id=str(getattr(vehicle, "vehicle_id", "vehicle")),
            lane_index=lane_index,
            longitudinal_position=float(vehicle.position[0]),
            speed=max(0.0, float(vehicle.speed)),
            is_ego=str(getattr(vehicle, "vehicle_id", "")) == "ego",
            conflict_type=actor.conflict_type if actor is not None else None,
            target_lane_index=actor.target_lane_index if actor is not None else None,
            conflict_role=actor.conflict_role if actor is not None else None,
            intent=actor.intent if actor is not None else None,
        )

    def _is_time_critical_merge(self) -> bool:
        return bool(
            self.current_layout
            and self.current_layout.conflict_type is ConflictType.TIME_CRITICAL_MERGE
        )

    def observe(self) -> np.ndarray:
        """Return the stable project-owned local observation vector."""

        observation = self._build_local_observation()
        self._last_observation = observation
        return observation.to_array()

    def _build_local_observation(self) -> LocalObservation:
        if self.vehicle is None or self.current_layout is None:
            raise RuntimeError("Environment has not been reset")
        return self.observation_builder.build(
            self.vehicle,
            self.road.vehicles,
            background_vehicle_count=self.current_layout.background_vehicle_count,
        )
