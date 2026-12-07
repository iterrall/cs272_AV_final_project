"""Diagnostics for selective requests in front time-critical merges."""

import numpy as np

from selective_communication.agents.driving import MessageAwareSafetyPlanner
from selective_communication.agents.request_policies import (
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest


def _front_merge() -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.TIME_CRITICAL_MERGE,
        conflict_role=ConflictRole.FRONT,
        target_distance=20.0,
        relative_speed=0.0,
        background_vehicle_count=0,
    )


def _trace(seed: int, policy, label: str) -> tuple[dict, list[dict]]:
    config = EnvironmentConfig(time_critical_episode_duration_seconds=8.0)
    env = LaneChangeEnv(config, scenario_request=_front_merge())
    try:
        observation, _ = env.reset(seed=seed)
        initial_observation = observation.copy()
        layout = env.current_layout
        assert layout is not None
        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(config),
        )
        rng = np.random.default_rng(seed)
        rows = []
        for step in range(1, 6):
            decision = policy.select_request(observation, rng)
            result = coordinator.step(decision)
            info = result.info
            row = {
                "step": step,
                "communication_action": decision.request_action.name,
                "message": result.request.message.to_mapping(),
                "ego_lane": int(env.vehicle.lane_index[2]),
                "target_lane": config.target_lane_index,
                "ego_speed": round(float(env.vehicle.speed), 3),
                "gap": round(float(info["minimum_gap"]), 3),
                "ttc": round(float(info["minimum_ttc"]), 3),
                "driving_action": result.driving_action.name,
                "collision": bool(info["collision"]),
                "merge_window": (
                    layout.merge_window_start_step,
                    layout.merge_window_end_step,
                ),
                "deadline": layout.merge_deadline_steps,
                "lane_change_attempted": result.metrics.lane_change_attempted,
                "lane_change_completed": result.metrics.lane_change_completed,
                "deadline_failure": result.metrics.deadline_failure,
                "merge_success": result.metrics.merge_success,
                "task_success": result.metrics.task_success,
                "termination_reason": info.get("termination_reason"),
                "terminated": result.terminated,
            }
            print(f"{label} seed={seed} {row}")
            rows.append(row)
            observation = result.next_observation
            if result.terminated or result.truncated:
                break
        return {
            "front_intent": layout.front_intent,
            "rear_intent": layout.rear_intent,
            "actors": tuple(
                (actor.vehicle_id, actor.longitudinal_position, actor.speed)
                for actor in layout.actors
            ),
            "observation": initial_observation,
            "metrics": coordinator.episode_metrics.to_mapping(),
        }, rows
    finally:
        env.close()


def test_front_merge_trace_for_seeds_22_and_23_records_deadline_failure_without_collision() -> None:
    for seed in (22, 23):
        no_result, no_rows = _trace(seed, NoCommunicationRequestPolicy(), "no")
        selective_result, selective_rows = _trace(
            seed,
            PlanningValueRequestPolicy(EnvironmentConfig()),
            "selective",
        )

        np.testing.assert_array_equal(no_result["observation"], selective_result["observation"])
        assert no_result["actors"] == selective_result["actors"]
        assert no_result["metrics"]["collision_count"] == 0
        assert selective_result["metrics"]["collision_count"] == 0
        assert any(row["communication_action"] != "NO_REQUEST" for row in selective_rows)
        assert all(row["collision"] is False for row in no_rows + selective_rows)
        assert no_rows[-1]["termination_reason"] == "deadline_failure"
        assert selective_rows[-1]["termination_reason"] == "deadline_failure"
        assert no_rows[-1]["deadline_failure"] is True
        assert selective_rows[-1]["deadline_failure"] is True
        assert no_rows[-1]["task_success"] is False
        assert selective_rows[-1]["task_success"] is False


def test_seed_changes_hidden_intents_but_not_controlled_initial_geometry() -> None:
    layouts = []
    for seed in range(22, 27):
        env = LaneChangeEnv(
            EnvironmentConfig(time_critical_episode_duration_seconds=8.0),
            scenario_request=_front_merge(),
            debug=True,
        )
        try:
            observation, _ = env.reset(seed=seed)
            hidden = env.debug_hidden_state()
            layouts.append(
                (
                    hidden.front_intent,
                    hidden.rear_intent,
                    tuple(
                        (
                            vehicle.vehicle_id,
                            vehicle.longitudinal_position,
                            vehicle.speed,
                        )
                        for vehicle in hidden.vehicles
                    ),
                    observation.copy(),
                )
            )
        finally:
            env.close()

    assert layouts[0][:2] == layouts[1][:2]
    assert len({layout[:2] for layout in layouts}) > 1
    for layout in layouts[1:]:
        assert layout[2] == layouts[0][2]
        np.testing.assert_array_equal(layout[3], layouts[0][3])
