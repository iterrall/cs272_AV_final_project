"""Seeded decision-episode collection for baselines and Phase 11 datasets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from selective_communication.agents.driving import (
    HeuristicDrivingPlanner,
)
from selective_communication.agents.interfaces import DrivingPlanner
from selective_communication.agents.request_policies import (
    CommunicationDecision,
    NoCommunicationRequestPolicy,
    RequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.experience import (
    DecisionEpisodeTrajectory,
)
from selective_communication.domain.messages import Message
from selective_communication.domain.states import ScenarioLayout
from selective_communication.environment.decision_window import (
    DecisionCoordinator,
)
from selective_communication.environment.lane_change_env import (
    LaneChangeEnv,
)
from selective_communication.environment.reward_calculator import (
    RewardCalculator,
)
from selective_communication.environment.scenario_generator import (
    ScenarioRequest,
)

RequestPolicyFactory = Callable[[int], RequestPolicy]
DrivingPlannerFactory = Callable[[int], DrivingPlanner]


def _scenario_metadata(layout: ScenarioLayout) -> dict[str, Any]:
    """Store scenario metadata separately from policy-facing features."""

    return {
        "conflict_type": layout.conflict_type.value,
        "conflict_role": layout.conflict_role.value,
        "traffic_density": layout.traffic_density.value,
        "target_lane_index": layout.target_lane_index,
        "target_distance": float(layout.target_distance),
        "relative_speed": float(layout.relative_speed),
        "background_vehicle_count": (
            layout.background_vehicle_count
        ),
    }


def _coerce_decision(
    value: CommunicationDecision | int,
) -> CommunicationDecision:
    if isinstance(value, CommunicationDecision):
        return value

    return CommunicationDecision.request(value)


def collect_decision_episode(
    env: LaneChangeEnv,
    *,
    seed: int,
    request_policy: RequestPolicy,
    driving_planner: DrivingPlanner,
    max_steps: int | None = None,
) -> DecisionEpisodeTrajectory:
    """Collect one communication-aware episode."""

    rng = np.random.default_rng(seed)
    observation, _ = env.reset(seed=seed)

    if env.current_layout is None:
        raise RuntimeError(
            "LaneChangeEnv did not create a scenario layout"
        )

    scenario = _scenario_metadata(env.current_layout)

    coordinator = DecisionCoordinator(
        env=env,
        channel=env.create_communication_channel(),
        planner=driving_planner,
        reward_calculator=RewardCalculator(
            env.project_config
        ),
    )

    observations = [
        np.asarray(observation, dtype=np.float32).copy()
    ]
    request_actions: list[int] = []
    message_bits: list[tuple[int, ...]] = []
    driving_actions: list[int] = []
    rewards: list[float] = []
    physical_rewards: list[float] = []
    driving_rewards: list[float] = []
    communication_costs: list[float] = []
    transmitted_bits: list[int] = []

    response_message_bits: list[
        tuple[
            tuple[int, ...],
            tuple[int, ...],
        ]
    ] = []

    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    collision: list[bool] = []
    safe_lane_change: list[bool] = []
    task_success: list[bool] = []
    ttc_violation: list[bool] = []
    gap_violation: list[bool] = []
    minimum_gap: list[float] = []
    minimum_ttc: list[float] = []

    full_communication = False
    steps = 0

    while max_steps is None or steps < max_steps:
        decision = _coerce_decision(
            request_policy.select_request(
                observation,
                rng,
            )
        )

        result = coordinator.step(decision)

        request_actions.append(
            int(result.request.request_action)
        )
        message_bits.append(
            result.request.message.encode()
        )
        driving_actions.append(
            int(result.driving_action)
        )
        rewards.append(float(result.net_reward))
        physical_rewards.append(
            float(result.physical_reward)
        )
        driving_rewards.append(
            float(result.driving_reward)
        )
        communication_costs.append(
            float(result.request.cost)
        )
        transmitted_bits.append(
            int(result.request.transmitted_bits)
        )

        response_bits = [
            response.message.encode()
            for response in result.request.responses
        ]

        while len(response_bits) < 2:
            response_bits.append(
                Message.unknown().encode()
            )

        response_message_bits.append(
            (
                response_bits[0],
                response_bits[1],
            )
        )

        full_communication = (
            full_communication
            or result.request.full_communication
        )

        terminated_values.append(
            bool(result.terminated)
        )
        truncated_values.append(
            bool(result.truncated)
        )
        collision.append(
            bool(result.metrics.collision)
        )
        safe_lane_change.append(
            bool(result.metrics.safe_lane_change)
        )
        task_success.append(
            bool(result.metrics.task_success)
        )
        ttc_violation.append(
            bool(result.metrics.ttc_violation)
        )
        gap_violation.append(
            bool(result.metrics.gap_violation)
        )
        minimum_gap.append(
            float(result.metrics.minimum_gap)
        )
        minimum_ttc.append(
            float(result.metrics.minimum_ttc)
        )

        observations.append(
            np.asarray(
                result.next_observation,
                dtype=np.float32,
            ).copy()
        )

        observation = result.next_observation
        steps += 1

        if result.terminated or result.truncated:
            break

    metadata = {
        "scenario": scenario,
        "request_policy": getattr(
            request_policy,
            "name",
            type(request_policy).__name__,
        ),
        "driving_planner": type(
            driving_planner
        ).__name__,
        "steps": steps,
        "full_communication": full_communication,
        "full_communication_slots": (
            2 if full_communication else 0
        ),
    }

    return DecisionEpisodeTrajectory(
        seed=seed,
        observations=np.stack(observations),
        request_actions=np.asarray(
            request_actions,
            dtype=np.int64,
        ),
        message_bits=np.asarray(
            message_bits,
            dtype=np.uint8,
        ),
        driving_actions=np.asarray(
            driving_actions,
            dtype=np.int64,
        ),
        rewards=np.asarray(
            rewards,
            dtype=np.float32,
        ),
        physical_rewards=np.asarray(
            physical_rewards,
            dtype=np.float32,
        ),
        driving_rewards=np.asarray(
            driving_rewards,
            dtype=np.float32,
        ),
        communication_costs=np.asarray(
            communication_costs,
            dtype=np.float32,
        ),
        transmitted_bits=np.asarray(
            transmitted_bits,
            dtype=np.int64,
        ),
        response_message_bits=np.asarray(
            response_message_bits,
            dtype=np.uint8,
        ),
        terminated=np.asarray(
            terminated_values,
            dtype=bool,
        ),
        truncated=np.asarray(
            truncated_values,
            dtype=bool,
        ),
        collision=np.asarray(
            collision,
            dtype=bool,
        ),
        safe_lane_change=np.asarray(
            safe_lane_change,
            dtype=bool,
        ),
        task_success=np.asarray(
            task_success,
            dtype=bool,
        ),
        ttc_violation=np.asarray(
            ttc_violation,
            dtype=bool,
        ),
        gap_violation=np.asarray(
            gap_violation,
            dtype=bool,
        ),
        minimum_gap=np.asarray(
            minimum_gap,
            dtype=np.float32,
        ),
        minimum_ttc=np.asarray(
            minimum_ttc,
            dtype=np.float32,
        ),
        metadata=metadata,
    )


def _component(
    factory_or_component: Any,
    seed: int,
) -> Any:
    """Create a fresh stateful component from a factory."""

    if (
        hasattr(factory_or_component, "select_request")
        or hasattr(factory_or_component, "plan")
    ):
        return factory_or_component

    return factory_or_component(seed)


def collect_decision_dataset(
    config: EnvironmentConfig,
    *,
    seeds: Sequence[int],
    request_policy_factory: (
        RequestPolicyFactory
        | RequestPolicy
        | None
    ) = None,
    driving_planner_factory: (
        DrivingPlannerFactory
        | DrivingPlanner
        | None
    ) = None,
    scenario_requests: Sequence[
        ScenarioRequest | None
    ]
    | None = None,
    max_steps: int | None = None,
):
    """Collect multiple seeded episodes."""

    from .dataset import DecisionDataset

    seed_values = tuple(
        int(value)
        for value in seeds
    )

    if not seed_values:
        raise ValueError(
            "At least one episode seed is required"
        )

    if (
        scenario_requests is not None
        and len(scenario_requests) != len(seed_values)
    ):
        raise ValueError(
            "scenario_requests must align one-for-one with seeds"
        )

    request_factory = (
        request_policy_factory
        or NoCommunicationRequestPolicy()
    )
    planner_factory = (
        driving_planner_factory
        or HeuristicDrivingPlanner()
    )

    episodes = []

    for index, episode_seed in enumerate(seed_values):
        scenario_request = (
            scenario_requests[index]
            if scenario_requests is not None
            else None
        )

        env = LaneChangeEnv(
            config,
            scenario_request=scenario_request,
        )

        try:
            request_policy = _component(
                request_factory,
                episode_seed,
            )
            planner = _component(
                planner_factory,
                episode_seed,
            )

            episodes.append(
                collect_decision_episode(
                    env,
                    seed=episode_seed,
                    request_policy=request_policy,
                    driving_planner=planner,
                    max_steps=max_steps,
                )
            )
        finally:
            env.close()

    return DecisionDataset(
        episodes=tuple(episodes),
        metadata={
            "schema": (
                "selective_communication_"
                "decision_dataset_v1"
            ),
            "seeds": list(seed_values),
            "observation_shape": list(
                episodes[0].observations.shape[1:]
            ),
            "message_width": Message.ENCODED_WIDTH,
        },
    )


def coverage_scenario_requests(
    config: EnvironmentConfig,
) -> tuple[ScenarioRequest, ...]:
    """Create a deterministic Phase 11 coverage grid."""

    from selective_communication.domain.enums import (
        ConflictRole,
        TrafficDensity,
    )

    distances = tuple(
        dict.fromkeys(
            config.target_distance_range
        )
    )
    relative_speeds = tuple(
        dict.fromkeys(
            config.relative_speed_range
        )
    )

    requests: list[ScenarioRequest] = []

    for conflict_type in config.conflict_types:
        roles = (
            (ConflictRole.REAR,)
            if conflict_type.value == "closing_gap"
            else (
                ConflictRole.FRONT,
                ConflictRole.REAR,
            )
        )

        for role in roles:
            for density in TrafficDensity:
                for distance in distances:
                    for relative_speed in relative_speeds:
                        requests.append(
                            ScenarioRequest(
                                conflict_type=conflict_type,
                                conflict_role=role,
                                traffic_density=density,
                                target_distance=float(
                                    distance
                                ),
                                relative_speed=float(
                                    relative_speed
                                ),
                            )
                        )

    return tuple(requests)