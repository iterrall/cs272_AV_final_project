"""Deterministic free-oracle experiment required before request-policy learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from selective_communication.agents.driving.planner import (
    HeuristicDrivingPlanner,
    OracleSafetyPlanner,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.metrics import EpisodeMetrics
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.oracle import OracleInformationProvider
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest


@dataclass(frozen=True, slots=True)
class OracleComparison:
    """Results for no information and free hidden information on one seed."""

    no_information: EpisodeMetrics
    oracle: EpisodeMetrics

    @property
    def oracle_improves_safety(self) -> bool:
        """Whether the oracle improves at least one required safety measure."""

        return (
            self.oracle.collision_count < self.no_information.collision_count
            or self.oracle.ttc_violation_count < self.no_information.ttc_violation_count
            or self.oracle.gap_violation_count < self.no_information.gap_violation_count
        )

    @property
    def oracle_improves_task_without_more_collisions(self) -> bool:
        """Whether hidden information adds task success without a collision cost."""

        return bool(
            self.oracle.task_success
            and not self.no_information.task_success
            and self.oracle.collision_count <= self.no_information.collision_count
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return both metric sets for a reproducible experiment artifact."""

        return {
            "no_information": self.no_information.to_mapping(),
            "oracle": self.oracle.to_mapping(),
            "oracle_improves_safety": self.oracle_improves_safety,
            "oracle_improves_task_without_more_collisions": (
                self.oracle_improves_task_without_more_collisions
            ),
        }


def _run_episode(
    env: LaneChangeEnv,
    planner: HeuristicDrivingPlanner | OracleSafetyPlanner,
    config: EnvironmentConfig,
    *,
    seed: int,
    max_steps: int,
) -> EpisodeMetrics:
    env.reset(seed=seed)
    coordinator = DecisionCoordinator(
        env=env,
        channel=env.create_communication_channel(),
        planner=planner,
        reward_calculator=RewardCalculator(config),
    )
    for _ in range(max_steps):
        result = coordinator.step(RequestAction.NO_REQUEST)
        if result.terminated or result.truncated:
            break
    return coordinator.episode_metrics


def run_oracle_experiment(
    config: EnvironmentConfig,
    *,
    seed: int,
    scenario_request: ScenarioRequest,
    max_steps: int = 1,
) -> OracleComparison:
    """Compare a local-only heuristic against a free-information oracle."""

    no_information_env = LaneChangeEnv(config, scenario_request=scenario_request)
    oracle_env = LaneChangeEnv(config, scenario_request=scenario_request, debug=True)
    try:
        no_information_metrics = _run_episode(
            no_information_env,
            HeuristicDrivingPlanner(),
            config,
            seed=seed,
            max_steps=max_steps,
        )
        oracle_provider = OracleInformationProvider(oracle_env, config)
        oracle_metrics = _run_episode(
            oracle_env,
            OracleSafetyPlanner(oracle_provider),
            config,
            seed=seed,
            max_steps=max_steps,
        )
        return OracleComparison(no_information_metrics, oracle_metrics)
    finally:
        no_information_env.close()
        oracle_env.close()
