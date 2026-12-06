"""Deterministic free-oracle experiment required before request-policy learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from selective_communication.agents.driving.planner import (
    CommunicationOraclePlanner,
    HeuristicDrivingPlanner,
)
from selective_communication.agents.request_policies import CommunicationDecision
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.metrics import EpisodeMetrics
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.reward_calculator import RewardCalculator
from selective_communication.environment.scenario_generator import ScenarioRequest


@dataclass(frozen=True, slots=True)
class OracleComparison:
    """Results for no information and free hidden information on one seed."""

    no_information: EpisodeMetrics
    oracle: EpisodeMetrics

    @property
    def oracle_improves_safety(self) -> bool:
        """Whether the oracle reduces at least one violation count.

        This is intentionally a narrow safety diagnostic, not a task-success
        or communication-benefit criterion.
        """

        return (
            self.oracle.collision_count < self.no_information.collision_count
            or self.oracle.ttc_violation_count < self.no_information.ttc_violation_count
            or self.oracle.gap_violation_count < self.no_information.gap_violation_count
        )

    @property
    def oracle_improves_safety_without_harming_task(self) -> bool:
        """Whether safety violations fall without degrading task outcomes."""

        return bool(
            self.oracle.collision_count <= self.no_information.collision_count
            and self.oracle.task_success >= self.no_information.task_success
            and self.oracle.safe_lane_change_count
            >= self.no_information.safe_lane_change_count
            and (
                self.oracle.ttc_violation_count < self.no_information.ttc_violation_count
                or self.oracle.gap_violation_count < self.no_information.gap_violation_count
            )
        )

    @property
    def oracle_improves_return(self) -> bool:
        """Whether hidden information produces a strictly higher return."""

        return self.oracle.net_reward > self.no_information.net_reward

    @property
    def oracle_has_pareto_benefit(self) -> bool:
        """Whether the oracle is no worse overall and strictly better somewhere."""

        no_worse = bool(
            self.oracle.collision_count <= self.no_information.collision_count
            and self.oracle.task_success >= self.no_information.task_success
            and self.oracle.safe_lane_change_count
            >= self.no_information.safe_lane_change_count
            and self.oracle.net_reward >= self.no_information.net_reward
        )
        strict_improvement = bool(
            self.oracle.collision_count < self.no_information.collision_count
            or self.oracle.task_success > self.no_information.task_success
            or self.oracle.safe_lane_change_count
            > self.no_information.safe_lane_change_count
            or self.oracle.ttc_violation_count < self.no_information.ttc_violation_count
            or self.oracle.gap_violation_count < self.no_information.gap_violation_count
            or self.oracle.net_reward > self.no_information.net_reward
        )
        return no_worse and strict_improvement

    @staticmethod
    def _rate(metrics: EpisodeMetrics, count: int) -> float:
        return float(count / metrics.steps) if metrics.steps else 0.0

    @property
    def oracle_improvement_report(self) -> dict[str, Any]:
        """Return separate directional comparisons for every outcome dimension."""

        no_information_collision_rate = self._rate(
            self.no_information, self.no_information.collision_count
        )
        oracle_collision_rate = self._rate(self.oracle, self.oracle.collision_count)
        no_information_ttc_rate = self._rate(
            self.no_information, self.no_information.ttc_violation_count
        )
        oracle_ttc_rate = self._rate(self.oracle, self.oracle.ttc_violation_count)
        no_information_gap_rate = self._rate(
            self.no_information, self.no_information.gap_violation_count
        )
        oracle_gap_rate = self._rate(self.oracle, self.oracle.gap_violation_count)
        no_information_task = bool(
            self.no_information.task_success and self.no_information.collision_count == 0
        )
        oracle_task = bool(self.oracle.task_success and self.oracle.collision_count == 0)
        return {
            "collision_rate": {
                "no_information": no_information_collision_rate,
                "oracle": oracle_collision_rate,
                "delta_oracle_minus_no_information": (
                    oracle_collision_rate - no_information_collision_rate
                ),
                "improved": oracle_collision_rate < no_information_collision_rate,
            },
            "ttc_violations": {
                "no_information": self.no_information.ttc_violation_count,
                "oracle": self.oracle.ttc_violation_count,
                "no_information_rate": no_information_ttc_rate,
                "oracle_rate": oracle_ttc_rate,
                "delta_oracle_minus_no_information": (
                    self.oracle.ttc_violation_count - self.no_information.ttc_violation_count
                ),
                "improved": self.oracle.ttc_violation_count
                < self.no_information.ttc_violation_count,
            },
            "gap_violations": {
                "no_information": self.no_information.gap_violation_count,
                "oracle": self.oracle.gap_violation_count,
                "no_information_rate": no_information_gap_rate,
                "oracle_rate": oracle_gap_rate,
                "delta_oracle_minus_no_information": (
                    self.oracle.gap_violation_count - self.no_information.gap_violation_count
                ),
                "improved": self.oracle.gap_violation_count
                < self.no_information.gap_violation_count,
            },
            "safe_lane_changes": {
                "no_information": self.no_information.safe_lane_change_count,
                "oracle": self.oracle.safe_lane_change_count,
                "delta_oracle_minus_no_information": (
                    self.oracle.safe_lane_change_count
                    - self.no_information.safe_lane_change_count
                ),
                "improved": self.oracle.safe_lane_change_count
                > self.no_information.safe_lane_change_count,
            },
            "collision_free_task_success": {
                "no_information": no_information_task,
                "oracle": oracle_task,
                "improved": oracle_task and not no_information_task,
            },
            "safety_without_harming_task": {
                "improved": self.oracle_improves_safety_without_harming_task,
            },
            "return": {
                "no_information": self.no_information.net_reward,
                "oracle": self.oracle.net_reward,
                "delta_oracle_minus_no_information": (
                    self.oracle.net_reward - self.no_information.net_reward
                ),
                "improved": self.oracle.net_reward > self.no_information.net_reward,
            },
            "pareto_benefit": {
                "improved": self.oracle_has_pareto_benefit,
            },
        }

    @property
    def oracle_has_meaningful_benefit(self) -> bool:
        """Retain the legacy name for the explicit Pareto benefit criterion."""

        return self.oracle_has_pareto_benefit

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
            "oracle_improves_safety_without_harming_task": (
                self.oracle_improves_safety_without_harming_task
            ),
            "oracle_improves_return": self.oracle_improves_return,
            "oracle_has_pareto_benefit": self.oracle_has_pareto_benefit,
            "oracle_has_meaningful_benefit": self.oracle_has_meaningful_benefit,
            "oracle_improvement_report": self.oracle_improvement_report,
            "oracle_improves_task_without_more_collisions": (
                self.oracle_improves_task_without_more_collisions
            ),
        }


def _run_episode(
    env: LaneChangeEnv,
    planner: HeuristicDrivingPlanner | CommunicationOraclePlanner,
    config: EnvironmentConfig,
    *,
    seed: int,
    max_steps: int,
    request_decision: CommunicationDecision,
) -> EpisodeMetrics:
    env.reset(seed=seed)
    coordinator = DecisionCoordinator(
        env=env,
        channel=env.create_communication_channel(),
        planner=planner,
        reward_calculator=RewardCalculator(config),
    )
    for _ in range(max_steps):
        result = coordinator.step(request_decision)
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
    """Compare no communication against a channel-based full-communication oracle."""

    no_information_env = LaneChangeEnv(config, scenario_request=scenario_request)
    oracle_env = LaneChangeEnv(config, scenario_request=scenario_request)
    try:
        no_information_metrics = _run_episode(
            no_information_env,
            HeuristicDrivingPlanner(),
            config,
            seed=seed,
            max_steps=max_steps,
            request_decision=CommunicationDecision.no_request(),
        )
        oracle_metrics = _run_episode(
            oracle_env,
            CommunicationOraclePlanner(),
            config,
            seed=seed,
            max_steps=max_steps,
            request_decision=CommunicationDecision.full_information(),
        )
        return OracleComparison(no_information_metrics, oracle_metrics)
    finally:
        no_information_env.close()
        oracle_env.close()
