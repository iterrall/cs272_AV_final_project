"""Matched selective-communication versus no-communication experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from selective_communication.agents.driving import MessageAwareSafetyPlanner
from selective_communication.agents.request_policies import (
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
    RequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.data.collection import collect_decision_episode
from selective_communication.domain.metrics import EpisodeMetrics
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.scenario_generator import ScenarioRequest

_COMPARISON_FIELDS = (
    "steps",
    "collision_count",
    "ttc_violation_count",
    "gap_violation_count",
    "lane_change_attempt_count",
    "lane_change_completed_count",
    "safe_lane_change_count",
    "unsafe_lane_change_count",
    "merge_success_count",
    "task_success",
    "driving_reward",
    "request_count",
    "transmitted_bits",
    "communication_cost",
    "net_reward",
)


@dataclass(frozen=True, slots=True)
class SelectiveCommunicationComparison:
    """Matched episode metrics and selective-minus-no-request deltas."""

    no_communication: EpisodeMetrics
    selective_communication: EpisodeMetrics

    @property
    def differences(self) -> dict[str, float]:
        """Return selective-minus-no-communication values for all outcomes."""

        no_mapping = self.no_communication.to_mapping()
        selective_mapping = self.selective_communication.to_mapping()
        return {
            field: float(selective_mapping[field]) - float(no_mapping[field])
            for field in _COMPARISON_FIELDS
        }

    def to_mapping(self) -> dict[str, Any]:
        """Return both metric sets and their directly comparable deltas."""

        return {
            "no_communication": self.no_communication.to_mapping(),
            "selective_communication": self.selective_communication.to_mapping(),
            "selective_minus_no_communication": self.differences,
        }


def run_selective_vs_no_communication_experiment(
    config: EnvironmentConfig,
    *,
    seed: int,
    scenario_request: ScenarioRequest | None = None,
    max_steps: int | None = None,
    selective_request_policy: RequestPolicy | None = None,
) -> SelectiveCommunicationComparison:
    """Evaluate planning-value selective requests against no requests.

    Both episodes use the same configuration, seed, scenario request, and
    message-aware driving planner. Neither environment enables debug hidden
    state. The default selective policy is ``PlanningValueRequestPolicy``.
    """

    selective_policy = selective_request_policy or PlanningValueRequestPolicy(config)
    no_environment = LaneChangeEnv(config, scenario_request=scenario_request)
    selective_environment = LaneChangeEnv(config, scenario_request=scenario_request)
    try:
        no_episode = collect_decision_episode(
            no_environment,
            seed=seed,
            request_policy=NoCommunicationRequestPolicy(),
            driving_planner=MessageAwareSafetyPlanner(),
            max_steps=max_steps,
        )
        selective_episode = collect_decision_episode(
            selective_environment,
            seed=seed,
            request_policy=selective_policy,
            driving_planner=MessageAwareSafetyPlanner(),
            max_steps=max_steps,
        )
        if no_episode.metadata["scenario"] != selective_episode.metadata["scenario"]:
            raise AssertionError("Matched selective comparison generated different scenarios")
        return SelectiveCommunicationComparison(
            no_communication=no_episode.episode_metrics(),
            selective_communication=selective_episode.episode_metrics(),
        )
    finally:
        no_environment.close()
        selective_environment.close()
