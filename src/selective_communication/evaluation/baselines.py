"""Fixed-seed baseline evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from selective_communication.agents.driving import (
    HeuristicDrivingPlanner,
    MessageAwareSafetyPlanner,
    RandomDrivingPlanner,
)
from selective_communication.agents.request_policies import (
    FullCommunicationRequestPolicy,
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
    RandomRequestPolicy,
    RequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.data.collection import (
    DrivingPlannerFactory,
    RequestPolicyFactory,
    collect_decision_dataset,
)
from selective_communication.data.dataset import DecisionDataset
from selective_communication.domain.metrics import EpisodeMetrics
from selective_communication.environment.scenario_generator import (
    ScenarioRequest,
)


@dataclass(frozen=True, slots=True)
class BaselineEvaluation:
    """Serializable result for one baseline."""

    policy_name: str
    dataset: DecisionDataset
    aggregate_metrics: EpisodeMetrics

    @property
    def episode_count(self) -> int:
        return len(self.dataset.episodes)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "episode_count": self.episode_count,
            "seeds": [
                episode.seed
                for episode in self.dataset.episodes
            ],
            "aggregate_metrics": (
                self.aggregate_metrics.to_mapping()
            ),
            "episodes": [
                {
                    "seed": episode.seed,
                    "steps": episode.num_steps,
                    "scenario": episode.metadata.get(
                        "scenario",
                        {},
                    ),
                    "metrics": (
                        episode.episode_metrics().to_mapping()
                    ),
                    "full_communication_messages": (
                        episode.response_message_bits.tolist()
                        if episode.metadata.get(
                            "full_communication",
                            False,
                        )
                        else []
                    ),
                }
                for episode in self.dataset.episodes
            ],
        }


def _aggregate(
    dataset: DecisionDataset,
) -> EpisodeMetrics:
    aggregate = EpisodeMetrics()

    for episode in dataset.episodes:
        aggregate.merge(
            episode.episode_metrics()
        )

    return aggregate


def evaluate_baseline(
    config: EnvironmentConfig,
    *,
    policy_name: str,
    request_policy_factory: RequestPolicyFactory | RequestPolicy,
    driving_planner_factory: DrivingPlannerFactory,
    seeds: Sequence[int],
    scenario_requests: Sequence[
        ScenarioRequest | None
    ]
    | None = None,
    max_steps: int | None = None,
) -> BaselineEvaluation:
    dataset = collect_decision_dataset(
        config,
        seeds=seeds,
        request_policy_factory=request_policy_factory,
        driving_planner_factory=driving_planner_factory,
        scenario_requests=scenario_requests,
        max_steps=max_steps,
    )

    return BaselineEvaluation(
        policy_name=policy_name,
        dataset=dataset,
        aggregate_metrics=_aggregate(dataset),
    )


def required_baseline_factories(
    config: EnvironmentConfig,
    *,
    random_request_probability: float = 1.0,
    include_random_driving: bool = False,
) -> dict[
    str,
    tuple[
        RequestPolicyFactory,
        DrivingPlannerFactory,
    ],
]:
    factories = {
        "no_communication": (
            lambda seed: NoCommunicationRequestPolicy(),
            lambda seed: HeuristicDrivingPlanner(),
        ),
        "full_communication": (
            lambda seed: FullCommunicationRequestPolicy(),
            lambda seed: MessageAwareSafetyPlanner(),
        ),
        "random_request": (
            lambda seed: RandomRequestPolicy(
                random_request_probability
            ),
            lambda seed: MessageAwareSafetyPlanner(),
        ),
        "planning_value": (
            lambda seed: PlanningValueRequestPolicy(config),
            lambda seed: MessageAwareSafetyPlanner(),
        ),
    }

    if include_random_driving:
        factories["random_driving"] = (
            lambda seed: NoCommunicationRequestPolicy(),
            lambda seed: RandomDrivingPlanner(
                seed=int(seed)
            ),
        )

    return factories


def evaluate_required_baselines(
    config: EnvironmentConfig,
    *,
    seeds: Sequence[int],
    scenario_requests: Sequence[
        ScenarioRequest | None
    ]
    | None = None,
    max_steps: int | None = None,
    random_request_probability: float = 1.0,
) -> dict[str, BaselineEvaluation]:
    results = {}

    for name, (
        request_factory,
        planner_factory,
    ) in required_baseline_factories(
        config,
        random_request_probability=(
            random_request_probability
        ),
    ).items():
        results[name] = evaluate_baseline(
            config,
            policy_name=name,
            request_policy_factory=request_factory,
            driving_planner_factory=planner_factory,
            seeds=seeds,
            scenario_requests=scenario_requests,
            max_steps=max_steps,
        )

    return results


def evaluate_random_driving_baseline(
    config: EnvironmentConfig,
    *,
    seeds: Sequence[int],
    scenario_requests: Sequence[
        ScenarioRequest | None
    ]
    | None = None,
    max_steps: int | None = None,
) -> BaselineEvaluation:
    return evaluate_baseline(
        config,
        policy_name="random_driving",
        request_policy_factory=(
            lambda seed: NoCommunicationRequestPolicy()
        ),
        driving_planner_factory=(
            lambda seed: RandomDrivingPlanner(seed=seed)
        ),
        seeds=seeds,
        scenario_requests=scenario_requests,
        max_steps=max_steps,
    )


def evaluate_all_prelearning_baselines(
    config: EnvironmentConfig,
    *,
    seeds: Sequence[int],
    scenario_requests: Sequence[
        ScenarioRequest | None
    ]
    | None = None,
    max_steps: int | None = None,
    random_request_probability: float = 1.0,
) -> dict[str, BaselineEvaluation]:
    results = evaluate_required_baselines(
        config,
        seeds=seeds,
        scenario_requests=scenario_requests,
        max_steps=max_steps,
        random_request_probability=(
            random_request_probability
        ),
    )

    results["random_driving"] = (
        evaluate_random_driving_baseline(
            config,
            seeds=seeds,
            scenario_requests=scenario_requests,
            max_steps=max_steps,
        )
    )

    return results