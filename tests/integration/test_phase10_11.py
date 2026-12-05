"""Integration tests for baselines and dataset collection."""

import numpy as np

from selective_communication.agents.driving import (
    MessageAwareSafetyPlanner,
)
from selective_communication.agents.request_policies import (
    FullCommunicationRequestPolicy,
    NoCommunicationRequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.data.collection import (
    collect_decision_dataset,
)
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import (
    ConflictRole,
    ConflictType,
)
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
from selective_communication.evaluation import (
    evaluate_required_baselines,
)


def _scenario() -> ScenarioRequest:
    return ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=20.0,
        relative_speed=2.0,
        background_vehicle_count=0,
    )


def test_full_communication_records_two_replies() -> None:
    config = EnvironmentConfig(
        episode_duration_seconds=3.0
    )

    env = LaneChangeEnv(
        config,
        scenario_request=_scenario(),
    )

    try:
        env.reset(seed=5)

        coordinator = DecisionCoordinator(
            env=env,
            channel=env.create_communication_channel(),
            planner=MessageAwareSafetyPlanner(),
            reward_calculator=RewardCalculator(config),
        )

        decision = FullCommunicationRequestPolicy().select_request(
            env.observe(),
            np.random.default_rng(5),
        )

        result = coordinator.step(decision)
    finally:
        env.close()

    assert result.request.full_communication
    assert len(result.request.responses) == 2
    assert (
        result.request.request_action
        is RequestAction.NO_REQUEST
    )
    assert result.request.transmitted_bits == (
        2 * result.request.message.bit_count
    )
    assert result.request.cost == (
        2 * config.communication_cost
    )
    assert result.metrics.requested_slots == 2


def test_full_communication_dataset_persists_replies() -> None:
    config = EnvironmentConfig(
        episode_duration_seconds=3.0
    )

    dataset = collect_decision_dataset(
        config,
        seeds=(6,),
        request_policy_factory=FullCommunicationRequestPolicy(),
        driving_planner_factory=MessageAwareSafetyPlanner(),
        scenario_requests=(_scenario(),),
        max_steps=1,
    )

    episode = dataset.episodes[0]

    assert episode.response_message_bits.shape == (
        1,
        2,
        6,
    )
    assert episode.metadata["full_communication"]
    assert episode.response_message_bits[0].shape == (
        2,
        6,
    )


def test_baselines_use_common_seeds() -> None:
    config = EnvironmentConfig(
        episode_duration_seconds=3.0
    )

    seeds = (10, 11)
    requests = (_scenario(), _scenario())

    first = evaluate_required_baselines(
        config,
        seeds=seeds,
        scenario_requests=requests,
        max_steps=2,
    )

    second = evaluate_required_baselines(
        config,
        seeds=seeds,
        scenario_requests=requests,
        max_steps=2,
    )

    assert set(first) == {
        "no_communication",
        "full_communication",
        "random_request",
        "planning_value",
    }

    for name in first:
        assert [
            episode.seed
            for episode in first[name].dataset.episodes
        ] == list(seeds)

        np.testing.assert_array_equal(
            first[name].dataset.episodes[0].observations,
            second[name].dataset.episodes[0].observations,
        )

        assert (
            first[name].aggregate_metrics.to_mapping()
            == second[name].aggregate_metrics.to_mapping()
        )


def test_dataset_preserves_scenario_metadata() -> None:
    config = EnvironmentConfig(
        episode_duration_seconds=3.0
    )

    dataset = collect_decision_dataset(
        config,
        seeds=(17,),
        request_policy_factory=NoCommunicationRequestPolicy(),
        driving_planner_factory=MessageAwareSafetyPlanner(),
        scenario_requests=(_scenario(),),
        max_steps=1,
    )

    episode = dataset.episodes[0]

    assert (
        episode.metadata["scenario"]["conflict_type"]
        == "closing_gap"
    )
    assert "conflict_type" not in dataset.metadata
    assert episode.message_bits.shape == (
        episode.num_steps,
        6,
    )