"""Unit tests for Phase 10 request-policy boundaries."""

import numpy as np

from selective_communication.agents.request_policies import (
    CommunicationDecision,
    FullCommunicationRequestPolicy,
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
    RandomRequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction


def test_no_and_full_policies_have_explicit_communication_modes() -> None:
    observation = np.zeros(8, dtype=np.float32)
    rng = np.random.default_rng(4)

    no_request = NoCommunicationRequestPolicy().select_request(observation, rng)
    full = FullCommunicationRequestPolicy().select_request(observation, rng)

    assert no_request == CommunicationDecision.no_request()
    assert full.full_communication
    assert full.request_action is RequestAction.NO_REQUEST


def test_random_policy_is_reproducible_from_the_supplied_rng() -> None:
    observation = np.zeros(8, dtype=np.float32)
    first_rng = np.random.default_rng(8)
    second_rng = np.random.default_rng(8)
    policy = RandomRequestPolicy(request_probability=1.0)

    first = [policy.select_request(observation, first_rng) for _ in range(8)]
    second = [policy.select_request(observation, second_rng) for _ in range(8)]

    assert first == second
    assert {item.request_action for item in first} <= {
        RequestAction.ASK_FRONT,
        RequestAction.ASK_REAR,
    }


def test_planning_value_policy_uses_only_visible_kinematics() -> None:
    policy = PlanningValueRequestPolicy(EnvironmentConfig())
    observation = np.asarray([20.0, 0.0, 1.0, 4.0, -1.0, 30.0, 0.0, 0.0], dtype=np.float32)

    decision = policy.select_request(observation, np.random.default_rng(0))

    assert decision.request_action is RequestAction.ASK_FRONT


def test_planning_value_policy_does_not_repeat_the_same_risk_query() -> None:
    policy = PlanningValueRequestPolicy(EnvironmentConfig())
    observation = np.asarray(
        [20.0, 0.0, 1.0, 500.0, 0.0, 20.0, 5.0, 0.0],
        dtype=np.float32,
    )
    rng = np.random.default_rng(7)

    first = policy.select_request(observation, rng)
    second = policy.select_request(observation, rng)

    assert first.request_action is RequestAction.ASK_REAR
    assert second == CommunicationDecision.no_request()

