"""Integration tests for Lab 1-style seeded rollout collection."""

import numpy as np

from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.rollouts import collect_episode


def test_seeded_rollout_is_reproducible() -> None:
    config = EnvironmentConfig(episode_duration_seconds=3.0)
    first_env = LaneChangeEnv(config)
    second_env = LaneChangeEnv(config)
    try:
        first = collect_episode(first_env, seed=9)
        second = collect_episode(second_env, seed=9)
    finally:
        first_env.close()
        second_env.close()

    np.testing.assert_array_equal(first.observations, second.observations)
    np.testing.assert_array_equal(first.actions, second.actions)
    np.testing.assert_array_equal(first.rewards, second.rewards)
    assert first.metadata == second.metadata
