"""Seeded episode and transition collection for baselines and later learning."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from selective_communication.domain.transitions import EpisodeTrajectory

from .lane_change_env import LaneChangeEnv

Policy = Callable[[np.ndarray, dict[str, Any], np.random.Generator], int]

_POLICY_INFO_KEYS = (
    "elapsed_steps",
    "target_lane_index",
    "background_vehicle_count",
)


def random_policy(
    observation: np.ndarray,
    info: dict[str, Any],
    rng: np.random.Generator,
    *,
    action_count: int,
) -> int:
    """Choose a reproducible random driving action."""

    del observation, info
    return int(rng.integers(0, action_count))


def _scenario_metadata(info: dict[str, Any]) -> dict[str, Any]:
    """Keep only public metadata in trajectories collected by learned policies."""

    return {
        "target_lane_index": info.get("target_lane_index"),
        "background_vehicle_count": info.get("background_vehicle_count"),
    }


def _policy_info(info: dict[str, Any]) -> dict[str, Any]:
    """Pass only public context to a policy, even in a debug-enabled env."""

    return {key: info[key] for key in _POLICY_INFO_KEYS if key in info}


def collect_episode(
    env: LaneChangeEnv,
    *,
    seed: int,
    policy: Policy | None = None,
    max_steps: int | None = None,
) -> EpisodeTrajectory:
    """Collect one complete seeded trajectory from a HighwayEnv environment."""

    rng = np.random.default_rng(seed)
    observation, info = env.reset(seed=seed)
    observations = [np.asarray(observation, dtype=np.float32).copy()]
    actions: list[int] = []
    rewards: list[float] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    steps = 0

    while True:
        if max_steps is not None and steps >= max_steps:
            break
        if policy is None:
            action = random_policy(
                observation,
                _policy_info(info),
                rng,
                action_count=env.action_space.n,
            )
        else:
            action = int(policy(observation, _policy_info(info), rng))
        if not env.action_space.contains(action):
            raise ValueError(f"Policy produced invalid action: {action}")

        next_observation, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        observations.append(np.asarray(next_observation, dtype=np.float32).copy())
        observation = next_observation
        steps += 1
        if terminated or truncated:
            break

    return EpisodeTrajectory(
        seed=seed,
        observations=np.stack(observations),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated_values, dtype=bool),
        truncated=np.asarray(truncated_values, dtype=bool),
        metadata={"scenario": _scenario_metadata(info), "steps": steps},
    )
