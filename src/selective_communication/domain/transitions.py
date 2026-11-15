"""Trajectory and transition records for reproducible experience collection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Transition:
    """One environment transition suitable for later world-model training."""

    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool


@dataclass(slots=True)
class EpisodeTrajectory:
    """A complete trajectory, preserving the episode boundary."""

    seed: int
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.observations = np.asarray(self.observations, dtype=np.float32)
        self.actions = np.asarray(self.actions, dtype=np.int64)
        self.rewards = np.asarray(self.rewards, dtype=np.float32)
        self.terminated = np.asarray(self.terminated, dtype=bool)
        self.truncated = np.asarray(self.truncated, dtype=bool)
        steps = len(self.actions)
        if self.observations.ndim != 2:
            raise ValueError("observations must have shape (steps + 1, features)")
        if len(self.observations) != steps + 1:
            raise ValueError("observations must contain one more row than actions")
        for name, values in (
            ("rewards", self.rewards),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
        ):
            if len(values) != steps:
                raise ValueError(f"{name} must have one value per action")

    @property
    def num_steps(self) -> int:
        return int(len(self.actions))

    @property
    def transitions(self) -> tuple[Transition, ...]:
        """Return immutable transition views for later dataset code."""

        return tuple(
            Transition(
                observation=self.observations[index],
                action=int(self.actions[index]),
                reward=float(self.rewards[index]),
                next_observation=self.observations[index + 1],
                terminated=bool(self.terminated[index]),
                truncated=bool(self.truncated[index]),
            )
            for index in range(self.num_steps)
        )

    def save(self, path: str | Path) -> Path:
        """Save arrays and JSON metadata in a compressed NumPy archive."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            seed=np.asarray(self.seed, dtype=np.int64),
            observations=self.observations,
            actions=self.actions,
            rewards=self.rewards,
            terminated=self.terminated,
            truncated=self.truncated,
            metadata_json=np.asarray(json.dumps(self.metadata, default=str)),
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> EpisodeTrajectory:
        """Load a trajectory saved by :meth:`save`."""

        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            return cls(
                seed=int(data["seed"].item()),
                observations=data["observations"],
                actions=data["actions"],
                rewards=data["rewards"],
                terminated=data["terminated"],
                truncated=data["truncated"],
                metadata=metadata,
            )
