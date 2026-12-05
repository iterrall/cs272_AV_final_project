"""NumPy transition datasets for world-model training."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from selective_communication.domain.experience import (
    DecisionEpisodeTrajectory,
)


@dataclass(frozen=True, slots=True)
class ObservationNormalizer:
    """Normalize observations using training-split statistics."""

    mean: np.ndarray
    scale: np.ndarray
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        mean = np.asarray(
            self.mean,
            dtype=np.float32,
        )
        scale = np.asarray(
            self.scale,
            dtype=np.float32,
        )

        if mean.ndim != 1:
            raise ValueError(
                "mean must be one-dimensional"
            )

        if scale.shape != mean.shape:
            raise ValueError(
                "mean and scale must have equal shapes"
            )

        if (
            np.any(~np.isfinite(mean))
            or np.any(~np.isfinite(scale))
        ):
            raise ValueError(
                "normalization statistics must be finite"
            )

        if np.any(scale <= 0):
            raise ValueError(
                "normalization scale must be positive"
            )

        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def fit(
        cls,
        episodes: tuple[
            DecisionEpisodeTrajectory,
            ...,
        ]
        | list[DecisionEpisodeTrajectory],
    ) -> ObservationNormalizer:
        """Fit statistics from training episodes."""

        if not episodes:
            raise ValueError(
                "At least one training episode is required"
            )

        values = np.concatenate(
            [
                np.asarray(
                    episode.observations[:-1],
                    dtype=np.float32,
                )
                for episode in episodes
            ],
            axis=0,
        )

        if values.size == 0:
            raise ValueError(
                "Training episodes must contain transitions"
            )

        mean = values.mean(axis=0)
        scale = np.maximum(
            values.std(axis=0),
            1e-6,
        )

        return cls(
            mean=mean,
            scale=scale,
        )

    def transform(
        self,
        values: np.ndarray,
    ) -> np.ndarray:
        """Normalize one or more observations."""

        array = np.asarray(
            values,
            dtype=np.float32,
        )

        if array.shape[-1:] != self.mean.shape:
            raise ValueError(
                "Unexpected observation shape: "
                f"{array.shape}"
            )

        return (
            (array - self.mean)
            / (self.scale + self.epsilon)
        ).astype(np.float32)

    def inverse_transform(
        self,
        values: np.ndarray,
    ) -> np.ndarray:
        """Convert normalized observations back."""

        array = np.asarray(
            values,
            dtype=np.float32,
        )

        return (
            array * (self.scale + self.epsilon)
            + self.mean
        ).astype(np.float32)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_mapping(
        cls,
        values: dict[str, Any],
    ) -> ObservationNormalizer:
        return cls(
            mean=np.asarray(
                values["mean"],
                dtype=np.float32,
            ),
            scale=np.asarray(
                values["scale"],
                dtype=np.float32,
            ),
            epsilon=float(
                values.get("epsilon", 1e-6)
            ),
        )


class TransitionDataset:
    """Flat deterministic transition view over episodes."""

    MODEL_INPUT_KEYS = (
        "obs",
        "next_obs",
        "message_bits",
        "action",
    )

    def __init__(
        self,
        episodes: tuple[
            DecisionEpisodeTrajectory,
            ...,
        ]
        | list[DecisionEpisodeTrajectory],
        *,
        normalizer: ObservationNormalizer | None = None,
    ) -> None:
        self.episodes = tuple(episodes)
        self.normalizer = normalizer

        self._index = tuple(
            (
                episode_index,
                step,
            )
            for episode_index, episode in enumerate(
                self.episodes
            )
            for step in range(episode.num_steps)
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_index, step = self._index[index]
        episode = self.episodes[episode_index]

        observation = episode.observations[step]
        next_observation = episode.observations[
            step + 1
        ]

        if self.normalizer is not None:
            observation = self.normalizer.transform(
                observation
            )
            next_observation = self.normalizer.transform(
                next_observation
            )

        return {
            "obs": np.asarray(
                observation,
                dtype=np.float32,
            ),
            "next_obs": np.asarray(
                next_observation,
                dtype=np.float32,
            ),
            "request_action": np.int64(
                episode.request_actions[step]
            ),
            "message_bits": (
                episode.message_bits[step].copy()
            ),
            "action": np.int64(
                episode.driving_actions[step]
            ),
            "driving_action": np.int64(
                episode.driving_actions[step]
            ),
            "reward": np.float32(
                episode.rewards[step]
            ),
            "physical_reward": np.float32(
                episode.physical_rewards[step]
            ),
            "driving_reward": np.float32(
                episode.driving_rewards[step]
            ),
            "communication_cost": np.float32(
                episode.communication_costs[step]
            ),
            "transmitted_bits": np.int64(
                episode.transmitted_bits[step]
            ),
            "response_message_bits": (
                episode.response_message_bits[step].copy()
            ),
            "terminated": bool(
                episode.terminated[step]
            ),
            "truncated": bool(
                episode.truncated[step]
            ),
            "done": bool(
                episode.terminated[step]
                or episode.truncated[step]
            ),
            "collision": bool(
                episode.collision[step]
            ),
            "safe_lane_change": bool(
                episode.safe_lane_change[step]
            ),
            "ttc_violation": bool(
                episode.ttc_violation[step]
            ),
            "gap_violation": bool(
                episode.gap_violation[step]
            ),
            "seed": np.int64(
                episode.seed
            ),
            "episode_index": np.int64(
                episode_index
            ),
            "step_index": np.int64(
                step
            ),
        }

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 0,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield deterministic NumPy mini-batches."""

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive"
            )

        order = np.arange(
            len(self),
            dtype=np.int64,
        )

        if shuffle:
            order = np.random.default_rng(
                seed
            ).permutation(order)

        for start in range(
            0,
            len(order),
            batch_size,
        ):
            items = [
                self[int(index)]
                for index in order[
                    start : start + batch_size
                ]
            ]

            if not items:
                yield {}
                continue

            yield {
                key: np.stack(
                    [
                        np.asarray(item[key])
                        for item in items
                    ]
                )
                for key in items[0]
            }


@dataclass(frozen=True, slots=True)
class EpisodeSplits:
    """Episode-level train/validation/test split."""

    train: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    validation: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    test: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    train_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        groups = (
            set(self.train_seeds),
            set(self.validation_seeds),
            set(self.test_seeds),
        )

        if (
            groups[0] & groups[1]
            or groups[0] & groups[2]
            or groups[1] & groups[2]
        ):
            raise ValueError(
                "Episode split seed sets must be disjoint"
            )


def split_episodes_by_seed(
    episodes: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    | list[DecisionEpisodeTrajectory],
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.0,
    seed: int = 0,
) -> EpisodeSplits:
    """Split complete episodes by seed."""

    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError(
            "validation_fraction must be in [0, 1)"
        )

    if not 0.0 <= test_fraction < 1.0:
        raise ValueError(
            "test_fraction must be in [0, 1)"
        )

    if validation_fraction + test_fraction >= 1.0:
        raise ValueError(
            "validation_fraction + test_fraction "
            "must be less than one"
        )

    grouped: dict[
        int,
        list[DecisionEpisodeTrajectory],
    ] = {}

    for episode in episodes:
        grouped.setdefault(
            int(episode.seed),
            [],
        ).append(episode)

    unique_seeds = np.asarray(
        sorted(grouped),
        dtype=np.int64,
    )

    order = np.random.default_rng(seed).permutation(
        unique_seeds
    )

    count = len(order)

    n_test = int(
        round(count * test_fraction)
    )
    n_validation = int(
        round(count * validation_fraction)
    )

    if test_fraction > 0 and count >= 3:
        n_test = max(1, n_test)

    if (
        validation_fraction > 0
        and count - n_test >= 2
    ):
        n_validation = max(1, n_validation)

    while (
        n_test + n_validation >= count
        and count > 1
    ):
        if n_validation > 0:
            n_validation -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            break

    test_seeds = tuple(
        int(value)
        for value in order[:n_test]
    )
    validation_seeds = tuple(
        int(value)
        for value in order[
            n_test : n_test + n_validation
        ]
    )
    train_seeds = tuple(
        int(value)
        for value in order[
            n_test + n_validation :
        ]
    )

    def episodes_for(
        values: tuple[int, ...],
    ) -> tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]:
        return tuple(
            episode
            for value in values
            for episode in grouped[int(value)]
        )

    return EpisodeSplits(
        train=episodes_for(train_seeds),
        validation=episodes_for(
            validation_seeds
        ),
        test=episodes_for(test_seeds),
        train_seeds=train_seeds,
        validation_seeds=validation_seeds,
        test_seeds=test_seeds,
    )


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Normalized train/validation/test datasets."""

    train: TransitionDataset
    validation: TransitionDataset
    test: TransitionDataset
    normalizer: ObservationNormalizer
    splits: EpisodeSplits

    def to_mapping(self) -> dict[str, Any]:
        return {
            "train_seeds": list(
                self.splits.train_seeds
            ),
            "validation_seeds": list(
                self.splits.validation_seeds
            ),
            "test_seeds": list(
                self.splits.test_seeds
            ),
            "train_transitions": len(
                self.train
            ),
            "validation_transitions": len(
                self.validation
            ),
            "test_transitions": len(
                self.test
            ),
            "normalizer": (
                self.normalizer.to_mapping()
            ),
        }


def build_dataset_bundle(
    episodes: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    | list[DecisionEpisodeTrajectory],
    *,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.0,
    seed: int = 0,
) -> DatasetBundle:
    """Build datasets and fit normalization on training data."""

    splits = split_episodes_by_seed(
        episodes,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    normalizer = ObservationNormalizer.fit(
        splits.train
    )

    return DatasetBundle(
        train=TransitionDataset(
            splits.train,
            normalizer=normalizer,
        ),
        validation=TransitionDataset(
            splits.validation,
            normalizer=normalizer,
        ),
        test=TransitionDataset(
            splits.test,
            normalizer=normalizer,
        ),
        normalizer=normalizer,
        splits=splits,
    )


@dataclass(frozen=True, slots=True)
class CoverageRequirements:
    """Required dataset coverage."""

    conflict_types: frozenset[str] = frozenset()
    traffic_densities: frozenset[str] = frozenset()
    target_distances: frozenset[float] = frozenset()
    relative_speeds: frozenset[float] = frozenset()
    request_actions: frozenset[int] = frozenset()
    driving_actions: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Observed dataset coverage."""

    conflict_types: tuple[str, ...]
    traffic_densities: tuple[str, ...]
    target_distances: tuple[float, ...]
    relative_speeds: tuple[float, ...]
    request_actions: tuple[int, ...]
    driving_actions: tuple[int, ...]

    def missing(
        self,
        requirements: CoverageRequirements,
    ) -> dict[str, list[Any]]:
        observed = {
            "conflict_types": set(
                self.conflict_types
            ),
            "traffic_densities": set(
                self.traffic_densities
            ),
            "target_distances": set(
                self.target_distances
            ),
            "relative_speeds": set(
                self.relative_speeds
            ),
            "request_actions": set(
                self.request_actions
            ),
            "driving_actions": set(
                self.driving_actions
            ),
        }

        required = {
            "conflict_types": set(
                requirements.conflict_types
            ),
            "traffic_densities": set(
                requirements.traffic_densities
            ),
            "target_distances": set(
                requirements.target_distances
            ),
            "relative_speeds": set(
                requirements.relative_speeds
            ),
            "request_actions": set(
                requirements.request_actions
            ),
            "driving_actions": set(
                requirements.driving_actions
            ),
        }

        return {
            key: sorted(
                values - observed[key],
                key=str,
            )
            for key, values in required.items()
            if values - observed[key]
        }

    def to_mapping(self) -> dict[str, list[Any]]:
        return {
            "conflict_types": list(
                self.conflict_types
            ),
            "traffic_densities": list(
                self.traffic_densities
            ),
            "target_distances": list(
                self.target_distances
            ),
            "relative_speeds": list(
                self.relative_speeds
            ),
            "request_actions": list(
                self.request_actions
            ),
            "driving_actions": list(
                self.driving_actions
            ),
        }


def _scenario_value(
    episode: DecisionEpisodeTrajectory,
    key: str,
    default: Any = None,
) -> Any:
    scenario = episode.metadata.get(
        "scenario",
        episode.metadata,
    )

    if not isinstance(scenario, dict):
        return default

    return scenario.get(key, default)


def coverage_report(
    episodes: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    | list[DecisionEpisodeTrajectory],
) -> CoverageReport:
    """Summarize scenario and action coverage."""

    conflict_types = {
        str(
            _scenario_value(
                episode,
                "conflict_type",
            )
        )
        for episode in episodes
        if _scenario_value(
            episode,
            "conflict_type",
        )
        is not None
    }

    densities = {
        str(
            _scenario_value(
                episode,
                "traffic_density",
            )
        )
        for episode in episodes
        if _scenario_value(
            episode,
            "traffic_density",
        )
        is not None
    }

    distances = {
        round(
            float(
                _scenario_value(
                    episode,
                    "target_distance",
                )
            ),
            6,
        )
        for episode in episodes
        if _scenario_value(
            episode,
            "target_distance",
        )
        is not None
    }

    relative_speeds = {
        round(
            float(
                _scenario_value(
                    episode,
                    "relative_speed",
                )
            ),
            6,
        )
        for episode in episodes
        if _scenario_value(
            episode,
            "relative_speed",
        )
        is not None
    }

    request_actions = {
        int(value)
        for episode in episodes
        for value in episode.request_actions.tolist()
    }

    driving_actions = {
        int(value)
        for episode in episodes
        for value in episode.driving_actions.tolist()
    }

    return CoverageReport(
        conflict_types=tuple(
            sorted(conflict_types)
        ),
        traffic_densities=tuple(
            sorted(densities)
        ),
        target_distances=tuple(
            sorted(distances)
        ),
        relative_speeds=tuple(
            sorted(relative_speeds)
        ),
        request_actions=tuple(
            sorted(request_actions)
        ),
        driving_actions=tuple(
            sorted(driving_actions)
        ),
    )


def assert_coverage(
    episodes: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    | list[DecisionEpisodeTrajectory],
    requirements: CoverageRequirements,
) -> CoverageReport:
    """Validate required dataset coverage."""

    report = coverage_report(episodes)
    missing = report.missing(requirements)

    if missing:
        raise ValueError(
            f"Dataset coverage is incomplete: {missing}"
        )

    return report


@dataclass(slots=True)
class DecisionDataset:
    """Serializable collection of decision episodes."""

    episodes: tuple[
        DecisionEpisodeTrajectory,
        ...,
    ]
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.episodes = tuple(self.episodes)

    @property
    def num_steps(self) -> int:
        return int(
            sum(
                episode.num_steps
                for episode in self.episodes
            )
        )

    def coverage(self) -> CoverageReport:
        return coverage_report(self.episodes)

    def save(self, path: str | Path) -> Path:
        """Save the dataset as a compressed archive."""

        destination = Path(path)
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload: dict[str, np.ndarray] = {
            "num_episodes": np.asarray(
                len(self.episodes),
                dtype=np.int64,
            ),
            "dataset_metadata_json": np.asarray(
                json.dumps(
                    self.metadata,
                    default=str,
                )
            ),
        }

        fields = (
            "observations",
            "request_actions",
            "message_bits",
            "driving_actions",
            "rewards",
            "physical_rewards",
            "driving_rewards",
            "communication_costs",
            "transmitted_bits",
            "response_message_bits",
            "collision",
            "safe_lane_change",
            "task_success",
            "ttc_violation",
            "gap_violation",
            "minimum_gap",
            "minimum_ttc",
            "terminated",
            "truncated",
        )

        for index, episode in enumerate(
            self.episodes
        ):
            prefix = f"episode_{index}_"

            for name in fields:
                payload[prefix + name] = np.asarray(
                    getattr(episode, name)
                )

            payload[prefix + "seed"] = np.asarray(
                episode.seed,
                dtype=np.int64,
            )

            payload[prefix + "metadata_json"] = (
                np.asarray(
                    json.dumps(
                        episode.metadata,
                        default=str,
                    )
                )
            )

        np.savez_compressed(
            destination,
            **payload,
        )

        return destination

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> DecisionDataset:
        """Load a compressed dataset archive."""

        with np.load(
            path,
            allow_pickle=False,
        ) as data:
            count = int(
                data["num_episodes"].item()
            )

            episodes = []

            for index in range(count):
                prefix = f"episode_{index}_"

                response_message_bits = (
                    data[
                        prefix
                        + "response_message_bits"
                    ]
                    if (
                        prefix
                        + "response_message_bits"
                    )
                    in data.files
                    else None
                )

                episodes.append(
                    DecisionEpisodeTrajectory(
                        seed=int(
                            data[
                                prefix + "seed"
                            ].item()
                        ),
                        observations=data[
                            prefix
                            + "observations"
                        ],
                        request_actions=data[
                            prefix
                            + "request_actions"
                        ],
                        message_bits=data[
                            prefix
                            + "message_bits"
                        ],
                        driving_actions=data[
                            prefix
                            + "driving_actions"
                        ],
                        rewards=data[
                            prefix + "rewards"
                        ],
                        physical_rewards=data[
                            prefix
                            + "physical_rewards"
                        ],
                        driving_rewards=data[
                            prefix
                            + "driving_rewards"
                        ],
                        communication_costs=data[
                            prefix
                            + "communication_costs"
                        ],
                        transmitted_bits=data[
                            prefix
                            + "transmitted_bits"
                        ],
                        response_message_bits=(
                            response_message_bits
                        ),
                        collision=data[
                            prefix + "collision"
                        ],
                        safe_lane_change=data[
                            prefix
                            + "safe_lane_change"
                        ],
                        task_success=data[
                            prefix
                            + "task_success"
                        ],
                        ttc_violation=data[
                            prefix
                            + "ttc_violation"
                        ],
                        gap_violation=data[
                            prefix
                            + "gap_violation"
                        ],
                        minimum_gap=data[
                            prefix
                            + "minimum_gap"
                        ],
                        minimum_ttc=data[
                            prefix
                            + "minimum_ttc"
                        ],
                        terminated=data[
                            prefix + "terminated"
                        ],
                        truncated=data[
                            prefix + "truncated"
                        ],
                        metadata=json.loads(
                            str(
                                data[
                                    prefix
                                    + "metadata_json"
                                ].item()
                            )
                        ),
                    )
                )

            metadata = json.loads(
                str(
                    data[
                        "dataset_metadata_json"
                    ].item()
                )
            )

        return cls(
            episodes=tuple(episodes),
            metadata=metadata,
        )