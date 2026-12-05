"""Unit tests for the Lab 1-inspired Phase 11 dataset layer."""

from pathlib import Path

import numpy as np
import pytest

from selective_communication.data.dataset import (
    CoverageRequirements,
    DecisionDataset,
    TransitionDataset,
    assert_coverage,
    build_dataset_bundle,
    coverage_report,
    split_episodes_by_seed,
)
from selective_communication.domain.experience import DecisionEpisodeTrajectory
from selective_communication.domain.messages import Message


def _episode(seed: int, value: float) -> DecisionEpisodeTrajectory:
    message = np.asarray(Message.unknown().encode(), dtype=np.uint8)
    return DecisionEpisodeTrajectory(
        seed=seed,
        observations=np.asarray([[value] * 8, [value + 1.0] * 8],
                                dtype=np.float32),
        request_actions=np.asarray([0], dtype=np.int64),
        message_bits=message.reshape(1, -1),
        driving_actions=np.asarray([0], dtype=np.int64),
        rewards=np.asarray([value], dtype=np.float32),
        terminated=np.asarray([False]),
        truncated=np.asarray([True]),
        metadata={
            "scenario": {
                "conflict_type": "closing_gap",
                "traffic_density": "low",
                "target_distance": value,
                "relative_speed": -value,
            }
        },
    )


def test_decision_dataset_round_trips_and_preserves_policy_safe_fields(
        tmp_path: Path) -> None:
    dataset = DecisionDataset(episodes=(_episode(1, 1.0),
                                        _episode(2, 2.0)))
    restored = DecisionDataset.load(dataset.save(tmp_path / "dataset.npz"))

    assert restored.num_steps == 2
    item = TransitionDataset(restored.episodes)[0]
    assert item["message_bits"].shape == (Message.ENCODED_WIDTH,)
    assert "conflict_type" not in item
    assert set(TransitionDataset.MODEL_INPUT_KEYS) <= set(item)


def test_split_is_by_whole_seed_and_normalizer_uses_training_only() -> None:
    episodes = tuple(_episode(seed, float(seed)) for seed in range(1, 6))
    splits = split_episodes_by_seed(
        episodes,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=3,
    )
    assert not set(splits.train_seeds) & set(splits.validation_seeds)
    assert not set(splits.train_seeds) & set(splits.test_seeds)
    assert not set(splits.validation_seeds) & set(splits.test_seeds)

    bundle = build_dataset_bundle(
        episodes,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=3,
    )
    expected = np.mean([float(seed) for seed in splits.train_seeds])
    assert bundle.normalizer.mean[0] == pytest.approx(expected)


def test_batch_order_is_reproducible() -> None:
    dataset = TransitionDataset(tuple(_episode(seed, float(seed))
                                      for seed in range(4)))
    first = list(dataset.iter_batches(2, shuffle=True, seed=12))
    second = list(dataset.iter_batches(2, shuffle=True, seed=12))

    for first_batch, second_batch in zip(first, second, strict=True):
        np.testing.assert_array_equal(first_batch["seed"], second_batch["seed"])
        np.testing.assert_array_equal(first_batch["obs"], second_batch["obs"])


def test_coverage_reports_missing_dimensions() -> None:
    episodes = (_episode(1, 1.0),)
    report = coverage_report(episodes)
    assert report.missing(CoverageRequirements(
        request_actions=frozenset({0, 1}))) == {
        "request_actions": [1]
    }
    with pytest.raises(ValueError, match="coverage"):
        assert_coverage(episodes,
                        CoverageRequirements(driving_actions=frozenset({0, 1})))

