"""Tests for trajectory storage."""

import numpy as np

from selective_communication.domain.transitions import EpisodeTrajectory


def test_trajectory_preserves_episode_boundaries_and_round_trips(tmp_path) -> None:
    trajectory = EpisodeTrajectory(
        seed=4,
        observations=np.asarray([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
        actions=np.asarray([1, 2]),
        rewards=np.asarray([0.5, 1.0]),
        terminated=np.asarray([False, True]),
        truncated=np.asarray([False, False]),
        metadata={"conflict_type": "closing_gap"},
    )

    assert trajectory.num_steps == 2
    assert len(trajectory.transitions) == 2
    assert trajectory.transitions[1].terminated

    restored = EpisodeTrajectory.load(trajectory.save(tmp_path / "episode.npz"))

    assert restored.seed == 4
    np.testing.assert_array_equal(restored.observations, trajectory.observations)
    assert restored.metadata == trajectory.metadata
