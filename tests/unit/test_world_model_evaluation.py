"""Tests for held-out world-model evaluation."""

# ruff: noqa: E402

import numpy as np
import pytest

from selective_communication.data.dataset import (
    build_dataset_bundle,
)
from selective_communication.domain.experience import (
    DecisionEpisodeTrajectory,
)
from selective_communication.domain.messages import Message
from selective_communication.evaluation.world_model import (
    evaluate_world_model,
)
from selective_communication.world_model.model import (
    SelectiveCommunicationWorldModel,
)

torch = pytest.importorskip("torch")

def _episode(seed: int) -> DecisionEpisodeTrajectory:
    return DecisionEpisodeTrajectory(
        seed=seed,
        observations=np.asarray(
            [
                [float(seed), 0, 1, 20, 0, 30, 0, 0],
                [float(seed) + 0.1, 0, 1, 20, 0, 30, 0, 0],
                [float(seed) + 0.2, 0, 1, 20, 0, 30, 0, 0],
            ],
            dtype=np.float32,
        ),
        request_actions=np.asarray([0, 1], dtype=np.int64),
        message_bits=np.asarray(
            [
                Message.unknown().encode(),
                Message.unknown().encode(),
            ],
            dtype=np.uint8,
        ),
        driving_actions=np.asarray([0, 2], dtype=np.int64),
        rewards=np.asarray([0.5, 0.25], dtype=np.float32),
        driving_rewards=np.asarray([0.5, 0.25], dtype=np.float32),
        terminated=np.asarray([False, False]),
        truncated=np.asarray([False, True]),
    )


def test_held_out_evaluation_is_finite_and_uses_test_seeds() -> None:
    bundle = build_dataset_bundle(
        tuple(_episode(seed) for seed in range(6)),
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=4,
    )

    model = SelectiveCommunicationWorldModel(
        latent_dim=5,
        hidden_dim=16,
    )

    result = evaluate_world_model(
        model,
        bundle,
        device="cpu",
        batch_size=2,
    )

    assert result.transition_count == len(bundle.test)
    assert {
        row["seed"]
        for row in result.per_seed
    } == set(bundle.splits.test_seeds)
    assert result.episode_count == len(bundle.splits.test)

    assert np.isfinite(
        [
            result.test_loss,
            result.latent_prediction_mse,
            result.reward_prediction_mse,
            result.safety_accuracy,
            result.termination_accuracy,
            result.rollout_reward_mae,
        ]
    ).all()

    assert set(bundle.test.MODEL_INPUT_KEYS) == {
        "obs",
        "next_obs",
        "message_bits",
        "action",
    }
    assert "conflict_type" not in bundle.test.MODEL_INPUT_KEYS