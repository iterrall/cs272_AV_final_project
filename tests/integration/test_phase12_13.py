"""Optional CPU integration tests for world-model training and MPC."""

from pathlib import Path

import numpy as np
import pytest

from selective_communication.agents.driving.mpc import MPCConfig, RandomShootingMPC
from selective_communication.data.dataset import build_dataset_bundle
from selective_communication.domain.experience import DecisionEpisodeTrajectory
from selective_communication.domain.messages import Message
from selective_communication.world_model.checkpoint import load_checkpoint
from selective_communication.world_model.config import WorldModelTrainingConfig
from selective_communication.world_model.model import SelectiveCommunicationWorldModel
from selective_communication.world_model.training import train_world_model

torch = pytest.importorskip("torch") # Optional PyTorch dependency checked
# before importing model modules ruff: noqa: E402, I001

def _episode(seed: int) -> DecisionEpisodeTrajectory:
    return DecisionEpisodeTrajectory(
        seed=seed,
        observations=np.asarray([[float(seed)] * 8, [float(seed + 1)] * 8],
                                dtype=np.float32),
        request_actions=np.asarray([0], dtype=np.int64),
        message_bits=np.asarray([Message.unknown().encode()], dtype=np.uint8),
        driving_actions=np.asarray([seed % 4], dtype=np.int64),
        rewards=np.asarray([0.5], dtype=np.float32),
        terminated=np.asarray([False]),
        truncated=np.asarray([True]),
    )


def test_mpc_executes_only_first_action_and_replans() -> None:
    model = SelectiveCommunicationWorldModel(latent_dim=5, hidden_dim=16)
    planner = RandomShootingMPC(
        model, config=MPCConfig(num_sequences=8, horizon=3, seed=4),)

    first_action = planner.plan(np.zeros(8, dtype=np.float32),
                                None)
    second_action = planner.plan(np.zeros(8, dtype=np.float32),
                                 Message.unknown())

    assert int(first_action) in range(4)
    assert int(second_action) in range(4)
    assert planner.plan_calls == 2
    assert planner.last_message_was_unknown
    assert planner.last_action_sequence is not None
    assert planner.last_action_sequence.shape == (3,)


def test_training_writes_and_loads_a_checkpoint(tmp_path: Path) -> None:
    bundle = build_dataset_bundle(tuple(_episode(seed) for seed in range(4)),
                                  validation_fraction=0.25, test_fraction=0.25,
                                  seed=2,)
    result = train_world_model(
        bundle, config=WorldModelTrainingConfig(latent_dim=5, hidden_dim=16,
                                                batch_size=2, epochs=1,
                                                device="cpu",
                                                checkpoint_dir=str(tmp_path),
                                                ),
    )

    model, payload, normalizer = load_checkpoint(result.best_checkpoint)

    assert result.best_checkpoint.is_file()
    assert payload["schema"] == "selective_communication_world_model_v1"
    assert model.spec["latent_dim"] == 5
    assert normalizer is not None

