"""Optional PyTorch unit tests for the Phase 12 world model."""

# The optional PyTorch dependency is checked before importing model modules.
# ruff: noqa: E402, I001

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from selective_communication.domain.messages import Message
from selective_communication.world_model.model import SelectiveCommunicationWorldModel


def test_world_model_predicts_latent_reward_safety_and_termination() -> None:
    model = SelectiveCommunicationWorldModel(latent_dim=5, hidden_dim=16)
    observation = torch.zeros((2, 8))
    actions = torch.tensor([0, 3])

    prediction = model(observation, actions, None)

    assert prediction.next_latent.shape == (2, 5)
    assert prediction.reward.shape == (2,)
    assert prediction.safety_logits.shape == (2, 3)
    assert prediction.termination_logits.shape == (2, 2)


def test_unknown_message_is_explicit_and_imagination_is_batched() -> None:
    model = SelectiveCommunicationWorldModel(latent_dim=5, hidden_dim=16)
    observation = torch.zeros((2, 8))
    actions = torch.zeros((2, 3), dtype=torch.long)

    unknown = torch.tensor(Message.unknown().encode(), dtype=torch.float32)
    result = model.imagine(observation, actions, unknown)

    assert result["latents"].shape == (2, 4, 5)
    assert result["rewards"].shape == (2, 3)
    assert result["safety_logits"].shape == (2, 3, 3)
    assert result["termination_logits"].shape == (2, 3, 2)


def test_world_model_loss_is_finite() -> None:
    model = SelectiveCommunicationWorldModel(latent_dim=5, hidden_dim=16)
    batch = {
        "obs": torch.zeros((2, 8)),
        "next_obs": torch.ones((2, 8)),
        "action": torch.tensor([0, 1]),
        "message_bits": torch.tensor(
            np.asarray([Message.unknown().encode()] * 2), dtype=torch.float32
        ),
        "reward": torch.zeros(2),
        "driving_reward": torch.ones(2),
        "collision": torch.zeros(2),
        "ttc_violation": torch.zeros(2),
        "gap_violation": torch.zeros(2),
        "terminated": torch.zeros(2),
        "truncated": torch.ones(2),
    }

    loss = model.compute_loss(batch)

    assert torch.isfinite(loss.total)
    assert loss.total.item() >= 0

