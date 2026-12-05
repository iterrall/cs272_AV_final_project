"""Small CPU acceptance test for PPO request-policy training."""

# ruff: noqa: E402

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from selective_communication.agents.request_policy_rl import (
    PPORequestPolicyConfig,
    load_request_policy_checkpoint,
    train_request_policy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.actions import RequestAction


def test_small_cpu_request_policy_training_and_reload(tmp_path) -> None:
    policy_config = PPORequestPolicyConfig(
        hidden_dim=16,
        updates=1,
        episodes_per_update=2,
        update_epochs=1,
        minibatch_size=4,
        device="cpu",
        seed=9,
        checkpoint_dir=str(tmp_path),
    )

    result = train_request_policy(
        EnvironmentConfig(episode_duration_seconds=3.0),
        policy_config=policy_config,
        seeds=(10, 11),
        max_steps=2,
    )

    policy, payload = load_request_policy_checkpoint(
        result.checkpoint
    )

    action, log_probability, value = policy.act(
        np.zeros(8, dtype=np.float32)
    )

    assert action in {
        int(item)
        for item in RequestAction
    }
    assert np.isfinite(
        [log_probability, value]
    ).all()
    assert payload["world_model_frozen"] is False
    assert result.checkpoint.is_file()
    assert all(
        np.isfinite(list(record.values())).all()
        for record in result.history
    )
    