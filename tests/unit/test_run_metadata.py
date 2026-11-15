"""Tests for reproducibility metadata."""

import json

from selective_communication.config.run_metadata import RunManifest, set_global_seed


def test_manifest_round_trips(tmp_path) -> None:
    manifest = RunManifest.create(
        phase="phase0_3",
        seed=7,
        config={"episode_duration_seconds": 3.0},
        project_root=tmp_path,
        observation_shape=(8,),
        action_names=("KEEP_SPEED", "ACCELERATE"),
    )
    path = manifest.save(tmp_path / "run_manifest.json")

    restored = RunManifest.load(path)

    assert restored.phase == "phase0_3"
    assert restored.seed == 7
    assert restored.observation_shape == (8,)
    assert restored.action_names == ("KEEP_SPEED", "ACCELERATE")
    assert json.loads(path.read_text())["config"]["episode_duration_seconds"] == 3.0


def test_global_seed_controls_numpy() -> None:
    import numpy as np

    set_global_seed(123)
    first = np.random.random(4)
    set_global_seed(123)
    second = np.random.random(4)

    np.testing.assert_array_equal(first, second)
