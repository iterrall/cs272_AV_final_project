"""Collect reproducible trajectories for baseline and future world-model training."""

from __future__ import annotations

import argparse
from pathlib import Path

from selective_communication.config.loader import load_environment_config
from selective_communication.config.run_metadata import RunManifest, set_global_seed
from selective_communication.domain.actions import DrivingAction
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.rollouts import collect_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase0_3_rollouts"))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")

    config = load_environment_config(args.config)
    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    action_names = tuple(action.name for action in DrivingAction)
    first_shape: tuple[int, ...] | None = None

    for episode_index in range(args.episodes):
        episode_seed = args.seed + episode_index
        env = LaneChangeEnv(config)
        try:
            trajectory = collect_episode(
                env,
                seed=episode_seed,
                max_steps=args.max_steps,
            )
        finally:
            env.close()
        if first_shape is None:
            first_shape = tuple(trajectory.observations.shape[1:])
        trajectory.save(args.output_dir / f"episode_{episode_index:04d}.npz")
        print(
            f"episode={episode_index} seed={episode_seed} "
            f"steps={trajectory.num_steps} return={trajectory.rewards.sum():.3f}"
        )

    manifest = RunManifest.create(
        phase="phase0_3_rollout_collection",
        seed=args.seed,
        config=config.to_mapping(),
        project_root=Path.cwd(),
        observation_shape=first_shape,
        action_names=action_names,
        notes="Random-policy seeded rollouts collected for later world-model training.",
    )
    manifest.save(args.output_dir / "run_manifest.json")
    print(f"Saved manifest: {args.output_dir / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
