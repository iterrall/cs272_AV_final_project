"""Train the optional Phase 13 PPO request policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selective_communication.config.loader import (
    load_environment_config,
)
from selective_communication.config.schemas import EnvironmentConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a local-observation-only PPO request policy."
    )
    parser.add_argument("--world-model-checkpoint", type=Path)
    parser.add_argument("--environment-config", type=Path)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/phase13/request_policy"),
    )
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        from selective_communication.agents.request_policy_rl import (
            PPORequestPolicyConfig,
            train_request_policy,
        )
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise SystemExit(
                "Install PyTorch before training the request policy."
            ) from error
        raise

    environment_config = (
        load_environment_config(args.environment_config)
        if args.environment_config is not None
        else EnvironmentConfig()
    )

    world_model = None
    planner_factory = None
    normalizer = None

    if args.world_model_checkpoint is not None:
        from selective_communication.agents.driving.mpc import (
            MPCConfig,
            RandomShootingMPC,
        )
        from selective_communication.world_model.checkpoint import (
            load_checkpoint,
        )
        from selective_communication.world_model.training import (
            resolve_device,
        )

        device = resolve_device(args.device)

        world_model, _, normalizer = load_checkpoint(
            args.world_model_checkpoint,
            map_location=device,
        )

        def planner_factory(seed: int):
            return RandomShootingMPC(
                world_model,
                normalizer=normalizer,
                config=MPCConfig(
                    num_sequences=32,
                    horizon=5,
                    seed=seed,
                ),
                device=device,
            )

    config = PPORequestPolicyConfig(
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=str(args.checkpoint_dir),
    )

    seed_count = max(
        args.episodes,
        args.episodes_per_update,
    )
    seeds = tuple(
        range(args.seed, args.seed + seed_count)
    )

    result = train_request_policy(
        environment_config,
        policy_config=config,
        seeds=seeds,
        max_steps=args.max_steps,
        driving_planner_factory=planner_factory,
        world_model=world_model,
    )

    manifest = {
        "training": config.to_mapping(),
        "environment": environment_config.to_mapping(),
        "world_model_checkpoint": (
            str(args.world_model_checkpoint)
            if args.world_model_checkpoint is not None
            else None
        ),
        "checkpoint": str(result.checkpoint),
        "device": result.device,
        "history": list(result.history),
        "seeds": list(seeds),
        "policy_inputs": ["local_observation"],
        "hidden_state_used": False,
    }

    manifest_path = (
        args.checkpoint_dir / "training_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())