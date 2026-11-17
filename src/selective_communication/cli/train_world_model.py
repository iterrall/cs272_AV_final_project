"""Command-line training entry point for the optional Phase 12 model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selective_communication.data.dataset import DecisionDataset, build_dataset_bundle


def build_parser() -> argparse.ArgumentParser:
    """Build the small, configuration-driven training CLI."""

    parser = argparse.ArgumentParser(
        description="Train the optional Phase 12 latent world model from a Phase 11 dataset."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/phase12"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train, checkpoint, and print a serializable run summary."""

    args = build_parser().parse_args(argv)
    try:
        from selective_communication.world_model import (
            WorldModelTrainingConfig,
            train_world_model,
        )
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise SystemExit(
                "Phase 12 training requires the optional ML dependency. "
                "Install with `uv sync --extra dev --extra ml`."
            ) from error
        raise

    dataset = DecisionDataset.load(args.dataset)
    bundle = build_dataset_bundle(
        dataset.episodes,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    config = WorldModelTrainingConfig(
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=str(args.checkpoint_dir),
    )
    result = train_world_model(bundle, config=config)
    manifest = {
        "dataset": str(args.dataset),
        "bundle": bundle.to_mapping(),
        "training": config.to_mapping(),
        "device": result.device,
        "best_checkpoint": str(result.best_checkpoint),
        "history": list(result.history),
    }
    manifest_path = args.checkpoint_dir / "training_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
