"""Evaluate a world-model checkpoint on a held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selective_communication.data.dataset import (
    DecisionDataset,
    build_dataset_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a world model on held-out data."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/phase12/world_model_evaluation.json"
        ),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        import torch

        from selective_communication.evaluation.world_model import (
            evaluate_world_model,
            save_world_model_evaluation,
        )
        from selective_communication.world_model.checkpoint import (
            load_checkpoint,
        )
        from selective_communication.world_model.training import (
            resolve_device,
        )
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise SystemExit(
                "Install PyTorch before evaluating the world model."
            ) from error
        raise

    dataset = DecisionDataset.load(args.dataset)

    bundle = build_dataset_bundle(
        dataset.episodes,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )

    device = resolve_device(args.device)

    model, _, normalizer = load_checkpoint(
        args.checkpoint,
        map_location=device,
    )

    result = evaluate_world_model(
        model,
        bundle,
        device=device,
        batch_size=args.batch_size,
        normalizer=normalizer,
    )

    output = save_world_model_evaluation(
        result,
        args.output,
        checkpoint=args.checkpoint,
        dataset=args.dataset,
    )

    print(
        json.dumps(
            {
                "output": str(output),
                "metrics": result.to_mapping(),
            },
            indent=2,
        )
    )

    del torch
    return 0


if __name__ == "__main__":
    raise SystemExit(main())