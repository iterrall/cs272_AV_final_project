"""Command-line baseline and evaluation sweeps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selective_communication.config.loader import load_environment_config
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.evaluation.runner import (
    build_evaluation_methods,
    make_report_plots,
    run_evaluation,
    save_evaluation_run,
    scenario_grid,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run common-seed baseline evaluation."
    )
    parser.add_argument("--environment-config", type=Path)
    parser.add_argument("--world-model-checkpoint", type=Path)
    parser.add_argument("--request-policy-checkpoint", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--communication-costs",
        type=float,
        nargs="+",
        default=[0.0, 0.01, 0.05, 0.10, 0.25],
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--limit-scenarios", type=int)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    environment_config = (
        load_environment_config(args.environment_config)
        if args.environment_config is not None
        else EnvironmentConfig()
    )

    world_model = None
    normalizer = None
    rl_policy_factory = None

    if (
        args.world_model_checkpoint is not None
        or args.request_policy_checkpoint is not None
    ):
        try:
            from selective_communication.world_model.training import (
                resolve_device,
            )
        except ModuleNotFoundError as error:
            if error.name == "torch":
                raise SystemExit(
                    "Model-based evaluation requires PyTorch."
                ) from error
            raise

        device = resolve_device(args.device)

        if args.world_model_checkpoint is not None:
            from selective_communication.world_model.checkpoint import (
                load_checkpoint,
            )

            world_model, _, normalizer = load_checkpoint(
                args.world_model_checkpoint,
                map_location=device,
            )

        if args.request_policy_checkpoint is not None:
            from selective_communication.agents.request_policy_rl import (
                load_request_policy_checkpoint,
            )

            def rl_policy_factory(seed: int):
                policy, _ = load_request_policy_checkpoint(
                    args.request_policy_checkpoint,
                    map_location=device,
                )
                policy._sample_generator.manual_seed(int(seed))
                return policy

    methods = build_evaluation_methods(
        environment_config,
        world_model=world_model,
        normalizer=normalizer,
        rl_request_policy_factory=rl_policy_factory,
    )

    scenarios = scenario_grid(environment_config)

    if args.limit_scenarios is not None:
        if args.limit_scenarios <= 0:
            raise SystemExit("--limit-scenarios must be positive")
        scenarios = scenarios[: args.limit_scenarios]

    run = run_evaluation(
        environment_config,
        methods=methods,
        seeds=tuple(args.seeds),
        scenario_requests=scenarios,
        communication_costs=tuple(args.communication_costs),
        max_steps=args.max_steps,
    )

    paths = save_evaluation_run(run, args.output_dir)

    if not args.no_plots:
        paths["plots"] = make_report_plots(run, args.output_dir)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "files": {
                    key: str(value)
                    for key, value in paths.items()
                },
                "aggregate_rows": len(run.aggregates),
                "episode_rows": len(run.episodes),
            },
            indent=2,
            default=str,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())