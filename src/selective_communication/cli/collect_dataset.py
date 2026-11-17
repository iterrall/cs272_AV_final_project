"""Collect a communication-aware Phase 11 transition dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from selective_communication.agents.driving import CyclicDrivingPlanner, HeuristicDrivingPlanner
from selective_communication.agents.request_policies import (
    CyclicRequestPolicy,
    RandomRequestPolicy,
)
from selective_communication.config.loader import load_environment_config
from selective_communication.config.run_metadata import RunManifest, set_global_seed
from selective_communication.data.collection import (
    collect_decision_dataset,
    coverage_scenario_requests,
)
from selective_communication.domain.actions import DrivingAction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/phase10_11/decision_dataset.npz"),
    )
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Use a deterministic scenario/action/request grid for coverage checks.",
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0:
        raise ValueError("--episodes and --max-steps must be positive")

    config = load_environment_config(args.config)
    set_global_seed(args.seed)
    if args.coverage:
        requests = coverage_scenario_requests(config)[: args.episodes]
        seeds = tuple(args.seed + index for index in range(len(requests)))
        dataset = collect_decision_dataset(
            config,
            seeds=seeds,
            request_policy_factory=CyclicRequestPolicy(),
            driving_planner_factory=CyclicDrivingPlanner(),
            scenario_requests=requests,
            max_steps=args.max_steps,
        )
    else:
        seeds = tuple(args.seed + index for index in range(args.episodes))
        dataset = collect_decision_dataset(
            config,
            seeds=seeds,
            request_policy_factory=RandomRequestPolicy(0.5),
            driving_planner_factory=HeuristicDrivingPlanner(),
            max_steps=args.max_steps,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(args.output)
    manifest = RunManifest.create(
        phase="phase10_11_decision_dataset",
        seed=args.seed,
        config=config.to_mapping(),
        project_root=Path.cwd(),
        observation_shape=tuple(dataset.episodes[0].observations.shape[1:]),
        action_names=tuple(action.name for action in DrivingAction),
        notes="Phase 10 baseline-compatible communication-aware dataset.",
    )
    manifest.save(args.output.with_name("run_manifest.json"))
    print(f"Saved dataset: {args.output}")
    print(f"Episodes: {len(dataset.episodes)} transitions: {dataset.num_steps}")
    print(f"Coverage: {dataset.coverage().to_mapping()}")


if __name__ == "__main__":
    main()

