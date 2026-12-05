"""Reproducible baseline and sweep runner for the final evaluation.

The runner treats scenario metadata as an experiment label only.  It is stored
in raw result rows and never passed to a request policy or driving planner.
Every method is evaluated by the same ``collect_decision_episode`` path, with
the same seed list, scenario requests, step limit, and metric definitions.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from selective_communication.agents.driving import (
    MessageAwareSafetyPlanner,
    RandomDrivingPlanner,
)
from selective_communication.agents.request_policies import (
    FullCommunicationRequestPolicy,
    NoCommunicationRequestPolicy,
    PlanningValueRequestPolicy,
    RandomRequestPolicy,
)
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.data.collection import (
    DrivingPlannerFactory,
    RequestPolicyFactory,
    collect_decision_episode,
)
from selective_communication.domain.actions import RequestAction
from selective_communication.domain.enums import ConflictRole, ConflictType, TrafficDensity
from selective_communication.environment.scenario_generator import ScenarioRequest


@dataclass(frozen=True, slots=True)
class EvaluationMethod:
    """Factories for one method in a common evaluation."""

    name: str
    request_policy_factory: RequestPolicyFactory
    driving_planner_factory: DrivingPlannerFactory
    description: str = ""


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """All raw and aggregate rows produced by one sweep."""

    episodes: tuple[dict[str, Any], ...]
    aggregates: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]
    condition_aggregates: tuple[dict[str, Any], ...] = ()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "episodes": list(self.episodes),
            "aggregates": list(self.aggregates),
            "condition_aggregates": list(self.condition_aggregates),
        }


def scenario_grid(
    config: EnvironmentConfig,
    *,
    conflict_types: Sequence[ConflictType] | None = None,
    traffic_densities: Sequence[TrafficDensity] | None = None,
    target_distances: Sequence[float] | None = None,
    relative_speeds: Sequence[float] | None = None,
) -> tuple[ScenarioRequest, ...]:
    """Create the deterministic conflict/density/distance/speed evaluation grid."""

    if conflict_types is None:
        conflicts = tuple(config.conflict_types)
        if ConflictType.TIME_CRITICAL_MERGE not in conflicts:
            conflicts += (ConflictType.TIME_CRITICAL_MERGE,)
    else:
        conflicts = tuple(conflict_types)
    densities = tuple(traffic_densities or TrafficDensity)
    distances = tuple(
        float(value)
        for value in (target_distances or tuple(dict.fromkeys(config.target_distance_range)))
    )
    speeds = tuple(
        float(value)
        for value in (relative_speeds or tuple(dict.fromkeys(config.relative_speed_range)))
    )
    requests: list[ScenarioRequest] = []
    for conflict_type in conflicts:
        roles = (ConflictRole.REAR,) if conflict_type is ConflictType.CLOSING_GAP else (
            ConflictRole.FRONT,
            ConflictRole.REAR,
        )
        for role in roles:
            for density in densities:
                for distance in distances:
                    for relative_speed in speeds:
                        requests.append(
                            ScenarioRequest(
                                conflict_type=conflict_type,
                                conflict_role=role,
                                traffic_density=density,
                                target_distance=distance,
                                relative_speed=relative_speed,
                            )
                        )
    return tuple(requests)


def _planner_factory(
    world_model: Any | None,
    normalizer: Any | None,
    *,
    seed_offset: int = 0,
) -> DrivingPlannerFactory:
    if world_model is None:
        return lambda seed: MessageAwareSafetyPlanner()
    from selective_communication.agents.driving.mpc import MPCConfig, RandomShootingMPC

    return lambda seed: RandomShootingMPC(
        world_model,
        normalizer=normalizer,
        config=MPCConfig(num_sequences=64, horizon=6, seed=int(seed) + seed_offset),
    )


def build_evaluation_methods(
    config: EnvironmentConfig,
    *,
    world_model: Any | None = None,
    normalizer: Any | None = None,
    random_request_probability: float = 1.0,
    rl_request_policy_factory: RequestPolicyFactory | None = None,
) -> tuple[EvaluationMethod, ...]:
    """Build all required methods using a common MPC or heuristic planner."""

    planner_factory = _planner_factory(world_model, normalizer)
    methods = [
        EvaluationMethod(
            "no_communication",
            lambda seed: NoCommunicationRequestPolicy(),
            planner_factory,
            "MPC with no communication",
        ),
        EvaluationMethod(
            "full_communication",
            lambda seed: FullCommunicationRequestPolicy(),
            planner_factory,
            "full-information upper bound; two replies per step",
        ),
        EvaluationMethod(
            "random_request",
            lambda seed: RandomRequestPolicy(random_request_probability),
            planner_factory,
            "seeded random front/rear request",
        ),
        EvaluationMethod(
            "planning_value",
            lambda seed: PlanningValueRequestPolicy(config),
            planner_factory,
            "local analytic request-value policy",
        ),
        EvaluationMethod(
            "random_driving",
            lambda seed: NoCommunicationRequestPolicy(),
            lambda seed: RandomDrivingPlanner(seed=int(seed)),
            "seeded random driving with no communication",
        ),
    ]
    if rl_request_policy_factory is not None:
        methods.append(
            EvaluationMethod(
                "rl_request_policy",
                rl_request_policy_factory,
                planner_factory,
                "trained local-observation-only request policy",
            )
        )
    return tuple(methods)


def _episode_row(
    method: EvaluationMethod,
    cost: float,
    episode: Any,
) -> dict[str, Any]:
    scenario = dict(episode.metadata.get("scenario", {}))
    metrics = episode.episode_metrics()
    row: dict[str, Any] = {
        "method": method.name,
        "planner": method.description,
        "seed": int(episode.seed),
        "communication_cost_per_message": float(cost),
        "steps": int(episode.num_steps),
        "travel_time_steps": int(episode.num_steps),
        "return": float(metrics.net_reward),
        "driving_reward": float(metrics.driving_reward),
        "net_reward": float(metrics.net_reward),
        "collision": bool(metrics.collision_count > 0),
        "collision_count": int(metrics.collision_count),
        "task_success": bool(metrics.task_success),
        "ttc_violations": int(metrics.ttc_violation_count),
        "gap_violations": int(metrics.gap_violation_count),
        "safe_lane_changes": int(metrics.safe_lane_change_count),
        "request_count": int(metrics.request_count),
        "request_rate": float(metrics.request_rate),
        "transmitted_bits": int(metrics.transmitted_bits),
        "communication_cost": float(metrics.communication_cost),
        "full_communication_slots": int(metrics.full_communication_count * 2),
        "deadline_failures": int(metrics.deadline_failure_count),
        "merge_successes": int(metrics.merge_success_count),
        "unsafe_lane_changes": int(metrics.unsafe_lane_change_count),
        "front_requests": int(
            np.sum(episode.request_actions == int(RequestAction.ASK_FRONT))
        ),
        "rear_requests": int(np.sum(episode.request_actions == int(RequestAction.ASK_REAR))),
        **scenario,
    }
    return row


def _aggregate_rows(
    rows: Iterable[dict[str, Any]],
    *,
    condition_fields: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["method"]),
            float(row["communication_cost_per_message"]),
            *(row.get(field) for field in condition_fields),
        )
        grouped.setdefault(key, []).append(row)
    aggregates: list[dict[str, Any]] = []
    numeric_fields = (
        "steps",
        "travel_time_steps",
        "return",
        "driving_reward",
        "net_reward",
        "ttc_violations",
        "gap_violations",
        "safe_lane_changes",
        "request_count",
        "request_rate",
        "transmitted_bits",
        "communication_cost",
        "full_communication_slots",
        "deadline_failures",
        "merge_successes",
        "unsafe_lane_changes",
        "front_requests",
        "rear_requests",
    )
    for key, values in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        method, cost, *condition_values = key
        aggregate: dict[str, Any] = {
            "method": method,
            "communication_cost_per_message": cost,
            "episode_count": len(values),
            "collision_rate": float(np.mean([row["collision"] for row in values])),
            "task_success_rate": float(np.mean([row["task_success"] for row in values])),
            "deadline_failure_rate": float(
                np.mean([row["deadline_failures"] > 0 for row in values])
            ),
            "merge_success_rate": float(
                np.mean([row["merge_successes"] > 0 for row in values])
            ),
        }
        aggregate.update(dict(zip(condition_fields, condition_values, strict=True)))
        for field in numeric_fields:
            aggregate[field + "_mean"] = float(np.mean([row[field] for row in values]))
        aggregates.append(aggregate)
    return tuple(aggregates)


def run_evaluation(
    config: EnvironmentConfig,
    *,
    methods: Sequence[EvaluationMethod],
    seeds: Sequence[int],
    scenario_requests: Sequence[ScenarioRequest],
    communication_costs: Sequence[float] = (0.0, 0.01, 0.05, 0.10, 0.25),
    max_steps: int | None = 10,
) -> EvaluationRun:
    """Evaluate all methods on identical seeds and scenario conditions."""

    if not methods or not seeds or not scenario_requests:
        raise ValueError("methods, seeds, and scenario_requests must not be empty")
    if any(float(cost) < 0 for cost in communication_costs):
        raise ValueError("communication costs must be non-negative")
    rows: list[dict[str, Any]] = []
    for cost in tuple(float(value) for value in communication_costs):
        cost_config = replace(config, communication_cost=cost)
        for scenario_request in scenario_requests:
            for seed in tuple(int(value) for value in seeds):
                for method in methods:
                    env = None
                    try:
                        # One episode per call keeps each method's simulator
                        # reset and random stream identical for this condition.
                        from selective_communication.environment.lane_change_env import (
                            LaneChangeEnv,
                        )

                        env = LaneChangeEnv(cost_config, scenario_request=scenario_request)
                        episode = collect_decision_episode(
                            env,
                            seed=seed,
                            request_policy=method.request_policy_factory(seed),
                            driving_planner=method.driving_planner_factory(seed),
                            max_steps=max_steps,
                        )
                        rows.append(_episode_row(method, cost, episode))
                    finally:
                        if env is not None:
                            env.close()
    manifest = {
        "environment_config": config.to_mapping(),
        "methods": [
            {"name": method.name, "description": method.description} for method in methods
        ],
        "seeds": [int(seed) for seed in seeds],
        "communication_costs": [float(cost) for cost in communication_costs],
        "scenario_count": len(scenario_requests),
        "max_steps": max_steps,
        "conditions": [
            {
                key: value
                for key, value in {
                    "conflict_type": request.conflict_type.value if request.conflict_type else None,
                    "conflict_role": request.conflict_role.value if request.conflict_role else None,
                    "traffic_density": (
                        request.traffic_density.value
                        if isinstance(request.traffic_density, TrafficDensity)
                        else request.traffic_density
                    ),
                    "target_distance": request.target_distance,
                    "relative_speed": request.relative_speed,
                    "front_intent": (
                        request.front_intent.value
                        if hasattr(request.front_intent, "value")
                        else request.front_intent
                    ),
                    "rear_intent": (
                        request.rear_intent.value
                        if hasattr(request.rear_intent, "value")
                        else request.rear_intent
                    ),
                    "merge_deadline_steps": request.merge_deadline_steps,
                    "merge_window_start": request.merge_window_start,
                    "merge_window_end": request.merge_window_end,
                }.items()
                if value is not None
            }
            for request in scenario_requests
        ],
    }
    condition_fields = (
        "conflict_type",
        "conflict_role",
        "traffic_density",
        "target_distance",
        "relative_speed",
        "front_intent",
        "rear_intent",
        "merge_deadline_steps",
        "merge_window_start",
        "merge_window_end",
    )
    return EvaluationRun(
        tuple(rows),
        _aggregate_rows(rows),
        manifest,
        _aggregate_rows(rows, condition_fields=condition_fields),
    )


def save_evaluation_run(run: EvaluationRun, output_dir: str | Path) -> dict[str, Path]:
    """Save raw JSON/CSV, aggregate tables, and the exact experiment manifest."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    raw_json = directory / "episodes.json"
    raw_csv = directory / "episodes.csv"
    per_seed_json = directory / "per_seed.json"
    per_seed_csv = directory / "per_seed.csv"
    aggregate_json = directory / "aggregates.json"
    aggregate_csv = directory / "aggregates.csv"
    condition_json = directory / "condition_aggregates.json"
    condition_csv = directory / "condition_aggregates.csv"
    manifest_path = directory / "evaluation_manifest.json"
    raw_json.write_text(json.dumps(list(run.episodes), indent=2) + "\n", encoding="utf-8")
    per_seed_json.write_text(json.dumps(list(run.episodes), indent=2) + "\n", encoding="utf-8")
    aggregate_json.write_text(json.dumps(list(run.aggregates), indent=2) + "\n", encoding="utf-8")
    condition_json.write_text(
        json.dumps(list(run.condition_aggregates), indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(json.dumps(run.manifest, indent=2) + "\n", encoding="utf-8")
    _write_csv(raw_csv, run.episodes)
    _write_csv(per_seed_csv, run.episodes)
    _write_csv(aggregate_csv, run.aggregates)
    _write_csv(condition_csv, run.condition_aggregates)
    return {
        "episodes_json": raw_json,
        "episodes_csv": raw_csv,
        "per_seed_json": per_seed_json,
        "per_seed_csv": per_seed_csv,
        "aggregates_json": aggregate_json,
        "aggregates_csv": aggregate_csv,
        "condition_aggregates_json": condition_json,
        "condition_aggregates_csv": condition_csv,
        "manifest": manifest_path,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_report_plots(
    aggregate_rows: Sequence[dict[str, Any]] | EvaluationRun,
    output_dir: str | Path,
) -> tuple[Path, ...]:
    """Create reproducible cost/performance plots from saved aggregate rows."""

    rows = (
        aggregate_rows.aggregates
        if isinstance(aggregate_rows, EvaluationRun)
        else tuple(aggregate_rows)
    )
    if not rows:
        raise ValueError("No aggregate rows are available for plotting")
    import matplotlib.pyplot as plt

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    methods = sorted({str(row["method"]) for row in rows})
    generated: list[Path] = []

    def line_plot(field: str, ylabel: str, filename: str) -> None:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for method in methods:
            values = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: row["communication_cost_per_message"],
            )
            axis.plot(
                [row["communication_cost_per_message"] for row in values],
                [row[field] for row in values],
                marker="o",
                label=method,
            )
        axis.set_xlabel("Communication cost per message")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize="small")
        figure.tight_layout()
        destination = directory / filename
        figure.savefig(destination, dpi=180)
        plt.close(figure)
        generated.append(destination)

    line_plot("net_reward_mean", "Mean net reward", "reward_vs_cost.png")
    line_plot("collision_rate", "Collision rate", "collision_rate_vs_cost.png")
    line_plot("task_success_rate", "Task success rate", "task_success_vs_cost.png")

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for method in methods:
        values = [row for row in rows if row["method"] == method]
        axis.scatter(
            [row["transmitted_bits_mean"] for row in values],
            [row["net_reward_mean"] for row in values],
            label=method,
            alpha=0.8,
        )
    axis.set_xlabel("Mean transmitted bits per episode")
    axis.set_ylabel("Mean net reward")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    destination = directory / "bits_vs_performance.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    generated.append(destination)
    return tuple(generated)

