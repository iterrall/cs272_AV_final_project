# Selective Vehicle-to-Vehicle Communication

Phase 0–6 implementation for the CS 272 reinforcement-learning final project.

The current prototype provides:

- a typed domain model for actions, messages, vehicle state, observations, and scenarios;
- validated, serializable environment configuration;
- a seedable controlled scenario generator;
- a minimal two-lane `HighwayEnv`-compatible environment;
- named low/medium/high traffic densities and closing-gap/incoming-merge scenarios;
- deterministic neighbor-behavior strategies and driving-only safety metrics;
- a pre-communication heuristic driving policy; and
- a policy-safe local observation boundary with an explicit debug/oracle state accessor;
- a smoke-test CLI; and
- unit and integration tests for scenario properties, driving behavior, safety outcomes,
  and partial observability.

## Setup

Using `uv`:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run selective-communication-smoke
uv run selective-communication-collect-rollouts --episodes 3
```

Using an existing virtual environment:

```bash
python -m pip install -e ".[dev]"
pytest
python -m selective_communication.cli.smoke_test
```

## Current scope

The current implementation stops before request policies, learned world models, model-based
planning, and RL training. Those components should be added after the controlled
driving-only environment and observation-boundary tests pass.

The physical environment uses structured kinematic observations and a small project-owned
driving action enum. HighwayEnv-specific action IDs are isolated inside the environment
adapter.

`LocalObservation` contains only ego and target-lane kinematics. Conflict type, conflict
role, target distance, relative speed, and behavior strategy remain in `HiddenState` and
are never passed to a normal policy by `collect_episode`. Construct `LaneChangeEnv(debug=True)`
only for development or oracle evaluation, then call `debug_hidden_state()` explicitly.

## Phase 4–6 examples

Generate exact controlled scenarios:

```python
from selective_communication.domain.enums import ConflictType, TrafficDensity
from selective_communication.environment.scenario_generator import (
    ScenarioGenerator,
    ScenarioRequest,
)

request = ScenarioRequest(
    conflict_type=ConflictType.INCOMING_MERGE,
    traffic_density=TrafficDensity.MEDIUM,
    target_distance=25.0,
    relative_speed=-2.0,
)
layout = ScenarioGenerator(config).generate(request, seed=123)
```

Run a driving-only heuristic without communication:

```python
from selective_communication.agents.driving import HeuristicDrivingPolicy
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.rollouts import collect_episode

config = EnvironmentConfig()
trajectory = collect_episode(
    LaneChangeEnv(config),
    seed=123,
    policy=HeuristicDrivingPolicy(safe_gap_threshold=config.safe_gap_threshold),
)
```

The safety fields in `info` are evaluation metrics. They are not included in the stable
observation vector used by the policy.

## Package layout

```text
src/selective_communication/
├── cli/
├── config/
├── domain/
└── environment/
```

## Reproducibility

All scenario generation and environment resets accept explicit seeds. A fixed seed produces
the same scenario layout and initial observation.

Rollout collection saves complete trajectories as compressed NumPy archives and writes a
`run_manifest.json` containing the seed, configuration, Python/platform information,
dependency versions, Git commit when available, observation shape, and action mapping.

## Google Colab

Open `notebooks/phase0_3_colab_setup.ipynb` in Colab for the dependency and repository
setup. It can clone this repository, install the pinned HighwayEnv stack, run the tests,
execute the smoke test, and collect small seeded trajectories. The same setup cells can be
used before running the Phase 4–6 validation notebook.

Open `notebooks/phase4_6_colab_validation.ipynb` to run the full suite, inspect named
scenario densities, collect heuristic driving rollouts, and verify that hidden state is
available only through the explicit debug/oracle path.

For longer work, keep active code and temporary rollout files under `/content` and copy final
manifests, checkpoints, and results to Google Drive.
