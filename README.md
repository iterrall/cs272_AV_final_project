# Selective Vehicle-to-Vehicle Communication

Phase 0–11 implementation for the CS 272 reinforcement-learning final project.

The current prototype provides:


- a typed domain model for actions, messages, vehicle state, observations, and scenarios;
- validated, serializable environment configuration;
- a seedable controlled scenario generator;
- a minimal two-lane `HighwayEnv`-compatible environment;
- named low/medium/high traffic densities and closing-gap/incoming-merge scenarios;
- deterministic neighbor-behavior strategies and driving-only safety metrics;
- a pre-communication heuristic driving policy; and
- a policy-safe local observation boundary with an explicit debug/oracle state accessor;
- a budgeted front/rear communication channel with six-bit semantic messages;
- separated reward components and episode safety/communication metrics; and
- a deterministic free-oracle experiment that must demonstrate an information gap before learning;
- no-communication, full-communication, random-request, and analytic
  planning-value request baselines;
- an explicit request-policy interface reserved for the later RL request policy;
- communication-aware contiguous decision episodes with six-bit message inputs;
- compressed transition-dataset serialization, seed-disjoint splits,
  train-only observation normalization, and coverage checks; and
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
uv run selective-communication-collect-dataset --episodes 6 --max-steps 10
```

Using an existing virtual environment:

```bash
python -m pip install -e ".[dev]"
pytest
python -m selective_communication.cli.smoke_test
```

## Current scope

The current implementation stops before the learned world model, model-based planning, and
RL request-policy training. Those components should be added only after the free-oracle
experiment demonstrates a measurable safety gap and the Phase 10–11 dataset checks pass.

The physical environment uses structured kinematic observations and a small project-owned
driving action enum. HighwayEnv-specific action IDs are isolated inside the environment
adapter.

`LocalObservation` contains only ego and target-lane kinematics. Conflict type, conflict
role, target distance, relative speed, and behavior strategy remain in `HiddenState` and
are never passed to a normal policy by `collect_episode`. Construct `LaneChangeEnv(debug=True)`
only for development or oracle evaluation, then call `debug_hidden_state()` explicitly.

The communication protocol uses one semantic six-bit message: two bits each for conflict
type, distance bin, and gap trend. A reserved conflict code represents `UNKNOWN_MESSAGE`,
so it cannot be confused with a known `NO_CONFLICT` reply. The `CommunicationChannel`
enforces one request per decision window and charges the configured cost exactly once.

## Phase 4–9 examples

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

Run the communication-and-planning decision order:

```python
from selective_communication.agents.driving import HeuristicDrivingPlanner
from selective_communication.domain.actions import RequestAction
from selective_communication.environment.decision_window import DecisionCoordinator
from selective_communication.environment.reward_calculator import RewardCalculator

env = LaneChangeEnv(config)
env.reset(seed=123)
coordinator = DecisionCoordinator(
    env=env,
    channel=env.create_communication_channel(),
    planner=HeuristicDrivingPlanner(),
    reward_calculator=RewardCalculator(config),
)
result = coordinator.step(RequestAction.ASK_REAR)
print(result.request.message, result.net_reward, result.metrics.to_mapping())
env.close()
```

Run the required free-oracle gate:

```python
from selective_communication.domain.enums import ConflictRole, ConflictType
from selective_communication.environment.scenario_generator import ScenarioRequest
from selective_communication.evaluation import run_oracle_experiment

comparison = run_oracle_experiment(
    config,
    seed=22,
    scenario_request=ScenarioRequest(
        conflict_type=ConflictType.CLOSING_GAP,
        conflict_role=ConflictRole.REAR,
        target_distance=5.0,
        relative_speed=0.0,
        background_vehicle_count=0,
    ),
    max_steps=1,
)
assert comparison.oracle_improves_safety
```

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

Open `notebooks/phase4_6_colab_validation.ipynb` to run the Phase 0–6 suite. The Phase 7–9
validation notebook runs message encoding, request limits, reward arithmetic, decision
ordering, and the free-oracle gate.

Open `notebooks/phase6_9_colab_validation.ipynb` after the reconnect/setup section to run
those Phase 6–9 checks in order.

For longer work, keep active code and temporary rollout files under `/content` and copy final
manifests, checkpoints, and results to Google Drive.

## Phase 10–11 dataset workflow

Run the required pre-learning baselines on common seeds:

```python
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.evaluation import evaluate_required_baselines

results = evaluate_required_baselines(
    EnvironmentConfig(),
    seeds=(10, 11, 12),
    max_steps=10,
)
for name, result in results.items():
    print(name, result.aggregate_metrics.to_mapping())
```

Collect the communication-aware dataset:

```bash
uv run selective-communication-collect-dataset \
  --episodes 6 \
  --max-steps 10 \
  --output outputs/phase10_11/decision_dataset.npz
```

Use `--coverage` for a deterministic scenario/action/request coverage smoke
collection. Scenario labels are stored as analysis metadata and are not returned
by `TransitionDataset` as model inputs.

The lab adaptation and implementation prompt are documented in
`docs/PHASE10_16_IMPLEMENTATION_PROMPT.md`.
