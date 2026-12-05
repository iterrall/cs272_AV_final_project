# Selective Vehicle-to-Vehicle Communication

Phase 0–16 implementation for the CS 272 reinforcement-learning final project.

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
- an optional PyTorch latent world model with safety/termination heads,
  reproducible training, and metadata-rich checkpoints; and
- a random-shooting latent MPC planner that executes one action and replans
  on every decision step, with explicit unknown-message handling; and
- a seeded random-driving baseline and a common-seed evaluation runner;
- held-out world-model evaluation with one-step, safety-head, termination-head,
  and imagined-versus-realized rollout metrics;
- an optional local-observation-only PPO request policy with frozen-world-model
  training support, checkpoints, and training manifests; and
- cost/conflict/density sweeps with raw JSON/CSV artifacts, aggregate tables,
  and report-ready plots; and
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

The lightweight test suite does not require PyTorch. Install the optional ML extra before
training or using the learned MPC planner:

```bash
uv sync --extra dev --extra ml
```

For the full evaluation plots, also install the optional analysis dependency:

```bash
uv sync --extra dev --extra ml --extra analysis
```

Using an existing virtual environment:

```bash
python -m pip install -e ".[dev]"
pytest
python -m selective_communication.cli.smoke_test
```

## Current scope

The free-oracle experiment must demonstrate a measurable safety gap before interpreting a
learned request policy. PyTorch, world-model training, PPO training, and plotting are
optional so that the lightweight environment tests remain runnable without ML packages.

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
├── agents/
├── config/
├── data/
├── domain/
├── environment/
├── evaluation/
└── world_model/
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

## Phase 12–13 world model and planner

Train the model from a Phase 11 decision dataset. The model consumes only normalized local
observations, driving actions, and six-bit messages. Its reward head predicts the separated
driving reward; communication cost remains outside the learned driving model.

```bash
uv run --extra dev --extra ml selective-communication-train-world-model \
  --dataset outputs/phase10_11/coverage_dataset.npz \
  --checkpoint-dir checkpoints/phase12 \
  --epochs 10 \
  --device auto
```

Load the checkpoint and inject the planner into the existing decision coordinator:

```python
from selective_communication.agents.driving.mpc import MPCConfig, RandomShootingMPC
from selective_communication.world_model.checkpoint import load_checkpoint

model, _, normalizer = load_checkpoint("checkpoints/phase12/world_model_best.pt")
planner = RandomShootingMPC(
    model,
    normalizer=normalizer,
    config=MPCConfig(num_sequences=64, horizon=6, seed=7),
)

# Call plan once per decision window. It returns only the first action from
# the imagined sequence; the next call replans from the new observation.
action = planner.plan(local_observation, reply_message_or_none)
```

Passing `None` to `plan` explicitly uses the reserved unknown-message encoding. The planner
never receives `HiddenState` or scenario metadata.

Evaluate the checkpoint on a held-out test split. The split seed and fractions must match
the training manifest used to create the checkpoint:

```bash
uv run --no-sync selective-communication-evaluate-world-model \
  --dataset outputs/phase12/coverage_dataset.npz \
  --checkpoint outputs/phase12/checkpoints_with_test/world_model_best.pt \
  --validation-fraction 0.2 \
  --test-fraction 0.2 \
  --split-seed 123 \
  --device cuda \
  --output outputs/phase12/world_model_evaluation.json
```

The report contains held-out loss, latent and reward MSE, collision/TTC/gap safety-head
accuracy, termination-head accuracy, per-seed imagined and simulator returns, and their
absolute error. It uses the training-fitted normalizer and never uses scenario metadata as
a model input.

## Phase 13 request-policy training

Train the small PPO request policy around a frozen planner/channel. With a world-model
checkpoint, the driving planner is the frozen random-shooting MPC; without one, the CLI
uses the deterministic heuristic planner for a CPU smoke run:

```bash
uv run --no-sync selective-communication-train-request-policy \
  --world-model-checkpoint outputs/phase12/checkpoints_with_test/world_model_best.pt \
  --checkpoint-dir outputs/phase13/request_policy \
  --updates 10 \
  --episodes-per-update 8 \
  --max-steps 10 \
  --device cuda
```

The policy can select only `NO_REQUEST`, `ASK_FRONT`, or `ASK_REAR`. Its checkpoint and
JSON manifest record the policy inputs, seed, loss history, and whether the world model was
frozen. Communication cost is included in the request-policy reward while driving reward,
communication cost, safety, and net reward remain separately logged.

## Full evaluation and report artifacts

Run all required baselines on identical scenario conditions and seeds. The default grid
contains closing-gap, incoming-merge, and time-critical-merge conflicts, valid front/rear
roles, low/medium/high traffic, both configured target-distance endpoints, both configured
relative-speed endpoints, and the required communication costs.

```bash
uv run --no-sync selective-communication-evaluate \
  --world-model-checkpoint outputs/phase12/checkpoints_with_test/world_model_best.pt \
  --request-policy-checkpoint outputs/phase13/request_policy/request_policy_best.pt \
  --seeds 100 101 102 103 104 \
  --max-steps 10 \
  --output-dir outputs/final_evaluation \
  --device cuda
```

For a fast acceptance run, limit the scenario grid and omit the learned request policy:

```bash
uv run --no-sync selective-communication-evaluate \
  --seeds 7 8 \
  --communication-costs 0.0 0.05 0.25 \
  --limit-scenarios 4 \
  --max-steps 3 \
  --output-dir outputs/evaluation_smoke \
  --no-plots
```

The output directory contains `episodes.json`/`episodes.csv` and
`per_seed.json`/`per_seed.csv` (one raw row per method/condition/seed),
`aggregates.json`/`aggregates.csv` and condition-level
`condition_aggregates.json`/`condition_aggregates.csv`, an exact
`evaluation_manifest.json`, and four plots when plotting is enabled:
`reward_vs_cost.png`, `collision_rate_vs_cost.png`, `task_success_vs_cost.png`, and
`bits_vs_performance.png`. These generated outputs are ignored by Git. Compare methods at
matched communication budgets; lower request count alone is not an improvement claim.

See `docs/EVALUATION.md` for metric definitions, lab adaptations, and a compact report-table
workflow.

## Time-critical merge scenario

The time-critical scenario adds a deadline without lowering the safety threshold. It creates
one front and one rear target-lane neighbor with identical initial kinematics; only their
hidden intentions differ. Intentions are `yield`, `maintain`, `accelerate`, or `lane_change`.
The local observation contains no intent label. A normal front/rear query returns a truthful
six-bit intent message, while the explicit full-communication benchmark receives both replies
and pays for both. The oracle can inspect the complete hidden state only through the debug
boundary.

Use a longer episode and an explicit request when testing it directly:

```python
from selective_communication.config.schemas import EnvironmentConfig
from selective_communication.domain.enums import ConflictRole, ConflictType, NeighborIntent
from selective_communication.environment.lane_change_env import LaneChangeEnv
from selective_communication.environment.scenario_generator import ScenarioRequest

config = EnvironmentConfig(time_critical_episode_duration_seconds=8.0)
request = ScenarioRequest(
    conflict_type=ConflictType.TIME_CRITICAL_MERGE,
    conflict_role=ConflictRole.FRONT,
    target_distance=20.0,
    relative_speed=0.0,
    front_intent=NeighborIntent.YIELD,
    rear_intent=NeighborIntent.ACCELERATE,
    merge_deadline_steps=5,
)
env = LaneChangeEnv(config, scenario_request=request)
```

Time-critical results add deadline-failure, merge-success, unsafe-lane-change, front-request,
and rear-request fields to raw and aggregate evaluation outputs. Scenario labels remain
experiment metadata and are never passed as learned-policy inputs.
