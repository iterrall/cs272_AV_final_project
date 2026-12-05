# Selective Vehicle-to-Vehicle Communication

Phase 0–13 implementation for the CS 272 reinforcement-learning final project.

The project includes reproducible communication baselines, a random-driving
baseline, held-out world-model evaluation, an optional PPO request policy,
and report-ready full evaluation sweeps.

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

Using an existing virtual environment:

```bash
python -m pip install -e ".[dev]"
pytest
python -m selective_communication.cli.smoke_test
```

## Current scope

The current implementation stops before RL request-policy training and final evaluation.
The free-oracle experiment must demonstrate a measurable safety gap before interpreting a
learned request policy. Phases 12–13 provide the optional world model and driving planner;
Phases 14–16 remain future work.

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


## Full communication baseline

The full-communication baseline is an upper-bound information benchmark. It receives
both the front and rear replies every decision step, charges both message costs, and
records both replies and total transmitted bits.

It is not subject to the normal one-request restriction because it intentionally
represents unrestricted information access.

## Random-driving baseline

The random-driving baseline uses a private seeded random-number generator and selects
one of the four driving actions:

- KEEP_SPEED
- ACCELERATE
- DECELERATE
- CHANGE_LANE

It uses the same scenarios, seeds, episode limits, and metrics as MPC.

## Held-out world-model evaluation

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

The evaluation reports:
- held-out test loss;
- latent prediction MSE;
- reward prediction MSE;
- collision, TTC, and gap safety metrics;
- termination metrics;
- imagined versus actual rollout reward;
- per-seed metrics.
PPO request-policy training
uv run --no-sync selective-communication-train-request-policy \
  --world-model-checkpoint outputs/phase12/checkpoints_with_test/world_model_best.pt \
  --checkpoint-dir outputs/phase13/request_policy \
  --updates 10 \
  --episodes-per-update 8 \
  --max-steps 10 \
  --device cuda

The request policy receives only LocalObservation and selects exactly one of:
- NO_REQUEST
- ASK_FRONT
- ASK_REAR
The world model and driving planner are frozen during the initial request-policy
training stage.
Full evaluation
uv run --no-sync selective-communication-evaluate \
  --world-model-checkpoint outputs/phase12/checkpoints_with_test/world_model_best.pt \
  --request-policy-checkpoint outputs/phase13/request_policy/request_policy_best.pt \
  --seeds 100 101 102 103 104 \
  --max-steps 10 \
  --output-dir outputs/final_evaluation \
  --device cuda

The default communication-cost sweep is:
0.00, 0.01, 0.05, 0.10, 0.25

Evaluation outputs include:
- episodes.json
- episodes.csv
- aggregates.json
- aggregates.csv
- condition_aggregates.json
- condition_aggregates.csv
- evaluation_manifest.json
- report-ready plots
Generated outputs and checkpoints are ignored by Git.

## `uv.lock`

Do not manually copy or edit `uv.lock`. Regenerate it from the completed
`pyproject.toml`:

```bash
uv lock
```

Then install the normal dependencies:
`uv sync --extra dev`

For a machine with PyTorch and plotting support:
```
uv sync --extra dev --extra ml --extra analysis
```
If PyTorch was installed separately on the DGX server, use:
```
uv lock
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests
```

Verify the implementation
From the repository root:

```
uv lock
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests

uv run --no-sync selective-communication-smoke \
  --steps 3 \
  --seed 7
```
If PyTorch is installed:
```
uv run --no-sync pytest -q \
  tests/unit/test_world_model.py \
  tests/unit/test_world_model_evaluation.py \
  tests/integration/test_phase12_13.py \
  tests/integration/test_request_policy_rl.py
```
The PyTorch-dependent tests are skipped automatically when torch is unavailable.