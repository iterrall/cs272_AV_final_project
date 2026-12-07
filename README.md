## Research question

Can an ego vehicle improve lane-change outcomes by requesting a compact message from a relevant target-lane neighbor, while sending fewer bits than a policy that communicates with every neighbor at every decision step?

This is a controlled simulation of a two-lane road. The ego vehicle tries to enter the adjacent lane while a vehicle behind it closes the gap or another vehicle approaches the same target lane. A third, time-critical condition has both front and rear target-lane neighbors and a merge deadline. The ego can request information from the front neighbor, the rear neighbor, or neither before choosing a driving action. Ordinary replies report conflict type, distance category, and gap trend; time-critical replies report a neighbor's intent. A `yield` message is **not** a guarantee of safe passage. The planner and simulator still decide whether the maneuver succeeds.

The code adapts the course [SJSU Interconnect CS 272 repository](https://github.com/sjsu-interconnect/cs272pub-26fa) and extends it with controlled communication, world-model planning, request policies, and evaluation. See the accompanying IEEE conference report for motivation, related work, and citations.

## What is implemented

- Seeded scenarios for closing-gap, incoming-merge, and time-critical conflicts at three named traffic densities, two target distances, and two relative speeds.
- Partial local observations, truthful six-bit neighbor replies, and a one-query-per-step selective communication channel. The full-communication benchmark receives two replies and pays for both.
- A learned latent dynamics model with reward, safety, and termination heads; a random-shooting model-predictive controller (MPC) that replans after every driving step; an analytic risk-score request policy; and a PPO request policy trained from local observations.
- Common-seed evaluations against no communication, full communication, random requests, and random driving, with raw episodes, aggregate summaries, and figures.

The six-bit world-model checkpoint accepts **one** message at a time. Full communication retains both replies for logging, but its MPC path reduces them to a conservative single-message summary. It is therefore a channel-access comparison, not a fully independent two-message world-model planner. The analytic planning-value score is based on visible gap and closing speed; it is not a learned or calibrated expected value of information. Neither the learned policy nor the world model receives scenario labels or privileged hidden intent directly.

## Code and experiment map

| Component | Location | Purpose |
| --- | --- | --- |
| Configuration and reproducibility | `configs/`, `src/selective_communication/config/` | Validate scenario settings and record seeds and dependency information. |
| Simulator and scenarios | `src/selective_communication/environment/` | Create seeded conflicts, simulate vehicle behavior, exchange messages, and compute safety and reward. |
| Actions, observations, and messages | `src/selective_communication/domain/` | Define the typed interface between the ego vehicle, neighbors, and experiment recorder. |
| Driving and request agents | `src/selective_communication/agents/` | Heuristic and learned request choices, random-driving control, and world-model MPC. |
| World-model training and data | `src/selective_communication/world_model/`, `src/selective_communication/data/` | Collect transitions, split whole episodes, train dynamics, and reload checkpoints. |
| Evaluation and command-line tools | `src/selective_communication/evaluation/`, `src/selective_communication/cli/` | Run matched baselines, collect raw results, aggregate metrics, and plot them. |
| Unit and integration tests | `tests/` | Check scenario repeatability, message and cost accounting, deadline behavior, checkpoint loading, and evaluation outputs. |

The decision order is: observe local traffic → choose whether and whom to query → receive a reply or an unknown token → choose a driving action → advance the simulator → record reward and safety metrics. Hidden scenario labels are retained for analysis only. An oracle with privileged information is available as a diagnostic baseline, not as an input to the evaluated learned agents.


### Repository structure

```text
cs272_AV_final_project/
├── configs/                         # Scenario and evaluation settings
├── src/selective_communication/
│   ├── agents/                       # Driving planners and request policies
│   ├── cli/                          # Command-line entry points
│   ├── config/                       # Configuration loading and run metadata
│   ├── data/                         # Dataset utilities
│   ├── domain/                       # Actions, messages, and state types
│   ├── environment/                  # Scenarios, communication, safety, rewards
│   ├── evaluation/                   # Baselines and evaluation experiments
│   └── world_model/                  # Learned dynamics model
├── tests/
│   ├── unit/                         # Component tests
│   └── integration/                  # End-to-end behavior and evaluation tests
├── scripts/
│   └── analyze_final_evaluation.py   # Generate evaluation summaries
├── checkpoints/phase12/             # Saved world-model checkpoint and manifest
├── outputs/
│   ├── phase13/                      # Saved request-policy checkpoint
│   └── final_evaluation/
│       ├── episodes.csv              # Raw episode-level results
│       ├── per_seed.csv              # Per-seed records
│       ├── aggregates.csv            # Results by method and communication cost
│       ├── condition_aggregates.csv  # Results by scenario condition
│       ├── figures/                  # Paper figures and their source tables
│       ├── report/                   # Additional plots and summary tables
│       └── metadata/                 # Config, versions, commit, and hashes
├── docs/EVALUATION.md                # Evaluation instructions
├── notebooks/                        # Development and validation notebooks
├── pyproject.toml                     # Package and tool configuration
├── uv.lock                            # Locked dependencies
└── README.md                          # Project overview and reproduction guide
```

The tree highlights the files needed to understand and reproduce the final experiment; generated caches and intermediate runs are omitted.

## Reproduce the archived evaluation

Run from the repository root with Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev --extra ml --extra analysis
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests
```

Place the trained checkpoints at `checkpoints/phase12/world_model_best.pt` and `outputs/phase13/request_policy/request_policy_best.pt`. Use the archived `configs/time_critical_feasible.json` as `configs/time_critical_feasible.json` in the repository. The archived config has a seven-step time-critical merge deadline and window, a two-second lane-change duration, an eight-second episode limit, and the exact reward magnitudes used in this run. **Do not substitute `configs/smoke.json` or the older five-step configuration.** The evaluator's `--max-steps 10` is an upper bound; the environment can terminate sooner.

```bash
uv run --no-sync selective-communication-evaluate \
  --environment-config configs/time_critical_feasible.json \
  --world-model-checkpoint checkpoints/phase12/world_model_best.pt \
  --request-policy-checkpoint outputs/phase13/request_policy/request_policy_best.pt \
  --seeds 100 101 102 103 104 \
  --communication-costs 0.00 0.01 0.05 0.10 0.25 \
  --max-steps 10 \
  --device auto \
  --output-dir outputs/final_evaluation
```

`--device auto` is portable; the exact device and package versions of the archived run are in its manifests. Do not overwrite the supplied archive when rerunning with modified code, configuration, or checkpoints. Verify the checkpoint SHA-256 values against `metadata/checkpoint_hashes.sha256` and the source revision against `metadata/git_commit.txt`. The saved `git_status.txt` reports an untracked metadata directory, so the commit alone does not capture every archived file.

The evaluator builds 60 scenario variants: one closing-gap role and two roles each for incoming and time-critical merges, crossed with three traffic densities, two distances (5 and 80 m), and two relative speeds (-10 and +10 m/s). The five seeds give 300 episodes **per method and cost**, or 9,000 raw episode rows across six methods and five costs. The named densities map to the first, second, and last values of `background_vehicle_counts`; with the archived `[0, 2, 4, 6]` setting these are 0, 2, and 6 vehicles. These are a fixed scenario grid with repeated seeds, not 9,000 independent conditions.

### Output files and definitions

| File | Contents |
| --- | --- |
| `episodes.csv` / `.json` | One raw row per method, condition, seed, and cost. |
| `per_seed.csv` / `.json` | The same per-episode rows in the current runner; **not** a separate seed-level aggregation. |
| `aggregates.csv` / `.json` | Means and episode rates by method and configured cost. |
| `condition_aggregates.csv` / `.json` | Fine-grained condition cells; some cells contain only one or two episodes. Aggregate raw rows for broader conflict or density tables. |
| `evaluation_manifest.json` | Expanded environment settings, scenario grid, methods, seeds, costs, and horizon. |
| `report/*.csv`, `report/*.png` | Derived conflict, density, distance, speed, and cost summaries/plots. |
| `world_model_heldout.json` | Prediction diagnostics from a later re-split of the original coverage dataset; see the data-split limitation below. |
| `metadata/` | Config, dependency lockfile/versions, commit, checkpoint hashes, and available training manifest. |

Use `communication_cost_per_message` for the configured cost axis. `communication_cost` is the **total charged during an episode**. Net reward is driving reward minus per-message cost times message count. A six-bit message is counted per reply; full communication sends up to two replies each decision step. Report collision, task success, and deadline failure separately: a failed episode need not be a collision or a deadline failure.

## Results from the archived 9,000-row run

At zero message cost, each method has 300 paired scenario and seed instances:

| Method | Success | Collision | Net return | Bits/episode | Requests/episode |
| --- | ---: | ---: | ---: | ---: | ---: |
| No communication | 53.3% | 46.7% | 0.182 | 0.00 | 0.00 |
| Planning value | 55.7% | 44.3% | 0.232 | 5.08 | 0.85 |
| PPO request policy | 55.7% | 44.3% | 0.172 | 18.66 | 3.11 |
| Random request | 52.3% | 47.3% | 0.024 | 24.06 | 4.01 |
| Full communication | 52.7% | 46.7% | 0.071 | 48.68 | 8.11 |
| Random driving | 44.0% | 47.7% | -0.394 | 0.00 | 0.00 |

Both selective methods gain 2.3 percentage points in success over no communication in this fixed grid. The analytic policy uses 72.8% fewer bits than PPO at the same observed success rate. Matched episode outcomes show 8 wins, 1 loss, and 291 ties for planning value; PPO has 7 wins and 293 ties. These are small numbers of changed outcomes and do not establish statistical significance or real-road safety.

The largest gain is in **front incoming-merge** conditions (60 episodes per method at zero cost): no communication succeeds in 41.7%, planning value in 51.7%, and PPO in 53.3%. In time-critical conditions, all five MPC-based methods have the same 43.3% success and 56.7% collision rate across 120 episodes per method at zero cost. Extending the time-critical deadline to seven steps therefore did not show a benefit for communication in this evaluation.

The cost sweep changes net return but, in the archived episodes, does not change actions, outcomes, requests, or bits. This is an **accounting sensitivity** over replayed behavior, not evidence that a policy adapts its communication to cost. Planning-value mean net return falls from 0.232 at cost 0 to 0.021 at cost 0.25; no communication remains 0.182. At cost 0.10, no communication already has higher mean net return than planning value (0.182 versus 0.148). Inspect `aggregates.csv` for every cost and `episodes.csv` for matched comparisons.

### World-model diagnostics and limits

The supplied `world_model_heldout.json` reports 20 transitions from seven episodes, reward prediction MSE 2.135, and rollout reward MAE 3.880 (mean imagined reward 0.407 versus mean realized reward 3.817). These indicate substantial reward calibration error for the planner. The saved world-model training manifest in `checkpoints/phase12/training_manifest.json` must be checked before calling this a held-out **test**: the manifest available during this review had `test_seeds: []`, and the seven later evaluation seeds matched its validation seeds. A new test fraction applied *after* checkpoint selection does not make those validation episodes independent. The final evaluation seeds 100–104 also overlap that manifest's world-model train/validation seed lists. Treat these as benchmark diagnostics, and use a newly collected seed-disjoint dataset or retrain with a reserved test split for independent generalization claims. PPO training used seed 123, 10 updates of eight episodes, and CPU according to the archived PPO manifest; do not label its training figure as 20 updates.

The simulator assumes truthful, immediate, lossless communication, simplified vehicle behaviors, and a small synthetic grid. Neither full communication nor the presence of a message guarantees a successful maneuver. Rewards and rates describe this implementation and configuration only.

## Figures and tables

The supplied `make_paper_figures.py` generates vector PDF and 600-dpi PNG figures, plus `figure_data_by_cost.csv`, `figure_data_by_conflict.csv`, and `figure_audit.json` from the raw episodes. Put the script at `scripts/make_paper_figures.py` and run:

```bash
uv run --no-sync python scripts/make_paper_figures.py \
  --input outputs/final_evaluation \
  --output outputs/final_evaluation/paper_figures
```

The script verifies identical scenario keys across methods and costs, reward accounting, six-bit messages, and whether behavior is unchanged by cost. Include `paper_figures/fig00_main_results.pdf` for the bandwidth and cost trade-off, `fig03_success_by_conflict.pdf` for conflict breakdown, and `fig05_paired_seed_differences.pdf` for paired seed differences. Check the final PDF at its intended IEEE column size before submission. For a training curve, the script reads `metadata/training_manifest.json` and writes `fig07_ppo_training.pdf`; it should depict the **10 updates actually recorded**.

## Reproducing training and loading checkpoints

The evaluation command above is reconstructed from `evaluation_manifest.json`; the archive does not contain the original shell command. It preserves the PPO training settings, but it does **not** contain the original dataset, checkpoint binaries, the world-model training manifest, or an exact historical dataset collection command. The following are compatible entry-point examples, not a claim that the supplied checkpoints were produced by rerunning them. Keep original artifacts and record exact commands for any new training run.

```bash
uv run --no-sync selective-communication-collect-dataset \
  --config configs/time_critical_feasible.json \
  --episodes 120 --seed 100 --max-steps 10 --coverage \
  --output outputs/phase10_11/new_coverage_dataset.npz

uv run --no-sync selective-communication-train-world-model \
  --dataset outputs/phase10_11/new_coverage_dataset.npz \
  --checkpoint-dir checkpoints/new_phase12 \
  --validation-fraction 0.2 --test-fraction 0.2 \
  --epochs 10 --seed 0 --device auto

uv run --no-sync selective-communication-evaluate-world-model \
  --dataset outputs/phase10_11/new_coverage_dataset.npz \
  --checkpoint checkpoints/new_phase12/world_model_best.pt \
  --validation-fraction 0.2 --test-fraction 0.2 --split-seed 0 \
  --output outputs/new_world_model_test.json --device auto

uv run --no-sync selective-communication-train-request-policy \
  --environment-config configs/time_critical_feasible.json \
  --world-model-checkpoint checkpoints/new_phase12/world_model_best.pt \
  --checkpoint-dir outputs/new_phase13/request_policy \
  --updates 10 --episodes-per-update 8 --seed 123 \
  --max-steps 10 --device auto
```

With the **original** checkpoints present, verify that both can load independently of the evaluator:

```bash
uv run --no-sync python - <<'PY'
from selective_communication.world_model.checkpoint import load_checkpoint
from selective_communication.agents.request_policy_rl import load_request_policy_checkpoint

model, config, normalizer = load_checkpoint(
    'checkpoints/phase12/world_model_best.pt', map_location='cpu'
)
policy, policy_config = load_request_policy_checkpoint(
    'outputs/phase13/request_policy/request_policy_best.pt', map_location='cpu'
)
print(type(model).__name__, type(policy).__name__, normalizer is not None)
PY
```

The `uv.lock` and package list in `metadata/` document the archived dependency set. `docs/EVALUATION.md` describes additional metric definitions. Generated datasets, checkpoints, and figures may be excluded from Git; package them separately for a grader who needs to rerun the numerical results.

## Submission materials

The course submission includes this repository and its commit history, a report, 
an appendix if extra results are needed, and presentation slides. 
