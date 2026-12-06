# Evaluation and handoff

The final evaluation is split into three layers:

1. `evaluation.world_model` evaluates a reloaded Phase 12 checkpoint on the held-out
   episode split. It reports one-step latent/reward prediction, safety and termination
   heads, and imagined versus realized driving reward.
2. `agents.request_policy_rl` trains the Phase 13 PPO request policy. The policy sees only
   `LocalObservation`; the planner, environment, channel, and world model are injected
   dependencies. When a world model is supplied, its parameters are put in evaluation mode
   and `requires_grad=False` before PPO training.
3. `evaluation.runner` runs every method through the same episode collector and writes raw
   per-episode rows before calculating aggregates or plots.

## Methods

| Method | Request behavior | Driving behavior |
| --- | --- | --- |
| `no_communication` | no request; unknown message | MPC when a checkpoint is supplied |
| `full_communication` | front and rear replies every step; two costs | planner-specific full-response path; legacy MPC uses a conservative six-bit reduction |
| `random_request` | seeded no/front/rear request | MPC |
| `planning_value` | local-kinematic analytic value score | MPC |
| `rl_request_policy` | PPO no/front/rear request | MPC |
| `random_driving` | no request | seeded random driving action |

The default scenario grid also includes `time_critical_merge`. It uses paired front and rear
neighbors, a configurable merge window/deadline, and hidden `yield`, `maintain`, `accelerate`,
or `lane_change` intentions. The paired actors have the same initial kinematics across intent
conditions, so the intent cannot be inferred from the initial local observation.

Full communication is an upper-bound channel-access benchmark. It calls the dedicated
`request_all()` channel operation, keeps both response bit vectors in the trajectory, and
charges `2 * communication_cost` per decision window. A driving planner used with this
condition must implement `plan_full(observation, responses)`; the coordinator refuses to
silently pass only one reply to a planner that lacks that hook. The heuristic planner uses
both replies directly. The current six-bit world-model checkpoint cannot encode two replies
jointly, so its explicit `plan_full` compatibility path applies a conservative deterministic
summary. This is a limitation of the legacy checkpoint architecture, not evidence that the
MPC received both messages independently. A true dual-message MPC comparison requires
retraining a model with a two-message input representation.

## Metric definitions

- `driving_reward`: physical progress/task reward minus safety penalties.
- `communication_cost`: the sum of all message costs in an episode.
- `net_reward`: `driving_reward - communication_cost`.
- `collision_rate`: fraction of episodes with at least one collision in aggregate rows.
- `task_success_rate`: fraction of episodes with a safe lane-change success.
- `travel_time_steps`: number of decision steps before termination/truncation.
- `request_count`, `transmitted_bits`, and `full_communication_slots`: communication volume,
  reported separately from driving performance.
- `rollout_reward_mae`: absolute difference between imagined driving reward and the
  simulator's realized driving reward on each held-out test episode.
- `deadline_failure_rate`: fraction of episodes that reached the time-critical merge deadline
  without a successful in-window lane change.
- `merge_success_rate`: fraction of episodes that completed the time-critical merge safely
  within its configured window.
- `front_requests` and `rear_requests`: request direction counts, reported separately so a
  selective policy can be compared with full communication at the same budget.

Scenario labels are present in raw experiment rows for grouping and plots. They are not
inputs to either the request policy or the world model.

## Recommended acceptance sequence

```bash
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check src tests
uv run --no-sync selective-communication-smoke --steps 3 --seed 7
```

Then run held-out world-model evaluation, the small CPU PPO test, and a limited sweep before
launching the full grid. Keep the exact seed list and configuration manifest with the
results. Do not commit datasets, checkpoints, logs, or generated figures.

## Report table

Use `aggregates.csv` for the main table. Filter rows to one communication cost and report
at least method, net reward, collision rate, task-success rate, travel time, and transmitted
bits. Use `condition_aggregates.csv` for conflict/density/distance/speed/role breakdowns.
A second table should show the cost sweep for net reward and collision rate. The
`bits_vs_performance.png` plot makes matched-budget comparisons explicit.

