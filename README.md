# Selective Vehicle-to-Vehicle Communication

Phase 0–3 implementation for the CS 272 reinforcement-learning final project.

The current prototype provides:

- a typed domain model for actions, messages, vehicle state, observations, and scenarios;
- validated, serializable environment configuration;
- a seedable controlled scenario generator;
- a minimal two-lane `HighwayEnv`-compatible environment;
- a smoke-test CLI; and
- unit and integration tests for the foundation and environment behavior.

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

The current implementation intentionally stops before partial-observation masking,
communication policies, learned world models, and RL training. Those components will be
added only after the controlled environment and scenario tests pass.

The physical environment uses structured kinematic observations and a small project-owned
driving action enum. HighwayEnv-specific action IDs are isolated inside the environment
adapter.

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

Open `notebooks/phase0_3_colab_setup.ipynb` in Colab. The notebook can clone this repository,
install the pinned HighwayEnv stack, run the tests, execute the smoke test, and collect small
seeded Phase 3 trajectories. It uses headless rendering settings and does not require a GPU.

For longer work, keep active code and temporary rollout files under `/content` and copy final
manifests, checkpoints, and results to Google Drive.
