"""Run a tiny end-to-end environment smoke test."""

import argparse

from selective_communication.environment.lane_change_env import LaneChangeEnv


def run_smoke_test(steps: int = 5, seed: int = 7) -> int:
    """Reset and step the environment several times."""

    env = LaneChangeEnv()
    try:
        observation, info = env.reset(seed=seed)
        print(f"reset: shape={observation.shape} target_lane={info['target_lane_index']}")
        for step_index in range(steps):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            print(
                f"step={step_index + 1} action={info['action'].name} "
                f"reward={reward:.3f} terminated={terminated} truncated={truncated}"
            )
            if terminated or truncated:
                break
    finally:
        env.close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    raise SystemExit(run_smoke_test(steps=args.steps, seed=args.seed))


if __name__ == "__main__":
    main()
