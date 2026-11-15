"""Project-owned observation adapter for HighwayEnv."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from highway_env.envs.common.observation import ObservationType


class ProjectObservation(ObservationType):
    """Expose the project's structured local observation through HighwayEnv."""

    def __init__(self, env) -> None:
        super().__init__(env)
        self._space = env.project_observation_space()

    def space(self) -> spaces.Space:
        return self._space

    def observe(self) -> np.ndarray:
        return self.env.observe()
