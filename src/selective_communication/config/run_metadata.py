"""Reproducibility and run-manifest helpers.

These utilities are intentionally lightweight so they can be used in Colab before
the later PyTorch world-model phases are added.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch when PyTorch is available."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _package_versions(package_names: tuple[str, ...]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in package_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Metadata saved beside every reproducible rollout or experiment."""

    phase: str
    seed: int
    config: dict[str, Any]
    created_at_utc: str
    python_version: str
    platform: str
    package_versions: dict[str, str]
    git_commit: str | None
    observation_shape: tuple[int, ...] | None = None
    action_names: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def create(
        cls,
        *,
        phase: str,
        seed: int,
        config: dict[str, Any],
        project_root: str | Path = ".",
        observation_shape: tuple[int, ...] | None = None,
        action_names: tuple[str, ...] = (),
        notes: str = "",
    ) -> RunManifest:
        """Create a manifest with environment and dependency metadata."""

        return cls(
            phase=phase,
            seed=seed,
            config=config,
            created_at_utc=datetime.now(UTC).isoformat(),
            python_version=sys.version,
            platform=platform.platform(),
            package_versions=_package_versions(
                ("numpy", "gymnasium", "highway-env", "pygame-ce", "torch")
            ),
            git_commit=_git_commit(Path(project_root).resolve()),
            observation_shape=observation_shape,
            action_names=action_names,
            notes=notes,
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping."""

        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Write the manifest to JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.to_mapping(), handle, indent=2, default=str)
            handle.write("\n")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> RunManifest:
        """Load a previously saved manifest."""

        with Path(path).open(encoding="utf-8") as handle:
            values = json.load(handle)
        if values.get("observation_shape") is not None:
            values["observation_shape"] = tuple(values["observation_shape"])
        values["action_names"] = tuple(values.get("action_names", ()))
        return cls(**values)
