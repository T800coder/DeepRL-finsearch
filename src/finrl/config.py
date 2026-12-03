"""Runtime paths and configuration for FinSearch Deep RL Trading v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` until a directory containing `pyproject.toml` is found."""
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repository root (no pyproject.toml found).")


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical project paths anchored at the repository root."""

    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_curated(self) -> Path:
        return self.root / "data" / "curated"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"

    @property
    def tests_dir(self) -> Path:
        return self.root / "tests"


def load_paths(root: Path | None = None) -> ProjectPaths:
    """Resolve and return immutable project paths."""
    repo = root.resolve() if root is not None else find_repo_root()
    return ProjectPaths(root=repo)
