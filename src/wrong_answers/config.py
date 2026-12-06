"""Experiment configuration files and git provenance."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model import PROJECT_ROOT as PROJECT_ROOT
from .model import ModelSpec

DATA_CONFIG = PROJECT_ROOT / "configs" / "data.json"
RAW_SQUAD = PROJECT_ROOT / "data" / "raw" / "dev-v2.0.json"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class RunSpec:
    setup: str
    variant: str
    k: int | None = None  # number of retrieved passages, setup D only

    @property
    def name(self) -> str:
        return f"{self.setup}_{self.variant}" + (f"_k{self.k}" if self.k else "")


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelSpec
    runs: tuple[RunSpec, ...]
    raw: dict[str, Any]


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


def load_experiment(path: Path) -> ExperimentConfig:
    raw = load_json(path)
    runs = tuple(RunSpec(r["setup"], r["variant"], r.get("k")) for r in raw["runs"])
    for r in runs:
        if (r.setup == "D") != (r.k is not None):
            raise ValueError(f"k must be set for D and only D: {r}")
    return ExperimentConfig(model=ModelSpec(**raw["model"]), runs=runs, raw=raw)


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def git_tags_at_head() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "tag", "--points-at", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return out.split()
