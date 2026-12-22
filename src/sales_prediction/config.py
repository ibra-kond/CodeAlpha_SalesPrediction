"""Paths, seed and modelling parameters. Decisions here were fixed before looking at scores."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "Advertising.csv"
REPORTS_DIR = ROOT / "reports"

SEED = 42
CHANNELS = ("TV", "Radio", "Newspaper")
TARGET = "Sales"
UNIT = "thousand units"
BUDGET_UNIT = "thousand USD"
UNIT_NOTE = (
    "Assumed units: budgets in thousands of dollars, sales in thousands of units, one row per "
    "market. The Kaggle page gives no description."
)
CAUSAL_NOTE = (
    "These relations are associations, not proof of cause. Validate any recommendation with a "
    "geographic A/B test before moving a real budget."
)


def model_dir() -> Path:
    """Directory of the served model; overridable with MODEL_DIR."""
    return Path(os.environ.get("MODEL_DIR", ROOT / "models"))


@dataclass(frozen=True)
class Settings:
    """Training settings. `Settings.fast()` exists for the test-suite only."""

    seed: int = SEED
    test_size: float = 0.20
    cv_splits: int = 5
    cv_repeats: int = 5
    inner_splits: int = 3
    n_trees: int = 200
    conformal_splits: int = 10
    interval_level: float = 0.80
    bootstrap: int = 2000
    bootstrap_models: int = 200
    permutation_repeats: int = 5
    n_jobs: int = -1
    # A new model is promoted only if judged on at least this many rows unseen by both models.
    min_comparison_rows: int = 30

    @classmethod
    def fast(cls) -> Settings:
        return cls(
            cv_splits=3,
            cv_repeats=1,
            inner_splits=2,
            n_trees=10,
            conformal_splits=3,
            bootstrap=50,
            bootstrap_models=10,
            permutation_repeats=1,
            n_jobs=1,
            min_comparison_rows=5,
        )


# Success criteria, set before modelling.
MIN_GAIN_VS_DUMMY = 0.50  # test MAE at least 50 % lower than the median predictor
COVERAGE_TOLERANCE = 0.10  # observed coverage of the 80 % interval within +/- 10 points
