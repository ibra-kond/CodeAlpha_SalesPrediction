"""Shared fixtures. ARTIFICIAL data: used only to test the code, never to publish a result."""

import numpy as np
import pandas as pd
import pytest

from sales_prediction import train
from sales_prediction.config import Settings


@pytest.fixture
def valid_record() -> dict:
    return {"TV": 150.0, "Radio": 20.0, "Newspaper": 25.0}


def make_artificial_markets(rows: int = 120, seed: int = 0) -> pd.DataFrame:
    """Artificial markets following the documented schema."""
    rng = np.random.default_rng(seed)
    tv, radio = rng.uniform(1, 290, rows).round(1), rng.uniform(0, 49, rows).round(1)
    paper = rng.uniform(0, 100, rows).round(1)
    sales = 5 + 0.02 * tv + 0.03 * radio + 0.001 * tv * radio + rng.normal(0, 0.3, rows)
    return pd.DataFrame(
        {"TV": tv, "Radio": radio, "Newspaper": paper, "Sales": sales.clip(0.1).round(2)}
    )


@pytest.fixture(scope="session")
def artificial_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "artificial.csv"
    make_artificial_markets().to_csv(path)  # with an index column, like the source
    return path


@pytest.fixture(scope="session")
def trained(artificial_csv, tmp_path_factory):
    """Quick training on the artificial data."""
    out = tmp_path_factory.mktemp("trained")
    outcome = train.run(artificial_csv, out / "models", out / "reports", Settings.fast())
    return out, outcome
