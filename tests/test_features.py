import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from sales_prediction.config import CHANNELS, Settings
from sales_prediction.data import load_training_data
from sales_prediction.evaluate import ols_diagnostics, vif
from sales_prediction.features import MediaFeatures, candidates, total_budget


def test_interaction_and_curve():
    X = pd.DataFrame({"TV": [4.0], "Radio": [9.0], "Newspaper": [0.0]})
    assert MediaFeatures("none", True).fit_transform(X).loc[0, "TV_x_Radio"] == 36
    curved = MediaFeatures("sqrt", True).fit_transform(X)
    assert curved.loc[0, "sqrt_TV"] == 2
    assert curved.loc[0, "sqrt_TV_x_Radio"] == 6
    assert total_budget(X).loc[0, "total"] == 13


@pytest.mark.parametrize("name", list(candidates(Settings.fast())))
def test_every_candidate_gives_finite_values(name, artificial_csv):
    frame = load_training_data(artificial_csv).frame
    model = clone(candidates(Settings.fast())[name])
    model.fit(frame[list(CHANNELS)], frame["Sales"].to_numpy())
    zero = pd.DataFrame([dict.fromkeys(CHANNELS, 0.0)])
    assert np.isfinite(model.predict(zero)).all()


def test_regression_diagnostics_recover_known_coefficients():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 2)), columns=["a", "b"])
    out = ols_diagnostics(X, 1 + 2 * X["a"] + rng.normal(0, 0.1, 300))
    a, b = out["coefficients"]["a"], out["coefficients"]["b"]
    assert a["low"] < 2 < a["high"]
    assert abs(b["value"]) < 0.05
    assert vif(X)["a"] == pytest.approx(1, abs=0.05)
