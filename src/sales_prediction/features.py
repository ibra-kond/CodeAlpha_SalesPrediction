"""Feature engineering and candidate models. Everything learned from data is in a Pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from .config import CHANNELS, Settings

CURVES = {"none": lambda v: v, "sqrt": np.sqrt, "log": np.log1p}


class MediaFeatures(TransformerMixin, BaseEstimator):
    """Channel budgets with an optional diminishing-returns curve and a TV x Radio term.

    The curve applies to the three channels, the interaction multiplies the curved values.
    """

    def __init__(self, curve: str = "none", interaction: bool = False):
        self.curve = curve
        self.interaction = interaction

    def fit(self, X: pd.DataFrame, y=None) -> MediaFeatures:
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        curve = CURVES[self.curve]
        prefix = "" if self.curve == "none" else f"{self.curve}_"
        out = pd.DataFrame({f"{prefix}{c}": curve(X[c]) for c in CHANNELS}, index=X.index)
        if self.interaction:
            out[f"{prefix}TV_x_Radio"] = out[f"{prefix}TV"] * out[f"{prefix}Radio"]
        return out


def total_budget(X: pd.DataFrame) -> pd.DataFrame:
    """Single column: total spend, whatever the channel."""
    return X[list(CHANNELS)].sum(axis=1).to_frame("total")


def _linear(curve: str, interaction: bool) -> Pipeline:
    return Pipeline(
        [("features", MediaFeatures(curve, interaction)), ("model", LinearRegression())]
    )


def candidates(cfg: Settings) -> dict:
    """Candidate models ordered from the simplest to the most complex."""

    def tuned(model, grid: dict) -> Pipeline:
        inner = KFold(cfg.inner_splits, shuffle=True, random_state=cfg.seed)
        search = GridSearchCV(model, grid, cv=inner, scoring="neg_mean_absolute_error")
        return Pipeline([("features", MediaFeatures()), ("model", search)])

    forest = RandomForestRegressor(n_estimators=cfg.n_trees, random_state=cfg.seed)
    boosting = GradientBoostingRegressor(
        n_estimators=cfg.n_trees, subsample=0.8, random_state=cfg.seed
    )
    return {
        "dummy_median": DummyRegressor(strategy="median"),
        "total_budget_rule": Pipeline(
            [("total", FunctionTransformer(total_budget)), ("model", LinearRegression())]
        ),
        "linear": _linear("none", False),
        "sqrt": _linear("sqrt", False),
        "log": _linear("log", False),
        "linear_interaction": _linear("none", True),
        "sqrt_interaction": _linear("sqrt", True),
        "log_interaction": _linear("log", True),
        "ridge_quadratic": Pipeline(
            [
                ("features", MediaFeatures()),
                ("scale", StandardScaler()),
                ("polynomial", PolynomialFeatures(2, include_bias=False)),
                ("rescale", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 3, 13))),
            ]
        ),
        "random_forest": tuned(forest, {"min_samples_leaf": [1, 3, 5]}),
        "gradient_boosting": tuned(boosting, {"max_depth": [2, 3], "learning_rate": [0.05, 0.1]}),
    }
