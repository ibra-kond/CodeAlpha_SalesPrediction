"""Tests on the model stored in the repository."""

import math
import shutil

import pandas as pd
import pytest

from sales_prediction.config import CHANNELS, model_dir
from sales_prediction.data import SchemaError
from sales_prediction.predict import ModelUnavailableError, Predictor


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor.load()


def test_prediction_is_finite_and_ordered(predictor, valid_record):
    result = predictor.predict_one(valid_record)
    assert all(math.isfinite(v) for v in (result.lower, result.estimate, result.upper))
    assert 0 <= result.lower < result.estimate < result.upper
    assert result.warnings == []


def test_invalid_value_is_refused(predictor, valid_record):
    with pytest.raises(SchemaError, match="TV"):
        predictor.predict_one(valid_record | {"TV": "a lot"})


def test_out_of_domain_value_gives_a_warning(predictor, valid_record):
    result = predictor.predict_one(valid_record | {"Radio": 200})
    assert any("outside the training range" in w for w in result.warnings)


def test_unusual_combination_gives_a_warning(predictor):
    corner = {c: predictor.ranges[c][i] for c, i in zip(CHANNELS, (1, 0, 1), strict=True)}
    assert "similar combination" in predictor.predict_one(corner).warnings[0]


def test_table_reports_errors_by_row(predictor, valid_record):
    table = pd.DataFrame([valid_record, valid_record | {"TV": "x"}])
    out = predictor.predict_table(table)
    assert out.loc[0, "error"] == "" and out.loc[0, "estimate"] > 0
    assert "TV" in out.loc[1, "error"] and math.isnan(out.loc[1, "estimate"])


def test_explanation_goes_in_the_expected_direction(predictor, valid_record):
    effects = {f.channel: f.effect for f in predictor.explain(valid_record | {"TV": 10})}
    assert effects["TV"] < 0


def test_response_curves_stay_in_the_observed_range(predictor):
    curves = predictor.response_curves()
    for channel, (low, high) in predictor.ranges.items():
        part = curves[curves["channel"] == channel]
        assert part["budget"].min() == low and part["budget"].max() == high
        assert (part["low"] <= part["high"]).all()


def test_missing_or_altered_model_is_refused(tmp_path):
    with pytest.raises(ModelUnavailableError, match="No trained model"):
        Predictor.load(tmp_path)
    for name in ("model.joblib", "metadata.json"):
        shutil.copy(model_dir() / name, tmp_path / name)
    with (tmp_path / "model.joblib").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ModelUnavailableError, match="does not match"):
        Predictor.load(tmp_path)
