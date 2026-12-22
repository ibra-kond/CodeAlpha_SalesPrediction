import pandas as pd
import pytest

from sales_prediction.config import CHANNELS
from sales_prediction.optimizer import BudgetError, check_request, optimise

DOMAIN = {"TV": (0.0, 300.0), "Radio": (0.0, 50.0), "Newspaper": (0.0, 100.0)}


def concave(X: pd.DataFrame):
    """Known optimum: marginal returns are equal between channels."""
    return 3 * X["TV"] ** 0.5 + 2 * X["Radio"] ** 0.5 + 1 * X["Newspaper"] ** 0.5


@pytest.mark.parametrize("total", [0.0, 5.0, 137.3, 449.9, 450.0])
def test_total_and_limits_are_respected(total):
    best = optimise(lambda X: concave(X).to_numpy(), total, DOMAIN)
    assert sum(best.values()) == pytest.approx(total, abs=1e-6)
    for channel in CHANNELS:
        low, high = DOMAIN[channel]
        assert low - 1e-6 <= best[channel] <= high + 1e-6


def test_known_optimum_is_found():
    # Without active limits, budgets are proportional to the squared weights: 9, 4, 1.
    best = optimise(lambda X: concave(X).to_numpy(), 140, DOMAIN | {"Radio": (0.0, 300.0)})
    assert best["TV"] == pytest.approx(90, abs=0.5)
    assert best["Radio"] == pytest.approx(40, abs=0.5)
    assert best["Newspaper"] == pytest.approx(10, abs=0.5)


def test_tight_limits_are_respected():
    limits = {"TV": (100.0, 100.0), "Radio": (10.0, 12.0), "Newspaper": (5.0, 5.0)}
    best = optimise(lambda X: concave(X).to_numpy(), 116, limits)
    assert best == pytest.approx({"TV": 100, "Radio": 11, "Newspaper": 5})


@pytest.mark.parametrize(
    ("total", "limits", "word"),
    [
        (500, DOMAIN, "total budget"),
        (100, DOMAIN | {"TV": (50.0, 20.0)}, "above the maximum"),
        (100, DOMAIN | {"TV": (0.0, 900.0)}, "observed range"),
        (10, DOMAIN | {"TV": (50.0, 100.0)}, "total budget"),
    ],
)
def test_impossible_requests_are_refused(total, limits, word):
    with pytest.raises(BudgetError, match=word):
        check_request(total, limits, DOMAIN)


def test_real_model_never_recommends_less_than_the_current_forecast():
    from sales_prediction.predict import Predictor

    predictor = Predictor.load()
    current = {"TV": 150.0, "Radio": 20.0, "Newspaper": 25.0}
    plan = predictor.optimise_budget(current)
    assert sum(plan.recommended.values()) == pytest.approx(195)
    assert plan.gain >= 0
    assert plan.gain_low <= plan.gain_high
    for channel, (low, high) in predictor.ranges.items():
        assert low - 1e-6 <= plan.recommended[channel] <= high + 1e-6
