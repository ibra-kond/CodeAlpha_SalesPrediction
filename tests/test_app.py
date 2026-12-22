from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "false")
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_starts_in_english_with_three_tabs(app):
    assert not app.exception
    assert app.title[0].value == "Sales forecast and advertising budget"
    assert [t.label for t in app.tabs] == ["Prediction", "Batch CSV", "Model & limits"]


def test_language_change_keeps_the_budget(app):
    app.number_input(key="budget_Radio").set_value(200.0).run()
    assert "training range" in app.warning[0].value
    app.sidebar.radio[0].set_value("Français").run()
    assert not app.exception
    assert app.title[0].value.startswith("Prévision des ventes")
    assert app.number_input(key="budget_Radio").value == 200
    assert "domaine d'entraînement" in app.warning[0].value


def test_forecast_and_total_follow_the_budget(app):
    before = app.metric[0].value
    app.number_input(key="budget_TV").set_value(250.0).run()
    assert app.metric[0].value != before
    assert app.number_input(key="total").value == 295


def test_impossible_total_shows_an_error(app):
    app.number_input(key="total").set_value(5000.0).run()
    assert not app.exception
    assert "total budget" in app.error[0].value
