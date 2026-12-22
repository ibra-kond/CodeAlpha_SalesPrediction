import json

import pytest
from fastapi.testclient import TestClient

from sales_prediction.api import app

BODY = {"tv": 150, "radio": 20, "newspaper": 25}


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "true")
    monkeypatch.delenv("API_KEY", raising=False)
    return path


@pytest.fixture
def client(log_file):
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["test_metrics"]["mae"] > 0
    assert set(body["validity_domain"]) == {"TV", "Radio", "Newspaper"}


def test_predict_and_log(client, log_file):
    body = client.post("/predict", json=BODY).json()
    assert body["lower"] < body["estimate"] < body["upper"]
    assert body["unit"] == "thousand units"
    assert json.loads(log_file.read_text())["TV"] == 150


def test_log_can_be_disabled(client, log_file, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "false")
    assert client.post("/predict", json=BODY).status_code == 200
    assert not log_file.exists()


@pytest.mark.parametrize("change", [{"tv": -1}, {"radio": "loud"}, {"web": 3}, {"tv": None}])
def test_invalid_input_is_422(client, change):
    response = client.post("/predict", json=BODY | change)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_out_of_domain_is_accepted_with_warning(client):
    response = client.post("/predict", json=BODY | {"tv": 900})
    assert response.status_code == 200
    assert "extrapolation" in response.json()["warnings"][0]


def test_optimize_respects_budget_and_limits(client):
    request = {"current": BODY, "total_budget": 180, "limits": {"radio": {"min": 10, "max": 30}}}
    response = client.post("/optimize", json=request)
    assert response.status_code == 200
    body = response.json()
    assert sum(body["recommended"].values()) == pytest.approx(180)
    assert 10 - 1e-6 <= body["recommended"]["Radio"] <= 30 + 1e-6
    assert "A/B test" in body["note"]


@pytest.mark.parametrize(
    "change",
    [{"total_budget": 5000}, {"limits": {"tv": {"min": 200, "max": 100}}}, {"current": {"tv": 1}}],
)
def test_impossible_optimization_is_422(client, change):
    response = client.post("/optimize", json={"current": BODY} | change)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only-key")
    assert client.post("/predict", json=BODY).status_code == 401
    assert client.post("/optimize", json={"current": BODY}).status_code == 401
    ok = client.post("/predict", json=BODY, headers={"X-API-Key": "test-only-key"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200


def test_missing_model_is_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 503
        assert test_client.post("/predict", json=BODY).status_code == 503
