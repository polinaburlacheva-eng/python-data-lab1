
from fastapi.testclient import TestClient

from src.api import config
from src.api.main import app


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["rows"] == 3


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/True/stats")

    assert response.status_code == 200
    result = response.json()
    assert result["count"] == 2
    assert result["mean"] == 15.0
    assert result["median"] == 15.0
    assert result["missing_fraction"] == 0.0


def test_group_not_found(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/Unknown/stats")

    assert response.status_code == 404


def test_top_features(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top?limit=2")

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_predict(api_env):
    data = {
        "discount": 10,
        "dlc_count": 1,
        "positive": 100,
        "negative": 10,
        "achievements": 5,
        "average_playtime_forever": 60.0
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert isinstance(response.json()["predicted_price"], float)


def test_predict_invalid(api_env):
    data = {
        "discount": -1,
        "dlc_count": 1,
        "positive": 100,
        "negative": 10,
        "achievements": 5,
        "average_playtime_forever": 60.0
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_without_model(api_env, monkeypatch):
    missing_model = config.MODEL_PATH.with_name("missing_model.joblib")
    monkeypatch.setattr(config, "MODEL_PATH", missing_model)

    data = {
        "discount": 10,
        "dlc_count": 1,
        "positive": 100,
        "negative": 10,
        "achievements": 5,
        "average_playtime_forever": 60.0
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=data)

    assert response.status_code == 503
