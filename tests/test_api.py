from fastapi.testclient import TestClient

from src.api.main import app

VALID_PAYLOAD = {
    "state": "LA",
    "business_stars": 4.5,
    "stars": 5,
    "useful": 3,
    "is_open": 1,
    "date": "2018-06-15",
    "text": "Amazing food and great service, highly recommend this place!",
}


def test_health(api_env):
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["rows_count"] == 60
    assert data["model_version"] == "test-v1.0"


def test_group_stats(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/LA/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["group"] == "LA"
    assert data["count"] == 20
    assert "target_median" in data
    assert "target_mean" in data
    assert "missing_share" in data


def test_group_unknown(api_env):
    with TestClient(app) as client:
        response = client.get("/groups/UNKNOWN_STATE/stats")
    assert response.status_code == 404


def test_top_limit(api_env):
    with TestClient(app) as client:
        response = client.get("/features/top?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5
    assert "feature" in data[0] and "importance" in data[0]


def test_predict_ok(api_env):
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["prediction"], float)
    assert data["model_version"] == "test-v1.0"


def test_predict_invalid(api_env):
    with TestClient(app) as client:
        bad_payload = {**VALID_PAYLOAD, "useful": -5}
        response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_no_model(api_env, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.joblib"))
    with TestClient(app) as client:
        health_resp = client.get("/health")
        pred_resp = client.post("/predict", json=VALID_PAYLOAD)
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is False
    assert pred_resp.status_code == 503
