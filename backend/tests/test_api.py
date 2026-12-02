from __future__ import annotations

import time
from pathlib import Path

import pytest
from app.config import get_settings
from app.db.session import reset_db_globals
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_path = tmp_path / "test_quicksim.db"
    model_dir = tmp_path / "models"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:63999/0")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("USE_LOCAL_WORKER_FALLBACK", "true")

    get_settings.cache_clear()
    reset_db_globals()

    app = create_app()
    with TestClient(app) as tc:
        yield tc

    get_settings.cache_clear()
    reset_db_globals()


def test_health_ready_and_metrics(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["database"] == "ok"

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "quicksim_http_requests_total" in r_metrics.text

    r_cities = client.get("/api/v1/cities")
    assert r_cities.status_code == 200
    keys = {c["city_key"] for c in r_cities.json()}
    assert {"bengaluru", "chennai", "mumbai"}.issubset(keys)

    r_topo = client.get("/api/v1/topology?city=chennai")
    assert r_topo.status_code == 200
    topo_json = r_topo.json()
    assert topo_json["city_key"] == "chennai"
    assert len(topo_json["zones"]) == 16
    assert "lat" in topo_json["zones"][0] and "tier" in topo_json["zones"][0]


def test_simulation_rest_and_websocket_lifecycle(client: TestClient) -> None:
    create_resp = client.post(
        "/api/v1/simulations",
        json={
            "num_paths": 600,
            "rain_severity": 0.4,
            "surge_multiplier": 1.4,
            "rider_dropout": 0.1,
            "hour_of_day": 19,
            "sla_threshold_min": 15.0,
            "seed": 42,
        },
    )
    assert create_resp.status_code == 202
    run_id = create_resp.json()["id"]

    events = []
    with client.websocket_connect(f"/ws/simulations/{run_id}") as ws:
        for _ in range(25):
            msg = ws.receive_json()
            events.append(msg)
            if msg["status"] in ("completed", "failed"):
                break

    assert any(e["status"] == "completed" for e in events)

    # Fetch final persisted result via REST
    final_data = None
    for _ in range(10):
        res = client.get(f"/api/v1/simulations/{run_id}")
        assert res.status_code == 200
        final_data = res.json()
        if final_data["status"] == "completed":
            break
        time.sleep(0.05)

    assert final_data is not None
    assert final_data["status"] == "completed"
    assert len(final_data["zone_metrics"]) == 16
    assert final_data["city_eta_p90"] >= final_data["city_eta_p50"]


def test_ml_predict_metrics_and_optimize_endpoints(client: TestClient) -> None:
    pred_resp = client.post(
        "/api/v1/predict/sla",
        json={
            "city": "chennai",
            "rain_severity": 0.5,
            "surge_multiplier": 1.6,
            "rider_dropout": 0.1,
            "hour_of_day": 20,
            "sla_threshold_min": 15.0,
            "top_k_shap": 4,
        },
    )
    assert pred_resp.status_code == 200
    pred_json = pred_resp.json()
    assert len(pred_json["zones"]) == 16
    assert len(pred_json["zones"][0]["top_drivers"]) == 4

    metrics_resp = client.get("/api/v1/model/metrics")
    assert metrics_resp.status_code == 200
    assert "ece_after" in metrics_resp.json()

    opt_resp = client.post(
        "/api/v1/optimize/rebalance",
        json={
            "rain_severity": 0.6,
            "surge_multiplier": 1.7,
            "rider_dropout": 0.15,
            "hour_of_day": 20,
            "max_moves": 10,
        },
    )
    assert opt_resp.status_code == 200
    opt_json = opt_resp.json()
    assert opt_json["solver_status"] == "optimal"
    assert opt_json["total_riders_moved"] <= 10
    assert len(opt_json["zone_comparisons"]) == 16
