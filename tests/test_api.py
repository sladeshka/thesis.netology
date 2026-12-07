"""Дымовые тесты REST API: проверяем контракты эндпоинтов"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def api_client(configured_paths, tiny_catalog_path, monkeypatch):
    from src import api as api_module
    from src.api import app
    from src.config import CONFIG
    from src.pipeline import build_manifest, build_service

    manifest_path = configured_paths["models"] / "final_pipeline_manifest.json"

    build_manifest(
        config=CONFIG,
        policy_name="test_policy",
        percent_map={
            "area_m2": 13.0,
            "cooling_power_kw": 13.0,
            "heating_power_kw": 13.0,
            "noise_indoor_db": 20.0,
            "min_operating_temp_c": 30.0,
        },
        split_fingerprint="test_split",
        output_path=manifest_path,
    )

    service = build_service(
        manifest_path=manifest_path,
        data_path=tiny_catalog_path,
        strict=True,
        enable_source_quality_validation=False,
    )

    monkeypatch.setattr(api_module, "service", service)
    monkeypatch.setattr(api_module, "system_ready", True)

    client = TestClient(app)

    yield client

    # Возвращаем состояние как было
    monkeypatch.setattr(api_module, "service", None)
    monkeypatch.setattr(api_module, "system_ready", False)


def test_health_ok(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200
    body = response.json()

    assert body["ready"] is True
    assert body["catalog_size"] == 12


def test_predict_by_id_returns_contract(api_client):
    payload = {"product_id": "p001", "k": 3, "min_score": 0.0, "include_details": True}

    response = api_client.post("/predict_by_id", json=payload)

    assert response.status_code == 200
    body = response.json()

    assert body["query_id"] == "p001"
    assert body["query_type"] == "id"
    assert len(body["results"]) <= 3

    first = body["results"][0]
    for field in ("id", "name", "score", "confidence", "text_similarity"):
        assert field in first


def test_predict_unknown_query_returns_empty(api_client):
    response = api_client.post("/predict", json={"query": "такого товара точно нет", "k": 5})

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_predict_by_id_unknown_id_404(api_client):
    response = api_client.post("/predict_by_id", json={"product_id": "nope", "k": 5})

    assert response.status_code == 404
