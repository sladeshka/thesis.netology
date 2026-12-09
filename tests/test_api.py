"""
Дымовые тесты REST API.

Проверяем контракты эндпоинтов, а не бизнес-скоринг —
он уже покрыт в test_scoring.py.
"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def api_client(configured_paths, tiny_service, monkeypatch):
    from src import api as api_module
    from src.api import app

    monkeypatch.setattr(api_module, "service", tiny_service)
    monkeypatch.setattr(api_module, "system_ready", True)

    client = TestClient(app)

    yield client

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

    if body["results"]:
        first = body["results"][0]

        # Ключевые поля схемы, на которые опирается фронт и BI
        for field in ("id", "name", "score", "confidence", "text_similarity"):
            assert field in first


def test_predict_unknown_query_returns_empty(api_client):
    response = api_client.post(
        "/predict",
        json={"query": "такого товара точно нет", "k": 5},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_predict_by_id_unknown_id_404(api_client):
    response = api_client.post(
        "/predict_by_id",
        json={"product_id": "nope", "k": 5},
    )

    assert response.status_code == 404


def test_stats_exposes_policy(api_client):
    response = api_client.get("/stats")

    assert response.status_code == 200

    body = response.json()

    assert body["initialized"] is True
    assert body["final_policy_name"] == "test_policy"


def test_deduplicate_flag_accepted(api_client):
    payload = {"product_id": "p001", "k": 5, "deduplicate": True}

    response = api_client.post("/predict_by_id", json=payload)

    assert response.status_code == 200

def test_business_parameters_endpoint(api_client):
    response = api_client.get("/business-parameters")

    assert response.status_code == 200

    body = response.json()

    assert body["final_policy_name"] == "test_policy"
    assert body["applied_tolerances_percent"], "Допуски не применились"

    for spec in body["business_characteristics"]:
        assert spec["tolerance_applies"] == (spec["kind"] not in {
            "bool", "category_exact", "category_soft", "energy_class",
        })