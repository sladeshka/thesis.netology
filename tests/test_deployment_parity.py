"""
Тест проверяет, что API и ноутбуки используют ОДИН И ТОТ ЖЕ пайплайн:
допуски и веса берутся из манифеста, а не из дефолтного CONFIG.
"""

import pytest

from src.config import CONFIG
from src.pipeline import build_service


def test_service_uses_manifest_tolerances(tiny_manifest_path, tiny_catalog_path):
    service = build_service(
        manifest_path=tiny_manifest_path,
        data_path=tiny_catalog_path,
        strict=True,
        enable_source_quality_validation=False,
    )

    assert service.get_tolerances()["noise_indoor_db"] == 20.0
    assert service.final_policy_name == "test_policy"


def test_service_fails_without_manifest(configured_paths, tiny_catalog_path):
    with pytest.raises(FileNotFoundError):
        build_service(
            manifest_path=configured_paths["models"] / "не_существует.json",
            data_path=tiny_catalog_path,
            strict=True,
        )


def test_service_and_recommender_give_same_ranking(
    tiny_manifest_path,
    tiny_catalog_path,
):
    service = build_service(
        manifest_path=tiny_manifest_path,
        data_path=tiny_catalog_path,
        strict=True,
        enable_source_quality_validation=False,
    )

    query_id = str(service.feature_df["id"].iloc[0])

    via_service = service.get_analogs_by_id(
        query_id,
        k=5,
        include_details=False,
        deduplicate=False,
    )

    via_recommender = service.recommender.get_analogs_by_id(
        query_id,
        k=5,
    )

    assert [x["id"] for x in via_service["results"]] == [x["id"] for x in via_recommender]
