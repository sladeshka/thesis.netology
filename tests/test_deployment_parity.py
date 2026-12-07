"""
Тест проверяет, что API и ноутбук отчёта используют ОДИН И ТОТ ЖЕ пайплайн.
"""

import pytest

from src.pipeline import build_manifest, build_service, load_manifest


@pytest.fixture()
def manifest_path(configured_paths):
    percent_map = {
        "area_m2": 13.0,
        "cooling_power_kw": 14.0,
        "heating_power_kw": 14.0,
        "noise_indoor_db": 20.0,
        "min_operating_temp_c": 30.0,
    }

    manifest = build_manifest(
        config=__import__("src.config", fromlist=["CONFIG"]).CONFIG,
        policy_name="test_policy",
        percent_map=percent_map,
        split_fingerprint="test_split",
        output_path=configured_paths["models"] / "final_pipeline_manifest.json",
    )
    return configured_paths["models"] / "final_pipeline_manifest.json"


def test_service_uses_manifest_tolerances(manifest_path, tiny_catalog_path):
    service = build_service(
        manifest_path=manifest_path,
        data_path=tiny_catalog_path,
        strict=True,
    )

    assert service.get_tolerances()["noise_indoor_db"] == 20.0
    assert service.final_policy_name == "test_policy"


def test_service_fails_without_manifest(configured_paths, tiny_catalog_path):
    with pytest.raises(FileNotFoundError):
        build_service(
            manifest_path=configured_paths["models"] / "не_существует.json",
            strict=True,
        )


def test_service_and_recommender_give_same_ranking(manifest_path, tiny_catalog_path):
    service = build_service(manifest_path=manifest_path, data_path=tiny_catalog_path)

    query_id = service.feature_df["id"].iloc[0]

    via_service = service.get_analogs_by_id(query_id, k=5, include_details=False)
    via_recommender = service.recommender.get_analogs_by_id(str(query_id), k=5)

    assert [x["id"] for x in via_service["results"]] == \
           [x["id"] for x in via_recommender]
