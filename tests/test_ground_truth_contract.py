"""
Тесты канонического целевого набора.

Замечание руководителя: в разных ноутбуках использовались разные ground truth.
Эти тесты фиксируют, что теперь способ один.
"""

import pytest

from src.cleaning import build_profiles_df, merge_profiles_df, prepare_core_df
from src.features import (
    BINARY_FIELDS,
    CATEGORICAL_FIELDS,
    CORE_NUMERIC_FIELDS,
    build_feature_df,
)
from src.ground_truth import build_canonical_dataset
from src.scoring import build_business_context


@pytest.fixture(scope="module")
def mini_feature_df(tiny_catalog_path):
    """Мини-матрица признаков, общая для всех тестов модуля."""
    from src.config import CONFIG

    records = __import__("json").loads(
        tiny_catalog_path.read_text(encoding="utf-8")
    )

    profiles = build_profiles_df(records)
    merged = merge_profiles_df(profiles)

    core = prepare_core_df(
        cleaned_profiles_df=merged,
        keywords=CONFIG.TARGET_CATEGORY_KEYWORDS,
        numeric_fields=CORE_NUMERIC_FIELDS,
        binary_fields=BINARY_FIELDS,
        categorical_fields=CATEGORICAL_FIELDS,
        include_brand_like=True,
    )

    return build_feature_df(core)


def test_contract_is_persisted(mini_feature_df, configured_paths):
    dataset = build_canonical_dataset(
        feature_df=mini_feature_df,
        artifacts_root=configured_paths,
        use_cache=False,
    )

    contract_path = configured_paths / "metrics" / "ground_truth_contract.json"

    assert contract_path.exists()

    import json

    contract = json.loads(contract_path.read_text(encoding="utf-8"))

    assert contract["gt_variant"] == "evaluable"
    assert contract["evaluable_queries"] == len(dataset.evaluable_ground_truth)
    assert "selected_mode" in contract


def test_variant_evaluable_is_default(mini_feature_df, configured_paths):
    dataset = build_canonical_dataset(
        feature_df=mini_feature_df,
        artifacts_root=configured_paths,
        use_cache=False,
    )

    # По умолчанию ground_truth == evaluable, а не полный Analogs
    assert dataset.ground_truth is dataset.evaluable_ground_truth


def test_variant_full_returns_full(mini_feature_df, configured_paths):
    dataset = build_canonical_dataset(
        feature_df=mini_feature_df,
        artifacts_root=configured_paths,
        variant="full",
        use_cache=False,
    )

    assert dataset.ground_truth is dataset.full_ground_truth
    assert len(dataset.full_ground_truth) >= len(dataset.evaluable_ground_truth)


def test_unknown_variant_raises(mini_feature_df, configured_paths):
    with pytest.raises(ValueError, match="Неизвестный variant"):
        build_canonical_dataset(
            feature_df=mini_feature_df,
            artifacts_root=configured_paths,
            variant="magic",
        )


def test_evaluable_is_subset_of_full(mini_feature_df, configured_paths):
    dataset = build_canonical_dataset(
        feature_df=mini_feature_df,
        artifacts_root=configured_paths,
        use_cache=False,
    )

    for qid, analogs in dataset.evaluable_ground_truth.items():
        assert qid in dataset.full_ground_truth
        assert analogs <= dataset.full_ground_truth[qid]
