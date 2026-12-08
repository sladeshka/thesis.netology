"""
Тесты дедупликации карточек.

В каталоге есть несколько карточек на один физический товар.
Без учёта этого Precision@K занижен, а в выдаче дублируются модели.
"""

import json

import pytest

from src.cleaning import build_profiles_df, merge_profiles_df, prepare_core_df
from src.duplicates import (
    build_card_signature,
    build_duplicate_report,
    build_group_map,
    build_signature_series,
    deduplicate_ranking,
    group_aware_hit_rate_at_k,
    resolve_column,
)
from src.features import (
    BINARY_FIELDS,
    CATEGORICAL_FIELDS,
    CORE_NUMERIC_FIELDS,
    build_feature_df,
)


@pytest.fixture(scope="module")
def mini_feature_df(tiny_catalog_path):
    """Мини-матрица признаков, общая для всех тестов модуля."""
    from src.config import CONFIG

    records = json.loads(tiny_catalog_path.read_text(encoding="utf-8"))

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


def test_resolve_column_prefers_clean_name():
    """Если есть и field, и raw_field — приоритет у field."""
    import pandas as pd

    df = pd.DataFrame({"area_m2": [1.0], "raw_area_m2": [2.0]})

    assert resolve_column(df, "area_m2") == "area_m2"


def test_resolve_column_falls_back_to_raw_prefix():
    """Ноутбук 01 работает на raw_-колонках — их надо находить."""
    import pandas as pd

    df = pd.DataFrame({"raw_area_m2": [2.0]})

    assert resolve_column(df, "area_m2") == "raw_area_m2"


def test_resolve_column_returns_none_if_absent():
    """Отсутствие поля — нормальная ситуация, а не ошибка."""
    import pandas as pd

    df = pd.DataFrame({"id": ["x"]})

    assert resolve_column(df, "area_m2") is None


def test_signature_supports_raw_prefix():
    """
    Подпись должна работать и с raw_-префиксом (ноутбук 01),
    и с чистыми именами (ноутбуки 02-03).
    """
    import pandas as pd

    row_raw = pd.Series(
        {
            "normalized_name": "сплит система alpha 09",
            "raw_cooling_power_kw": "2.6",
            "raw_area_m2": "25",
            "raw_noise_indoor_db": "24",
        }
    )

    row_clean = pd.Series(
        {
            "normalized_name": "сплит система alpha 09",
            "cooling_power_kw": 2.6,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    assert build_card_signature(row_raw) == build_card_signature(row_clean)


def test_signature_tolerates_missing_columns():
    """Если параметра нет вовсе — подпись всё равно должна строиться."""
    import pandas as pd

    row = pd.Series({"normalized_name": "сплит система alpha 09"})

    signature = build_card_signature(row)

    assert signature.startswith("сплит система alpha 09")
    assert "na|na|na" in signature


def test_identical_products_land_in_one_group():
    """Две карточки одной модели должны попасть в одну группу."""
    import pandas as pd

    row_a = pd.Series(
        {
            "normalized_name": "сплит система alpha 09",
            "cooling_power_kw": 2.6,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    row_b = pd.Series(
        {
            "normalized_name": "сплит система alpha 09",
            "cooling_power_kw": 2.604,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    assert build_card_signature(row_a) == build_card_signature(row_b)


def test_different_power_different_group():
    """Разная мощность — разная группа, даже при одинаковом названии."""
    import pandas as pd

    row_a = pd.Series(
        {
            "normalized_name": "alpha 09",
            "cooling_power_kw": 2.6,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    row_b = pd.Series(
        {
            "normalized_name": "alpha 09",
            "cooling_power_kw": 5.2,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    assert build_card_signature(row_a) != build_card_signature(row_b)


def test_bracket_suffix_does_not_split_group():
    """Приписка «(Белый)» в скобках не должна разделять группу."""
    import pandas as pd

    row_a = pd.Series(
        {
            "normalized_name": "сплит система alpha 09",
            "cooling_power_kw": 2.6,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    row_b = pd.Series(
        {
            "normalized_name": "сплит система alpha 09 (Белый)",
            "cooling_power_kw": 2.6,
            "area_m2": 25.0,
            "noise_indoor_db": 24.0,
        }
    )

    assert build_card_signature(row_a) == build_card_signature(row_b)


def test_group_map_covers_all_ids(mini_feature_df):
    group_map = build_group_map(mini_feature_df)

    assert set(group_map.keys()) == set(mini_feature_df["id"].astype(str))


def test_group_map_is_deterministic(mini_feature_df):
    """Один и тот же вход должен давать один и тот же результат."""
    first = build_group_map(mini_feature_df)
    second = build_group_map(mini_feature_df)

    assert first == second


def test_annotate_duplicates_preserves_row_order(mini_feature_df):
    """Порядок строк важен: id_to_pos строится по позиции в таблице."""
    from src.duplicates import annotate_duplicates

    annotated = annotate_duplicates(mini_feature_df)

    assert list(annotated["id"].astype(str)) == list(mini_feature_df["id"].astype(str))


def test_feature_df_contains_duplicate_columns(mini_feature_df):
    for column in DUPLICATE_COLUMNS:
        assert column in mini_feature_df.columns


def test_is_primary_card_has_exact_one_per_group(mini_feature_df):
    """В каждой группе ровно один основной карточкой."""
    grouped = mini_feature_df.groupby("duplicate_group_id")["is_primary_card"].sum()

    assert (grouped == 1).all()


def test_group_size_matches_actual_group_counts(mini_feature_df):
    actual_sizes = mini_feature_df["duplicate_group_id"].value_counts()

    for group_id, expected_size in actual_sizes.items():
        actual_size = int(
            mini_feature_df.loc[
                mini_feature_df["duplicate_group_id"] == group_id,
                "duplicate_group_size",
            ].iloc[0]
        )

        assert actual_size == expected_size


def test_deduplicate_ranking_keeps_one_per_group():
    group_map = {"a1": "g1", "a2": "g1", "a3": "g2", "a4": "g3"}

    result = deduplicate_ranking(
        predicted_ids=["a1", "a2", "a3", "a4"],
        group_map=group_map,
        k=5,
    )

    assert result == ["a1", "a3", "a4"]


def test_deduplicate_ranking_respects_k():
    group_map = {"a1": "g1", "a2": "g2", "a3": "g3"}

    result = deduplicate_ranking(["a1", "a2", "a3"], group_map, k=2)

    assert len(result) == 2


def test_group_aware_hit_rate_detects_group_hit():
    """
    Истинный аналог a2, в выдаче a1 — это одна группа.
    На уровне карточек попадания нет, на уровне групп есть.
    """
    group_map = {"a1": "g1", "a2": "g1"}

    hit = group_aware_hit_rate_at_k(
        true_ids=["a2"],
        predicted_ids=["a1"],
        group_map=group_map,
        k=1,
    )

    assert hit == 1.0


def test_group_aware_hit_rate_returns_zero_for_miss():
    group_map = {"a1": "g1", "a2": "g2"}

    hit = group_aware_hit_rate_at_k(
        true_ids=["a2"],
        predicted_ids=["a1"],
        group_map=group_map,
        k=1,
    )

    assert hit == 0.0


def test_duplicate_report_shape(mini_feature_df):
    report = build_duplicate_report(mini_feature_df)

    assert report["n_cards"] == len(mini_feature_df)
    assert report["n_groups"] <= report["n_cards"]
    assert 0.0 <= report["dup_share"] <= 1.0
    assert isinstance(report["group_size_distribution"], dict)


def test_signature_series_length_matches_df(mini_feature_df):
    signatures = build_signature_series(mini_feature_df)

    assert len(signatures) == len(mini_feature_df)
