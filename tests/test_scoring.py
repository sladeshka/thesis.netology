"""
Тесты базовой бизнес-оценки на синтетических парах.
"""

import pandas as pd
import pytest

from src.config import CONFIG
from src.scoring import build_business_context, business_pair_score

BASE_ROW = {
    "id": "x",
    "name": "тест",
    "area_m2": 35.0,
    "cooling_power_kw": 3.5,
    "heating_power_kw": 3.6,
    "noise_indoor_db": 30.0,
    "min_operating_temp_c": -15.0,
    "is_inverter": True,
    "color_inner_body": "Белый",
    "refrigerant": "R32",
    "energy_class": "A++",
    "has_wifi_module": True,
    "has_wifi_app_control": False,
}

BUSINESS_FIELDS = [spec["Field"] for spec in CONFIG.BUSINESS_CHARACTERISTICS]


def _ctx():
    """Бизнес-контекст на текущем CONFIG."""
    return build_business_context(CONFIG)


def _row(**kwargs) -> pd.Series:
    """Карточка со всеми сравниваемыми признаками."""
    return pd.Series({**BASE_ROW, **kwargs})


def _sparse_row(**kwargs) -> pd.Series:
    """Карточка с пропусками по всем Wi-Fi-признакам."""
    values = dict(BASE_ROW)

    for field in ("has_wifi_module", "has_wifi_app_control"):
        values[field] = None

    values.update(kwargs)

    return pd.Series(values)


def test_identical_full_products_score_one():
    """Идентичные полностью заполненные карточки дают score = 1.0."""
    result = business_pair_score(_row(), _row(), _ctx())

    assert result["score"] == pytest.approx(1.0)
    assert result["valid_score"] == pytest.approx(1.0)
    assert result["confidence"] == pytest.approx(1.0)
    assert result["hard_fail"] is False


def test_missing_fields_do_not_produce_hard_fail():
    """Пропуск не является несоответствием и не может вызвать hard_fail."""
    result = business_pair_score(_row(), _sparse_row(), _ctx())

    assert result["hard_fail"] is False
    assert result["missing_fields"]


def test_identical_sparse_products_keep_perfect_valid_score():
    """
    Идентичные карточки с пропусками:
    valid_score = 1.0, а score ниже 1.0, потому что пропуски получают нейтральную 0.5.
    """
    result = business_pair_score(_sparse_row(), _sparse_row(), _ctx())

    assert result["valid_score"] == pytest.approx(1.0)
    assert result["score"] < 1.0
    assert result["score"] > 0.0
    assert result["hard_fail"] is False


def test_missing_value_gives_neutral_component():
    """Отсутствующее значение даёт компоненту нейтральную оценку 0.5."""
    result = business_pair_score(_row(), _row(noise_indoor_db=None), _ctx())

    detail = result["component_details"]["noise_indoor_db"]

    assert detail["missing"] is True
    assert detail["component_score"] == pytest.approx(0.5)
    assert detail["hard_fail"] is False
    assert result["hard_fail"] is False


def test_valid_score_ignores_missing_fields():
    """valid_score считается только по действительно сравнимым признакам."""
    result = business_pair_score(_row(), _row(noise_indoor_db=None), _ctx())

    assert result["valid_score"] == pytest.approx(1.0)
    assert "noise_indoor_db" in result["missing_fields"]
    assert "noise_indoor_db" not in result["valid_fields"]


def test_critical_bool_mismatch_is_hard_fail():
    """Несовпадение по критическому булевому признаку — hard_fail."""
    result = business_pair_score(_row(), _row(is_inverter=False), _ctx())

    assert result["hard_fail"] is True
    assert "is_inverter" in result["hard_fail_fields"]


def test_non_critical_bool_mismatch_is_not_hard_fail():
    """Несовпадение по неважному признаку не должно ронять пару."""
    result = business_pair_score(_row(), _row(has_wifi_module=False), _ctx())

    assert result["hard_fail"] is False


def test_critical_category_mismatch_is_hard_fail():
    """Несовпадение цвета (важность 3) — hard_fail."""
    result = business_pair_score(_row(), _row(color_inner_body="Чёрный"), _ctx())

    assert result["hard_fail"] is True
    assert "color_inner_body" in result["hard_fail_fields"]


def test_small_numeric_difference_within_tolerance():
    """Отклонение внутри допуска даёт полную оценку компонента."""
    result = business_pair_score(_row(), _row(cooling_power_kw=3.52), _ctx())

    assert result["component_details"]["cooling_power_kw"]["component_score"] == pytest.approx(1.0)


def test_large_numeric_difference_low_score():
    """Большое отклонение по мощности резко снижает оценку."""
    result = business_pair_score(_row(), _row(cooling_power_kw=12.0), _ctx())

    assert result["component_details"]["cooling_power_kw"]["component_score"] < 0.3


def test_temperature_outside_tolerance_is_hard_fail():
    """
    Температура — единственный числовой признак с hard_fail.
    """
    result = business_pair_score(_row(), _row(min_operating_temp_c=-80.0), _ctx())

    assert result["hard_fail"] is True
    assert "min_operating_temp_c" in result["hard_fail_fields"]


def test_energy_class_better_candidate_is_not_penalised():
    """Кандидат с более высоким энергоклассом не штрафуется."""
    result = business_pair_score(_row(), _row(energy_class="A+++"), _ctx())

    assert result["component_details"]["energy_class"]["component_score"] == pytest.approx(1.0)


def test_confidence_reflects_coverage():
    """confidence — доля веса действительно сравнимых признаков."""
    full = business_pair_score(_row(), _row(), _ctx())

    sparse_kwargs = {
        "area_m2": None,
        "cooling_power_kw": None,
        "heating_power_kw": None,
        "noise_indoor_db": None,
        "min_operating_temp_c": None,
    }

    sparse = business_pair_score(_row(), _row(**sparse_kwargs), _ctx())

    assert sparse["confidence"] < full["confidence"]
    assert sparse["valid_field_count"] < full["valid_field_count"]


def test_core_valid_field_count_tracks_core_technical_fields():
    """core_valid_field_count считает только ключевые технические признаки."""
    full = business_pair_score(_row(), _row(), _ctx())

    without_core = business_pair_score(
        _row(),
        _row(area_m2=None, cooling_power_kw=None, heating_power_kw=None),
        _ctx(),
    )

    assert full["core_valid_field_count"] > without_core["core_valid_field_count"]


def test_component_details_cover_all_weighted_fields():
    """component_details содержит запись по каждому признаку бизнес-модели."""
    result = business_pair_score(_row(), _row(), _ctx())

    for field in BUSINESS_FIELDS:
        assert field in result["component_details"]


def test_zero_weight_fields_are_marked_skipped():
    """Признаки с нулевым весом помечаются skipped и не участвуют в сумме."""
    result = business_pair_score(_row(), _row(), _ctx())

    skipped = [
        field
        for field, detail in result["component_details"].items()
        if detail.get("skipped")
    ]

    for field in skipped:
        assert result["component_details"][field]["weight"] == pytest.approx(0.0)


def test_weights_sum_to_one():
    """Веса бизнес-признаков нормированы."""
    ctx = _ctx()

    assert sum(ctx.weights.values()) == pytest.approx(1.0)


def test_no_business_features_returns_neutral():
    """Пара без ни одного признака с весом отдаёт нейтральную оценку."""
    ctx = _ctx()

    empty_row = pd.Series({"id": "x", "name": "тест"})

    result = business_pair_score(empty_row, empty_row, ctx)

    assert result["score"] == pytest.approx(0.5)
    assert result["valid_field_count"] == 0
    assert result["core_valid_field_count"] == 0
