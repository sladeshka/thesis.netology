"""Тесты базовой бизнес-оценки на синтетических парах."""

import pandas as pd
import pytest

from src.config import CONFIG
from src.scoring import business_pair_score, build_business_context


def _row(**kwargs):
    base = {
        "id": "x",
        "name": "тест",
        "area_m2": 35.0,
        "cooling_power_kw": 3.5,
        "heating_power_kw": 3.6,
        "noise_indoor_db": 30.0,
        "min_operating_temp_c": -15.0,
        "is_inverter": True,
        "has_wifi_module": None,
        "has_wifi_app_control": None,
        "color_inner_body": "Белый",
        "refrigerant": "R32",
        "energy_class": "A++",
    }
    base.update(kwargs)
    return pd.Series(base)


def test_identical_products_score_one():
    ctx = build_business_context(CONFIG)
    result = business_pair_score(_row(), _row(), ctx)

    assert result["score"] == pytest.approx(1.0)
    assert result["hard_fail"] is False


def test_missing_value_gives_neutral_component():
    ctx = build_business_context(CONFIG)
    result = business_pair_score(_row(), _row(noise_indoor_db=None), ctx)

    detail = result["component_details"]["noise_indoor_db"]
    assert detail["missing"] is True
    assert detail["component_score"] == pytest.approx(0.5)
    assert result["hard_fail"] is False


def test_critical_bool_mismatch_is_hard_fail():
    ctx = build_business_context(CONFIG)
    result = business_pair_score(_row(), _row(is_inverter=False), ctx)

    assert result["hard_fail"] is True
    assert "is_inverter" in result["hard_fail_fields"]


def test_small_numeric_difference_within_tolerance():
    ctx = build_business_context(CONFIG)
    result = business_pair_score(_row(), _row(cooling_power_kw=3.55), ctx)

    assert result["component_details"]["cooling_power_kw"]["component_score"] == pytest.approx(1.0)


def test_large_numeric_difference_low_score():
    ctx = build_business_context(CONFIG)
    result = business_pair_score(_row(), _row(cooling_power_kw=12.0), ctx)

    assert result["component_details"]["cooling_power_kw"]["component_score"] < 0.3


def test_confidence_reflects_coverage():
    ctx = build_business_context(CONFIG)

    full = business_pair_score(_row(), _row(), ctx)
    sparse = business_pair_score(
        _row(),
        _row(area_m2=None, cooling_power_kw=None, heating_power_kw=None,
             noise_indoor_db=None, min_operating_temp_c=None),
        ctx,
    )

    assert sparse["confidence"] < full["confidence"]
