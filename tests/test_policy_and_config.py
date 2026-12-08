import pytest

from src.config import CONFIG
from src.scoring import build_business_context, parse_tolerance
from src.tolerance_calibration import build_config_with_recommended_tolerances


def test_parse_tolerance_handles_numberdecimal():
    assert parse_tolerance({"$numberDecimal": "15"}) == 15.0
    assert parse_tolerance("15") == 15.0
    assert parse_tolerance(None) is None


def test_policy_overrides_default_tolerances():
    percent_map = {
        "area_m2": 13.0,
        "cooling_power_kw": 14.0,
        "noise_indoor_db": 7.0,
    }

    config = build_config_with_recommended_tolerances(CONFIG, percent_map)
    ctx = build_business_context(config)
    assert ctx.field_to_tolerance["area_m2"] == 13.0
    assert ctx.field_to_tolerance["cooling_power_kw"] == 14.0
    assert ctx.field_to_tolerance["noise_indoor_db"] == 7.0
    assert ctx.field_to_tolerance["min_operating_temp_c"] == 30.0


def test_weights_are_normalized():
    config = build_config_with_recommended_tolerances(
        CONFIG, {"area_m2": 13.0, "noise_indoor_db": 7.0}
    )
    ctx = build_business_context(config)
    assert sum(ctx.weights.values()) == pytest.approx(1.0)
