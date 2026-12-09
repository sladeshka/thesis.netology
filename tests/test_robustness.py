"""
Тест воспроизводимости робастных экспериментов.
"""

import numpy as np
import pandas as pd

from src.robustness import make_perturbed_df, stable_scenario_seed


def test_seed_is_deterministic():
    a = stable_scenario_seed(42, "symmetric_noise", 0.10)
    b = stable_scenario_seed(42, "symmetric_noise", 0.10)

    assert a == b


def test_seed_differs_by_mode():
    a = stable_scenario_seed(42, "positive_noise", 0.10)
    b = stable_scenario_seed(42, "negative_noise", 0.10)

    assert a != b


def test_seed_differs_by_intensity():
    a = stable_scenario_seed(42, "positive_noise", 0.05)
    b = stable_scenario_seed(42, "positive_noise", 0.20)

    assert a != b


def test_perturbation_is_reproducible():
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "area_m2": [20.0, 30.0, 40.0, 50.0],
            "cooling_power_kw": [2.0, 3.0, 4.0, 5.0],
            "heating_power_kw": [2.0, 3.0, 4.0, 5.0],
            "noise_indoor_db": [20.0, 25.0, 30.0, 35.0],
            "min_operating_temp_c": [-15.0, -20.0, -25.0, -30.0],
        }
    )

    first = make_perturbed_df(df, mode="symmetric_noise", intensity=0.10, random_state=7)
    second = make_perturbed_df(df, mode="symmetric_noise", intensity=0.10, random_state=7)

    pd.testing.assert_frame_equal(first, second)


def test_baseline_returns_copy_unchanged():
    df = pd.DataFrame({"id": ["a"], "area_m2": [20.0]})
    out = make_perturbed_df(df, mode="baseline")
    pd.testing.assert_frame_equal(out, df)


def test_missing_noise_actually_drops_values():
    df = pd.DataFrame(
        {
            "id": [f"x{i}" for i in range(100)],
            "area_m2": np.arange(100, dtype=float),
        }
    )

    out = make_perturbed_df(df, mode="missing_noise", intensity=0.5, random_state=1)

    assert int(out["area_m2"].isna().sum()) == 50

def test_outliers_intensity_matches_share_of_mutated_rows():
    df = pd.DataFrame(
        {
            "id": [f"x{i}" for i in range(1000)],
            "cooling_power_kw": np.full(1000, 3.0),
        }
    )

    out = make_perturbed_df(df, mode="outliers", intensity=0.20, random_state=1)
    changed = int((out["cooling_power_kw"] != df["cooling_power_kw"]).sum())
    touched = changed + int(out["cooling_power_kw"].isna().sum())

    assert abs(touched - 200) <= 20
