from __future__ import annotations

import zlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import AnalogConfig
from src.retrieval import (
    AnalogRecommender,
    evaluate_business_quality_on_candidate_sets,
    evaluate_candidate_retrieval,
    evaluate_retrieval,
)
from src.scoring import BusinessContext


CORE_NUMERIC_COLS = [
    "area_m2",
    "cooling_power_kw",
    "heating_power_kw",
    "noise_indoor_db",
    "min_operating_temp_c",
]

POWER_COLS = [
    "cooling_power_kw",
    "heating_power_kw",
]


def stable_scenario_seed(
    base_seed: int,
    mode: str,
    intensity: float,
) -> int:
    """
    Детерминированный сид сценария.
    """
    mode_hash = zlib.crc32(mode.encode("utf-8")) % 10_000
    intensity_hash = int(round(float(intensity) * 1000))

    return int(base_seed) + int(mode_hash) + intensity_hash


def make_perturbed_df(
    df: pd.DataFrame,
    mode: str,
    intensity: float = 0.10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Возвращает копию DataFrame с возмущением.
    """
    rng = np.random.default_rng(random_state)
    perturbed = df.copy()

    numeric_cols = [col for col in CORE_NUMERIC_COLS if col in perturbed.columns]

    if mode == "baseline":
        return perturbed

    if mode in {"positive_noise", "negative_noise", "symmetric_noise"}:
        for col in numeric_cols:
            mask = perturbed[col].notna()
            n = int(mask.sum())

            if n == 0:
                continue

            if mode == "positive_noise":
                factors = 1.0 + rng.uniform(0.0, intensity, size=n)
            elif mode == "negative_noise":
                factors = 1.0 - rng.uniform(0.0, intensity, size=n)
            else:
                factors = 1.0 + rng.uniform(-intensity, intensity, size=n)

            perturbed.loc[mask, col] = perturbed.loc[mask, col].astype(float) * factors
            perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")

        return perturbed

    if mode == "missing_noise":
        for col in numeric_cols:
            mask = perturbed[col].notna()
            n_target = int(int(mask.sum()) * min(max(intensity, 0.0), 1.0))

            if n_target <= 0:
                continue

            candidates = perturbed.index[mask].to_numpy()
            chosen = rng.choice(candidates, size=n_target, replace=False)
            perturbed.loc[chosen, col] = np.nan

        return perturbed

    if mode == "unit_error":
        for col in POWER_COLS:
            if col not in perturbed.columns:
                continue

            mask = perturbed[col].notna()

            if not mask.any():
                continue

            values = perturbed.loc[mask, col].astype(float)
            n = len(values)
            split = max(1, int(n * min(max(intensity, 0.0), 1.0)))

            multiply_indices = rng.choice(values.index.to_numpy(), size=split, replace=False)
            divide_indices = rng.choice(values.index.to_numpy(), size=split, replace=False)

            perturbed.loc[multiply_indices, col] = values.loc[multiply_indices] * 1000.0
            perturbed.loc[divide_indices, col] = values.loc[divide_indices] / 1000.0

            perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")
            perturbed.loc[perturbed[col] <= 0, col] = np.nan
            perturbed.loc[perturbed[col] > 500, col] = np.nan

        return perturbed

    if mode == "outliers":
        for col in numeric_cols:
            mask = perturbed[col].notna()
            n = int(mask.sum())

            if n == 0:
                continue

            n_outlier = max(1, int(n * min(max(intensity, 0.0), 1.0) * 0.1))
            candidates = perturbed.index[mask].to_numpy()
            chosen = rng.choice(candidates, size=min(n_outlier, n), replace=False)

            values = perturbed.loc[chosen, col].astype(float)
            factor = rng.choice([5.0, 0.2], size=len(chosen))
            perturbed.loc[chosen, col] = values * factor

            perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")

        return perturbed

    raise ValueError(f"Unknown perturbation mode: {mode}")


def evaluate_robustness_retrieval(
    df: pd.DataFrame,
    ctx: BusinessContext,
    config: AnalogConfig,
    text_sim_matrix: np.ndarray,
    id_to_pos: Dict[str, int],
    ground_truth: Dict[str, set],
    modes: List[str],
    intensities: List[float],
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Оценивает устойчивость retrieval к шумам.
    """
    rows: List[Dict[str, Any]] = []

    for mode in modes:
        scenario_intensities = [0.0] if mode == "baseline" else list(intensities)

        for intensity in scenario_intensities:
            if mode == "baseline":
                p_df = df.copy()
            else:
                p_df = make_perturbed_df(
                    df=df,
                    mode=mode,
                    intensity=intensity,
                    random_state=stable_scenario_seed(
                        base_seed=random_state,
                        mode=mode,
                        intensity=intensity,
                    ),
                )

            rec = AnalogRecommender(
                df=p_df,
                ctx=ctx,
                config=config,
                text_sim_matrix=text_sim_matrix,
                id_to_pos=id_to_pos,
            )

            metrics = evaluate_retrieval(
                recommender=rec,
                ground_truth=ground_truth,
                k_list=config.K_LIST,
            )

            candidate_metrics = evaluate_candidate_retrieval(
                recommender=rec,
                ground_truth=ground_truth,
                max_candidates=config.CANDIDATES_PER_QUERY_MAX,
            )

            business_metrics = evaluate_business_quality_on_candidate_sets(
                recommender=rec,
                ground_truth=ground_truth,
                ctx=ctx,
                threshold=0.60,
                max_queries=100,
                max_candidates=100,
                random_state=random_state,
            )

            rows.append(
                {
                    "mode": mode,
                    "intensity": float(intensity),
                    "mrr": metrics["mrr"],
                    "hitrate@5": metrics["hitrate@5"],
                    "hitrate@10": metrics["hitrate@10"],
                    "precision@5": metrics["precision@5"],
                    "precision@10": metrics["precision@10"],
                    "true_analog_pair_coverage": candidate_metrics[
                        "true_analog_pair_coverage"
                    ],
                    "business_pass_rate_on_candidates": business_metrics[
                        "business_pass_rate_on_candidates"
                    ],
                    "critical_reject_rate_on_candidates": business_metrics[
                        "critical_reject_rate_on_candidates"
                    ],
                    "top1_pass_rate": business_metrics["top1_pass_rate"],
                }
            )

    robustness_df = pd.DataFrame(rows)

    baseline = robustness_df[robustness_df["mode"] == "baseline"]

    if not baseline.empty:
        baseline_mrr = float(baseline["mrr"].iloc[0])
        baseline_hitrate10 = float(baseline["hitrate@10"].iloc[0])
        baseline_coverage = float(baseline["true_analog_pair_coverage"].iloc[0])

        robustness_df["mrr_delta_vs_baseline"] = robustness_df["mrr"] - baseline_mrr
        robustness_df["hitrate10_delta_vs_baseline"] = (
            robustness_df["hitrate@10"] - baseline_hitrate10
        )
        robustness_df["coverage_delta_vs_baseline"] = (
            robustness_df["true_analog_pair_coverage"] - baseline_coverage
        )

    return robustness_df
