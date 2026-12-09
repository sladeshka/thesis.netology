from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional, Sequence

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
POWER_KW_MAX_AFTER_PERTURBATION = 60.0

ROBUSTNESS_MODES = [
    "baseline",
    "positive_noise",
    "negative_noise",
    "symmetric_noise",
    "missing_noise",
    "unit_error",
    "outliers",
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


def _clip_power_columns(perturbed: pd.DataFrame) -> None:
    """Обрезает мощности, ставя NaN вместо физически невозможных значений."""
    for col in POWER_COLS:
        if col not in perturbed.columns:
            continue

        perturbed.loc[perturbed[col] <= 0, col] = np.nan
        perturbed.loc[perturbed[col] > POWER_KW_MAX_AFTER_PERTURBATION, col] = np.nan
        perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")


def make_perturbed_df(
    df: pd.DataFrame,
    mode: str,
    intensity: float = 0.10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Копия DataFrame с возмущением.
    """
    if mode not in ROBUSTNESS_MODES:
        raise ValueError(
            f"Неизвестный сценарий возмущения: {mode}. "
            f"Доступно: {ROBUSTNESS_MODES}"
        )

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

            chosen = perturbed.index[mask].to_numpy()
            subset = rng.choice(chosen, size=int(round(n * intensity)), replace=False)

            if mode == "positive_noise":
                factors = 1.0 + rng.uniform(0.0, intensity, size=len(subset))
            elif mode == "negative_noise":
                factors = 1.0 - rng.uniform(0.0, intensity, size=len(subset))
            else:
                factors = 1.0 + rng.uniform(-intensity, intensity, size=len(subset))

            perturbed.loc[subset, col] = (
                perturbed.loc[subset, col].astype(float).to_numpy() * factors
            )

            perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")

        _clip_power_columns(perturbed)

        return perturbed

    if mode == "missing_noise":
        for col in numeric_cols:
            mask = perturbed[col].notna()
            n_target = int(mask.sum() * min(max(intensity, 0.0), 1.0))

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
            indices = values.index.to_numpy()
            split = int(len(values) * min(max(intensity, 0.0), 1.0))

            multiply_idx = rng.choice(indices, size=split, replace=False)
            divide_idx = rng.choice(indices, size=split, replace=False)

            perturbed.loc[multiply_idx, col] = values.loc[multiply_idx] * 1000.0
            perturbed.loc[divide_idx, col] = values.loc[divide_idx] / 1000.0

        _clip_power_columns(perturbed)

        return perturbed

    if mode == "outliers":
        for col in numeric_cols:
            mask = perturbed[col].notna()
            n = int(mask.sum())

            if n == 0:
                continue

            n_outlier = int(round(n * min(max(intensity, 0.0), 1.0)))

            if n_outlier <= 0:
                continue

            candidates = perturbed.index[mask].to_numpy()
            chosen = rng.choice(candidates, size=n_outlier, replace=False)

            values = perturbed.loc[chosen, col].astype(float)
            factors = rng.choice([5.0, 0.2], size=len(chosen))

            perturbed.loc[chosen, col] = values.to_numpy() * factors

            perturbed[col] = pd.to_numeric(perturbed[col], errors="coerce")

        _clip_power_columns(perturbed)

        return perturbed

    raise ValueError(f"Неизвестный сценарий возмущения: {mode}")


def evaluate_robustness_retrieval(
    df: pd.DataFrame,
    ctx: BusinessContext,
    config: AnalogConfig,
    text_sim_matrix: np.ndarray,
    id_to_pos: Dict[str, int],
    ground_truth: Dict[str, set],
    modes: Optional[Sequence[str]] = None,
    intensities: Sequence[float] = (0.05, 0.10, 0.20),
    business_max_queries: int = 100,
    business_max_candidates: int = 100,
    business_threshold: float = 0.60,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Оценивает устойчивость retrieval к возмущениям.
    """
    modes = list(modes or ROBUSTNESS_MODES)
    intensities = [float(x) for x in intensities]

    rows: List[Dict[str, Any]] = []

    for mode in modes:
        scenario_intensities = [0.0] if mode == "baseline" else intensities

        for intensity in scenario_intensities:
            if mode == "baseline":
                p_df = df.copy()
                used_seed = random_state
            else:
                used_seed = stable_scenario_seed(
                    base_seed=random_state,
                    mode=mode,
                    intensity=intensity,
                )

                p_df = make_perturbed_df(
                    df=df,
                    mode=mode,
                    intensity=intensity,
                    random_state=used_seed,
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
                threshold=business_threshold,
                max_queries=business_max_queries,
                max_candidates=business_max_candidates,
                random_state=random_state,
            )

            rows.append(
                {
                    "mode": mode,
                    "intensity": intensity,
                    "seed": int(used_seed),
                    "n_rows": int(len(p_df)),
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
                    "top1_by_score_pass_rate": business_metrics[
                        "top1_by_score_pass_rate"
                    ],
                }
            )

    robustness_df = pd.DataFrame(rows)

    baseline = robustness_df[robustness_df["mode"] == "baseline"]

    if not baseline.empty:
        robustness_df["mrr_delta_vs_baseline"] = (
            robustness_df["mrr"] - float(baseline["mrr"].iloc[0])
        )
        robustness_df["hitrate10_delta_vs_baseline"] = (
            robustness_df["hitrate@10"] - float(baseline["hitrate@10"].iloc[0])
        )
        robustness_df["coverage_delta_vs_baseline"] = (
            robustness_df["true_analog_pair_coverage"]
            - float(baseline["true_analog_pair_coverage"].iloc[0])
        )
    else:
        robustness_df["mrr_delta_vs_baseline"] = np.nan
        robustness_df["hitrate10_delta_vs_baseline"] = np.nan
        robustness_df["coverage_delta_vs_baseline"] = np.nan

    return robustness_df
