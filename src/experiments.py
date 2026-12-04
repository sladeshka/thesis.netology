"""
Экспериментальные функции:
- objective functions;
- grid search retrieval weights;
- expert sample.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.common import save_json
from src.config import AnalogConfig
from src.evaluation import evaluate_retrieval_bundle
from src.retrieval import AnalogRecommender
from src.scoring import BusinessContext


def calculate_product_objective(row: pd.Series) -> float:
    """
    Основной objective для выбора конфигурации retrieval.
    """
    return (
        0.35 * row["true_analog_pair_coverage"]
        + 0.30 * row["business_pass_rate_on_candidates"]
        + 0.15 * row["top1_pass_rate"]
        + 0.05 * row["candidate_recall"]
        + 0.10 * row["hitrate@10"]
        + 0.05 * row["mrr"]
        - 0.20 * row["critical_reject_rate_on_candidates"]
    )


def calculate_weak_label_objective(row: pd.Series) -> float:
    """
    Альтернативный objective, ориентированный на слабую разметку.
    """
    return (
        0.40 * row["mrr"]
        + 0.30 * row["hitrate@10"]
        + 0.20 * row["precision@10"]
        + 0.10 * row["true_analog_pair_coverage"]
        - 0.05 * row["critical_reject_rate_on_candidates"]
    )


def build_grid_config(
    base_config: AnalogConfig,
    text_weight: float,
    critical_penalty_weight: float,
    core_presence_weight: float = 0.10,
) -> AnalogConfig:
    """
    Строит конфиг для одной точки grid search.
    """
    business_weight = max(0.0, 1.0 - float(text_weight) - float(core_presence_weight))

    return replace(
        base_config,
        RETRIEVAL_TEXT_WEIGHT=float(text_weight),
        RETRIEVAL_CORE_PRESENCE_WEIGHT=float(core_presence_weight),
        RETRIEVAL_BUSINESS_WEIGHT=float(business_weight),
        RETRIEVAL_CRITICAL_PENALTY_WEIGHT=float(critical_penalty_weight),
    )


def run_retrieval_grid_search(
    feature_df: pd.DataFrame,
    ctx: BusinessContext,
    config: AnalogConfig,
    text_sim_matrix,
    id_to_pos: Dict[str, int],
    calibration_ground_truth: Dict[str, set],
    text_weight_grid: List[float],
    critical_penalty_grid: List[float],
    core_presence_weight: float = 0.10,
    max_candidates: int = 300,
    max_queries_business: int = 150,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Запускает grid search по:
    - text_weight;
    - critical_penalty_weight.
    """
    grid_rows: List[Dict[str, Any]] = []

    for text_weight, critical_penalty in itertools.product(
        text_weight_grid,
        critical_penalty_grid,
    ):
        grid_config = build_grid_config(
            base_config=config,
            text_weight=text_weight,
            critical_penalty_weight=critical_penalty,
            core_presence_weight=core_presence_weight,
        )

        recommender = AnalogRecommender(
            df=feature_df,
            ctx=ctx,
            config=grid_config,
            text_sim_matrix=text_sim_matrix,
            id_to_pos=id_to_pos,
        )

        bundle = evaluate_retrieval_bundle(
            recommender=recommender,
            ground_truth=calibration_ground_truth,
            k_list=config.K_LIST,
            max_candidates=max_candidates,
            max_queries_business=max_queries_business,
            random_state=random_state,
        )

        retrieval_metrics = bundle["retrieval_metrics"]
        candidate_metrics = bundle["candidate_metrics"]
        business_metrics = bundle["business_metrics"]

        grid_rows.append(
            {
                "text_weight": text_weight,
                "business_weight": grid_config.RETRIEVAL_BUSINESS_WEIGHT,
                "core_presence_weight": grid_config.RETRIEVAL_CORE_PRESENCE_WEIGHT,
                "critical_penalty_weight": critical_penalty,
                "mrr": retrieval_metrics["mrr"],
                "precision@1": retrieval_metrics["precision@1"],
                "precision@5": retrieval_metrics["precision@5"],
                "precision@10": retrieval_metrics["precision@10"],
                "recall@5": retrieval_metrics["recall@5"],
                "recall@10": retrieval_metrics["recall@10"],
                "hitrate@5": retrieval_metrics["hitrate@5"],
                "hitrate@10": retrieval_metrics["hitrate@10"],
                "candidate_recall": candidate_metrics["candidate_recall"],
                "true_analog_pair_coverage": candidate_metrics["true_analog_pair_coverage"],
                "business_pass_rate_on_candidates": business_metrics["business_pass_rate_on_candidates"],
                "critical_reject_rate_on_candidates": business_metrics["critical_reject_rate_on_candidates"],
                "average_candidate_score": business_metrics["average_candidate_score"],
                "top1_pass_rate": business_metrics["top1_pass_rate"],
            }
        )

    grid_df = pd.DataFrame(grid_rows)

    grid_df["objective_product"] = grid_df.apply(calculate_product_objective, axis=1)
    grid_df["objective_weak_label"] = grid_df.apply(calculate_weak_label_objective, axis=1)

    best_row = grid_df.sort_values("objective_product", ascending=False).iloc[0]

    return grid_df, best_row


def build_final_config_from_grid_row(
    base_config: AnalogConfig,
    best_row: pd.Series,
    core_presence_weight: float = 0.10,
) -> AnalogConfig:
    """
    Строит финальный конфиг по лучшей строке grid search.
    """
    return build_grid_config(
        base_config=base_config,
        text_weight=float(best_row["text_weight"]),
        critical_penalty_weight=float(best_row["critical_penalty_weight"]),
        core_presence_weight=core_presence_weight,
    )


def save_final_config(
    config: AnalogConfig,
    output_path: Path,
) -> Path:
    """
    Сохраняет финальный конфиг в JSON.
    """
    return save_json(asdict(config), output_path)


def get_expert_sample(
    recommender: AnalogRecommender,
    feature_df: pd.DataFrame,
    n_queries: int = 50,
    k: int = 5,
    core_numeric_fields: Optional[List[str]] = None,
    min_core_fields: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Формирует выборку для ручной экспертной проверки.
    """
    if core_numeric_fields is None:
        from src.features import CORE_NUMERIC_FIELDS

        core_numeric_fields = CORE_NUMERIC_FIELDS

    eligible = feature_df[
        feature_df[core_numeric_fields].notna().sum(axis=1) >= min_core_fields
    ].copy()

    if len(eligible) < n_queries:
        selected = eligible
    else:
        selected = eligible.sample(n=n_queries, random_state=random_state)

    rows = []

    for query_id in selected["id"].astype(str).tolist():
        query_row = feature_df[feature_df["id"].astype(str) == query_id].iloc[0]

        predicted = recommender.get_analogs_by_id(query_id=query_id, k=k)

        for rank, item in enumerate(predicted, start=1):
            rows.append(
                {
                    "query_id": query_id,
                    "query_name": query_row.get("name"),
                    "rank": rank,
                    "candidate_id": item["id"],
                    "candidate_name": item["name"],
                    "candidate_score": item["score"],
                    "candidate_valid_score": item.get("valid_score"),
                    "candidate_cooling_power_kw": item["cooling_power_kw"],
                    "candidate_area_m2": item["area_m2"],
                    "candidate_noise_indoor_db": item["noise_indoor_db"],
                    "candidate_min_operating_temp_c": item["min_operating_temp_c"],
                    "expert_is_valid_analog": "",
                    "expert_comment": "",
                }
            )

    return pd.DataFrame(rows)
