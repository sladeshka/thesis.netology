"""
Вспомогательные функции оценки retrieval и business score.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.config import AnalogConfig
from src.retrieval import (
    AnalogRecommender,
    evaluate_business_quality_on_candidate_sets,
    evaluate_candidate_retrieval,
    evaluate_retrieval,
)
from src.scoring import (
    BusinessContext,
    evaluate_business_score_auc,
    make_positive_pairs,
    sample_random_negative_pairs,
)


def evaluate_retrieval_bundle(
    recommender: AnalogRecommender,
    ground_truth: Dict[str, set],
    k_list,
    max_candidates: int,
    business_threshold: float = 0.60,
    max_queries_business: int = 300,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Возвращает три блока метрик:
    - retrieval;
    - candidate coverage;
    - business quality on candidates.
    """
    retrieval_metrics = evaluate_retrieval(
        recommender=recommender,
        ground_truth=ground_truth,
        k_list=k_list,
    )

    candidate_metrics = evaluate_candidate_retrieval(
        recommender=recommender,
        ground_truth=ground_truth,
        max_candidates=max_candidates,
    )

    business_metrics = evaluate_business_quality_on_candidate_sets(
        recommender=recommender,
        ground_truth=ground_truth,
        ctx=recommender.ctx,
        threshold=business_threshold,
        max_queries=max_queries_business,
        max_candidates=max_candidates,
        random_state=random_state,
    )

    return {
        "retrieval_metrics": retrieval_metrics,
        "candidate_metrics": candidate_metrics,
        "business_metrics": business_metrics,
    }


def run_independent_business_score_validation(
    feature_df: pd.DataFrame,
    evaluable_ground_truth: Dict[str, set],
    ctx: BusinessContext,
    config: AnalogConfig,
    max_pairs: int = 30000,
) -> Dict[str, Any]:
    """
    Независимая проверка business score:
    - positive pairs из evaluable ground truth;
    - negative pairs случайные.
    """
    positive_pairs_df = make_positive_pairs(evaluable_ground_truth)

    negative_pairs_df = sample_random_negative_pairs(
        df=feature_df,
        ground_truth=evaluable_ground_truth,
        negatives_per_query=config.NEGATIVES_PER_QUERY,
        random_state=config.RANDOM_STATE,
    )

    independent_validation_pairs = pd.concat(
        [positive_pairs_df, negative_pairs_df],
        ignore_index=True,
    )

    return evaluate_business_score_auc(
        df=feature_df,
        pair_df=independent_validation_pairs,
        ctx=ctx,
        max_pairs=max_pairs,
        random_state=config.RANDOM_STATE,
    )
