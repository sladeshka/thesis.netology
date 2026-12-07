from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from src.config import AnalogConfig
from src.retrieval import (
    AnalogRecommender,
    evaluate_business_quality_on_candidate_sets,
    evaluate_candidate_retrieval,
    evaluate_retrieval,
    hit_rate_at_k,
    precision_at_k,
    reciprocal_rank,
    recall_at_k,
)
from src.scoring import (
    BusinessContext,
    business_pair_score,
    evaluate_business_score_auc,
    make_positive_pairs,
    sample_random_negative_pairs,
)


def evaluate_retrieval_bundle(
    recommender: AnalogRecommender,
    ground_truth: Dict[str, set],
    k_list: Sequence[int],
    max_candidates: int,
    business_threshold: float = 0.60,
    max_queries_business: int = 300,
    random_state: int = 42,
) -> Dict[str, Any]:

    k_list = list(k_list)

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

def rank_from_id_list(predicted_ids: Sequence[str]) -> List[str]:
    return [str(pid) for pid in predicted_ids]


def build_rankings_from_ids(
    ranked_ids_by_query: Dict[str, Sequence[str]],
    ground_truth: Dict[str, Set[str]],
    k_list: Sequence[int],
) -> Dict[str, Any]:

    k_list = list(k_list)

    per_k: Dict[str, List[float]] = {
        f"{metric}@{k}": []
        for metric in ("precision", "recall", "hitrate")
        for k in k_list
    }

    mrr_values: List[float] = []
    n_evaluated = 0
    n_empty_predictions = 0

    for query_id, true_ids in ground_truth.items():
        query_id = str(query_id)

        true_ids = {str(x) for x in true_ids}

        if not true_ids:
            continue

        predicted_ids = rank_from_id_list(
            ranked_ids_by_query.get(query_id, [])
        )

        n_evaluated += 1

        if not predicted_ids:
            n_empty_predictions += 1

            for k in k_list:
                per_k[f"precision@{k}"].append(0.0)
                per_k[f"recall@{k}"].append(0.0)
                per_k[f"hitrate@{k}"].append(0.0)

            mrr_values.append(0.0)
            continue

        for k in k_list:
            per_k[f"precision@{k}"].append(
                precision_at_k(true_ids, predicted_ids, k)
            )
            per_k[f"recall@{k}"].append(
                recall_at_k(true_ids, predicted_ids, k)
            )
            per_k[f"hitrate@{k}"].append(
                hit_rate_at_k(true_ids, predicted_ids, k)
            )

        mrr_values.append(reciprocal_rank(true_ids, predicted_ids))

    result: Dict[str, Any] = {
        "n_queries": int(n_evaluated),
        "n_empty_predictions": int(n_empty_predictions),
        "mrr": float(np.mean(mrr_values)) if mrr_values else 0.0,
    }

    for key, values in per_k.items():
        result[key] = float(np.mean(values)) if values else 0.0

    return result


def collect_candidate_ids_from_positions(
    df: pd.DataFrame,
    positions: Sequence[int],
) -> Set[str]:
    return {str(df.iloc[int(pos)]["id"]) for pos in positions}


def build_ranked_ids_from_service(
    service: Any,
    query_ids: Sequence[str],
    k: int,
    min_score: float = 0.0,
    max_candidates: Optional[int] = None,
) -> Dict[str, List[str]]:

    ranked_ids: Dict[str, List[str]] = {}

    for query_id in query_ids:
        query_id = str(query_id)

        result = service.get_analogs_by_id(
            product_id=query_id,
            k=k,
            min_score=min_score,
            include_details=False,
            max_candidates=max_candidates,
        )

        ranked_ids[query_id] = [
            str(item["id"]) for item in result.get("results", [])
        ]

    return ranked_ids


def evaluate_service_ranking(
    service: Any,
    ground_truth: Dict[str, Set[str]],
    k_list: Sequence[int],
    min_score: float = 0.0,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:

    k_list = list(k_list)
    max_k = max(k_list)

    ranked_ids = build_ranked_ids_from_service(
        service=service,
        query_ids=ground_truth.keys(),
        k=max_k,
        min_score=min_score,
        max_candidates=max_candidates,
    )

    return build_rankings_from_ids(
        ranked_ids_by_query=ranked_ids,
        ground_truth=ground_truth,
        k_list=k_list,
    )


def collect_service_candidate_ids(
    service: Any,
    query_id: str,
    max_candidates: int,
) -> Set[str]:

    positions = service.recommender.get_candidate_positions(
        query_id=str(query_id),
        max_candidates=int(max_candidates),
    )

    return collect_candidate_ids_from_positions(
        df=service.recommender.df,
        positions=positions,
    )


def evaluate_service_candidate_coverage(
    service: Any,
    ground_truth: Dict[str, Set[str]],
    max_candidates: int,
) -> Dict[str, Any]:

    total_queries = 0
    queries_with_candidate_hit = 0

    total_true_pairs = 0
    covered_true_pairs = 0

    total_candidate_count = 0

    for query_id, true_ids in ground_truth.items():
        query_id = str(query_id)

        true_ids = {str(x) for x in true_ids}

        if not true_ids:
            continue

        if query_id not in service.recommender.id_to_idx:
            continue

        candidate_ids = collect_service_candidate_ids(
            service=service,
            query_id=query_id,
            max_candidates=max_candidates,
        )

        total_queries += 1
        total_candidate_count += len(candidate_ids)

        if candidate_ids & true_ids:
            queries_with_candidate_hit += 1

        total_true_pairs += len(true_ids)
        covered_true_pairs += len(candidate_ids & true_ids)

    return {
        "max_candidates": int(max_candidates),
        "total_queries": int(total_queries),
        "queries_with_candidate_hit": int(queries_with_candidate_hit),
        "candidate_recall": float(queries_with_candidate_hit / max(total_queries, 1)),
        "total_true_pairs": int(total_true_pairs),
        "covered_true_pairs": int(covered_true_pairs),
        "true_analog_pair_coverage": float(
            covered_true_pairs / max(total_true_pairs, 1)
        ),
        "average_candidate_count": float(
            total_candidate_count / max(total_queries, 1)
        ),
    }


def evaluate_service_business_validation(
    service: Any,
    ground_truth: Dict[str, Set[str]],
    threshold: float = 0.60,
    max_candidates: int = 300,
) -> Dict[str, Any]:

    total_candidates = 0
    passed_candidates = 0
    hard_fail_candidates = 0

    score_values: List[float] = []

    top1_total = 0
    top1_pass = 0

    for query_id in ground_truth.keys():
        query_id = str(query_id)

        if query_id not in service.recommender.id_to_idx:
            continue

        positions = service.recommender.get_candidate_positions(
            query_id=query_id,
            max_candidates=int(max_candidates),
        )

        if not positions:
            continue

        query_row = service.recommender.df.iloc[
            service.recommender.id_to_idx[query_id]
        ]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        query_scores: List[float] = []
        query_hard_fails: List[bool] = []

        for pos in positions:
            candidate_row = service.recommender.df.iloc[int(pos)]

            scoring = business_pair_score(
                query_row=query_row,
                candidate_row=candidate_row,
                ctx=service.ctx,
            )

            score = float(scoring.get("score", 0.0))
            hard_fail = bool(scoring.get("hard_fail", False))

            total_candidates += 1
            score_values.append(score)

            query_scores.append(score)
            query_hard_fails.append(hard_fail)

            if hard_fail:
                hard_fail_candidates += 1
            elif score >= threshold:
                passed_candidates += 1

        if query_scores:
            top1_index = int(np.argmax(query_scores))

            top1_total += 1

            if (
                not query_hard_fails[top1_index]
                and query_scores[top1_index] >= threshold
            ):
                top1_pass += 1

    return {
        "threshold": float(threshold),
        "max_candidates": int(max_candidates),
        "total_candidates_evaluated": int(total_candidates),
        "passed_candidates": int(passed_candidates),
        "critical_reject_candidates": int(hard_fail_candidates),
        "business_pass_rate_on_candidates": float(
            passed_candidates / max(total_candidates, 1)
        ),
        "critical_reject_rate_on_candidates": float(
            hard_fail_candidates / max(total_candidates, 1)
        ),
        "average_candidate_score": float(np.mean(score_values)) if score_values else 0.0,
        "top1_pass_rate": float(top1_pass / max(top1_total, 1)),
    }


def evaluate_service_bundle(
    service: Any,
    ground_truth: Dict[str, Set[str]],
    k_list: Sequence[int],
    max_candidates: int,
    business_threshold: float = 0.60,
) -> Dict[str, Any]:

    return {
        "ranking_metrics": evaluate_service_ranking(
            service=service,
            ground_truth=ground_truth,
            k_list=k_list,
            max_candidates=max_candidates,
        ),
        "candidate_metrics": evaluate_service_candidate_coverage(
            service=service,
            ground_truth=ground_truth,
            max_candidates=max_candidates,
        ),
        "business_metrics": evaluate_service_business_validation(
            service=service,
            ground_truth=ground_truth,
            threshold=business_threshold,
            max_candidates=max_candidates,
        ),
    }


def compare_service_and_recommender_ranking(
    service: Any,
    query_ids: Sequence[str],
    k: int = 10,
    max_candidates: Optional[int] = None,
) -> Dict[str, Any]:

    mismatches: List[Dict[str, Any]] = []

    for query_id in query_ids:
        query_id = str(query_id)

        via_service = rank_from_id_list(
            [
                item["id"]
                for item in service.get_analogs_by_id(
                    product_id=query_id,
                    k=k,
                    min_score=0.0,
                    include_details=False,
                    max_candidates=max_candidates,
                )["results"]
            ]
        )

        via_recommender = rank_from_id_list(
            [
                item["id"]
                for item in service.recommender.get_analogs_by_id(
                    query_id=query_id,
                    k=k,
                    max_candidates=max_candidates,
                )
            ]
        )

        if via_service != via_recommender:
            mismatches.append(
                {
                    "query_id": query_id,
                    "service": via_service,
                    "recommender": via_recommender,
                }
            )

    return {
        "n_queries_checked": int(len(list(query_ids))),
        "n_mismatch": int(len(mismatches)),
        "match_rate": float(
            1.0 - len(mismatches) / max(len(list(query_ids)), 1)
        ),
        "mismatches": mismatches[:10],
    }
