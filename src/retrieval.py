from typing import Any, Dict, List, Optional, Set
import uuid

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from src.common import LOGGER
from src.config import AnalogConfig
from src.normalization import is_nullish_value, parse_bool_synonyms
from src.scoring import BusinessContext, business_pair_score, compute_pair_validity


EPS = 1e-8
WEIGHT_EPS = 1e-12


def _business_retrieval_tolerance_fraction(
    field_name: str,
    ctx: BusinessContext,
    config: AnalogConfig,
) -> float:
    """
    Допуск retrieval-слоя для признака.
    """
    base_percent = ctx.field_to_tolerance.get(field_name)

    if base_percent is None:
        base_percent = 30.0

    fraction = (
        float(base_percent) * float(config.RETRIEVAL_TOLERANCE_MULTIPLIER)
    ) / 100.0

    min_fraction = config.RETRIEVAL_MIN_TOLERANCE_FRACTION
    max_fraction = config.RETRIEVAL_MAX_TOLERANCE_FRACTION

    return max(min_fraction, min(max_fraction, fraction))


def _analog_numeric_similarity_series(
    cand: pd.DataFrame,
    field: str,
    q_value: Any,
    tolerance: float,
) -> pd.Series:
    """
    Числовая для кандидатов.
    """
    if field not in cand.columns:
        return pd.Series(0.2, index=cand.index, dtype=float)

    if q_value is None or pd.isna(q_value):
        return cand[field].notna().astype(float) * 0.2

    q = float(q_value)
    vals = cand[field].astype(float)

    diff = (vals - q).abs() / max(abs(q), 1.0)
    sim = 1.0 - (diff / tolerance).clip(0, 1)
    sim = sim.fillna(0.2)

    return sim.astype(float)


def _business_bool_similarity_series(
    cand: pd.DataFrame,
    field: str,
    q_value: Any,
    neutral_score: float = 0.2,
) -> pd.Series:
    """
    Булева для кандидатов.
    """
    if field not in cand.columns:
        return pd.Series(neutral_score, index=cand.index, dtype=float)

    q_bool = parse_bool_synonyms(q_value)

    if q_bool is None:
        return pd.Series(neutral_score, index=cand.index, dtype=float)

    c_bool = cand[field].apply(parse_bool_synonyms)
    sim = pd.Series(neutral_score, index=cand.index, dtype=float)

    both_present = c_bool.notna()
    match = both_present & ((c_bool == q_bool).fillna(False))
    mismatch = both_present & ((c_bool != q_bool).fillna(False))

    sim = sim.mask(match, 1.0)
    sim = sim.mask(mismatch, 0.0)

    return sim.astype(float)


def _business_category_exact_similarity_series(
    cand: pd.DataFrame,
    field: str,
    q_value: Any,
    neutral_score: float = 0.2,
) -> pd.Series:
    """
    Категориальная similarity для кандидатов.
    """
    if field not in cand.columns:
        return pd.Series(neutral_score, index=cand.index, dtype=float)

    if q_value is None or is_nullish_value(q_value):
        return pd.Series(neutral_score, index=cand.index, dtype=float)

    q_norm = str(q_value).strip().lower()

    c_norm = cand[field].astype(object).map(
        lambda x: None if is_nullish_value(x) else str(x).strip().lower()
    )

    sim = pd.Series(neutral_score, index=cand.index, dtype=float)
    c_present = c_norm.notna()

    match = c_present & ((c_norm == q_norm).fillna(False))
    mismatch = c_present & ((c_norm != q_norm).fillna(False))

    sim = sim.mask(match, 1.0)
    sim = sim.mask(mismatch, 0.0)

    return sim.astype(float)


def _analog_temp_similarity_series(
    cand: pd.DataFrame,
    field: str,
    q_value: Any,
    tolerance_fraction: float,
) -> pd.Series:
    """
    Similarity по температуре.
    """
    if field not in cand.columns:
        return pd.Series(0.2, index=cand.index, dtype=float)

    if q_value is None or pd.isna(q_value):
        return cand[field].notna().astype(float) * 0.2

    try:
        q = float(q_value)
    except (TypeError, ValueError):
        return pd.Series(0.2, index=cand.index, dtype=float)

    vals = pd.to_numeric(cand[field], errors="coerce")
    allowed_abs = max(abs(q), 1.0) * max(float(tolerance_fraction), EPS)

    diff = (vals - q).abs()
    inside = vals.notna() & (diff <= allowed_abs)

    sim = pd.Series(0.2, index=cand.index, dtype=float)
    sim = sim.mask(inside, 1.0)

    outside_scale = max(allowed_abs, 5.0)
    outside_score = 1.0 - (diff - allowed_abs) / outside_scale
    outside_score = outside_score.clip(lower=0.0, upper=1.0)

    outside = vals.notna() & ~inside
    sim = sim.mask(outside, outside_score)
    sim = sim.where(vals.notna(), 0.2)

    return sim.astype(float)


def _critical_mismatch_penalty_series(
    cand: pd.DataFrame,
    query_row: pd.Series,
    ctx: BusinessContext,
    config: AnalogConfig,
) -> pd.Series:
    """
    Штраф за критические несоответствия.
    """
    penalty = pd.Series(0.0, index=cand.index, dtype=float)

    if "is_inverter" in cand.columns:
        q_bool = parse_bool_synonyms(query_row.get("is_inverter"))

        if q_bool is not None:
            c_bool = cand["is_inverter"].apply(parse_bool_synonyms)
            mismatch = c_bool.notna() & ((c_bool != q_bool).fillna(False))
            penalty += mismatch.astype(float)

    if "color_inner_body" in cand.columns:
        q_color = query_row.get("color_inner_body")

        if q_color is not None and not is_nullish_value(q_color):
            q_color_norm = str(q_color).strip().lower()
            c_color = cand["color_inner_body"].astype(object).map(
                lambda x: None if is_nullish_value(x) else str(x).strip().lower()
            )
            mismatch = c_color.notna() & ((c_color != q_color_norm).fillna(False))
            penalty += mismatch.astype(float)

    if "min_operating_temp_c" in cand.columns:
        q_temp = query_row.get("min_operating_temp_c")

        if q_temp is not None and not pd.isna(q_temp):
            q = float(q_temp)
            base_percent = ctx.field_to_tolerance.get("min_operating_temp_c") or 30.0
            allowed_abs = max(abs(q), 1.0) * float(base_percent) / 100.0

            c_temp = pd.to_numeric(cand["min_operating_temp_c"], errors="coerce")
            outside = c_temp.notna() & ((c_temp - q).abs() > allowed_abs)
            penalty += outside.astype(float)

    return penalty.clip(lower=0.0, upper=3.0) / 3.0


class AnalogRecommender:
    """
    Retrieval-слой подбора аналогов.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        ctx: BusinessContext,
        config: AnalogConfig,
        text_sim_matrix: Optional[np.ndarray] = None,
        id_to_pos: Optional[Dict[str, int]] = None,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.ctx = ctx
        self.config = config
        self.text_sim_matrix = text_sim_matrix
        self.id_to_pos = id_to_pos or {}

        self.id_to_idx = {
            str(pid): idx
            for idx, pid in enumerate(self.df["id"].astype(str).tolist())
        }

        self.df_indexed = self.df.set_index("id", drop=False)
        self.all_positions = list(self.df.index)

        self.retrieval_text_weight = float(config.RETRIEVAL_TEXT_WEIGHT)
        self.retrieval_business_weight = float(config.RETRIEVAL_BUSINESS_WEIGHT)
        self.retrieval_core_presence_weight = float(config.RETRIEVAL_CORE_PRESENCE_WEIGHT)
        self.retrieval_critical_penalty_weight = float(config.RETRIEVAL_CRITICAL_PENALTY_WEIGHT)

        self.retrieval_numeric_weights = dict(config.RETRIEVAL_NUMERIC_WEIGHTS)
        self.retrieval_scores_by_query: Dict[str, Dict[int, float]] = {}

    def find_query_id(self, query: str) -> Optional[str]:
        """
        Поиск товара по ID, коду или названию.
        """
        if not query:
            return None

        query_raw = str(query).strip()
        query_norm = query_raw.lower()

        if query_raw in self.id_to_idx:
            return query_raw

        code_series = self.df["code"].astype(str).str.strip()
        exact_code = self.df[code_series == query_raw]

        if not exact_code.empty:
            return str(exact_code.iloc[0]["id"])

        name_series = self.df["normalized_name"].astype(str).str.strip()
        exact_name = self.df[name_series == query_norm]

        if not exact_name.empty:
            return str(exact_name.iloc[0]["id"])

        contains_name = self.df[
            name_series.str.contains(query_norm, na=False, regex=False)
        ]

        if not contains_name.empty:
            return str(contains_name.iloc[0]["id"])

        return None

    def get_candidate_positions(
        self,
        query_id: str,
        max_candidates: int,
    ) -> List[int]:
        """
        Формирует пул кандидатов.
        """
        if str(query_id) not in self.id_to_idx:
            return []

        query_id = str(query_id)
        qidx = self.id_to_idx[query_id]
        qrow = self.df.iloc[qidx]

        pool = [pos for pos in self.all_positions if pos != qidx]

        if not pool:
            return []

        cand = self.df.loc[pool]

        if self.text_sim_matrix is not None and query_id in self.id_to_pos:
            q_pos = self.id_to_pos[query_id]
            text_scores = pd.Series(
                self.text_sim_matrix[q_pos][pool].astype(float),
                index=cand.index,
                dtype=float,
            )
        else:
            text_scores = pd.Series(0.0, index=cand.index, dtype=float)

        business_score = pd.Series(0.0, index=cand.index, dtype=float)
        used_weight = 0.0

        for field_name, weight in self.retrieval_numeric_weights.items():
            weight = float(weight)

            if weight <= 0.0:
                continue

            if field_name == "min_operating_temp_c":
                tol_fraction = _business_retrieval_tolerance_fraction(
                    field_name,
                    self.ctx,
                    self.config,
                )
                component_score = _analog_temp_similarity_series(
                    cand=cand,
                    field=field_name,
                    q_value=qrow.get(field_name),
                    tolerance_fraction=tol_fraction,
                )
            elif field_name == "is_inverter":
                component_score = _business_bool_similarity_series(
                    cand=cand,
                    field=field_name,
                    q_value=qrow.get(field_name),
                    neutral_score=0.2,
                )
            elif field_name in {"refrigerant", "color_inner_body"}:
                component_score = _business_category_exact_similarity_series(
                    cand=cand,
                    field=field_name,
                    q_value=qrow.get(field_name),
                    neutral_score=0.2,
                )
            else:
                tol_fraction = _business_retrieval_tolerance_fraction(
                    field_name,
                    self.ctx,
                    self.config,
                )
                component_score = _analog_numeric_similarity_series(
                    cand=cand,
                    field=field_name,
                    q_value=qrow.get(field_name),
                    tolerance=tol_fraction,
                )

            business_score += weight * component_score
            used_weight += weight

        if used_weight > WEIGHT_EPS:
            business_score_norm = business_score / used_weight
        else:
            business_score_norm = pd.Series(0.5, index=cand.index, dtype=float)

        core_fields = ["cooling_power_kw", "area_m2", "heating_power_kw"]

        core_presence = pd.Series(0.0, index=cand.index, dtype=float)
        core_fields_count = 0

        for field_name in core_fields:
            if field_name in cand.columns:
                core_presence += cand[field_name].notna().astype(float)
                core_fields_count += 1

        if core_fields_count > 0:
            core_presence_score = core_presence / float(core_fields_count)
        else:
            core_presence_score = pd.Series(0.0, index=cand.index, dtype=float)

        critical_penalty = _critical_mismatch_penalty_series(
            cand=cand,
            query_row=qrow,
            ctx=self.ctx,
            config=self.config,
        )

        retrieval_score = (
            self.retrieval_text_weight * text_scores
            + self.retrieval_business_weight * business_score_norm
            + self.retrieval_core_presence_weight * core_presence_score
            - self.retrieval_critical_penalty_weight * critical_penalty
        )

        self.retrieval_scores_by_query[query_id] = {
            int(pos): float(score)
            for pos, score in retrieval_score.items()
        }

        ordered = retrieval_score.sort_values(
            ascending=False,
            kind="mergesort",
        ).index.tolist()

        return ordered[:max_candidates]

    def get_analogs_by_id(
        self,
        query_id: str,
        k: int = 5,
        max_candidates: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Аналог для товара по ID.
        """
        if str(query_id) not in self.df_indexed.index:
            return []

        query_id = str(query_id)

        if max_candidates is None:
            max_candidates = self.config.CANDIDATES_PER_QUERY_MAX

        candidate_positions = self.get_candidate_positions(
            query_id=query_id,
            max_candidates=max_candidates,
        )

        query_row = self.df_indexed.loc[query_id]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        results = []
        scores_for_query = self.retrieval_scores_by_query.get(query_id, {})

        for cpos in candidate_positions:
            candidate_row = self.df.iloc[int(cpos)]

            scoring = business_pair_score(query_row, candidate_row, self.ctx)

            valid_field_count = int(scoring.get("valid_field_count", 0))
            core_valid_field_count = int(scoring.get("core_valid_field_count", 0))

            if valid_field_count == 0:
                continue

            if core_valid_field_count == 0:
                continue

            if scoring["hard_fail"]:
                continue

            text_sim = 0.0

            if self.text_sim_matrix is not None and query_id in self.id_to_pos:
                text_sim = float(
                    self.text_sim_matrix[self.id_to_pos[query_id], int(cpos)]
                )

            retrieval_score_value = float(scores_for_query.get(int(cpos), 0.0))

            results.append(
                {
                    "id": candidate_row["id"],
                    "name": candidate_row["name"],
                    "score": scoring["score"],
                    "valid_score": scoring.get("valid_score"),
                    "hard_fail": scoring["hard_fail"],
                    "text_sim": text_sim,
                    "retrieval_score": retrieval_score_value,
                    "area_m2": candidate_row.get("area_m2"),
                    "cooling_power_kw": candidate_row.get("cooling_power_kw"),
                    "heating_power_kw": candidate_row.get("heating_power_kw"),
                    "noise_indoor_db": candidate_row.get("noise_indoor_db"),
                    "min_operating_temp_c": candidate_row.get("min_operating_temp_c"),
                    "is_inverter": candidate_row.get("is_inverter"),
                    "has_wifi_module": candidate_row.get("has_wifi_module"),
                    "color_inner_body": candidate_row.get("color_inner_body"),
                    "refrigerant": candidate_row.get("refrigerant"),
                    "energy_class": candidate_row.get("energy_class"),
                    "component_details": scoring.get("component_details", {}),
                }
            )

        results = sorted(
            results,
            key=lambda x: (
                x["score"],
                x.get("retrieval_score", 0.0),
                x["text_sim"],
            ),
            reverse=True,
        )

        return results[:k]

    def get_analogs_by_query(
        self,
        query: str,
        k: int = 5,
        max_candidates: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Аналог по строковому запросу.
        """
        query_id = self.find_query_id(query)

        if query_id is None:
            return []

        return self.get_analogs_by_id(
            query_id=query_id,
            k=k,
            max_candidates=max_candidates,
        )


def precision_at_k(
    true_analogs: Set[str],
    predicted_ids: List[str],
    k: int,
) -> float:
    """
    Precision@K.
    """
    if k <= 0 or not predicted_ids:
        return 0.0

    top_k = predicted_ids[:k]
    hits = len(true_analogs.intersection(set(top_k)))

    return hits / float(k)


def recall_at_k(
    true_analogs: Set[str],
    predicted_ids: List[str],
    k: int,
) -> float:
    """
    Recall@K.
    """
    if not true_analogs:
        return 0.0

    top_k = predicted_ids[:k]
    hits = len(true_analogs.intersection(set(top_k)))

    return hits / float(len(true_analogs))


def reciprocal_rank(
    true_analogs: Set[str],
    predicted_ids: List[str],
) -> float:
    """
    Reciprocal Rank.
    """
    for rank, product_id in enumerate(predicted_ids, start=1):
        if product_id in true_analogs:
            return 1.0 / float(rank)

    return 0.0


def hit_rate_at_k(
    true_analogs: Set[str],
    predicted_ids: List[str],
    k: int,
) -> float:
    """
    HitRate@K.
    """
    if not true_analogs:
        return 0.0

    return float(bool(true_analogs.intersection(set(predicted_ids[:k]))))


def evaluate_retrieval(
    recommender: AnalogRecommender,
    ground_truth: Dict[str, Set[str]],
    k_list: List[int],
) -> Dict[str, Any]:
    """
    Метрики ранжирования recommender.
    """
    if not ground_truth:
        return {
            "status": "no_ground_truth",
            "message": "Ground truth пуст.",
        }

    metrics: Dict[str, List[float]] = {}

    for k in k_list:
        metrics[f"precision@{k}"] = []
        metrics[f"recall@{k}"] = []
        metrics[f"hitrate@{k}"] = []

    mrr_values = []

    for query_id, true_analogs in ground_truth.items():
        predicted = recommender.get_analogs_by_id(
            query_id=query_id,
            k=max(k_list),
        )

        predicted_ids = [item["id"] for item in predicted]

        for k in k_list:
            metrics[f"precision@{k}"].append(
                precision_at_k(true_analogs, predicted_ids, k)
            )
            metrics[f"recall@{k}"].append(recall_at_k(true_analogs, predicted_ids, k))
            metrics[f"hitrate@{k}"].append(hit_rate_at_k(true_analogs, predicted_ids, k))

        mrr_values.append(reciprocal_rank(true_analogs, predicted_ids))

    result: Dict[str, Any] = {
        "n_queries": len(ground_truth),
        "mrr": float(np.mean(mrr_values)) if mrr_values else 0.0,
    }

    for k in k_list:
        result[f"precision@{k}"] = float(np.mean(metrics[f"precision@{k}"]))
        result[f"recall@{k}"] = float(np.mean(metrics[f"recall@{k}"]))
        result[f"hitrate@{k}"] = float(np.mean(metrics[f"hitrate@{k}"]))

    return result


def candidate_ids_for_query(
    recommender: AnalogRecommender,
    query_id: str,
    max_candidates: int,
) -> Set[str]:
    """
    Id кандидатов для запроса.
    """
    positions = recommender.get_candidate_positions(
        query_id=query_id,
        max_candidates=max_candidates,
    )

    candidate_ids = set()

    for pos in positions:
        try:
            product_id = str(recommender.df.iloc[int(pos)]["id"])
            candidate_ids.add(product_id)
        except Exception:
            continue

    return candidate_ids


def evaluate_candidate_retrieval(
    recommender: AnalogRecommender,
    ground_truth: Dict[str, Set[str]],
    max_candidates: int,
) -> Dict[str, Any]:
    """
    Покрытие истинных аналогов пулом кандидатов.
    """
    total_queries = 0
    queries_with_candidate_hit = 0
    total_true_pairs = 0
    covered_true_pairs = 0
    total_candidate_count = 0

    for query_id, true_ids in ground_truth.items():
        if query_id not in recommender.id_to_idx:
            continue

        if not true_ids:
            continue

        candidate_ids = candidate_ids_for_query(
            recommender=recommender,
            query_id=query_id,
            max_candidates=max_candidates,
        )

        total_queries += 1
        total_candidate_count += len(candidate_ids)

        if candidate_ids & true_ids:
            queries_with_candidate_hit += 1

        for true_id in true_ids:
            total_true_pairs += 1

            if true_id in candidate_ids:
                covered_true_pairs += 1

    return {
        "max_candidates": float(max_candidates),
        "total_queries": float(total_queries),
        "queries_with_candidate_hit": float(queries_with_candidate_hit),
        "candidate_recall": float(
            queries_with_candidate_hit / max(total_queries, 1)
        ),
        "total_true_pairs": float(total_true_pairs),
        "covered_true_pairs": float(covered_true_pairs),
        "true_analog_pair_coverage": float(
            covered_true_pairs / max(total_true_pairs, 1)
        ),
        "average_candidate_count": float(
            total_candidate_count / max(total_queries, 1)
        ),
    }


def evaluate_business_quality_on_candidate_sets(
    recommender: AnalogRecommender,
    ground_truth: Dict[str, Set[str]],
    ctx: BusinessContext,
    threshold: float = 0.60,
    max_queries: int = 300,
    max_candidates: int = 200,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Бизнес-качество кандидатов.
    """
    rng = np.random.default_rng(random_state)

    query_ids = sorted(
        [query_id for query_id in list(ground_truth.keys()) if query_id in recommender.id_to_idx]
    )

    if len(query_ids) > max_queries:
        query_ids = rng.choice(query_ids, size=max_queries, replace=False).tolist()

    total_candidates = 0
    passed_candidates = 0
    hard_fail_candidates = 0
    score_values = []

    top1_total = 0
    top1_pass = 0

    for query_id in query_ids:
        positions = recommender.get_candidate_positions(
            query_id=query_id,
            max_candidates=max_candidates,
        )

        if not positions:
            continue

        query_row = recommender.df.iloc[recommender.id_to_idx[query_id]]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        query_scores: List[float] = []
        query_hard_fails: List[bool] = []

        for pos in positions:
            pos = int(pos)
            candidate_row = recommender.df.iloc[pos]

            scoring = business_pair_score(query_row, candidate_row, ctx)

            total_candidates += 1

            score = float(scoring["score"])
            hard_fail = bool(scoring["hard_fail"])

            query_scores.append(score)
            query_hard_fails.append(hard_fail)
            score_values.append(score)

            if hard_fail:
                hard_fail_candidates += 1
            elif score >= threshold:
                passed_candidates += 1

        if query_scores:
            top1_index = int(np.argmax(query_scores))
            top1_total += 1

            if not query_hard_fails[top1_index] and query_scores[top1_index] >= threshold:
                top1_pass += 1

    return {
        "threshold": float(threshold),
        "max_candidates": int(max_candidates),
        "evaluated_queries": int(len(query_ids)),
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


def make_random_ranker(
    df: pd.DataFrame,
    seed: int = 42,
):
    """
    Случайный ранкер.
    """
    all_ids = df["id"].astype(str).tolist()

    def ranker(query_id: str, k: int) -> List[str]:
        q_id = str(query_id)
        stable_seed = seed + (
            int(uuid.uuid5(uuid.NAMESPACE_DNS, q_id).int) % 10_000_000
        )
        rng = np.random.default_rng(stable_seed)

        candidates = [pid for pid in all_ids if pid != q_id]
        k = min(k, len(candidates))

        if k == 0:
            return []

        predicted = rng.choice(candidates, size=k, replace=False)

        return [str(pid) for pid in predicted]

    return ranker


def make_tfidf_ranker(
    text_sim_matrix: np.ndarray,
    id_to_pos: Dict[str, int],
    df: pd.DataFrame,
):
    """
    Ранкер по TF-IDF-сходству названий.
    """
    all_ids = df["id"].astype(str).tolist()

    def ranker(query_id: str, k: int) -> List[str]:
        query_id = str(query_id)

        if query_id not in id_to_pos:
            return all_ids[:k]

        q_pos = id_to_pos[query_id]
        sims = text_sim_matrix[q_pos].astype(float)
        order = np.argsort(-sims, kind="mergesort")

        result = []

        for pos in order:
            pid = all_ids[int(pos)]

            if pid == query_id:
                continue

            result.append(pid)

            if len(result) >= k:
                break

        return result

    return ranker


def make_brand_popularity_ranker(df: pd.DataFrame):
    """
    Ранкер по популярности brand_like.
    """
    if "brand_like" not in df.columns:
        df = df.copy()
        df["brand_like"] = (
            df["normalized_name"]
            .fillna("")
            .astype(str)
            .str.split()
            .map(lambda x: x[0] if x else "")
        )

    brand_counts = df["brand_like"].value_counts()
    brand_pop = df["brand_like"].map(brand_counts).fillna(0.0)

    df = df.copy()
    df["_brand_pop"] = brand_pop

    rng = np.random.default_rng(42)
    df["_pop_rank"] = df["_brand_pop"] * rng.normal(
        loc=0.0,
        scale=0.0001,
        size=len(df),
    )

    df_sorted = df.sort_values(["_brand_pop", "name"], ascending=[False, True])

    df_by_brand = {
        brand: group["id"].astype(str).tolist()
        for brand, group in df_sorted.groupby("brand_like", sort=True)
    }

    global_sorted_ids = df_sorted["id"].astype(str).tolist()
    all_ids = df["id"].astype(str).tolist()

    def ranker(query_id: str, k: int) -> List[str]:
        query_id = str(query_id)

        row = df[df["id"].astype(str) == query_id]

        if row.empty:
            return [pid for pid in all_ids if pid != query_id][:k]

        brand = str(row.iloc[0]["brand_like"])
        candidates = df_by_brand.get(brand, [])

        result = []
        seen = set()

        for pid in candidates:
            if pid == query_id:
                continue

            if pid not in seen:
                result.append(pid)
                seen.add(pid)

            if len(result) >= k:
                break

        for pid in global_sorted_ids:
            if pid == query_id:
                continue

            if pid not in seen:
                result.append(pid)
                seen.add(pid)

            if len(result) >= k:
                break

        return result

    return ranker


def evaluate_ranking_ids(
    ground_truth: Dict[str, Set[str]],
    ranker,
    k_list: List[int],
) -> Dict[str, Any]:
    """
    Метрики для произвольного ранкера.
    """
    metrics: Dict[str, List[float]] = {}

    for k in k_list:
        metrics[f"precision@{k}"] = []
        metrics[f"recall@{k}"] = []
        metrics[f"hitrate@{k}"] = []

    mrr_values = []

    for query_id, true_analogs in ground_truth.items():
        predicted_ids = ranker(query_id=query_id, k=max(k_list))
        predicted_ids = [str(pid) for pid in predicted_ids]

        for k in k_list:
            metrics[f"precision@{k}"].append(
                precision_at_k(true_analogs, predicted_ids, k)
            )
            metrics[f"recall@{k}"].append(recall_at_k(true_analogs, predicted_ids, k))
            metrics[f"hitrate@{k}"].append(hit_rate_at_k(true_analogs, predicted_ids, k))

        mrr_values.append(reciprocal_rank(true_analogs, predicted_ids))

    result: Dict[str, Any] = {
        "n_queries": len(ground_truth),
        "mrr": float(np.mean(mrr_values)) if mrr_values else 0.0,
    }

    for k in k_list:
        result[f"precision@{k}"] = float(np.mean(metrics[f"precision@{k}"]))
        result[f"recall@{k}"] = float(np.mean(metrics[f"recall@{k}"]))
        result[f"hitrate@{k}"] = float(np.mean(metrics[f"hitrate@{k}"]))

    return result
