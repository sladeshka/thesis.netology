from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common import LOGGER
from src.config import AnalogConfig
from src.normalization import (
    NUMERIC_PARSERS,
    is_bool_field_present,
    is_nullish_value,
    normalize_energy_class_synonyms,
    normalize_text,
    parse_bool_synonyms,
)

EPS = 1e-8
WEIGHT_EPS = 1e-12
CRITICAL_IMPORTANCE = 3

CORE_TECHNICAL_FIELDS: Set[str] = {
    "cooling_power_kw",
    "area_m2",
    "heating_power_kw",
}

NON_TOLERANCE_KINDS: Set[str] = {
    "bool",
    "category_exact",
    "category_soft",
    "energy_class",
}

ENERGY_CLASS_SCORE_MAP: Dict[str, float] = {
    "A+++": 4.0,
    "A++": 3.0,
    "A+": 2.0,
    "A": 1.0,
    "B": 0.0,
    "C": -1.0,
    "D": -2.0,
    "E": -3.0,
    "F": -4.0,
    "G": -5.0,
}


@dataclass
class BusinessContext:
    """Бизнес-модель: спецификации, веса и типы сравнения по признакам."""

    specs: List[Dict[str, Any]]
    weights: Dict[str, float]
    field_to_name: Dict[str, str]
    field_to_kind: Dict[str, str]
    field_to_tolerance: Dict[str, Optional[float]]
    field_to_importance: Dict[str, int]
    weights_df: pd.DataFrame


def parse_tolerance(raw: Any) -> Optional[float]:
    """Разбирает tolerance из строки, числа или $numberDecimal."""
    if raw is None:
        return None

    if isinstance(raw, dict):
        raw = raw.get("$numberDecimal", None)

    try:
        from decimal import Decimal

        return float(Decimal(str(raw)))
    except Exception:
        return None


def build_business_context(config: AnalogConfig) -> BusinessContext:
    """Строит бизнес-контекст из конфигурации."""
    specs: List[Dict[str, Any]] = []

    for spec in config.BUSINESS_CHARACTERISTICS:
        kind = spec["Kind"]

        specs.append(
            {
                "Name": spec["Name"],
                "Field": spec["Field"],
                "Kind": kind,
                "Importance": int(spec["Importance"]),
                "TolerancePercent": (
                    None
                    if kind in NON_TOLERANCE_KINDS
                    else parse_tolerance(spec.get("TolerancePercent"))
                ),
                "Unit": spec.get("Unit", ""),
                "ImportanceLabel": {
                    0: "NoMatter",
                    1: "Matter",
                    2: "Important",
                    3: "Critical",
                }[int(spec["Importance"])],
                "ToleranceApplies": kind not in NON_TOLERANCE_KINDS,
            }
        )

    raw_weights = {
        item["Field"]: config.IMPORTANCE_WEIGHT[item["Importance"]]
        for item in specs
    }

    raw_weights = {
        field: weight
        for field, weight in raw_weights.items()
        if weight > 0
    }

    total_weight = sum(raw_weights.values())

    weights = {
        field: float(weight / total_weight)
        for field, weight in raw_weights.items()
    }

    weights_df = (
        pd.DataFrame(list(weights.items()), columns=["field", "weight"])
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )

    return BusinessContext(
        specs=specs,
        weights=weights,
        field_to_name={item["Field"]: item["Name"] for item in specs},
        field_to_kind={item["Field"]: item["Kind"] for item in specs},
        field_to_tolerance={item["Field"]: item["TolerancePercent"] for item in specs},
        field_to_importance={item["Field"]: item["Importance"] for item in specs},
        weights_df=weights_df,
    )


def is_valid_number(value: Any) -> bool:
    """Проверяет, что значение можно интерпретировать как число."""
    if value is None:
        return False

    if isinstance(value, bool):
        return False

    try:
        num = float(value)
        return not math.isnan(num)
    except Exception:
        return False


def absolute_difference(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """Абсолютная разница между двумя значениями."""
    if not is_valid_number(a) or not is_valid_number(b):
        return None

    return abs(float(a) - float(b))


def compare_numeric_relative(
    query_value: Any,
    candidate_value: Any,
    tolerance_percent: Optional[float],
) -> Tuple[float, bool]:
    """
    Сравнение относительного числового признака.
    """
    if not is_valid_number(query_value) or not is_valid_number(candidate_value):
        return 0.5, False

    q = float(query_value)
    c = float(candidate_value)
    diff = absolute_difference(q, c)

    if diff is None:
        return 0.5, False

    reference = max(abs(q), 1.0)

    if tolerance_percent is None:
        allowed = 0.0
    else:
        allowed = reference * float(tolerance_percent) / 100.0

    if diff <= allowed:
        return 1.0, False

    score = max(
        0.0,
        1.0 - (diff - allowed) / max(allowed, reference * 0.2, EPS),
    )

    return float(score), False


def compare_temp_relative(
    query_value: Any,
    candidate_value: Any,
    tolerance_percent: Optional[float],
) -> Tuple[float, bool]:
    """
    Сравнение рабочей температуры.
    """
    if not is_valid_number(query_value) or not is_valid_number(candidate_value):
        return 0.5, False

    q = float(query_value)
    c = float(candidate_value)
    diff = absolute_difference(q, c)

    if diff is None:
        return 0.5, False

    reference = max(abs(q), 1.0)

    if tolerance_percent is None:
        allowed = 0.0
    else:
        allowed = reference * float(tolerance_percent) / 100.0

    if diff <= allowed:
        return 1.0, False

    return 0.0, True


def compare_bool(
    query_value: Any,
    candidate_value: Any,
    importance: int,
) -> Tuple[float, bool]:
    """Сравнение булева признака."""
    q_valid = is_bool_field_present(query_value)
    c_valid = is_bool_field_present(candidate_value)

    if not q_valid or not c_valid:
        return 0.5, False

    q = parse_bool_synonyms(query_value)
    c = parse_bool_synonyms(candidate_value)

    if q is None or c is None:
        return 0.5, False

    if q == c:
        return 1.0, False

    hard_fail = importance >= CRITICAL_IMPORTANCE

    return 0.0, hard_fail


def compare_category_exact(
    query_value: Any,
    candidate_value: Any,
    importance: int,
) -> Tuple[float, bool]:
    """Точное сравнение категориального признака."""
    q_valid = not is_nullish_value(query_value)
    c_valid = not is_nullish_value(candidate_value)

    if not q_valid or not c_valid:
        return 0.5, False

    q = str(query_value).strip().lower()
    c = str(candidate_value).strip().lower()

    if q == c:
        return 1.0, False

    hard_fail = importance >= CRITICAL_IMPORTANCE

    return 0.0, hard_fail


def compare_category_soft(
    query_value: Any,
    candidate_value: Any,
    importance: int,
) -> Tuple[float, bool]:
    """Мягкое сравнение категориального признака."""
    q_valid = not is_nullish_value(query_value)
    c_valid = not is_nullish_value(candidate_value)

    if not q_valid or not c_valid:
        return 0.5, False

    q = str(query_value).strip().lower()
    c = str(candidate_value).strip().lower()

    if q == c:
        return 1.0, False

    return 0.25, False


def normalize_energy_class_safe(value: Any) -> Optional[str]:
    """Безопасная нормализация класса энергоэффективности."""
    if value is None:
        return None

    if is_nullish_value(value):
        return None

    normalized = normalize_energy_class_synonyms(value)

    if normalized:
        return normalized

    text = normalize_text(value)

    if not text:
        return None

    compact = re.sub(r"[^a-z+]", "", text)

    if not compact:
        return None

    matches = re.findall(r"([a-g])(\+*)", compact)

    if not matches:
        return None

    letter, plus = matches[0]

    return letter.upper() + plus


def energy_class_to_score(value: Any) -> Optional[float]:
    """Числовая оценка класса энергоэффективности."""
    canonical = normalize_energy_class_safe(value)

    if canonical is None:
        return None

    canonical = canonical.upper()

    if canonical not in ENERGY_CLASS_SCORE_MAP:
        match = re.fullmatch(r"([A-G])(\+{0,3})", canonical)

        if not match:
            return None

        canonical = match.group(1) + match.group(2)

    return ENERGY_CLASS_SCORE_MAP.get(canonical)


def compare_energy_class(
    query_value: Any,
    candidate_value: Any,
) -> Tuple[float, bool]:
    """Сравнение класса энергоэффективности."""
    q_score = energy_class_to_score(query_value)
    c_score = energy_class_to_score(candidate_value)

    if q_score is None or c_score is None:
        return 0.5, False

    if c_score >= q_score:
        return 1.0, False

    diff = q_score - c_score
    score = max(0.0, 1.0 - diff / 4.0)

    return float(score), False


def is_present_for_field(
    kind: str,
    query_value: Any,
    candidate_value: Any,
) -> bool:
    """Проверяет, что признак можно сравнить у двух товаров."""
    if kind == "bool":
        return is_bool_field_present(query_value) and is_bool_field_present(candidate_value)

    if kind in {"numeric_relative", "temp_relative"}:
        return is_valid_number(query_value) and is_valid_number(candidate_value)

    return not is_nullish_value(query_value) and not is_nullish_value(candidate_value)


def business_pair_score(
    query_row: pd.Series,
    candidate_row: pd.Series,
    ctx: BusinessContext,
) -> Dict[str, Any]:
    """
    Итоговый бизнес-score пары товаров.
    """
    total_weight = 0.0
    valid_weight = 0.0
    full_weighted_sum = 0.0
    valid_weighted_sum = 0.0

    hard_fail = False
    active_fields: List[str] = []
    valid_fields: List[str] = []
    missing_fields: List[str] = []
    hard_fail_fields: List[str] = []
    details: Dict[str, Dict[str, Any]] = {}

    for item in ctx.specs:
        field_name = item["Field"]
        kind = item["Kind"]
        importance = item["Importance"]
        tolerance = item["TolerancePercent"]
        weight = ctx.weights.get(field_name, 0.0)

        if weight <= WEIGHT_EPS:
            details[field_name] = {
                "component_score": None,
                "weight": 0.0,
                "hard_fail": False,
                "skipped": True,
                "missing": None,
                "reason": "zero_weight",
            }
            continue

        qv = query_row.get(field_name)
        cv = candidate_row.get(field_name)

        present = is_present_for_field(kind, qv, cv)

        if not present:
            component_score = 0.5
            fail = False
            missing = True
        else:
            missing = False

            if kind == "numeric_relative":
                component_score, fail = compare_numeric_relative(
                    qv,
                    cv,
                    tolerance,
                )
            elif kind == "temp_relative":
                component_score, fail = compare_temp_relative(
                    qv,
                    cv,
                    tolerance,
                )
            elif kind == "bool":
                component_score, fail = compare_bool(qv, cv, importance)
            elif kind == "category_exact":
                component_score, fail = compare_category_exact(qv, cv, importance)
            elif kind == "category_soft":
                component_score, fail = compare_category_soft(qv, cv, importance)
            elif kind == "energy_class":
                component_score, fail = compare_energy_class(qv, cv)
            else:
                component_score, fail = 0.5, False

        if fail and importance < CRITICAL_IMPORTANCE:
            fail = False

        total_weight += weight
        active_fields.append(field_name)

        if fail:
            hard_fail = True
            hard_fail_fields.append(field_name)

        if missing:
            missing_fields.append(field_name)
        else:
            valid_fields.append(field_name)
            valid_weight += weight
            valid_weighted_sum += weight * component_score

        full_weighted_sum += weight * component_score

        details[field_name] = {
            "component_score": float(component_score),
            "weight": float(weight),
            "hard_fail": bool(fail),
            "skipped": False,
            "missing": bool(missing),
            "importance": int(importance),
            "kind": kind,
        }

    if total_weight <= WEIGHT_EPS:
        return {
            "score": 0.5,
            "valid_score": None,
            "total_weight": 0.0,
            "valid_weight": 0.0,
            "confidence": 0.0,
            "hard_fail": False,
            "status": "no_business_features",
            "reason": "no_business_features",
            "active_fields": active_fields,
            "valid_fields": valid_fields,
            "missing_fields": missing_fields,
            "hard_fail_fields": hard_fail_fields,
            "component_details": details,
            "valid_field_count": 0,
            "core_valid_field_count": 0,
        }

    confidence = valid_weight / total_weight
    score = full_weighted_sum / total_weight

    if valid_weight > 0:
        valid_score = valid_weighted_sum / valid_weight
    else:
        valid_score = None

    if valid_weight <= WEIGHT_EPS:
        status = "no_valid_feature_data"
        reason = "no_feature_value_present_for_both_products"
    else:
        status = "ok"
        reason = None

    valid_field_count = len(valid_fields)
    core_valid_field_count = len(
        [field for field in valid_fields if field in CORE_TECHNICAL_FIELDS]
    )

    return {
        "score": float(score),
        "valid_score": float(valid_score) if valid_score is not None else None,
        "total_weight": float(total_weight),
        "valid_weight": float(valid_weight),
        "confidence": float(confidence),
        "hard_fail": bool(hard_fail),
        "status": status,
        "reason": reason,
        "active_fields": active_fields,
        "valid_fields": valid_fields,
        "missing_fields": missing_fields,
        "hard_fail_fields": hard_fail_fields,
        "component_details": details,
        "valid_field_count": int(valid_field_count),
        "core_valid_field_count": int(core_valid_field_count),
    }


def build_human_readable_reasons(
    scoring: Dict[str, Any],
    ctx: BusinessContext,
    max_items: int = 8,
) -> List[str]:
    """
    Человекочитаемое объяснение оценки пары.
    """
    details = scoring.get("component_details") or {}
    reasons: List[str] = []

    if scoring.get("status") == "no_business_features":
        return ["Нет ни одного признака с ненулевым весом — сравнение невозможно"]

    if scoring.get("status") == "no_valid_feature_data":
        return ["Нет ни одного признака, который можно сравнить у обеих позиций"]

    if scoring.get("hard_fail"):
        fields = scoring.get("hard_fail_fields", [])

        names = [
            ctx.field_to_name.get(field, field)
            for field in fields
        ]

        reasons.append(
            "Критическое несоответствие: " + ", ".join(names)
        )

    for field_name, component in details.items():
        if component.get("skipped") or component.get("missing"):
            continue

        if component.get("hard_fail"):
            continue

        score_value = component.get("component_score")

        if score_value is None:
            continue

        if float(score_value) >= 1.0:
            continue

        display_name = ctx.field_to_name.get(field_name, field_name)

        reasons.append(
            f"Отклонение: {display_name} "
            f"(оценка {float(score_value):.2f}, важность {component.get('importance', '-')})"
        )

    confidence = scoring.get("confidence")

    if confidence is not None and float(confidence) < 0.6:
        reasons.append(
            f"Низкая полнота сравнения: confidence {float(confidence):.2f}"
        )

    return reasons[:max_items]


def pair_score_by_business_rules(
    query_row: pd.Series,
    candidate_row: pd.Series,
    ctx: BusinessContext,
) -> float:
    """Точечный бизнес-score пары."""
    scoring = business_pair_score(
        query_row=query_row,
        candidate_row=candidate_row,
        ctx=ctx,
    )

    return float(scoring["score"])


def compute_pair_validity(
    query_row: pd.Series,
    candidate_row: pd.Series,
    ctx: BusinessContext,
) -> Dict[str, Any]:
    """Проверяет, можно ли сравнивать пару по техническим признакам."""
    valid_fields: List[str] = []
    missing_fields: List[str] = []
    core_valid_fields: List[str] = []
    core_available_fields: List[str] = []

    total_weight = 0.0
    valid_weight = 0.0
    core_available_weight = 0.0
    core_valid_weight = 0.0

    for item in ctx.specs:
        field_name = item["Field"]
        kind = item["Kind"]
        weight = ctx.weights.get(field_name, 0.0)

        if weight <= WEIGHT_EPS:
            continue

        qv = query_row.get(field_name)
        cv = candidate_row.get(field_name)

        present = is_present_for_field(kind, qv, cv)
        total_weight += weight

        if field_name in CORE_TECHNICAL_FIELDS:
            core_available_fields.append(field_name)
            core_available_weight += weight

        if present:
            valid_fields.append(field_name)
            valid_weight += weight

            if field_name in CORE_TECHNICAL_FIELDS:
                core_valid_fields.append(field_name)
                core_valid_weight += weight
        else:
            missing_fields.append(field_name)

    confidence = valid_weight / total_weight if total_weight > 0 else 0.0

    core_confidence = (
        core_valid_weight / core_available_weight
        if core_available_weight > 0
        else 0.0
    )

    required_core_count = min(2, len(core_available_fields)) if core_available_fields else 0

    is_evaluable = (
        len(valid_fields) >= 2
        and len(core_valid_fields) >= required_core_count
    )

    reason = None if is_evaluable else "insufficient_technical_data"

    return {
        "is_evaluable": bool(is_evaluable),
        "reason": reason,
        "valid_fields": valid_fields,
        "missing_fields": missing_fields,
        "core_valid_fields": core_valid_fields,
        "valid_field_count": len(valid_fields),
        "core_valid_field_count": len(core_valid_fields),
        "core_required_field_count": int(required_core_count),
        "total_weight": float(total_weight),
        "valid_weight": float(valid_weight),
        "confidence": float(confidence),
        "core_confidence": float(core_confidence),
    }


def df_analog_targets(df: pd.DataFrame) -> Set[str]:
    """Все id-цели из Analogs."""
    targets = set()

    for analog_list in df["analogs"]:
        if isinstance(analog_list, list):
            targets.update(
                str(a).strip()
                for a in analog_list
                if str(a).strip()
            )

    return targets


def build_analog_ground_truth(df: pd.DataFrame) -> Dict[str, Set[str]]:
    """Полный ground truth из поля Analogs."""
    valid_ids = set(df["id"].astype(str).tolist())
    ground_truth: Dict[str, Set[str]] = {}

    for row in df.itertuples(index=False):
        query_id = str(row.id)
        raw_analogs = row.analogs if hasattr(row, "analogs") else []
        analog_ids = set()

        for analog_id in raw_analogs:
            analog_id = str(analog_id).strip()

            if not analog_id:
                continue

            if analog_id == query_id:
                continue

            if analog_id not in valid_ids:
                continue

            analog_ids.add(analog_id)

        if analog_ids:
            ground_truth[query_id] = analog_ids

    return ground_truth


def validate_analogs_with_business_rules(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    ctx: BusinessContext,
    threshold: float = 0.60,
    min_confidence: float = 0.50,
) -> Dict[str, Any]:
    """Валидация Analogs бизнес-правилами."""
    df_indexed = df.set_index("id", drop=False)

    total_checked = 0
    passed = 0
    failed_hard_fail = 0
    failed_score = 0
    failed_no_valid_feature_data = 0
    failed_low_confidence = 0

    hard_fail_field_counts: Dict[str, int] = {}
    confidence_values = []
    score_values = []

    for query_id, analog_ids in ground_truth.items():
        if query_id not in df_indexed.index:
            continue

        query_row = df_indexed.loc[query_id]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        for analog_id in analog_ids:
            if analog_id not in df_indexed.index:
                continue

            candidate_row = df_indexed.loc[analog_id]

            if isinstance(candidate_row, pd.DataFrame):
                candidate_row = candidate_row.iloc[0]

            scoring = business_pair_score(query_row, candidate_row, ctx)

            total_checked += 1
            confidence = float(scoring.get("confidence", 0.0))
            score = float(scoring.get("score", 0.0))
            status = scoring.get("status")

            confidence_values.append(confidence)
            score_values.append(score)

            if status in {"no_business_features", "no_valid_feature_data"}:
                failed_no_valid_feature_data += 1
                continue

            if confidence < min_confidence:
                failed_low_confidence += 1
                continue

            if scoring.get("hard_fail"):
                failed_hard_fail += 1

                for field in scoring.get("hard_fail_fields", []):
                    hard_fail_field_counts[field] = hard_fail_field_counts.get(field, 0) + 1

                continue

            if score >= threshold:
                passed += 1
            else:
                failed_score += 1

    pass_rate = passed / max(total_checked, 1)
    evaluable_total = total_checked - failed_no_valid_feature_data - failed_low_confidence
    pass_rate_evaluable = passed / max(evaluable_total, 1)

    return {
        "threshold": float(threshold),
        "min_confidence": float(min_confidence),
        "total_checked": int(total_checked),
        "passed": int(passed),
        "failed": int(total_checked - passed),
        "failed_hard_fail": int(failed_hard_fail),
        "failed_score": int(failed_score),
        "failed_no_valid_feature_data": int(failed_no_valid_feature_data),
        "failed_low_confidence": int(failed_low_confidence),
        "evaluable_total": int(evaluable_total),
        "evaluable_rate": float(evaluable_total / max(total_checked, 1)),
        "pass_rate": float(pass_rate),
        "pass_rate_evaluable": float(pass_rate_evaluable),
        "mean_score": float(np.mean(score_values)) if score_values else 0.0,
        "mean_confidence": float(np.mean(confidence_values)) if confidence_values else 0.0,
        "hard_fail_field_counts": hard_fail_field_counts,
    }


def build_evaluable_ground_truth(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    ctx: BusinessContext,
) -> Dict[str, Any]:
    """Технически проверяемое подмножество Analogs."""
    df_indexed = df.set_index("id", drop=False)
    evaluable_ground_truth: Dict[str, Set[str]] = {}

    total_pairs = 0
    evaluable_pairs = 0
    uncheckable_pairs = 0

    examples_uncheckable: List[Dict[str, Any]] = []
    examples_evaluable: List[Dict[str, Any]] = []

    for query_id, analog_ids in ground_truth.items():
        if query_id not in df_indexed.index:
            continue

        query_row = df_indexed.loc[query_id]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        valid_analogs: Set[str] = set()

        for analog_id in analog_ids:
            if analog_id not in df_indexed.index:
                continue

            candidate_row = df_indexed.loc[analog_id]

            if isinstance(candidate_row, pd.DataFrame):
                candidate_row = candidate_row.iloc[0]

            validity = compute_pair_validity(query_row, candidate_row, ctx)
            total_pairs += 1

            if validity["is_evaluable"]:
                evaluable_pairs += 1
                valid_analogs.add(analog_id)

                if len(examples_evaluable) < 10:
                    examples_evaluable.append(
                        {
                            "query_id": query_id,
                            "analog_id": analog_id,
                            "confidence": validity["confidence"],
                            "valid_field_count": validity["valid_field_count"],
                            "core_valid_field_count": validity["core_valid_field_count"],
                        }
                    )
            else:
                uncheckable_pairs += 1

                if len(examples_uncheckable) < 20:
                    examples_uncheckable.append(
                        {
                            "query_id": query_id,
                            "analog_id": analog_id,
                            "confidence": validity["confidence"],
                            "valid_field_count": validity["valid_field_count"],
                            "core_valid_field_count": validity["core_valid_field_count"],
                        }
                    )

        if valid_analogs:
            evaluable_ground_truth[query_id] = valid_analogs

    stats = {
        "total_pairs": int(total_pairs),
        "evaluable_pairs": int(evaluable_pairs),
        "uncheckable_pairs": int(uncheckable_pairs),
        "evaluable_rate": float(evaluable_pairs / max(total_pairs, 1)),
        "queries_total": int(len(ground_truth)),
        "queries_with_evaluable_analogs": int(len(evaluable_ground_truth)),
    }

    return {
        "evaluable_ground_truth": evaluable_ground_truth,
        "stats": stats,
        "examples_uncheckable": examples_uncheckable,
        "examples_evaluable": examples_evaluable,
    }


def sample_ground_truth(
    ground_truth: Dict[str, Set[str]],
    n_queries: int = 300,
    random_state: int = 42,
) -> Dict[str, Set[str]]:
    """Случайная выборка запросов из ground truth."""
    rng = np.random.default_rng(random_state)
    ids = sorted(list(ground_truth.keys()))

    if len(ids) <= n_queries:
        return {qid: ground_truth[qid] for qid in ids}

    sampled_ids = rng.choice(ids, size=n_queries, replace=False).tolist()

    return {
        qid: ground_truth[qid]
        for qid in sampled_ids
        if qid in ground_truth
    }


def sample_random_negative_pairs(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    negatives_per_query: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Случайные негативные пары."""
    rng = np.random.default_rng(random_state)
    all_ids = df["id"].astype(str).tolist()
    id_set = set(all_ids)

    rows = []

    for query_id, true_ids in ground_truth.items():
        if query_id not in id_set:
            continue

        true_ids = {str(x) for x in true_ids if str(x) in id_set}
        candidates = [
            pid
            for pid in all_ids
            if pid != query_id and pid not in true_ids
        ]

        if not candidates:
            continue

        sampled = rng.choice(
            candidates,
            size=min(negatives_per_query, len(candidates)),
            replace=False,
        )

        for neg_id in sampled:
            rows.append(
                {
                    "query_id": query_id,
                    "candidate_id": str(neg_id),
                    "label": 0,
                }
            )

    return pd.DataFrame(rows)


def make_positive_pairs(ground_truth: Dict[str, Set[str]]) -> pd.DataFrame:
    """Положительные пары из ground truth."""
    rows = []

    for query_id, true_ids in ground_truth.items():
        for true_id in true_ids:
            rows.append(
                {
                    "query_id": query_id,
                    "candidate_id": str(true_id),
                    "label": 1,
                }
            )

    return pd.DataFrame(rows)


def evaluate_business_score_auc(
    df: pd.DataFrame,
    pair_df: pd.DataFrame,
    ctx: BusinessContext,
    max_pairs: Optional[int] = 30000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """AUROC бизнес-скоринга на positive/negative парах."""
    df_indexed = df.set_index("id", drop=False)
    pair_df = pair_df.copy()
    pair_df["query_id"] = pair_df["query_id"].astype(str)
    pair_df["candidate_id"] = pair_df["candidate_id"].astype(str)

    valid_rows = []

    for row in pair_df.itertuples(index=False):
        q_id = row.query_id
        c_id = row.candidate_id

        if q_id not in df_indexed.index:
            continue

        if c_id not in df_indexed.index:
            continue

        if q_id == c_id:
            continue

        qrow = df_indexed.loc[q_id]
        crow = df_indexed.loc[c_id]

        if isinstance(qrow, pd.DataFrame):
            qrow = qrow.iloc[0]

        if isinstance(crow, pd.DataFrame):
            crow = crow.iloc[0]

        validity = compute_pair_validity(qrow, crow, ctx)

        if not validity["is_evaluable"]:
            continue

        scoring = business_pair_score(qrow, crow, ctx)

        valid_rows.append(
            {
                "query_id": q_id,
                "candidate_id": c_id,
                "label": int(row.label),
                "score": float(scoring["score"]),
                "valid_score": float(scoring.get("valid_score") or 0.0),
                "hard_fail": bool(scoring["hard_fail"]),
            }
        )

    scored_df = pd.DataFrame(valid_rows)

    if max_pairs is not None and len(scored_df) > max_pairs:
        scored_df = scored_df.sample(n=max_pairs, random_state=random_state)

    if scored_df.empty:
        return {"status": "no_pairs", "n_pairs": 0}

    y_true = scored_df["label"].values
    y_score = scored_df["score"].values
    y_valid = scored_df["valid_score"].values

    result = {
        "status": "ok",
        "n_pairs": int(len(scored_df)),
        "n_positives": int(scored_df["label"].sum()),
        "n_negatives": int((scored_df["label"] == 0).sum()),
        "mean_positive_score": float(
            scored_df.loc[scored_df["label"] == 1, "score"].mean()
        ),
        "mean_negative_score": float(
            scored_df.loc[scored_df["label"] == 0, "score"].mean()
        ),
        "mean_positive_valid_score": float(
            scored_df.loc[scored_df["label"] == 1, "valid_score"].mean()
        ),
        "mean_negative_valid_score": float(
            scored_df.loc[scored_df["label"] == 0, "valid_score"].mean()
        ),
    }

    if scored_df["label"].nunique() == 2:
        result["roc_auc_score"] = float(roc_auc_score(y_true, y_score))
        result["roc_auc_valid_score"] = float(roc_auc_score(y_true, y_valid))
    else:
        result["roc_auc_score"] = None
        result["roc_auc_valid_score"] = None

    return result


def compute_analogs_source_quality(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    ctx: BusinessContext,
    threshold: float = 0.60,
) -> Dict[str, Any]:
    """Метрики качества источника Analogs."""
    evaluable_source = build_evaluable_ground_truth(df, ground_truth, ctx)
    evaluable_ground_truth = evaluable_source["evaluable_ground_truth"]
    evaluable_stats = evaluable_source["stats"]

    all_pairs_validation = validate_analogs_with_business_rules(
        df=df,
        ground_truth=ground_truth,
        ctx=ctx,
        threshold=threshold,
        min_confidence=0.0,
    )

    evaluable_pairs_validation = validate_analogs_with_business_rules(
        df=df,
        ground_truth=evaluable_ground_truth,
        ctx=ctx,
        threshold=threshold,
        min_confidence=0.0,
    )

    total_pairs = evaluable_stats["total_pairs"]
    evaluable_pairs = evaluable_stats["evaluable_pairs"]
    uncheckable_pairs = evaluable_stats["uncheckable_pairs"]

    passed_all = all_pairs_validation["passed"]
    passed_evaluable = evaluable_pairs_validation["passed"]

    metrics = {
        "threshold": float(threshold),
        "total_pairs": int(total_pairs),
        "evaluable_pairs": int(evaluable_pairs),
        "uncheckable_pairs": int(uncheckable_pairs),
        "evaluable_rate": float(evaluable_pairs / max(total_pairs, 1)),
        "uncheckable_rate": float(uncheckable_pairs / max(total_pairs, 1)),
        "passed_all": int(passed_all),
        "pass_rate_all": float(passed_all / max(total_pairs, 1)),
        "passed_evaluable": int(passed_evaluable),
        "pass_rate_evaluable": float(passed_evaluable / max(evaluable_pairs, 1)),
        "failed_score_all": int(all_pairs_validation["failed_score"]),
        "failed_hard_fail_all": int(all_pairs_validation["failed_hard_fail"]),
        "failed_no_valid_feature_data_all": int(
            all_pairs_validation["failed_no_valid_feature_data"]
        ),
        "failed_score_evaluable": int(evaluable_pairs_validation["failed_score"]),
        "failed_hard_fail_evaluable": int(evaluable_pairs_validation["failed_hard_fail"]),
        "mean_score_all": float(all_pairs_validation["mean_score"]),
        "mean_confidence_all": float(all_pairs_validation["mean_confidence"]),
        "mean_score_evaluable": float(evaluable_pairs_validation["mean_score"]),
        "mean_confidence_evaluable": float(evaluable_pairs_validation["mean_confidence"]),
    }

    return {
        "source_quality_metrics": metrics,
        "evaluable_ground_truth": evaluable_ground_truth,
        "all_pairs_validation": all_pairs_validation,
        "evaluable_pairs_validation": evaluable_pairs_validation,
        "evaluable_stats": evaluable_stats,
    }


def choose_analogs_validation_mode(source_quality: Dict[str, Any]) -> Dict[str, Any]:
    """
    Автоматический выбор режима использования Analogs.
    """
    MIN_EVALUABLE_RATE_FOR_VALIDATION = 0.60
    MIN_PASS_RATE_EVALUABLE_FOR_VALIDATION = 0.55
    WEAK_EVALUABLE_RATE = 0.45
    WEAK_PASS_RATE_EVALUABLE = 0.90

    use_true_analogs_validation = (
        source_quality["evaluable_rate"] >= MIN_EVALUABLE_RATE_FOR_VALIDATION
        and source_quality["pass_rate_evaluable"] >= MIN_PASS_RATE_EVALUABLE_FOR_VALIDATION
    )

    use_weak_analogs_source = (
        not use_true_analogs_validation
        and source_quality["evaluable_rate"] >= WEAK_EVALUABLE_RATE
        and source_quality["pass_rate_evaluable"] >= WEAK_PASS_RATE_EVALUABLE
    )

    if use_true_analogs_validation:
        selected_mode = "A_true_analogs_validation"
        reason = (
            "Analogs достаточно проверяем и согласован с бизнес-логикой — "
            "можно использовать как полноценный эталон."
        )
    elif use_weak_analogs_source:
        selected_mode = "B_business_heuristics_with_weak_evaluable_source"
        reason = (
            "Полный Analogs нельзя использовать как чистый эталон из-за низкой "
            "проверяемости, но среди технических пар качество высокое. "
            "Проверяемая часть используется как positive-сигнал, а не как эталон."
        )
    else:
        selected_mode = "B_business_heuristics"
        reason = (
            "Проверяемая доля и/или согласованность слишком низкие: "
            "Analogs используется только как positive-сигнал при калибровке допусков "
            "и не признаётся эталоном качества для метрик ранжирования."
        )

    return {
        "USE_TRUE_ANALOGS_VALIDATION": bool(use_true_analogs_validation),
        "USE_WEAK_ANALOGS_SOURCE": bool(use_weak_analogs_source),
        "selected_mode": selected_mode,
        "reason": reason,
        "thresholds": {
            "MIN_EVALUABLE_RATE_FOR_VALIDATION": MIN_EVALUABLE_RATE_FOR_VALIDATION,
            "MIN_PASS_RATE_EVALUABLE_FOR_VALIDATION": MIN_PASS_RATE_EVALUABLE_FOR_VALIDATION,
            "WEAK_EVALUABLE_RATE": WEAK_EVALUABLE_RATE,
            "WEAK_PASS_RATE_EVALUABLE": WEAK_PASS_RATE_EVALUABLE,
        },
        "source_quality_metrics": source_quality,
    }
