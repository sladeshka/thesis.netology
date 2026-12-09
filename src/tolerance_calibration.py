from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common import LOGGER, load_optional_json, save_json
from src.config import AnalogConfig
from src.normalization import (
    is_nullish_value,
    normalize_text,
    parse_bool_synonyms,
)
from src.scoring import (
    NON_TOLERANCE_KINDS,
    BusinessContext,
    build_analog_ground_truth,
    build_business_context,
    compute_analogs_source_quality,
    energy_class_to_score,
    evaluate_business_score_auc,
)

TOLERANCE_FIELDS = [
    "area_m2",
    "cooling_power_kw",
    "heating_power_kw",
    "noise_indoor_db",
    "min_operating_temp_c",
]

TOLERANCE_GRID = np.unique(np.round(np.arange(0.01, 1.01, 0.01), 2))

MAX_PAIRS_PER_SPLIT = 30000

FPR_LIMIT = 0.20
MIN_TPR_RECALL_PROTECTED = 0.98
PRECISION3_TARGET = 0.50
K_VALUES = (1, 3, 5)

TOLERANCE_FLOOR_PERCENT = {
    "area_m2": 15.0,
    "cooling_power_kw": 15.0,
    "heating_power_kw": 15.0,
    "noise_indoor_db": 40.0,
    "min_operating_temp_c": 30.0,
}


def get_business_fields(ctx: BusinessContext) -> List[str]:
    """Поля бизнес-контекста."""
    return [item["Field"] for item in ctx.specs]


def tolerance_applies_to_kind(kind: str) -> bool:
    """
    Применяется ли процентный допуск к признаку данного типа.
    """
    return kind not in NON_TOLERANCE_KINDS


def tolerance_applies_to_field(field_name: str, ctx: BusinessContext) -> bool:
    """Применяется ли процентный допуск к конкретному полю."""
    kind = ctx.field_to_kind.get(field_name, "")

    return tolerance_applies_to_kind(kind)


def _to_float(value: Any) -> Optional[float]:
    """Безопасный перевод в float."""
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    try:
        x = float(value)
    except Exception:
        return None

    if np.isnan(x):
        return None

    return x


def _numeric_pair_score(
    query_value: Any,
    candidate_value: Any,
    tolerance: float,
) -> Optional[float]:
    """Proxy-score числовой пары."""
    q = _to_float(query_value)
    c = _to_float(candidate_value)

    if q is None or c is None:
        return None

    if q == 0 and c == 0:
        return 1.0

    diff = abs(q - c) / max(abs(q), 1.0)
    tol = max(float(tolerance), 0.01)

    if diff <= tol:
        return 1.0

    return float(np.exp(-3.0 * (diff - tol) / tol))


def _bool_pair_score(
    query_value: Any,
    candidate_value: Any,
) -> Optional[float]:
    """Proxy-score булевой пары."""
    q = parse_bool_synonyms(query_value)
    c = parse_bool_synonyms(candidate_value)

    if q is None or c is None:
        return None

    return 1.0 if q == c else 0.0


def _category_pair_score(
    query_value: Any,
    candidate_value: Any,
) -> Optional[float]:
    """Proxy-score категориальной пары."""
    q_missing = is_nullish_value(query_value)
    c_missing = is_nullish_value(candidate_value)

    if q_missing and c_missing:
        return 0.5

    if q_missing or c_missing:
        return 0.0

    q = normalize_text(str(query_value)).strip().lower()
    c = normalize_text(str(candidate_value)).strip().lower()

    return 1.0 if q == c else 0.0


def _energy_class_pair_score(
    query_value: Any,
    candidate_value: Any,
) -> Optional[float]:
    """Proxy-score класса энергоэффективности."""
    q_score = energy_class_to_score(query_value)
    c_score = energy_class_to_score(candidate_value)

    q_missing = is_nullish_value(query_value)
    c_missing = is_nullish_value(candidate_value)

    if q_score is None or c_score is None:
        if q_missing and c_missing:
            return 0.5

        if q_missing or c_missing:
            return 0.0

        return None

    gap = max(0.0, q_score - c_score)

    if gap == 0.0:
        return 1.0

    return float(1.0 / (1.0 + gap))


def pair_business_score(
    query_row: pd.Series,
    candidate_row: pd.Series,
    ctx: BusinessContext,
) -> float:
    """
    Proxy business score для пары.
    """
    scores = []
    weights = []

    specs = getattr(ctx, "specs", [])
    field_to_kind = getattr(ctx, "field_to_kind", {})
    field_to_tolerance = getattr(ctx, "field_to_tolerance", {})

    for spec in specs:
        if isinstance(spec, dict):
            field_name = spec.get("Field")
            weight = spec.get("Weight", spec.get("weight", 1.0))
        else:
            field_name = getattr(spec, "Field", None)
            weight = getattr(spec, "Weight", getattr(spec, "weight", 1.0))

        if field_name is None:
            continue

        kind = field_to_kind.get(field_name, "")
        tol_percent = field_to_tolerance.get(field_name)

        tolerance = (
            float(tol_percent) / 100.0
            if tol_percent is not None
            else None
        )

        if kind in {"numeric_relative", "temp_relative"}:
            score = _numeric_pair_score(
                query_row.get(field_name),
                candidate_row.get(field_name),
                tolerance if tolerance is not None else 0.15,
            )
        elif kind == "bool":
            score = _bool_pair_score(
                query_row.get(field_name),
                candidate_row.get(field_name),
            )
        elif kind == "energy_class":
            score = _energy_class_pair_score(
                query_row.get(field_name),
                candidate_row.get(field_name),
            )
        else:
            score = _category_pair_score(
                query_row.get(field_name),
                candidate_row.get(field_name),
            )

        if score is None:
            continue

        try:
            weight = float(weight)
        except Exception:
            weight = 1.0

        if weight <= 0:
            weight = 1.0

        scores.append(float(score))
        weights.append(weight)

    if not scores:
        return 0.5

    weighted_score = sum(w * s for w, s in zip(weights, scores))
    total_weight = sum(weights)

    return float(weighted_score / total_weight)


def _load_evaluable_ground_truth(path: Path) -> Optional[Dict[str, set]]:
    """Читает evaluable ground truth из файла."""
    if not path.exists():
        return None

    raw = load_optional_json(path)

    if raw is None:
        return None

    if not isinstance(raw, dict):
        return None

    return {
        str(qid): set(str(x) for x in analogs)
        for qid, analogs in raw.items()
    }


def load_or_build_evaluable_ground_truth(
    feature_df: pd.DataFrame,
    ctx: BusinessContext,
    output_path: Path,
    threshold: float = 0.60,
) -> Dict[str, set]:
    """Читает или строит evaluable ground truth."""
    evaluable_ground_truth = _load_evaluable_ground_truth(output_path)

    if evaluable_ground_truth is not None:
        return evaluable_ground_truth

    LOGGER.info("Evaluable ground truth not found. Recomputing from raw ground truth...")

    ground_truth_all = build_analog_ground_truth(feature_df)
    LOGGER.info("All analog queries: %s", len(ground_truth_all))

    source_quality_result = compute_analogs_source_quality(
        df=feature_df,
        ground_truth=ground_truth_all,
        ctx=ctx,
        threshold=threshold,
    )

    evaluable_ground_truth = source_quality_result["evaluable_ground_truth"]

    save_json(
        {
            qid: sorted(list(analogs))
            for qid, analogs in evaluable_ground_truth.items()
        },
        output_path,
    )

    return evaluable_ground_truth


def _extract_pair_values(
    pair_df: pd.DataFrame,
    fields: List[str],
    records: Dict[str, pd.Series],
) -> pd.DataFrame:
    """Извлекает значения полей для пар."""
    records_out = []

    for _, pair in pair_df.iterrows():
        qid = str(pair["query_id"]).strip()
        cid = str(pair["candidate_id"]).strip()

        if qid == cid:
            continue

        qrow = records.get(qid)
        crow = records.get(cid)

        if qrow is None or crow is None:
            continue

        record = {
            "query_id": qid,
            "candidate_id": cid,
            "label": int(pair["label"]),
        }

        for field_name in fields:
            record[f"q_{field_name}"] = qrow.get(field_name)
            record[f"c_{field_name}"] = crow.get(field_name)

        records_out.append(record)

    return pd.DataFrame(records_out)


def build_pair_values(
    feature_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    fields: List[str],
) -> pd.DataFrame:
    """Строит таблицу значений полей для пар."""
    records = {
        str(row["id"]).strip(): row
        for _, row in feature_df.iterrows()
    }

    return _extract_pair_values(
        pair_df=pair_df,
        fields=fields,
        records=records,
    )


def numeric_diff_fraction(
    query_value: Any,
    candidate_value: Any,
) -> Optional[float]:
    """Относительная разница числовых признаков."""
    if query_value is None or candidate_value is None:
        return None

    if isinstance(query_value, bool) or isinstance(candidate_value, bool):
        return None

    try:
        q = float(query_value)
        c = float(candidate_value)
    except Exception:
        return None

    if np.isnan(q) or np.isnan(c):
        return None

    return abs(q - c) / max(abs(q), 1.0)


def bool_mismatch(
    query_value: Any,
    candidate_value: Any,
) -> Optional[int]:
    """Mismatch булевого признака."""
    q = parse_bool_synonyms(query_value)
    c = parse_bool_synonyms(candidate_value)

    if q is None or c is None:
        return None

    return int(q != c)


def category_mismatch(
    query_value: Any,
    candidate_value: Any,
) -> Optional[int]:
    """Mismatch категориального признака."""
    if is_nullish_value(query_value) or is_nullish_value(candidate_value):
        return None

    q = str(query_value).strip().lower()
    c = str(candidate_value).strip().lower()

    return int(q != c)


def energy_class_gap(
    query_value: Any,
    candidate_value: Any,
) -> Optional[float]:
    """Насколько кандидат хуже по энергоклассу."""
    q_score = energy_class_to_score(query_value)
    c_score = energy_class_to_score(candidate_value)

    if q_score is None or c_score is None:
        return None

    return float(max(0.0, q_score - c_score))


def _diff_function_for_kind(kind: str):
    """Функция difference по типу признака."""
    if kind in {"numeric_relative", "temp_relative"}:
        return numeric_diff_fraction

    if kind == "bool":
        return bool_mismatch

    if kind == "energy_class":
        return energy_class_gap

    return category_mismatch


def threshold_metrics_table(
    positive_diffs: List[float],
    negative_diffs: List[float],
    grid: np.ndarray,
) -> pd.DataFrame:
    """TPR/FPR/Youden по сетке порогов."""
    rows = []
    n_pos = len(positive_diffs)
    n_neg = len(negative_diffs)

    for tol in grid:
        if n_pos > 0:
            tpr = float(np.mean([d <= tol for d in positive_diffs]))
        else:
            tpr = 0.0

        if n_neg > 0:
            fpr = float(np.mean([d <= tol for d in negative_diffs]))
        else:
            fpr = 0.0

        rows.append(
            {
                "tolerance": float(tol),
                "tpr": tpr,
                "fpr": fpr,
                "youden_j": tpr - fpr,
            }
        )

    return pd.DataFrame(rows)


def select_best_tolerance(metrics_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Лучший tolerance по максимуму Youden J."""
    if metrics_df.empty:
        return None

    valid = metrics_df[np.isfinite(metrics_df["youden_j"])]

    if valid.empty:
        return None

    best_idx = valid["youden_j"].idxmax()

    return valid.loc[best_idx].to_dict()


def compute_auc(
    y_true: Any,
    diffs: Any,
) -> Optional[float]:
    """AUC, где меньший diff означает более позитивный сигнал."""
    y_true = np.asarray(y_true)
    diffs = np.asarray(diffs, dtype=float)

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None

    try:
        return float(roc_auc_score(y_true, -diffs))
    except Exception:
        return None


def build_config_with_recommended_tolerances(
    base_config: AnalogConfig,
    recommended_percent_by_field: Dict[str, float],
) -> AnalogConfig:
    """
    Копия конфига с обновлёнными допусками.

    Для признаков, где процентный допуск не применяется (булевы,
    категориальные, энергокласс), значение из карты отбрасывается:
    иначе в спецификацию попадает число, которое нигде не читается.
    """
    new_specs = []

    for spec in base_config.BUSINESS_CHARACTERISTICS:
        spec_copy = dict(spec)
        field_name = spec_copy["Field"]
        kind = spec_copy.get("Kind", "")

        if not tolerance_applies_to_kind(kind):
            spec_copy["TolerancePercent"] = None
            new_specs.append(spec_copy)
            continue

        if field_name in recommended_percent_by_field:
            tol = recommended_percent_by_field[field_name]

            if tol is not None and not pd.isna(tol):
                spec_copy["TolerancePercent"] = {
                    "$numberDecimal": f"{float(tol):.2f}"
                }

        new_specs.append(spec_copy)

    return replace(base_config, BUSINESS_CHARACTERISTICS=new_specs)


def choose_precision_limited_tolerance(
    field_long_df: pd.DataFrame,
    fpr_limit: float = FPR_LIMIT,
    objective: str = "tpr",
) -> Optional[float]:
    """Tolerance при ограничении FPR."""
    if field_long_df.empty:
        return None

    valid = field_long_df[field_long_df["fpr"] <= fpr_limit]

    if valid.empty:
        return None

    if objective == "tpr":
        valid = valid.sort_values(
            ["tpr", "tolerance"],
            ascending=[False, True],
        )
    elif objective == "youden":
        valid = valid.sort_values(
            ["youden_j", "tolerance"],
            ascending=[False, True],
        )
    else:
        raise ValueError("objective должен быть 'tpr' или 'youden'")

    return float(valid.iloc[0]["tolerance"])


def choose_recall_protected_tolerance(
    field_long_df: pd.DataFrame,
    min_tpr: float = MIN_TPR_RECALL_PROTECTED,
) -> Optional[float]:
    """Tolerance с защитой recall."""
    if field_long_df.empty:
        return None

    valid = field_long_df[field_long_df["tpr"] >= min_tpr]

    if valid.empty:
        return None

    valid = valid.sort_values(
        ["youden_j", "tolerance"],
        ascending=[False, True],
    )

    return float(valid.iloc[0]["tolerance"])


def _percent_to_fraction(value: Any) -> Optional[float]:
    """Процент в долю."""
    if value is None:
        return None

    if pd.isna(value):
        return None

    return float(value) / 100.0


def _floor_fraction_for_field(field_name: str) -> Optional[float]:
    """Бизнес-флор для поля."""
    value = TOLERANCE_FLOOR_PERCENT.get(field_name)

    return _percent_to_fraction(value)


def _policy_percent_by_field(
    summary_df: pd.DataFrame,
    column: str,
) -> Dict[str, float]:
    """
    Из summary-таблицы собирает field -> tolerance_percent.
    """
    result = {}

    if "kind" not in summary_df.columns:
        applicable = summary_df
    else:
        applicable = summary_df[
            summary_df["kind"].map(tolerance_applies_to_kind)
        ]

    for _, row in applicable.iterrows():
        value = row[column]

        if value is None:
            continue

        if pd.isna(value):
            continue

        result[row["field"]] = float(value) * 100.0

    return result


def build_policy_percent_by_field(
    summary_df: pd.DataFrame,
) -> Dict[str, Dict[str, float]]:
    """Строит словарь policy -> {field: tolerance_percent}."""
    policy_columns = {
        "current_business": "current_tolerance",
        "data_driven_youden": "data_driven_tolerance",
        "business_safe_floor": "business_safe_tolerance",
        "precision_limited_fpr_20": f"precision_limited_tolerance_fpr_{FPR_LIMIT:.2f}",
    }

    return {
        policy_name: _policy_percent_by_field(summary_df, column)
        for policy_name, column in policy_columns.items()
    }


def build_policy_contexts(
    config: AnalogConfig,
    policy_percent_by_field: Dict[str, Dict[str, float]],
) -> Dict[str, BusinessContext]:
    """BusinessContext для каждой политики."""
    policy_contexts = {}

    for policy_name, percent_by_field in policy_percent_by_field.items():
        policy_config = build_config_with_recommended_tolerances(
            config,
            percent_by_field,
        )

        policy_contexts[policy_name] = build_business_context(policy_config)

        LOGGER.info(
            "Policy context built: %s, fields_with_tolerance=%s",
            policy_name,
            len(percent_by_field),
        )

    return policy_contexts


def calibrate_field_tolerance(
    field_name: str,
    kind: str,
    pair_values_calibration: pd.DataFrame,
    pair_values_control: pd.DataFrame,
    ctx: BusinessContext,
    config: AnalogConfig,
    tolerance_grid: np.ndarray = TOLERANCE_GRID,
) -> Dict[str, Any]:
    """
    Калибровка tolerance по одному полю.
    """
    q_col = f"q_{field_name}"
    c_col = f"c_{field_name}"

    diff_fn = _diff_function_for_kind(kind)

    calib_diffs_raw = [
        diff_fn(qv, cv)
        for qv, cv in zip(
            pair_values_calibration[q_col],
            pair_values_calibration[c_col],
        )
    ]

    calib_valid_mask = [d is not None for d in calib_diffs_raw]
    calib_diffs = [d for d in calib_diffs_raw if d is not None]
    calib_labels = pair_values_calibration["label"].values[calib_valid_mask]

    control_diffs_raw = [
        diff_fn(qv, cv)
        for qv, cv in zip(
            pair_values_control[q_col],
            pair_values_control[c_col],
        )
    ]

    control_valid_mask = [d is not None for d in control_diffs_raw]
    control_diffs = [d for d in control_diffs_raw if d is not None]
    control_labels = pair_values_control["label"].values[control_valid_mask]

    positive_diffs = [d for d, y in zip(calib_diffs, calib_labels) if y == 1]
    negative_diffs = [d for d, y in zip(calib_diffs, calib_labels) if y == 0]

    control_positive_diffs = [d for d, y in zip(control_diffs, control_labels) if y == 1]
    control_negative_diffs = [d for d, y in zip(control_diffs, control_labels) if y == 0]

    current_tolerance_percent = ctx.field_to_tolerance.get(field_name)
    current_tolerance = (
        float(current_tolerance_percent) / 100.0
        if current_tolerance_percent is not None
        else None
    )

    metrics_df = threshold_metrics_table(
        positive_diffs=positive_diffs,
        negative_diffs=negative_diffs,
        grid=tolerance_grid,
    )

    if not metrics_df.empty:
        metrics_df.insert(0, "field", field_name)

    best = select_best_tolerance(metrics_df)

    pure_learned_tolerance = float(best["tolerance"]) if best is not None else None
    pure_learned_tpr = float(best["tpr"]) if best is not None else None
    pure_learned_fpr = float(best["fpr"]) if best is not None else None
    pure_learned_youden = float(best["youden_j"]) if best is not None else None

    calibration_auc = compute_auc(calib_labels, calib_diffs)

    if pure_learned_tolerance is None:
        recommended_tolerance = current_tolerance
    else:
        if current_tolerance is None:
            recommended_tolerance = pure_learned_tolerance
        else:
            recommended_tolerance = max(pure_learned_tolerance, current_tolerance)

    recommended_tolerance_percent = (
        float(recommended_tolerance) * 100.0
        if recommended_tolerance is not None
        else None
    )

    applies = tolerance_applies_to_kind(kind)

    if recommended_tolerance is not None and applies:
        recommended_retrieval_tolerance = float(
            max(
                config.RETRIEVAL_MIN_TOLERANCE_FRACTION,
                min(
                    config.RETRIEVAL_MAX_TOLERANCE_FRACTION,
                    recommended_tolerance * config.RETRIEVAL_TOLERANCE_MULTIPLIER,
                ),
            )
        )
    else:
        recommended_retrieval_tolerance = None

    if recommended_tolerance is not None:
        control_tpr_at_recommended = (
            float(np.mean([d <= recommended_tolerance for d in control_positive_diffs]))
            if len(control_positive_diffs) > 0
            else 0.0
        )

        control_fpr_at_recommended = (
            float(np.mean([d <= recommended_tolerance for d in control_negative_diffs]))
            if len(control_negative_diffs) > 0
            else 0.0
        )

        control_youden_at_recommended = (
            control_tpr_at_recommended - control_fpr_at_recommended
        )
    else:
        control_tpr_at_recommended = None
        control_fpr_at_recommended = None
        control_youden_at_recommended = None

    control_auc = compute_auc(control_labels, control_diffs)

    summary_row = {
        "field": field_name,
        "kind": kind,
        "tolerance_applies": applies,
        "n_calibration_positive_valid": int(len(positive_diffs)),
        "n_calibration_negative_valid": int(len(negative_diffs)),
        "n_control_positive_valid": int(len(control_positive_diffs)),
        "n_control_negative_valid": int(len(control_negative_diffs)),
        "current_tolerance": current_tolerance,
        "pure_learned_tolerance_youden": pure_learned_tolerance,
        "pure_learned_tpr": pure_learned_tpr,
        "pure_learned_fpr": pure_learned_fpr,
        "pure_learned_youden_j": pure_learned_youden,
        "calibration_auc": calibration_auc,
        "recommended_tolerance": recommended_tolerance,
        "recommended_tolerance_percent": recommended_tolerance_percent,
        "recommended_retrieval_tolerance": recommended_retrieval_tolerance,
        "control_tpr_at_recommended": control_tpr_at_recommended,
        "control_fpr_at_recommended": control_fpr_at_recommended,
        "control_youden_at_recommended": control_youden_at_recommended,
        "control_auc": control_auc,
    }

    control_validation_row = {
        "field": field_name,
        "kind": kind,
        "tolerance_applies": applies,
        "recommended_tolerance": recommended_tolerance,
        "control_tpr": control_tpr_at_recommended,
        "control_fpr": control_fpr_at_recommended,
        "control_youden_j": control_youden_at_recommended,
        "control_auc": control_auc,
    }

    return {
        "summary": summary_row,
        "long_df": metrics_df,
        "control_validation": control_validation_row,
    }


def build_extended_tolerance_summary(
    tolerance_calibration_summary_df: pd.DataFrame,
    tolerance_long_df: pd.DataFrame,
    fpr_limit: float = FPR_LIMIT,
    min_tpr: float = MIN_TPR_RECALL_PROTECTED,
) -> pd.DataFrame:
    """
    Расширенная summary-таблица по политикам.
    """
    out = tolerance_calibration_summary_df.copy()

    if "tolerance_applies" not in out.columns:
        out["tolerance_applies"] = out["kind"].map(tolerance_applies_to_kind)

    out["current_tolerance_percent"] = out["current_tolerance"] * 100.0
    out["data_driven_tolerance"] = out["pure_learned_tolerance_youden"]
    out["data_driven_tolerance_percent"] = out["data_driven_tolerance"] * 100.0

    def _business_safe_tolerance(row: pd.Series) -> Optional[float]:
        learned = row["data_driven_tolerance"]
        floor = _floor_fraction_for_field(row["field"])

        if not bool(row.get("tolerance_applies", True)):
            return None

        if pd.isna(learned):
            return floor

        if floor is None:
            return learned

        return max(float(learned), float(floor))

    out["business_safe_tolerance"] = out.apply(_business_safe_tolerance, axis=1)
    out["business_safe_tolerance_percent"] = out["business_safe_tolerance"] * 100.0

    precision_limited_col = f"precision_limited_tolerance_fpr_{fpr_limit:.2f}"

    def _precision_limited(row: pd.Series) -> Optional[float]:
        if not bool(row.get("tolerance_applies", True)):
            return None

        return choose_precision_limited_tolerance(
            field_long_df=tolerance_long_df[tolerance_long_df["field"] == row["field"]],
            fpr_limit=fpr_limit,
            objective="tpr",
        )

    def _recall_protected(row: pd.Series) -> Optional[float]:
        if not bool(row.get("tolerance_applies", True)):
            return None

        return choose_recall_protected_tolerance(
            field_long_df=tolerance_long_df[tolerance_long_df["field"] == row["field"]],
            min_tpr=min_tpr,
        )

    out[precision_limited_col] = out.apply(_precision_limited, axis=1)

    out[f"{precision_limited_col}_percent"] = out[precision_limited_col] * 100.0

    out["recall_protected_tolerance"] = out.apply(_recall_protected, axis=1)

    out["recall_protected_tolerance_percent"] = (
        out["recall_protected_tolerance"] * 100.0
    )

    return out.sort_values("field").reset_index(drop=True)


def evaluate_query_topk(
    query_id: str,
    ground_truth: Dict[str, set],
    feature_df: pd.DataFrame,
    ctx: BusinessContext,
    pair_score_fn,
    k_values: Tuple[int, ...] = K_VALUES,
) -> Optional[Dict[str, Any]]:
    """
    Top-k метрики для одного запроса.
    """
    query_id = str(query_id).strip()

    if query_id not in ground_truth:
        return None

    true_analogs = set(str(x).strip() for x in ground_truth[query_id])

    query_rows = feature_df[
        feature_df["id"].astype(str).str.strip() == query_id
    ]

    if query_rows.empty:
        return None

    query_row = query_rows.iloc[0]

    candidate_df = feature_df[
        feature_df["id"].astype(str).str.strip() != query_id
    ].copy()

    if candidate_df.empty:
        return None

    candidate_df["score"] = candidate_df.apply(
        lambda candidate_row: pair_score_fn(query_row, candidate_row, ctx),
        axis=1,
    )

    ranked_df = candidate_df.sort_values("score", ascending=False)

    top_ids = ranked_df.head(max(k_values))["id"].astype(str).str.strip().tolist()

    top1_id = top_ids[0] if top_ids else None
    top1_hit = int(top1_id in true_analogs) if top1_id is not None else 0

    mrr = 0.0

    for rank, candidate_id in enumerate(top_ids, start=1):
        if candidate_id in true_analogs:
            mrr = 1.0 / rank
            break

    row = {
        "query_id": query_id,
        "n_true_analogs": int(len(true_analogs)),
        "top1_hit": top1_hit,
        "mrr": mrr,
        "n_candidates": int(len(ranked_df)),
    }

    for k in k_values:
        top_k_ids = top_ids[:k]

        if not top_k_ids:
            row[f"recall@{k}"] = 0.0
            row[f"precision@{k}"] = 0.0
            continue

        true_in_top_k = len(set(top_k_ids) & true_analogs)

        row[f"recall@{k}"] = true_in_top_k / max(len(true_analogs), 1)
        row[f"precision@{k}"] = true_in_top_k / k

    return row


def shadow_validate_policies(
    feature_df: pd.DataFrame,
    ground_truth: Dict[str, set],
    policy_contexts: Dict[str, BusinessContext],
    pair_score_fn,
    k_values: Tuple[int, ...] = K_VALUES,
    max_queries: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Shadow validation политик на выборке запросов."""
    query_ids = sorted(ground_truth.keys())

    if max_queries is not None and len(query_ids) > max_queries:
        rng = np.random.default_rng(random_state)
        chosen = rng.choice(
            np.arange(len(query_ids)),
            size=max_queries,
            replace=False,
        )
        query_ids = [query_ids[i] for i in chosen]

    per_query_rows = []

    for query_id in query_ids:
        base_row = {"query_id": str(query_id)}

        for policy_name, ctx in policy_contexts.items():
            row = evaluate_query_topk(
                query_id=query_id,
                ground_truth=ground_truth,
                feature_df=feature_df,
                ctx=ctx,
                pair_score_fn=pair_score_fn,
                k_values=k_values,
            )

            if row is None:
                continue

            for key, value in row.items():
                if key == "query_id":
                    continue

                base_row[f"{policy_name}__{key}"] = value

        per_query_rows.append(base_row)

    per_query_df = pd.DataFrame(per_query_rows)

    if per_query_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    aggregate_rows = []

    for policy_name in policy_contexts.keys():
        prefix = f"{policy_name}__"

        if f"{prefix}top1_hit" not in per_query_df.columns:
            continue

        agg = {
            "policy": policy_name,
            "n_queries": int(per_query_df[f"{prefix}top1_hit"].notna().sum()),
            "top1_hit_rate": float(per_query_df[f"{prefix}top1_hit"].mean()),
            "mrr": float(per_query_df[f"{prefix}mrr"].mean()),
            "mean_n_candidates": float(per_query_df[f"{prefix}n_candidates"].mean()),
        }

        for k in k_values:
            agg[f"recall@{k}"] = float(per_query_df[f"{prefix}recall@{k}"].mean())
            agg[f"precision@{k}"] = float(per_query_df[f"{prefix}precision@{k}"].mean())

        aggregate_rows.append(agg)

    policy_comparison_df = pd.DataFrame(aggregate_rows).set_index("policy")

    return policy_comparison_df, per_query_df


def augment_policy_comparison_with_business_auc(
    policy_comparison_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    pair_control: pd.DataFrame,
    policy_contexts: Dict[str, BusinessContext],
    config: AnalogConfig,
) -> pd.DataFrame:
    """Добавляет business_auc в сравнение политик."""
    if policy_comparison_df.empty:
        return policy_comparison_df

    policy_comparison_df = policy_comparison_df.copy()

    for policy_name, ctx in policy_contexts.items():
        auc_result = evaluate_business_score_auc(
            df=feature_df,
            pair_df=pair_control,
            ctx=ctx,
            max_pairs=MAX_PAIRS_PER_SPLIT,
            random_state=config.RANDOM_STATE,
        )

        policy_comparison_df.loc[policy_name, "business_auc"] = (
            auc_result.get("roc_auc_score")
        )

    preferred_columns = [
        "n_queries",
        "business_auc",
        "top1_hit_rate",
        "mrr",
        "recall@1",
        "recall@3",
        "recall@5",
        "precision@1",
        "precision@3",
        "precision@5",
        "mean_n_candidates",
    ]

    columns = [column for column in preferred_columns if column in policy_comparison_df.columns]

    return policy_comparison_df[columns]


def select_best_policy(
    policy_comparison_df: pd.DataFrame,
    precision3_target: float = PRECISION3_TARGET,
) -> Tuple[pd.DataFrame, Optional[str], Dict[str, Any]]:
    """
    Выбор лучшей политики.
    """
    if policy_comparison_df.empty:
        return policy_comparison_df, None, {
            "best_policy": None,
            "reason": "policy_comparison_df is empty",
        }

    table = policy_comparison_df.copy()
    table.index.name = "policy"

    table["precision3_ok"] = table["precision@3"] >= precision3_target
    table["precision1_ok"] = table["precision@1"] >= 0.30

    table = table.sort_index()

    eligible_policies = table[table["precision3_ok"]]

    if not eligible_policies.empty:
        best_policy = eligible_policies["top1_hit_rate"].idxmax()
        constraint_satisfied = True
    else:
        best_policy = table["top1_hit_rate"].idxmax()
        constraint_satisfied = False

    table["is_best"] = table.index == best_policy

    best_policy_info = {
        "selection_rule": "max top1_hit_rate subject to precision@3 >= target",
        "precision3_target": precision3_target,
        "precision3_constraint_satisfied": bool(constraint_satisfied),
        "fallback_rule_applied": not bool(constraint_satisfied),
        "best_policy": best_policy,
        "policy_metrics": table.loc[best_policy].to_dict(),
    }

    return table, best_policy, best_policy_info


def business_tolerance_to_retrieval_fraction(
    tolerance_percent: Optional[float],
    config: AnalogConfig,
) -> Optional[float]:
    """Бизнес-допуск -> допуск retrieval-слоя."""
    if tolerance_percent is None:
        return None

    try:
        if pd.isna(tolerance_percent):
            return None
    except Exception:
        return None

    return float(
        max(
            config.RETRIEVAL_MIN_TOLERANCE_FRACTION,
            min(
                config.RETRIEVAL_MAX_TOLERANCE_FRACTION,
                float(tolerance_percent) / 100.0 * config.RETRIEVAL_TOLERANCE_MULTIPLIER,
            ),
        )
    )


def build_final_recommendations_df(
    tolerance_summary_extended_df: pd.DataFrame,
    final_ctx: BusinessContext,
    final_policy_name: str,
    all_fields: List[str],
    config: AnalogConfig,
) -> pd.DataFrame:
    """
    Итоговая таблица рекомендуемых допусков.
    """
    out = tolerance_summary_extended_df.copy()

    if "kind" not in out.columns:
        out["kind"] = out["field"].map(
            lambda field: final_ctx.field_to_kind.get(field, "")
        )

    out["tolerance_applies"] = out["kind"].map(tolerance_applies_to_kind)

    final_percent_map: Dict[str, Optional[float]] = {}
    final_fraction_map: Dict[str, Optional[float]] = {}
    final_retrieval_map: Dict[str, Optional[float]] = {}

    for field_name in all_fields:
        kind = final_ctx.field_to_kind.get(field_name, "")
        applies = tolerance_applies_to_kind(kind)

        if not applies:
            final_percent_map[field_name] = None
            final_fraction_map[field_name] = None
            final_retrieval_map[field_name] = None
            continue

        value = final_ctx.field_to_tolerance.get(field_name)

        if value is None:
            final_percent_map[field_name] = None
            final_fraction_map[field_name] = None
            final_retrieval_map[field_name] = None
            continue

        try:
            percent_value = float(value)
        except Exception:
            final_percent_map[field_name] = None
            final_fraction_map[field_name] = None
            final_retrieval_map[field_name] = None
            continue

        fraction_value = percent_value / 100.0

        final_percent_map[field_name] = percent_value
        final_fraction_map[field_name] = fraction_value
        final_retrieval_map[field_name] = business_tolerance_to_retrieval_fraction(
            percent_value,
            config,
        )

    out["best_policy"] = final_policy_name

    out["final_recommended_tolerance_percent"] = out["field"].map(final_percent_map)
    out["final_recommended_tolerance_fraction"] = out["field"].map(final_fraction_map)
    out["final_retrieval_tolerance_fraction"] = out["field"].map(final_retrieval_map)

    ordered_columns = [
        column
        for column in [
            "field",
            "kind",
            "tolerance_applies",
            "best_policy",
            "current_tolerance",
            "current_tolerance_percent",
            "pure_learned_tolerance_youden",
            "data_driven_tolerance",
            "data_driven_tolerance_percent",
            "business_safe_tolerance",
            "business_safe_tolerance_percent",
            f"precision_limited_tolerance_fpr_{FPR_LIMIT:.2f}",
            f"precision_limited_tolerance_fpr_{FPR_LIMIT:.2f}_percent",
            "recall_protected_tolerance",
            "recall_protected_tolerance_percent",
            "final_recommended_tolerance_percent",
            "final_recommended_tolerance_fraction",
            "final_retrieval_tolerance_fraction",
        ]
        if column in out.columns
    ]

    remaining_columns = [column for column in out.columns if column not in ordered_columns]

    out = out[ordered_columns + remaining_columns]

    return out.reset_index(drop=True)


def build_analysis_plan(
    query_split: Any,
    manifest: Any,
    final_policy_name: str,
    selected_retrieval_weights: Dict[str, Any],
    policy_selection_table: pd.DataFrame,
    config: AnalogConfig,
    gt_variant: str = "evaluable",
) -> Dict[str, Any]:
    """План анализа после фиксации политики."""
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_version": config.VERSION,
        "split_version": query_split.version,
        "split_fingerprint": query_split.fingerprint,
        "manifest_fingerprint": manifest.fingerprint,
        "policy_name": final_policy_name,
        "tolerance_calibrated_on": "calibration split",
        "policy_and_weights_selected_on": "selection split",
        "final_report_on": "holdout split",
        "selected_retrieval_weights": selected_retrieval_weights,
        "policy_comparison_selection": policy_selection_table.reset_index().to_dict(
            orient="records"
        ),
        "ground_truth_variant": gt_variant,
        "ground_truth_note": (
            "Целевой набор — технически проверяемое evaluable-подмножество поля Analogs."
        ),
    }


def save_analysis_plan(
    plan: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Сохраняет план анализа."""
    return save_json(plan, output_path)
