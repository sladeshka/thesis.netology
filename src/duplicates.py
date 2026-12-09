from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.normalization import parse_number

SIGNATURE_NUMERIC_FIELDS: List[tuple[str, int]] = [
    ("cooling_power_kw", 1),
    ("area_m2", 0),
    ("noise_indoor_db", 0),
]

_BRACKET_SUFFIX_RE = re.compile(r"\([^)]*\)")
_NON_ALNUM_RE = re.compile(r"[^a-zа-яё0-9]+")

DUPLICATE_COLUMNS = [
    "duplicate_group_id",
    "duplicate_group_size",
    "is_primary_card",
]

DUPLICATE_REPORT_SCOPES = {
    "target_category": "Целевая категория (сплит-системы и кондиционеры)",
    "full_catalog": "Весь каталог до фильтрации по категории",
}


def resolve_column(df: pd.DataFrame, field: str) -> Optional[str]:
    """
    Ищет колонку признака, поддерживая оба формата имён.
    """
    if field in df.columns:
        return field

    raw_col = f"raw_{field}"

    if raw_col in df.columns:
        return raw_col

    return None


def normalize_name_for_signature(value: Any) -> str:
    """
    Приводит название к виду, пригодному для сравнения.
    """
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip().lower()
    text = _BRACKET_SUFFIX_RE.sub("", text)
    text = _NON_ALNUM_RE.sub(" ", text)

    return " ".join(text.split())


def _format_rounded(value: Any, ndigits: int) -> str:
    """Округляет параметр до вида, чтобы 2.60 и 2.604 дали одно значение."""
    number = parse_number(value)

    if number is None:
        return "na"

    try:
        return f"{round(float(number), ndigits):g}"
    except (TypeError, ValueError):
        return "na"


def build_signature_series(df: pd.DataFrame) -> pd.Series:
    """
    Строит подпись карточки для каждой строки таблицы.
    """
    index = df.index

    if "normalized_name" in df.columns:
        names = df["normalized_name"]
    elif "name" in df.columns:
        names = df["name"]
    else:
        names = pd.Series([""] * len(df), index=index, dtype=object)

    signature = names.map(normalize_name_for_signature)

    for field, ndigits in SIGNATURE_NUMERIC_FIELDS:
        col = resolve_column(df, field)

        if col is None:
            signature = signature + "|na"
            continue

        values = df[col].map(parse_number)
        param_part = values.map(lambda v: _format_rounded(v, ndigits))

        signature = signature + "|" + param_part.astype(object)

    return signature.astype(object)


def build_card_signature(row: pd.Series) -> str:
    """
    Подпись карточки для одной строки.
    """
    return str(build_signature_series(row.to_frame().T).iloc[0])


def build_group_map(feature_df: pd.DataFrame) -> Dict[str, str]:
    """
    Соответствие product_id -> id логической группы (одному физическому товару).
    """
    signatures = build_signature_series(feature_df)

    unique_signatures = sorted(str(s) for s in signatures.unique())

    signature_to_group = {
        signature: f"group_{idx:05d}"
        for idx, signature in enumerate(unique_signatures)
    }

    return {
        str(pid): signature_to_group[str(sig)]
        for pid, sig in zip(feature_df["id"].astype(str), signatures)
    }


def annotate_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет колонки дедупликации.
    """
    group_map = build_group_map(df)

    out = df.copy()
    out["duplicate_group_id"] = out["id"].astype(str).map(group_map).fillna("")

    group_sizes = out["duplicate_group_id"].value_counts()

    out["duplicate_group_size"] = (
        out["duplicate_group_id"].map(group_sizes).fillna(1).astype(int)
    )

    out["is_primary_card"] = (
        out.sort_values(["duplicate_group_id", "id"])
        .groupby("duplicate_group_id")
        .cumcount()
        .eq(0)
        .astype(int)
    )

    return out.sort_index()


def build_duplicate_report(
        feature_df: pd.DataFrame,
        scope: str = "target_category",
) -> Dict[str, Any]:
    """
    Сводка по дублям.
    """
    group_map = build_group_map(feature_df)

    groups = pd.Series(list(group_map.values()), index=feature_df.index)
    sizes = groups.value_counts()

    n_cards = int(len(feature_df))
    n_groups = int(groups.nunique())
    n_singletons = int((sizes == 1).sum())

    return {
        "scope": scope,
        "scope_label": DUPLICATE_REPORT_SCOPES.get(scope, scope),
        "n_cards": n_cards,
        "n_groups": n_groups,
        "n_singleton_groups": n_singletons,
        "n_duplicated_groups": int((sizes > 1).sum()),
        "n_duplicated_cards": int(n_cards - n_singletons),
        "max_group_size": int(sizes.max()) if not sizes.empty else 1,
        "dup_share": float((n_cards - n_groups) / max(n_cards, 1)),
        "group_size_distribution": {
            str(int(size)): int(count)
            for size, count in sizes.value_counts().sort_index().items()
        },
    }


def top_groups_examples(
        feature_df: pd.DataFrame,
        top_n: int = 10,
) -> pd.DataFrame:
    """
    Примеры крупнейших групп дублей — для наглядности в EDA.
    """
    group_map = build_group_map(feature_df)

    df = feature_df.copy()
    df["duplicate_group_id"] = df["id"].astype(str).map(group_map)

    top_groups = df["duplicate_group_id"].value_counts().head(top_n)

    has_code = "code" in df.columns

    rows: List[Dict[str, Any]] = []

    for group_id, size in top_groups.items():
        group_df = df[df["duplicate_group_id"] == group_id]

        rows.append(
            {
                "duplicate_group_id": group_id,
                "group_size": int(size),
                "example_name": str(group_df.iloc[0].get("name", ""))[:120],
                "n_unique_codes": int(group_df["code"].nunique()) if has_code else 0,
                "group_id_list": list(group_df["id"].astype(str))[:5],
            }
        )

    return pd.DataFrame(rows)


def deduplicate_ranking(
        predicted_ids: Sequence[str],
        group_map: Dict[str, str],
        k: int,
) -> List[str]:
    """
    Оставляет в ранжировании по одному товару на логическую группу.
    """
    seen_groups = set()
    result: List[str] = []

    for pid in predicted_ids:
        group = group_map.get(str(pid), str(pid))

        if group in seen_groups:
            continue

        seen_groups.add(group)
        result.append(str(pid))

        if len(result) >= k:
            break

    return result


def group_aware_hit_rate_at_k(
        true_ids: Sequence[str],
        predicted_ids: Sequence[str],
        group_map: Dict[str, str],
        k: int,
) -> float:
    """
    HitRate@K, где попаданием считается совпадение логической группы.
    """
    true_groups = {group_map.get(str(pid), str(pid)) for pid in true_ids}
    top_k = predicted_ids[:k]
    predicted_groups = {group_map.get(str(pid), str(pid)) for pid in top_k}

    return float(bool(true_groups & predicted_groups))
