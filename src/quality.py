from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common import LOGGER
from src.normalization import (
    NUMERIC_PARSERS,
    detect_power_unit,
    is_nullish_value,
    normalize_color,
    normalize_energy_class,
    normalize_refrigerant_synonyms,
    normalize_text,
    parse_bool_synonyms,
    parse_number,
)
from src.scoring import BusinessContext

POSITIVE_NUMERIC_FIELDS = {
    "area_m2",
    "cooling_power_kw",
    "heating_power_kw",
    "noise_indoor_db",
}

NUMERIC_KINDS = {"numeric_relative", "temp_relative"}


def raw_clean_value_by_field(field_name: str, raw_value: Any, ctx: BusinessContext) -> Any:
    """Нормализует сырое значение по типу признака."""
    if is_nullish_value(raw_value):
        return None

    kind = ctx.field_to_kind.get(field_name, "")

    if kind == "bool":
        return parse_bool_synonyms(raw_value)

    if field_name in NUMERIC_PARSERS:
        return NUMERIC_PARSERS[field_name](raw_value)

    if field_name == "color_inner_body":
        return normalize_color(raw_value)

    if field_name == "refrigerant":
        return normalize_refrigerant_synonyms(raw_value)

    if field_name == "energy_class":
        return normalize_energy_class(raw_value)

    return None


def raw_value_status(field_name: str, raw_value: Any, ctx: BusinessContext) -> str:
    """Статус сырого значения: nullish / valid / unparsed / out_of_range."""
    if is_nullish_value(raw_value):
        return "nullish"

    kind = ctx.field_to_kind.get(field_name, "")

    if kind == "bool":
        parsed = parse_bool_synonyms(raw_value)
        return "valid" if parsed is not None else "unparsed"

    if field_name in NUMERIC_PARSERS:
        parsed_number = parse_number(raw_value)
        if parsed_number is None:
            return "unparsed"

        parsed = NUMERIC_PARSERS[field_name](raw_value)
        return "valid" if parsed is not None else "out_of_range"

    parsed = raw_clean_value_by_field(field_name, raw_value, ctx)
    return "valid" if parsed is not None else "unrecognized"


def build_raw_quality_table(
    raw_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
) -> pd.DataFrame:
    """Качество сырых значений по каждому признаку."""
    rows = []

    for field_name in fields:
        raw_col = f"raw_{field_name}"
        if raw_col not in raw_profiles.columns:
            continue

        series = raw_profiles[raw_col]
        status = series.map(lambda x: raw_value_status(field_name, x, ctx))

        total = len(series)
        nullish = int(status.eq("nullish").sum())
        valid = int(status.eq("valid").sum())
        garbage = total - nullish - valid

        rows.append(
            {
                "field": field_name,
                "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                "kind": ctx.field_to_kind.get(field_name, ""),
                "total": total,
                "nullish": nullish,
                "valid": valid,
                "garbage_or_unparsed": garbage,
                "valid_share": valid / max(total, 1),
                "nullish_share": nullish / max(total, 1),
                "garbage_share": garbage / max(total, 1),
            }
        )

    return pd.DataFrame(rows)


def build_raw_garbage_examples(
    raw_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
    top_n: int = 15,
) -> pd.DataFrame:
    """Топ мусорных сырых значений по каждому признаку."""
    rows = []

    for field_name in fields:
        raw_col = f"raw_{field_name}"
        if raw_col not in raw_profiles.columns:
            continue

        series = raw_profiles[raw_col]
        status = series.map(lambda x: raw_value_status(field_name, x, ctx))
        mask = status.map(lambda s: s not in {"valid", "nullish"})

        if not mask.any():
            continue

        garbage_values = (
            series[mask]
            .astype(object)
            .map(lambda x: str(x).strip()[:160])
            .replace("", "<empty>")
            .value_counts()
            .head(top_n)
        )

        for value, count in garbage_values.items():
            rows.append(
                {
                    "field": field_name,
                    "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                    "raw_garbage_value": value,
                    "count": int(count),
                    "share_of_all": count / max(len(series), 1),
                }
            )

    return pd.DataFrame(rows)


def build_raw_top_values(
    raw_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
    top_n: int = 15,
) -> pd.DataFrame:
    """Топ сырых значений по каждому признаку."""
    rows = []

    for field_name in fields:
        raw_col = f"raw_{field_name}"
        if raw_col not in raw_profiles.columns:
            continue

        series = raw_profiles[raw_col]

        value_counts = (
            series
            .astype(object)
            .map(lambda x: "<nullish>" if is_nullish_value(x) else str(x).strip()[:160])
            .value_counts()
            .head(top_n)
        )

        for value, count in value_counts.items():
            rows.append(
                {
                    "field": field_name,
                    "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                    "raw_value": value,
                    "count": int(count),
                    "share_of_all": count / max(len(series), 1),
                }
            )

    return pd.DataFrame(rows)


def detect_raw_power_unit_tag(value: Any) -> str:
    """Тег представления сырого значения мощности."""
    if is_nullish_value(value):
        return "nullish"

    if isinstance(value, bool):
        return "bool"

    if isinstance(value, (int, float)):
        return "number"

    text = normalize_text(value)
    if not text:
        return "empty"

    unit = detect_power_unit(value)
    if unit:
        return f"unit_{unit}"

    if re.search(r"\d", text):
        return "string_number_without_unit"

    return "string_garbage"


def build_raw_power_unit_table(
    raw_profiles: pd.DataFrame,
    field_name: str,
    example_n: int = 3,
) -> pd.DataFrame:
    """Распределение типов сырых значений мощности с примерами."""
    raw_col = f"raw_{field_name}"
    if raw_col not in raw_profiles.columns:
        return pd.DataFrame()

    series = raw_profiles[raw_col]

    tags = []
    examples = []

    for value in series:
        tag = detect_raw_power_unit_tag(value)
        tags.append(tag)
        examples.append(
            "<nullish>" if is_nullish_value(value) else str(value)[:160]
        )

    df = pd.DataFrame({"tag": tags, "raw_example": examples})

    counts = df["tag"].value_counts().reset_index()
    counts.columns = ["tag", "count"]
    counts["share"] = counts["count"] / max(len(df), 1)

    example_df = (
        df[df["tag"] != "nullish"]
        .groupby("tag", group_keys=False)
        .head(example_n)
    )

    result = counts.merge(example_df, on="tag", how="left")

    if "raw_example_x" in result.columns:
        result["raw_example"] = result["raw_example_x"].fillna(result.get("raw_example_y"))
        result = result.drop(columns=[c for c in ("raw_example_x", "raw_example_y") if c in result.columns])

    result.insert(0, "field", field_name)

    return result.sort_values("count", ascending=False).reset_index(drop=True)


def build_numeric_before_after_stats(
    raw_profiles: pd.DataFrame,
    field_name: str,
    ctx: BusinessContext,
) -> pd.DataFrame:
    """Сравнение распределений до и после нормализации."""
    raw_col = f"raw_{field_name}"
    if raw_col not in raw_profiles.columns:
        return pd.DataFrame()

    series = raw_profiles[raw_col]
    raw_number = series.map(parse_number)
    normalized = series.map(lambda x: raw_clean_value_by_field(field_name, x, ctx))

    raw_number_valid = raw_number.dropna()
    normalized_valid = normalized.dropna()

    percentiles = [p / 100 for p in (0, 5, 25, 50, 75, 95, 100)]

    raw_stats = (
        raw_number_valid.describe(percentiles=percentiles).to_dict()
        if not raw_number_valid.empty
        else {}
    )
    norm_stats = (
        normalized_valid.describe(percentiles=percentiles).to_dict()
        if not normalized_valid.empty
        else {}
    )

    stat_map = [
        ("count", "count"),
        ("min", "min"),
        ("5%", "p05"),
        ("25%", "p25"),
        ("50%", "median"),
        ("75%", "p75"),
        ("95%", "p95"),
        ("max", "max"),
    ]

    rows = []

    for key, label in stat_map:
        rows.append(
            {
                "field": field_name,
                "stat": label,
                "raw_parse_number": raw_stats.get(key),
                "normalized": norm_stats.get(key),
            }
        )

    rows.append(
        {
            "field": field_name,
            "stat": "raw_zero_or_negative_count",
            "raw_parse_number": (
                int((raw_number_valid <= 0).sum())
                if field_name in POSITIVE_NUMERIC_FIELDS and not raw_number_valid.empty
                else None
            ),
            "normalized": None,
        }
    )

    rows.append(
        {
            "field": field_name,
            "stat": "raw_unparsed_or_out_of_range_count",
            "raw_parse_number": int(
                (normalized.isna() & ~series.map(is_nullish_value)).sum()
            ),
            "normalized": None,
        }
    )

    return pd.DataFrame(rows)


def clean_value_status(field_name: str, value: Any, ctx: BusinessContext) -> str:
    """Статус нормализованного значения."""
    if is_nullish_value(value):
        return "nullish"

    kind = ctx.field_to_kind.get(field_name, "")

    if kind == "bool":
        parsed = parse_bool_synonyms(value)
        return "valid" if parsed is not None else "unparsed"

    if field_name in NUMERIC_PARSERS:
        try:
            is_number = value is not None and not pd.isna(value)
        except Exception:
            is_number = value is not None

        return "valid" if is_number else "unparsed"

    return "valid" if value is not None else "unparsed"


def build_clean_quality_table(
    clean_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
) -> pd.DataFrame:
    """Качество нормализованных значений по каждому признаку."""
    rows = []

    for field_name in fields:
        if field_name not in clean_profiles.columns:
            continue

        series = clean_profiles[field_name]
        status = series.map(lambda x: clean_value_status(field_name, x, ctx))

        total = len(series)
        nullish = int(status.eq("nullish").sum())
        valid = int(status.eq("valid").sum())
        garbage = total - nullish - valid

        rows.append(
            {
                "field": field_name,
                "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                "kind": ctx.field_to_kind.get(field_name, ""),
                "total": total,
                "nullish": nullish,
                "valid": valid,
                "garbage_or_unparsed": garbage,
                "valid_share": valid / max(total, 1),
                "nullish_share": nullish / max(total, 1),
                "garbage_share": garbage / max(total, 1),
            }
        )

    return pd.DataFrame(rows)


def build_quality_before_after_table(
    raw_quality: pd.DataFrame,
    clean_quality: pd.DataFrame,
    fields: List[str],
) -> pd.DataFrame:
    """Сравнительная таблица качества: до нормализации и после."""
    field_order = {field: idx for idx, field in enumerate(fields)}

    raw_cmp = raw_quality[[
        "field",
        "characteristic_name",
        "total",
        "valid_share",
        "nullish_share",
        "garbage_share",
    ]].rename(columns={
        "characteristic_name": "raw_characteristic_name",
        "total": "raw_total",
        "valid_share": "raw_valid_share",
        "nullish_share": "raw_nullish_share",
        "garbage_share": "raw_garbage_share",
    })

    clean_cmp = clean_quality[[
        "field",
        "characteristic_name",
        "total",
        "valid_share",
        "nullish_share",
        "garbage_share",
    ]].rename(columns={
        "characteristic_name": "clean_characteristic_name",
        "total": "clean_total",
        "valid_share": "clean_valid_share",
        "nullish_share": "clean_nullish_share",
        "garbage_share": "clean_garbage_share",
    })

    quality_comparison_df = raw_cmp.merge(
        clean_cmp,
        on="field",
        how="outer",
    )

    quality_comparison_df["characteristic_name"] = (
        quality_comparison_df["clean_characteristic_name"]
        .fillna(quality_comparison_df["raw_characteristic_name"])
    )

    quality_comparison_df["_order"] = (
        quality_comparison_df["field"]
        .map(field_order)
        .fillna(len(fields))
    )

    quality_comparison_df = (
        quality_comparison_df
        .sort_values(["_order", "field"])
        .drop(columns=["_order"])
    )

    for col in ["valid_share", "nullish_share", "garbage_share"]:
        quality_comparison_df[f"delta_{col}"] = (
            quality_comparison_df[f"clean_{col}"]
            - quality_comparison_df[f"raw_{col}"]
        ).fillna(0.0)

    return quality_comparison_df


def _is_valid_clean(value: Any) -> bool:
    """Значение прошло нормализацию и пригодно к сравнению."""
    if value is None:
        return False

    if isinstance(value, float) and pd.isna(value):
        return False

    if isinstance(value, str):
        return not is_nullish_value(value)

    return True


def _compare_key(value: Any) -> str:
    """
    Ключ сравнения значений.
    """
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip().lower()


def _prepare_alignment_frame(
    raw_profiles: pd.DataFrame,
    clean_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
) -> Tuple[pd.DataFrame, List[str]]:
    """Сопоставляет сырые и очищенные профили по id."""
    for frame_name, frame in (
        ("raw_profiles", raw_profiles),
        ("clean_profiles", clean_profiles),
    ):
        if "id" not in frame.columns:
            raise ValueError(f"В {frame_name} нет колонки 'id' — сопоставление невозможно")

    available_fields = [
        field
        for field in fields
        if f"raw_{field}" in raw_profiles.columns and field in clean_profiles.columns
    ]

    missing_fields = [field for field in fields if field not in available_fields]

    if missing_fields:
        LOGGER.warning(
            "Канонизация: пропущены поля без пары raw/clean: %s",
            missing_fields,
        )

    if not available_fields:
        raise ValueError(
            "Ни одно поле не имеет пары (raw_<field>, <field>) в обеих таблицах. "
            "Проверь, что clean_profiles содержит нормализованные колонки, "
            "а raw_profiles — колонки с префиксом raw_."
        )

    raw_slim = raw_profiles[["id"] + [f"raw_{f}" for f in available_fields]].copy()
    clean_slim = clean_profiles[["id"] + available_fields].copy()

    raw_slim["id"] = raw_slim["id"].astype(str).str.strip()
    clean_slim["id"] = clean_slim["id"].astype(str).str.strip()

    n_raw_duplicated = int(raw_slim["id"].duplicated().sum())
    n_clean_duplicated = int(clean_slim["id"].duplicated().sum())

    if n_raw_duplicated or n_clean_duplicated:
        LOGGER.warning(
            "Канонизация: схлопнуты дубли id (raw=%d, clean=%d)",
            n_raw_duplicated,
            n_clean_duplicated,
        )

    raw_slim = raw_slim.drop_duplicates(subset="id", keep="first")
    clean_slim = clean_slim.drop_duplicates(subset="id", keep="first")

    aligned = clean_slim.merge(raw_slim, on="id", how="inner", sort=False)

    LOGGER.info(
        "Канонизация: raw=%d, clean=%d, сопоставлено по id=%d, полей=%d",
        len(raw_slim),
        len(clean_slim),
        len(aligned),
        len(available_fields),
    )

    if aligned.empty:
        raise ValueError(
            "После inner join по id не осталось ни одной строки. "
            "Проверь, что raw_profiles_core построен на тех же id, что и core_df."
        )

    return aligned, available_fields


def build_canonicalization_table(
    raw_profiles: pd.DataFrame,
    clean_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
) -> pd.DataFrame:
    """
    Показывает реальный эффект нормализации.
    """
    aligned, available_fields = _prepare_alignment_frame(
        raw_profiles=raw_profiles,
        clean_profiles=clean_profiles,
        fields=fields,
        ctx=ctx,
    )

    rows = []

    for field_name in available_fields:
        raw_col = f"raw_{field_name}"

        raw_series = aligned[raw_col]
        clean_series = aligned[field_name]

        raw_present = raw_series.map(lambda x: not is_nullish_value(x))
        clean_present = clean_series.map(_is_valid_clean)

        both_present = raw_present & clean_present

        n_raw_present = int(raw_present.sum())
        n_clean_present = int(clean_present.sum())
        n_comparable = int(both_present.sum())

        comparable_raw = raw_series[both_present]
        comparable_clean = clean_series[both_present]

        n_raw_distinct = int(
            comparable_raw.map(_compare_key).nunique()
        )
        n_clean_distinct = int(
            comparable_clean.map(_compare_key).nunique()
        )

        kind = ctx.field_to_kind.get(field_name, "")

        if kind in NUMERIC_KINDS:
            raw_numeric = comparable_raw.map(parse_number).astype(float)
            clean_numeric = pd.to_numeric(comparable_clean, errors="coerce").astype(float)

            changed_mask = ~np.isclose(
                raw_numeric.to_numpy(dtype=float),
                clean_numeric.to_numpy(dtype=float),
                equal_nan=True,
                rtol=1e-9,
                atol=1e-9,
            )

            n_unit_normalized = int(changed_mask.sum())
            n_changed = n_unit_normalized
        else:
            raw_key = comparable_raw.map(_compare_key).to_numpy()
            clean_key = comparable_clean.map(_compare_key).to_numpy()

            n_unit_normalized = 0
            n_changed = int((raw_key != clean_key).sum())

        rows.append(
            {
                "field": field_name,
                "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                "kind": kind,
                "n_comparable": n_comparable,
                "n_raw_present": n_raw_present,
                "n_clean_present": n_clean_present,
                "n_raw_distinct": n_raw_distinct,
                "n_clean_distinct": n_clean_distinct,
                "compression_ratio": n_clean_distinct / max(n_raw_distinct, 1),
                "n_unit_normalized": n_unit_normalized,
                "n_changed": n_changed,
                "share_changed": n_changed / max(n_comparable, 1),
            }
        )

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    field_order = {field: idx for idx, field in enumerate(available_fields)}

    result["_order"] = result["field"].map(field_order)

    return (
        result.sort_values(["_order", "field"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )


def build_top_canonicalization_examples(
    raw_profiles: pd.DataFrame,
    clean_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
    top_n: int = 12,
) -> pd.DataFrame:
    """Конкретные примеры: как сырое значение превратилось в каноническое."""
    aligned, available_fields = _prepare_alignment_frame(
        raw_profiles=raw_profiles,
        clean_profiles=clean_profiles,
        fields=fields,
        ctx=ctx,
    )

    rows = []

    for field_name in available_fields:
        kind = ctx.field_to_kind.get(field_name, "")

        if kind in NUMERIC_KINDS:
            continue

        raw_col = f"raw_{field_name}"

        frame = pd.DataFrame(
            {
                "raw": aligned[raw_col].astype(object),
                "clean": aligned[field_name].astype(object),
            }
        )

        frame = frame[
            frame["raw"].map(lambda x: not is_nullish_value(x))
            & frame["clean"].map(_is_valid_clean)
        ]

        if frame.empty:
            continue

        frame["raw"] = frame["raw"].astype(str).str.strip()

        grouped = (
            frame.groupby(["raw", "clean"], sort=False)
            .size()
            .reset_index(name="count")
        )

        raw_to_many = (
            grouped.groupby("raw")["clean"]
            .nunique()
            .sort_values(ascending=False)
        )

        interesting = raw_to_many.head(top_n).index

        for raw_value in interesting:
            targets = grouped[grouped["raw"] == raw_value]

            rows.append(
                {
                    "field": field_name,
                    "characteristic_name": ctx.field_to_name.get(field_name, field_name),
                    "raw_value": str(raw_value)[:120],
                    "canonical_values": ", ".join(
                        str(x) for x in targets["clean"].tolist()
                    )[:200],
                    "n_total": int(targets["count"].sum()),
                }
            )

    return pd.DataFrame(rows)
