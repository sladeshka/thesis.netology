import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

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


def raw_clean_value_by_field(field_name: str, raw_value: Any, ctx: BusinessContext) -> Any:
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
        garbage = int(total - nullish - valid)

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
    raw_col = f"raw_{field_name}"
    if raw_col not in raw_profiles.columns:
        return pd.DataFrame()

    series = raw_profiles[raw_col]

    tags = []
    examples = []

    for value in series:
        tag = detect_raw_power_unit_tag(value)
        tags.append(tag)
        examples.append(str(value)[:160] if not is_nullish_value(value) else "<nullish>")

    df = pd.DataFrame({"tag": tags, "raw_example": examples})
    counts = df["tag"].value_counts().reset_index()
    counts.columns = ["tag", "count"]
    counts["share"] = counts["count"] / max(len(df), 1)

    example_df = df[df["tag"] != "nullish"].groupby("tag", group_keys=False).head(example_n)

    result = counts.merge(example_df, on="tag", how="left", suffixes=("", "_example"))
    result.insert(0, "field", field_name)
    result = result.sort_values("count", ascending=False)

    return result


def build_numeric_before_after_stats(
    raw_profiles: pd.DataFrame,
    field_name: str,
    ctx: BusinessContext,
) -> pd.DataFrame:
    raw_col = f"raw_{field_name}"
    if raw_col not in raw_profiles.columns:
        return pd.DataFrame()

    series = raw_profiles[raw_col]
    raw_number = series.map(parse_number)
    normalized = series.map(lambda x: raw_clean_value_by_field(field_name, x, ctx))

    raw_number_valid = raw_number.dropna()
    normalized_valid = normalized.dropna()

    percentiles = [0, 5, 25, 50, 75, 95, 100]

    raw_stats = raw_number_valid.describe(percentiles=[p / 100 for p in percentiles]).to_dict()
    norm_stats = normalized_valid.describe(percentiles=[p / 100 for p in percentiles]).to_dict()

    rows = []

    for key, label in [
        ("count", "count"),
        ("min", "min"),
        ("5%", "p05"),
        ("25%", "p25"),
        ("50%", "median"),
        ("75%", "p75"),
        ("95%", "p95"),
        ("max", "max"),
    ]:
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
            "raw_parse_number": int((raw_number_valid <= 0).sum())
            if field_name in POSITIVE_NUMERIC_FIELDS
            else None,
            "normalized": None,
        }
    )

    rows.append(
        {
            "field": field_name,
            "stat": "raw_unparsed_or_out_of_range_count",
            "raw_parse_number": int((normalized.isna() & ~series.map(is_nullish_value)).sum()),
            "normalized": None,
        }
    )

    return pd.DataFrame(rows)


def clean_value_status(field_name: str, value: Any, ctx: BusinessContext) -> str:
    if is_nullish_value(value):
        return "nullish"

    kind = ctx.field_to_kind.get(field_name, "")

    if kind == "bool":
        parsed = parse_bool_synonyms(value)
        return "valid" if parsed is not None else "unparsed"

    if field_name in NUMERIC_PARSERS:
        return "valid" if value is not None and not pd.isna(value) else "unparsed"

    return "valid" if value is not None else "unparsed"


def build_clean_quality_table(
    clean_profiles: pd.DataFrame,
    fields: List[str],
    ctx: BusinessContext,
) -> pd.DataFrame:
    rows = []

    for field_name in fields:
        if field_name not in clean_profiles.columns:
            continue

        series = clean_profiles[field_name]
        status = series.map(lambda x: clean_value_status(field_name, x, ctx))

        total = len(series)
        nullish = int(status.eq("nullish").sum())
        valid = int(status.eq("valid").sum())
        garbage = int(total - nullish - valid)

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
    """
    Строит сравнительную таблицу качества:
    - до нормализации
    - после нормализации
    - дельты долей
    """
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
