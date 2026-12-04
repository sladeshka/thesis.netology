from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from src.common import LOGGER
from src.models import (
    ProductRecord,
    build_characteristic_map,
    first_non_null_by_aliases,
)
from src.normalization import (
    CHAR_ALIASES,
    NUMERIC_PARSERS,
    is_nullish_value,
    normalize_color,
    normalize_energy_class,
    normalize_refrigerant_synonyms,
    normalize_text,
    parse_bool_synonyms,
)


def is_empty_value(value: Any) -> bool:
    """
    Проверяет, является ли значение пустым.

    Пустым считаем:
    - None
    - NaN
    - пустую строку
    - строки из nullish-токенов
    - пустые list/dict/set
    """
    if value is None:
        return True

    if isinstance(value, bool):
        return False

    if isinstance(value, (list, dict, set, frozenset)):
        return len(value) == 0

    if isinstance(value, str):
        return is_nullish_value(value)

    try:
        import math

        return math.isnan(float(value))
    except Exception:
        return False


def _is_numeric_value(value: Any) -> bool:
    """
    Вспомогательная проверка для сравнения значений при merge.
    """
    if isinstance(value, bool):
        return False

    if isinstance(value, (int, float)):
        try:
            return not pd.isna(value)
        except Exception:
            return True

    return False


def unique_str_list(items: Optional[Iterable[Any]]) -> List[str]:
    """
    Возвращает список уникальных непустых строк, сохраняя порядок.
    """
    result: List[str] = []
    seen: set = set()

    for item in items or []:
        s = str(item).strip()
        if s and s not in seen:
            result.append(s)
            seen.add(s)

    return result


def normalize_analog_ids(analog_ids: Optional[Iterable[Any]], self_id: str) -> List[str]:
    """
    Очищает список аналогов:
    - приводит к str
    - убирает пустые значения
    - убирает self_id
    - убирает дубликаты
    """
    result: List[str] = []
    seen: set = set()

    for analog_id in analog_ids or []:
        pid = str(analog_id).strip()
        if not pid:
            continue

        if pid == self_id:
            continue

        if pid not in seen:
            result.append(pid)
            seen.add(pid)

    return result


def build_product_profile(product: ProductRecord) -> Dict[str, Any]:
    """
    Строит нормализованный профиль одного товара.
    """
    char_map = build_characteristic_map(product)

    profile: Dict[str, Any] = {
        "id": product.normalized_id(),
        "name": product.name,
        "normalized_name": normalize_text(product.name),
        "code": product.code,
        "analogs": product.get_analog_ids(),
    }

    for field_name, aliases in CHAR_ALIASES.items():
        raw_value = first_non_null_by_aliases(char_map, aliases)

        if field_name == "color_inner_body":
            profile[field_name] = normalize_color(raw_value)

        elif field_name in {"is_inverter", "has_wifi_module", "has_wifi_app_control"}:
            profile[field_name] = parse_bool_synonyms(raw_value)

        elif field_name == "refrigerant":
            profile[field_name] = normalize_refrigerant_synonyms(raw_value)

        elif field_name == "energy_class":
            profile[field_name] = normalize_energy_class(raw_value)

        else:
            parser = NUMERIC_PARSERS.get(field_name)
            profile[field_name] = parser(raw_value) if parser else None

    return profile


def build_profiles_df(records: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """
    Строит DataFrame профилей из сырых JSON-записей.
    """
    rows: List[Dict[str, Any]] = []

    for idx, record in enumerate(records):
        try:
            product = ProductRecord.model_validate(record)
            rows.append(build_product_profile(product))
        except Exception as exc:
            if idx < 20:
                LOGGER.warning("Profile build failed at record %d: %s", idx, exc)

    return pd.DataFrame(rows)


def merge_profiles_df(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Сливает профили по id.

    Для дубликатов:
    - объединяет аналоги
    - объединяет варианты названий
    - заполняет пустые поля
    - сохраняет конфликты в _merge_conflicts
    """
    merged: Dict[str, Dict[str, Any]] = {}

    for record in profiles.to_dict(orient="records"):
        product_id = str(record.get("id", "")).strip()
        if not product_id:
            continue

        profile = dict(record)
        profile["analogs"] = normalize_analog_ids(profile.get("analogs", []), product_id)

        if product_id not in merged:
            item = dict(profile)

            name_variants: List[str] = []
            normalized_variants: List[str] = []

            if not is_empty_value(item.get("name")):
                name_variants.append(str(item.get("name")).strip())

            if not is_empty_value(item.get("normalized_name")):
                normalized_variants.append(str(item.get("normalized_name")).strip().lower())

            item["name_variants"] = unique_str_list(name_variants)
            item["normalized_name_variants"] = unique_str_list(
                [normalize_text(x) for x in item["name_variants"]]
            )
            item["name_haystack"] = " ".join(
                unique_str_list(item["name_variants"] + item["normalized_name_variants"])
            ).lower()

            item["_merge_conflicts"] = []

            merged[product_id] = item
            continue

        target = merged[product_id]

        # Объединение аналогов
        existing_analogs = normalize_analog_ids(target.get("analogs", []), product_id)
        seen_analogs = set(existing_analogs)

        for analog_id in profile.get("analogs", []):
            analog_id = str(analog_id).strip()
            if not analog_id or analog_id == product_id:
                continue

            if analog_id not in seen_analogs:
                existing_analogs.append(analog_id)
                seen_analogs.add(analog_id)

        target["analogs"] = existing_analogs

        # Объединение названий
        incoming_names: List[str] = []

        if not is_empty_value(profile.get("name")):
            incoming_names.append(str(profile.get("name")).strip())

        if not is_empty_value(profile.get("normalized_name")):
            incoming_names.append(str(profile.get("normalized_name")).strip())

        target["name_variants"] = unique_str_list(
            target.get("name_variants", []) + incoming_names
        )

        target["normalized_name_variants"] = unique_str_list(
            [normalize_text(x) for x in target["name_variants"]]
        )

        target["name_haystack"] = " ".join(
            unique_str_list(target["normalized_name_variants"])
        ).lower()

        if is_empty_value(target.get("name")):
            target["name"] = profile.get("name")

        if is_empty_value(target.get("normalized_name")):
            target["normalized_name"] = profile.get("normalized_name")

        skip_fields = {
            "id",
            "name",
            "normalized_name",
            "name_variants",
            "normalized_name_variants",
            "name_haystack",
            "analogs",
            "_merge_conflicts",
        }

        for field_name, incoming_value in profile.items():
            if field_name in skip_fields:
                continue

            existing_value = target.get(field_name)

            if is_empty_value(existing_value):
                target[field_name] = incoming_value
            else:
                if (
                    _is_numeric_value(existing_value)
                    and _is_numeric_value(incoming_value)
                ):
                    if abs(float(existing_value) - float(incoming_value)) >= 1e-6:
                        target["_merge_conflicts"].append(
                            {
                                "field": field_name,
                                "kept": existing_value,
                                "incoming": incoming_value,
                            }
                        )
                else:
                    if str(existing_value).lower() != str(incoming_value).lower():
                        target["_merge_conflicts"].append(
                            {
                                "field": field_name,
                                "kept": existing_value,
                                "incoming": incoming_value,
                            }
                        )

    return pd.DataFrame(list(merged.values()))


def filter_by_name_keywords(
    df: pd.DataFrame,
    keywords: Optional[List[str]],
) -> pd.DataFrame:
    """
    Фильтрует DataFrame по ключевым словам в названии.
    """
    if not keywords:
        return df.copy()

    if "name_haystack" in df.columns:
        text = df["name_haystack"].fillna("").astype(str).str.lower()
    else:
        text = df["name"].fillna("").astype(str).str.lower()

    mask = pd.Series(False, index=df.index)

    for keyword in keywords:
        mask |= text.str.contains(str(keyword).lower(), na=False, regex=False)

    return df[mask].reset_index(drop=True)


def prepare_core_df(
    cleaned_profiles_df: pd.DataFrame,
    keywords: Optional[List[str]],
    numeric_fields: List[str],
    binary_fields: List[str],
    categorical_fields: List[str],
    include_brand_like: bool = True,
) -> pd.DataFrame:
    """
    Готовит core-таблицу для scoring и retrieval.
    """
    base_cols = [
        "id",
        "name",
        "normalized_name",
        "code",
        "analogs",
        "name_haystack",
    ]

    core_cols = base_cols + numeric_fields + binary_fields + categorical_fields

    core_df = filter_by_name_keywords(
        cleaned_profiles_df,
        keywords,
    ).copy()

    # Оставляем только те колонки, которые реально есть
    existing_cols = [c for c in core_cols if c in core_df.columns]
    core_df = core_df[existing_cols].copy()

    for col in numeric_fields:
        if col in core_df.columns:
            core_df[col] = pd.to_numeric(core_df[col], errors="coerce")

    if include_brand_like and "normalized_name" in core_df.columns:
        core_df["brand_like"] = (
            core_df["normalized_name"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.split()
            .map(lambda x: x[0] if x else "")
        )

    return core_df
