from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.common import LOGGER

CORE_NUMERIC_FIELDS = [
    "area_m2",
    "cooling_power_kw",
    "heating_power_kw",
    "noise_indoor_db",
    "min_operating_temp_c",
]

BINARY_FIELDS = [
    "is_inverter",
    "has_wifi_module",
    "has_wifi_app_control",
]

CATEGORICAL_FIELDS = [
    "color_inner_body",
    "refrigerant",
    "energy_class",
]

from src.duplicates import DUPLICATE_COLUMNS  # noqa: F401


def _is_non_empty(value) -> int:
    """1, если значение непустое, иначе 0."""
    if value is None:
        return 0

    try:
        if pd.isna(value):
            return 0
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    return 1 if text else 0


def build_feature_df(
    core_df: pd.DataFrame,
    with_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Строит feature_df из core_df.
    """
    feature_df = core_df.copy()

    for col in CORE_NUMERIC_FIELDS:
        if col in feature_df.columns:
            feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    for col in BINARY_FIELDS:
        if col in feature_df.columns:
            feature_df[col] = feature_df[col].map(
                lambda x: None if pd.isna(x) else x
            )

    if "analogs" in feature_df.columns:
        feature_df["has_any_analogs"] = (
            feature_df["analogs"].map(lambda x: len(x) > 0).astype(int)
        )
    else:
        feature_df["has_any_analogs"] = 0

    feature_df["core_numeric_present_count"] = (
        feature_df[CORE_NUMERIC_FIELDS].notna().sum(axis=1)
    )

    feature_df["core_numeric_completeness"] = (
        feature_df["core_numeric_present_count"] / len(CORE_NUMERIC_FIELDS)
    )

    feature_df["has_core_area"] = feature_df["area_m2"].notna().astype(int)
    feature_df["has_cooling_power"] = feature_df["cooling_power_kw"].notna().astype(int)
    feature_df["has_heating_power"] = feature_df["heating_power_kw"].notna().astype(int)

    if "normalized_name" in feature_df.columns:
        feature_df["name_length"] = (
            feature_df["normalized_name"].fillna("").astype(str).str.len()
        )

        # Название непустое — не то же самое, что бренд распознан.
        feature_df["name_present"] = (
            feature_df["normalized_name"]
            .map(_is_non_empty)
            .astype(int)
        )

    if "brand_like" in feature_df.columns:
        feature_df["brand_present"] = (
            feature_df["brand_like"]
            .map(_is_non_empty)
            .astype(int)
        )
    else:
        from src.normalization import extract_brand_like

        brand_like = (
            feature_df["normalized_name"]
            .fillna("")
            .astype(str)
            .map(extract_brand_like)
        )

        feature_df["brand_like"] = brand_like
        feature_df["brand_present"] = brand_like.map(_is_non_empty).astype(int)

    if with_duplicates:
        try:
            from src.duplicates import annotate_duplicates

            feature_df = annotate_duplicates(feature_df)

        except Exception as exc:
            LOGGER.warning("Не удалось пометить дубли: %s", exc)

            feature_df["duplicate_group_id"] = feature_df["id"].astype(str)
            feature_df["duplicate_group_size"] = 1
            feature_df["is_primary_card"] = 1

    return feature_df


def build_tfidf_matrix(
    names: pd.Series,
    max_features: int = 50000,
) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Строит TF-IDF векторизатор и матрицу."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=2,
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[A-Za-zА-Яа-яЁё0-9]+\b",
        dtype=np.float32,
    )

    X_text = vectorizer.fit_transform(names.fillna("").astype(str))

    return vectorizer, X_text


def build_text_sim_matrix(
    vectorizer: TfidfVectorizer,
    names: pd.Series,
    dtype=np.float32,
) -> np.ndarray:
    """Строит dense-матрицу cosine similarity."""
    X_text = vectorizer.transform(names.fillna("").astype(str))

    sim = cosine_similarity(X_text, X_text)

    sim = np.clip(sim.astype(np.float64), 0.0, 1.0)

    return sim.astype(dtype)


def build_id_to_pos(feature_df: pd.DataFrame) -> Dict[str, int]:
    """Строит соответствие id -> позиция в таблице."""
    return {
        str(product_id): pos
        for pos, product_id in enumerate(feature_df["id"].astype(str).tolist())
    }
