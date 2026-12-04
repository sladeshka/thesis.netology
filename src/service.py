"""
Единый сервис подбора аналогов для API.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.cleaning import (
    build_profiles_df,
    merge_profiles_df,
    prepare_core_df,
)
from src.common import LOGGER, ensure_output_layout, save_json
from src.config import AnalogConfig, CONFIG
from src.features import (
    BINARY_FIELDS,
    CATEGORICAL_FIELDS,
    CORE_NUMERIC_FIELDS,
    build_feature_df,
    build_id_to_pos,
    build_text_sim_matrix,
    build_tfidf_matrix,
)
from src.models import load_records_json
from src.retrieval import AnalogRecommender
from src.scoring import (
    BusinessContext,
    build_analog_ground_truth,
    build_business_context,
    choose_analogs_validation_mode,
    compute_analogs_source_quality,
)
from src.tolerance_calibration import build_config_with_recommended_tolerances


class AnalogSelectionService:
    """
    Сервис, который использует один и тот же пайплайн,
    что и исследовательские ноутбуки.
    """

    def __init__(
        self,
        config: Optional[AnalogConfig] = None,
        policy_path: Optional[str | Path] = None,
        enable_source_quality_validation: bool = True,
    ):
        self.config = config or CONFIG
        self.policy_path = Path(policy_path) if policy_path else None
        self.enable_source_quality_validation = enable_source_quality_validation

        self.feature_df: Optional[pd.DataFrame] = None
        self.vectorizer = None
        self.X_text = None
        self.text_sim_matrix = None
        self.id_to_pos: Dict[str, int] = {}

        self.ctx: Optional[BusinessContext] = None
        self.recommender: Optional[AnalogRecommender] = None

        self.selected_mode = "B_business_heuristics"
        self.mode_reason = "Сервис не инициализирован."

        self.source_quality_metrics: Optional[Dict[str, Any]] = None
        self.evaluable_ground_truth: Optional[Dict[str, set]] = None
        self.final_policy_name: Optional[str] = None

        self._initialized = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def catalog_size(self) -> int:
        if self.feature_df is None:
            return 0
        return int(len(self.feature_df))

    def get_business_weights(self) -> Dict[str, float]:
        if self.ctx is None:
            return {}
        return dict(self.ctx.weights)

    def get_tolerances(self) -> Dict[str, Optional[float]]:
        if self.ctx is None:
            return {}
        return dict(self.ctx.field_to_tolerance)

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def _load_final_policy_percent_map(self) -> Dict[str, float]:
        if self.policy_path is None or not self.policy_path.exists():
            return {}

        with open(self.policy_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        percent_map: Dict[str, float] = {}

        for record in records:
            field_name = record.get("field")
            value = record.get("final_recommended_tolerance_percent")

            if field_name is None or value is None:
                continue

            try:
                if pd.isna(value):
                    continue
            except Exception:
                pass

            try:
                percent_map[str(field_name)] = float(value)
            except Exception:
                continue

        return percent_map

    def _build_context(self) -> BusinessContext:
        percent_map = self._load_final_policy_percent_map()

        if percent_map:
            policy_config = build_config_with_recommended_tolerances(
                self.config,
                percent_map,
            )
            self.final_policy_name = "precision_limited_fpr_20"
            LOGGER.info(
                "Policy loaded from %s, fields=%s",
                self.policy_path,
                sorted(percent_map.keys()),
            )
            return build_business_context(policy_config)

        return build_business_context(self.config)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(
        self,
        raw_records: Optional[Iterable[Dict[str, Any]]] = None,
        data_path: Optional[str | Path] = None,
    ) -> "AnalogSelectionService":
        if raw_records is None:
            if data_path is None:
                data_path = self.config.DATA_PATH

            raw_records = load_records_json(
                str(data_path),
                max_records=self.config.MAX_RECORDS,
            )

        raw_records = list(raw_records)

        profiles_df = build_profiles_df(raw_records)
        cleaned_profiles_df = merge_profiles_df(profiles_df)

        core_df = prepare_core_df(
            cleaned_profiles_df=cleaned_profiles_df,
            keywords=self.config.TARGET_CATEGORY_KEYWORDS,
            numeric_fields=CORE_NUMERIC_FIELDS,
            binary_fields=BINARY_FIELDS,
            categorical_fields=CATEGORICAL_FIELDS,
            include_brand_like=True,
        )

        feature_df = build_feature_df(core_df)
        self.feature_df = feature_df

        self.vectorizer, self.X_text = build_tfidf_matrix(
            names=feature_df["normalized_name"],
            max_features=self.config.TFIDF_MAX_FEATURES,
        )

        self.text_sim_matrix = build_text_sim_matrix(
            vectorizer=self.vectorizer,
            names=feature_df["normalized_name"],
        )

        self.id_to_pos = build_id_to_pos(feature_df)

        self.ctx = self._build_context()

        if self.enable_source_quality_validation:
            ground_truth = build_analog_ground_truth(feature_df)

            source_quality_result = compute_analogs_source_quality(
                df=feature_df,
                ground_truth=ground_truth,
                ctx=self.ctx,
                threshold=0.60,
            )

            self.source_quality_metrics = source_quality_result["source_quality_metrics"]
            self.evaluable_ground_truth = source_quality_result["evaluable_ground_truth"]

            mode_info = choose_analogs_validation_mode(self.source_quality_metrics)
            self.selected_mode = mode_info["selected_mode"]
            self.mode_reason = mode_info["reason"]
        else:
            self.source_quality_metrics = None
            self.evaluable_ground_truth = None
            self.selected_mode = "B_business_heuristics"
            self.mode_reason = "Валидация источника отключена."

        self.recommender = AnalogRecommender(
            df=feature_df,
            ctx=self.ctx,
            config=self.config,
            text_sim_matrix=self.text_sim_matrix,
            id_to_pos=self.id_to_pos,
        )

        self._initialized = True

        LOGGER.info(
            "AnalogSelectionService initialized: catalog=%s, mode=%s",
            self.catalog_size,
            self.selected_mode,
        )

        return self

    def _require_ready(self) -> None:
        if not self._initialized or self.recommender is None or self.ctx is None:
            raise RuntimeError("Сервис не инициализирован.")

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def find_query_id(self, query: str) -> Optional[str]:
        self._require_ready()
        return self.recommender.find_query_id(query)

    def _enrich_component_details(
        self,
        scoring: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        details = scoring.get("component_details")

        if not details:
            return None

        enriched: Dict[str, Any] = {}

        for field_name, component in details.items():
            spec = next(
                (item for item in self.ctx.specs if item["Field"] == field_name),
                None,
            )

            reason = None

            if component.get("missing"):
                reason = "Нет данных для сравнения"
            elif component.get("hard_fail"):
                reason = "Критическое несоответствие"
            elif component.get("skipped"):
                reason = "Поле не участвует в scoring"
            else:
                score_value = component.get("component_score")
                if score_value is not None and score_value < 1.0:
                    reason = "Есть отклонение по признаку"

            enriched[field_name] = {
                "score": float(component.get("component_score", 0.0) or 0.0),
                "component_score": float(component.get("component_score", 0.0) or 0.0),
                "weight": float(component.get("weight", 0.0) or 0.0),
                "hard_fail": bool(component.get("hard_fail", False)),
                "skipped": bool(component.get("skipped", False)),
                "missing": bool(component.get("missing", False)),
                "importance": spec["Importance"] if spec else None,
                "kind": spec["Kind"] if spec else None,
                "display_name": spec["Name"] if spec else None,
                "reason": reason,
            }

        return enriched

    def _build_api_item(
        self,
        candidate_row: pd.Series,
        scoring: Dict[str, Any],
        text_sim: float,
        include_details: bool,
    ) -> Dict[str, Any]:
        item = {
            "id": str(candidate_row["id"]),
            "code": candidate_row.get("code"),
            "name": str(candidate_row.get("name", "")),
            "score": float(scoring.get("score", 0.0)),
            "valid_score": scoring.get("valid_score"),
            "confidence": float(scoring.get("confidence", 0.0)),
            "status": scoring.get("status"),
            "hard_fail": bool(scoring.get("hard_fail", False)),
            "text_similarity": float(text_sim),
            "valid_field_count": int(scoring.get("valid_field_count", 0)),
            "core_valid_field_count": int(scoring.get("core_valid_field_count", 0)),
            "valid_fields": scoring.get("valid_fields", []),
            "missing_fields": scoring.get("missing_fields", []),
            "hard_fail_fields": scoring.get("hard_fail_fields", []),
            "reasons": [],
            "is_inverter": candidate_row.get("is_inverter"),
            "area_m2": candidate_row.get("area_m2"),
            "cooling_power_kw": candidate_row.get("cooling_power_kw"),
            "heating_power_kw": candidate_row.get("heating_power_kw"),
            "noise_indoor_db": candidate_row.get("noise_indoor_db"),
            "min_operating_temp_c": candidate_row.get("min_operating_temp_c"),
            "color_inner_body": candidate_row.get("color_inner_body"),
            "has_wifi_module": candidate_row.get("has_wifi_module"),
            "has_wifi_app_control": candidate_row.get("has_wifi_app_control"),
            "refrigerant": candidate_row.get("refrigerant"),
            "energy_class": candidate_row.get("energy_class"),
        }

        if include_details:
            item["component_details"] = self._enrich_component_details(scoring)

        return item

    def get_analogs_by_id(
        self,
        product_id: str,
        k: int = 10,
        min_score: float = 0.0,
        include_details: bool = True,
        max_candidates: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._require_ready()

        product_id = str(product_id).strip()

        empty_result = {
            "query_id": product_id,
            "query_code": None,
            "query_name": None,
            "results": [],
            "total_candidates_generated": 0,
            "total_candidates_validated": 0,
            "total_candidates_passed": 0,
        }

        if product_id not in self.recommender.id_to_idx:
            return empty_result

        if max_candidates is None:
            max_candidates = self.config.CANDIDATES_PER_QUERY_MAX

        query_row = self.recommender.df_indexed.loc[product_id]
        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        candidate_positions = self.recommender.get_candidate_positions(
            query_id=product_id,
            max_candidates=int(max_candidates),
        )

        results: List[Dict[str, Any]] = []

        for cpos in candidate_positions:
            candidate_row = self.recommender.df.iloc[int(cpos)]

            scoring = self.recommender.ctx and self._score_pair(query_row, candidate_row)

            if scoring is None:
                continue

            valid_field_count = int(scoring.get("valid_field_count", 0))
            core_valid_field_count = int(scoring.get("core_valid_field_count", 0))

            if valid_field_count == 0:
                continue
            if core_valid_field_count == 0:
                continue
            if scoring.get("hard_fail"):
                continue

            score = float(scoring.get("score", 0.0))
            if score < float(min_score):
                continue

            text_sim = 0.0
            if self.text_sim_matrix is not None and product_id in self.id_to_pos:
                text_sim = float(
                    self.text_sim_matrix[self.id_to_pos[product_id], int(cpos)]
                )

            item = self._build_api_item(
                candidate_row=candidate_row,
                scoring=scoring,
                text_sim=text_sim,
                include_details=include_details,
            )

            results.append(item)

        results.sort(
            key=lambda x: (
                float(x.get("score", 0.0)),
                float(x.get("text_similarity", 0.0)),
            ),
            reverse=True,
        )

        results = results[: int(k)]

        return {
            "query_id": product_id,
            "query_code": query_row.get("code"),
            "query_name": query_row.get("name"),
            "results": results,
            "total_candidates_generated": len(candidate_positions),
            "total_candidates_validated": len(candidate_positions),
            "total_candidates_passed": len(results),
        }

    def get_analogs_by_query(
        self,
        query: str,
        k: int = 10,
        min_score: float = 0.0,
        include_details: bool = True,
        max_candidates: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._require_ready()

        query_id = self.find_query_id(query)

        if query_id is None:
            return {
                "query_id": None,
                "query_code": None,
                "query_name": None,
                "results": [],
                "total_candidates_generated": 0,
                "total_candidates_validated": 0,
                "total_candidates_passed": 0,
            }

        return self.get_analogs_by_id(
            product_id=query_id,
            k=k,
            min_score=min_score,
            include_details=include_details,
            max_candidates=max_candidates,
        )

    # ------------------------------------------------------------------
    # Scoring helper
    # ------------------------------------------------------------------

    def _score_pair(self, query_row: pd.Series, candidate_row: pd.Series) -> Dict[str, Any]:
        from src.scoring import business_pair_score

        return business_pair_score(
            query_row=query_row,
            candidate_row=candidate_row,
            ctx=self.ctx,
        )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _valid_coverage(self) -> Dict[str, float]:
        if self.feature_df is None or self.ctx is None:
            return {}

        coverage: Dict[str, float] = {}

        for spec in self.ctx.specs:
            field_name = spec["Field"]

            if field_name not in self.feature_df.columns:
                coverage[field_name] = 0.0
                continue

            series = self.feature_df[field_name]

            def is_valid(value: Any) -> bool:
                if value is None:
                    return False
                if isinstance(value, float) and math.isnan(value):
                    return False
                if isinstance(value, str) and not value.strip():
                    return False
                return True

            coverage[field_name] = float(series.map(is_valid).mean())

        return coverage

    def _analogs_diagnostics(self) -> Dict[str, Any]:
        if self.feature_df is None:
            return {}

        valid_ids = set(self.feature_df["id"].astype(str).tolist())

        def has_any_analogs(value: Any) -> bool:
            return isinstance(value, list) and len(value) > 0

        def has_valid_analog(value: Any) -> bool:
            if not isinstance(value, list):
                return False
            return any(str(item).strip() in valid_ids for item in value)

        products_with_any_analogs = int(
            self.feature_df["analogs"].map(has_any_analogs).sum()
        )
        products_with_valid_analogs = int(
            self.feature_df["analogs"].map(has_valid_analog).sum()
        )

        total_refs = 0
        unique_targets: set = set()

        for analog_list in self.feature_df["analogs"]:
            if isinstance(analog_list, list):
                total_refs += len(analog_list)
                unique_targets.update(
                    str(item).strip()
                    for item in analog_list
                    if str(item).strip()
                )

        return {
            "products_with_any_analogs": products_with_any_analogs,
            "products_with_valid_analogs": products_with_valid_analogs,
            "total_analog_references": total_refs,
            "unique_analog_targets": len(unique_targets),
        }

    def get_stats(self) -> Dict[str, Any]:
        if not self._initialized or self.feature_df is None:
            return {
                "initialized": False,
                "catalog_size": 0,
                "selected_mode": "not_initialized",
                "mode_reason": "Сервис не инициализирован",
                "business_weights": {},
                "valid_coverage": {},
                "source_quality": None,
                "analogs_pass_rate": None,
                "analogs_diagnostics": {},
            }

        source_quality = self.source_quality_metrics or {}

        return {
            "initialized": True,
            "catalog_size": self.catalog_size,
            "selected_mode": self.selected_mode,
            "mode_reason": self.mode_reason,
            "final_policy_name": self.final_policy_name,
            "business_weights": self.get_business_weights(),
            "valid_coverage": self._valid_coverage(),
            "source_quality": source_quality,
            "analogs_pass_rate": source_quality.get("pass_rate_all"),
            "analogs_diagnostics": self._analogs_diagnostics(),
        }
