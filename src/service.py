from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.cleaning import (
    build_profiles_df,
    merge_profiles_df,
    prepare_core_df,
)
from src.common import LOGGER, ensure_output_layout
from src.config import AnalogConfig, CONFIG
from src.duplicates import build_group_map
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
    build_human_readable_reasons,
    choose_analogs_validation_mode,
    compute_analogs_source_quality,
)
from src.tolerance_calibration import build_config_with_recommended_tolerances

MANIFEST_SUBPATH = Path("models") / "final_pipeline_manifest.json"
POLICY_SUBPATH = Path("metrics") / "final_recommended_tolerances.json"


def resolve_policy_paths(
    artifacts_dir: str | Path,
    manifest_path: Optional[str | Path] = None,
    policy_path: Optional[str | Path] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Резолвит пути к манифесту и политикам допусков.
    """
    base = Path(artifacts_dir)

    if manifest_path is None:
        candidates = [
            base / MANIFEST_SUBPATH,
            Path("artifacts") / MANIFEST_SUBPATH,
        ]

        manifest_path = next(
            (candidate for candidate in candidates if candidate.exists()),
            None,
        )

    if policy_path is None:
        candidates = [
            base / POLICY_SUBPATH,
            Path("artifacts") / POLICY_SUBPATH,
        ]

        policy_path = next(
            (candidate for candidate in candidates if candidate.exists()),
            None,
        )

    return (
        Path(manifest_path) if manifest_path is not None else None,
        Path(policy_path) if policy_path is not None else None,
    )


class AnalogSelectionService:
    """
    Боевой сервис подбора аналогов.
    """

    def __init__(
        self,
        config: Optional[AnalogConfig] = None,
        policy_path: Optional[str | Path] = None,
        manifest_path: Optional[str | Path] = None,
        enable_source_quality_validation: bool = True,
    ):
        self.config = deepcopy(config or CONFIG)

        artifacts_dir = ensure_output_layout(self.config.OUTPUT_DIR)["root"]

        resolved_manifest, resolved_policy = resolve_policy_paths(
            artifacts_dir=artifacts_dir,
            manifest_path=manifest_path,
            policy_path=policy_path,
        )

        self.policy_path: Optional[Path] = resolved_policy
        self.manifest_path: Optional[Path] = resolved_manifest

        self.enable_source_quality_validation = enable_source_quality_validation

        self.feature_df: Optional[pd.DataFrame] = None
        self.vectorizer = None
        self.X_text = None
        self.text_sim_matrix = None
        self.id_to_pos: Dict[str, int] = {}
        self.group_map: Dict[str, str] = {}

        self.ctx: Optional[BusinessContext] = None
        self.recommender: Optional[AnalogRecommender] = None

        self.selected_mode = "B_business_heuristics"
        self.mode_reason = "Сервис не инициализирован."

        self.source_quality_metrics: Optional[Dict[str, Any]] = None
        self.evaluable_ground_truth: Optional[Dict[str, set]] = None
        self.final_policy_name: Optional[str] = None

        self.initialized_manifest: Optional[Any] = None
        self.config_source: str = "config_default"
        self.tolerances_source: str = "config_default"

        self._initialized = False

    @property
    def catalog_size(self) -> int:
        """Размер каталога."""
        if self.feature_df is None:
            return 0

        return int(len(self.feature_df))

    def get_business_weights(self) -> Dict[str, float]:
        """Веса бизнес-признаков."""
        if self.ctx is None:
            return {}

        return dict(self.ctx.weights)

    def get_tolerances(self) -> Dict[str, Optional[float]]:
        """Допуски бизнес-признаков."""
        if self.ctx is None:
            return {}

        return dict(self.ctx.field_to_tolerance)

    def get_applied_tolerances(self) -> Dict[str, float]:
        """
        Допуски, которые реально применяются в скоринге.
        """
        if self.ctx is None:
            return {}

        from src.scoring import NON_TOLERANCE_KINDS

        return {
            field: float(value)
            for field, value in self.ctx.field_to_tolerance.items()
            if value is not None
            and self.ctx.field_to_kind.get(field, "") not in NON_TOLERANCE_KINDS
        }

    def get_retrieval_weights(self) -> Dict[str, float]:
        """Веса retrieval-слоя."""
        return {
            "text": float(self.config.RETRIEVAL_TEXT_WEIGHT),
            "business": float(self.config.RETRIEVAL_BUSINESS_WEIGHT),
            "core_presence": float(self.config.RETRIEVAL_CORE_PRESENCE_WEIGHT),
            "critical_penalty": float(self.config.RETRIEVAL_CRITICAL_PENALTY_WEIGHT),
        }

    def _load_manifest_dict(self) -> Dict[str, Any]:
        """Читает манифест."""
        if self.manifest_path is None or not self.manifest_path.exists():
            return {}

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            LOGGER.warning(
                "Не удалось прочитать манифест %s: %s",
                self.manifest_path,
                exc,
            )

            return {}

    def _load_policy_file_percent_map(self) -> Tuple[Dict[str, float], Optional[str]]:
        """Читает файл рекомендуемых допусков."""
        if self.policy_path is None or not self.policy_path.exists():
            return {}, None

        try:
            with open(self.policy_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception as exc:
            LOGGER.warning(
                "Не удалось прочитать политику %s: %s",
                self.policy_path,
                exc,
            )

            return {}, None

        if not isinstance(records, list):
            return {}, None

        percent_map: Dict[str, float] = {}
        policy_name: Optional[str] = None

        for record in records:
            if not isinstance(record, dict):
                continue

            field_name = record.get("field")
            value = record.get("final_recommended_tolerance_percent")

            if policy_name is None and record.get("best_policy"):
                policy_name = str(record["best_policy"])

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

        return percent_map, policy_name

    def _resolve_policy(self) -> Tuple[Dict[str, float], Optional[str], str]:
        """
        Определяет активную политику допусков.
        """
        manifest = self._load_manifest_dict()

        if manifest:
            raw_percent = manifest.get("tolerances_percent") or {}
            percent_map: Dict[str, float] = {}

            for field_name, value in raw_percent.items():
                if value is None:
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

            if percent_map:
                policy_name = manifest.get("policy_name")
                policy_name = str(policy_name) if policy_name else "unknown_policy"

                return percent_map, policy_name, "manifest"

            LOGGER.warning(
                "Манифест %s прочитан, но в нём нет валидных допусков.",
                self.manifest_path,
            )

        percent_map, policy_name = self._load_policy_file_percent_map()

        if percent_map:
            policy_name = policy_name or "unknown_policy"
            return percent_map, policy_name, "policy_file"

        return {}, None, "config_default"

    def _apply_retrieval_weights(self, manifest: Dict[str, Any]) -> None:
        """Применяет веса retrieval из манифеста."""
        weights = manifest.get("retrieval_weights") or {}

        if not weights:
            return

        try:
            new_config = deepcopy(self.config)

            new_config.RETRIEVAL_TEXT_WEIGHT = float(weights["text"])
            new_config.RETRIEVAL_BUSINESS_WEIGHT = float(weights["business"])
            new_config.RETRIEVAL_CORE_PRESENCE_WEIGHT = float(weights["core_presence"])
            new_config.RETRIEVAL_CRITICAL_PENALTY_WEIGHT = float(weights["critical_penalty"])

            self.config = new_config

            LOGGER.info(
                "Retrieval weights applied from manifest: %s",
                self.get_retrieval_weights(),
            )
        except Exception as exc:
            LOGGER.warning(
                "Не удалось применить веса retrieval из манифеста: %s",
                exc,
            )

    def _build_context(self) -> BusinessContext:
        """Строит BusinessContext с активной политикой."""
        percent_map, policy_name, source = self._resolve_policy()

        self.tolerances_source = source

        if percent_map:
            policy_config = build_config_with_recommended_tolerances(
                self.config,
                percent_map,
            )

            self.config = policy_config
            self.final_policy_name = policy_name

            LOGGER.info(
                "Policy applied: source=%s, policy=%s, fields=%s",
                source,
                policy_name,
                sorted(percent_map.keys()),
            )

            return build_business_context(policy_config)

        self.final_policy_name = "config_default"

        LOGGER.warning(
            "Политика допусков не найдена (manifest=%s, policy=%s). "
            "Используются допуски из CONFIG.",
            self.manifest_path,
            self.policy_path,
        )

        return build_business_context(self.config)

    def initialize(
        self,
        raw_records: Optional[Iterable[Dict[str, Any]]] = None,
        data_path: Optional[str | Path] = None,
    ) -> "AnalogSelectionService":
        """Инициализация сервиса."""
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

        feature_df = build_feature_df(core_df, with_duplicates=True)
        feature_df["id"] = feature_df["id"].astype(str).str.strip()

        self.feature_df = feature_df
        self.group_map = build_group_map(feature_df)

        self.vectorizer, self.X_text = build_tfidf_matrix(
            names=feature_df["normalized_name"],
            max_features=self.config.TFIDF_MAX_FEATURES,
        )

        self.text_sim_matrix = build_text_sim_matrix(
            vectorizer=self.vectorizer,
            names=feature_df["normalized_name"],
        )

        self.id_to_pos = build_id_to_pos(feature_df)

        self.initialized_manifest = self._load_manifest_dict() or None

        if self.initialized_manifest is not None:
            self._apply_retrieval_weights(self.initialized_manifest)
            self.config_source = "manifest"
        else:
            self.config_source = self.tolerances_source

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
            "AnalogSelectionService initialized: catalog=%s, mode=%s, policy=%s",
            self.catalog_size,
            self.selected_mode,
            self.final_policy_name,
        )

        return self

    def _require_ready(self) -> None:
        """Проверка готовности сервиса."""
        if not self._initialized or self.recommender is None or self.ctx is None:
            raise RuntimeError("Сервис не инициализирован.")

    def find_query_id(self, query: str) -> Optional[str]:
        """Поиск товара по запросу."""
        self._require_ready()

        return self.recommender.find_query_id(query)

    def _empty_result(self, product_id: Optional[str]) -> Dict[str, Any]:
        """Пустой результат подбора с одинаковой схемой."""
        return {
            "query_id": product_id,
            "query_code": None,
            "query_name": None,
            "results": [],
            "total_candidates_generated": 0,
            "total_candidates_validated": 0,
            "total_candidates_passed": 0,
            "total_candidates_hard_fail": 0,
            "total_candidates_below_min_score": 0,
            "total_candidates_deduplicated": 0,
            "policy_name": self.final_policy_name,
        }

    def _get_retrieval_scores_for_query(
        self,
        product_id: str,
    ) -> Dict[int, float]:
        """Retrieval scores для конкретного запроса."""
        if self.recommender is None:
            return {}

        scores_by_query = getattr(
            self.recommender,
            "retrieval_scores_by_query",
            {},
        )

        return scores_by_query.get(str(product_id), {}) or {}

    def _deduplicate_results(
        self,
        results: List[Dict[str, Any]],
        enabled: bool = True,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Оставляет по одному товару на логическую группу.
        """
        if not enabled or self.feature_df is None:
            return results, 0

        if "duplicate_group_id" not in self.feature_df.columns:
            return results, 0

        seen_groups = set()
        deduped: List[Dict[str, Any]] = []

        for item in results:
            product_id = str(item.get("id", ""))
            group_id = self.group_map.get(product_id, product_id)

            if group_id in seen_groups:
                continue

            seen_groups.add(group_id)
            deduped.append(item)

        return deduped, len(results) - len(deduped)

    def _enrich_component_details(
        self,
        scoring: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Обогащает component_details названиями и причинами."""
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

            if component.get("skipped"):
                reason = "Поле не участвует в скоринге"
            elif component.get("missing"):
                reason = "Нет данных для сравнения"
            elif component.get("hard_fail"):
                reason = "Критическое несоответствие"
            else:
                score_value = component.get("component_score")

                if score_value is not None and float(score_value) < 1.0:
                    reason = "Есть отклонение по признаку"

            try:
                component_score = float(component.get("component_score", 0.0) or 0.0)
            except (TypeError, ValueError):
                component_score = 0.0

            enriched[field_name] = {
                "score": component_score,
                "component_score": component_score,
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
        retrieval_score: float = 0.0,
        include_details: bool = True,
    ) -> Dict[str, Any]:
        """Элемент ответа API."""
        reasons = build_human_readable_reasons(scoring, self.ctx)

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
            "retrieval_score": float(retrieval_score),
            "valid_field_count": int(scoring.get("valid_field_count", 0)),
            "core_valid_field_count": int(scoring.get("core_valid_field_count", 0)),
            "valid_fields": scoring.get("valid_fields", []),
            "missing_fields": scoring.get("missing_fields", []),
            "hard_fail_fields": scoring.get("hard_fail_fields", []),
            "reasons": reasons,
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

    def _text_similarity(
        self,
        product_id: str,
        candidate_pos: int,
    ) -> float:
        """Текстовая близость query-candidate."""
        if self.text_sim_matrix is None:
            return 0.0

        if product_id not in self.id_to_pos:
            return 0.0

        return float(
            self.text_sim_matrix[self.id_to_pos[product_id], int(candidate_pos)]
        )

    def _score_pair(
        self,
        query_row: pd.Series,
        candidate_row: pd.Series,
    ) -> Optional[Dict[str, Any]]:
        """Бизнес-скор пары."""
        from src.scoring import business_pair_score

        if self.ctx is None:
            return None

        return business_pair_score(
            query_row=query_row,
            candidate_row=candidate_row,
            ctx=self.ctx,
        )

    def get_analogs_by_id_with_pool(
        self,
        product_id: str,
        k: int = 10,
        min_score: float = 0.0,
        include_details: bool = True,
        max_candidates: Optional[int] = None,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        """Подбор аналогов по ID."""
        self._require_ready()

        product_id = str(product_id).strip()

        if product_id not in self.recommender.id_to_idx:
            return self._empty_result(product_id)

        if max_candidates is None:
            max_candidates = self.config.CANDIDATES_PER_QUERY_MAX

        query_row = self.recommender.df_indexed.loc[product_id]

        if isinstance(query_row, pd.DataFrame):
            query_row = query_row.iloc[0]

        candidate_positions = self.recommender.get_candidate_positions(
            query_id=product_id,
            max_candidates=int(max_candidates),
        )

        retrieval_scores = self._get_retrieval_scores_for_query(product_id)

        results: List[Dict[str, Any]] = []
        hard_fail_count = 0
        below_min_score_count = 0
        skipped_not_comparable_count = 0

        for cpos in candidate_positions:
            cpos = int(cpos)
            candidate_row = self.recommender.df.iloc[cpos]

            scoring = self._score_pair(query_row, candidate_row)

            if scoring is None:
                continue

            valid_field_count = int(scoring.get("valid_field_count", 0))
            core_valid_field_count = int(scoring.get("core_valid_field_count", 0))

            if valid_field_count == 0 or core_valid_field_count == 0:
                skipped_not_comparable_count += 1
                continue

            text_sim = self._text_similarity(product_id, cpos)
            retrieval_score = float(retrieval_scores.get(cpos, 0.0))
            score = float(scoring.get("score", 0.0))

            if scoring.get("hard_fail"):
                hard_fail_count += 1
                continue

            if score < float(min_score):
                below_min_score_count += 1
                continue

            results.append(
                self._build_api_item(
                    candidate_row=candidate_row,
                    scoring=scoring,
                    text_sim=text_sim,
                    retrieval_score=retrieval_score,
                    include_details=include_details,
                )
            )

        results.sort(
            key=lambda x: (
                float(x.get("score", 0.0)),
                float(x.get("retrieval_score", 0.0)),
                float(x.get("text_similarity", 0.0)),
            ),
            reverse=True,
        )

        results, deduplicated_count = self._deduplicate_results(
            results,
            enabled=deduplicate,
        )

        results = results[: int(k)]

        validated = (
            len(results)
            + hard_fail_count
            + below_min_score_count
            + skipped_not_comparable_count
        )

        return {
            "query_id": product_id,
            "query_code": query_row.get("code"),
            "query_name": query_row.get("name"),
            "results": results,
            "total_candidates_generated": len(candidate_positions),
            "total_candidates_validated": validated,
            "total_candidates_passed": len(results),
            "total_candidates_hard_fail": hard_fail_count,
            "total_candidates_below_min_score": below_min_score_count,
            "total_candidates_not_comparable": skipped_not_comparable_count,
            "total_candidates_deduplicated": deduplicated_count,
            "policy_name": self.final_policy_name,
        }

    def get_analogs_by_id(
        self,
        product_id: str,
        k: int = 10,
        min_score: float = 0.0,
        include_details: bool = True,
        max_candidates: Optional[int] = None,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        """Совместимый метод подбора по ID."""
        return self.get_analogs_by_id_with_pool(
            product_id=product_id,
            k=k,
            min_score=min_score,
            include_details=include_details,
            max_candidates=max_candidates,
            deduplicate=deduplicate,
        )

    def get_analogs_by_query(
        self,
        query: str,
        k: int = 10,
        min_score: float = 0.0,
        include_details: bool = True,
        max_candidates: Optional[int] = None,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        """Подбор аналогов по строковому запросу."""
        self._require_ready()

        query_id = self.find_query_id(query)

        if query_id is None:
            return self._empty_result(None)

        return self.get_analogs_by_id_with_pool(
            product_id=query_id,
            k=k,
            min_score=min_score,
            include_details=include_details,
            max_candidates=max_candidates,
            deduplicate=deduplicate,
        )

    def _valid_coverage(self) -> Dict[str, float]:
        """Покрытие признаками."""
        if self.feature_df is None or self.ctx is None:
            return {}

        coverage: Dict[str, float] = {}

        def is_valid(value: Any) -> bool:
            if value is None:
                return False

            if isinstance(value, bool):
                return True

            if isinstance(value, float) and math.isnan(value):
                return False

            if isinstance(value, str) and not value.strip():
                return False

            return True

        for spec in self.ctx.specs:
            field_name = spec["Field"]

            if field_name not in self.feature_df.columns:
                coverage[field_name] = 0.0
                continue

            coverage[field_name] = float(
                self.feature_df[field_name].map(is_valid).mean()
            )

        return coverage

    def _analogs_diagnostics(self) -> Dict[str, Any]:
        """Диагностика поля Analogs."""
        if self.feature_df is None:
            return {}

        valid_ids = set(self.feature_df["id"].astype(str).tolist())

        def has_any_analogs(value: Any) -> bool:
            return isinstance(value, list) and len(value) > 0

        def has_valid_analog(value: Any) -> bool:
            if not isinstance(value, list):
                return False

            return any(
                str(item).strip() in valid_ids
                for item in value
            )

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
        """Статистика сервиса."""
        if not self._initialized or self.feature_df is None:
            return {
                "initialized": False,
                "catalog_size": 0,
                "selected_mode": "not_initialized",
                "mode_reason": "Сервис не инициализирован",
                "final_policy_name": None,
                "policy_source": None,
                "config_source": None,
                "manifest_fingerprint": None,
                "holdout_fingerprint": None,
                "business_weights": {},
                "retrieval_weights": {},
                "valid_coverage": {},
                "source_quality": None,
                "analogs_pass_rate": None,
                "analogs_diagnostics": {},
            }

        source_quality = self.source_quality_metrics or {}
        manifest = self.initialized_manifest or {}

        return {
            "initialized": True,
            "catalog_size": self.catalog_size,
            "selected_mode": self.selected_mode,
            "mode_reason": self.mode_reason,
            "final_policy_name": self.final_policy_name,
            "policy_source": self.tolerances_source,
            "config_source": self.config_source,
            "manifest_fingerprint": manifest.get("fingerprint"),
            "holdout_fingerprint": manifest.get("split_fingerprint"),
            "business_weights": self.get_business_weights(),
            "retrieval_weights": self.get_retrieval_weights(),
            "tolerances_percent": self.get_tolerances(),
            "applied_tolerances_percent": self.get_applied_tolerances(),
            "valid_coverage": self._valid_coverage(),
            "source_quality": source_quality,
            "analogs_pass_rate": source_quality.get("pass_rate_all"),
            "analogs_diagnostics": self._analogs_diagnostics(),
        }
