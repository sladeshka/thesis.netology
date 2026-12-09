from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.common import LOGGER, ensure_output_layout
from src.config import CONFIG
from src.dashboard import build_dashboard_payload, render_dashboard_html
from src.paths import ARTIFACTS_DIR, PIPELINE_MANIFEST_FILE, PROJECT_ROOT
from src.pipeline import build_service
from src.service import AnalogSelectionService
from src.scoring import NON_TOLERANCE_KINDS

API_VERSION = os.getenv("ANALOG_API_VERSION", CONFIG.VERSION)
PROJECT_NAME = CONFIG.PROJECT_NAME

MANIFEST_SUBPATH = Path("models") / "final_pipeline_manifest.json"
CATALOG_SUBPATH = Path("data") / "raw" / "catalog_products.json"


class PredictRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(default=CONFIG.DEFAULT_K, ge=1, le=50)
    min_score: float = Field(default=CONFIG.DEFAULT_MIN_SCORE, ge=0.0, le=1.0)
    include_details: bool = Field(
        default=True,
        description="Возвращать component_details и reasons.",
    )
    deduplicate: bool = Field(
        default=True,
        description="Оставлять по одному товару на логическую группу дублей.",
    )


class PredictByIdRequest(BaseModel):
    product_id: str = Field(..., min_length=1)
    k: int = Field(default=CONFIG.DEFAULT_K, ge=1, le=50)
    min_score: float = Field(default=CONFIG.DEFAULT_MIN_SCORE, ge=0.0, le=1.0)
    include_details: bool = Field(default=True)
    deduplicate: bool = Field(default=True)


class ComponentDetail(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    component_score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    hard_fail: bool = False
    skipped: bool = False
    missing: bool = False
    importance: Optional[int] = None
    kind: Optional[str] = None
    display_name: Optional[str] = None
    reason: Optional[str] = None


class AnalogItem(BaseModel):
    id: str
    code: Optional[str] = None
    name: str
    score: float = Field(ge=0.0, le=1.0)
    valid_score: Optional[float] = None
    confidence: float = Field(ge=0.0, le=1.0)
    status: Optional[str] = None
    hard_fail: bool = False
    text_similarity: float = Field(ge=0.0, le=1.0)
    retrieval_score: Optional[float] = None

    valid_field_count: int = 0
    core_valid_field_count: int = 0
    valid_fields: List[str] = Field(default_factory=list)
    missing_fields: List[str] = Field(default_factory=list)
    hard_fail_fields: List[str] = Field(default_factory=list)
    reasons: Optional[List[str]] = None

    is_inverter: Optional[bool] = None
    area_m2: Optional[float] = None
    cooling_power_kw: Optional[float] = None
    heating_power_kw: Optional[float] = None
    noise_indoor_db: Optional[float] = None
    min_operating_temp_c: Optional[float] = None
    color_inner_body: Optional[str] = None
    has_wifi_module: Optional[bool] = None
    has_wifi_app_control: Optional[bool] = None
    refrigerant: Optional[str] = None
    energy_class: Optional[str] = None

    component_details: Optional[Dict[str, ComponentDetail]] = None


class PredictResponse(BaseModel):
    query: str
    query_id: Optional[str] = None
    query_type: str = "not_found"

    k: int
    results: List[AnalogItem]

    total_candidates_generated: int = 0
    total_candidates_validated: int = 0
    total_candidates_passed: int = 0

    catalog_size: int
    policy_name: Optional[str] = None
    execution_time_ms: float
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    ready: bool
    version: str
    project: str
    selected_mode: Optional[str] = None
    catalog_size: int = 0
    policy_name: Optional[str] = None
    message: Optional[str] = None


class BusinessParametersResponse(BaseModel):
    version: str
    selected_mode: str
    final_policy_name: Optional[str] = None
    policy_source: Optional[str] = None
    business_weights: Dict[str, float]
    retrieval_weights: Dict[str, float]
    tolerances_percent: Dict[str, Optional[float]] = Field(default_factory=dict)
    applied_tolerances_percent: Dict[str, float] = Field(default_factory=dict)
    business_characteristics: List[Dict[str, object]]


class SourceQualityResponse(BaseModel):
    version: str
    selected_mode: str
    mode_reason: Optional[str] = None
    source_quality: Dict[str, Any]


class StatsResponse(BaseModel):
    initialized: bool
    catalog_size: int
    selected_mode: str
    mode_reason: Optional[str] = None

    final_policy_name: Optional[str] = None
    policy_source: Optional[str] = None
    manifest_fingerprint: Optional[str] = None
    holdout_fingerprint: Optional[str] = None

    business_weights: Dict[str, float]
    retrieval_weights: Dict[str, float] = Field(default_factory=dict)
    tolerances_percent: Dict[str, Optional[float]] = Field(default_factory=dict)
    applied_tolerances_percent: Dict[str, float] = Field(default_factory=dict)
    valid_coverage: Dict[str, float]

    source_quality: Optional[Dict[str, Any]] = None
    analogs_pass_rate: Optional[float] = None
    analogs_diagnostics: Dict[str, Any] = Field(default_factory=dict)


class DashboardResponse(BaseModel):
    initialized: bool
    generated_at: str
    catalog_size: int = 0
    selected_mode: Optional[str] = None
    mode_reason: Optional[str] = None
    final_policy_name: Optional[str] = None
    kpis: List[Dict[str, Any]] = Field(default_factory=list)
    charts: Dict[str, Any] = Field(default_factory=dict)
    tables: Dict[str, Any] = Field(default_factory=dict)


class CategoriesResponse(BaseModel):
    total_products: int
    categories: List[Dict[str, Any]]


service: Optional[AnalogSelectionService] = None
system_ready: bool = False


def _dedupe_paths(paths: List[Path]) -> List[Path]:
    """Убирает дубликаты после нормализации путей."""
    result: List[Path] = []
    seen: set = set()

    for candidate in paths:
        try:
            key = str(candidate.resolve())
        except OSError:
            key = str(candidate)

        if key in seen:
            continue

        seen.add(key)
        result.append(candidate)

    return result


def _manifest_candidates() -> List[Path]:
    """Кандидаты на путь к манифесту в порядке приоритета."""
    candidates: List[Path] = []

    env_path = os.getenv("ANALOG_MANIFEST_PATH")

    if env_path:
        candidates.append(Path(env_path).expanduser())

    candidates.extend([
        ARTIFACTS_DIR / MANIFEST_SUBPATH,
        Path(CONFIG.OUTPUT_DIR).expanduser() / MANIFEST_SUBPATH,
        Path.cwd() / "artifacts" / MANIFEST_SUBPATH,
        PROJECT_ROOT / "artifacts" / MANIFEST_SUBPATH,
        PIPELINE_MANIFEST_FILE,
    ])

    return _dedupe_paths(candidates)


def _resolve_manifest_path() -> Path:
    """Возвращает первый существующий манифест либо дефолтный путь для ошибки."""
    for candidate in _manifest_candidates():
        if candidate.is_file():
            LOGGER.info("Манифест найден: %s", candidate)
            return candidate

    return _manifest_candidates()[0]


def _resolve_data_path() -> Path:
    """Аналогично манифесту: каталог ищем в нескольких типовых местах."""
    candidates = _dedupe_paths([
        Path(CONFIG.DATA_PATH).expanduser(),
        PROJECT_ROOT / CATALOG_SUBPATH,
        Path.cwd() / CATALOG_SUBPATH,
        ARTIFACTS_DIR / CATALOG_SUBPATH,
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, system_ready

    LOGGER.info("Запуск API v%s", API_VERSION)

    ensure_output_layout(CONFIG.OUTPUT_DIR)

    manifest_path = _resolve_manifest_path()

    if not manifest_path.is_file():
        searched = "\n".join(f"    - {path}" for path in _manifest_candidates())

        raise FileNotFoundError(
            "Манифест боевой конфигурации не найден.\n"
            f"Проверил пути:\n{searched}\n"
            "Запусти ноутбук 05_calibration_and_policy_selection — "
            "он создаёт artifacts/models/final_pipeline_manifest.json."
        )

    data_path = _resolve_data_path()

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Каталог товаров не найден: {data_path}. "
            "Ожидаемый файл: data/raw/catalog_products.json"
        )

    service = build_service(
        config=CONFIG,
        manifest_path=manifest_path,
        data_path=data_path,
        strict=True,
        enable_source_quality_validation=True,
    )

    system_ready = True

    stats = service.get_stats()

    LOGGER.info(
        "Система готова. Каталог: %d, политика: %s, manifest: %s, source: %s",
        service.catalog_size,
        service.final_policy_name,
        stats.get("manifest_fingerprint"),
        service.tolerances_source,
    )

    yield

    LOGGER.info("Завершение работы API")


app = FastAPI(
    title="Ventilation Equipment Analog Finder API",
    description=(
        "REST API для подбора аналогов климатического и вентиляционного "
        "оборудования на основе нормализованных технических характеристик "
        "и бизнес-правил."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_ready() -> None:
    if not system_ready or service is None:
        raise HTTPException(status_code=503, detail="Система не готова к работе")


def _to_analog_item(result: Dict[str, Any], include_details: bool) -> AnalogItem:
    """Приводит результат скоринга к схеме ответа API."""
    component_details = None

    if include_details and result.get("component_details"):
        component_details = {}

        for field_name, component in result["component_details"].items():
            component_score = float(component.get("component_score", 0.0))

            component_details[field_name] = ComponentDetail(
                score=component_score,
                component_score=component_score,
                weight=float(component.get("weight", 0.0)),
                hard_fail=bool(component.get("hard_fail", False)),
                skipped=bool(component.get("skipped", False)),
                missing=bool(component.get("missing", False)),
                importance=component.get("importance"),
                kind=component.get("kind"),
                display_name=component.get("display_name"),
                reason=component.get("reason"),
            )

    return AnalogItem(
        id=str(result.get("id", "")),
        code=result.get("code"),
        name=str(result.get("name", "")),
        score=float(result.get("score", 0.0)),
        valid_score=result.get("valid_score"),
        confidence=float(result.get("confidence", 0.0)),
        status=result.get("status"),
        hard_fail=bool(result.get("hard_fail", False)),
        text_similarity=float(result.get("text_similarity", 0.0)),
        retrieval_score=result.get("retrieval_score"),
        valid_field_count=int(result.get("valid_field_count", 0)),
        core_valid_field_count=int(result.get("core_valid_field_count", 0)),
        valid_fields=result.get("valid_fields", []) or [],
        missing_fields=result.get("missing_fields", []) or [],
        hard_fail_fields=result.get("hard_fail_fields", []) or [],
        reasons=result.get("reasons", []) if include_details else None,
        is_inverter=result.get("is_inverter"),
        area_m2=result.get("area_m2"),
        cooling_power_kw=result.get("cooling_power_kw"),
        heating_power_kw=result.get("heating_power_kw"),
        noise_indoor_db=result.get("noise_indoor_db"),
        min_operating_temp_c=result.get("min_operating_temp_c"),
        color_inner_body=result.get("color_inner_body"),
        has_wifi_module=result.get("has_wifi_module"),
        has_wifi_app_control=result.get("has_wifi_app_control"),
        refrigerant=result.get("refrigerant"),
        energy_class=result.get("energy_class"),
        component_details=component_details,
    )


def _detect_query_type(
    request_query: str,
    query_id: Optional[str],
    service_result: Dict[str, Any],
) -> str:
    """Определяет, по чему пришёл запрос: ID, артикул, текст или ничего."""
    query_clean = str(request_query).strip()

    if query_id is None:
        return "not_found"

    if query_clean == str(query_id).strip():
        return "id"

    query_code = str(service_result.get("query_code") or "").strip()

    if query_code and query_clean == query_code:
        return "code"

    return "text"


def _empty_predict_response(
    request: PredictRequest | PredictByIdRequest,
    query: str,
) -> PredictResponse:
    """Пустой ответ, когда товар в каталоге не найден."""
    return PredictResponse(
        query=query,
        query_id=None,
        query_type="not_found",
        k=request.k,
        results=[],
        total_candidates_generated=0,
        total_candidates_validated=0,
        total_candidates_passed=0,
        catalog_size=service.catalog_size if service else 0,
        policy_name=service.final_policy_name if service else None,
        execution_time_ms=0.0,
        timestamp=datetime.now().isoformat(),
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    if system_ready and service is not None:
        return HealthResponse(
            status="ok",
            ready=True,
            version=API_VERSION,
            project=PROJECT_NAME,
            selected_mode=service.selected_mode,
            catalog_size=service.catalog_size,
            policy_name=service.final_policy_name,
            message="Система готова к подбору аналогов",
        )

    return HealthResponse(
        status="error",
        ready=False,
        version=API_VERSION,
        project=PROJECT_NAME,
        catalog_size=0,
        message="Система не инициализирована",
    )


@app.get("/categories", response_model=CategoriesResponse)
async def get_categories():
    """
    Категории каталога с фактическим числом товаров.
    """
    _require_ready()

    if service is None or service.feature_df is None:
        return CategoriesResponse(
            total_products=0,
            categories=[
                {**category, "n_products": 0}
                for category in CONFIG.TARGET_CATEGORIES
            ],
        )

    names = (
        service.feature_df["normalized_name"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    def category_specificity(category: Dict[str, Any]) -> int:
        keywords = category.get("keywords", [])

        return max((len(str(k)) for k in keywords), default=0)

    ordered_categories = sorted(
        CONFIG.TARGET_CATEGORIES,
        key=category_specificity,
        reverse=True,
    )

    assigned = pd.Series(False, index=names.index)
    result: List[Dict[str, Any]] = []

    for category in ordered_categories:
        mask = pd.Series(False, index=names.index)

        for keyword in category.get("keywords", []):
            mask |= names.str.contains(
                str(keyword).lower(),
                na=False,
                regex=False,
            )

        mask = mask & ~assigned

        result.append({**category, "n_products": int(mask.sum())})
        assigned |= mask

    result.append(
        {
            "id": "other",
            "name": "Прочее",
            "keywords": [],
            "n_products": int((~assigned).sum()),
        }
    )

    result.sort(key=lambda item: -item["n_products"])

    return CategoriesResponse(
        total_products=int(len(names)),
        categories=result,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict_analogs(request: PredictRequest):
    """Подбор аналогов по ID, артикулу или названию товара."""
    _require_ready()

    start_time = time.time()

    query_id = service.find_query_id(request.query)

    if query_id is None:
        return _empty_predict_response(request, request.query)

    service_result = service.get_analogs_by_id(
        product_id=query_id,
        k=request.k,
        min_score=request.min_score,
        include_details=request.include_details,
        deduplicate=request.deduplicate,
    )

    results = [
        _to_analog_item(item, request.include_details)
        for item in service_result["results"]
    ]

    return PredictResponse(
        query=request.query,
        query_id=query_id,
        query_type=_detect_query_type(request.query, query_id, service_result),
        k=request.k,
        results=results,
        total_candidates_generated=int(
            service_result.get("total_candidates_generated", 0)
        ),
        total_candidates_validated=int(
            service_result.get("total_candidates_validated", 0)
        ),
        total_candidates_passed=int(
            service_result.get("total_candidates_passed", len(results))
        ),
        catalog_size=service.catalog_size,
        policy_name=service.final_policy_name,
        execution_time_ms=(time.time() - start_time) * 1000.0,
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict_by_id", response_model=PredictResponse)
async def predict_analogs_by_id(request: PredictByIdRequest):
    """Подбор аналогов по ID товара."""
    _require_ready()

    start_time = time.time()

    if request.product_id not in service.recommender.id_to_idx:
        raise HTTPException(
            status_code=404,
            detail=f"Товар с ID {request.product_id} не найден в каталоге",
        )

    service_result = service.get_analogs_by_id(
        product_id=request.product_id,
        k=request.k,
        min_score=request.min_score,
        include_details=request.include_details,
        deduplicate=request.deduplicate,
    )

    results = [
        _to_analog_item(item, request.include_details)
        for item in service_result["results"]
    ]

    return PredictResponse(
        query=request.product_id,
        query_id=request.product_id,
        query_type="id",
        k=request.k,
        results=results,
        total_candidates_generated=int(
            service_result.get("total_candidates_generated", 0)
        ),
        total_candidates_validated=int(
            service_result.get("total_candidates_validated", 0)
        ),
        total_candidates_passed=int(
            service_result.get("total_candidates_passed", len(results))
        ),
        catalog_size=service.catalog_size,
        policy_name=service.final_policy_name,
        execution_time_ms=(time.time() - start_time) * 1000.0,
        timestamp=datetime.now().isoformat(),
    )


@app.get("/business-parameters", response_model=BusinessParametersResponse)
async def get_business_parameters():
    """Спецификации бизнес-признаков, веса и активные допуски."""
    _require_ready()

    return BusinessParametersResponse(
        version=API_VERSION,
        selected_mode=service.selected_mode,
        final_policy_name=service.final_policy_name,
        policy_source=service.tolerances_source,
        business_weights=service.get_business_weights(),
        retrieval_weights=service.get_retrieval_weights(),
        tolerances_percent=service.get_tolerances(),
        applied_tolerances_percent=service.get_applied_tolerances(),
        business_characteristics=[
            {
                "field": spec["Field"],
                "display_name": spec["Name"],
                "kind": spec["Kind"],
                "importance": spec["Importance"],
                "importance_label": spec.get("ImportanceLabel"),
                "tolerance_percent": spec.get("TolerancePercent"),
                "tolerance_applies": spec["Kind"] not in NON_TOLERANCE_KINDS,
                "unit": spec.get("Unit", ""),
            }
            for spec in service.ctx.specs
        ],
    )


@app.get("/source-quality", response_model=SourceQualityResponse)
async def get_source_quality():
    """Метрики качества поля Analogs как источника разметки."""
    _require_ready()

    return SourceQualityResponse(
        version=API_VERSION,
        selected_mode=service.selected_mode,
        mode_reason=service.mode_reason,
        source_quality=service.source_quality_metrics or {},
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    if not system_ready or service is None:
        return StatsResponse(
            initialized=False,
            catalog_size=0,
            selected_mode="not_initialized",
            mode_reason="Система не инициализирована",
            final_policy_name=None,
            policy_source=None,
            manifest_fingerprint=None,
            holdout_fingerprint=None,
            business_weights={},
            retrieval_weights={},
            tolerances_percent={},
            applied_tolerances_percent={},
            valid_coverage={},
            source_quality=None,
            analogs_pass_rate=None,
            analogs_diagnostics={},
        )

    stats = service.get_stats()

    return StatsResponse(
        initialized=True,
        catalog_size=stats["catalog_size"],
        selected_mode=stats["selected_mode"],
        mode_reason=stats.get("mode_reason"),
        final_policy_name=stats.get("final_policy_name"),
        policy_source=stats.get("policy_source"),
        manifest_fingerprint=stats.get("manifest_fingerprint"),
        holdout_fingerprint=stats.get("holdout_fingerprint"),
        business_weights=stats["business_weights"],
        retrieval_weights=stats.get("retrieval_weights", {}),
        tolerances_percent=stats.get("tolerances_percent", {}),
        applied_tolerances_percent=stats.get("applied_tolerances_percent", {}),
        valid_coverage=stats["valid_coverage"],
        source_quality=stats.get("source_quality"),
        analogs_pass_rate=stats.get("analogs_pass_rate"),
        analogs_diagnostics=stats.get("analogs_diagnostics", {}),
    )


@app.get("/stats/dashboard", response_model=DashboardResponse)
async def get_dashboard_stats():
    if not system_ready or service is None:
        return DashboardResponse(
            initialized=False,
            generated_at=datetime.now().isoformat(),
            catalog_size=0,
            selected_mode="not_initialized",
            mode_reason="Система не инициализирована",
            final_policy_name=None,
            kpis=[],
            charts={},
            tables={},
        )

    payload = build_dashboard_payload(service)

    return DashboardResponse(**payload)


@app.get("/stats/charts")
async def get_dashboard_charts() -> Dict[str, Any]:
    """Только данные графиков — удобно для внешних BI-систем."""
    if not system_ready or service is None:
        return {}

    payload = build_dashboard_payload(service)

    return payload.get("charts", {})


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page():
    if not system_ready or service is None:
        payload = build_dashboard_payload(None)
    else:
        payload = build_dashboard_payload(service)

    return HTMLResponse(render_dashboard_html(payload))


def run_server():
    """Консольный вход из setup.py: vent-recommender."""
    uvicorn.run(
        "src.api:app",
        host=CONFIG.API_HOST,
        port=CONFIG.API_PORT,
        reload=CONFIG.API_DEBUG,
        log_level="info",
    )


if __name__ == "__main__":
    run_server()
