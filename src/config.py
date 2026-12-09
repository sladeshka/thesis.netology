from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.paths import ARTIFACTS_DIR, CATALOG_FILE


@dataclass
class AnalogConfig:
    DATA_PATH: str = str(CATALOG_FILE)
    OUTPUT_DIR: str = str(ARTIFACTS_DIR)
    PROJECT_NAME: str = "ventilation_analog_selection"
    VERSION: str = "4.3.0_unified"

    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    MAX_RECORDS: Optional[int] = None

    TARGET_CATEGORY_KEYWORDS: List[str] = field(
        default_factory=lambda: [
            "сплит",
            "кондицион",
        ]
    )

    K_LIST: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    NEGATIVES_PER_QUERY: int = 3
    CANDIDATES_PER_QUERY_MAX: int = 300

    MIN_TRUE_ANALOG_PAIRS: int = 50
    MIN_ANALOG_PASS_RATE: float = 0.55

    # Финальные веса retrieval из ноутбука 04
    RETRIEVAL_TEXT_WEIGHT: float = 0.40
    RETRIEVAL_BUSINESS_WEIGHT: float = 0.50
    RETRIEVAL_CORE_PRESENCE_WEIGHT: float = 0.10
    RETRIEVAL_CRITICAL_PENALTY_WEIGHT: float = 0.50

    RETRIEVAL_TOLERANCE_MULTIPLIER: float = 2.0
    RETRIEVAL_MIN_TOLERANCE_FRACTION: float = 0.05
    RETRIEVAL_MAX_TOLERANCE_FRACTION: float = 0.80

    RETRIEVAL_NUMERIC_WEIGHTS: Dict[str, float] = field(
        default_factory=lambda: {
            "cooling_power_kw": 0.35,
            "area_m2": 0.25,
            "heating_power_kw": 0.20,
            "noise_indoor_db": 0.08,
            "min_operating_temp_c": 0.08,
            "is_inverter": 0.04,
        }
    )

    IMPORTANCE_WEIGHT: Dict[int, float] = field(
        default_factory=lambda: {
            0: 0.00,
            1: 0.25,
            2: 0.75,
            3: 1.00,
        }
    )

    BUSINESS_CHARACTERISTICS: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "Name": "Инверторная технология",
                "Field": "is_inverter",
                "Kind": "bool",
                "Importance": 3,
                "TolerancePercent": None,
                "Unit": "",
            },
            {
                "Name": "Эффективен для помещ. площадью до",
                "Field": "area_m2",
                "Kind": "numeric_relative",
                "Importance": 3,
                "TolerancePercent": {"$numberDecimal": "15"},
                "Unit": "м²",
            },
            {
                "Name": "Номинальная производительность охлаждения",
                "Field": "cooling_power_kw",
                "Kind": "numeric_relative",
                "Importance": 3,
                "TolerancePercent": {"$numberDecimal": "15"},
                "Unit": "кВт",
            },
            {
                "Name": "Номинальная производительность обогрева",
                "Field": "heating_power_kw",
                "Kind": "numeric_relative",
                "Importance": 3,
                "TolerancePercent": {"$numberDecimal": "15"},
                "Unit": "кВт",
            },
            {
                "Name": "Уровень шума внутр. блока",
                "Field": "noise_indoor_db",
                "Kind": "numeric_relative",
                "Importance": 3,
                "TolerancePercent": {"$numberDecimal": "40"},
                "Unit": "дБ(А)",
            },
            {
                "Name": "Мин. рабочая температура воздуха для внешнего блока",
                "Field": "min_operating_temp_c",
                "Kind": "temp_relative",
                "Importance": 3,
                "TolerancePercent": {"$numberDecimal": "30"},
                "Unit": "°C",
            },
            {
                "Name": "Цвет корпуса внутр. блока",
                "Field": "color_inner_body",
                "Kind": "category_exact",
                "Importance": 3,
                "TolerancePercent": None,
                "Unit": "",
            },
            {
                "Name": "Wi-Fi модуль",
                "Field": "has_wifi_module",
                "Kind": "bool",
                "Importance": 1,
                "TolerancePercent": None,
                "Unit": "",
            },
            {
                "Name": "Управление c мобильного приложения по Wi-Fi",
                "Field": "has_wifi_app_control",
                "Kind": "bool",
                "Importance": 1,
                "TolerancePercent": None,
                "Unit": "",
            },
            {
                "Name": "Хладагент",
                "Field": "refrigerant",
                "Kind": "category_exact",
                "Importance": 2,
                "TolerancePercent": None,
                "Unit": "",
            },
            {
                "Name": "Класс энергоэффективности",
                "Field": "energy_class",
                "Kind": "energy_class",
                "Importance": 2,
                "TolerancePercent": None,
                "Unit": "",
            },
        ]
    )

    TARGET_CATEGORIES: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "id": "split",
                "name": "Сплит-системы",
                "keywords": ["сплит-система", "сплит система", "сплит"],
            },
            {
                "id": "multisplit",
                "name": "Мульти-сплит",
                "keywords": [
                    "мульти-сплит",
                    "мульти сплит",
                    "мультизональная",
                    "multisplit",
                    "multi split",
                ],
            },
            {
                "id": "cassette",
                "name": "Кассетные",
                "keywords": ["касетн", "cassette"],
            },
            {
                "id": "floor_ceiling",
                "name": "Напольно-потолочные",
                "keywords": ["напольно-потолочн", "потолочн"],
            },
            {
                "id": "ducted",
                "name": "Канальные",
                "keywords": ["канальн", "ducted"],
            },
        ]
    )

    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_DEBUG: bool = False
    DEFAULT_K: int = 10
    DEFAULT_MIN_SCORE: float = 0.0
    TFIDF_MAX_FEATURES: int = 50000
    DISTANCE_METRICS: List[str] = field(
        default_factory=lambda: ["cosine", "euclidean", "manhattan"]
    )
    DISTANCE_ABLATION_MAX_QUERIES: int = 300
    DISTANCE_K_LIST: List[int] = field(default_factory=lambda: [1, 3, 5, 10])


CONFIG = AnalogConfig()
