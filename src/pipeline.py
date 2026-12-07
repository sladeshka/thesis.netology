from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.common import LOGGER, save_json
from src.config import CONFIG, AnalogConfig
from src.scoring import build_business_context
from src.tolerance_calibration import build_config_with_recommended_tolerances

MANIFEST_FILENAME = "final_pipeline_manifest.json"


@dataclass
class PipelineManifest:

    manifest_version: str = "1.0"
    created_at: str = ""
    project_version: str = ""

    policy_name: str = ""
    tolerances_percent: Dict[str, Optional[float]] = field(default_factory=dict)

    retrieval_weights: Dict[str, float] = field(default_factory=dict)

    split_fingerprint: str = ""
    selection_metrics_snapshot: Dict[str, Any] = field(default_factory=dict)

    fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _manifest_fingerprint(raw: Dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps(
        {
            "policy_name": raw.get("policy_name"),
            "tolerances_percent": raw.get("tolerances_percent"),
            "retrieval_weights": raw.get("retrieval_weights"),
            "split_fingerprint": raw.get("split_fingerprint"),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_manifest(
    config: AnalogConfig,
    policy_name: str,
    percent_map: Dict[str, float],
    split_fingerprint: str,
    selection_metrics_snapshot: Optional[Dict[str, Any]] = None,
    output_path: Optional[str | Path] = None,
) -> PipelineManifest:
    raw = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_version": config.VERSION,
        "policy_name": policy_name,
        "tolerances_percent": {
            k: (None if v is None else float(v)) for k, v in percent_map.items()
        },
        "retrieval_weights": {
            "text": float(config.RETRIEVAL_TEXT_WEIGHT),
            "business": float(config.RETRIEVAL_BUSINESS_WEIGHT),
            "core_presence": float(config.RETRIEVAL_CORE_PRESENCE_WEIGHT),
            "critical_penalty": float(config.RETRIEVAL_CRITICAL_PENALTY_WEIGHT),
        },
        "split_fingerprint": split_fingerprint,
        "selection_metrics_snapshot": selection_metrics_snapshot or {},
    }

    manifest = PipelineManifest(**raw)
    manifest.fingerprint = _manifest_fingerprint(raw)

    if output_path is not None:
        save_json(manifest.to_dict(), output_path)
        LOGGER.info("Pipeline manifest saved: %s", output_path)

    return manifest


def load_manifest(path: str | Path) -> PipelineManifest:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Манифест боевой модели не найден: {path}. "
            f"Сначала выполни ноутбук 05 (выбор политики) и сохрани манифест."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return PipelineManifest(**raw)


def apply_manifest_to_config(
    config: AnalogConfig,
    manifest: PipelineManifest,
) -> AnalogConfig:
    clean_percent_map = {
        field_name: value
        for field_name, value in manifest.tolerances_percent.items()
        if value is not None
    }

    if not clean_percent_map:
        raise ValueError(
            "В манифесте нет ни одного валидного допуска. "
            "Невозможно собрать боевую конфигурацию."
        )

    config = build_config_with_recommended_tolerances(config, clean_percent_map)

    weights = manifest.retrieval_weights
    config = replace(
        config,
        RETRIEVAL_TEXT_WEIGHT=float(weights["text"]),
        RETRIEVAL_BUSINESS_WEIGHT=float(weights["business"]),
        RETRIEVAL_CORE_PRESENCE_WEIGHT=float(weights["core_presence"]),
        RETRIEVAL_CRITICAL_PENALTY_WEIGHT=float(weights["critical_penalty"]),
    )

    return config


def build_service(
    config: Optional[AnalogConfig] = None,
    manifest_path: Optional[str | Path] = None,
    data_path: Optional[str | Path] = None,
    strict: bool = True,
    enable_source_quality_validation: bool = True,
):
    from src.service import AnalogSelectionService

    config = config or CONFIG

    if manifest_path is None:
        manifest_path = Path("artifacts") / "models" / "final_pipeline_manifest.json"

    if not Path(manifest_path).exists():
        if strict:
            raise FileNotFoundError(
                f"Манифест боевой модели не найден: {manifest_path}. "
                f"Отказ запуска, чтобы не деплоить некалиброванную политику."
            )

        LOGGER.warning("Манифест не найден, запускаюсь на дефолтном CONFIG")

        return AnalogSelectionService(
            config=config,
            enable_source_quality_validation=enable_source_quality_validation,
        )

    manifest = load_manifest(manifest_path)
    config = apply_manifest_to_config(config, manifest)

    service = AnalogSelectionService(
        config=config,
        manifest_path=manifest_path,
        enable_source_quality_validation=enable_source_quality_validation,
    )

    service.initialized_manifest = manifest

    if data_path is not None:
        service.initialize(data_path=data_path)

    LOGGER.info(
        "Service built from manifest=%s, policy=%s",
        manifest.fingerprint,
        manifest.policy_name,
    )

    return service
